"""Live engine: the single run state behind the web control view.

The simulation runs on a background thread and the web API only reads
snapshots. Pipeline stages run as job threads that report progress and logs
into the same state. With real ROS 2 / Orin / CAN, only the virtual
generators inside ``_tick`` need to be swapped for real subscribers.
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque

import numpy as np

from .kinematics import LinkGeometry, forward_kinematics
from .loading import LoadingPlanner, StallRecovery
from .policy import PolicyRunner
from .pipeline import acquire, autorun, compress, dataset, deploy, train, transfer, validate
from .pipeline.acquire import _inject_derived
from .plan import CutPlan
from .sensors import SensorRig
from .scene import Scene
from .store import Store

MODES = ("monitor", "plan", "train", "deploy", "autorun")


class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.store = Store(cfg.workspace())
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.mode = cfg.get("ui.default_mode", "monitor")
        self.playing = False
        self.speed = 1.0
        self.sim_t = 0.0
        self.frame = 0

        self.rate = float(cfg.get("sync.resample_hz", 50))
        self.stream_hz = float(cfg.get("simulation.stream_hz", 20))
        self.dt = 1.0 / self.rate

        self.logs: deque = deque(maxlen=int(cfg.get("ui.log_buffer", 400)))
        self.history: dict[str, deque] = {}
        self.hist_len = 240

        self.job: dict | None = None
        self._job_thread: threading.Thread | None = None

        # autorun state
        self.policy: PolicyRunner | None = None
        self.policy_meta: dict | None = None
        self.switch = autorun.ControlSwitch(cfg)
        self.safety: autorun.SafetyMonitor | None = None
        self.obs_buf: np.ndarray | None = None
        self.inference_ms: deque = deque(maxlen=200)
        self.link_ok = True
        self.deadman = True

        self.reset(hard=True)

    # --- logging
    def log(self, level: str, stage: str, message: str, **fields) -> dict:
        rec = {"ts": time.time(), "level": level, "stage": stage, "message": message}
        rec.update(fields)
        with self.lock:
            self.logs.append(rec)
        self.store.event(level, stage, message, **fields)
        return rec

    # --- init
    def reset(self, hard: bool = False) -> None:
        with self.lock:
            seed = int(self.cfg.get("train.seed", 0))
            sc = Scene.build(self.cfg, seed=seed)
            self.scene = sc
            self.rng = sc.rng
            self.terrain = sc.terrain
            self.plan = sc.plan
            self.truck = sc.truck
            self.sim = sc.sim
            self.slam = sc.slam
            self.operator = sc.operator
            self.rig = SensorRig(self.cfg, self.terrain, self.rng)
            self.geo = LinkGeometry.from_config(self.cfg)
            self.safety = autorun.SafetyMonitor(self.cfg, self.plan, self.truck)
            self.switch = autorun.ControlSwitch(self.cfg)
            self.loader = (LoadingPlanner(self.cfg, self.truck, self.geo)
                           if self.cfg.get("deploy.hybrid_loading", True) else None)
            self.stall = (StallRecovery(self.cfg, self.plan, self.geo)
                          if self.cfg.get("deploy.stall_recovery", True) else None)
            self.control_leg = "dig"
            self.sim_t = 0.0
            self.frame = 0
            self.last_obs: dict = {}
            self.history.clear()
            self.obs_buf = None
            self.inference_ms.clear()
            self.residual = self.slam.residual()
            self.obj_slam = self.slam.objective_slam()
            self.obj_truth = self.slam.objective_truth()
            self.dres_pred = 0.0
            self._prev_action = np.zeros(4)
            self._resist_prev = 0.0
            if self.policy is not None:
                self.policy.reset()
        if hard:
            self.log("info", "scene", "Scene ready: " + sc.summary_line())
            self.log("info", "slam",
                     f"SLAM warm-up done: map coverage {self.slam.map.coverage()*100:.0f}%, "
                     f"plan surface observed {self.obj_slam['coverage']*100:.0f}%, "
                     f"initial residual RMSE {self.obj_truth['rmse_m']:.3f}m")

    # --- playback
    def start(self) -> None:
        with self.lock:
            if self.playing:
                return
            self.playing = True
            self._stop.clear()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
        self.log("info", "sim", "Virtual playback started")

    def pause(self) -> None:
        with self.lock:
            self.playing = False
        self.log("info", "sim", "Virtual playback paused")

    def shutdown(self) -> None:
        self._stop.set()
        self.playing = False

    def set_mode(self, mode: str) -> str:
        if mode not in MODES:
            raise ValueError(mode)
        with self.lock:
            self.mode = mode
            if mode == "autorun" and self.policy is None:
                self._load_active_policy()
            if mode != "autorun":
                self.switch.request(autorun.MANUAL, self.sim_t)
        self.log("info", "ui", f"Mode changed: {mode}")
        return mode

    # --- main loop
    def _loop(self) -> None:
        period = 1.0 / self.stream_hz
        while not self._stop.is_set():
            t0 = time.perf_counter()
            if self.playing:
                try:
                    steps = max(1, int(round(self.rate / self.stream_hz * self.speed)))
                    for _ in range(steps):
                        self._tick()
                except Exception as exc:                       # pragma: no cover
                    self.playing = False
                    self.log("error", "sim", f"Simulation error: {exc}")
                    traceback.print_exc()
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))

    def _tick(self) -> None:
        with self.lock:
            tgt = self.plan.next_target(self.terrain)
            target_z = tgt[2] if tgt else None

            manual_cmd = self.operator.act(self.dt)
            model_cmd = np.zeros(4)

            if self.mode == "autorun" and self.policy is not None:
                model_cmd = self._policy_action(target_z)
                if self.switch.mode != autorun.AUTONOMOUS:
                    self.switch.request(autorun.AUTONOMOUS, self.sim_t)
                cmd = self.switch.mix(np.zeros(4), model_cmd, self.dt)
                self.safety.heartbeat(self.sim_t)
                self.safety.check(self.sim.state, self.sim_t,
                                  link_ok=self.link_ok, deadman=self.deadman)
                cmd, gated = self.safety.gate(cmd, self.dt, self.sim_t)
                if gated and self.frame % 20 == 0:
                    self.log("error", "autorun",
                             f"Safety gate tripped: {self.safety.state.last_trip}")
            else:
                cmd = manual_cmd
                self.switch.blend = 0.0

            state = self.sim.step(cmd, self.dt, target_z)
            obs = self.rig.sample(state, cmd, self.sim_t, target_z)
            obs["est.soil_resistance"] = state.soil_resistance_kn
            obs["est.bucket_fill"] = state.bucket_fill_m3

            if self.slam.step(self.sim_t, self.dt, state.joints.swing) is not None:
                self.residual = self.slam.residual()
                self.obj_slam = self.slam.objective_slam()
                self.obj_truth = self.slam.objective_truth()
            obs["_resist_prev"] = self._resist_prev
            _inject_derived(obs, state, self.plan, self.slam, self.obj_slam,
                            self._prev_action, soil_density=self.sim.soil_density,
                            truck=self.truck)
            self._resist_prev = obs.pop("_resist_prev", 0.0)
            self._prev_action = np.asarray(cmd, float)
            self.last_obs = obs
            self.sim_t += self.dt
            self.frame += 1

            if self.frame % 5 == 0:
                for cid, v in obs.items():
                    if isinstance(v, (int, float)):
                        self.history.setdefault(cid, deque(maxlen=self.hist_len)).append(round(float(v), 4))

            ep_len = float(self.cfg.get("simulation.episode_length_s", 90))
            if self.sim_t > 0 and self.sim_t % ep_len < self.dt:
                self.log("info", "sim",
                         f"Episode boundary {int(self.sim_t // ep_len)}: total cut "
                         f"{self.sim.state.dug_volume_m3:.2f}m³, cycle {self.operator.cycle}")

    def _policy_action(self, target_z) -> np.ndarray:
        o = self.sim.observation(target_z)
        o["_resist_prev"] = self._resist_prev
        _inject_derived(o, self.sim.state, self.plan, self.slam, self.obj_slam,
                        self._prev_action, soil_density=self.sim.soil_density,
                        truck=self.truck)
        o.pop("_resist_prev", None)
        self.policy.push(o)
        act, dres = self.policy.act(self.residual["tokens"])
        self.dres_pred = dres
        lat = self.policy.latency()
        if lat["mean"] is not None:
            self.inference_ms.append(self.policy.latency_ms[-1])
        # The planner drives the truck-loading leg (deploy.hybrid_loading)
        st = self.sim.state
        if self.loader is not None and self.loader.should_drive(
                st.bucket_fill_m3, st.tip_world):
            self.control_leg = self.loader.phase
            return self.loader.act(st.joints, st.tip_world, st.bucket_fill_m3)
        tgt = self.plan.next_target(self.terrain)
        if self.stall is not None and tgt is not None and self.stall.update(
                self.sim_t, st.dug_volume_m3, st.bucket_fill_m3, st.tip_world, tgt):
            if self.control_leg != "stall":
                self.log("warn", "autorun",
                         f"Stall detected: planner returning to dig point "
                         f"(count {self.stall.count})")
            self.control_leg = "stall"
            g = self.slam.map.elevation_at(
                float(tgt[0]), float(tgt[1]),
                default=float(self.terrain.elevation_at(float(tgt[0]), float(tgt[1]))))
            return self.stall.act(st.joints, st.tip_world, float(g), tgt,
                                  cut_depth=self.plan.lift_thickness_m)
        self.control_leg = "dig"
        return act

    def _load_active_policy(self) -> bool:
        man = deploy.ensure_default(self.cfg, self.store)
        active = man.get("active")
        if not active:
            self.log("warn", "autorun",
                     "No active deployed model. Run train, validate and deploy first.")
            return False
        path = self.store.path("models", f"{active['model']}.npz")
        try:
            self.policy = PolicyRunner.load(path)
            self.policy.reset()
            self.policy_meta = self.policy.meta
            self.log("info", "autorun",
                     f"Loaded field model: {active['model']} "
                     f"({self.policy.model.n_params():,} params, "
                     f"surface tokens {self.policy.model.spec.n_surf_tokens}×"
                     f"{self.policy.model.spec.surf_dim}, sha {active['sha256'][:12]}…)")
            return True
        except Exception as exc:
            self.log("error", "autorun", f"Model load failed: {exc}")
            return False

    # --- plan / safety controls
    def update_plan(self, **kw) -> dict:
        with self.lock:
            self.plan.update(**kw)
            self.operator.plan = self.plan
            self.safety.plan = self.plan
            self.slam.plan = self.plan
            self.residual = self.slam.residual()
            self.obj_slam = self.slam.objective_slam()
            self.obj_truth = self.slam.objective_truth()
        self.log("info", "plan",
                 f"Earthwork plan updated: center {self.plan.sector_center_deg:.0f}°, "
                 f"span {self.plan.sector_span_deg:.0f}°, radius {self.plan.radius_inner_m:.1f}~"
                 f"{self.plan.radius_outer_m:.1f}m, depth {self.plan.depth_below_surface_m:.2f}m "
                 f"({self.plan.lift_count} lifts)")
        return self.plan.to_dict()

    def set_safety(self, estop: bool | None = None, deadman: bool | None = None,
                   link: bool | None = None) -> dict:
        with self.lock:
            if estop is True:
                self.safety.trip_estop(self.sim_t)
                self.switch.request(autorun.MANUAL, self.sim_t)
                self.log("error", "safety", "E-stop engaged: autonomy cut, back to manual")
            elif estop is False:
                self.safety.clear_estop()
                self.log("info", "safety", "E-stop cleared")
            if deadman is not None:
                self.deadman = bool(deadman)
                self.log("warn" if not deadman else "info", "safety",
                         f"Deadman {'held' if deadman else 'released'}")
            if link is not None:
                self.link_ok = bool(link)
                self.log("warn" if not link else "info", "safety",
                         f"Site link {'up' if link else 'down (store and forward)'}")
        return self.safety_snapshot()

    def safety_snapshot(self) -> dict:
        s = self.safety.state
        return {
            "estop": s.estop, "deadman": s.deadman, "geofence_ok": s.geofence_ok,
            "stall": s.stall, "link_ok": s.link_ok, "watchdog_ok": s.watchdog_ok,
            "ok": s.ok(), "last_trip": s.last_trip, "trips": list(s.trips)[-8:],
        }

    # --- snapshots
    def pose(self) -> dict:
        js = self.sim.state.joints
        fk = forward_kinematics(self.geo, js)
        return {
            "swing_deg": round(js.swing, 3), "boom_deg": round(js.boom, 3),
            "arm_deg": round(js.arm, 3), "bucket_deg": round(js.bucket, 3),
            "pivot": [round(float(v), 3) for v in fk["pivot"]],
            "boom_tip": [round(float(v), 3) for v in fk["boom_tip"]],
            "arm_tip": [round(float(v), 3) for v in fk["arm_tip"]],
            "tip": [round(float(v), 3) for v in fk["tip"]],
        }

    def channels(self, lang: str = "ko") -> list[dict]:
        out = []
        for c in self.rig.channels:
            d = c.to_dict()
            v = self.last_obs.get(c.id)
            d["value"] = (round(float(v), 4) if isinstance(v, (int, float)) else v)
            out.append(d)
        return out

    def snapshot(self, include_terrain: bool = False) -> dict:
        with self.lock:
            st = self.sim.state
            lat = list(self.inference_ms)
            snap = {
                "t": round(self.sim_t, 3),
                "frame": self.frame,
                "playing": self.playing,
                "speed": self.speed,
                "mode": self.mode,
                "source": "virtual",
                "pose": self.pose(),
                "machine": {
                    "bucket_fill_m3": round(st.bucket_fill_m3, 4),
                    "soil_resistance_kn": round(st.soil_resistance_kn, 2),
                    "engine_rpm": round(st.engine_rpm, 1),
                    "pilot_pressure_bar": round(st.pilot_pressure_bar, 2),
                    "dug_volume_m3": round(st.dug_volume_m3, 3),
                    "pressures": {k: round(v, 2) for k, v in (st.pressures_bar or {}).items()},
                    "cmd": [round(float(v), 4) for v in st.cmd],
                    "rates": [round(float(v), 3) for v in st.rates],
                },
                "operator": self.operator.info(),
                "plan": self.plan.to_dict() | {
                    "progress": round(self.plan.progress(self.terrain), 4),
                    "planned_m3": round(self.plan.planned_volume(self.terrain), 2),
                    "remaining_m3": round(self.plan.remaining_volume(self.terrain), 2),
                },
                "control": {
                    "mode": self.switch.mode,
                    "blend": round(self.switch.blend, 3),
                    "owner": self.switch.owner,
                    "inference_ms_mean": round(float(np.mean(lat)), 3) if lat else None,
                    "inference_ms_p99": round(float(np.percentile(lat, 99)), 3) if lat else None,
                    "budget_ms": float(self.cfg.get("edge.inference_budget_ms", 10.0)),
                    "policy": (self.policy_meta or {}).get("dataset") if self.policy else None,
                    "hybrid": self.loader is not None,
                    "leg": self.control_leg,
                },
                "surface": {
                    "truth": {k: (round(v, 5) if isinstance(v, float) else v)
                              for k, v in self.obj_truth.items()},
                    "slam": {k: (round(v, 5) if isinstance(v, float) else v)
                             for k, v in self.obj_slam.items()},
                    "dres_pred_m": round(float(self.dres_pred), 5),
                    "tolerance_m": self.slam.field.tolerance_m,
                },
                "slam": self.slam.info(),
                "truck": self.truck.payload() | {
                    "spilled_m3": round(self.sim.spilled_m3, 3),
                    "loaded_total_m3": round(
                        self.truck.trucks_filled * self.truck.capacity_m3
                        + self.truck.load_m3, 3)},
                "scene": self.scene.describe(),
                "safety": self.safety_snapshot(),
                "job": self.job,
                "volume": self.rig.daily_volume(),
                "deploy": deploy.status(self.store),
                "strategy": {"current": self.cfg.get("train.strategy")},
            }
            if include_terrain:
                lod = float(self.cfg.get("ui.viewport.terrain_lod_m", 0.5))
                snap["terrain"] = self.terrain.heightmap_payload(lod)
                snap["plan_mesh"] = self.plan.mesh_payload(self.terrain)
                snap["slam_map"] = self.slam.map.payload(lod)
                snap["residual_grid"] = self._residual_payload()
            return snap

    def _residual_payload(self) -> dict:
        """Polar residual grid over the plan sector, used as the 3D heatmap layer."""
        f = self.slam.field
        X, Y = f._grid(self.plan)
        r = self.residual
        cells = []
        for a in range(f.n_a):
            for b in range(f.n_r):
                if r["inplan"][a, b] <= 0:
                    continue
                cells.append([round(float(X[a, b]), 2), round(float(Y[a, b]), 2),
                              round(float(self.terrain.original_at(float(X[a, b]), float(Y[a, b]))
                                          - self.plan.depth_below_surface_m), 3),
                              round(float(r["residual"][a, b]), 3),
                              round(float(r["confidence"][a, b]), 2)])
        return {"n_a": f.n_a, "n_r": f.n_r, "tolerance_m": f.tolerance_m,
                "cells": cells}

    def recent_logs(self, after_ts: float = 0.0) -> list[dict]:
        with self.lock:
            return [r for r in self.logs if r["ts"] > after_ts]

    def channel_history(self, cid: str) -> list[float]:
        with self.lock:
            return list(self.history.get(cid, []))

    # --- pipeline jobs
    def run_job(self, stage: str, params: dict | None = None) -> dict:
        with self.lock:
            if self.job and self.job.get("running"):
                return {"ok": False, "error": "A job is already running", "job": self.job}
            self.job = {"stage": stage, "running": True, "progress": 0.0,
                        "started": time.time(), "result": None, "error": None}
        params = params or {}

        def worker():
            try:
                res = self._dispatch(stage, params)
                with self.lock:
                    self.job.update(running=False, progress=1.0, result=res,
                                    finished=time.time())
            except Exception as exc:                            # pragma: no cover
                traceback.print_exc()
                with self.lock:
                    self.job.update(running=False, error=str(exc), finished=time.time())
                self.log("error", stage, f"Job failed: {exc}")

        self._job_thread = threading.Thread(target=worker, daemon=True)
        self._job_thread.start()
        return {"ok": True, "job": self.job}

    def _set_progress(self, v: float) -> None:
        with self.lock:
            if self.job:
                self.job["progress"] = round(float(max(0.0, min(1.0, v))), 3)

    def _dispatch(self, stage: str, p: dict):
        cfg, store = self.cfg, self.store
        if stage == "acquire":
            n = int(p.get("episodes", 2))
            secs = float(p.get("seconds", cfg.get("simulation.episode_length_s", 90)))
            def prog(ep, f):
                self._set_progress((ep + f) / n)
            paths = acquire.run(cfg, store, episodes=n, seconds=secs, progress=prog)
            self._mirror_logs()
            return {"episodes": len(paths), "files": [x.split("/")[-1] for x in paths]}

        if stage == "compress":
            r = compress.run(cfg, store, progress=self._set_progress)
            self._mirror_logs()
            return r

        if stage == "transfer":
            transfer.make_bundles(cfg, store, progress=lambda f: self._set_progress(f * 0.5))
            r = transfer.uplink(cfg, store, progress=lambda f: self._set_progress(0.5 + f * 0.5))
            self._mirror_logs()
            return r

        if stage == "dataset":
            r = dataset.build(cfg, store)
            self._mirror_logs()
            return r

        if stage == "train":
            ep = p.get("epochs")
            def prog(f, rec):
                self._set_progress(f)
                with self.lock:
                    if self.job is not None:
                        self.job.setdefault("history", []).append(
                            {k: rec.get(k) for k in ("epoch", "loss", "val_mae", "val_r2")})
                if rec["epoch"] % 5 == 0 or rec["epoch"] == 1:
                    self.log("info", "train",
                             f"Epoch {rec['epoch']}: loss {rec['loss']:.5f}, "
                             f"val MAE {rec['val_mae']:.4f}, R² {rec['val_r2']:.3f}")
            from .pipeline import strategy as strat
            tcfg, ds_name, key = strat.apply(cfg, p.get("strategy"))
            if key:
                pr = strat.presets(cfg)[key]
                self.log("info", "train",
                         f"Training strategy {pr.get('label', key)}: dataset {ds_name}, "
                         + ", ".join(f"{k}={v}" for k, v in (pr.get('set') or {}).items()))
            with self.lock:
                self.job["strategy"] = key
                self.job["history"] = []
            name = f"{key}_{int(time.time())}" if key else None
            r = train.run(tcfg, store, dataset_name=ds_name, epochs=int(ep) if ep else None,
                          name=name, progress=prog, strategy=key)
            self._mirror_logs()
            return r

        if stage == "validate":
            r = validate.run(cfg, store, model_name=p.get("model"))
            self._mirror_logs()
            return r

        if stage == "deploy":
            r = deploy.send(cfg, store, model_name=p.get("model"), force=bool(p.get("force")))
            if r.get("ok"):
                self.policy = None
                self._load_active_policy()
            self._mirror_logs()
            return r

        if stage == "rollback":
            r = deploy.rollback(cfg, store, reason=p.get("reason", "manual"))
            if r.get("ok"):
                self.policy = None
                self._load_active_policy()
            self._mirror_logs()
            return r

        if stage == "autorun":
            r = autorun.run(cfg, store, seconds=float(p.get("seconds", 40)),
                            model_name=p.get("model"), progress=self._set_progress)
            self._mirror_logs()
            return r

        if stage == "pipeline":
            out = {}
            order = ["acquire", "compress", "transfer", "dataset", "train", "validate", "deploy"]
            for i, s in enumerate(order):
                self._set_progress(i / len(order))
                out[s] = self._dispatch(s, p)
            self._set_progress(1.0)
            return out

        raise ValueError(f"Unknown stage: {stage}")

    def _mirror_logs(self, n: int = 40) -> None:
        """Copy recent pipeline events from the store into the UI log buffer."""
        with self.lock:
            have = {(r["ts"], r["message"]) for r in self.logs}
            for rec in self.store.tail_events(n):
                if (rec["ts"], rec["message"]) not in have:
                    self.logs.append(rec)
