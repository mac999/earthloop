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

from . import machines
from .config import Config
from .policy import PolicyRunner
from .pipeline import acquire, autorun, compress, dataset, deploy, train, transfer, validate
from .scene import Scene
from .store import Store

MODES = ("monitor", "plan", "train", "deploy", "autorun")


class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.kit = machines.get(cfg)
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

    # --- machine selection
    def switch_machine(self, kind: str, overrides: list[str] | None = None) -> str:
        """Reload the config for another machine kind and rebuild the scene."""
        cfg = Config.load(self.cfg.path, overrides or [], machine=kind)
        with self.lock:
            was = self.playing
            self.playing = False
            self.cfg = cfg
            self.kit = machines.get(cfg)
            self.store = Store(cfg.workspace())
            self.policy = None
            self.policy_meta = None
            self.mode = cfg.get("ui.default_mode", "monitor")
            self.logs.clear()
            self.rate = float(cfg.get("sync.resample_hz", 50))
            self.dt = 1.0 / self.rate
        self.reset(hard=True)
        self.log("info", "ui", f"Machine switched: {kind} (workspace {self.store.root})")
        if was:
            self.start()
        return kind

    def set_task(self, task: str) -> str:
        """Change the use case; the ground and plan are rebuilt for it."""
        keys = {u.get("key") for u in self.kit.use_cases}
        if keys and task not in keys:
            raise ValueError(task)
        with self.lock:
            was = self.playing
            self.playing = False
            self.cfg.set("plan.task", task)
        self.reset(hard=True)
        self.log("info", "plan", f"Task changed: {task}")
        if was:
            self.start()
        return task

    def machine_info(self) -> dict:
        return {"kind": self.kit.kind, "label": self.kit.label, "id": self.cfg.get("machine.id"),
                "use_cases": self.kit.use_cases, "task": getattr(self.plan, "task", None),
                "kinds": machines.kinds(), "n_act": self.kit.n_act}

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
            self.kit = sc.kit
            self.rig = self.kit.sensor_rig(self.cfg, self.terrain, self.rng)
            self.safety = autorun.SafetyMonitor(
                self.cfg, self.plan, self.truck, adapter=self.kit.safety(self.cfg, self.plan, self.truck))
            self.switch = autorun.ControlSwitch(self.cfg)
            self.hybrid = self.kit.hybrid(self.cfg, self.plan, self.truck, self.sim)
            self.control_leg = "learn"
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
            self._prev_action = self.kit.zeros()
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
            model_cmd = self.kit.zeros()

            if self.mode == "autorun" and self.policy is not None:
                model_cmd = self._policy_action(target_z)
                if self.switch.mode != autorun.AUTONOMOUS:
                    self.switch.request(autorun.AUTONOMOUS, self.sim_t)
                cmd = self.switch.mix(self.kit.zeros(), model_cmd, self.dt)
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

            if self.slam.step(self.sim_t, self.dt, state.sensor_heading_deg, state.body_xy) is not None:
                self.residual = self.slam.residual()
                self.obj_slam = self.slam.objective_slam()
                self.obj_truth = self.slam.objective_truth()
            obs["_resist_prev"] = self._resist_prev
            self.kit.derive(obs, state, self.plan, self.slam, self.obj_slam,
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
        self.kit.derive(o, self.sim.state, self.plan, self.slam, self.obj_slam,
                        self._prev_action, soil_density=self.sim.soil_density,
                        truck=self.truck)
        o.pop("_resist_prev", None)
        self.policy.push(o)
        act, dres = self.policy.act(self.residual["tokens"])
        self.dres_pred = dres
        lat = self.policy.latency()
        if lat["mean"] is not None:
            self.inference_ms.append(self.policy.latency_ms[-1])
        # The planner drives the geometric legs (e.g. truck loading, stall recovery)
        if self.hybrid is not None:
            tgt = self.plan.next_target(self.terrain)
            act = self.hybrid.blend(act, self.sim.state, tgt)
            over = self.hybrid.drive(self.sim.state, self.sim_t, tgt, self.slam, self.terrain)
            if over is not None:
                if self.hybrid.leg == "stall" and self.control_leg != "stall":
                    self.log("warn", "autorun",
                             f"Stall detected: planner returning to the work point "
                             f"(count {self.hybrid.stall_count})")
                self.control_leg = self.hybrid.leg
                return over
            self.control_leg = self.hybrid.leg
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
        self.log("info", "plan", "Earthwork plan updated: " + self.plan.log_line())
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
        return self.kit.pose_payload(self.sim)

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
                "machine": self.kit.telemetry(self.sim) | {"kind": self.kit.kind},
                "operator": self.operator.info(),
                "plan": self.plan.to_dict() | {
                    "progress": round(self.plan.progress(self.terrain), 4),
                    "planned_m3": round(self.plan.planned_volume(self.terrain), 2),
                    "remaining_m3": round(self.plan.remaining_volume(self.terrain), 2),
                    "completion": self.plan.completion(
                        self.obj_truth | self.kit.task_metrics(self.sim, self.truck)),
                },
                "control": {
                    "mode": self.switch.mode,
                    "blend": round(self.switch.blend, 3),
                    "owner": self.switch.owner,
                    "inference_ms_mean": round(float(np.mean(lat)), 3) if lat else None,
                    "inference_ms_p99": round(float(np.percentile(lat, 99)), 3) if lat else None,
                    "budget_ms": float(self.cfg.get("edge.inference_budget_ms", 10.0)),
                    "policy": (self.policy_meta or {}).get("dataset") if self.policy else None,
                    "hybrid": self.hybrid is not None and self.hybrid.enabled,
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
                        + self.truck.load_m3, 3)} if self.truck is not None else None,
                "scene": self.scene.describe(),
                "safety": self.safety_snapshot(),
                "job": self.job,
                "volume": self.rig.daily_volume(),
                "deploy": deploy.status(self.store),
                "strategy": {"current": self.cfg.get("train.strategy")},
                "machine_info": self.machine_info(),
            }
            if include_terrain:
                lod = float(self.cfg.get("ui.viewport.terrain_lod_m", 0.5))
                snap["terrain"] = self.terrain.heightmap_payload(lod)
                snap["plan_mesh"] = self.plan.mesh_payload(self.terrain)
                pay = self.slam.map.payload
                snap["slam_map"] = pay(lod, self.terrain) if "terrain" in pay.__code__.co_varnames else pay(lod)
                snap["residual_grid"] = self._residual_payload()
            return snap

    def _residual_payload(self) -> dict:
        """Polar residual grid over the plan sector, used as the 3D heatmap layer."""
        f = self.slam.field
        X, Y = f.grid(self.plan)
        base = getattr(self.plan, "column_base", None)
        TZ = base(self.terrain, X, Y) if base else self.plan.target_grid(self.terrain, X, Y)
        r = self.residual
        cells = []
        for a in range(f.n_a):
            for b in range(f.n_r):
                if r["inplan"][a, b] <= 0:
                    continue
                cells.append([round(float(X[a, b]), 2), round(float(Y[a, b]), 2),
                              round(float(TZ[a, b]), 3),
                              round(float(r["residual"][a, b]), 3),
                              round(float(r["confidence"][a, b]), 2)])
        return {"n_a": f.n_a, "n_r": f.n_r, "tolerance_m": f.tolerance_m,
                "direction": int(getattr(self.plan, "direction", 1) or 1), "cells": cells}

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

        if stage == "strategy_dataset":
            from .pipeline import strategy as strat
            r = strat.build_dataset(cfg, store, p.get("strategy"), progress=self._set_progress)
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
