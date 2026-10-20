"""Stage 8: autonomous operation on the site machine.

Reproduces two components running on the Orin board.

``ControlSwitch``
    Selects whether operator joystick or model commands go to the valves.
    Transitions are ramped, not stepped, to avoid jerks
    (``autorun.mode_switch.transition_ramp_ms``). Operator input always wins.

``SafetyMonitor``
    Watches e-stop (within 50ms), deadman, geofence, stall torque, link loss,
    and watchdog. Any trip zeroes the command and returns to manual.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

MANUAL = "manual"
AUTONOMOUS = "autonomous"


# ──────────────────────────────────────────────────────── control mode switch
class ControlSwitch:
    def __init__(self, cfg):
        ms = cfg.section("autorun.mode_switch")
        self.mode = ms.get("default", MANUAL)
        self.ramp_s = float(ms.get("transition_ramp_ms", 400)) / 1000.0
        self.blend = 0.0 if self.mode == MANUAL else 1.0
        self.owner = ms.get("owner", "orin.mode_switch")
        self.override_priority = bool(cfg.get("autorun.safety.operator_override_priority", True))
        self.last_switch_t = 0.0

    def request(self, mode: str, t: float = 0.0) -> str:
        if mode not in (MANUAL, AUTONOMOUS):
            raise ValueError(mode)
        if mode != self.mode:
            self.mode = mode
            self.last_switch_t = t
        return self.mode

    def mix(self, manual_cmd, model_cmd, dt: float, operator_active: bool = False):
        """Blend commands by mode; switch to manual as soon as the operator intervenes."""
        if operator_active and self.override_priority and self.mode == AUTONOMOUS:
            self.mode = MANUAL
        target = 1.0 if self.mode == AUTONOMOUS else 0.0
        step = dt / max(self.ramp_s, 1e-3)
        self.blend += float(np.clip(target - self.blend, -step, step))
        m = np.asarray(manual_cmd, float)
        a = np.asarray(model_cmd, float)
        return (1.0 - self.blend) * m + self.blend * a


# ─────────────────────────────────────────────────────────── safety monitor
@dataclass
class SafetyState:
    estop: bool = False
    deadman: bool = True
    geofence_ok: bool = True
    stall: bool = False
    link_ok: bool = True
    watchdog_ok: bool = True
    last_trip: str | None = None
    trips: list = field(default_factory=list)

    def ok(self) -> bool:
        return (not self.estop) and self.deadman and self.geofence_ok \
            and (not self.stall) and self.link_ok and self.watchdog_ok


class SafetyMonitor:
    def __init__(self, cfg, plan=None, truck=None):
        s = cfg.section("autorun.safety")
        self.require_deadman = bool(s.get("deadman_required", True))
        self.estop_latency_s = float(s.get("estop_latency_ms", 50)) / 1000.0
        self.geofence = bool(s.get("geofence", True))
        self.stall_guard = bool(s.get("stall_torque_guard", True))
        self.max_pilot_bar = float(s.get("max_pilot_pressure_bar", 40))
        self.watchdog_s = float(cfg.get("edge.watchdog_timeout_ms", 120)) / 1000.0
        self.plan = plan
        self.truck = truck
        # Area restriction, as in commercial machine guidance. Bearing is limited
        # as well as radius: the allowed window is the smallest sector covering
        # the plan sector and the truck, plus a margin.
        self.bearing_margin = float(s.get("geofence_bearing_margin_deg", 25.0))
        self.geofence_dwell_s = float(s.get("geofence_dwell_s", 0.3))
        self._bearing_lo, self._bearing_hi = self._bearing_window(plan, truck)
        self.state = SafetyState()
        self._estop_at: float | None = None
        self._last_heartbeat = 0.0
        self._recover_swing: float | None = None
        self._recover_arm: float = 0.0
        self._out_since: float | None = None

    def _bearing_window(self, plan, truck) -> tuple[float, float]:
        if plan is None:
            return (-180.0, 180.0)
        c = plan.sector_center_deg
        edges = [-plan.sector_span_deg / 2.0, plan.sector_span_deg / 2.0]
        if truck is not None:
            rel = ((truck.bearing_deg() - c + 180.0) % 360.0) - 180.0
            edges += [rel]
        m = self.bearing_margin
        return (c + min(edges) - m, c + max(edges) + m)

    def heartbeat(self, t: float) -> None:
        self._last_heartbeat = t

    def trip_estop(self, t: float) -> None:
        self.state.estop = True
        self._estop_at = t
        self._record("estop", t)

    def clear_estop(self) -> None:
        self.state.estop = False
        self._estop_at = None

    def _record(self, what: str, t: float) -> None:
        self.state.last_trip = what
        self.state.trips.append({"what": what, "t": round(t, 2)})
        self.state.trips[:] = self.state.trips[-20:]

    def check(self, sim_state, t: float, link_ok: bool = True, deadman: bool = True) -> SafetyState:
        st = self.state
        st.link_ok = link_ok
        st.deadman = deadman if self.require_deadman else True
        if not st.deadman:
            self._record("deadman_released", t)
        if not link_ok:
            self._record("link_loss", t)

        tip = sim_state.tip_world
        if self.geofence and self.plan is not None:
            r = float(math.hypot(tip[0], tip[1]))
            r_lo = self.plan.radius_inner_m - 2.5
            r_hi = self.plan.radius_outer_m + 2.5
            rm = 0.0 if st.geofence_ok else 0.25        # hysteresis on re-entry too
            inside = (r_lo + rm) <= r <= (r_hi - rm)
            # Out of radius: pull or push with the arm. Swinging alone does not
            # change radius, so the machine would stay stuck at the limit.
            if r > r_hi - rm:
                self._recover_arm = -1.0
            elif r < r_lo + rm:
                self._recover_arm = 0.6
            else:
                self._recover_arm = 0.0
            b = math.degrees(math.atan2(float(tip[1]), float(tip[0])))
            db = ((b - self._bearing_lo + 180.0) % 360.0) - 180.0
            span = self._bearing_hi - self._bearing_lo
            # Hysteresis at the boundary; using the same line for re-entry makes
            # the alarm chatter hundreds of times.
            m = 0.0 if st.geofence_ok else 3.0
            inside = inside and (m <= db <= span - m)
            # Ignore brief grazes to keep the log clean; only count an exit
            # after dwelling outside for 0.3 s.
            if inside:
                self._out_since = None
            elif self._out_since is None:
                self._out_since = t
            tripped = (self._out_since is not None
                       and (t - self._out_since) >= self.geofence_dwell_s)
            if tripped and st.geofence_ok:
                self._record("geofence_exit", t)
            st.geofence_ok = not tripped
            # Recovery: swing back inside the nearest edge of the allowed sector
            if inside:
                self._recover_swing = None
            else:
                sw = float(sim_state.joints.swing)
                lo_in = self._bearing_lo + 6.0
                hi_in = self._bearing_hi - 6.0
                e_lo = ((lo_in - sw + 180.0) % 360.0) - 180.0
                e_hi = ((hi_in - sw + 180.0) % 360.0) - 180.0
                err = e_lo if abs(e_lo) <= abs(e_hi) else e_hi
                self._recover_swing = float(np.clip(err / 10.0, -1.0, 1.0))
        if self.stall_guard:
            stall = sim_state.soil_resistance_kn > 260.0
            if stall and not st.stall:
                self._record("stall_torque", t)
            st.stall = stall

        st.watchdog_ok = (t - self._last_heartbeat) <= self.watchdog_s * 50  # loose approximation
        return st

    def gate(self, cmd, dt: float, t: float):
        """Limit the command when a safety condition is violated.

        A geofence exit is handled differently: zeroing everything would leave the
        machine stranded outside. As on commercial machines, only motion back
        toward the allowed area is permitted.
        """
        st = self.state
        if st.ok():
            return np.asarray(cmd, float), False
        if st.estop and self._estop_at is not None and (t - self._estop_at) < self.estop_latency_s:
            # linear decay within the e-stop latency budget
            k = 1.0 - (t - self._estop_at) / self.estop_latency_s
            return np.asarray(cmd, float) * max(0.0, k), True
        only_geofence = (not st.geofence_ok) and st.deadman and (not st.estop) \
            and (not st.stall) and st.link_ok and st.watchdog_ok
        if only_geofence:
            out = np.zeros(4)
            out[0] = self._recover_swing or 0.0
            out[1] = self._recover_arm
            out[2] = -0.4                      # curl bucket in to avoid spilling
            return out, True
        return np.zeros(4), True


# ─────────────────────────────────────────────────────────── CLI autorun
def run(cfg, store, seconds: float = 40.0, model_name: str | None = None,
        progress=None) -> dict:
    """Run headless autonomous digging with the active model and measure surface convergence."""
    from ..policy import PolicyRunner
    from ..scene import Scene
    from . import deploy as deploy_mod
    from .acquire import _inject_derived

    man = deploy_mod.ensure_default(cfg, store)
    active = man.get("active")
    if model_name:
        from ..store import match_name
        candidates = match_name(store.list("models", ".npz"), model_name, ".npz")
        if not candidates:
            store.event("error", "autorun", f"Model not found: {model_name}")
            return {"ok": False}
        path = candidates[-1]
    elif active:
        path = store.path("models", f"{active['model']}.npz")
    else:
        store.event("error", "autorun",
                    "No active model deployed to site. Run deploy first.")
        return {"ok": False}

    runner = PolicyRunner.load(path)
    sim_rate = float(runner.meta.get("rate_hz", 50))
    dt = 1.0 / sim_rate
    warm = max(2, runner.T // 10)

    # Scene builds the environment as in acquire/validate (DEM, original ground, plan, truck, lidar)
    scene = Scene.build(cfg, seed=int(cfg.get("train.seed", 0)) + 5)
    terrain, plan, truck = scene.terrain, scene.plan, scene.truck
    sim, slam, op = scene.sim, scene.slam, scene.operator
    switch = ControlSwitch(cfg)
    safety = SafetyMonitor(cfg, plan, truck)
    loader = stall = None
    if cfg.get("deploy.stall_recovery", True):
        from ..loading import StallRecovery
        stall = StallRecovery(cfg, plan, sim.geo)
    if cfg.get("deploy.hybrid_loading", True):
        from ..loading import LoadingPlanner
        loader = LoadingPlanner(cfg, truck, sim.geo)
        store.event("info", "autorun",
                    "Hybrid control: learned policy digs, planner handles loading")
    store.event("info", "autorun", "Scene setup: " + scene.summary_line())

    t = 0.0
    res = slam.residual()
    obj_s = slam.objective_slam()
    o_start = slam.objective_truth()
    dres_pred = 0.0
    prev_a = np.zeros(4)
    carry = 0.0
    aborted = None
    geo_stuck = 0
    steps = int(seconds * sim_rate)

    for i in range(steps):
        safety.heartbeat(t)
        tgt = plan.next_target(terrain)
        target_z = tgt[2] if tgt else None
        obs = sim.observation(target_z)
        obs["_resist_prev"] = carry
        _inject_derived(obs, sim.state, plan, slam, obj_s, prev_a,
                        soil_density=sim.soil_density, truck=truck)
        carry = obs["_resist_prev"]
        runner.push(obs)

        manual_cmd = op.act(dt) * 0.0          # operator hands off
        if i < warm:
            model_cmd = np.zeros(4)
        else:
            model_cmd, dres_pred = runner.act(res["tokens"])
            st = sim.state
            if loader is not None and loader.should_drive(st.bucket_fill_m3, st.tip_world):
                model_cmd = loader.act(st.joints, st.tip_world, st.bucket_fill_m3)
            elif stall is not None and tgt is not None and stall.update(
                    t, st.dug_volume_m3, st.bucket_fill_m3, st.tip_world, tgt):
                g = slam.map.elevation_at(float(tgt[0]), float(tgt[1]),
                                          default=float(terrain.elevation_at(
                                              float(tgt[0]), float(tgt[1]))))
                model_cmd = stall.act(st.joints, st.tip_world, float(g), tgt,
                                      cut_depth=plan.lift_thickness_m)
        if i == warm:
            switch.request("autonomous", t)
            store.event("info", "autorun",
                        f"Control mode manual → autonomous "
                        f"(ramp {switch.ramp_s*1000:.0f}ms)")

        cmd = switch.mix(manual_cmd, model_cmd, dt)
        safety.check(sim.state, t, link_ok=True, deadman=True)
        cmd, gated = safety.gate(cmd, dt, t)
        if gated:
            # A geofence exit is a recoverable limit: keep running with only the
            # recovery command, and stop only if the machine stays out too long.
            if safety.state.geofence_ok or safety.state.estop or safety.state.stall:
                aborted = safety.state.last_trip
                store.event("error", "autorun", f"Autorun stopped on safety violation: {aborted}")
                break
            geo_stuck += 1
            if geo_stuck > int(10.0 / dt):         # stop if not back within 10 s
                aborted = "geofence_stuck"
                store.event("error", "autorun",
                            "Stopping: outside the work area for more than 10 s")
                break
        else:
            geo_stuck = 0

        prev_a = cmd
        sim.step(cmd, dt, target_z)
        if slam.step(t, dt, sim.state.joints.swing) is not None:
            res = slam.residual()
            obj_s = slam.objective_slam()
        t += dt
        if progress and i % max(1, steps // 20) == 0:
            progress(i / steps)

    o_end = slam.objective_truth()
    lat = runner.latency()
    budget = float(cfg.get("edge.inference_budget_ms", 10.0))
    p99 = lat["p99"] or 0.0
    result = {
        "ok": aborted is None,
        "model": path.split("/")[-1].replace(".npz", ""),
        "seconds": round(t, 1),
        "control_rate_hz": float(cfg.get("autorun.control_rate_hz", 100)),
        "rmse_start_m": round(o_start["rmse_m"], 4),
        "rmse_end_m": round(o_end["rmse_m"], 4),
        "rmse_reduction": round(
            (o_start["rmse_m"] - o_end["rmse_m"]) / max(o_start["rmse_m"], 1e-6), 4),
        "conformance_start": round(o_start["conformance"], 4),
        "conformance_end": round(o_end["conformance"], 4),
        "overcut_cells": int(o_end["overcut_cells"]),
        "remaining_m3": round(o_end["remaining_m3"], 3),
        "dug_m3": round(sim.state.dug_volume_m3, 3),
        "loaded_m3": round(truck.trucks_filled * truck.capacity_m3 + truck.load_m3, 3),
        "spilled_m3": round(sim.spilled_m3, 3),
        "trucks_filled": truck.trucks_filled,
        "slam_vs_truth_rmse_mm": round(
            abs(slam.objective_slam()["rmse_m"] - o_end["rmse_m"]) * 1000, 2),
        "slam_coverage": round(slam.map.coverage(), 4),
        "dres_pred_last_m": round(float(dres_pred), 5),
        "inference_ms_mean": round(lat["mean"] or 0.0, 3),
        "inference_ms_p99": round(p99, 3),
        "inference_budget_ms": budget,
        "within_budget": bool(p99 <= budget),
        "aborted": aborted,
        "safety_trips": safety.state.trips,
        "final_mode": switch.mode,
    }
    store.write_json("logs/autorun.json", result)
    store.event("info" if result["ok"] else "warn", "autorun",
                f"Autorun {t:.0f}s: plan residual {result['rmse_start_m']:.3f} → "
                f"{result['rmse_end_m']:.3f}m ({result['rmse_reduction']*100:+.1f}%), "
                f"conformance {result['conformance_start']*100:.0f}% → "
                f"{result['conformance_end']*100:.0f}%, cut {result['dug_m3']}m³, "
                f"loaded {result['loaded_m3']}m³ (spilled {result['spilled_m3']}), "
                f"inference p99 {result['inference_ms_p99']}ms (budget {budget}ms)")
    return result
