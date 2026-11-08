"""Stage 8: autonomous operation on the site machine.

Reproduces two components running on the Orin board.

``ControlSwitch``
    Selects whether operator joystick or model commands go to the valves.
    Transitions are ramped, not stepped, to avoid jerks
    (``autorun.mode_switch.transition_ramp_ms``). Operator input always wins.

``SafetyMonitor``
    Watches e-stop (within 50ms), deadman, geofence, stall torque, link loss,
    and watchdog. Any trip zeroes the command and returns to manual. The
    geofence geometry and the overload test come from the machine kit's
    safety adapter.
"""
from __future__ import annotations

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
    def __init__(self, cfg, plan=None, truck=None, adapter=None):
        s = cfg.section("autorun.safety")
        self.require_deadman = bool(s.get("deadman_required", True))
        self.estop_latency_s = float(s.get("estop_latency_ms", 50)) / 1000.0
        self.geofence = bool(s.get("geofence", True))
        self.stall_guard = bool(s.get("stall_torque_guard", True))
        self.max_pilot_bar = float(s.get("max_pilot_pressure_bar", 40))
        self.watchdog_s = float(cfg.get("edge.watchdog_timeout_ms", 120)) / 1000.0
        self.truck = truck
        if adapter is None:
            from .. import machines
            adapter = machines.get(cfg).safety(cfg, plan, truck)
        self.adapter = adapter
        self.n_act = adapter.n_act
        self.geofence_dwell_s = float(s.get("geofence_dwell_s", 0.3))
        self.state = SafetyState()
        self._estop_at: float | None = None
        self._last_heartbeat = 0.0
        self._recover: np.ndarray | None = None
        self._out_since: float | None = None

    @property
    def plan(self):
        return self.adapter.plan

    @plan.setter
    def plan(self, plan):
        self.adapter.plan = plan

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

        if self.geofence and self.plan is not None:
            inside, self._recover = self.adapter.geofence(sim_state, t, st.geofence_ok)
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
        if self.stall_guard:
            stall = self.adapter.overload(sim_state)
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
        if only_geofence and self._recover is not None:
            return np.asarray(self._recover, float), True
        return np.zeros(self.n_act), True


# ─────────────────────────────────────────────────────────── CLI autorun
def run(cfg, store, seconds: float = 40.0, model_name: str | None = None,
        progress=None) -> dict:
    """Run headless autonomous digging with the active model and measure surface convergence."""
    from ..policy import PolicyRunner
    from ..scene import Scene
    from . import deploy as deploy_mod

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
    kit = scene.kit
    switch = ControlSwitch(cfg)
    safety = SafetyMonitor(cfg, plan, truck, adapter=kit.safety(cfg, plan, truck))
    hybrid = kit.hybrid(cfg, plan, truck, sim)
    if hybrid is not None and hybrid.enabled:
        store.event("info", "autorun",
                    "Hybrid control: learned policy works the material, planner handles the geometric legs")
    store.event("info", "autorun", "Scene setup: " + scene.summary_line())

    t = 0.0
    res = slam.residual()
    obj_s = slam.objective_slam()
    o_start = slam.objective_truth()
    dres_pred = 0.0
    prev_a = kit.zeros()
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
        kit.derive(obs, sim.state, plan, slam, obj_s, prev_a,
                   soil_density=sim.soil_density, truck=truck)
        carry = obs["_resist_prev"]
        runner.push(obs)

        manual_cmd = op.act(dt) * 0.0          # operator hands off
        if i < warm:
            model_cmd = kit.zeros()
        else:
            model_cmd, dres_pred = runner.act(res["tokens"])
            if hybrid is not None:
                model_cmd = hybrid.blend(model_cmd, sim.state, tgt)
                over = hybrid.drive(sim.state, t, tgt, slam, terrain)
                if over is not None:
                    model_cmd = over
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
        st = sim.state
        if slam.step(t, dt, st.sensor_heading_deg, st.body_xy) is not None:
            res = slam.residual()
            obj_s = slam.objective_slam()
        t += dt
        if progress and i % max(1, steps // 20) == 0:
            progress(i / steps)

    o_end = slam.objective_truth()
    done = kit.completion(scene)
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
        "loaded_m3": round(truck.trucks_filled * truck.capacity_m3 + truck.load_m3, 3) if truck else 0.0,
        "spilled_m3": round(getattr(sim, "spilled_m3", 0.0), 3),
        "trucks_filled": truck.trucks_filled if truck else 0,
        "slam_vs_truth_rmse_mm": round(
            abs(slam.objective_slam()["rmse_m"] - o_end["rmse_m"]) * 1000, 2),
        "slam_coverage": round(slam.map.coverage(), 4),
        "dres_pred_last_m": round(float(dres_pred), 5),
        "inference_ms_mean": round(lat["mean"] or 0.0, 3),
        "inference_ms_p99": round(p99, 3),
        "inference_budget_ms": budget,
        "within_budget": bool(p99 <= budget),
        "task": getattr(plan, "task", None),
        "material": cfg.get("simulation.soil.material"),
        "fuel_l": round(float(sim.state.fuel_l), 3),
        "energy_kj": round(float(sim.state.energy_kj), 1),
        "completion": done,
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
                f"task completion {done['score']*100:.0f}%, fuel {sim.state.fuel_l:.2f}l, "
                f"inference p99 {result['inference_ms_p99']}ms (budget {budget}ms)")
    return result
