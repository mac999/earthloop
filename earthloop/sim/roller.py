"""Roller simulator and teacher.

``RollerSim``
    Wheeled vehicle with a front vibratory drum. Each pass raises the compaction
    of the cells under the drum by a share of what is left to the cap; slower
    travel and vibration amplitude raise that share, hard soil lowers it. Passing
    over cells already above the target with vibration on pushes them past the
    cap into over-compaction, which the plan counts as a defect. The drum
    accelerometer gives a compaction meter value (CMV) that the IC map records.

``RollerOperator``
    Reactive teacher. Lanes are rolled forward and back (both directions compact)
    until the lane reaches the target, then the machine shifts to the next lane:

        off the lane / wrong heading ──▶ ALIGN     (to the lane start)
        lane needs work, at start    ──▶ FORWARD   (pass to the far end)
        at the far end               ──▶ BACKWARD  (pass back to the start)
        lane done                    ──▶ SHIFT     (next lane)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .vehicle import TrackedVehicle, VehicleState


@dataclass
class RollerState(VehicleState):
    vib_amp: float = 0.0                # 0..1 (after lag)
    vib_freq_hz: float = 0.0
    cmv: float = 0.0                    # compaction meter value under the drum
    drum_comp: float = 0.0              # true compaction under the drum
    drum_angle_deg: float = 0.0
    drum_world: np.ndarray = None
    over_cells: int = 0


class RollerSim(TrackedVehicle):
    def __init__(self, cfg, terrain, rng=None, state=None):
        d = cfg.section("machine.drum")
        self.drum_w = float(d.get("width_m", 2.1))
        self.drum_r = float(d.get("radius_m", 0.75))
        self.drum_off = float(d.get("offset_m", 1.3))
        self.vib_freq = float(d.get("vibration_hz", 30.0))
        self.amp_lag_s = float(d.get("amplitude_lag_s", 0.6))
        cc = cfg.section("simulation.compaction")
        self.gain_static = float(cc.get("gain_per_pass_static", 0.12))
        self.gain_vib = float(cc.get("gain_per_pass_vibratory", 0.30))
        self.speed_ref = float(cc.get("speed_ref_m_s", 1.0))
        self.cap = float(cc.get("cap", 1.15))
        self.cap_static = float(cc.get("cap_static", 1.0))
        self.settle_m = float(cc.get("settlement_m_per_unit", 0.08))
        self.cmv_noise = float(cc.get("cmv_noise", 2.0))
        self.cmv_noise_static = float(cc.get("cmv_noise_static", 6.0))
        # Proctor: compaction efficiency falls away from the optimum moisture content, and so
        # does the density that can be reached at all (dry side: friction, wet side: pore water)
        pr = cfg.section("simulation.soil.proctor")
        self.use_proctor = bool(cc.get("use_proctor", True)) and bool(pr)
        if self.use_proctor:
            w, w_opt = float(pr.get("moisture_pct", 10.0)), float(pr.get("optimum_moisture_pct", 10.0))
            sig = max(0.5, float(pr.get("moisture_sigma_pct", 4.0)))
            self.moist_eff = float(math.exp(-((w - w_opt) / sig) ** 2))
        else:
            self.moist_eff = 1.0
        cap_loss = float(cc.get("cap_loss_per_moisture_deficit", 0.12)) * (1.0 - self.moist_eff)
        self.cap_static = max(0.8, self.cap_static - cap_loss)
        self.cap = max(self.cap_static, self.cap - cap_loss)
        self.stiffness = float(cfg.get("simulation.soil.stiffness_mpa", 35.0))
        st = state or RollerState()
        self.vib_enabled = True
        super().__init__(cfg, terrain, rng, st)
        self._sync_drum()

    def _sync_drum(self) -> None:
        st = self.state
        dx, dy = self.ahead(self.drum_off)
        st.drum_world = np.array([dx, dy, self.terrain.elevation_at(dx, dy)], float)
        st.drum_comp = self.terrain.compaction_at(dx, dy)

    def reset(self, state=None):
        self.state = state or RollerState()
        self._sync_pose()
        self._sync_drum()
        return self.state

    # ------------------------------------------------------------------ drum
    def _tool_step(self, dt: float, target_z) -> tuple[float, float]:
        st = self.state
        # Vibration amplitude follows the command with an eccentric-mass lag; negative = off
        want = float(max(0.0, st.cmd[2])) if self.vib_enabled else 0.0
        alpha = 1.0 - math.exp(-dt / max(self.amp_lag_s, 1e-3))
        st.vib_amp += alpha * (want - st.vib_amp)
        st.vib_freq_hz = self.vib_freq if st.vib_amp > 0.05 else 0.0
        st.drum_angle_deg = (st.drum_angle_deg + math.degrees(st.speed * dt / self.drum_r)) % 360.0
        self._sync_drum()
        self._interact(dt)
        return (st.vib_amp, 0.0)

    def _interact(self, dt: float) -> None:
        st = self.state
        dx, dy, _ = (float(v) for v in st.drum_world)
        hardness = self.terrain.hardness_at(dx, dy)
        v = abs(st.speed)
        cell = self.terrain.grid_m
        # Rolling resistance: loose ground and vibration load the drive
        st.soil_resistance_kn = 8.0 + 30.0 * max(0.0, 1.0 - st.drum_comp) + 6.0 * st.vib_amp
        if v > 0.05:
            ix, iy = self.terrain.footprint(dx, dy, st.heading_deg, self.drum_w, cell)
            frac = min(1.0, v * dt / cell)                 # share of a cell traversed this step
            # Gain per full pass: slower passes compact more, stiff soil less. Static rolling
            # saturates at the specification; vibration keeps working the soil past it
            # (over-compaction), which is why amplitude control matters.
            sf = min(1.6, self.speed_ref / max(v, 0.2)) / (0.6 + 0.4 * hardness) * (0.5 + 0.5 * self.moist_eff)
            g_static = self.gain_static * sf
            g_vib = self.gain_vib * st.vib_amp * sf
            self.terrain.compact(ix, iy, g_static * frac, cap=self.cap_static, settle_m=self.settle_m)
            if g_vib > 0.0:
                self.terrain.compact(ix, iy, g_vib * frac, cap=self.cap, settle_m=self.settle_m)
            st.dug_volume_m3 += (g_static + g_vib) * frac * len(ix) * cell * cell   # effort as an area integral
        # CMV: the drum accelerometer reads stiffness, which grows with compaction and the
        # material's modulus and shifts with amplitude; meaningful with vibration, noisy without
        noise = self.cmv_noise if st.vib_amp > 0.2 else self.cmv_noise_static
        k_mat = 0.7 + 0.3 * self.stiffness / 35.0
        k_amp = 0.9 + 0.1 * st.vib_amp
        st.cmv = 10.0 + 40.0 * st.drum_comp * k_mat * k_amp + float(self.rng.normal(0.0, noise))

    def _pressures(self) -> dict:
        st = self.state
        drive = 60.0 + 1.6 * st.soil_resistance_kn + 40.0 * abs(float(st.cmd[1]))
        vib = 30.0 + 120.0 * st.vib_amp
        pump = max(drive, vib) + 20.0
        n = {k: float(self.rng.normal(0, s)) for k, s in (("d", 1.2), ("v", 1.5), ("p", 2.0))}
        return {
            "p_drive": float(np.clip(drive + n["d"], 0, 350)),
            "p_vib": float(np.clip(vib + n["v"], 0, 350)),
            "p_pump": float(np.clip(pump + n["p"], 0, 380)),
        }

    def observation(self, target_z: float | None = None) -> dict:
        st = self.state
        p = st.pressures_bar or self._pressures()
        return {
            "speed": st.speed, "yaw_rate": st.yaw_rate, "pitch_deg": st.pitch_deg,
            "heading_deg": st.heading_deg,
            "vib_amp": st.vib_amp, "vib_freq_hz": st.vib_freq_hz, "cmv": st.cmv,
            "p_drive": p["p_drive"], "p_vib": p["p_vib"], "p_pump": p["p_pump"],
            "drum_x": float(st.drum_world[0]), "drum_y": float(st.drum_world[1]),
            "soil_resistance": st.soil_resistance_kn,
            "drum_compaction": st.drum_comp,
        }


# ═══════════════════════════════════════════════════════════ pass pattern
class PassPattern:
    """Counts passes per lane from travel-direction reversals and maps them to the stage of
    the use case's pass pattern. Shared by the teacher (labels) and the deployment planner
    (amplitude), and exposed to the policy as the ``stage_amp`` channel, so what the
    machine "should be doing" in this pass is part of the observation."""

    def __init__(self, plan):
        self.plan = plan
        pat = getattr(plan, "pattern", {}) or {}
        self.stages = list(pat.get("stages") or [{"mode": "vibratory" if plan.vibratory else "static",
                                                  "amplitude": 1.0, "passes": 99}])
        self.max_passes = int(pat.get("max_passes_per_lane", 8))
        self.passes: dict[int, int] = {}
        self._dir = 0

    def update(self, lane: int, speed: float) -> None:
        d = 1 if speed > 0.15 else (-1 if speed < -0.15 else 0)
        if d and self._dir and d != self._dir:
            self.passes[lane] = self.passes.get(lane, 0) + 1
        if d:
            self._dir = d

    def stage(self, lane: int) -> dict:
        n = self.passes.get(lane, 0)
        for s in self.stages:
            if n < int(s.get("passes", 1)):
                return s
            n -= int(s.get("passes", 1))
        return self.stages[-1]

    def amplitude(self, lane: int) -> float:
        s = self.stage(lane)
        return float(s.get("amplitude", 1.0)) if (self.plan.vibratory and s.get("mode") == "vibratory") else 0.0


# ═══════════════════════════════════════════════════════════ teacher
class Phase(str, Enum):
    ALIGN = "align"
    FORWARD = "forward"
    BACKWARD = "backward"
    SHIFT = "shift"


PHASES = list(Phase)
PHASE_IDX = {p.value: i for i, p in enumerate(PHASES)}


class RollerOperator:
    def __init__(self, cfg, sim: RollerSim, plan, rng=None, truck=None, passes: PassPattern | None = None):
        self.cfg = cfg
        self.sim = sim
        self.plan = plan
        oc = cfg.section("simulation.operator")
        self.noise = float(oc.get("noise", 0.05))
        self.gain = 1.0 if oc.get("style", "skilled") == "skilled" else 0.65
        self.perturb_p = float(oc.get("perturb_probability", 0.0))
        self.perturb_scale = float(oc.get("perturb_scale", 0.3))
        self.perturb_dur = float(oc.get("perturb_duration_s", 0.4))
        self._perturb = np.zeros(3)
        self._perturb_t = 0.0
        r = rng if rng is not None else np.random.default_rng(0)
        self.pass_speed = float(oc.get("pass_speed", 0.45)) * float(r.uniform(0.9, 1.1))
        self.rng = np.random.default_rng(int(cfg.get("train.seed", 0)) + 991)
        self.phase = Phase.ALIGN
        self.cycle = 0
        self.loads = 0
        self.target = None
        self._lane = 0
        pat = getattr(plan, "pattern", {}) or {}
        self.vib_cutoff = float(pat.get("vibration_off_below_deficit", 0.02))
        self.passes = passes or PassPattern(plan)
        self.max_passes = self.passes.max_passes
        self._retarget()

    @property
    def _lane_passes(self) -> dict:
        return self.passes.passes

    def _stage(self) -> dict:
        return self.passes.stage(self._lane)

    def _retarget(self) -> None:
        pl, T = self.plan, self.sim.terrain
        tgt = pl.next_target(T)
        if tgt is not None and self._lane_passes.get(pl.lane_of(tgt[0], tgt[1]), 0) >= self.max_passes:
            # This lane has had its share of passes: take the next lane that still needs work,
            # the plan will bring the roller back here once the others are done
            tol = float(getattr(pl, "tolerance", 0.03))
            for k in np.argsort([self._lane_passes.get(k, 0) for k in range(pl.n_lanes)]):
                k = int(k)
                if self._lane_passes.get(k, 0) < self.max_passes and pl.lane_deficit(T, k) > tol * 0.5:
                    x, y = (float(a) for a in pl.to_world(pl.u_range[0], pl.lane_v(k)))
                    tgt = (x, y, T.elevation_at(x, y))
                    break
            else:
                self.passes.passes.clear()                 # every lane got its passes; start over
        if tgt is None:
            u = 0.5 * sum(pl.u_range)
            x, y = (float(a) for a in pl.to_world(u, 0.0))
            tgt = (x, y, T.elevation_at(x, y))
        self.target = tgt
        self._lane = pl.lane_of(tgt[0], tgt[1])

    def _local(self):
        st = self.sim.state
        u, v = self.plan.to_local(st.x, st.y)
        return float(u), float(v)

    def _heading_err(self) -> float:
        return _wrap180(self.plan.heading_deg - self.sim.state.heading_deg)

    def infer_phase(self) -> Phase:
        st = self.sim.state
        pl = self.plan
        self._retarget()
        u, v = self._local()
        lane_v = pl.lane_v(self._lane)
        lo, hi = pl.u_range
        drum_u = u + self.sim.drum_off
        aligned = abs(self._heading_err()) < 10.0 and abs(v - lane_v) < 0.6
        if not aligned:
            return Phase.ALIGN if abs(v - lane_v) < 1.5 else Phase.SHIFT
        if st.speed < -0.15 and drum_u > lo - 1.0:
            return Phase.BACKWARD
        if drum_u >= hi + 0.5:
            return Phase.BACKWARD
        return Phase.FORWARD

    def act(self, dt: float) -> np.ndarray:
        st = self.sim.state
        pl = self.plan
        ph = self.infer_phase()
        if (ph is Phase.BACKWARD and self.phase is Phase.FORWARD) or (ph is Phase.FORWARD and self.phase is Phase.BACKWARD):
            self.cycle += 1
        self.phase = ph
        self.passes.update(self._lane, st.speed)
        u, v = self._local()
        lane_v = pl.lane_v(self._lane)
        lo, hi = pl.u_range
        drum_u = u + self.sim.drum_off
        herr = self._heading_err()
        a = np.zeros(3)                 # steer, travel, vibration
        # Stage of the pass pattern, then amplitude control as on IC rollers: vibrate only
        # where the drum is still below target
        deficit = pl.target_compaction - st.drum_comp
        amp = self.passes.amplitude(self._lane)
        vib = amp if (amp > 0.0 and deficit > self.vib_cutoff) else -1.0

        def steer(reverse: bool) -> float:
            lat = lane_v - v
            s = _p(herr, 15.0) + (-1.0 if reverse else 1.0) * _p(lat, 1.2) * 0.8
            return float(np.clip(s, -1.0, 1.0))

        if ph is Phase.FORWARD:
            a[1] = self.pass_speed
            a[0] = steer(False)
            a[2] = vib
        elif ph is Phase.BACKWARD:
            a[1] = -self.pass_speed if drum_u > lo - 1.0 else 0.2
            a[0] = steer(True)
            a[2] = vib
        elif ph is Phase.ALIGN:
            # Small lateral/heading correction while creeping forward
            a[1] = 0.3
            a[0] = steer(False)
            a[2] = -1.0
        elif ph is Phase.SHIFT:
            # Lane change: back off beyond the start, then come in on the new lane
            if drum_u > lo - 2.0:
                a[1] = -0.5
                a[0] = steer(True)
            else:
                a[1] = 0.4
                a[0] = steer(False)
            a[2] = -1.0

        a = a * self.gain + self.rng.normal(0.0, self.noise, size=3)
        if self._perturb_t > 0.0:
            self._perturb_t -= dt
            a = a + self._perturb
        elif self.perturb_p > 0.0 and self.rng.random() < self.perturb_p * dt * 50:
            self._perturb = self.rng.normal(0.0, self.perturb_scale, size=3)
            self._perturb_t = self.perturb_dur
        return np.clip(a, -1.0, 1.0)

    def info(self) -> dict:
        return {
            "phase": self.phase.value,
            "phase_idx": PHASE_IDX[self.phase.value],
            "cycle": self.cycle,
            "loads": self.loads,
            "stage": self._stage().get("mode"),
            "lane_passes": self._lane_passes.get(self._lane, 0),
            "target": None if self.target is None else [round(float(q), 2) for q in self.target],
        }


def _p(err: float, scale: float) -> float:
    return float(np.clip(err / scale, -1.0, 1.0))


def _wrap180(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0
