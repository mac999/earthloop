"""Dozer simulator and teacher.

``DozerSim``
    Tracked vehicle with a lift/tilt blade. Cutting happens where the blade edge
    is below the ground and the machine moves forward; the material collects in
    front of the blade (blade load). Raising the edge above the ground while
    moving lets the load flow out under the blade, which is how material is
    spread or dumped. The design surface (plan target) is enforced as in machine
    control: never cut below it, never fill above it.

``DozerOperator``
    Reactive teacher. Each step re-infers the phase from the current state:

        empty & far from the lane start ──▶ REVERSE   (back to the start, blade up)
        at the start, not on the work  ──▶ APPROACH  (forward, edge at ground level)
        on the work, blade not full    ──▶ PUSH      (edge at the layer depth)
        full, inside the region        ──▶ CARRY     (edge at ground, forward)
        full, past the region          ──▶ DUMP      (raise the blade, forward)
        fill tasks: at the source      ──▶ LOAD      (cut the stockpile)
                    carrying over work ──▶ SPREAD    (edge at the target surface)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..soil import Resistance
from .vehicle import TrackedVehicle, VehicleState


@dataclass
class DozerState(VehicleState):
    blade_lift_m: float = 0.0           # edge height above the track plane
    blade_tilt_deg: float = 0.0
    blade_load_m3: float = 0.0
    edge_world: np.ndarray = None       # blade edge centre in world coordinates
    edge_pen_m: float = 0.0             # edge below ground (+) / above ground (-)
    spilled_m3: float = 0.0


class DozerSim(TrackedVehicle):
    def __init__(self, cfg, terrain, rng=None, state=None):
        b = cfg.section("machine.blade")
        self.blade_w = float(b.get("width_m", 3.4))
        self.blade_h = float(b.get("height_m", 1.1))
        self.blade_off = float(b.get("offset_m", 2.6))
        self.capacity = float(b.get("capacity_m3", 3.2))
        self.lift_lo, self.lift_hi = (float(v) for v in b.get("lift_range_m", [-0.6, 1.0]))
        self.tilt_lo, self.tilt_hi = (float(v) for v in b.get("tilt_range_deg", [-10.0, 10.0]))
        self.lift_rate = float(b.get("lift_rate_m_s", 0.35))
        self.tilt_rate = float(b.get("tilt_rate_deg_s", 8.0))
        self.max_bite = float(b.get("max_bite_m", 0.25))
        st = state or DozerState()
        st.blade_lift_m = 0.4
        super().__init__(cfg, terrain, rng, st)
        # Blade-soil resistance: FEE for a straight blade at a 55 deg rake, or the legacy law
        self.resist = Resistance(cfg, tool_rake_deg=float(b.get("rake_deg", 55.0)), tool_width_m=self.blade_w)
        self.load_drag = float(cfg.get("simulation.soil.fee.load_drag", 0.55))
        self.spilled_m3 = 0.0
        self._sync_edge()

    # ------------------------------------------------------------------ pose
    def _sync_edge(self) -> None:
        st = self.state
        ex, ey = self.ahead(self.blade_off)
        p = math.radians(st.pitch_deg)
        ez = st.z + self.blade_off * math.sin(p) + st.blade_lift_m * math.cos(p)
        st.edge_world = np.array([ex, ey, ez], float)
        st.edge_pen_m = self.terrain.elevation_at(ex, ey) - ez

    def reset(self, state=None):
        self.state = state or DozerState()
        self.spilled_m3 = 0.0
        self._sync_pose()
        self._sync_edge()
        return self.state

    # ------------------------------------------------------------------ blade
    def _tool_step(self, dt: float, target_z) -> tuple[float, float]:
        st = self.state
        lift_rate = float(st.cmd[3]) * self.lift_rate
        tilt_rate = float(st.cmd[2]) * self.tilt_rate
        # The blade cannot be forced below the ground faster than the cut allows
        st.blade_lift_m = float(np.clip(st.blade_lift_m + lift_rate * dt, self.lift_lo, self.lift_hi))
        st.blade_tilt_deg = float(np.clip(st.blade_tilt_deg + tilt_rate * dt, self.tilt_lo, self.tilt_hi))
        self._sync_edge()
        self._interact(dt)
        self._sync_edge()
        return (tilt_rate, lift_rate)

    def _interact(self, dt: float) -> None:
        """Blade-ground contact: cut when the edge is below ground and moving forward,
        let the load flow out when the edge is above ground."""
        st = self.state
        ex, ey, ez = (float(v) for v in st.edge_world)
        ground = self.terrain.elevation_at(ex, ey)
        pen = ground - ez
        hardness = self.terrain.hardness_at(ex, ey)
        ds = st.speed * dt
        cell = self.terrain.grid_m
        frac = min(1.0, abs(ds) / cell)              # share of a cell traversed this step

        if st.speed > 0.05 and pen > 0.0:
            bite = min(pen, self.max_bite)
            # Push resistance: cutting the slice plus dragging the load along the ground
            drag = st.blade_load_m3 * self.soil_density * 9.81e-3 * self.load_drag
            if self.resist.model == "fee":
                push = self.resist.fee_force_kn(bite, st.speed, hardness=hardness) + drag
            else:
                area = bite * self.blade_w
                push = area * (self.cohesion + 48.0 * hardness) * 1.4 + drag
            st.soil_resistance_kn = float(push)
            ix, iy = self.terrain.footprint(ex, ey, st.heading_deg, self.blade_w, cell)
            floor = None
            if self.design_floor is not None:
                nx, ny = self.terrain.z.shape
                xs = (ix - (nx - 1) / 2.0) * cell
                ys = (iy - (ny - 1) / 2.0) * cell
                floor = np.array([self.design_floor(float(a), float(b)) for a, b in zip(xs, ys)], float)
                floor = np.where(np.isnan(floor), -1e9, floor)
            removed = self.terrain.lower(ix, iy, bite * frac, floor)
            room = max(0.0, self.capacity - st.blade_load_m3)
            kept = min(removed * 0.9, room)
            st.blade_load_m3 += kept
            st.dug_volume_m3 += removed
            # Overflow spills past the blade ends as windrows
            spill = removed * 0.9 - kept
            if spill > 0.0:
                self._windrow(spill)
        else:
            # No cut: resistance decays to the drag of the load being pushed
            drag = st.blade_load_m3 * self.soil_density * 9.81e-3 * self.load_drag * 0.8 if st.speed > 0.05 else 0.0
            st.soil_resistance_kn = max(drag, st.soil_resistance_kn - 80.0 * dt)

        # Outflow: edge above ground with material on the blade. The ground is built
        # up to the edge height; the design ceiling caps it (never above the plan).
        gap = -pen
        if st.speed > 0.05 and gap > 0.01 and st.blade_load_m3 > 1e-4:
            ix, iy = self.terrain.footprint(ex, ey, st.heading_deg, self.blade_w * 0.9, cell)
            ceil = None
            if self.design_ceiling is not None:
                nx, ny = self.terrain.z.shape
                xs = (ix - (nx - 1) / 2.0) * cell
                ys = (iy - (ny - 1) / 2.0) * cell
                ceil = np.array([self.design_ceiling(float(a), float(b)) for a, b in zip(xs, ys)], float)
                ceil = np.where(np.isnan(ceil), 1e9, ceil)
            placed = self.terrain.raise_(ix, iy, min(gap, 0.5) * frac, ceil, budget=st.blade_load_m3)
            st.blade_load_m3 = max(0.0, st.blade_load_m3 - placed)
            st.dug_volume_m3 += placed
        # Reversing with a load: a little falls off the blade
        if st.speed < -0.05 and st.blade_load_m3 > 0.0:
            lost = min(st.blade_load_m3, 0.02 * dt)
            st.blade_load_m3 -= lost
            self._windrow(lost)

    def _windrow(self, volume: float) -> None:
        st = self.state
        self.spilled_m3 += volume
        st.spilled_m3 = self.spilled_m3
        cell = self.terrain.grid_m
        nx, ny = self.terrain.z.shape
        for side in (1.0, -1.0):
            x, y = self.ahead(self.blade_off * 0.9, side * (self.blade_w / 2.0 + 0.4))
            ix, iy = self.terrain.footprint(x, y, st.heading_deg, 0.6, 0.6)
            ceil = None
            if self.design_ceiling is not None:
                xs = (ix - (nx - 1) / 2.0) * cell
                ys = (iy - (ny - 1) / 2.0) * cell
                ceil = np.array([self.design_ceiling(float(a), float(b)) for a, b in zip(xs, ys)], float)
                ceil = np.where(np.isnan(ceil), 1e9, ceil)
            self.terrain.raise_(ix, iy, 0.5, ceil, budget=volume / 2.0)

    def _pressures(self) -> dict:
        st = self.state
        load_kn = st.blade_load_m3 * self.soil_density * 9.81e-3
        lift_head = 70.0 + 9.0 * load_kn + 0.40 * st.soil_resistance_kn \
            + 60.0 * max(0.0, -float(st.cmd[3]))
        lift_rod = 40.0 + 55.0 * max(0.0, float(st.cmd[3])) + 2.0 * load_kn
        tilt = 45.0 + 70.0 * abs(float(st.cmd[2])) + 0.2 * st.soil_resistance_kn
        pump = max(lift_head, lift_rod, tilt) + 22.0
        n = {k: float(self.rng.normal(0, v)) for k, v in (("l", 1.2), ("r", 1.2), ("t", 1.5), ("p", 2.0))}
        return {
            "p_lift_head": float(np.clip(lift_head + n["l"], 0, 350)),
            "p_lift_rod": float(np.clip(lift_rod + n["r"], 0, 350)),
            "p_tilt": float(np.clip(tilt + n["t"], 0, 350)),
            "p_pump": float(np.clip(pump + n["p"], 0, 380)),
        }

    # ------------------------------------------------------------------ observation
    def observation(self, target_z: float | None = None) -> dict:
        st = self.state
        p = st.pressures_bar or self._pressures()
        ez = float(st.edge_world[2])
        ground = self.terrain.elevation_at(float(st.edge_world[0]), float(st.edge_world[1]))
        return {
            "speed": st.speed, "yaw_rate": st.yaw_rate, "pitch_deg": st.pitch_deg,
            "heading_deg": st.heading_deg,
            "blade_lift_m": st.blade_lift_m, "blade_tilt_deg": st.blade_tilt_deg,
            "lift_rate": float(st.rates[3]), "tilt_rate": float(st.rates[2]),
            "p_lift_head": p["p_lift_head"], "p_lift_rod": p["p_lift_rod"],
            "p_tilt": p["p_tilt"], "p_pump": p["p_pump"],
            "edge_x": float(st.edge_world[0]), "edge_y": float(st.edge_world[1]), "edge_z": ez,
            "depth_to_target": float(ez - (target_z if target_z is not None else ground)),
            "soil_resistance": st.soil_resistance_kn,
            "blade_load": st.blade_load_m3,
        }


# ═══════════════════════════════════════════════════════════ teacher
class Phase(str, Enum):
    REVERSE = "reverse"
    APPROACH = "approach"
    LOAD = "load"
    PUSH = "push"
    CARRY = "carry"
    SPREAD = "spread"
    DUMP = "dump"


PHASES = list(Phase)
PHASE_IDX = {p.value: i for i, p in enumerate(PHASES)}


class DozerOperator:
    def __init__(self, cfg, sim: DozerSim, plan, rng=None, truck=None):
        self.cfg = cfg
        self.sim = sim
        self.plan = plan
        oc = cfg.section("simulation.operator")
        self.noise = float(oc.get("noise", 0.06))
        self.gain = 1.0 if oc.get("style", "skilled") == "skilled" else 0.65
        self.perturb_p = float(oc.get("perturb_probability", 0.0))
        self.perturb_scale = float(oc.get("perturb_scale", 0.35))
        self.perturb_dur = float(oc.get("perturb_duration_s", 0.4))
        self._perturb = np.zeros(4)
        self._perturb_t = 0.0
        r = rng if rng is not None else np.random.default_rng(0)
        pat = getattr(plan, "pattern", {}) or {}
        base = float(pat.get("load_full_ratio", 0.75)) * sim.capacity if "load_full_ratio" in pat \
            else float(oc.get("load_full_m3", 2.4))
        self.carry_clear = float(pat.get("carry_clearance_m", 0.02))
        jit = float(oc.get("load_full_jitter", 0.2))
        self.load_full = float(np.clip(base * r.uniform(1.0 - jit, 1.0 + jit),
                                       0.8, 0.95 * sim.capacity))
        self.carry_speed = float(oc.get("carry_speed", 0.6))
        self.push_speed = float(oc.get("push_speed", 0.5))
        self.rng = np.random.default_rng(int(cfg.get("train.seed", 0)) + 991)
        self.phase = Phase.APPROACH
        self.cycle = 0
        self.loads = 0
        self.target = None
        self._was_dumping = False
        self._retarget()

    # ---------------------------------------------------------------- helpers
    def _retarget(self) -> None:
        tgt = self.plan.next_target(self.sim.terrain)
        if tgt is None:
            u = 0.5 * sum(self.plan.u_range)
            x, y = (float(a) for a in self.plan.to_world(u, 0.0))
            tgt = (x, y, self.plan.target_z(self.sim.terrain, x, y))
        self.target = tgt

    def _local(self):
        st = self.sim.state
        u, v = self.plan.to_local(st.x, st.y)
        return float(u), float(v)

    def _heading_err(self) -> float:
        """Heading error to the push direction; the machine faces forward in every phase."""
        return _wrap180(self.plan.heading_deg - self.sim.state.heading_deg)

    def _lane_v(self) -> float:
        tx, ty, _ = self.target
        return self.plan.lane_v(self.plan.lane_of(tx, ty))

    def start_u(self) -> float:
        """Blade-edge position a pass starts from."""
        pl = self.plan
        if pl.is_fill:
            return pl.source_u - pl.source_length_m / 2.0 - 1.0
        return pl.u_start

    # ---------------------------------------------------- phase inference (from state)
    def infer_phase(self) -> Phase:
        """Phase from the current state only. Travel direction is part of the state, so a
        reverse leg continues to the start without an internal latch."""
        st = self.sim.state
        pl = self.plan
        self._retarget()
        u, v = self._local()
        tu, _ = (float(a) for a in pl.to_local(self.target[0], self.target[1]))
        lo, hi = pl.u_range
        load = st.blade_load_m3
        full = load >= self.load_full
        empty = load < 0.12
        aligned = abs(self._heading_err()) < 12.0 and abs(v - self._lane_v()) < 0.9
        edge_u = u + self.sim.blade_off
        reversing = st.speed < -0.15
        start = self.start_u()

        if pl.is_fill:
            src = pl.source_u
            src_lo = src - pl.source_length_m / 2.0
            src_hi = src + pl.source_length_m / 2.0
            if reversing and edge_u > start + 0.5:
                return Phase.REVERSE                       # back to the start, leftover load and all
            if empty:
                if aligned and edge_u <= src_lo + 0.8:
                    return Phase.LOAD                      # entering the stockpile
                if aligned and st.speed > 0.0 and edge_u < src_hi:
                    return Phase.LOAD                      # still cutting into it
                return Phase.REVERSE
            if not aligned:
                return Phase.REVERSE
            if edge_u < src_hi and not full:
                return Phase.LOAD
            if edge_u > hi + 0.3:
                return Phase.REVERSE                       # nothing can be placed past the end
            if edge_u < tu - 0.6:
                return Phase.CARRY
            return Phase.SPREAD

        # cut task
        if edge_u > hi + 0.2:
            return Phase.DUMP if load > 0.15 else Phase.REVERSE
        if empty and reversing and edge_u > start + 0.5:
            return Phase.REVERSE
        if not aligned:
            return Phase.REVERSE
        if full:
            return Phase.CARRY
        if edge_u < tu - 1.0:
            return Phase.APPROACH
        return Phase.PUSH

    # ---------------------------------------------------------------- commands
    def act(self, dt: float) -> np.ndarray:
        st = self.sim.state
        pl = self.plan
        T = self.sim.terrain
        ph = self.infer_phase()
        if ph is Phase.DUMP or ph is Phase.SPREAD:
            self._was_dumping = True
        elif self._was_dumping and ph in (Phase.REVERSE, Phase.APPROACH):
            self._was_dumping = False
            self.cycle += 1
            self.loads += 1
        self.phase = ph

        u, v = self._local()
        lane_v = self._lane_v()
        ex, ey, ez = (float(q) for q in st.edge_world)
        ground = T.elevation_at(ex, ey)
        edge_u = u + self.sim.blade_off
        tz = float(self.target[2])
        a = np.zeros(4)                 # steer, travel, tilt, lift

        def steer_to_lane(reverse: bool) -> float:
            herr = self._heading_err()
            lat = lane_v - v
            # Steer toward the lane centre and the lane heading. In reverse the
            # lateral correction changes sign because the rear leads.
            s = _p(herr, 18.0) + (-1.0 if reverse else 1.0) * _p(lat, 1.0)
            return float(np.clip(s, -1.0, 1.0))

        def lift_to(z_edge: float, scale: float = 0.12) -> float:
            return _p(z_edge - ez, scale)

        if ph is Phase.REVERSE:
            lat_err = abs(lane_v - v)
            start_u = self.start_u() - 5.0 * min(1.0, lat_err / 1.2)
            a[1] = -_p(edge_u - start_u, 3.0) if edge_u > start_u else 0.3
            a[1] = min(a[1], -0.3) if edge_u > start_u + 0.3 else a[1]
            a[0] = steer_to_lane(reverse=a[1] < 0.0)      # creeping forward at the start steers normally
            a[3] = lift_to(ground + 0.45, 0.2)
        elif ph is Phase.APPROACH:
            a[1] = 0.7
            a[0] = steer_to_lane(False)
            a[3] = lift_to(ground + 0.0, 0.15)                   # edge on the ground, ready to bite
        elif ph is Phase.LOAD:
            a[1] = self.push_speed
            a[0] = steer_to_lane(False)
            a[3] = lift_to(T.original_at(ex, ey) + 0.02, 0.12)   # cut the stockpile down to grade
        elif ph is Phase.PUSH:
            a[1] = self.push_speed
            a[0] = steer_to_lane(False)
            # One layer per pass: the uncut ground just ahead minus the lift, never below the plan
            gx, gy = self.sim.ahead(self.sim.blade_off + 0.8)
            z_cut = max(pl.target_z(T, ex, ey), T.elevation_at(gx, gy) - pl.lift_thickness_m)
            a[3] = lift_to(z_cut, 0.10)
        elif ph is Phase.CARRY:
            a[1] = self.carry_speed
            a[0] = steer_to_lane(False)
            carry_z = ground + self.carry_clear if not pl.is_fill else max(ground, tz) + self.carry_clear
            a[3] = lift_to(carry_z, 0.12)
        elif ph is Phase.SPREAD:
            a[1] = self.push_speed
            a[0] = steer_to_lane(False)
            a[3] = lift_to(tz, 0.08)                             # material flows out up to the target
        elif ph is Phase.DUMP:
            a[1] = self.carry_speed
            a[0] = steer_to_lane(False)
            a[3] = lift_to(ground + 0.45, 0.25)

        a = a * self.gain + self.rng.normal(0.0, self.noise, size=4)
        if self._perturb_t > 0.0:
            self._perturb_t -= dt
            a = a + self._perturb
        elif self.perturb_p > 0.0 and self.rng.random() < self.perturb_p * dt * 50:
            self._perturb = self.rng.normal(0.0, self.perturb_scale, size=4)
            self._perturb_t = self.perturb_dur
        return np.clip(a, -1.0, 1.0)

    def info(self) -> dict:
        return {
            "phase": self.phase.value,
            "phase_idx": PHASE_IDX[self.phase.value],
            "cycle": self.cycle,
            "loads": self.loads,
            "target": None if self.target is None else [round(float(q), 2) for q in self.target],
        }


def _p(err: float, scale: float) -> float:
    return float(np.clip(err / scale, -1.0, 1.0))


def _wrap180(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0
