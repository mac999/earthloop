"""Skilled-operator policy: the source of training labels (joystick CAN commands).

A **reactive** controller. It does not latch the work phase internally; each step
it re-infers the phase from the current observation.

    Soil in bucket? ──yes──▶ Lifted enough? ──no──▶ LIFT     (raise boom)
          │                       │yes
          │                       ▼
          │                  Over truck bed? ──no──▶ SWING    (swing to truck)
          │                       │yes
          │                       ▼
          │                  DUMP                              (open bucket to load)
          │
          └──no──▶ At target bearing? ──no──▶ RETURN   (back to dig area)
                          │yes
                          ▼
                     Above ground? ──yes──▶ APPROACH
                          │no
                          ▼
                     Deep enough? ──no──▶ PENETRATE
                          │yes
                          ▼
                     DRAG                               (pull arm to cut)

This is for DAgger. With a latched phase, asking the teacher "what now?" in a state
the policy led it to would give wrong labels, because its internal phase disagrees
with the actual situation. Re-reading the phase from observations every step gives
consistent answers from any state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..kinematics import LinkGeometry, planar_chain


class Phase(str, Enum):
    APPROACH = "approach"
    PENETRATE = "penetrate"
    DRAG = "drag"
    LIFT = "lift"
    SWING = "swing"
    DUMP = "dump"
    RETURN = "return"


PHASES = list(Phase)
PHASE_IDX = {p.value: i for i, p in enumerate(PHASES)}


@dataclass
class OperatorTarget:
    x: float
    y: float
    z: float


class ScriptedOperator:
    """Cycle that sweeps and cuts the plan sector and loads the soil into the nearby truck."""

    def __init__(self, cfg, sim, plan=None, rng=None, truck=None):
        self.cfg = cfg
        self.sim = sim
        self.plan = plan
        self.truck = truck
        oc = cfg.section("simulation.operator")
        self.noise = float(oc.get("noise", 0.08))
        self.gain = 1.0 if oc.get("style", "skilled") == "skilled" else 0.65
        self.perturb_p = float(oc.get("perturb_probability", 0.0))
        self.perturb_scale = float(oc.get("perturb_scale", 0.4))
        self.perturb_dur = float(oc.get("perturb_duration_s", 0.4))
        self._perturb = np.zeros(4)
        self._perturb_t = 0.0

        self.geo = LinkGeometry.from_config(cfg)
        self.capacity = float(cfg.get("machine.bucket_capacity_m3", 1.0))
        # Randomize the payload that triggers loading per episode. A fixed value cuts the
        # payload distribution off sharply there, so digging slightly more pushes
        # observations out of distribution (the policy did freeze saturated at 1.0 m³).
        pat = getattr(plan, "pattern", {}) or {}
        base = float(pat.get("load_min_m3", oc.get("load_min_m3", 0.70)))
        jit = float(oc.get("load_min_jitter", 0.25))
        r = rng if rng is not None else np.random.default_rng(0)
        self.load_min = float(np.clip(base * r.uniform(1.0 - jit, 1.0 + jit),
                                      0.45, 0.96 * self.capacity))
        self.lift_clear = float(oc.get("lift_clearance_m", 0.9))
        # If one stroke does not fill the bucket, go to the next pass instead of lifting.
        # With thin lifts it is normal for one bucket to take 2-3 passes.
        self.inner_stop = (plan.radius_inner_m if plan else 4.5) + 0.15
        self.outer_m = plan.radius_outer_m if plan else 7.5
        self.stroke_m = float(pat.get("stroke_m", oc.get("stroke_m", 2.5)))
        self._arm_prev = 0.0
        # Cut thickness per pass = lift thickness. Biting deeper increases overdig and
        # the plan surface does not come down layer by layer.
        self.cut_depth = float(min(0.25, max(0.10,
                              (plan.lift_thickness_m if plan else 0.15))))
        self.phase = Phase.APPROACH
        self.cycle = 0
        self.loads = 0
        self.target: OperatorTarget | None = None
        self._was_dumping = False
        self._retarget()

    # ---------------------------------------------------------------- targets
    def _retarget(self) -> None:
        tgt = self.plan.next_target(self.sim.terrain) if self.plan else None
        if tgt is None:
            r = 6.0
            a = (self.plan.sector_center_deg if self.plan else 0.0)
            x, y = r * math.cos(math.radians(a)), r * math.sin(math.radians(a))
            tgt = (x, y, self.sim.terrain.elevation_at(x, y) - 0.2)
        self.target = OperatorTarget(*tgt)

    def start_radius(self, target_r: float) -> float:
        """Radius to start a pass from: slightly outside the target cell."""
        return float(min(self.outer_m, target_r + 0.7))

    # ------------------------------------------------------- phase inference (from observations)
    def infer_phase(self) -> Phase:
        st = self.sim.state
        tip = st.tip_world
        T = self.sim.terrain
        ground = T.elevation_at(float(tip[0]), float(tip[1]))
        fill = st.bucket_fill_m3
        tz = float(tip[2])

        full = fill >= min(self.load_min, 0.92 * self.capacity)
        if self.truck is not None:
            over_bed = self.truck.can_receive(tip, clearance=0.2)
            # Once over the bed, keep dumping **until empty**. Using the same threshold to
            # start loading (full?) and to keep dumping (anything left?) releases after the
            # first spoonful, and the rest is carried away and spilled.
            if over_bed and fill > 0.02:
                return Phase.DUMP
            if full:
                if tz < self.truck.rim_z + self.lift_clear:
                    return Phase.LIFT
                return Phase.SWING

        # Not full yet -> digging side
        self._retarget()
        tgt = self.target
        tb = math.degrees(math.atan2(tgt.y, tgt.x))
        swing_err = _wrap180(tb - st.joints.swing)
        if abs(swing_err) > 7.0:
            return Phase.RETURN
        cur_r = float(math.hypot(float(tip[0]), float(tip[1])))
        # Limit each stroke to 2.5 m, as in real work. Dragging all the way to the inner
        # radius every time digs only the inside deep and the plan does not come down evenly.
        tgt_r = float(math.hypot(tgt.x, tgt.y))
        stroke_end = max(self.inner_stop, tgt_r - self.stroke_m)
        start_r = self.start_radius(tgt_r)

        # Decide "already engaged?" from observations; this line matters. Splitting phases
        # by radius alone alternates approach/drag every tick at the stroke-end boundary and
        # scrapes in place; that is why work nearly stopped after t~100 (0.17 m³ in 50 s).
        # If the bucket is engaged, drag to the end; otherwise move to the engagement point.
        engaged = (ground - tz) >= self.cut_depth * 0.5
        if engaged and cur_r > stroke_end:
            return Phase.DRAG
        if cur_r <= stroke_end:
            return Phase.APPROACH
        if abs(cur_r - start_r) > 0.6:
            return Phase.APPROACH          # not at the engagement point yet
        if tz > ground + 0.28:
            return Phase.APPROACH
        return Phase.PENETRATE

    # ---------------------------------------------------------------- commands
    def act(self, dt: float) -> np.ndarray:
        st = self.sim.state
        j = st.joints
        tip = st.tip_world
        T = self.sim.terrain
        ground = T.elevation_at(float(tip[0]), float(tip[1]))
        cur_r = float(planar_chain(self.geo, j)["tip"][0])

        ph = self.infer_phase()
        if ph is Phase.DUMP:
            self._was_dumping = True
        elif self._was_dumping and ph in (Phase.RETURN, Phase.APPROACH):
            self._was_dumping = False
            self.cycle += 1
            self.loads += 1
        self.phase = ph

        a = np.zeros(4)            # swing, arm, bucket, boom
        tgt = self.target

        carrying = st.bucket_fill_m3 > 0.01
        if ph is Phase.RETURN:
            tb = math.degrees(math.atan2(tgt.y, tgt.x))
            a[0] = _p(_wrap180(tb - j.swing), 14.0)
            # Carrying soil: curl the bucket first (so it does not spill on the way)
            a[2] = -1.0 if carrying and j.bucket > -100.0 else _p(-115.0 - j.bucket, 45.0)
            a[3] = _p((ground + 0.8) - float(tip[2]), 1.2)
            a[1] = _p(math.hypot(tgt.x, tgt.y) - cur_r, 2.2) * 0.6

        elif ph is Phase.APPROACH:
            # Engage slightly outside the target cell to get a longer stroke.
            start_r = self.start_radius(float(math.hypot(tgt.x, tgt.y)))
            tb = math.degrees(math.atan2(tgt.y, tgt.x))
            a[0] = _p(_wrap180(tb - j.swing), 10.0)
            a[2] = -1.0 if carrying and j.bucket > -100.0 else _p(-118.0 - j.bucket, 40.0)
            dr = start_r - cur_r
            if float(tip[2]) < ground + 0.30 and dr > 0.25:
                a[3] = 0.9              # lift off the ground first
                a[1] = 0.15
            else:
                a[1] = _p(dr, 1.5)
                # If the arm alone cannot reach the radius, extend with the boom (lowering it moves out)
                arm_stuck = abs(dr) > 0.4 and abs(j.arm - self._arm_prev) < 0.05
                a[3] = _p(-dr, 1.4) if arm_stuck else \
                    _p((ground + 0.20) - float(tip[2]), 0.8)
            self._arm_prev = j.arm

        elif ph is Phase.PENETRATE:
            a[3] = -0.80
            a[2] = 0.30
            a[1] = 0.10

        elif ph is Phase.DRAG:
            pen = ground - float(tip[2])
            a[1] = -0.88                                   # pull arm (main cut)
            a[3] = _p(self.cut_depth - pen, 0.18) * -0.55
            a[2] = 0.18
            if self.plan is not None:                      # never go below the design surface
                floor = self.plan.target_z(T, float(tip[0]), float(tip[1]))
                if float(tip[2]) < floor + 0.03:
                    a[3] = max(a[3], _p((floor + 0.06) - float(tip[2]), 0.12))

        elif ph is Phase.LIFT:
            a[3] = 0.90                                    # raise boom
            a[2] = -0.85                                   # curl bucket to avoid spilling
            a[1] = -0.20

        elif ph is Phase.SWING:
            tb = self.truck.bearing_deg() if self.truck else 55.0
            a[0] = _p(_wrap180(tb - j.swing), 13.0)
            a[3] = _p((self.truck.rim_z + 1.3) - float(tip[2]), 1.0) if self.truck else 0.2
            # Opening the bucket pushes the tip out by 1 m or more, so stop that much short.
            # Otherwise the tip overshoots the bed when opening and spills on the ground.
            a[1] = _p((self.truck.range_m() - 0.9 if self.truck else 7.0) - cur_r, 2.0)
            a[2] = _p(-135.0 - j.bucket, 50.0)

        elif ph is Phase.DUMP:
            # Leaving the bed while dumping spills. Hold swing and arm so the bucket opens
            # only while held over the bed.
            a[2] = 0.55                                    # extend slowly
            if self.truck is not None:
                a[0] = _p(_wrap180(self.truck.bearing_deg() - j.swing), 9.0) * 0.5
                a[1] = _p((self.truck.range_m() - 0.4) - cur_r, 1.0)
            else:
                a[1] = 0.0
            a[3] = 0.0

        a = a * self.gain + np.random.default_rng().normal(0.0, 0.0, 4)
        a = a + _noise(self, 4)

        if self._perturb_t > 0.0:
            self._perturb_t -= dt
            a = a + self._perturb
        elif self.perturb_p > 0.0 and _rng(self).random() < self.perturb_p * dt * 50:
            self._perturb = _rng(self).normal(0.0, self.perturb_scale, size=4)
            self._perturb_t = self.perturb_dur
        return np.clip(a, -1.0, 1.0)

    # -------------------------------------------------------------- status report
    def info(self) -> dict:
        return {
            "phase": self.phase.value,
            "phase_idx": PHASE_IDX[self.phase.value],
            "cycle": self.cycle,
            "loads": self.loads,
            "target": None if self.target is None else
                      [round(self.target.x, 2), round(self.target.y, 2), round(self.target.z, 2)],
        }


# ─────────────────────────────────────────────────────────────── helpers
_RNGS: dict[int, np.random.Generator] = {}


def _rng(op) -> np.random.Generator:
    k = id(op)
    if k not in _RNGS:
        _RNGS[k] = np.random.default_rng(int(op.cfg.get("train.seed", 0)) + 991)
    return _RNGS[k]


def _noise(op, n: int) -> np.ndarray:
    return _rng(op).normal(0.0, op.noise, size=n)


def _p(err: float, scale: float) -> float:
    """Proportional control: normalize the error by scale and clip to -1..1."""
    return float(np.clip(err / scale, -1.0, 1.0))


def _wrap180(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0
