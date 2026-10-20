"""Loading-phase planner, splitting the work with the learned policy.

Digging (in contact with material, with resistance changing every instant) is what
the learned model does well. **Carrying a full bucket over the truck bed and dumping**
is different: the target pose is known from survey, there is no resistance, and
success is decided at the tens-of-cm level. Behavior cloning learns this expensively
and still misses often; the policy in this repo digs at teacher level (4.56 vs.
4.28 m³ cut) but hit the bed only 22% of the time.

So the work is split the way commercial autonomous excavators do it:

    bucket empty ─────────▶ learned policy (adaptive control)
    bucket full  ─────────▶ planner (lift, swing, dump)

This matches the role split in the proposal (A1/A2 adaptive control policy learning,
C2 work planning), and this experiment supports that split.

The planner uses only what the machine knows: joint angles, bucket tip position,
payload estimate, and the truck pose shared via survey/V2X.
"""
from __future__ import annotations

import math

import numpy as np


class LoadingPlanner:
    """Handles only the phase of carrying a full bucket to the truck bed and dumping it."""

    def __init__(self, cfg, truck, geo):
        oc = cfg.section("simulation.operator")
        self.truck = truck
        self.geo = geo
        self.capacity = float(cfg.get("machine.bucket_capacity_m3", 1.0))
        self.engage = float(cfg.get("deploy.hybrid_loading_engage_m3", 0.55))
        self.release = float(cfg.get("deploy.hybrid_loading_release_m3", 0.02))
        self.lift_clear = float(oc.get("lift_clearance_m", 0.9))
        self.active = False
        self.phase = "idle"

    # ---------------------------------------------------------------- decision
    def should_drive(self, fill: float, tip) -> bool:
        """Whether the planner should drive this phase now (decided from observations only)."""
        if self.truck is None:
            return False
        over = self.truck.can_receive(tip, clearance=0.2)
        if over and fill > self.release:
            self.active = True
        elif fill >= min(self.engage, 0.92 * self.capacity):
            self.active = True
        elif fill <= self.release:
            self.active = False
        return self.active

    # ---------------------------------------------------------------- commands
    def act(self, joints, tip, fill: float) -> np.ndarray:
        tk = self.truck
        a = np.zeros(4)
        tz = float(tip[2])
        cur_r = float(math.hypot(float(tip[0]), float(tip[1])))
        over = tk.can_receive(tip, clearance=0.2)

        if over and fill > self.release:
            self.phase = "dump"
            a[2] = 0.55                                   # extend slowly
            a[0] = _p(_wrap180(tk.bearing_deg() - joints.swing), 9.0) * 0.5
            a[1] = _p((tk.range_m() - 0.4) - cur_r, 1.0)
            a[3] = 0.0
        elif tz < tk.rim_z + self.lift_clear:
            self.phase = "lift"
            a[3] = 0.90                                   # raise boom
            a[2] = -0.85                                  # curl bucket
            a[1] = -0.20
        else:
            self.phase = "swing"
            a[0] = _p(_wrap180(tk.bearing_deg() - joints.swing), 13.0)
            a[3] = _p((tk.rim_z + 1.3) - tz, 1.0)
            a[1] = _p((tk.range_m() - 0.9) - cur_r, 2.0)
            a[2] = _p(-135.0 - joints.bucket, 50.0)
        return np.clip(a, -1.0, 1.0)


def _p(err: float, scale: float) -> float:
    return float(np.clip(err / scale, -1.0, 1.0))


def _wrap180(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


class StallRecovery:
    """Stall detection and recovery.

    The learned policy occasionally freezes in a **do-nothing pose**. This happened on
    1 of 10 unseen terrains: hovering in the air with arm pulled in and boom raised,
    cutting 0.00 m³ in 240 s.

    That root cause was found and fixed (the truck occluded the residual map and one
    surface token hit 639 sigma; see README). While the cause was present, the policy
    froze again no matter how often this recovered it. Now it remains as a **safety net**
    for rare unexpected stalls.

    A real machine would not leave such a state alone: if work volume stops growing for
    a while, it is treated as a stall and the planner steps in and returns the bucket
    to the dig point. This **guards at the deployment layer** instead of changing the
    model, and turns a silent failure into a visible event.
    """

    def __init__(self, cfg, plan, geo):
        d = cfg.section("deploy")
        self.plan = plan
        self.geo = geo
        self.window_s = float(d.get("stall_window_s", 20.0))
        self.min_progress = float(d.get("stall_min_progress_m3", 0.02))
        self.max_s = float(d.get("stall_recover_max_s", 25.0))
        self.exit_fill = 0.9 * float(d.get("hybrid_loading_engage_m3", 0.55))
        self.active = False
        self.count = 0
        self.phase = "idle"
        self._t0 = None
        self._dug0 = None
        self._since = 0.0

    def update(self, t: float, dug_m3: float, fill_m3: float,
               tip, target) -> bool:
        """Check for a stall. True means the planner should take over."""
        if self._t0 is None:
            self._t0, self._dug0 = t, dug_m3
        if self.active:
            # Keep control until the bucket holds **enough** soil. Handing back after a
            # small bite let the policy freeze in the same spot again: 6 interventions
            # and only 0.15 m³ cut. With a full bucket the loading planner takes over, and
            # the policy restarts from a normal state after dumping.
            if fill_m3 >= self.exit_fill or (t - self._since) > self.max_s:
                self.active = False
                self._t0, self._dug0 = t, dug_m3
            return self.active
        if (t - self._t0) >= self.window_s:
            stalled = (dug_m3 - self._dug0) < self.min_progress and fill_m3 < 0.08
            self._t0, self._dug0 = t, dug_m3
            if stalled:
                self.active = True
                self.count += 1
                self._since = t
                return True
        return False

    def act(self, joints, tip, ground_z: float, target,
            cut_depth: float = 0.15) -> np.ndarray:
        """Take the bucket to the dig point and **actually take a scoop**.

        Just setting the pose and handing back makes the policy freeze in the same spot.
        Soil in the bucket brings observations back into the training distribution, since
        non-zero payload is common in the data. So approach, penetrate and drag run to the
        end. Same order as the teacher, using only what the machine knows (joint angles,
        bucket tip position, SLAM ground surface).
        """
        a = np.zeros(4)
        tx, ty = float(target[0]), float(target[1])
        tb = math.degrees(math.atan2(ty, tx))
        tgt_r = float(math.hypot(tx, ty))
        cur_r = float(math.hypot(float(tip[0]), float(tip[1])))
        tz = float(tip[2])
        start_r = min(self.plan.radius_outer_m, tgt_r + 0.7)
        bearing_err = _wrap180(tb - joints.swing)
        pen = ground_z - tz

        a[0] = _p(bearing_err, 11.0)
        if abs(bearing_err) > 8.0 or abs(cur_r - start_r) > 0.6:
            self.phase = "approach"              # above the dig point
            a[2] = _p(-118.0 - joints.bucket, 40.0)
            if tz < ground_z + 0.10:
                # Lift only while stuck in the ground, and **only up to the target height**.
                # A constant lift pins the boom at its limit (58 deg) and the tip never
                # comes down; that was the real reason recovery used to fail.
                a[3] = _p((ground_z + 0.40) - tz, 0.5)
                a[1] = 0.15
            else:
                dr = start_r - cur_r
                a[1] = _p(dr, 1.5)
                # The arm alone cannot reach the radius. Lowering the boom moves out and
                # raising it moves in, so use the boom for large radius errors. The teacher
                # stalled here for the same reason.
                a[3] = (_p(-dr, 1.6) if abs(dr) > 0.8
                        else _p((ground_z + 0.35) - tz, 0.8))
        elif pen < cut_depth * 0.8:
            self.phase = "penetrate"             # bite into the ground
            a[3] = -0.80
            a[2] = 0.30
            a[1] = 0.10
        else:
            self.phase = "drag"                  # drag to fill the bucket
            a[1] = -0.88
            a[3] = _p(cut_depth - pen, 0.18) * -0.55
            a[2] = 0.18
        return np.clip(a, -1.0, 1.0)
