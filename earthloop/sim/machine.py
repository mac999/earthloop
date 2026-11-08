"""Excavator physics simulator (synthetic data generator).

A low-order stand-in for the real machine. The goal is not accurate dynamics but
plausible **signal shapes** for the E2E pipeline (joint angles, rates, hydraulic
pressure, bucket payload, soil resistance).

Controls follow the ISO pattern:
    joy_left_x  -> swing
    joy_left_y  -> arm
    joy_right_x -> bucket
    joy_right_y -> boom
Each value is in -1..+1 and becomes joint velocity through a first-order pilot-valve lag.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..kinematics import (
    D2R,
    JointState,
    LinkGeometry,
    absolute_link_angles,
    bucket_tip,
    clamp_joints,
    planar_chain,
)
from ..soil import Resistance

ACTION_KEYS = ("joy_left_x", "joy_left_y", "joy_right_x", "joy_right_y")


@dataclass
class MachineState:
    joints: JointState = field(default_factory=JointState)
    rates: np.ndarray = field(default_factory=lambda: np.zeros(4))      # deg/s
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(4))        # -1..1 (after lag)
    bucket_fill_m3: float = 0.0
    soil_resistance_kn: float = 0.0
    pressures_bar: dict = field(default_factory=dict)
    engine_rpm: float = 1500.0
    pilot_pressure_bar: float = 0.0
    tip_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    depth_to_target_m: float = 0.0
    dug_volume_m3: float = 0.0
    t: float = 0.0
    # Cost counters: engine energy, fuel and time spent working
    energy_kj: float = 0.0
    fuel_l: float = 0.0
    work_s: float = 0.0
    # Undercarriage pose (fixed for the excavator) and the LiDAR mount frame heading
    body_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    body_heading_deg: float = 0.0

    @property
    def sensor_heading_deg(self) -> float:
        return self.joints.swing


class ExcavatorSim:
    """Excavator state simulator that interacts with the terrain."""

    def __init__(self, cfg, terrain, rng: np.random.Generator | None = None,
                 joints=None):
        self.cfg = cfg
        self.terrain = terrain
        self.rng = rng or np.random.default_rng(int(cfg.get("train.seed", 0)))
        self.geo = LinkGeometry.from_config(cfg)
        self.limits = cfg.require("machine.joint_limits_deg")
        self.rate_limits = cfg.require("machine.joint_rate_limits_deg_s")
        self.capacity = float(cfg.get("machine.bucket_capacity_m3", 1.0))
        self.tip_offset = cfg.section("calibration.bucket_tip_offset_m")
        soil = cfg.section("simulation.soil")
        self.soil_density = float(soil.get("density_kg_m3", 1800))
        self.cohesion = float(soil.get("cohesion_kpa", 10.0))
        self.lag_s = float(cfg.get("simulation.operator.reaction_lag_s", 0.15))
        # Tool-soil resistance (FEE or the legacy law) for a 1.0 m bucket at a 60 deg rake
        self.resist = Resistance(cfg, tool_rake_deg=60.0, tool_width_m=1.0)
        eng = cfg.section("machine.engine")
        self.idle_kw = float(eng.get("idle_kw", 12.0))
        self.sfc = float(eng.get("sfc_l_per_kwh", 0.22))
        self.pump_flow = float(eng.get("pump_flow_l_min", 240.0)) / 60000.0     # m³/s at full demand
        self.state = MachineState(joints=joints or JointState())
        # Design-surface (plan floor) protection. This is built into commercial machine
        # control and the autonomy layer sits on top, so the simulator enforces it here too.
        self.design_floor = None
        self.truck = None
        self.spilled_m3 = 0.0
        self._sync_derived()

    def set_truck(self, truck) -> None:
        """Loading target. Dumping moves soil into the bed instead of deleting it."""
        self.truck = truck

    def set_design_surface(self, fn) -> None:
        """fn(x, y) -> design-surface elevation or None. None disables protection."""
        self.design_floor = fn

    # ---------------------------------------------------------------- reset
    def reset(self, joints: JointState | None = None) -> MachineState:
        self.state = MachineState(joints=joints or JointState())
        self._sync_derived()
        return self.state

    # ----------------------------------------------------------------- step
    def step(self, action, dt: float, target_z: float | None = None) -> MachineState:
        st = self.state
        a = np.clip(np.asarray(action, float).reshape(4), -1.0, 1.0)

        # First-order pilot-valve lag
        alpha = 1.0 - math.exp(-dt / max(self.lag_s, 1e-3))
        st.cmd = st.cmd + alpha * (a - st.cmd)

        rl = np.array([
            self.rate_limits["swing"], self.rate_limits["arm"],
            self.rate_limits["bucket"], self.rate_limits["boom"],
        ], float)
        # cmd order (swing, arm, bucket, boom) -> joint order (swing, boom, arm, bucket)
        raw = st.cmd * rl
        rates = np.array([raw[0], raw[3], raw[1], raw[2]], float)

        # High soil resistance slows the joints
        resist_factor = 1.0 / (1.0 + 0.012 * st.soil_resistance_kn)
        rates[1:] *= resist_factor
        st.rates = rates

        j = st.joints.as_array() + rates * dt
        st.joints = clamp_joints(JointState.from_array(j), self.limits)

        self._sync_derived()
        self._interact(dt)

        if target_z is not None:
            st.depth_to_target_m = float(st.tip_world[2] - target_z)

        act = float(np.clip(np.abs(st.cmd).max(), 0, 1))
        st.engine_rpm = 1500.0 + 420.0 * act + self.rng.normal(0, 8.0)
        st.pilot_pressure_bar = 5.0 + 33.0 * act
        # Engine power = hydraulic power (pump pressure x flow demand) + idle; fuel from specific consumption
        p_kw = st.pressures_bar.get("p_pump", 0.0) * 1e5 * self.pump_flow * act / 1000.0 + self.idle_kw
        st.energy_kj += p_kw * dt
        st.fuel_l += p_kw * self.sfc / 3600.0 * dt
        st.work_s += dt if act > 0.1 else 0.0
        st.t += dt
        return st

    # ------------------------------------------------------------- internals
    def _sync_derived(self) -> None:
        st = self.state
        st.tip_world = bucket_tip(self.geo, st.joints, self.tip_offset)

    def _interact(self, dt: float) -> None:
        """Bucket-ground contact: update resistance and payload from penetration depth."""
        st = self.state
        tx, ty, tz = (float(v) for v in st.tip_world)
        ground = self.terrain.elevation_at(tx, ty)
        pen = ground - tz                       # depth below the ground surface (m)
        hardness = self.terrain.hardness_at(tx, ty)

        tip_speed = float(np.linalg.norm(self._tip_velocity()))
        if pen > 0.0:
            if self.resist.model == "fee":
                st.soil_resistance_kn = self.resist.fee_force_kn(min(pen, 0.6), tip_speed, hardness=hardness)
            else:
                width = 1.0                          # assumed bucket width (m)
                # Legacy law: cross-section x (cohesion + hardness) x speed factor
                area = min(pen, 0.6) * width
                resist = area * (self.cohesion + 48.0 * hardness) * (0.6 + 0.9 * min(tip_speed / 1.2, 1.5))
                st.soil_resistance_kn = float(resist)

            if tip_speed > 0.05 and st.bucket_fill_m3 < self.capacity:
                radius = 0.55
                depth = min(pen, 0.18) * min(1.0, tip_speed / 0.8) * dt * 4.0
                floor = self.design_floor(tx, ty) if self.design_floor else None
                removed = self.terrain.excavate(tx, ty, radius, depth, floor_z=floor)
                gained = min(removed * 0.85, self.capacity - st.bucket_fill_m3)
                st.bucket_fill_m3 += gained
                st.dug_volume_m3 += removed
        else:
            st.soil_resistance_kn = max(0.0, st.soil_resistance_kn - 60.0 * dt)

        # Dumping: raise the bucket and open it relative to the arm. Using the absolute
        # (gravity-referenced) angle is unreachable within joint limits, so it never empties.
        if st.joints.bucket > -72.0 and st.bucket_fill_m3 > 0.0:
            # Dump rate scales with how far the bucket is opened. Dumping at full rate as soon
            # as the threshold is crossed loses a whole bucket in the 0.2 s it takes to curl
            # back (most of the spillage came from this).
            openness = min(1.0, (st.joints.bucket + 72.0) / 50.0)
            rate = 2.4 * openness
            over_truck = (self.truck is not None
                          and self.truck.can_receive(st.tip_world, clearance=0.15))
            if over_truck:
                out = min(st.bucket_fill_m3, rate * dt)
                st.bucket_fill_m3 -= out
                self.truck.accept(out)                 # transfer to the truck bed
            elif tz > ground + 0.8:
                out = min(st.bucket_fill_m3, rate * dt)
                st.bucket_fill_m3 -= out
                self.spilled_m3 += out                 # spilled outside the truck

        st.pressures_bar = self._pressures()

    def _tip_velocity(self) -> np.ndarray:
        """Bucket tip velocity by numerical differentiation."""
        st = self.state
        eps = 1e-3
        j1 = JointState.from_array(st.joints.as_array() + st.rates * eps)
        p0 = bucket_tip(self.geo, st.joints, self.tip_offset)
        p1 = bucket_tip(self.geo, j1, self.tip_offset)
        return (p1 - p0) / eps

    def _pressures(self) -> dict:
        """Approximate hydraulic pressures from load and dig resistance."""
        st = self.state
        chain = planar_chain(self.geo, st.joints)
        reach = float(chain["tip"][0])
        payload_kn = st.bucket_fill_m3 * self.soil_density * 9.81e-3
        # Longer moment arm raises boom head pressure
        boom_head = 85.0 + 13.0 * reach + 6.5 * payload_kn + 0.55 * st.soil_resistance_kn
        arm_head = 60.0 + 0.95 * st.soil_resistance_kn + 4.0 * payload_kn \
            + 40.0 * abs(float(st.cmd[1]))
        bkt_head = 55.0 + 1.15 * st.soil_resistance_kn + 48.0 * abs(float(st.cmd[2]))
        pump = max(boom_head, arm_head, bkt_head) + 22.0
        noise = {k: float(self.rng.normal(0, v)) for k, v in
                 (("b", 1.2), ("a", 1.2), ("k", 1.5), ("p", 2.0))}
        return {
            "p_boom_head": float(np.clip(boom_head + noise["b"], 0, 350)),
            "p_boom_rod": float(np.clip(boom_head * 0.38 + noise["b"], 0, 350)),
            "p_arm_head": float(np.clip(arm_head + noise["a"], 0, 350)),
            "p_arm_rod": float(np.clip(arm_head * 0.42 + noise["a"], 0, 350)),
            "p_bkt_head": float(np.clip(bkt_head + noise["k"], 0, 350)),
            "p_pump": float(np.clip(pump + noise["p"], 0, 380)),
        }

    # ------------------------------------------------------------- observation vector
    def observation(self, target_z: float | None = None) -> dict:
        st = self.state
        j = st.joints
        p = st.pressures_bar or self._pressures()
        tz = float(st.tip_world[2])
        ground = self.terrain.elevation_at(float(st.tip_world[0]), float(st.tip_world[1]))
        depth_to_target = (tz - target_z) if target_z is not None else (tz - ground)
        return {
            "swing_deg": j.swing, "boom_deg": j.boom, "arm_deg": j.arm, "bucket_deg": j.bucket,
            "swing_rate": float(st.rates[0]), "boom_rate": float(st.rates[1]),
            "arm_rate": float(st.rates[2]), "bucket_rate": float(st.rates[3]),
            "p_boom_head": p["p_boom_head"], "p_arm_head": p["p_arm_head"],
            "p_bkt_head": p["p_bkt_head"], "p_pump": p["p_pump"],
            "tip_x": float(st.tip_world[0]), "tip_y": float(st.tip_world[1]), "tip_z": tz,
            "depth_to_target": float(depth_to_target),
            "soil_resistance": st.soil_resistance_kn,
            "bucket_fill": st.bucket_fill_m3,
        }
