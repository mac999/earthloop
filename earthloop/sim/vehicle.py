"""Tracked / wheeled vehicle base shared by the dozer and the roller.

A low-order stand-in for the machine: first-order pilot-valve lag on the
joystick, acceleration-limited travel, heading from a steering command, body
height and pitch read off the ground under the tracks. Tool-specific physics
(blade, drum) lives in the subclass.

Controls (ISO pattern, each in -1..+1):
    joy_left_x  -> steering (yaw rate, + = left)
    joy_left_y  -> travel (+ forward, - reverse)
    joy_right_x / joy_right_y -> tool axes (subclass)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

ACTION_KEYS = ("joy_left_x", "joy_left_y", "joy_right_x", "joy_right_y")


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0                      # ground contact height under the body centre
    heading_deg: float = 0.0
    pitch_deg: float = 0.0
    speed: float = 0.0                  # m/s along the heading (+ forward)
    yaw_rate: float = 0.0               # deg/s
    slip: float = 0.0                   # (track speed - ground speed) / track speed
    cmd: np.ndarray = field(default_factory=lambda: np.zeros(4))      # -1..1 after lag
    rates: np.ndarray = field(default_factory=lambda: np.zeros(4))    # [speed, yaw_rate, tool1, tool2]
    pressures_bar: dict = field(default_factory=dict)
    engine_rpm: float = 1500.0
    pilot_pressure_bar: float = 0.0
    soil_resistance_kn: float = 0.0
    dug_volume_m3: float = 0.0          # material moved (cut or placed) so far
    t: float = 0.0
    energy_kj: float = 0.0
    fuel_l: float = 0.0
    work_s: float = 0.0

    @property
    def body_xy(self) -> np.ndarray:
        return np.array([self.x, self.y], float)

    @property
    def body_heading_deg(self) -> float:
        return self.heading_deg

    @property
    def sensor_heading_deg(self) -> float:
        return self.heading_deg


class TrackedVehicle:
    """Motion model. Subclasses implement ``_tool_step`` and ``_pressures``."""

    def __init__(self, cfg, terrain, rng: np.random.Generator | None = None, state=None):
        self.cfg = cfg
        self.terrain = terrain
        self.rng = rng or np.random.default_rng(int(cfg.get("train.seed", 0)))
        tr = cfg.section("machine.track")
        self.track_len = float(tr.get("length_m", 3.2))
        self.gauge = float(tr.get("gauge_m", 2.0))
        self.v_max = float(tr.get("max_speed_m_s", 2.0))
        self.v_rev = float(tr.get("reverse_speed_m_s", self.v_max))
        self.yaw_max = float(tr.get("yaw_rate_deg_s", 25.0))
        self.accel = float(tr.get("accel_m_s2", 1.2))
        self.drawbar_kn = float(cfg.get("machine.drawbar_kn", 200.0))
        soil = cfg.section("simulation.soil")
        self.soil_density = float(soil.get("density_kg_m3", 1800))
        self.cohesion = float(soil.get("cohesion_kpa", 10.0))
        self.lag_s = float(cfg.get("simulation.operator.reaction_lag_s", 0.15))
        eng = cfg.section("machine.engine")
        self.idle_kw = float(eng.get("idle_kw", 12.0))
        self.sfc = float(eng.get("sfc_l_per_kwh", 0.22))
        self.pump_flow = float(eng.get("pump_flow_l_min", 120.0)) / 60000.0
        self.drive_eff = float(eng.get("drivetrain_efficiency", 0.8))
        self.mass_t = float(cfg.get("machine.mass_t", 20.0))
        self.state = state or VehicleState()
        self.design_floor = None
        self.design_ceiling = None
        self._sync_pose()

    # ------------------------------------------------------------------ protection
    def set_design_surface(self, floor_fn, ceiling_fn=None) -> None:
        """floor_fn(x, y) -> lowest allowed cut; ceiling_fn(x, y) -> highest allowed fill."""
        self.design_floor = floor_fn
        self.design_ceiling = ceiling_fn

    # ------------------------------------------------------------------ pose
    def _ground_under(self, x: float, y: float, heading_deg: float) -> tuple[float, float]:
        """Mean ground height and pitch (deg, nose up +) under the track footprint."""
        h = math.radians(heading_deg)
        hl = self.track_len / 2.0
        hw = self.gauge / 2.0
        zf, zr = [], []
        for side in (hw, -hw):
            zf.append(self.terrain.elevation_at(x + hl * math.cos(h) - side * math.sin(h),
                                                y + hl * math.sin(h) + side * math.cos(h)))
            zr.append(self.terrain.elevation_at(x - hl * math.cos(h) - side * math.sin(h),
                                                y - hl * math.sin(h) + side * math.cos(h)))
        zf_m, zr_m = float(np.mean(zf)), float(np.mean(zr))
        pitch = math.degrees(math.atan2(zf_m - zr_m, self.track_len))
        return 0.5 * (zf_m + zr_m), pitch

    def _sync_pose(self) -> None:
        st = self.state
        st.z, st.pitch_deg = self._ground_under(st.x, st.y, st.heading_deg)

    # ------------------------------------------------------------------ step
    def step(self, action, dt: float, target_z: float | None = None):
        st = self.state
        a = np.clip(np.asarray(action, float).reshape(-1), -1.0, 1.0)
        if len(a) < 4:
            a = np.concatenate([a, np.zeros(4 - len(a))])      # unused tool axes
        alpha = 1.0 - math.exp(-dt / max(self.lag_s, 1e-3))
        st.cmd = st.cmd + alpha * (a - st.cmd)

        # Travel: acceleration-limited approach to the commanded speed; heavy push
        # resistance slows the tracks and eventually spins them (slip).
        v_cmd = float(st.cmd[1]) * (self.v_max if st.cmd[1] >= 0 else self.v_rev)
        load = min(1.0, st.soil_resistance_kn / max(self.drawbar_kn, 1e-6))
        st.slip = float(max(0.0, load - 0.6) / 0.4) ** 2 if v_cmd > 0 else 0.0
        v_cmd *= (1.0 - 0.75 * load) if v_cmd > 0 else 1.0
        dv = float(np.clip(v_cmd - st.speed, -self.accel * dt, self.accel * dt))
        st.speed += dv
        # Steering: full yaw rate when moving, a slower pivot when stationary
        yaw = float(st.cmd[0]) * self.yaw_max * (0.35 + 0.65 * min(1.0, abs(st.speed) / 0.8))
        st.yaw_rate = yaw
        st.heading_deg = ((st.heading_deg + yaw * dt + 180.0) % 360.0) - 180.0
        h = math.radians(st.heading_deg)
        st.x += st.speed * math.cos(h) * dt
        st.y += st.speed * math.sin(h) * dt
        self._sync_pose()

        tool_rates = self._tool_step(dt, target_z)
        st.rates = np.array([st.speed, st.yaw_rate, *tool_rates], float)
        st.pressures_bar = self._pressures()
        act = float(np.clip(np.abs(st.cmd).max(), 0, 1))
        st.engine_rpm = 1500.0 + 420.0 * act + self.rng.normal(0, 8.0)
        st.pilot_pressure_bar = 5.0 + 33.0 * act
        # Engine power: drawbar (push resistance + rolling) through the drivetrain,
        # tool hydraulics (pump pressure x flow demand), idle. Fuel from specific consumption.
        rolling = 0.08 * self.mass_t * 9.81
        drawbar_kw = (st.soil_resistance_kn + rolling) * abs(st.speed) / self.drive_eff
        tool = float(np.clip(np.abs(st.cmd[2:]).max(), 0, 1)) if len(st.cmd) > 2 else 0.0
        hyd_kw = st.pressures_bar.get("p_pump", 0.0) * 1e5 * self.pump_flow * tool / 1000.0
        p_kw = drawbar_kw + hyd_kw + self.idle_kw
        st.energy_kj += p_kw * dt
        st.fuel_l += p_kw * self.sfc / 3600.0 * dt
        st.work_s += dt if (abs(st.speed) > 0.05 or act > 0.1) else 0.0
        st.t += dt
        return st

    def _tool_step(self, dt: float, target_z) -> tuple[float, float]:
        return (0.0, 0.0)

    def _pressures(self) -> dict:
        return {}

    # ------------------------------------------------------------------ helpers
    def ahead(self, dist: float, lateral: float = 0.0) -> tuple[float, float]:
        """World position ``dist`` ahead of the body centre (lateral + = left)."""
        st = self.state
        h = math.radians(st.heading_deg)
        return (st.x + dist * math.cos(h) - lateral * math.sin(h),
                st.y + dist * math.sin(h) + lateral * math.cos(h))
