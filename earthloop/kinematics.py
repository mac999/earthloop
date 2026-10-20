"""Excavator kinematics and coordinate frames.

Frame (TF) chain
    map → base_link → swing → boom → arm → bucket

The three IMUs on the boom, arm and bucket give **absolute pitch** relative to gravity.
Each reading is a cumulative angle, not a relative joint angle, so joint angles come
from their differences. This is why three IMUs can recover the pose without joint
encoders.

    θ_boom_abs   = IMU_boom
    θ_arm_abs    = IMU_arm      →  θ_arm   = θ_arm_abs - θ_boom_abs
    θ_bucket_abs = IMU_bucket   →  θ_bucket = θ_bucket_abs - θ_arm_abs

Swing (rotation about the vertical axis) is not observable from gravity, so it needs
a separate rotary encoder; global heading comes from the baseline vector between the
front and rear RTK antennas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

D2R = math.pi / 180.0
R2D = 180.0 / math.pi


@dataclass(frozen=True)
class LinkGeometry:
    swing_to_boom_x: float
    swing_to_boom_z: float
    boom: float
    arm: float
    bucket: float

    @classmethod
    def from_config(cls, cfg) -> "LinkGeometry":
        d = cfg.require("machine.links_m")
        return cls(
            swing_to_boom_x=float(d["swing_to_boom_x"]),
            swing_to_boom_z=float(d["swing_to_boom_z"]),
            boom=float(d["boom"]),
            arm=float(d["arm"]),
            bucket=float(d["bucket"]),
        )

    @property
    def max_reach(self) -> float:
        return self.swing_to_boom_x + self.boom + self.arm + self.bucket


@dataclass
class JointState:
    """Units: degrees. swing is counter-clockwise about +z."""

    swing: float = 0.0
    boom: float = 25.0
    arm: float = -95.0
    bucket: float = -70.0

    def as_array(self) -> np.ndarray:
        return np.array([self.swing, self.boom, self.arm, self.bucket], float)

    @classmethod
    def from_array(cls, a) -> "JointState":
        return cls(float(a[0]), float(a[1]), float(a[2]), float(a[3]))


def absolute_link_angles(js: JointState) -> dict[str, float]:
    """Absolute pitch (deg) as seen by the IMUs."""
    boom_abs = js.boom
    arm_abs = js.boom + js.arm
    bucket_abs = js.boom + js.arm + js.bucket
    return {"boom": boom_abs, "arm": arm_abs, "bucket": bucket_abs}


def joints_from_absolute(boom_abs: float, arm_abs: float, bucket_abs: float, swing: float) -> JointState:
    """IMU absolute angles + rotary swing -> joint angles (the state_estimator node's job)."""
    return JointState(
        swing=swing,
        boom=boom_abs,
        arm=arm_abs - boom_abs,
        bucket=bucket_abs - arm_abs,
    )


def planar_chain(geo: LinkGeometry, js: JointState) -> dict[str, np.ndarray]:
    """Joint positions (r, z) in the swing plane."""
    pivot = np.array([geo.swing_to_boom_x, geo.swing_to_boom_z], float)
    ab = absolute_link_angles(js)
    b = ab["boom"] * D2R
    a = ab["arm"] * D2R
    k = ab["bucket"] * D2R
    boom_tip = pivot + geo.boom * np.array([math.cos(b), math.sin(b)])
    arm_tip = boom_tip + geo.arm * np.array([math.cos(a), math.sin(a)])
    tip = arm_tip + geo.bucket * np.array([math.cos(k), math.sin(k)])
    return {"pivot": pivot, "boom_tip": boom_tip, "arm_tip": arm_tip, "tip": tip}


def to_world(point_rz: np.ndarray, swing_deg: float) -> np.ndarray:
    """Map (r, z) plane coordinates to world (x, y, z) by applying the swing angle."""
    s = swing_deg * D2R
    r, z = float(point_rz[0]), float(point_rz[1])
    return np.array([r * math.cos(s), r * math.sin(s), z], float)


def forward_kinematics(geo: LinkGeometry, js: JointState) -> dict[str, np.ndarray]:
    """Poses of all links in world coordinates."""
    chain = planar_chain(geo, js)
    return {name: to_world(p, js.swing) for name, p in chain.items()}


def bucket_tip(geo: LinkGeometry, js: JointState, tip_offset: dict | None = None) -> np.ndarray:
    """World coordinates of the bucket tip (cutting edge), including the calibration offset."""
    chain = planar_chain(geo, js)
    tip = chain["tip"].copy()
    if tip_offset:
        tip[0] += float(tip_offset.get("x", 0.0))
        tip[1] += float(tip_offset.get("z", 0.0))
    return to_world(tip, js.swing)


def reach_radius(geo: LinkGeometry, js: JointState) -> float:
    return float(planar_chain(geo, js)["tip"][0])


def clamp_joints(js: JointState, limits: dict) -> JointState:
    def c(v, key):
        lo, hi = limits[key]
        return min(max(v, float(lo)), float(hi))

    return JointState(
        swing=((js.swing + 180.0) % 360.0) - 180.0,
        boom=c(js.boom, "boom"),
        arm=c(js.arm, "arm"),
        bucket=c(js.bucket, "bucket"),
    )


def heading_from_dual_antenna(front_xy: np.ndarray, rear_xy: np.ndarray) -> float:
    """Machine heading (deg) from the front/rear RTK antenna baseline vector."""
    d = np.asarray(front_xy, float) - np.asarray(rear_xy, float)
    return math.atan2(float(d[1]), float(d[0])) * R2D


def lever_arm_correct(antenna_xyz: np.ndarray, lever: dict, heading_deg: float) -> np.ndarray:
    """Lever-arm correction from antenna position to the machine reference point (base_link)."""
    h = heading_deg * D2R
    lx, ly, lz = float(lever.get("x", 0.0)), float(lever.get("y", 0.0)), float(lever.get("z", 0.0))
    dx = lx * math.cos(h) - ly * math.sin(h)
    dy = lx * math.sin(h) + ly * math.cos(h)
    return np.asarray(antenna_xyz, float) - np.array([dx, dy, lz], float)
