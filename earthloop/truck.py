"""Dump truck: the loading target.

Adding a truck to the dig cycle is not just scene dressing; it changes two things
for learning.

1) **The dump target becomes an observable object.** Without a truck, "which bearing
   to dump at" exists only in the operator's head, cannot be predicted from
   observations, and the policy averages its swing until it drifts out of the work
   radius. The truck shows up in LiDAR and as relative bearing/range in the data.

2) **The work phase can be inferred from observations.** "Is there soil in the bucket /
   are we over the truck" tells digging from loading. No internal latch is needed, so
   the policy can ask the teacher for a consistent answer even off-distribution
   (the condition for DAgger to work).

The truck pose is assumed shared on site via survey/V2X, with small error. Its shape
goes into the LiDAR scan as-is and shadows the ground behind it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

D2R = math.pi / 180.0


@dataclass
class DumpTruck:
    x: float = 0.0
    y: float = 0.0
    heading_deg: float = 0.0          # bed length direction
    bed_len_m: float = 5.2
    bed_wid_m: float = 2.4
    bed_floor_z: float = 1.35         # absolute elevation of the bed floor
    ground_z: float = 0.0             # ground elevation under the truck
    rim_height_m: float = 0.75        # bed floor to top of side wall
    capacity_m3: float = 10.0
    load_m3: float = 0.0
    trucks_filled: int = 0
    pose_sigma_m: float = 0.08        # pose error from survey/V2X
    _spill: float = 0.0

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg, plan=None, terrain=None) -> "DumpTruck":
        t = cfg.section("truck")
        bearing = float(t.get("bearing_deg", 55.0))
        radius = float(t.get("radius_m", 7.2))
        if plan is not None:
            bearing += plan.sector_center_deg
        a = bearing * D2R
        x, y = radius * math.cos(a), radius * math.sin(a)
        ground = terrain.elevation_at(x, y) if terrain is not None else 0.0
        return cls(
            x=x, y=y,
            heading_deg=float(t.get("heading_deg", bearing + 90.0)),
            bed_len_m=float(t.get("bed_len_m", 5.2)),
            bed_wid_m=float(t.get("bed_wid_m", 2.4)),
            bed_floor_z=ground + float(t.get("bed_floor_m", 1.35)),
            ground_z=ground,
            rim_height_m=float(t.get("rim_height_m", 0.75)),
            capacity_m3=float(t.get("capacity_m3", 10.0)),
            pose_sigma_m=float(t.get("pose_sigma_m", 0.08)),
        )

    # ------------------------------------------------------------------ geometry
    @property
    def rim_z(self) -> float:
        return self.bed_floor_z + self.rim_height_m

    @property
    def fill_ratio(self) -> float:
        return float(self.load_m3 / max(self.capacity_m3, 1e-6))

    @property
    def load_surface_z(self) -> float:
        """Top surface of the loaded soil (the height the LiDAR sees)."""
        area = self.bed_len_m * self.bed_wid_m
        return self.bed_floor_z + min(self.load_m3 / area, self.rim_height_m)

    def _local(self, x, y):
        """World (x, y) -> bed frame (length axis, width axis)."""
        h = self.heading_deg * D2R
        dx = np.asarray(x, float) - self.x
        dy = np.asarray(y, float) - self.y
        return dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)

    def contains_xy(self, x, y, margin: float = 0.0):
        u, v = self._local(x, y)
        return (np.abs(u) <= self.bed_len_m / 2 + margin) & \
               (np.abs(v) <= self.bed_wid_m / 2 + margin)

    def bearing_deg(self) -> float:
        return math.degrees(math.atan2(self.y, self.x))

    def range_m(self) -> float:
        return float(math.hypot(self.x, self.y))

    def bed_center(self) -> tuple[float, float, float]:
        return self.x, self.y, self.rim_z

    # ------------------------------------------------------------------ loading
    def can_receive(self, tip_xyz, clearance: float = 0.25) -> bool:
        """Whether the bucket tip is in the air above the bed."""
        x, y, z = (float(v) for v in tip_xyz)
        return bool(self.contains_xy(x, y)) and z > self.rim_z + clearance

    def accept(self, volume: float) -> float:
        """Return the volume actually loaded. Overflow is recorded as spillage."""
        if volume <= 0:
            return 0.0
        room = max(0.0, self.capacity_m3 - self.load_m3)
        taken = min(volume, room)
        self.load_m3 += taken
        self._spill += volume - taken
        if self.load_m3 >= self.capacity_m3 - 1e-6:
            self.swap()
        return taken

    def swap(self) -> None:
        """Full -> swap in the next empty truck (on site the loaded truck leaves and the next pulls in)."""
        self.trucks_filled += 1
        self.load_m3 = 0.0

    # --------------------------------------------------------- LiDAR visibility
    def surface_z(self, x, y):
        """Top-surface elevation seen by the LiDAR. NaN outside the bed."""
        inside = self.contains_xy(x, y)
        z = np.where(inside, self.load_surface_z, np.nan)
        return z

    def payload(self) -> dict:
        h = self.heading_deg * D2R
        hl, hw = self.bed_len_m / 2, self.bed_wid_m / 2
        corners = []
        for u, v in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)):
            corners.append([round(self.x + u * math.cos(h) - v * math.sin(h), 3),
                            round(self.y + u * math.sin(h) + v * math.cos(h), 3)])
        return {
            "x": round(self.x, 3), "y": round(self.y, 3),
            "heading_deg": round(self.heading_deg, 2),
            "bed_len_m": self.bed_len_m, "bed_wid_m": self.bed_wid_m,
            "bed_floor_z": round(self.bed_floor_z, 3),
            "ground_z": round(self.ground_z, 3),
            "rim_z": round(self.rim_z, 3),
            "load_surface_z": round(self.load_surface_z, 3),
            "capacity_m3": self.capacity_m3,
            "load_m3": round(self.load_m3, 3),
            "fill_ratio": round(self.fill_ratio, 4),
            "trucks_filled": self.trucks_filled,
            "spill_m3": round(self._spill, 3),
            "corners": corners,
        }

    # --------------------------------------------------- observation (what the machine knows)
    def observed_pose(self, rng: np.random.Generator | None = None) -> tuple[float, float]:
        if rng is None or self.pose_sigma_m <= 0:
            return self.x, self.y
        n = rng.normal(0.0, self.pose_sigma_m, 2)
        return self.x + float(n[0]), self.y + float(n[1])

    def relative(self, swing_deg: float, tip_xyz) -> dict:
        """Bearing and range relative to swing, plus bed approach state."""
        b = self.bearing_deg()
        rel = ((b - swing_deg + 180.0) % 360.0) - 180.0
        x, y, z = (float(v) for v in tip_xyz)
        u, v = self._local(x, y)
        du = max(0.0, abs(float(u)) - self.bed_len_m / 2)
        dv = max(0.0, abs(float(v)) - self.bed_wid_m / 2)
        return {
            "bearing_rel_deg": float(rel),
            "range_m": self.range_m(),
            "tip_to_bed_m": float(math.hypot(du, dv)),
            "tip_above_rim_m": float(z - self.rim_z),
            "over_bed": 1.0 if (du == 0.0 and dv == 0.0) else 0.0,
            "fill_ratio": self.fill_ratio,
        }
