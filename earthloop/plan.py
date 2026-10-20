"""Earthwork plan: a fan-shaped (pie) cut region placed below the ground point cloud.

Defines how far below the ground cloud shown on the control screen the bucket should
cut progressively, as a 3D pie bounded by inner and outer radii within the machine's
swing range (e.g. 30 deg). In autorun, the policy cuts toward this region's target
floor (target_z) one lift thickness at a time.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


def _wrap180(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


@dataclass
class CutPlan:
    sector_center_deg: float = 0.0
    sector_span_deg: float = 30.0
    radius_inner_m: float = 4.0
    radius_outer_m: float = 8.5
    depth_below_surface_m: float = 0.6
    lift_thickness_m: float = 0.15
    passes: int = 4
    band_width_m: float = 1.1          # sweep band width (~ bucket width)

    # --------------------------------------------------------------- build
    @classmethod
    def from_config(cls, cfg) -> "CutPlan":
        p = cfg.section("plan")
        return cls(
            sector_center_deg=float(p.get("sector_center_deg", 0.0)),
            sector_span_deg=float(p.get("sector_span_deg", 30.0)),
            radius_inner_m=float(p.get("radius_inner_m", 4.0)),
            radius_outer_m=float(p.get("radius_outer_m", 8.5)),
            depth_below_surface_m=float(p.get("depth_below_surface_m", 0.6)),
            lift_thickness_m=float(p.get("lift_thickness_m", 0.15)),
            passes=int(p.get("passes", 4)),
            band_width_m=float(p.get("band_width_m", 1.1)),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lifts"] = self.lift_count
        return d

    def update(self, **kw) -> "CutPlan":
        for k, v in kw.items():
            if hasattr(self, k) and v is not None:
                setattr(self, k, type(getattr(self, k))(v))
        return self

    # --------------------------------------------------------------- geometry
    @property
    def lift_count(self) -> int:
        if self.lift_thickness_m <= 0:
            return 1
        return max(1, int(math.ceil(self.depth_below_surface_m / self.lift_thickness_m)))

    def contains(self, x: float, y: float) -> bool:
        r = math.hypot(x, y)
        if not (self.radius_inner_m <= r <= self.radius_outer_m):
            return False
        a = math.degrees(math.atan2(y, x))
        return abs(_wrap180(a - self.sector_center_deg)) <= self.sector_span_deg / 2.0

    def target_z(self, terrain, x: float, y: float) -> float:
        """Plan floor elevation: depth below the original ground."""
        return terrain.original_at(x, y) - self.depth_below_surface_m

    def lift_target_z(self, terrain, x: float, y: float, lift_index: int) -> float:
        """Target elevation for pass lift_index (0-based)."""
        depth = min(self.depth_below_surface_m, self.lift_thickness_m * (lift_index + 1))
        return terrain.original_at(x, y) - depth

    def cell_arrays(self, terrain):
        """(X, Y, target_z) arrays for plan cells. Cached while plan and terrain are unchanged."""
        key = (id(terrain), self.sector_center_deg, self.sector_span_deg,
               self.radius_inner_m, self.radius_outer_m, self.depth_below_surface_m,
               terrain.grid_m)
        if getattr(self, "_cache_key", None) == key:
            return self._cache
        xs, ys = [], []
        for x, y in self.sample_cells(terrain):
            xs.append(x); ys.append(y)
        X = np.asarray(xs, float); Y = np.asarray(ys, float)
        if len(X):
            Z0 = np.asarray([terrain.original_at(float(a), float(b)) for a, b in zip(X, Y)], float)
            TZ = Z0 - self.depth_below_surface_m
        else:
            TZ = np.zeros(0)
        self._cache_key = key
        self._cache = (X, Y, TZ)
        return self._cache

    def sample_cells(self, terrain, step_mult: int = 1):
        """Iterate (x, y) over grid cells inside the plan region."""
        step = terrain.grid_m * step_mult
        n = int(math.ceil(self.radius_outer_m / step))
        for i in range(-n, n + 1):
            for j in range(-n, n + 1):
                x, y = i * step, j * step
                if self.contains(x, y):
                    yield x, y

    # --------------------------------------------------------------- quantities
    def planned_volume(self, terrain) -> float:
        """Plan volume (m³): the total relative to the original ground, not what remains."""
        cell = terrain.grid_m ** 2
        total = 0.0
        for x, y in self.sample_cells(terrain):
            total += self.depth_below_surface_m * cell
        return float(total)

    def remaining_volume(self, terrain) -> float:
        cell = terrain.grid_m ** 2
        total = 0.0
        for x, y in self.sample_cells(terrain):
            total += max(0.0, terrain.elevation_at(x, y) - self.target_z(terrain, x, y)) * cell
        return float(total)

    def progress(self, terrain) -> float:
        planned = self.planned_volume(terrain)
        if planned <= 1e-9:
            return 1.0
        return float(min(1.0, max(0.0, 1.0 - self.remaining_volume(terrain) / planned)))

    def next_target(self, terrain) -> tuple[float, float, float] | None:
        """Next dig point and the **target elevation for the current lift**.

        Two rules:

        1) Descend lift by lift. Cutting straight to the final plan makes a narrow,
           deep pit and the surface does not converge evenly.
        2) **Sweep the sector systematically**: outer band first, end to end, then
           move one band inward.

        Rule 2 matters for learning. Picking "the cell with the most left" means early
        on, when the plan is nearly uniform, ground roughness noise drives the choice.
        "Where to dig" then cannot be predicted from observations and the policy learns
        only the mean bearing, digging the same spot. With a sweep order the cut boundary
        stays sharp in the residual map, so the next point can be read from it.
        """
        X, Y, TZ = self.cell_arrays(terrain)
        if len(X) == 0:
            return None
        nx, ny = terrain.z.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        cur = terrain.z[ix, iy]
        excess = cur - TZ

        tol = max(0.02, self.lift_thickness_m * 0.35)
        todo = excess > tol
        if not todo.any():
            k = int(np.argmax(excess))
            if excess[k] <= 1e-3:
                return None
            todo = np.zeros_like(excess, bool)
            todo[k] = True

        r = np.hypot(X, Y)
        ang = np.degrees(np.arctan2(Y, X))
        da = ((ang - self.sector_center_deg + 180.0) % 360.0) - 180.0

        band_w = max(self.band_width_m, 1e-3)
        band = np.floor((self.radius_outer_m - r) / band_w).astype(int)   # 0 = outermost
        sweep = da + self.sector_span_deg / 2.0        # from one end (0) to the other

        key = np.where(todo, band.astype(float) * 1e4 + sweep, np.inf)
        k = int(np.argmin(key))
        if not np.isfinite(key[k]):
            return None

        lift = max(self.lift_thickness_m, 1e-3)
        z_lift = max(float(TZ[k]), float(cur[k]) - lift)
        return float(X[k]), float(Y[k]), z_lift

    # --------------------------------------------------------------- representation
    def mesh_payload(self, terrain, arc_steps: int = 24) -> dict:
        """Pie region for three.js. Top face is the original ground, bottom is the plan floor."""
        half = self.sector_span_deg / 2.0
        angles = np.linspace(self.sector_center_deg - half, self.sector_center_deg + half, arc_steps)
        top, bottom = [], []
        for ang in angles:
            a = math.radians(float(ang))
            for r in (self.radius_inner_m, self.radius_outer_m):
                x, y = r * math.cos(a), r * math.sin(a)
                top.append([round(x, 3), round(y, 3), round(terrain.original_at(x, y), 3)])
                bottom.append([round(x, 3), round(y, 3), round(self.target_z(terrain, x, y), 3)])
        return {
            "sector_center_deg": self.sector_center_deg,
            "sector_span_deg": self.sector_span_deg,
            "radius_inner_m": self.radius_inner_m,
            "radius_outer_m": self.radius_outer_m,
            "depth_below_surface_m": self.depth_below_surface_m,
            "lift_thickness_m": self.lift_thickness_m,
            "lifts": self.lift_count,
            "arc_steps": arc_steps,
            "top": top,
            "bottom": bottom,
        }
