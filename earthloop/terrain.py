"""Ground grid (DEM) and point clouds.

The LiDAR produces point clouds, but a gridded elevation model is easier for
control and planning, so the generator treats the grid as ground truth and samples
points from it. Digging lowers cell heights; the removed volume is the cut volume.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Terrain:
    grid_m: float
    extent_x: float
    extent_y: float
    base_elevation: float = 0.0
    z: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    z0: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    hardness: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    slope_deg: float = 0.0
    roughness_m: float = 0.0

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg, seed: int | None = None) -> "Terrain":
        """Build the ground for ``seed``.

        Without a seed the fixed seed from the config is used. Pass one to get different
        ground per episode; with a fixed seed, training and evaluation share one terrain
        and generalization is never measured. Slope and roughness are also randomized
        within the configured ranges.
        """
        tc = cfg.section("simulation.terrain")
        sc = cfg.section("simulation.soil")
        ex = cfg.section("site.extent_m")
        grid = float(tc.get("grid_m", 0.25))
        ex_x = float(ex.get("x", 60.0))
        ex_y = float(ex.get("y", 60.0))
        nx = max(2, int(round(ex_x / grid)) + 1)
        ny = max(2, int(round(ex_y / grid)) + 1)
        rng = np.random.default_rng(int(tc.get("seed", 7)) if seed is None else int(seed))

        xs = (np.arange(nx) - (nx - 1) / 2.0) * grid
        ys = (np.arange(ny) - (ny - 1) / 2.0) * grid
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        slope_deg = float(tc.get("slope_deg", 0.0))
        rough = float(tc.get("roughness_m", 0.15))
        if seed is not None:
            # Randomize the ground character (slope direction and magnitude, roughness amplitude)
            jit = float(tc.get("variation", 0.0))
            if jit > 0.0:
                slope_deg = slope_deg * float(rng.uniform(1.0 - jit, 1.0 + jit))
                slope_deg *= 1.0 if rng.random() < 0.5 else -1.0
                rough = rough * float(rng.uniform(1.0 - jit, 1.0 + jit))
        slope = math.tan(slope_deg * math.pi / 180.0)
        base = float(tc.get("base_elevation_m", 0.0))
        az = float(rng.uniform(0.0, 2 * math.pi)) if seed is not None else 0.0
        z = base + slope * (gx * math.cos(az) + gy * math.sin(az))

        # Multi-scale noise for natural-looking relief.
        for wavelength, amp in ((22.0, 1.0), (9.0, 0.45), (3.5, 0.22), (1.4, 0.10)):
            ph = rng.uniform(0, 2 * math.pi, size=2)
            z = z + rough * amp * (
                np.sin(2 * math.pi * gx / wavelength + ph[0])
                * np.cos(2 * math.pi * gy / wavelength + ph[1])
            )
        z = z + rng.normal(0.0, rough * 0.08, size=z.shape)

        # Soil heterogeneity: relative hardness around 1.0
        het = float(sc.get("heterogeneity", 0.2))
        hard = np.ones_like(z)
        for wavelength, amp in ((14.0, 1.0), (5.0, 0.5)):
            ph = rng.uniform(0, 2 * math.pi, size=2)
            hard = hard + het * amp * 0.5 * (
                np.sin(2 * math.pi * gx / wavelength + ph[0])
                * np.cos(2 * math.pi * gy / wavelength + ph[1])
            )
        if float(sc.get("boulder_probability", 0.0)) > 0:
            mask = rng.random(hard.shape) < float(sc["boulder_probability"]) * 0.02
            hard[mask] *= 2.6
        hard = np.clip(hard, 0.35, 3.5)

        obj = cls(grid_m=grid, extent_x=ex_x, extent_y=ex_y, base_elevation=base)
        obj.slope_deg = slope_deg
        obj.roughness_m = rough
        obj.z = z
        obj.z0 = z.copy()
        obj.hardness = hard
        return obj

    # ------------------------------------------------------------------ query
    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape

    def _indices(self, x: float, y: float) -> tuple[int, int]:
        nx, ny = self.z.shape
        ix = int(round(x / self.grid_m + (nx - 1) / 2.0))
        iy = int(round(y / self.grid_m + (ny - 1) / 2.0))
        return min(max(ix, 0), nx - 1), min(max(iy, 0), ny - 1)

    def elevation_at(self, x: float, y: float) -> float:
        ix, iy = self._indices(x, y)
        return float(self.z[ix, iy])

    def hardness_at(self, x: float, y: float) -> float:
        ix, iy = self._indices(x, y)
        return float(self.hardness[ix, iy])

    def original_at(self, x: float, y: float) -> float:
        ix, iy = self._indices(x, y)
        return float(self.z0[ix, iy])

    # ------------------------------------------------------------------ digging
    def excavate(self, x: float, y: float, radius: float, depth: float, floor_z: float | None = None) -> float:
        """Lower the area within radius of (x, y) by depth and return the removed volume (m³)."""
        if depth <= 0.0:
            return 0.0
        nx, ny = self.z.shape
        rcell = max(1, int(math.ceil(radius / self.grid_m)))
        ix, iy = self._indices(x, y)
        cell_area = self.grid_m ** 2
        removed = 0.0
        for i in range(max(0, ix - rcell), min(nx, ix + rcell + 1)):
            for j in range(max(0, iy - rcell), min(ny, iy + rcell + 1)):
                cx = (i - (nx - 1) / 2.0) * self.grid_m
                cy = (j - (ny - 1) / 2.0) * self.grid_m
                d = math.hypot(cx - x, cy - y)
                if d > radius:
                    continue
                # Dish shape: shallower toward the edge
                falloff = 0.5 * (1.0 + math.cos(math.pi * min(d / radius, 1.0)))
                cut = depth * falloff
                target = self.z[i, j] - cut
                if floor_z is not None:
                    target = max(target, floor_z)
                delta = self.z[i, j] - target
                if delta > 0:
                    self.z[i, j] = target
                    removed += delta * cell_area
        return float(removed)

    def removed_volume(self) -> float:
        return float(np.sum(np.maximum(self.z0 - self.z, 0.0)) * self.grid_m ** 2)

    # ------------------------------------------------------------------ point cloud
    def point_cloud(self, lod_m: float = 0.25, max_points: int | None = None,
                    center: tuple[float, float] = (0.0, 0.0), radius: float | None = None,
                    seed: int = 0) -> np.ndarray:
        """Sample an (N, 3) point cloud from the grid. Larger lod_m means sparser sampling."""
        step = max(1, int(round(lod_m / self.grid_m)))
        nx, ny = self.z.shape
        ii = np.arange(0, nx, step)
        jj = np.arange(0, ny, step)
        gi, gj = np.meshgrid(ii, jj, indexing="ij")
        xs = (gi - (nx - 1) / 2.0) * self.grid_m
        ys = (gj - (ny - 1) / 2.0) * self.grid_m
        zs = self.z[gi, gj]
        pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
        if radius is not None:
            d = np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1])
            pts = pts[d <= radius]
        if max_points is not None and len(pts) > max_points:
            rng = np.random.default_rng(seed)
            pts = pts[rng.choice(len(pts), max_points, replace=False)]
        return pts

    def heightmap_payload(self, lod_m: float = 0.5) -> dict:
        """Compressed grid representation for the web viewer."""
        step = max(1, int(round(lod_m / self.grid_m)))
        sub = self.z[::step, ::step]
        sub0 = self.z0[::step, ::step]
        nx, ny = sub.shape
        return {
            "nx": int(nx),
            "ny": int(ny),
            "step_m": float(self.grid_m * step),
            "origin": [float(-(self.z.shape[0] - 1) / 2.0 * self.grid_m),
                       float(-(self.z.shape[1] - 1) / 2.0 * self.grid_m)],
            "z": [round(float(v), 3) for v in sub.ravel()],
            "z0": [round(float(v), 3) for v in sub0.ravel()],
            "zmin": float(sub.min()),
            "zmax": float(sub.max()),
        }
