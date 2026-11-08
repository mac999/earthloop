"""Ground grid (DEM) and point clouds.

The LiDAR produces point clouds, but a gridded elevation model is easier for
control and planning, so the generator treats the grid as ground truth and samples
points from it. Digging lowers cell heights; the removed volume is the cut volume.

The ground comes from one of two places (``simulation.terrain`` in the config):

    synthetic   slope + multi-scale relief (``relief``: wavelength / amplitude pairs),
                re-rolled per episode within ``variation``
    source      a measured DEM file (.npy, .npz with 'z', or ESRI ASCII .asc), resampled
                to ``grid_m`` and centred on the site; slope, relief and variation are
                then ignored, scenario randomization (plan, soil) still applies
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class TerrainBackend(Protocol):
    """What the simulators, plans and objective maps need from the ground.

    ``Terrain`` (height field) is the built-in implementation. A particle-based ground
    (e.g. an Isaac Sim add-in) implements the same calls by projecting its particles onto
    the height grid after each step and applying ``lower``/``raise_``/``compact`` as
    material transfers; nothing above this layer changes. Selected with
    ``simulation.terrain.backend`` (currently only ``heightfield``).
    """
    grid_m: float
    z: np.ndarray            # current ground (nx, ny)
    z0: np.ndarray           # original ground
    hardness: np.ndarray     # relative strength field around 1.0
    compaction: np.ndarray   # relative density, 1.0 = specification

    def elevation_at(self, x: float, y: float) -> float: ...
    def original_at(self, x: float, y: float) -> float: ...
    def hardness_at(self, x: float, y: float) -> float: ...
    def compaction_at(self, x: float, y: float) -> float: ...
    def footprint(self, x: float, y: float, heading_deg: float, width: float, length: float): ...
    def lower(self, ix, iy, depth: float, floor_z=None) -> float: ...
    def raise_(self, ix, iy, height: float, ceiling_z=None, budget: float | None = None) -> float: ...
    def compact(self, ix, iy, gain: float, cap: float = 1.15, settle_m: float = 0.0) -> float: ...
    def excavate(self, x: float, y: float, radius: float, depth: float, floor_z: float | None = None) -> float: ...


BACKENDS = ("heightfield",)

DEFAULT_RELIEF = [
    {"wavelength_m": 22.0, "amplitude": 1.0},
    {"wavelength_m": 9.0, "amplitude": 0.45},
    {"wavelength_m": 3.5, "amplitude": 0.22},
    {"wavelength_m": 1.4, "amplitude": 0.10},
]


def load_dem(source: str, cfg, grid: float, nx: int, ny: int) -> np.ndarray:
    """Read a DEM file and resample it onto the site grid (nx x ny cells of ``grid`` m).

    Formats: .npy (2-D array, cell size = ``simulation.terrain.source_cell_m`` or grid_m),
    .npz ('z' plus optional 'grid_m'), ESRI ASCII grid .asc (header + rows). The DEM is
    centred on the site and shifted so its mean sits at base_elevation_m; areas outside
    the DEM repeat the nearest edge.
    """
    import os
    path = source if os.path.isabs(source) else os.path.join(
        os.path.dirname(cfg.path) if cfg.path else ".", source)
    cell = float(cfg.get("simulation.terrain.source_cell_m") or grid)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        dem = np.load(path)
    elif ext == ".npz":
        with np.load(path) as f:
            dem = f["z"]
            if "grid_m" in f.files:
                cell = float(f["grid_m"])
    elif ext == ".asc":
        hdr = {}
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        k = 0
        while k < len(lines) and lines[k].split() and lines[k].split()[0].lower() in (
                "ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter", "cellsize", "nodata_value"):
            key, val = lines[k].split()[:2]
            hdr[key.lower()] = float(val)
            k += 1
        rows = np.array([[float(v) for v in ln.split()] for ln in lines[k:] if ln.strip()])
        nodata = hdr.get("nodata_value")
        if nodata is not None:
            rows = np.where(rows == nodata, np.nan, rows)
        dem = rows[::-1].T                       # .asc rows run north to south; grid is (x, y)
        cell = hdr.get("cellsize", cell)
    else:
        raise ValueError(f"Unsupported DEM format: {path} (use .npy, .npz or .asc)")
    dem = np.asarray(dem, float)
    if np.isnan(dem).any():
        dem = np.where(np.isnan(dem), np.nanmean(dem), dem)
    dem = dem - float(dem.mean())
    # Bilinear resample, centred: site cell (i, j) -> DEM coordinates
    sx = (np.arange(nx) - (nx - 1) / 2.0) * grid / cell + (dem.shape[0] - 1) / 2.0
    sy = (np.arange(ny) - (ny - 1) / 2.0) * grid / cell + (dem.shape[1] - 1) / 2.0
    sx = np.clip(sx, 0, dem.shape[0] - 1); sy = np.clip(sy, 0, dem.shape[1] - 1)
    x0 = np.floor(sx).astype(int); y0 = np.floor(sy).astype(int)
    x1 = np.minimum(x0 + 1, dem.shape[0] - 1); y1 = np.minimum(y0 + 1, dem.shape[1] - 1)
    fx = (sx - x0)[:, None]; fy = (sy - y0)[None, :]
    z = (dem[np.ix_(x0, y0)] * (1 - fx) * (1 - fy) + dem[np.ix_(x1, y0)] * fx * (1 - fy)
         + dem[np.ix_(x0, y1)] * (1 - fx) * fy + dem[np.ix_(x1, y1)] * fx * fy)
    return z


@dataclass
class Terrain:
    grid_m: float
    extent_x: float
    extent_y: float
    base_elevation: float = 0.0
    z: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    z0: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    hardness: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))
    compaction: np.ndarray = field(default_factory=lambda: np.zeros((1, 1)))   # relative density, 1.0 = spec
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
        backend = str(tc.get("backend", "heightfield"))
        if backend not in BACKENDS:
            raise NotImplementedError(f"terrain backend {backend!r} is not available (built in: {', '.join(BACKENDS)}); "
                                      "a particle backend plugs in through the TerrainBackend protocol")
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
        base = float(tc.get("base_elevation_m", 0.0))

        source = tc.get("source")
        if source:
            z = load_dem(source, cfg, grid, nx, ny) + base
            slope_deg, rough = 0.0, 0.0
        else:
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
            az = float(rng.uniform(0.0, 2 * math.pi)) if seed is not None else 0.0
            z = base + slope * (gx * math.cos(az) + gy * math.sin(az))

            # Multi-scale relief: each octave is a wavelength (m) and a share of roughness_m
            relief = tc.get("relief") or DEFAULT_RELIEF
            for oct_ in relief:
                wavelength, amp = float(oct_["wavelength_m"]), float(oct_["amplitude"])
                ph = rng.uniform(0, 2 * math.pi, size=2)
                z = z + rough * amp * (
                    np.sin(2 * math.pi * gx / wavelength + ph[0])
                    * np.cos(2 * math.pi * gy / wavelength + ph[1])
                )
            z = z + rng.normal(0.0, rough * float(tc.get("micro_noise", 0.08)), size=z.shape)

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

        # Initial compaction of the loose lift: around the configured value, varying slowly
        c0 = float(sc.get("initial_compaction", 0.7))
        cvar = float(sc.get("initial_compaction_variation", 0.06))
        ph = rng.uniform(0, 2 * math.pi, size=2)
        comp = c0 + cvar * np.sin(2 * math.pi * gx / 11.0 + ph[0]) * np.cos(2 * math.pi * gy / 7.0 + ph[1]) \
            + rng.normal(0.0, cvar * 0.25, size=z.shape)

        obj = cls(grid_m=grid, extent_x=ex_x, extent_y=ex_y, base_elevation=base)
        obj.slope_deg = slope_deg
        obj.roughness_m = rough
        obj.z = z
        obj.z0 = z.copy()
        obj.hardness = hard
        obj.compaction = np.clip(comp, 0.4, 1.0)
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

    # ------------------------------------------------------------------ blade / drum footprints
    def footprint(self, x: float, y: float, heading_deg: float, width: float, length: float):
        """Grid indices (ix, iy) of the cells inside a rectangle centred at (x, y).

        The rectangle is ``length`` along the heading and ``width`` across it: the
        contact patch of a blade edge or a roller drum.
        """
        nx, ny = self.z.shape
        half = 0.5 * math.hypot(width, length)
        rc = max(1, int(math.ceil(half / self.grid_m)))
        cx, cy = self._indices(x, y)
        ii = np.arange(max(0, cx - rc), min(nx, cx + rc + 1))
        jj = np.arange(max(0, cy - rc), min(ny, cy + rc + 1))
        gi, gj = np.meshgrid(ii, jj, indexing="ij")
        px = (gi - (nx - 1) / 2.0) * self.grid_m - x
        py = (gj - (ny - 1) / 2.0) * self.grid_m - y
        h = math.radians(heading_deg)
        u = px * math.cos(h) + py * math.sin(h)
        v = -px * math.sin(h) + py * math.cos(h)
        m = (np.abs(u) <= length / 2.0) & (np.abs(v) <= width / 2.0)
        return gi[m], gj[m]

    def lower(self, ix, iy, depth: float, floor_z=None) -> float:
        """Lower the given cells by ``depth`` (not below ``floor_z``) and return the removed volume."""
        if len(ix) == 0 or depth <= 0.0:
            return 0.0
        cur = self.z[ix, iy]
        target = cur - depth
        if floor_z is not None:
            target = np.maximum(target, np.asarray(floor_z, float))
        delta = np.maximum(cur - target, 0.0)
        self.z[ix, iy] = cur - delta
        return float(delta.sum() * self.grid_m ** 2)

    def raise_(self, ix, iy, height: float, ceiling_z=None, budget: float | None = None) -> float:
        """Raise the given cells by up to ``height`` (not above ``ceiling_z``), limited to
        ``budget`` m³ of material. Returns the volume placed."""
        if len(ix) == 0 or height <= 0.0:
            return 0.0
        cur = self.z[ix, iy]
        target = cur + height
        if ceiling_z is not None:
            target = np.minimum(target, np.asarray(ceiling_z, float))
        delta = np.maximum(target - cur, 0.0)
        cell = self.grid_m ** 2
        vol = float(delta.sum() * cell)
        if budget is not None and vol > budget:
            if vol <= 1e-12:
                return 0.0
            delta = delta * (budget / vol)
            vol = float(budget)
        self.z[ix, iy] = cur + delta
        return vol

    def compaction_at(self, x: float, y: float) -> float:
        ix, iy = self._indices(x, y)
        return float(self.compaction[ix, iy])

    def compact(self, ix, iy, gain: float, cap: float = 1.15, settle_m: float = 0.0) -> float:
        """Raise compaction of the cells by ``gain`` of what is left to ``cap``; the surface
        settles by ``settle_m`` per unit of compaction gained. Returns the mean gain."""
        if len(ix) == 0 or gain <= 0.0:
            return 0.0
        cur = self.compaction[ix, iy]
        new = np.minimum(cap, cur + gain * np.maximum(cap - cur, 0.0))
        d = new - cur
        self.compaction[ix, iy] = new
        if settle_m > 0.0:
            self.z[ix, iy] -= settle_m * d
        return float(d.mean())

    def add_heap(self, x: float, y: float, heading_deg: float, length: float, width: float,
                 height: float) -> float:
        """Stockpile: a flat-topped ridge (1:1 side slopes) on top of the current ground. Returns its volume."""
        ix, iy = self.footprint(x, y, heading_deg, width, length)
        if len(ix) == 0:
            return 0.0
        nx, ny = self.z.shape
        px = (ix - (nx - 1) / 2.0) * self.grid_m - x
        py = (iy - (ny - 1) / 2.0) * self.grid_m - y
        h = math.radians(heading_deg)
        u = (px * math.cos(h) + py * math.sin(h)) / (length / 2.0)
        v = (-px * math.sin(h) + py * math.cos(h)) / (width / 2.0)
        prof = np.clip(2.5 * (1.0 - np.maximum(np.abs(u), np.abs(v))), 0.0, 1.0)
        dz = height * prof
        self.z[ix, iy] += dz
        return float(dz.sum() * self.grid_m ** 2)

    def dig_trench(self, x: float, y: float, heading_deg: float, length: float, width: float,
                   depth: float) -> float:
        """Trench with vertical walls cut into the current ground. Returns the removed volume."""
        ix, iy = self.footprint(x, y, heading_deg, width, length)
        return self.lower(ix, iy, depth)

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
