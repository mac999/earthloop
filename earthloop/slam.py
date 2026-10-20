"""LiDAR SLAM: builds a live ground-surface map from point-cloud scans.

The two LiDARs (cab roof, left and right) are not here for obstacle detection;
they keep re-measuring the ground. Digging changes the ground, and the gap
between that surface and the plan is the remaining work, so SLAM is a core
path that produces one side of the objective, not an optional feature.

    2 LiDARs -> ray casting (occlusion) -> point cloud
      -> pose estimate (RTK + dual-antenna heading + IMU, refined by scan matching)
      -> confidence-weighted grid accumulation -> live ground map (SLAM map)
      -> residual map vs. plan -> transformer input

Ground truth (`Terrain`) and the SLAM map are kept separate on purpose: the
model only sees the SLAM map and evaluation uses ground truth, so the effect
of SLAM error on control shows up directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

D2R = math.pi / 180.0


# ════════════════════════════════════════════════════════════ LiDAR scanner
@dataclass
class LidarSpec:
    id: str
    mount_xyz: np.ndarray          # mounting position in the upper-structure (swing) frame
    yaw_deg: float                 # heading relative to the upper structure
    pitch_deg: float               # downward tilt
    fov_h_deg: float
    fov_v_deg: float
    range_m: float
    range_noise_m: float
    points_per_frame: int


class LidarScanner:
    """Ray-cast against the terrain grid to produce the visible point cloud.

    Occlusion is handled like a real LiDAR: areas behind mounds or in the shadow
    of a cut slope get no points and keep stale values in the map. This is the
    main reason the SLAM map diverges from ground truth.
    """

    def __init__(self, cfg, terrain, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.terrain = terrain
        self.rng = rng or np.random.default_rng(11)
        sc = cfg.section("slam.lidar_geometry")
        self.specs: list[LidarSpec] = []
        for s in cfg.get("sensors.lidar", []):
            side = "left" if "left" in s["id"] else "right"
            g = sc.get(side, {})
            self.specs.append(LidarSpec(
                id=s["id"],
                mount_xyz=np.array(g.get("mount_xyz", [0.55, 1.1, 3.95]), float),
                yaw_deg=float(g.get("yaw_deg", 30.0)),
                pitch_deg=float(g.get("pitch_deg", -22.0)),
                fov_h_deg=float(g.get("fov_h_deg", 110.0)),
                fov_v_deg=float(g.get("fov_v_deg", 40.0)),
                range_m=float(s.get("range_m", 60.0)),
                range_noise_m=float(s.get("range_noise_m", 0.02)),
                points_per_frame=int(s.get("points_per_frame", 39700)),
            ))
        self.occl_steps = int(cfg.get("slam.occlusion_steps", 8))
        self.sample_cap = int(cfg.get("slam.scan_sample_cap", 1400))
        self.scan_radius = float(cfg.get("slam.scan_radius_m", 14.0))
        self.obstacle = None            # above-ground objects such as the dump truck
        self.cell_step_m = float(cfg.get("slam.scan_cell_step_m", 0.4))

    def set_obstacle(self, obj) -> None:
        """Object with surface_z(x, y). Shows up in scans and casts a shadow behind it."""
        self.obstacle = obj

    # ------------------------------------------------------------------ scan
    def scan(self, swing_deg: float, body_xy=(0.0, 0.0)) -> dict:
        """Return one frame of visible points (ground-truth coordinates)."""
        pts, src = [], []
        for spec in self.specs:
            p = self._scan_one(spec, swing_deg, body_xy)
            if len(p):
                pts.append(p)
                src.append(np.full(len(p), spec.id == self.specs[0].id, bool))
        if not pts:
            return {"points": np.zeros((0, 3)), "n_raw": 0, "origins": []}
        return {
            "points": np.concatenate(pts, 0),
            "n_raw": sum(s.points_per_frame for s in self.specs),
            "origins": [self._origin(s, swing_deg, body_xy) for s in self.specs],
        }

    def _origin(self, spec: LidarSpec, swing_deg: float, body_xy) -> np.ndarray:
        s = swing_deg * D2R
        mx, my, mz = spec.mount_xyz
        return np.array([
            body_xy[0] + mx * math.cos(s) - my * math.sin(s),
            body_xy[1] + mx * math.sin(s) + my * math.cos(s),
            mz,
        ], float)

    def _scan_one(self, spec: LidarSpec, swing_deg: float, body_xy) -> np.ndarray:
        T = self.terrain
        o = self._origin(spec, swing_deg, body_xy)
        heading = swing_deg + spec.yaw_deg

        # 1) Only terrain cells within the working radius are candidates (scanning the full grid is slow)
        nx, ny = T.z.shape
        step = max(1, int(round(self.cell_step_m / T.grid_m)))
        rad = int(math.ceil(min(self.scan_radius, spec.range_m) / T.grid_m))
        c0 = int(round(o[0] / T.grid_m + (nx - 1) / 2.0))
        c1 = int(round(o[1] / T.grid_m + (ny - 1) / 2.0))
        # Real beams do not land on the same spots every frame; a sub-cell offset on the
        # candidate grid lets the accumulated map fill every cell.
        o0 = int(self.rng.integers(0, step)) if step > 1 else 0
        o1 = int(self.rng.integers(0, step)) if step > 1 else 0
        ii = np.arange(max(0, c0 - rad) + o0, min(nx, c0 + rad + 1), step)
        jj = np.arange(max(0, c1 - rad) + o1, min(ny, c1 + rad + 1), step)
        if len(ii) == 0 or len(jj) == 0:
            return np.zeros((0, 3))
        gi, gj = np.meshgrid(ii, jj, indexing="ij")
        xs = (gi - (nx - 1) / 2.0) * T.grid_m
        ys = (gj - (ny - 1) / 2.0) * T.grid_m
        zs = T.z[gi, gj]
        if self.obstacle is not None:                  # truck top is above the ground
            oz = self.obstacle.surface_z(xs, ys)
            zs = np.where(np.isnan(oz), zs, oz)
        P = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], 1)

        d = P - o
        dist = np.linalg.norm(d, axis=1)
        keep = (dist > 1.2) & (dist < spec.range_m)
        bearing = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        dbear = ((bearing - heading + 180.0) % 360.0) - 180.0
        keep &= np.abs(dbear) <= spec.fov_h_deg / 2.0
        elev = np.degrees(np.arcsin(np.clip(d[:, 2] / np.maximum(dist, 1e-6), -1, 1)))
        keep &= np.abs(elev - spec.pitch_deg) <= spec.fov_v_deg / 2.0
        P, d, dist = P[keep], d[keep], dist[keep]
        if len(P) == 0:
            return P

        # 2) Occlusion: a point is hidden if higher terrain lies along the ray
        K = self.occl_steps
        frac = np.linspace(0.25, 0.92, K)[None, :, None]
        mid = o[None, None, :] + d[:, None, :] * frac           # (N, K, 3)
        gz = self._sample_z(mid[:, :, 0], mid[:, :, 1])
        blocked = np.any(gz > mid[:, :, 2] + 0.06, axis=1)
        P, dist = P[~blocked], dist[~blocked]
        if len(P) == 0:
            return P

        # 3) Cap the sample count + add range noise
        if len(P) > self.sample_cap:
            idx = self.rng.choice(len(P), self.sample_cap, replace=False)
            P, dist = P[idx], dist[idx]
        ray = (P - o) / np.maximum(dist, 1e-6)[:, None]
        noise = self.rng.normal(0.0, spec.range_noise_m * (1.0 + dist / 40.0))
        return P + ray * noise[:, None]

    def _sample_z(self, x, y) -> np.ndarray:
        T = self.terrain
        nx, ny = T.z.shape
        ix = np.clip(np.round(x / T.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(y / T.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        z = T.z[ix, iy]
        if self.obstacle is not None:
            oz = self.obstacle.surface_z(x, y)
            z = np.where(np.isnan(oz), z, oz)
        return z


# ════════════════════════════════════════════════════════════ pose estimator
@dataclass
class PoseEstimate:
    xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    heading_deg: float = 0.0
    drift_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    drift_heading: float = 0.0
    match_rmse_m: float = 0.0
    corrected: bool = False


class PoseTracker:
    """Use RTK + dual-antenna heading as the prior and refine it with scan matching.

    With an RTK FIX the position error is 1-2 cm and drift stays small, but nearby
    structures or slopes can drop it to FLOAT, where error grows to tens of cm.
    Scan matching covers those gaps.
    """

    def __init__(self, cfg, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng(13)
        s = cfg.section("slam.pose")
        self.rtk_sigma = float(s.get("rtk_sigma_m", 0.015))
        self.heading_sigma = float(cfg.get("calibration.heading_sigma_deg", 0.18))
        self.drift_rate = float(s.get("drift_rate_m_per_min", 0.06))
        self.float_prob = float(s.get("rtk_float_probability", 0.015))
        self.float_sigma = float(s.get("rtk_float_sigma_m", 0.25))
        self.match_gain = float(s.get("scan_match_gain", 0.55))
        self.min_points = int(s.get("scan_match_min_points", 250))
        self.state = PoseEstimate()
        self._float_until = -1.0

    def update(self, t: float, dt: float, true_xy, true_heading_deg: float,
               n_points: int) -> PoseEstimate:
        st = self.state
        # Slow drift accumulation
        st.drift_xy = st.drift_xy + self.rng.normal(
            0.0, self.drift_rate / 60.0 * max(dt, 1e-3), size=2)
        st.drift_heading += float(self.rng.normal(0.0, 0.02 * dt))

        if t > self._float_until and self.rng.random() < self.float_prob * dt:
            self._float_until = t + float(self.rng.uniform(3.0, 12.0))
        sigma = self.float_sigma if t <= self._float_until else self.rtk_sigma

        st.xy = np.asarray(true_xy, float) + st.drift_xy + self.rng.normal(0, sigma, 2)
        st.heading_deg = true_heading_deg + st.drift_heading \
            + float(self.rng.normal(0, self.heading_sigma))

        # Scan matching: pull drift back down when there are enough points
        st.corrected = n_points >= self.min_points
        if st.corrected:
            st.drift_xy *= (1.0 - self.match_gain * min(1.0, dt * 10))
            st.drift_heading *= (1.0 - self.match_gain * min(1.0, dt * 10))
        st.match_rmse_m = float(np.linalg.norm(st.drift_xy)) + sigma
        return st


# ════════════════════════════════════════════════════════════ SLAM ground map
class SlamMap:
    """Confidence-weighted accumulation grid, with change detection since digging alters the ground."""

    def __init__(self, cfg, extent_x: float, extent_y: float):
        s = cfg.section("slam.map")
        self.grid_m = float(s.get("grid_m", 0.25))
        self.change_threshold = float(s.get("change_threshold_m", 0.12))
        self.change_alpha = float(s.get("change_alpha", 0.6))
        self.min_alpha = float(s.get("min_alpha", 0.08))
        self.decay_per_s = float(s.get("confidence_decay_per_s", 0.004))
        nx = max(2, int(round(extent_x / self.grid_m)) + 1)
        ny = max(2, int(round(extent_y / self.grid_m)) + 1)
        self.z = np.full((nx, ny), np.nan, np.float32)
        self.conf = np.zeros((nx, ny), np.float32)
        self.updated_at = np.zeros((nx, ny), np.float32)
        self.extent_x, self.extent_y = extent_x, extent_y

    # ------------------------------------------------------------------ accumulate
    def integrate(self, points: np.ndarray, t: float, pose_sigma: float = 0.02) -> int:
        if len(points) == 0:
            return 0
        nx, ny = self.z.shape
        ix = np.clip(np.round(points[:, 0] / self.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(points[:, 1] / self.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        zz = points[:, 2].astype(np.float32)

        # Per-cell median is robust to outliers. Sorting once by (cell, height) puts
        # each cell's median at the middle of its run, so np.median is not called
        # per cell. This used to be ~200k calls per scan and 90% of total sim time.
        flat = ix * ny + iy
        order = np.lexsort((zz, flat))
        flat_s, zz_s = flat[order], zz[order]
        bounds = np.flatnonzero(np.r_[True, flat_s[1:] != flat_s[:-1], True])
        lo, hi = bounds[:-1], bounds[1:]
        cells = flat_s[lo]
        n = hi - lo
        mid = lo + (n - 1) // 2
        meas = zz_s[mid]
        even = (n % 2) == 0
        if even.any():
            upper = zz_s[np.minimum(mid + 1, hi - 1)]
            meas = np.where(even, 0.5 * (meas + upper), meas)
        meas = meas.astype(np.float32)
        counts = n.astype(np.float32)

        ci, cj = cells // ny, cells % ny
        cur = self.z[ci, cj]
        conf = self.conf[ci, cj]
        fresh = np.isnan(cur)

        w = np.minimum(counts, 8.0) / (1.0 + pose_sigma * 20.0)
        alpha = np.maximum(self.min_alpha, w / (conf + w))
        # When digging lowers the ground, old averages must be discarded quickly
        changed = (~fresh) & (np.abs(meas - np.nan_to_num(cur)) > self.change_threshold)
        alpha = np.where(changed, np.maximum(alpha, self.change_alpha), alpha)

        new_z = np.where(fresh, meas, np.nan_to_num(cur) + alpha * (meas - np.nan_to_num(cur)))
        self.z[ci, cj] = new_z.astype(np.float32)
        self.conf[ci, cj] = np.where(changed, w, conf + w).astype(np.float32)
        self.updated_at[ci, cj] = np.float32(t)
        return int(len(cells))

    def decay(self, t: float) -> None:
        """Decay confidence of stale cells (the ground may have changed)."""
        age = np.maximum(0.0, t - self.updated_at)
        self.conf *= np.exp(-self.decay_per_s * age).astype(np.float32)

    # ------------------------------------------------------------------ query
    def _idx(self, x, y):
        nx, ny = self.z.shape
        ix = np.clip(np.round(np.asarray(x) / self.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(np.asarray(y) / self.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        return ix, iy

    def elevation_at(self, x, y, default: float = 0.0):
        ix, iy = self._idx(x, y)
        v = self.z[ix, iy]
        return np.where(np.isnan(v), default, v)

    def confidence_at(self, x, y):
        ix, iy = self._idx(x, y)
        return self.conf[ix, iy]

    def coverage(self) -> float:
        return float(np.mean(~np.isnan(self.z)))

    def stats(self) -> dict:
        known = ~np.isnan(self.z)
        return {
            "coverage": float(known.mean()),
            "cells_known": int(known.sum()),
            "conf_mean": float(self.conf[known].mean()) if known.any() else 0.0,
            "grid_m": self.grid_m,
        }

    def payload(self, lod_m: float = 0.5) -> dict:
        step = max(1, int(round(lod_m / self.grid_m)))
        sub = self.z[::step, ::step]
        cf = self.conf[::step, ::step]
        nx, ny = sub.shape
        filled = np.nan_to_num(sub, nan=-99.0)
        return {
            "nx": int(nx), "ny": int(ny), "step_m": float(self.grid_m * step),
            "origin": [float(-(self.z.shape[0] - 1) / 2.0 * self.grid_m),
                       float(-(self.z.shape[1] - 1) / 2.0 * self.grid_m)],
            "z": [round(float(v), 3) for v in filled.ravel()],
            "conf": [round(float(v), 2) for v in cf.ravel()],
        }


# ════════════════════════════════════════════════════ residual patch vs. plan
class ResidualField:
    """SLAM ground surface minus plan surface: the 'remaining work' map the transformer sees.

    Sliced in polar coordinates around the swing axis. Each token is the cut profile
    along one bearing, so attention can directly compare how much is left per bearing.
    """

    def __init__(self, cfg):
        s = cfg.section("slam.residual")
        self.n_r = int(s.get("n_radial", 10))
        self.n_a = int(s.get("n_angular", 9))
        self.margin_r = float(s.get("margin_r_m", 0.8))
        self.margin_a = float(s.get("margin_a_deg", 8.0))
        self.clip_m = float(s.get("clip_m", 1.5))
        self.tolerance_m = float(s.get("tolerance_m", 0.05))

    @property
    def n_cells(self) -> int:
        return self.n_r * self.n_a

    @property
    def token_dim(self) -> int:
        return self.n_r * 2            # per bearing: (residual profile, confidence profile)

    def _grid(self, plan):
        """Polar grid fixed to the plan sector (including the margin).

        Fixing it to the plan frame instead of the swing frame keeps the residual map
        stationary, which makes learning much easier. Where the machine is currently
        facing comes from the proprioceptive channel (``swing_rel_deg``).
        """
        rs = np.linspace(max(0.5, plan.radius_inner_m - self.margin_r),
                         plan.radius_outer_m + self.margin_r, self.n_r)
        half = plan.sector_span_deg / 2.0 + self.margin_a
        das = np.linspace(-half, half, self.n_a)
        A, R = np.meshgrid(das, rs, indexing="ij")          # (n_a, n_r)
        ang = (plan.sector_center_deg + A) * D2R
        return R * np.cos(ang), R * np.sin(ang)

    def sample(self, slam_map: SlamMap, plan, terrain, swing_deg: float = 0.0) -> dict:
        """(n_a, n_r) residual and confidence grids plus tokens."""
        X, Y = self._grid(plan)
        fallback = terrain.base_elevation
        zs = np.asarray(slam_map.elevation_at(X, Y, fallback), float)
        cf = np.asarray(slam_map.confidence_at(X, Y), float)
        known = np.asarray(~np.isnan(slam_map.z[slam_map._idx(X, Y)]), float)

        nx, ny = terrain.z0.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        tz = terrain.z0[ix, iy] - plan.depth_below_surface_m
        rr = np.hypot(X, Y)
        aa = np.degrees(np.arctan2(Y, X))
        da = ((aa - plan.sector_center_deg + 180.0) % 360.0) - 180.0
        inplan = ((rr >= plan.radius_inner_m) & (rr <= plan.radius_outer_m)
                  & (np.abs(da) <= plan.sector_span_deg / 2.0)).astype(float)

        resid = (zs - tz) * inplan
        resid = np.clip(resid, -self.clip_m, self.clip_m)
        conf = np.clip(cf / 8.0, 0.0, 1.0) * known

        return {
            "residual": resid.astype(np.float32),        # (n_a, n_r)
            "confidence": conf.astype(np.float32),
            "inplan": inplan.astype(np.float32),
            "tokens": np.concatenate([resid, conf], axis=1).astype(np.float32),  # (n_a, 2*n_r)
        }

    # ------------------------------------------------------------- objective metrics
    def objective(self, surface_at, plan, terrain, known_at=None) -> dict:
        """RMSE of the residual vs. plan and the fraction within tolerance.

        Pass ``surface_at(x, y) -> z`` to compute the same metrics on either the SLAM
        map or ground truth. Model input uses SLAM; evaluation uses ground truth.
        """
        X, Y, TZ = plan.cell_arrays(terrain)
        total = int(len(X))
        if total == 0:
            return {"rmse_m": 0.0, "mae_m": 0.0, "conformance": 0.0,
                    "overcut_cells": 0, "remaining_m3": 0.0,
                    "cells": 0, "plan_cells": 0, "coverage": 0.0}
        Z = np.asarray(surface_at(X, Y), float)
        d_all = Z - TZ
        if known_at is not None:
            m = np.asarray(known_at(X, Y), bool)
            d_all = d_all[m]
        res = d_all
        over = np.maximum(d_all, 0.0)
        if res.size == 0:
            return {"rmse_m": 0.0, "mae_m": 0.0, "conformance": 0.0,
                    "overcut_cells": 0, "remaining_m3": 0.0,
                    "cells": 0, "plan_cells": total, "coverage": 0.0}
        a = np.asarray(res)
        cell = terrain.grid_m ** 2
        return {
            "rmse_m": float(np.sqrt(np.mean(a ** 2))),
            "mae_m": float(np.mean(np.abs(a))),
            "conformance": float(np.mean(np.abs(a) <= self.tolerance_m)),
            "overcut_cells": int(np.sum(a < -self.tolerance_m)),
            "remaining_m3": float(np.sum(over) * cell),
            "cells": int(len(a)), "plan_cells": total,
            "coverage": float(len(a) / max(1, total)),
        }


# ════════════════════════════════════════════════════════════ full pipeline
class SlamPipeline:
    """Runs scanner + pose estimator + map + residual field together."""

    def __init__(self, cfg, terrain, plan, rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.terrain = terrain
        self.plan = plan
        self.rng = rng or np.random.default_rng(17)
        self.scanner = LidarScanner(cfg, terrain, self.rng)
        self.tracker = PoseTracker(cfg, self.rng)
        ex = cfg.section("site.extent_m")
        self.map = SlamMap(cfg, float(ex.get("x", 60)), float(ex.get("y", 60)))
        self.field = ResidualField(cfg)
        self.scan_hz = float(cfg.get("sensors.lidar.0.rate_hz", 10))
        self._next_scan = 0.0
        self.last = {"points": 0, "cells": 0, "scan_t": -1.0}
        self._cached = None

    def step(self, t: float, dt: float, swing_deg: float) -> dict | None:
        """Update the map on the scan schedule. Returns a result only on updated frames."""
        if t < self._next_scan:
            return None
        self._next_scan = t + 1.0 / max(self.scan_hz, 1e-3)

        sc = self.scanner.scan(swing_deg)
        pts = sc["points"]
        pose = self.tracker.update(t, dt, (0.0, 0.0), 0.0, len(pts))

        if len(pts):
            # Apply the estimated pose error to the points (the SLAM map is in the estimated frame)
            c, s = math.cos(pose.drift_heading * D2R), math.sin(pose.drift_heading * D2R)
            rot = np.array([[c, -s], [s, c]])
            pts = pts.copy()
            pts[:, :2] = pts[:, :2] @ rot.T + pose.drift_xy
        cells = self.map.integrate(pts, t, pose_sigma=pose.match_rmse_m)
        self.map.decay(t)
        self.last = {"points": int(len(pts)), "cells": cells, "scan_t": t,
                     "n_raw": sc["n_raw"]}
        self._cached = None
        return self.last

    def residual(self, swing_deg: float = 0.0) -> dict:
        return self.field.sample(self.map, self.plan, self.terrain, swing_deg)

    def objective_slam(self) -> dict:
        def known(X, Y):
            ix, iy = self.map._idx(X, Y)
            return ~np.isnan(self.map.z[ix, iy])
        return self.field.objective(
            lambda X, Y: self.map.elevation_at(X, Y, self.terrain.base_elevation),
            self.plan, self.terrain, known_at=known)

    def objective_truth(self) -> dict:
        def truth(X, Y):
            nx, ny = self.terrain.z.shape
            ix = np.clip(np.round(np.asarray(X) / self.terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
            iy = np.clip(np.round(np.asarray(Y) / self.terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
            return self.terrain.z[ix, iy]
        return self.field.objective(truth, self.plan, self.terrain)

    def info(self) -> dict:
        st = self.map.stats()
        p = self.tracker.state
        return {
            **st,
            "last_points": self.last.get("points", 0),
            "last_cells": self.last.get("cells", 0),
            "pose_drift_m": round(float(np.linalg.norm(p.drift_xy)), 4),
            "pose_heading_drift_deg": round(float(p.drift_heading), 4),
            "match_rmse_m": round(float(p.match_rmse_m), 4),
            "scan_matched": bool(p.corrected),
            "scan_hz": self.scan_hz,
        }
