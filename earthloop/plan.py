"""Earthwork plans: the work region and the target surface the machine must reach.

``CutPlan``   fan-shaped (pie) cut region around a fixed excavator, cut lift by lift.
``StripPlan`` rectangular strip for travelling machines (dozer, roller): lanes across,
              passes along. Cut, fill or compaction targets depending on the task.

Both expose the same interface (see machines/base.py) so the SLAM residual field,
the objective metrics, the viewport and the plan UI do not depend on the plan type.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np


def _wrap180(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


# Use-case completion. ``spec`` comes from machines/<kind>.json (use_cases[].done) and names
# limits on the objective metrics; ``metrics`` is objective_truth plus task extras.
DONE_CRITERIA = {
    # key in spec        metric key            op     label
    "conformance_min":   ("conformance",       ">=",  "Conformance"),
    "overcut_cells_max": ("overcut_cells",     "<=",  "Overcut / overfill cells"),
    "remaining_max_m3":  ("remaining_m3",      "<=",  "Remaining work"),
    "rmse_max_m":        ("rmse_m",            "<=",  "Residual RMSE"),
    "spilled_max_m3":    ("spilled_m3",        "<=",  "Spilled material"),
    "loaded_min_ratio":  ("loaded_ratio",      ">=",  "Loaded / cut"),
    "over_compacted_max": ("over_compacted_cells", "<=", "Over-compacted cells"),
    "fuel_max_l":        ("fuel_l",            "<=",  "Fuel used"),
    "fuel_l_per_m3_max": ("fuel_l_per_m3",     "<=",  "Fuel per m³"),
    "s_per_m3_max":      ("s_per_m3",          "<=",  "Time per m³"),
}


def uc_spec(cfg, task: str) -> dict:
    """The use-case declaration from machines/<kind>.json (``machine.use_cases[]``)."""
    for uc in cfg.get("machine.use_cases", []) or []:
        if uc.get("key") == task:
            return uc
    return {}


def done_spec(cfg, task: str) -> dict:
    return dict(uc_spec(cfg, task).get("done", {}) or {})


DIRECTIONS = {"cut": 1, "fill": -1, "compact": -1}


def objective_spec(cfg, task: str) -> dict:
    """What the learning loop optimizes for this use case, with shared defaults.

    direction       cut | fill | compact  (sign of the residual that counts as work left)
    metric          column of the objective record the dataset labels are built from
    tolerance       conformance / overcut tolerance (m, or compaction units)
    horizon_s, advantage_beta, weight_min, weight_max, aux_loss_weight, use_slam_residual
    """
    base = dict(cfg.section("dataset.objective"))
    base.setdefault("metric", "rmse_m")
    base.setdefault("tolerance", cfg.get("slam.residual.tolerance_m", 0.05))
    base.update({k: v for k, v in (uc_spec(cfg, task).get("objective", {}) or {}).items()
                 if not k.startswith("_")})
    return base


def pattern_spec(cfg, task: str) -> dict:
    """How the teacher works the use case (machines/<kind>.json use_cases[].pattern)."""
    return {k: v for k, v in (uc_spec(cfg, task).get("pattern", {}) or {}).items() if not k.startswith("_")}


def gate_spec(cfg, task: str) -> dict:
    """Validation gates: shared ``validate.gates`` overridden by the use case's ``gates``."""
    g = dict(cfg.section("validate.gates"))
    g.update({k: v for k, v in (uc_spec(cfg, task).get("gates", {}) or {}).items()
              if not k.startswith("_")})
    return g


def completion(spec: dict, metrics: dict) -> dict:
    """Judge a use case against its completion spec.

    Returns ``done`` (all criteria met), ``score`` (mean progress toward the limits,
    0..1) and the per-criterion rows. Without a spec, done means no work left.
    """
    rows, score = [], []
    for key, (mkey, op, label) in DONE_CRITERIA.items():
        if key not in spec or mkey not in metrics:
            continue
        v, lim = float(metrics[mkey]), float(spec[key])
        ok = v >= lim if op == ">=" else v <= lim
        if op == ">=":
            prog = min(1.0, v / lim) if lim > 0 else 1.0
        else:
            prog = 1.0 if v <= lim else max(0.0, 1.0 - (v - lim) / max(abs(lim), 1.0))
        rows.append({"key": key, "label": label, "value": round(v, 4), "limit": lim, "op": op, "pass": bool(ok)})
        score.append(prog)
    if not rows:
        left = float(metrics.get("remaining_m3", 0.0))
        return {"done": left <= 1e-3, "score": 1.0 if left <= 1e-3 else 0.0, "criteria": []}
    return {"done": all(r["pass"] for r in rows), "score": round(float(np.mean(score)), 4),
            "criteria": rows}


@dataclass
class CutPlan:
    """Sector cut plan. ``direction`` = +1: material must be removed (residual > 0 is work left)."""
    task: str = "cut_load"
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
        task = str(p.get("task", "cut_load"))
        obj = cls(
            task=task,
            sector_center_deg=float(p.get("sector_center_deg", 0.0)),
            sector_span_deg=float(p.get("sector_span_deg", 30.0)),
            radius_inner_m=float(p.get("radius_inner_m", 4.0)),
            radius_outer_m=float(p.get("radius_outer_m", 8.5)),
            depth_below_surface_m=float(p.get("depth_below_surface_m", 0.6)),
            lift_thickness_m=float(p.get("lift_thickness_m", 0.15)),
            passes=int(p.get("passes", 4)),
            band_width_m=float(p.get("band_width_m", 1.1)),
        )
        obj.done = done_spec(cfg, task)
        obj.pattern = pattern_spec(cfg, task)
        spec = objective_spec(cfg, task)
        obj.direction = DIRECTIONS.get(str(spec.get("direction", "cut")), 1)
        obj.tolerance = float(spec.get("tolerance", 0.05))
        if "band_width_m" in obj.pattern:
            obj.band_width_m = float(obj.pattern["band_width_m"])
        return obj

    direction: int = 1
    tolerance: float = 0.05
    done: dict = field(default_factory=dict)
    pattern: dict = field(default_factory=dict)

    def completion(self, metrics: dict) -> dict:
        return completion(self.done, metrics)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lifts"] = self.lift_count
        return d

    @staticmethod
    def fields() -> list[dict]:
        """Editable parameters for the plan UI: key, label key, min, max, step, unit."""
        return [
            {"key": "sector_center_deg", "label": "plan.sector_center", "min": -180, "max": 180, "step": 1, "unit": "°"},
            {"key": "sector_span_deg", "label": "plan.sector_span", "min": 5, "max": 120, "step": 1, "unit": "°"},
            {"key": "radius_inner_m", "label": "plan.radius_inner", "min": 2, "max": 9, "step": 0.1, "unit": "m"},
            {"key": "radius_outer_m", "label": "plan.radius_outer", "min": 3, "max": 10.5, "step": 0.1, "unit": "m"},
            {"key": "depth_below_surface_m", "label": "plan.depth", "min": 0.1, "max": 2.5, "step": 0.05, "unit": "m"},
            {"key": "lift_thickness_m", "label": "plan.lift", "min": 0.05, "max": 0.6, "step": 0.01, "unit": "m"},
        ]

    def describe(self, terrain) -> dict:
        return {
            "task": self.task,
            "sector_center_deg": self.sector_center_deg,
            "sector_span_deg": self.sector_span_deg,
            "radius_m": [self.radius_inner_m, self.radius_outer_m],
            "depth_m": self.depth_below_surface_m,
            "lift_m": self.lift_thickness_m, "lifts": self.lift_count,
            "volume_m3": round(self.planned_volume(terrain), 2),
        }

    def summary(self, terrain) -> str:
        d = self.describe(terrain)
        return (f"plan sector {d['sector_center_deg']:.0f}°±{d['sector_span_deg']/2:.0f}°, radius "
                f"{d['radius_m'][0]:.1f}~{d['radius_m'][1]:.1f}m, "
                f"depth {d['depth_m']:.2f}m x {d['lifts']} lifts ({d['volume_m3']:.1f}m³)")

    def log_line(self) -> str:
        return (f"center {self.sector_center_deg:.0f}°, span {self.sector_span_deg:.0f}°, "
                f"radius {self.radius_inner_m:.1f}~{self.radius_outer_m:.1f}m, "
                f"depth {self.depth_below_surface_m:.2f}m ({self.lift_count} lifts)")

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

    def contains_xy(self, X, Y) -> np.ndarray:
        """Vectorized membership test (float mask)."""
        rr = np.hypot(X, Y)
        da = ((np.degrees(np.arctan2(Y, X)) - self.sector_center_deg + 180.0) % 360.0) - 180.0
        return ((rr >= self.radius_inner_m) & (rr <= self.radius_outer_m)
                & (np.abs(da) <= self.sector_span_deg / 2.0)).astype(float)

    def target_z(self, terrain, x: float, y: float) -> float:
        """Plan floor elevation: depth below the original ground."""
        return terrain.original_at(x, y) - self.depth_below_surface_m

    def target_grid(self, terrain, X, Y) -> np.ndarray:
        """Plan floor elevation on arrays of coordinates."""
        nx, ny = terrain.z0.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        return terrain.z0[ix, iy] - self.depth_below_surface_m

    def residual_grid(self, n_a: int, n_r: int, margin_r: float, margin_a: float):
        """Polar token grid fixed to the plan sector (including the margin): (X, Y) of shape (n_a, n_r).

        Fixing it to the plan frame instead of the swing frame keeps the residual map
        stationary, which makes learning much easier. Where the machine is currently
        facing comes from the proprioceptive channel (``swing_rel_deg``).
        """
        rs = np.linspace(max(0.5, self.radius_inner_m - margin_r),
                         self.radius_outer_m + margin_r, n_r)
        half = self.sector_span_deg / 2.0 + margin_a
        das = np.linspace(-half, half, n_a)
        A, R = np.meshgrid(das, rs, indexing="ij")          # (n_a, n_r)
        ang = (self.sector_center_deg + A) * math.pi / 180.0
        return R * np.cos(ang), R * np.sin(ang)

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
            "kind": "sector",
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


@dataclass
class StripPlan:
    """Rectangular strip in a local frame: u along the push direction, v across.

    Tasks
        cut_carry     lower the strip to z0 - depth_m, push material off the far end (spoil)
        spread_fill   raise the strip to z0 + fill_m from a stockpile behind the start
        backfill      fill a trench across the strip back to z0 from a windrow behind it
    """
    task: str = "cut_carry"
    center_x: float = 0.0
    center_y: float = 0.0
    heading_deg: float = 0.0
    length_m: float = 16.0
    width_m: float = 8.0
    depth_m: float = 0.3                 # cut depth below original ground (cut tasks)
    fill_m: float = 0.3                  # fill height above original ground (spread_fill)
    lift_thickness_m: float = 0.1        # layer per pass
    lane_width_m: float = 3.0            # blade width minus overlap
    spoil_length_m: float = 5.0          # dump zone beyond the far end (cut_carry)
    source_length_m: float = 4.0         # stockpile / windrow zone behind the start (fill tasks)
    trench_width_m: float = 4.0          # along u (backfill)
    trench_depth_m: float = 0.8          # below original ground (backfill)

    FILL_TASKS = ("spread_fill", "backfill")

    done: dict = field(default_factory=dict)
    pattern: dict = field(default_factory=dict)
    _direction: int = 0                  # 0 = infer from the task name
    tolerance: float = 0.05

    @classmethod
    def from_config(cls, cfg) -> "StripPlan":
        p = cfg.section("plan")
        kw = {k: p[k] for k in cls.__dataclass_fields__ if k in p and k not in ("done", "_direction", "tolerance", "pattern")}
        obj = cls(**kw)
        obj.done = done_spec(cfg, obj.task)
        obj.pattern = pattern_spec(cfg, obj.task)
        spec = objective_spec(cfg, obj.task)
        obj._direction = DIRECTIONS.get(str(spec.get("direction", "")), 0)
        obj.tolerance = float(spec.get("tolerance", 0.05))
        if "lane_width_m" in obj.pattern:
            obj.lane_width_m = float(obj.pattern["lane_width_m"])
        return obj

    def completion(self, metrics: dict) -> dict:
        return completion(self.done, metrics)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["direction"] = self.direction
        d["lanes"] = self.n_lanes
        d["lifts"] = self.lift_count
        return d

    def update(self, **kw) -> "StripPlan":
        for k, v in kw.items():
            if hasattr(self, k) and v is not None:
                setattr(self, k, type(getattr(self, k))(v))
        return self

    @staticmethod
    def fields() -> list[dict]:
        return [
            {"key": "heading_deg", "label": "plan.heading", "min": -180, "max": 180, "step": 1, "unit": "°"},
            {"key": "length_m", "label": "plan.length", "min": 6, "max": 30, "step": 0.5, "unit": "m"},
            {"key": "width_m", "label": "plan.width", "min": 3, "max": 16, "step": 0.5, "unit": "m"},
            {"key": "depth_m", "label": "plan.cut", "min": 0.05, "max": 1.0, "step": 0.05, "unit": "m"},
            {"key": "fill_m", "label": "plan.fill", "min": 0.05, "max": 1.0, "step": 0.05, "unit": "m"},
            {"key": "lift_thickness_m", "label": "plan.lift", "min": 0.05, "max": 0.4, "step": 0.01, "unit": "m"},
        ]

    # --------------------------------------------------------------- frame
    @property
    def direction(self) -> int:
        if self._direction:
            return self._direction
        return -1 if self.task in self.FILL_TASKS else 1

    @property
    def is_fill(self) -> bool:
        return self.direction < 0

    @property
    def n_lanes(self) -> int:
        return max(1, int(math.ceil(self.width_m / max(self.lane_width_m, 0.1) - 1e-6)))

    @property
    def lift_count(self) -> int:
        h = self.fill_m if self.is_fill else self.depth_m
        if self.task == "backfill":
            h = self.trench_depth_m
        return max(1, int(math.ceil(h / max(self.lift_thickness_m, 1e-3))))

    @property
    def u_range(self) -> tuple[float, float]:
        """Along-track extent of the work region."""
        if self.task == "backfill":
            return (-self.trench_width_m / 2.0, self.trench_width_m / 2.0)
        return (-self.length_m / 2.0, self.length_m / 2.0)

    @property
    def u_start(self) -> float:
        """Where a pass starts (behind the work region)."""
        return self.u_range[0] - 1.5

    @property
    def source_u(self) -> float | None:
        """Centre of the stockpile / windrow zone (fill tasks)."""
        if not self.is_fill:
            return None
        return self.u_range[0] - 1.0 - self.source_length_m / 2.0

    @property
    def spoil_u(self) -> float | None:
        if self.is_fill:
            return None
        return self.u_range[1] + self.spoil_length_m / 2.0

    def lane_v(self, i: int) -> float:
        n = self.n_lanes
        lane_w = self.width_m / n
        return -self.width_m / 2.0 + lane_w * (i + 0.5)

    def to_local(self, x, y):
        h = math.radians(self.heading_deg)
        dx = np.asarray(x, float) - self.center_x
        dy = np.asarray(y, float) - self.center_y
        return dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)

    def to_world(self, u, v):
        h = math.radians(self.heading_deg)
        u = np.asarray(u, float); v = np.asarray(v, float)
        return (self.center_x + u * math.cos(h) - v * math.sin(h),
                self.center_y + u * math.sin(h) + v * math.cos(h))

    # --------------------------------------------------------------- geometry
    def contains(self, x: float, y: float) -> bool:
        return bool(self.contains_xy(x, y) > 0)

    def contains_xy(self, X, Y) -> np.ndarray:
        u, v = self.to_local(X, Y)
        lo, hi = self.u_range
        return ((u >= lo) & (u <= hi) & (np.abs(v) <= self.width_m / 2.0)).astype(float)

    def in_zone(self, x: float, y: float, zone: str) -> bool:
        """'source' (stockpile) or 'spoil' zone membership."""
        u, v = self.to_local(x, y)
        if abs(float(v)) > self.width_m / 2.0:
            return False
        if zone == "source" and self.source_u is not None:
            return abs(float(u) - self.source_u) <= self.source_length_m / 2.0 + 0.5
        if zone == "spoil" and self.spoil_u is not None:
            return abs(float(u) - self.spoil_u) <= self.spoil_length_m / 2.0 + 0.5
        return False

    def _offset(self) -> float:
        """Target surface offset from the original ground inside the work region."""
        if self.task == "spread_fill":
            return self.fill_m
        if self.task == "backfill":
            return 0.0
        return -self.depth_m

    def target_z(self, terrain, x: float, y: float) -> float:
        return terrain.original_at(x, y) + self._offset()

    def target_grid(self, terrain, X, Y) -> np.ndarray:
        nx, ny = terrain.z0.shape
        ix = np.clip(np.round(np.asarray(X) / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(np.asarray(Y) / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        return terrain.z0[ix, iy] + self._offset()

    def floor_z(self, terrain, x: float, y: float) -> float | None:
        """Design-surface protection for cutting: never cut below this."""
        if self.contains(x, y):
            return self.target_z(terrain, x, y)
        if self.is_fill and not self.in_zone(x, y, "source"):
            return terrain.original_at(x, y)          # do not dig the original ground
        return None if not self.is_fill else terrain.original_at(x, y) - 1e-3

    def ceiling_z(self, terrain, x: float, y: float) -> float | None:
        """Protection for depositing: never fill above this."""
        if self.contains(x, y):
            return self.target_z(terrain, x, y)
        if self.is_fill:
            return terrain.original_at(x, y) + (2.0 if self.in_zone(x, y, "source") else 0.0)
        return None

    def residual_grid(self, n_a: int, n_r: int, margin_r: float, margin_a: float):
        """Lane tokens: (X, Y) of shape (n_a lanes, n_r cells along u). ``margin_a`` is metres across."""
        lo, hi = self.u_range
        us = np.linspace(lo - margin_r, hi + margin_r, n_r)
        half = self.width_m / 2.0 + margin_a
        vs = np.linspace(-half, half, n_a)
        V, U = np.meshgrid(vs, us, indexing="ij")          # (n_a, n_r)
        return self.to_world(U, V)

    def cell_arrays(self, terrain):
        key = (id(terrain), self.task, self.center_x, self.center_y, self.heading_deg,
               self.length_m, self.width_m, self.depth_m, self.fill_m, self.trench_width_m,
               terrain.grid_m)
        if getattr(self, "_cache_key", None) == key:
            return self._cache
        g = terrain.grid_m
        lo, hi = self.u_range
        # Oversample the local frame, snap to the DEM grid and drop duplicates so every
        # grid cell inside the region appears exactly once at any heading
        us = np.arange(lo, hi + g / 4.0, g / 2.0)
        vs = np.arange(-self.width_m / 2.0, self.width_m / 2.0 + g / 4.0, g / 2.0)
        U, V = np.meshgrid(us, vs, indexing="ij")
        X, Y = self.to_world(U.ravel(), V.ravel())
        X = np.round(X / g) * g
        Y = np.round(Y / g) * g
        keep = self.contains_xy(X, Y) > 0
        X, Y = X[keep], Y[keep]
        pts = np.unique(np.stack([X, Y], 1), axis=0)
        X, Y = pts[:, 0], pts[:, 1]
        TZ = self.target_grid(terrain, X, Y) if len(X) else np.zeros(0)
        self._cache_key = key
        self._cache = (X, Y, TZ)
        return self._cache

    def sample_cells(self, terrain, step_mult: int = 1):
        X, Y, _ = self.cell_arrays(terrain)
        for x, y in zip(X[::step_mult], Y[::step_mult]):
            yield float(x), float(y)

    # --------------------------------------------------------------- quantities
    def planned_volume(self, terrain) -> float:
        X, Y, TZ = self.cell_arrays(terrain)
        if len(X) == 0:
            return 0.0
        nx, ny = terrain.z0.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        base = terrain.z0[ix, iy]
        if self.task == "backfill":
            base = base - self.trench_depth_m
        return float(np.sum(np.abs(TZ - base)) * terrain.grid_m ** 2)

    def remaining_volume(self, terrain) -> float:
        X, Y, TZ = self.cell_arrays(terrain)
        if len(X) == 0:
            return 0.0
        nx, ny = terrain.z.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        d = self.direction * (terrain.z[ix, iy] - TZ)
        return float(np.sum(np.maximum(d, 0.0)) * terrain.grid_m ** 2)

    def progress(self, terrain) -> float:
        planned = self.planned_volume(terrain)
        if planned <= 1e-9:
            return 1.0
        return float(min(1.0, max(0.0, 1.0 - self.remaining_volume(terrain) / planned)))

    def next_target(self, terrain) -> tuple[float, float, float] | None:
        """Next work point and the target elevation for the current layer.

        Lanes are worked in order; inside a lane the pass runs from the start end
        forward, so the boundary between done and not-done stays readable in the
        residual map (the same sweep logic as the excavator's band order).
        """
        X, Y, TZ = self.cell_arrays(terrain)
        if len(X) == 0:
            return None
        nx, ny = terrain.z.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        cur = terrain.z[ix, iy]
        excess = self.direction * (cur - TZ)              # > 0: work left on this cell
        tol = max(0.02, self.lift_thickness_m * 0.35)
        todo = excess > tol
        if not todo.any():
            k = int(np.argmax(excess))
            if excess[k] <= 1e-3:
                return None
            todo = np.zeros_like(excess, bool)
            todo[k] = True
        u, v = self.to_local(X, Y)
        lane = np.clip(((v + self.width_m / 2.0) / (self.width_m / self.n_lanes)).astype(int),
                       0, self.n_lanes - 1)
        key = np.where(todo, self.lane_rank(lane) * 1e4 + (u - self.u_range[0]), np.inf)
        if self.is_fill:
            # Lanes whose stockpile is used up go last: the material has to come from elsewhere
            left = self.source_left(terrain)
            empty = np.array([left[int(l)] < 0.5 for l in lane])
            key = np.where(empty, key + 1e6, key)
        k = int(np.argmin(key))
        if not np.isfinite(key[k]):
            return None
        lift = max(self.lift_thickness_m, 1e-3)
        if self.is_fill:
            z_lift = min(float(TZ[k]), float(cur[k]) + lift)
        else:
            z_lift = max(float(TZ[k]), float(cur[k]) - lift)
        return float(X[k]), float(Y[k]), z_lift

    def source_left(self, terrain) -> np.ndarray:
        """Stockpile material (m³) still above the original ground, per lane (fill tasks)."""
        out = np.zeros(self.n_lanes)
        if self.source_u is None:
            return out
        g = terrain.grid_m
        us = np.arange(self.source_u - self.source_length_m / 2.0, self.source_u + self.source_length_m / 2.0 + g / 4.0, g / 2.0)
        nx, ny = terrain.z.shape
        for i in range(self.n_lanes):
            lane_w = self.width_m / self.n_lanes
            vs = np.arange(self.lane_v(i) - lane_w / 2.0, self.lane_v(i) + lane_w / 2.0 + g / 4.0, g / 2.0)
            U, V = np.meshgrid(us, vs, indexing="ij")
            X, Y = self.to_world(U.ravel(), V.ravel())
            ix = np.clip(np.round(X / g + (nx - 1) / 2.0).astype(int), 0, nx - 1)
            iy = np.clip(np.round(Y / g + (ny - 1) / 2.0).astype(int), 0, ny - 1)
            cells = np.unique(ix * ny + iy)
            ci, cj = cells // ny, cells % ny
            out[i] = float(np.sum(np.maximum(terrain.z[ci, cj] - terrain.z0[ci, cj], 0.0)) * g * g)
        return out

    def lane_of(self, x: float, y: float) -> int:
        _, v = self.to_local(x, y)
        return int(np.clip((float(v) + self.width_m / 2.0) / (self.width_m / self.n_lanes),
                           0, self.n_lanes - 1))

    def lane_rank(self, lane):
        """Work order of lanes (pattern.lane_order): sequential (one side to the other),
        centre_out (middle first, then alternating sides), alternate (every other lane,
        then the ones in between, as when side walls of a slot are wanted)."""
        order = str(getattr(self, "pattern", {}).get("lane_order", "sequential"))
        n = self.n_lanes
        lane = np.asarray(lane)
        if order == "centre_out":
            mid = (n - 1) / 2.0
            return np.abs(lane - mid) * 2.0 + (lane > mid)
        if order == "alternate":
            return np.where(lane % 2 == 0, lane / 2.0, n + lane / 2.0)
        return lane.astype(float)

    # --------------------------------------------------------------- representation
    def describe(self, terrain) -> dict:
        return {
            "task": self.task, "heading_deg": self.heading_deg,
            "size_m": [self.length_m, self.width_m],
            "offset_m": self._offset(), "lift_m": self.lift_thickness_m,
            "lifts": self.lift_count, "lanes": self.n_lanes,
            "volume_m3": round(self.planned_volume(terrain), 2),
        }

    def summary(self, terrain) -> str:
        d = self.describe(terrain)
        return (f"plan strip {d['size_m'][0]:.0f}x{d['size_m'][1]:.0f}m @ {d['heading_deg']:.0f}°, "
                f"task {d['task']}, target {d['offset_m']:+.2f}m x {d['lifts']} layers, "
                f"{d['lanes']} lanes ({d['volume_m3']:.1f}m³)")

    def log_line(self) -> str:
        return (f"task {self.task}, heading {self.heading_deg:.0f}°, "
                f"{self.length_m:.1f}x{self.width_m:.1f}m, offset {self._offset():+.2f}m "
                f"({self.lift_count} layers, {self.n_lanes} lanes)")

    def mesh_payload(self, terrain, arc_steps: int = 24) -> dict:
        """Strip prism for three.js: pairs of (left, right) edge points along u."""
        lo, hi = self.u_range
        us = np.linspace(lo, hi, arc_steps)
        top, bottom = [], []
        for u in us:
            for v in (-self.width_m / 2.0, self.width_m / 2.0):
                x, y = (float(a) for a in self.to_world(u, v))
                top.append([round(x, 3), round(y, 3), round(terrain.original_at(x, y), 3)])
                bottom.append([round(x, 3), round(y, 3), round(self.target_z(terrain, x, y), 3)])
        return {
            "kind": "strip", "task": self.task,
            "heading_deg": self.heading_deg, "length_m": self.length_m, "width_m": self.width_m,
            "offset_m": self._offset(), "lift_thickness_m": self.lift_thickness_m,
            "lifts": self.lift_count, "lanes": self.n_lanes,
            "arc_steps": arc_steps, "top": top, "bottom": bottom,
        }


@dataclass
class CompactionPlan(StripPlan):
    """Strip to be compacted to a target relative density. The 'surface' here is the
    compaction map, not elevation: residual = measured - target, work left where it is
    negative, over-compaction where it exceeds the tolerance.

    Tasks: compact_static (drum rolling only), compact_vibratory (vibration on).
    """
    task: str = "compact_vibratory"
    target_compaction: float = 1.0
    passes: int = 6                      # nominal pass count the plan assumes
    layer_m: float = 0.3                 # lift thickness being compacted (settlement scale)

    FILL_TASKS = ("compact_static", "compact_vibratory")

    @property
    def direction(self) -> int:
        return self._direction or -1

    @property
    def is_fill(self) -> bool:
        return False

    @property
    def source_u(self):
        return None

    @property
    def spoil_u(self):
        return None

    @property
    def lift_count(self) -> int:
        return int(self.passes)

    @property
    def vibratory(self) -> bool:
        return self.task == "compact_vibratory"

    @staticmethod
    def fields() -> list[dict]:
        return [
            {"key": "heading_deg", "label": "plan.heading", "min": -180, "max": 180, "step": 1, "unit": "°"},
            {"key": "length_m", "label": "plan.length", "min": 6, "max": 30, "step": 0.5, "unit": "m"},
            {"key": "width_m", "label": "plan.width", "min": 3, "max": 16, "step": 0.5, "unit": "m"},
            {"key": "target_compaction", "label": "plan.target_compaction", "min": 0.8, "max": 1.05, "step": 0.01, "unit": ""},
            {"key": "passes", "label": "plan.passes", "min": 2, "max": 12, "step": 1, "unit": ""},
        ]

    # --- the 'surface' is compaction
    def target_z(self, terrain, x: float, y: float) -> float:
        return self.target_compaction

    def target_grid(self, terrain, X, Y) -> np.ndarray:
        return np.full(np.shape(X), self.target_compaction, float)

    def column_base(self, terrain, X, Y) -> np.ndarray:
        """Ground elevation under the residual columns drawn in the 3D view."""
        nx, ny = terrain.z.shape
        ix = np.clip(np.round(np.asarray(X) / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(np.asarray(Y) / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        return terrain.z[ix, iy]

    def floor_z(self, terrain, x, y):
        return None

    def ceiling_z(self, terrain, x, y):
        return None

    def _cells(self, terrain):
        X, Y, TZ = self.cell_arrays(terrain)
        nx, ny = terrain.z.shape
        ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
        iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
        if getattr(self, "_planned_key", None) != id(terrain):
            # Initial deficit, taken the first time this terrain is seen (scene build)
            self._planned = float(np.sum(np.maximum(TZ - terrain.compaction[ix, iy], 0.0)) * terrain.grid_m ** 2) if len(X) else 0.0
            self._planned_key = id(terrain)
        return X, Y, TZ, ix, iy

    def planned_volume(self, terrain) -> float:
        """Compaction deficit at the start, in (relative density x m²)."""
        self._cells(terrain)
        return self._planned

    def remaining_volume(self, terrain) -> float:
        X, Y, TZ, ix, iy = self._cells(terrain)
        if len(X) == 0:
            return 0.0
        return float(np.sum(np.maximum(TZ - terrain.compaction[ix, iy], 0.0)) * terrain.grid_m ** 2)

    def next_target(self, terrain) -> tuple[float, float, float] | None:
        """Next cell below target compaction in lane order; z = ground there."""
        X, Y, TZ, ix, iy = self._cells(terrain)
        if len(X) == 0:
            return None
        deficit = TZ - terrain.compaction[ix, iy]
        tol = float(getattr(self, "tolerance", 0.03))
        todo = deficit > tol
        if not todo.any():
            return None
        u, v = self.to_local(X, Y)
        lane = np.clip(((v + self.width_m / 2.0) / (self.width_m / self.n_lanes)).astype(int),
                       0, self.n_lanes - 1)
        # A lane is finished once the share of its cells still below target is small
        # (the same 90 % rule as the completion spec); the stragglers are strip-edge
        # cells the drum only grazes, and rolling the whole lane for them is waste.
        done_share = float(self.pattern.get("lane_done_share", 0.9)) if hasattr(self, "pattern") else 0.9
        for k in range(self.n_lanes):
            m = lane == k
            if m.any() and float(np.mean(~todo[m])) >= done_share:
                todo[m] = False
        if not todo.any():
            return None
        key = np.where(todo, self.lane_rank(lane) * 1e4 + (u - self.u_range[0]), np.inf)
        k = int(np.argmin(key))
        return float(X[k]), float(Y[k]), float(terrain.z[ix[k], iy[k]])

    def lane_deficit(self, terrain, lane: int) -> float:
        X, Y, TZ, ix, iy = self._cells(terrain)
        if len(X) == 0:
            return 0.0
        u, v = self.to_local(X, Y)
        ln = np.clip(((v + self.width_m / 2.0) / (self.width_m / self.n_lanes)).astype(int), 0, self.n_lanes - 1)
        d = np.maximum(TZ - terrain.compaction[ix, iy], 0.0)[ln == lane]
        return float(d.mean()) if len(d) else 0.0

    def describe(self, terrain) -> dict:
        return {
            "task": self.task, "heading_deg": self.heading_deg,
            "size_m": [self.length_m, self.width_m],
            "target_compaction": self.target_compaction, "passes": self.passes,
            "lanes": self.n_lanes, "vibratory": self.vibratory,
            "deficit": round(self.planned_volume(terrain), 2),
        }

    def summary(self, terrain) -> str:
        d = self.describe(terrain)
        return (f"plan strip {d['size_m'][0]:.0f}x{d['size_m'][1]:.0f}m @ {d['heading_deg']:.0f}°, "
                f"task {d['task']}, target compaction {d['target_compaction']:.2f} "
                f"({'vibratory' if d['vibratory'] else 'static'}, {d['passes']} passes nominal), "
                f"{d['lanes']} lanes, deficit {d['deficit']:.1f}")

    def log_line(self) -> str:
        return (f"task {self.task}, heading {self.heading_deg:.0f}°, "
                f"{self.length_m:.1f}x{self.width_m:.1f}m, target {self.target_compaction:.2f}, "
                f"{self.passes} passes, {self.n_lanes} lanes")

    def mesh_payload(self, terrain, arc_steps: int = 24) -> dict:
        lo, hi = self.u_range
        us = np.linspace(lo, hi, arc_steps)
        top, bottom = [], []
        for u in us:
            for v in (-self.width_m / 2.0, self.width_m / 2.0):
                x, y = (float(a) for a in self.to_world(u, v))
                z = terrain.elevation_at(x, y)
                top.append([round(x, 3), round(y, 3), round(z + 0.02, 3)])
                bottom.append([round(x, 3), round(y, 3), round(z - 0.12, 3)])
        return {
            "kind": "strip", "task": self.task,
            "heading_deg": self.heading_deg, "length_m": self.length_m, "width_m": self.width_m,
            "target_compaction": self.target_compaction, "passes": self.passes,
            "lifts": self.passes, "lanes": self.n_lanes,
            "arc_steps": arc_steps, "top": top, "bottom": bottom,
        }
