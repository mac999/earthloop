"""Work-site setup: ground DEM, original ground, plan sector, dump truck, machine, LiDAR.

Acquisition, validation, autorun and the web view all build the scene here so they
stay consistent. It used to be built in five separate places, and fixing one would
leave the others out of sync.

Setup order

    1) Ground DEM: keeps z0 (original ground) and z (current ground) separately.
       Cutting lowers only z; z0 stays as the reference for the plan surface
       (= original ground - cut depth).
    2) Plan sector: a fan-shaped area within the machine's swing range.
    3) Dump truck: placed within arm reach, on a bearing clear of the plan sector,
       and automatically moved to gently sloped ground.
    4) Machine: design-surface (plan floor) protection enabled, as in commercial MC.
    5) LiDAR SLAM: the truck is registered as an obstacle so it appears in scans
       and casts a shadow behind it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import JointState
from .plan import CutPlan
from .sim import ExcavatorSim, ScriptedOperator
from .slam import SlamPipeline
from .terrain import Terrain
from .truck import DumpTruck


@dataclass
class Scene:
    cfg: object
    rng: np.random.Generator
    terrain: Terrain
    plan: CutPlan
    truck: DumpTruck
    sim: ExcavatorSim
    slam: SlamPipeline
    operator: ScriptedOperator | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, cfg, seed: int = 0, with_operator: bool = True,
              warmup: bool = True) -> "Scene":
        rng = np.random.default_rng(seed)
        # Randomize the work scenario (lift thickness, plan depth, sector width, soil).
        # When enabled, the config is copied and applied to this scene only.
        scenario = {}
        if cfg.get("simulation.scenario.randomize", False):
            cfg, scenario = _randomize_scenario(cfg, seed)
        # Generate different ground per episode. A single fixed ground means training
        # and evaluation share the same terrain, so generalization is never measured.
        tseed = None if cfg.get("simulation.terrain.fixed", False) else 10_000 + seed * 7919
        terrain = Terrain.from_config(cfg, seed=tseed)   # z0 = original ground, z = current ground
        plan = CutPlan.from_config(cfg)
        if scenario.get("pre_lifts", 0.0) > 0.0:
            scenario["pre_cut_m3"] = _pre_excavate(terrain, plan, scenario["pre_lifts"],
                                                   np.random.default_rng(seed + 4242))
        truck = _place_truck(cfg, plan, terrain)

        # Randomize the starting pose. If every episode starts from the same pose, it is
        # over-represented in the data and the policy gets stuck there without starting
        # a cycle (this happened: 89% of time spent with the arm extended).
        j = JointState(
            swing=float(rng.uniform(-25.0, 25.0)) + plan.sector_center_deg,
            boom=float(rng.uniform(10.0, 40.0)),
            arm=float(rng.uniform(-115.0, -70.0)),
            bucket=float(rng.uniform(-125.0, -55.0)),
        )
        sim = ExcavatorSim(cfg, terrain, rng, joints=j)
        sim.set_design_surface(lambda x, y: plan.target_z(terrain, x, y))
        sim.set_truck(truck)

        slam = SlamPipeline(cfg, terrain, plan, rng)
        slam.scanner.set_obstacle(truck)                # LiDAR sees the truck

        op = ScriptedOperator(cfg, sim, plan, rng, truck=truck) if with_operator else None
        scene = cls(cfg, rng, terrain, plan, truck, sim, slam, op)
        scene.scenario = scenario
        if warmup:
            scene.warmup_slam()
        return scene

    def warmup_slam(self) -> None:
        """Sweep the surrounding ground once before work starts to fill the map."""
        t = 0.0
        dt = 1.0 / float(self.cfg.get("sync.resample_hz", 50))
        for _ in range(int(self.cfg.get("slam.warmup_scans", 12))):
            self.slam.step(t, dt, self.sim.state.joints.swing)
            t += 1.0 / self.slam.scan_hz
        self.slam._next_scan = 0.0

    # ------------------------------------------------------------------ summary
    def describe(self) -> dict:
        T, p, k = self.terrain, self.plan, self.truck
        reach = self.sim.geo.max_reach
        return {
            "terrain": {
                "grid_m": T.grid_m, "shape": list(T.shape),
                "extent_m": [T.extent_x, T.extent_y],
                "z0_min": round(float(T.z0.min()), 3),
                "z0_max": round(float(T.z0.max()), 3),
                "slope_deg": self.cfg.get("simulation.terrain.slope_deg"),
                "roughness_m": self.cfg.get("simulation.terrain.roughness_m"),
            },
            "plan": {
                "sector_center_deg": p.sector_center_deg,
                "sector_span_deg": p.sector_span_deg,
                "radius_m": [p.radius_inner_m, p.radius_outer_m],
                "depth_m": p.depth_below_surface_m,
                "lift_m": p.lift_thickness_m, "lifts": p.lift_count,
                "volume_m3": round(p.planned_volume(T), 2),
            },
            "truck": {
                "bearing_deg": round(k.bearing_deg(), 1),
                "range_m": round(k.range_m(), 2),
                "within_reach": bool(k.range_m() <= reach - 0.5),
                "bed_m": [k.bed_len_m, k.bed_wid_m],
                "rim_z": round(k.rim_z, 2),
                "capacity_m3": k.capacity_m3,
            },
            "machine": {"max_reach_m": round(reach, 2),
                        "id": self.cfg.get("machine.id")},
        }

    def summary_line(self) -> str:
        d = self.describe()
        return (f"Ground {d['terrain']['shape'][0]}x{d['terrain']['shape'][1]}"
                f"@{d['terrain']['grid_m']}m (slope {d['terrain']['slope_deg']}°, "
                f"roughness ±{d['terrain']['roughness_m']}m) / "
                f"plan sector {d['plan']['sector_center_deg']:.0f}°±"
                f"{d['plan']['sector_span_deg']/2:.0f}°, radius "
                f"{d['plan']['radius_m'][0]:.1f}~{d['plan']['radius_m'][1]:.1f}m, "
                f"depth {d['plan']['depth_m']:.2f}m x {d['plan']['lifts']} lifts "
                f"({d['plan']['volume_m3']:.1f}m³) / "
                f"truck bearing {d['truck']['bearing_deg']:.0f}° range "
                f"{d['truck']['range_m']:.1f}m (reach {d['machine']['max_reach_m']:.1f}m), "
                f"bed {d['truck']['bed_m'][0]}x{d['truck']['bed_m'][1]}m "
                f"capacity {d['truck']['capacity_m3']:.0f}m³")


# ───────────────────────────────────────────────────────── automatic truck placement
def _place_truck(cfg, plan, terrain) -> DumpTruck:
    """Place the truck within arm reach, clear of the plan sector, on flat ground."""
    t = cfg.section("truck")
    links = cfg.require("machine.links_m")
    reach = sum(float(links[k]) for k in ("swing_to_boom_x", "boom", "arm", "bucket"))

    want_b = float(t.get("bearing_deg", 55.0)) + plan.sector_center_deg
    want_r = float(t.get("radius_m", 7.2))
    # Within arm reach (0.8 m margin) and outside the minimum swing radius
    want_r = float(np.clip(want_r, plan.radius_inner_m, reach - 0.8))

    half = plan.sector_span_deg / 2.0 + float(t.get("clear_from_plan_deg", 18.0))
    # The bed *corners* must stay outside the residual map, not just its center bearing.
    # Otherwise the front corner of a 5.2 m bed enters the map edge, the LiDAR never
    # sees the ground beyond it, confidence stays 0 where training always saw 1.0, and
    # the policy freezes (terrain 106: zero cut in 240 s).
    patch_half = (plan.sector_span_deg / 2.0
                  + float(cfg.get("slam.residual.margin_a_deg", 8.0))
                  + float(t.get("clear_from_patch_deg", 4.0)))
    L, W = float(t.get("bed_len_m", 5.2)), float(t.get("bed_wid_m", 2.4))
    head_off = float(t.get("heading_offset_deg", 90.0))
    best, best_cost = None, 1e18
    for db in np.arange(-70.0, 70.1, 2.5):
        b = want_b + db
        rel = ((b - plan.sector_center_deg + 180.0) % 360.0) - 180.0
        if abs(rel) < half:                     # cannot sit on the plan sector
            continue
        for r in (want_r, want_r - 0.5, want_r + 0.5):
            if not (plan.radius_inner_m <= r <= reach - 0.8):
                continue
            x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
            h = math.radians(head_off + b)
            corner_rel = []
            for u, v in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)):
                cx = x + u * math.cos(h) - v * math.sin(h)
                cy = y + u * math.sin(h) + v * math.cos(h)
                cb = math.degrees(math.atan2(cy, cx))
                corner_rel.append(((cb - plan.sector_center_deg + 180.0) % 360.0) - 180.0)
            if (bool(t.get("check_bed_footprint", True))
                    and min(abs(c) for c in corner_rel) < patch_half):
                continue                        # bed would occlude the residual map
            flat = _flatness(terrain, x, y, 2.0)
            cost = abs(db) * 0.02 + flat * 8.0 + abs(r - want_r) * 0.3
            if cost < best_cost:
                best_cost, best = cost, (b, r, x, y)
    if best is None:
        b, r = want_b, want_r
        x, y = r * math.cos(math.radians(b)), r * math.sin(math.radians(b))
    else:
        b, r, x, y = best

    ground = terrain.elevation_at(x, y)
    return DumpTruck(
        x=x, y=y,
        heading_deg=float(t.get("heading_offset_deg", 90.0)) + b,
        bed_len_m=float(t.get("bed_len_m", 5.2)),
        bed_wid_m=float(t.get("bed_wid_m", 2.4)),
        bed_floor_z=ground + float(t.get("bed_floor_m", 1.35)),
        ground_z=ground,
        rim_height_m=float(t.get("rim_height_m", 0.75)),
        capacity_m3=float(t.get("capacity_m3", 10.0)),
        pose_sigma_m=float(t.get("pose_sigma_m", 0.08)),
    )


def _flatness(terrain, x: float, y: float, radius: float) -> float:
    """Std. dev. of elevation within the radius; smaller means flatter."""
    n = max(1, int(radius / terrain.grid_m))
    xs = np.linspace(x - radius, x + radius, 2 * n + 1)
    ys = np.linspace(y - radius, y + radius, 2 * n + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    zs = np.asarray([[terrain.elevation_at(float(a), float(b)) for b in ys] for a in xs])
    return float(zs.std())


# ───────────────────────────────────────────────────────── scenario randomization
def _randomize_scenario(cfg, seed: int):
    """Return a config copy with plan and soil randomized per scene.

    If synthetic data uses a single work setup (0.15 m lifts, 0.45 m depth, +/-20 deg
    sector, fixed soil), the policy memorizes it. On site, lifts may be 20 cm and depth
    and width vary by plan. Ranges come from simulation.scenario in the config.
    """
    import copy
    from .config import Config
    r = np.random.default_rng(int(seed) + 31_337)
    sc = cfg.section("simulation.scenario")
    c = Config(copy.deepcopy(cfg._data), cfg.path)

    lift = float(r.choice(sc.get("lift_choices_m", [0.10, 0.15, 0.20, 0.25])))
    n_lo, n_hi = sc.get("lifts_range", [2, 4])
    n = int(r.integers(int(n_lo), int(n_hi) + 1))
    depth = min(lift * n, float(sc.get("max_depth_m", 0.8)))
    span = float(r.uniform(*sc.get("span_range_deg", [30.0, 50.0])))
    c.set("plan.lift_thickness_m", lift)
    c.set("plan.depth_below_surface_m", round(depth, 3))
    c.set("plan.passes", n)
    c.set("plan.sector_span_deg", round(span, 1))

    coh = float(r.uniform(*sc.get("cohesion_range_kpa", [6.0, 25.0])))
    den = float(r.uniform(*sc.get("density_range", [1650.0, 2000.0])))
    het = float(r.uniform(*sc.get("heterogeneity_range", [0.10, 0.40])))
    c.set("simulation.soil.cohesion_kpa", round(coh, 1))
    c.set("simulation.soil.density_kg_m3", round(den))
    c.set("simulation.soil.heterogeneity", round(het, 2))

    # Scenes that start mid-job, so finishing cuts near the plan surface appear in the data
    pre = 0.0
    if r.random() < float(sc.get("mid_job_probability", 0.5)):
        pre = float(r.uniform(0.3, max(0.3, n - 0.3)))   # how many lifts are already done
    return c, {"lift_m": lift, "lifts": n, "depth_m": round(depth, 3),
               "span_deg": round(span, 1), "cohesion_kpa": round(coh, 1),
               "density": round(den), "heterogeneity": round(het, 2),
               "pre_lifts": round(pre, 2)}


def _pre_excavate(terrain, plan, pre_lifts: float, rng) -> float:
    """Pre-cut the plan sector in lift order (a mid-job state).

    Finished lifts are cut to their level; the current lift only partly, from the outer
    band. A few cm of roughness is left like a real cut face. The pre-cut volume is not
    counted toward this episode's cut volume.
    """
    X, Y, TZ = plan.cell_arrays(terrain)
    nx, ny = terrain.z.shape
    ix = np.clip(np.round(X / terrain.grid_m + (nx - 1) / 2.0).astype(int), 0, nx - 1)
    iy = np.clip(np.round(Y / terrain.grid_m + (ny - 1) / 2.0).astype(int), 0, ny - 1)
    lift = plan.lift_thickness_m
    full = int(np.floor(pre_lifts))
    frac = pre_lifts - full
    r = np.hypot(X, Y)
    # Current lift: cut fraction frac, starting from the outer band
    order = np.argsort(-r)
    partial = np.zeros(len(X), bool)
    partial[order[: int(frac * len(X))]] = True
    z0 = terrain.z0[ix, iy]
    target = z0 - lift * (full + partial.astype(float))
    target = np.maximum(target, TZ)                       # never dig below the plan surface
    target = target + rng.normal(0.0, 0.025, size=target.shape)
    target = np.minimum(target, terrain.z[ix, iy])
    before = terrain.z[ix, iy].copy()
    terrain.z[ix, iy] = target
    removed = float(np.sum(np.maximum(before - target, 0.0)) * terrain.grid_m ** 2)
    return removed
