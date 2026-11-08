"""Work-site setup: ground DEM, plan, site objects, machine, objective map, teacher.

Acquisition, validation, autorun and the web view all build the scene here so they
stay consistent. It used to be built in five separate places, and fixing one would
leave the others out of sync. Machine-specific parts come from the machine kit.

Setup order

    1) Ground DEM: keeps z0 (original ground) and z (current ground) separately.
       Working lowers or raises only z; z0 stays as the reference for the plan surface.
    2) Plan: the work region and target surface the machine must reach.
    3) Scenario preparation of the ground (pre-cut, stockpile, trench, ...).
    4) Site objects such as the dump truck (machine-dependent, may be none).
    5) Machine simulator with design-surface protection, as in commercial MC.
    6) Objective map (LiDAR SLAM or compaction map), site objects registered as obstacles.
    7) Teacher operator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import machines


@dataclass
class Scene:
    cfg: object
    rng: np.random.Generator
    terrain: object
    plan: object
    truck: object
    sim: object
    slam: object                    # objective map (SLAM ground map or compaction map)
    operator: object = None
    kit: machines.MachineKit = None

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, cfg, seed: int = 0, with_operator: bool = True,
              warmup: bool = True) -> "Scene":
        from .terrain import Terrain
        kit = machines.get(cfg)
        rng = np.random.default_rng(seed)
        # Randomize the work scenario (plan geometry, soil, mid-job state).
        # When enabled, the config is copied and applied to this scene only.
        scenario = {}
        if cfg.get("simulation.scenario.randomize", False):
            cfg, scenario = kit.randomize_scenario(cfg, seed)
            kit = machines.get(cfg)
        # Generate different ground per episode. A single fixed ground means training
        # and evaluation share the same terrain, so generalization is never measured.
        tseed = None if cfg.get("simulation.terrain.fixed", False) else 10_000 + seed * 7919
        terrain = Terrain.from_config(cfg, seed=tseed)   # z0 = original ground, z = current ground
        plan = kit.build_plan(cfg)
        kit.prepare_plan(plan, terrain)
        kit.prepare_terrain(cfg, terrain, plan, scenario, np.random.default_rng(seed + 4242))
        truck = kit.place_truck(cfg, plan, terrain)
        sim = kit.build_sim(cfg, terrain, rng, plan, truck)
        slam = kit.build_objective(cfg, terrain, plan, rng, truck)
        op = kit.build_operator(cfg, sim, plan, rng, truck) if with_operator else None
        scene = cls(cfg, rng, terrain, plan, truck, sim, slam, op, kit)
        scene.scenario = scenario
        if warmup:
            scene.warmup_slam()
        return scene

    def warmup_slam(self) -> None:
        """Sweep the surrounding ground once before work starts to fill the map."""
        t = 0.0
        dt = 1.0 / float(self.cfg.get("sync.resample_hz", 50))
        st = self.sim.state
        for _ in range(int(self.cfg.get("slam.warmup_scans", 12))):
            self.slam.step(t, dt, st.sensor_heading_deg, st.body_xy)
            t += 1.0 / self.slam.scan_hz
        self.slam._next_scan = 0.0

    # ------------------------------------------------------------------ summary
    def describe(self) -> dict:
        return self.kit.describe(self)

    def summary_line(self) -> str:
        return self.kit.summary_line(self)
