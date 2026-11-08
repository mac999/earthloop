"""Machine kit: the one object that knows which machine is being simulated.

Everything that differs between an excavator, a dozer and a roller is reached
through a ``MachineKit``; the pipeline stages, the engine and the web app never
branch on the machine kind themselves. A kit builds the scene parts (plan,
simulator, teacher, objective map, sensor rig), derives the observation
channels, and provides the deployment-side helpers (hybrid planner, safety
adapter) and the UI payloads.

Interfaces the kit's products must satisfy:

    sim        step(action, dt, target_z) -> state; observation(target_z) -> dict;
               state.{cmd, rates, body_xy, body_heading_deg, sensor_heading_deg,
               dug_volume_m3, pressures_bar, engine_rpm, pilot_pressure_bar}
    operator   act(dt) -> action; phase (Enum); cycle; info(); plan (settable)
    plan       next_target(terrain) -> (x, y, z) | None; target_z(terrain, x, y);
               cell_arrays(terrain); residual_grid(n_a, n_r, margin_r, margin_a);
               contains_xy(X, Y); direction; planned/remaining_volume; progress;
               mesh_payload; to_dict; update(**kw); fields(); summary()
    objective  step(t, dt, heading_deg, body_xy); residual(); objective_slam();
               objective_truth(); info(); map; field; plan; terrain
    hybrid     drive(state, t, target, objective, terrain) -> action | None; leg
    safety     geofence(state, t, ok) -> (inside, recover_cmd); overload(state);
               violation(state) -> str | None; n_act
"""
from __future__ import annotations

import numpy as np


class MachineKit:
    kind: str = ""

    def __init__(self, cfg):
        self.cfg = cfg

    # ------------------------------------------------------------- identity
    @property
    def label(self) -> dict:
        return self.cfg.get("machine.label", {"ko": self.kind, "en": self.kind})

    @property
    def use_cases(self) -> list[dict]:
        return list(self.cfg.get("machine.use_cases", []) or [])

    @property
    def n_act(self) -> int:
        chans = self.cfg.get("sensors.can.channels", []) or []
        return len([c for c in chans if str(c).startswith("joy_")])

    def zeros(self) -> np.ndarray:
        return np.zeros(self.n_act)

    # ------------------------------------------------------------- scene
    def randomize_scenario(self, cfg, seed: int):
        """Return (config copy with a randomized work setup, scenario dict)."""
        return cfg, {}

    def build_plan(self, cfg):
        raise NotImplementedError

    def prepare_plan(self, plan, terrain) -> None:
        """Adjust the plan to the ground before anything is built on it (e.g. downhill push)."""

    def prepare_terrain(self, cfg, terrain, plan, scenario: dict, rng) -> None:
        """Modify the fresh ground for the scenario (pre-cut, stockpile, ...)."""

    def place_truck(self, cfg, plan, terrain):
        return None

    def build_sim(self, cfg, terrain, rng, plan, truck):
        raise NotImplementedError

    def build_objective(self, cfg, terrain, plan, rng, truck):
        raise NotImplementedError

    def build_operator(self, cfg, sim, plan, rng, truck):
        raise NotImplementedError

    def sensor_rig(self, cfg, terrain, rng=None):
        raise NotImplementedError

    def task_metrics(self, sim, truck=None) -> dict:
        """Extra metrics for the use-case completion check (material handling)."""
        return {"spilled_m3": float(getattr(sim, "spilled_m3", 0.0))}

    @staticmethod
    def cost_metrics(sim, done_m3: float) -> dict:
        """Fuel, energy and time, absolute and per m³ of work done."""
        st = sim.state
        d = max(float(done_m3), 0.1)
        return {"fuel_l": round(float(st.fuel_l), 4), "energy_kj": round(float(st.energy_kj), 1),
                "work_s": round(float(st.work_s), 1), "time_s": round(float(st.t), 1),
                "fuel_l_per_m3": round(float(st.fuel_l) / d, 4), "s_per_m3": round(float(st.t) / d, 2)}

    def completion(self, scene) -> dict:
        """Use-case completion judged on ground truth (evaluation only)."""
        done_m3 = scene.plan.planned_volume(scene.terrain) - scene.plan.remaining_volume(scene.terrain)
        m = (scene.slam.objective_truth() | self.task_metrics(scene.sim, scene.truck)
             | self.cost_metrics(scene.sim, done_m3))
        return scene.plan.completion(m)

    def describe(self, scene) -> dict:
        T, p = scene.terrain, scene.plan
        return {
            "terrain": {
                "grid_m": T.grid_m, "shape": list(T.shape),
                "extent_m": [T.extent_x, T.extent_y],
                "z0_min": round(float(T.z0.min()), 3),
                "z0_max": round(float(T.z0.max()), 3),
                "slope_deg": self.cfg.get("simulation.terrain.slope_deg"),
                "roughness_m": self.cfg.get("simulation.terrain.roughness_m"),
            },
            "plan": p.describe(T),
            "machine": {"kind": self.kind, "id": self.cfg.get("machine.id")},
        }

    def summary_line(self, scene) -> str:
        d = self.describe(scene)
        return (f"Ground {d['terrain']['shape'][0]}x{d['terrain']['shape'][1]}"
                f"@{d['terrain']['grid_m']}m (slope {d['terrain']['slope_deg']}°, "
                f"roughness ±{d['terrain']['roughness_m']}m) / " + scene.plan.summary(scene.terrain))

    # ------------------------------------------------------------- observation
    def derive(self, obs: dict, state, plan, objective, obj: dict, prev_action=None,
               soil_density: float = 1850.0, truck=None) -> dict:
        """Add the derived channels the model sees. ``obs['_resist_prev']`` may carry state between calls."""
        raise NotImplementedError

    # ------------------------------------------------------------- deployment runtime
    def hybrid(self, cfg, plan, truck, sim, stall: bool = True):
        """Planner that drives the geometric legs of the cycle; ``None`` disables it."""
        return None

    def safety(self, cfg, plan, truck):
        raise NotImplementedError

    # ------------------------------------------------------------- ui
    def pose_payload(self, sim) -> dict:
        raise NotImplementedError

    def telemetry(self, sim) -> dict:
        raise NotImplementedError

    def info_lines(self, cfg) -> list[str]:
        return [f"machine    {cfg.get('machine.id')}  {cfg.get('machine.mass_t')}t"]


class Hybrid:
    """Base for machine-specific planners that take over parts of the cycle."""
    leg: str = "learn"
    enabled: bool = False
    stall_count: int = 0

    def drive(self, state, t: float, target, objective, terrain):
        return None

    def blend(self, action, state, target):
        """Overwrite individual axes of the policy's command (e.g. the roller's amplitude)."""
        return action


class SafetyAdapter:
    """Machine-specific part of the safety monitor."""

    def __init__(self, n_act: int):
        self.n_act = n_act
        self.plan = None

    def geofence(self, state, t: float, ok: bool):
        """Return (inside_work_area, recovery_command)."""
        return True, np.zeros(self.n_act)

    def overload(self, state) -> bool:
        return False

    def violation(self, state) -> str | None:
        """Hard limit used by validation rollouts; a string names the violation."""
        return None
