"""Soil materials and tool-soil resistance.

Materials are presets in ``materials/<name>.json`` (Mohr-Coulomb strength, unit
weight, tool friction and adhesion, Proctor compaction data). ``simulation.soil``
in the config names one with ``material`` and may override any of its values.

Resistance models (``simulation.soil.resistance_model``):

    legacy   the original empirical cross-section x (cohesion + hardness) law
    fee      fundamental earthmoving equation (Reece 1964, McKyes 1985): a wedge of
             soil fails ahead of the tool; the force on the tool is

                 P = w (γ d² Nγ + c d Nc + c_a d N_a + q d N_q)

             with d the cutting depth, w the tool width, γ the unit weight, c the
             cohesion, c_a the soil-tool adhesion, q a surcharge, and N-factors that
             depend on the rake angle α, the soil friction angle φ, the soil-tool
             friction angle δ and the failure-wedge angle β (taken as the angle that
             minimises P). Quasi-static; a small v² term stands in for inertia.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

MATERIALS_DIR = "materials"


def _root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def available_materials(base_dir: str | None = None) -> list[str]:
    d = os.path.join(base_dir or _root(), MATERIALS_DIR)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


def load_material(name: str, base_dir: str | None = None) -> dict:
    p = os.path.join(base_dir or _root(), MATERIALS_DIR, f"{name}.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Unknown material {name!r}: {p} not found "
                                f"(available: {', '.join(available_materials(base_dir)) or 'none'})")
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ─────────────────────────────────────────────────────────── FEE
_BETAS = np.radians(np.arange(8.0, 85.0, 1.0))


def fee_factors(rake_deg: float, phi_deg: float, delta_deg: float) -> dict:
    """McKyes N-factors for a flat tool. Returns the set at the failure angle that
    minimises the self-weight term (the usual closed-form choice)."""
    a = math.radians(max(5.0, min(175.0, rake_deg)))
    phi = math.radians(phi_deg)
    delta = math.radians(delta_deg)
    b = _BETAS
    den = np.cos(a + delta) + np.sin(a + delta) / np.tan(b + phi)
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    n_gamma = (1.0 / np.tan(a) + 1.0 / np.tan(b)) / (2.0 * den)
    valid = (b + phi) < math.pi / 2.0 - 1e-3
    n_gamma = np.where(valid & (n_gamma > 0), n_gamma, np.inf)
    k = int(np.argmin(n_gamma))
    bk = b[k]
    d = float(den[k])
    return {
        "beta_deg": math.degrees(bk),
        "n_gamma": float(n_gamma[k]),
        "n_c": float((1.0 + 1.0 / (np.tan(bk) * np.tan(bk + phi))) / d),
        "n_a": float((1.0 - 1.0 / (np.tan(a) * np.tan(bk + phi))) / d),
        "n_q": float((1.0 / np.tan(a) + 1.0 / np.tan(bk)) / d),
    }


class Resistance:
    """Tool-soil resistance for one machine, built from the soil section of the config."""

    def __init__(self, cfg, tool_rake_deg: float, tool_width_m: float):
        s = cfg.section("simulation.soil")
        self.model = str(s.get("resistance_model", "fee"))
        self.width = float(tool_width_m)
        self.cohesion = float(s.get("cohesion_kpa", 10.0))
        self.phi = float(s.get("friction_deg", 30.0))
        self.density = float(s.get("density_kg_m3", 1800.0))
        self.gamma = self.density * 9.81e-3                       # kN/m³
        self.adhesion = float(s.get("adhesion_kpa", 0.0))
        self.delta = float(s.get("soil_tool_friction_deg", 0.6 * self.phi))
        self.rake = float(tool_rake_deg)
        fee = cfg.section("simulation.soil.fee")
        self.speed_k = float(fee.get("speed_factor", 0.15))        # P x (1 + k v²)
        self.scale = float(fee.get("scale", 1.0))
        self._factors = fee_factors(self.rake, self.phi, self.delta)

    def fee_force_kn(self, depth_m: float, speed_m_s: float = 0.0, surcharge_kpa: float = 0.0,
                     hardness: float = 1.0, width_m: float | None = None) -> float:
        """Force on the tool (kN) at cutting depth ``depth_m``. ``hardness`` scales the
        strength terms for local heterogeneity (1.0 = the material's nominal strength)."""
        d = max(0.0, float(depth_m))
        if d <= 0.0:
            return 0.0
        w = self.width if width_m is None else float(width_m)
        f = self._factors
        p = (self.gamma * d * d * f["n_gamma"]
             + self.cohesion * hardness * d * f["n_c"]
             + self.adhesion * d * f["n_a"]
             + surcharge_kpa * d * f["n_q"]) * w
        return float(self.scale * p * (1.0 + self.speed_k * speed_m_s * speed_m_s))

    def describe(self) -> dict:
        return {"model": self.model, "cohesion_kpa": self.cohesion, "friction_deg": self.phi,
                "density_kg_m3": self.density, "adhesion_kpa": self.adhesion,
                "soil_tool_friction_deg": self.delta, "rake_deg": self.rake, **self._factors}
