"""config.json loader.

Shared tunables live in config.json; machine-specific ones (geometry, sensors,
plan type, teacher, channel layout, workspace) live in machines/<kind>.json and
are deep-merged on top. Values are read by dot path and can be overridden from
the CLI with ``--set a.b.c=value``.

    config.json  <-  machines/<kind>.json  <-  --set overrides
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any

DEFAULT_CONFIG_NAME = "config.json"
MACHINES_DIR = "machines"


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_config_path() -> str:
    env = os.environ.get("CPAI_CONFIG")
    if env:
        return os.path.abspath(env)
    return os.path.join(_project_root(), DEFAULT_CONFIG_NAME)


class Config:
    """Thin config wrapper with dot-path access."""

    def __init__(self, data: dict, path: str | None = None):
        self._data = data
        self.path = path
        self.machine_path: str | None = None
        self.overrides: list[str] = []

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: str | None = None, overrides: list[str] | None = None,
             machine: str | None = None) -> "Config":
        """Load config.json, overlay machines/<kind>.json, then apply overrides.

        The machine kind comes from ``machine``, else ``EARTHLOOP_MACHINE``,
        else ``machine.kind`` in config.json.
        """
        path = os.path.abspath(path or default_config_path())
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        kind = machine or os.environ.get("EARTHLOOP_MACHINE") or data.get("machine", {}).get("kind")
        mpath = None
        if kind:
            mpath = machine_file(kind, os.path.dirname(path))
            with open(mpath, "r", encoding="utf-8") as fh:
                data = _deep_merge(data, json.load(fh))
            data.setdefault("machine", {})["kind"] = kind
        # A material chosen on the command line must be known before the preset is merged
        for item in overrides or []:
            if item.startswith("simulation.soil.material="):
                data.setdefault("simulation", {}).setdefault("soil", {})["material"] = item.split("=", 1)[1].strip()
        data = _apply_material(data, os.path.dirname(path))
        cfg = cls(data, path)
        cfg.machine_path = mpath
        cfg.overrides = list(overrides or [])
        for item in overrides or []:
            if "=" not in item:
                raise ValueError(f"--set expects key=value: {item!r}")
            key, raw = item.split("=", 1)
            cfg.set(key.strip(), _coerce(raw.strip()))
        return cfg

    # ------------------------------------------------------------------- api
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if isinstance(node, list):
                try:
                    node = node[int(part)]
                    continue
                except (ValueError, IndexError):
                    return default
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get(dotted, sentinel)
        if value is sentinel:
            raise KeyError(f"Missing config key: {dotted}")
        return value

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            if isinstance(node, list):
                node = node[int(part)]
                continue
            node = node.setdefault(part, {})
        if isinstance(node, list):
            node[int(parts[-1])] = value
        else:
            node[parts[-1]] = value

    @property
    def machine_kind(self) -> str:
        return str(self.get("machine.kind", ""))

    def set_material(self, name: str) -> None:
        """Switch the soil material in place (scenario randomization)."""
        from .soil import load_material
        preset = {k: v for k, v in load_material(name, os.path.dirname(self.path) if self.path else None).items()
                  if not k.startswith("_") and k not in ("name", "label")}
        soil = self.section("simulation.soil")
        keep = {k: soil[k] for k in ("material", "resistance_model", "fee", "initial_compaction",
                                     "initial_compaction_variation") if k in soil}
        self._data.setdefault("simulation", {})["soil"] = _deep_merge(preset, keep) | {"material": name}

    def section(self, dotted: str) -> dict:
        value = self.get(dotted, {})
        return value if isinstance(value, dict) else {}

    def as_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def hash(self) -> str:
        blob = json.dumps(self._data, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]

    def workspace(self) -> str:
        ws = self.get("project.workspace", "./runs")
        if not os.path.isabs(ws):
            base = os.path.dirname(self.path) if self.path else _project_root()
            ws = os.path.join(base, ws)
        os.makedirs(ws, exist_ok=True)
        return ws

    def save(self, path: str | None = None) -> str:
        target = path or self.path
        if target is None:
            raise ValueError("No save path")
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(self._data, fh, ensure_ascii=False, indent=2)
        return target

    def __repr__(self) -> str:  # pragma: no cover - debug
        return f"<Config {self.path} hash={self.hash()}>"


def machine_file(kind: str, base_dir: str | None = None) -> str:
    """Path of machines/<kind>.json next to the config file."""
    base = base_dir or _project_root()
    p = os.path.join(base, MACHINES_DIR, f"{kind}.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"Unknown machine kind {kind!r}: {p} not found "
                                f"(available: {', '.join(available_machines(base)) or 'none'})")
    return p


def available_machines(base_dir: str | None = None) -> list[str]:
    d = os.path.join(base_dir or _project_root(), MACHINES_DIR)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


def _apply_material(data: dict, base_dir: str) -> dict:
    """Fill simulation.soil from materials/<material>.json; explicit soil keys win."""
    soil = data.get("simulation", {}).get("soil", {}) or {}
    name = soil.get("material")
    if not name:
        return data
    from .soil import load_material
    preset = {k: v for k, v in load_material(str(name), base_dir).items()
              if not k.startswith("_") and k not in ("name", "label")}
    data["simulation"]["soil"] = _deep_merge(preset, soil)
    return data


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursive dict merge; lists and scalars in ``over`` replace ``base``."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _coerce(raw: str) -> Any:
    """Convert a CLI string to the most plausible Python value."""
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none"):
        return None
    for caster in (int, float):
        try:
            return caster(raw)
        except ValueError:
            pass
    if raw.startswith(("[", "{")):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
    return raw
