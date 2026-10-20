"""config.json loader.

All tunables live in config.json. Values are read by dot path and can be
overridden from the CLI with ``--set a.b.c=value``.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from typing import Any

DEFAULT_CONFIG_NAME = "config.json"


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

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, path: str | None = None, overrides: list[str] | None = None) -> "Config":
        path = os.path.abspath(path or default_config_path())
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        cfg = cls(data, path)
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
