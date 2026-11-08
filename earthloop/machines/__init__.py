"""Machine registry: kind -> MachineKit.

A machine kind needs two things: ``machines/<kind>.json`` (settings merged on top
of config.json) and a kit class listed here.
"""
from __future__ import annotations

import importlib

from ..config import available_machines
from .base import MachineKit  # noqa: F401

_REGISTRY = {
    "excavator": "earthloop.machines.excavator:ExcavatorKit",
    "dozer": "earthloop.machines.dozer:DozerKit",
    "roller": "earthloop.machines.roller:RollerKit",
}


def kinds() -> list[str]:
    """Kinds that have both a config file and a kit."""
    return [k for k in available_machines() if k in _REGISTRY]


def get(cfg) -> MachineKit:
    kind = cfg.machine_kind
    target = _REGISTRY.get(kind)
    if not target:
        raise KeyError(f"No machine kit for kind {kind!r} (known: {', '.join(_REGISTRY)})")
    mod, cls = target.split(":")
    return getattr(importlib.import_module(mod), cls)(cfg)
