"""Artifact store: one place for the files passed between pipeline stages.

    runs/
      raw/<episode>.npz          raw acquisition (resampled telemetry)
      bundles/<ts>.cpb           1-minute bundles (compressed + checksum)
      center/<ts>.cpb            bundles received at the control center
      datasets/<name>.npz        training tensors
      models/<name>.npz          trained model weights
      deploy/manifest.json       site deployment state (active/previous)
      logs/events.jsonl          pipeline event log
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Iterable

SUBDIRS = ("raw", "bundles", "center", "datasets", "models", "deploy", "logs")


class Store:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        for d in SUBDIRS:
            os.makedirs(os.path.join(self.root, d), exist_ok=True)

    # ------------------------------------------------------------------ paths
    def path(self, *parts: str) -> str:
        p = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def list(self, sub: str, suffix: str | None = None) -> list[str]:
        d = os.path.join(self.root, sub)
        if not os.path.isdir(d):
            return []
        names = sorted(os.listdir(d))
        if suffix:
            names = [n for n in names if n.endswith(suffix)]
        return [os.path.join(d, n) for n in names]

    # ------------------------------------------------------------------ JSON
    def write_json(self, rel: str, obj: Any) -> str:
        p = self.path(rel)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=2)
        return p

    def read_json(self, rel: str, default: Any = None) -> Any:
        p = os.path.join(self.root, rel)
        if not os.path.exists(p):
            return default
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # ------------------------------------------------------------------- log
    def event(self, level: str, stage: str, message: str, **fields) -> dict:
        rec = {"ts": time.time(), "level": level, "stage": stage, "message": message}
        rec.update(fields)
        with open(self.path("logs", "events.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def tail_events(self, n: int = 200) -> list[dict]:
        p = os.path.join(self.root, "logs", "events.jsonl")
        if not os.path.exists(p):
            return []
        with open(p, "r", encoding="utf-8") as fh:
            lines = fh.readlines()[-n:]
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return out

    # ------------------------------------------------------------ checksum
    @staticmethod
    def sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # --------------------------------------------------------------- clear
    def clear(self, subs: Iterable[str] | None = None) -> list[str]:
        removed = []
        for sub in (subs or SUBDIRS):
            d = os.path.join(self.root, sub)
            if not os.path.isdir(d):
                continue
            for name in os.listdir(d):
                p = os.path.join(d, name)
                if os.path.isfile(p):
                    os.remove(p)
                    removed.append(p)
        return removed


def match_name(paths, name: str, suffix: str):
    """Find files by name: exact match first, substring match only as fallback.

    Substring-only matching let 'sp_ft' pick up 'sp_ft_aug', and a different
    model actually got deployed and recorded that way.
    """
    import os
    exact = [p for p in paths if os.path.basename(p) == f"{name}{suffix}"]
    if exact:
        return exact
    return [p for p in paths if name in os.path.basename(p)]
