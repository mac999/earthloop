"""Training strategy presets: a dataset plus training overrides.

Each entry in train.strategies (config.json) names a dataset and config
overrides; train.strategy picks the default. If teacher comparison results
(runs/models/strategies.json) exist, measured scores are attached per strategy.
"""
from __future__ import annotations

from ..config import Config


def presets(cfg) -> dict:
    return cfg.section("train.strategies")


def current(cfg) -> str | None:
    return cfg.get("train.strategy")


def scores(store) -> dict:
    rows = store.read_json("models/strategies.json", None) or []
    return {r["kind"]: r for r in rows}


def listing(cfg, store) -> list[dict]:
    sc = scores(store)
    out = []
    for key, p in presets(cfg).items():
        ref = sc.get(p.get("ref_model"), {})
        out.append({
            "key": key, "label": p.get("label", key), "label_en": p.get("label_en", key),
            "desc": p.get("desc", ""), "desc_en": p.get("desc_en", p.get("desc", "")), "dataset": p.get("dataset"),
            "set": p.get("set", {}), "ref_model": p.get("ref_model"),
            "score": {k: ref.get(k, {}).get("pct_teacher") for k in ("std", "div", "hard")}
                     | {"avg": ref.get("avg_pct")},
        })
    out.sort(key=lambda r: -(r["score"]["avg"] or 0))
    return out


def apply(cfg, key: str | None = None):
    """Return a config copy with the strategy overrides, plus (dataset name, strategy key)."""
    key = key or current(cfg)
    p = presets(cfg).get(key) if key else None
    if not p:
        return cfg, None, None
    c = Config(cfg.as_dict(), cfg.path)
    for k, v in (p.get("set") or {}).items():
        c.set(k, v)
    return c, p.get("dataset"), key
