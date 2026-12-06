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


def build_dataset(cfg, store, key: str | None = None, progress=None) -> dict:
    """Build the dataset a strategy names, from the preset's "data" recipe.

    The data is collected in a scratch workspace (<workspace>/_build/<dataset>) so it does
    not mix with raw data already in the workspace; only the finished dataset is copied
    to <workspace>/datasets and the scratch workspace is removed. An existing dataset is
    kept as is.
    """
    import os
    import shutil
    from ..store import Store
    from . import acquire, dagger, dataset

    key = key or current(cfg)
    p = presets(cfg).get(key) if key else None
    if not p:
        raise ValueError(f"Unknown strategy: {key}")
    name = p.get("dataset")
    if os.path.exists(store.path("datasets", f"{name}.npz")):
        store.event("info", "dataset", f"Dataset {name} already exists; delete it to rebuild")
        return {"name": name, "built": False}
    recipe = p.get("data")
    if not recipe:
        raise ValueError(f"Strategy {key} has no data recipe")

    ws_root = os.path.join(store.root, "_build", name)
    shutil.rmtree(ws_root, ignore_errors=True)
    ws = Store(ws_root)
    c = Config(cfg.as_dict(), cfg.path)
    for k, v in (recipe.get("acquire_set") or {}).items():
        c.set(k, v)
    n_ep = int(recipe.get("episodes", 12))
    secs = float(recipe.get("seconds", 150))
    rounds = list(recipe.get("dagger_models") or [])
    steps = 2 + len(rounds)
    prog = (lambda i: (lambda f: progress((i + f) / steps))) if progress else (lambda i: None)

    store.event("info", "dataset", f"Building {name} for strategy {key}: {n_ep} episodes x {secs:.0f}s"
                + (f", DAgger {len(rounds)} rounds" if rounds else ""))
    acquire.run(c, ws, episodes=n_ep, seconds=secs,
                progress=(lambda ep, f: prog(0)((ep + f) / n_ep)) if progress else None)
    for i, m in enumerate(rounds, 1):
        src = store.list("models", ".npz")
        hit = [x for x in src if os.path.basename(x) == f"{m}.npz"]
        if not hit:
            raise FileNotFoundError(f"DAgger model not found: {m}")
        for f in os.listdir(os.path.dirname(hit[0])):
            if f.startswith(m + "."):
                shutil.copy2(os.path.join(os.path.dirname(hit[0]), f), ws.path("models", f))
        n_dag = int(c.get("dagger.episodes_per_round", 3))
        r = dagger.run(c, ws, model_name=m, episodes=n_dag, round_idx=i,
                       progress=(lambda ep, f, i=i: prog(i)((ep + f) / n_dag)) if progress else None)
        if not r.get("ok", True):
            raise RuntimeError(f"DAgger round {i} failed")
    for k, v in (recipe.get("dataset_set") or {}).items():
        c.set(k, v)
    res = dataset.build(c, ws, name=name, progress=prog(steps - 1))
    for ext in (".npz", ".json"):
        shutil.copy2(ws.path("datasets", name + ext), store.path("datasets", name + ext))
    shutil.rmtree(ws_root, ignore_errors=True)
    try:
        os.rmdir(os.path.dirname(ws_root))
    except OSError:
        pass
    store.event("info", "dataset", f"Dataset {name} ready: {res.get('windows')} windows")
    return {"name": name, "built": True, "windows": res.get("windows")}
