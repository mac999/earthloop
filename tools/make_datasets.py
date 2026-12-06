"""Build the datasets that the learning-strategy presets name, since runs/ is not stored in git.

Usage: PYTHONPATH=. python tools/make_datasets.py [--machine KIND] [--only name1,name2]

Each preset in machines/<kind>.json train.strategies carries a "data" recipe (episodes,
seconds, acquire overrides, DAgger models, dataset overrides). This is the same build the
Training tab's Dataset button runs for the selected strategy. Existing datasets are kept.
"""
from __future__ import annotations

import argparse

from earthloop.config import Config
from earthloop.pipeline import strategy
from earthloop.store import Store


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", default="excavator")
    ap.add_argument("--only", default=None, help="comma-separated dataset names")
    a = ap.parse_args()
    cfg = Config.load(None, [], machine=a.machine)
    store = Store(cfg.workspace())
    only = set(a.only.split(",")) if a.only else None
    done = set()
    for key, p in strategy.presets(cfg).items():
        name = p.get("dataset")
        if name in done or (only and name not in only):
            continue
        done.add(name)
        print(f"{name} ({key}) ...", flush=True)
        r = strategy.build_dataset(cfg, store, key)
        print(f"  {'built' if r.get('built') else 'exists'}: {name}", flush=True)


if __name__ == "__main__":
    main()
