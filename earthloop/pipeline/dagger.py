"""Stage 5b: DAgger recollection (covariate shift correction).

Behavior cloning only sees states along the expert's path. Once the policy
drifts, it reaches states with no labels (e.g. bucket stuck 60cm deep) and
stalls, which is why good offline MAE can still fail in closed loop.

DAgger fills that gap:

    1) drive the machine with the current policy, blended with the teacher by beta
    2) at every state the policy actually visits, record the teacher's command
    3) append to the existing data and retrain

beta is lowered each round to give the policy more control.
"""
from __future__ import annotations

from ..policy import PolicyRunner
from . import acquire
from . import deploy as deploy_mod
from . import transfer as transfer_mod


def _resolve_model(store, model_name: str | None) -> str | None:
    models = store.list("models", ".npz")
    if model_name:
        from ..store import match_name
        hit = match_name(models, model_name, ".npz")
        return hit[-1] if hit else None
    active = deploy_mod.status(store).get("active")
    if active:
        return store.path("models", f"{active['model']}.npz")
    return models[-1] if models else None


def run(cfg, store, model_name: str | None = None, episodes: int = 3,
        seconds: float | None = None, beta: float | None = None,
        round_idx: int = 1, progress=None) -> dict:
    path = _resolve_model(store, model_name)
    if path is None:
        store.event("error", "dagger", "No model for DAgger. Run train first.")
        return {"ok": False}

    dcfg = cfg.section("dagger")
    betas = dcfg.get("beta_schedule", [0.5, 0.3, 0.15])
    b = float(beta if beta is not None else
              betas[min(max(round_idx - 1, 0), len(betas) - 1)])
    n_ep = int(episodes if episodes else dcfg.get("episodes_per_round", 3))
    secs = float(seconds if seconds else dcfg.get("seconds", 90))

    runner = PolicyRunner.load(path)
    name = path.split("/")[-1].replace(".npz", "")
    store.event("info", "dagger",
                f"DAgger round {round_idx} started: base model {name}, "
                f"teacher mix β={b:.2f} ({(1-b)*100:.0f}% policy driving), "
                f"{n_ep} episodes × {secs:.0f}s")

    seed = int(cfg.get("train.seed", 0)) + 9000 + round_idx * 137
    paths = acquire.run(cfg, store, episodes=n_ep, seconds=secs, seed=seed,
                        progress=progress, policy=runner, beta=b,
                        tag=f"dag{round_idx}_")
    # Send correction data to the control center through the same bundle/uplink path
    transfer_mod.make_bundles(cfg, store)
    transfer_mod.uplink(cfg, store)
    store.event("info", "dagger",
                f"DAgger round {round_idx} collected and sent: {len(paths)} episodes added.")
    return {"ok": True, "round": round_idx, "beta": b, "model": name,
            "episodes": len(paths), "files": [p.split("/")[-1] for p in paths]}
