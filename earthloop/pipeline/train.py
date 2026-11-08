"""Stage 5: train the surface-conformance policy on the control-center GPU node.

Loss:

    L = Σ_i w_i · Huber(a_pred_i, a_label_i) / N  +  λ · MSE(Δr_pred, Δr_true)

The first term is behavior cloning on joystick CAN labels, weighted by how much
each sample reduced the plan residual. The second is an auxiliary task that
predicts upcoming residual reduction, which forces the surface tokens to be used.
"""
from __future__ import annotations

import time

import numpy as np

from ..model import (Adam, SurfacePolicy, SurfaceSpec, bin_centers,
                     cross_entropy, huber, mse, to_bins)
from ..plan import objective_spec
from . import dataset as ds_mod


def run(cfg, store, dataset_name: str | None = None, epochs: int | None = None,
        name: str | None = None, progress=None, ablate_surface: bool = False,
        strategy: str | None = None) -> dict:
    ds = ds_mod.load(store, dataset_name)
    mcfg = cfg.section("model")
    tcfg = cfg.section("train")
    lam = float(objective_spec(cfg, str(cfg.get("plan.task", ""))).get("aux_loss_weight", 0.4))

    spec = SurfaceSpec(
        n_obs=ds["xp_train"].shape[-1],
        n_act=ds["ya_train"].shape[-1],
        chunk=int(ds["ya_train"].shape[1]) if ds["ya_train"].ndim == 3 else 1,
        n_bins=int(mcfg.get("n_bins", 1)) if mcfg.get("action_head") == "discrete" else 1,
        surf_feat=int(mcfg.get("surf_feat", 8)),
        seq_len=ds["xp_train"].shape[1],
        n_surf_tokens=ds["xs_train"].shape[1],
        surf_dim=ds["xs_train"].shape[2],
        d_model=int(mcfg.get("d_model", 64)),
        n_heads=int(mcfg.get("n_heads", 4)),
        n_layers=int(mcfg.get("n_layers", 2)),
        d_ff=int(mcfg.get("d_ff", 128)),
    )
    seed = int(tcfg.get("seed", 0))
    model = SurfacePolicy(spec, seed=seed)
    # Fine-tuning starts from existing weights. Only allowed when the channel
    # layout matches, since normalization stats come from the new dataset.
    init = tcfg.get("init_from")
    if init:
        base, bmeta = SurfacePolicy.load(store.path("models", f"{init}.npz"))
        if list(bmeta.get("obs_channels", [])) != list(ds["obs_channels"]):
            raise ValueError("init_from model and dataset have different observation channels")
        model.params = {k: v.copy() for k, v in base.params.items()}
        store.event("info", "train", f"Fine-tuning from: {init}")
    opt = Adam(model.params, lr=float(tcfg.get("lr", 1e-3)),
               weight_decay=float(tcfg.get("weight_decay", 0.0)))

    n_epochs = int(epochs if epochs is not None else tcfg.get("epochs", 20))
    bs = int(tcfg.get("batch_size", 32))
    clip = float(tcfg.get("grad_clip", 1.0))
    patience = int(tcfg.get("early_stop_patience", 8))

    xp, xs, ya, yd, w = (ds["xp_train"], ds["xs_train"], ds["ya_train"],
                         ds["yd_train"], ds["w_train"])
    vxp, vxs, vya, vyd = ds["xp_val"], ds["xs_val"], ds["ya_val"], ds["yd_val"]
    if tcfg.get("init_from"):
        # Re-express inputs in the base model's normalization; feeding new-dataset
        # normalized values into old weights would change their meaning.
        _, bm = SurfacePolicy.load(store.path("models", f"{tcfg.get('init_from')}.npz"))
        def _renorm(x, m0, s0, m1, s1):
            return (((x * s0 + m0) - m1) / s1).astype(np.float32)
        pm0, ps0 = np.asarray(ds["p_mean"]), np.asarray(ds["p_std"])
        sm0, ss0 = np.asarray(ds["s_mean"]), np.asarray(ds["s_std"])
        pm1, ps1 = np.asarray(bm["p_mean"]), np.asarray(bm["p_std"])
        sm1, ss1 = np.asarray(bm["s_mean"]), np.asarray(bm["s_std"])
        xp = _renorm(xp, pm0, ps0, pm1, ps1); vxp = _renorm(vxp, pm0, ps0, pm1, ps1)
        xs = _renorm(xs, sm0, ss0, sm1, ss1); vxs = _renorm(vxs, sm0, ss0, sm1, ss1)
        ds = dict(ds); ds["p_mean"], ds["p_std"] = pm1, ps1
        ds["s_mean"], ds["s_std"] = sm1, ss1
    NB = spec.n_bins
    ya_b = to_bins(ya, NB) if NB > 1 else None
    vya_b = to_bins(vya, NB) if NB > 1 else None
    # Clip normalized inputs exactly as at inference (train/inference consistency)
    iclip = float(mcfg.get("input_clip_sigma", 5.0))
    if iclip > 0:
        xp = np.clip(xp, -iclip, iclip); xs = np.clip(xs, -iclip, iclip)
        vxp = np.clip(vxp, -iclip, iclip); vxs = np.clip(vxs, -iclip, iclip)
    # Surface token masking: randomly mark some bearings as unobserved (residual 0,
    # confidence 0) so the policy tolerates occluded or failed sensors (token dropout).
    # Terrain 106, where the truck occluded the map edge, is exactly this case.
    mask_p = float(tcfg.get("surface_mask_p", 0.0))
    s_mean = np.asarray(ds["s_mean"], np.float32); s_std = np.asarray(ds["s_std"], np.float32)
    unobs = (0.0 - s_mean) / s_std
    if iclip > 0:
        unobs = np.clip(unobs, -iclip, iclip)
    # ── left/right mirror augmentation ──────────────────────────────────
    # The excavator and plan sector are symmetric about the swing axis. Mirror half
    # of each batch: negate swing channels and the swing command, and reverse the
    # bearing order of surface tokens.
    mirror = bool(tcfg.get("mirror_aug", False))
    mcfg_mirror = tcfg.get("mirror", {}) or {}
    flip_names = set(mcfg_mirror.get("flip_obs", []))
    flip_names |= {f"est.{n}" for n in list(flip_names)}
    flip_obs = [i for i, c in enumerate(ds["obs_channels"]) if c in flip_names]
    p_mean = np.asarray(ds["p_mean"], np.float32); p_std = np.asarray(ds["p_std"], np.float32)
    flip_act = list(mcfg_mirror.get("flip_act", []))   # e.g. the swing or steering command
    in_noise = float(tcfg.get("input_noise_sigma", 0.0))

    def _mirror(xp_b, xs_b, ya_b_bins):
        xp_b = xp_b.copy(); xs_b = xs_b[:, ::-1, :].copy()
        for i in flip_obs:                           # x → -x in normalized space
            xp_b[..., i] = -xp_b[..., i] - 2.0 * p_mean[i] / p_std[i]
        if iclip > 0:
            xp_b = np.clip(xp_b, -iclip, iclip)
        yb = ya_b_bins.copy()
        for j in flip_act:
            yb[..., j] = (NB - 1) - yb[..., j]       # bin centers are symmetric about 0
        return xp_b, xs_b, yb

    if ablate_surface:
        xs = np.zeros_like(xs); vxs = np.zeros_like(vxs)
        store.event("warn", "train", "Ablation: training with the surface residual stream zeroed")
    rng = np.random.default_rng(seed)

    history: list[dict] = []
    best = {"score": float("inf"), "epoch": -1, "params": None}
    stale = 0
    t0 = time.time()

    for ep in range(n_epochs):
        order = rng.permutation(len(xp))
        tot, nb = 0.0, 0
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            if len(b) < 2:
                continue
            cache: dict = {}
            xs_b = xs[b]
            if mask_p > 0.0:
                m = rng.random(xs_b.shape[:2]) < mask_p            # (B, bearing)
                if m.any():
                    xs_b = xs_b.copy(); xs_b[m] = unobs
            xp_b = xp[b]; yb_b = ya_b[b] if NB > 1 else None
            if mirror and NB > 1:
                mm = rng.random(len(b)) < 0.5
                if mm.any():
                    mx, ms, my = _mirror(xp_b[mm], xs_b[mm], yb_b[mm])
                    xp_b = xp_b.copy(); xs_b = xs_b.copy(); yb_b = yb_b.copy()
                    xp_b[mm], xs_b[mm], yb_b[mm] = mx, ms, my
            if in_noise > 0.0:                       # input noise for robustness to sensor error
                xp_b = xp_b + rng.normal(0.0, in_noise, xp_b.shape).astype(xp_b.dtype)
            a_pred, d_pred = model.forward(xp_b, xs_b, cache)
            if NB > 1:
                la, ga = cross_entropy(a_pred, yb_b, weights=w[b])
            else:
                la, ga = huber(a_pred, ya[b], weights=w[b])
            ld, gd = mse(d_pred, yd[b])
            grads = model.backward(ga, lam * gd, cache)
            opt.step(model.params, grads, clip)
            tot += la + lam * ld
            nb += 1

        vm = evaluate(model, vxp, vxs, vya, vyd, n_bins=NB) if len(vxp) else {}
        rec = {
            "epoch": ep + 1,
            "loss": round(tot / max(1, nb), 6),
            "val_mae": round(float(vm.get("mae", float("nan"))), 5),
            "val_r2": round(float(vm.get("r2", float("nan"))), 5),
            "val_dres_r2": round(float(vm.get("dres_r2", float("nan"))), 5),
            "elapsed_s": round(time.time() - t0, 2),
        }
        history.append(rec)
        if progress:
            progress(ep / n_epochs, rec)

        score = float(vm.get("mae", 9e9))
        if score < best["score"] - 1e-5:
            best = {"score": score, "epoch": ep + 1,
                    "params": {k: v.copy() for k, v in model.params.items()}}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                store.event("info", "train", f"Early stop (epoch {ep+1}, no improvement for {stale} epochs)")
                break

    if best["params"] is not None:
        model.params = best["params"]
    final = evaluate(model, vxp, vxs, vya, vyd, n_bins=NB) if len(vxp) else {}

    name = name or (("abl_" if ablate_surface else "sp_") + str(int(time.time())))
    path = store.path("models", f"{name}.npz")
    model.save(path, extra={
        "dataset": ds["name"],
        "strategy": strategy,
        "obs_channels": ds["obs_channels"], "act_channels": ds["act_channels"],
        "p_mean": ds["p_mean"].tolist(), "p_std": ds["p_std"].tolist(),
        "s_mean": ds["s_mean"].tolist(), "s_std": ds["s_std"].tolist(),
        "dr_scale": ds["dr_scale"], "token_stride": ds["token_stride"],
        "ensemble_decay": float(cfg.get("model.ensemble_decay", 0.25)),
        "window_T": ds["T"], "rate_hz": ds["rate_hz"],
        "config_hash": cfg.hash(),
        "val_mae": float(final.get("mae", float("nan"))),
        "val_r2": float(final.get("r2", float("nan"))),
        "val_dres_r2": float(final.get("dres_r2", float("nan"))),
        "aux_loss_weight": lam, "ablate_surface": bool(ablate_surface),
        "input_clip_sigma": float(cfg.get("model.input_clip_sigma", 5.0)),
        "surface_mask_p": mask_p,
        "mirror_aug": mirror, "input_noise_sigma": in_noise,
        "best_epoch": best["epoch"], "history": history,
        "n_params": model.n_params(),
        "train_wall_s": round(time.time() - t0, 2),
    })

    result = {
        "name": name, "path": path, "dataset": ds["name"],
        "epochs_run": len(history), "best_epoch": best["epoch"],
        "val_mae": round(float(final.get("mae", float("nan"))), 5),
        "val_r2": round(float(final.get("r2", float("nan"))), 5),
        "val_dres_r2": round(float(final.get("dres_r2", float("nan"))), 5),
        "n_params": model.n_params(), "n_bins": NB,
        "ablate_surface": bool(ablate_surface),
        "wall_s": round(time.time() - t0, 2),
        "history": history,
    }
    store.write_json(f"models/{name}.train.json", result)
    store.event("info", "train",
                f"Training done {name}: {len(history)} epochs, {model.n_params():,} params, "
                f"action MAE {result['val_mae']:.4f} / R² {result['val_r2']:.3f}, "
                f"residual-reduction R² {result['val_dres_r2']:.3f}, {result['wall_s']}s")
    return result


def evaluate(model: SurfacePolicy, xp, xs, ya, yd, batch: int = 256,
             n_bins: int = 1) -> dict:
    if len(xp) == 0:
        return {}
    pa, pd = [], []
    for s in range(0, len(xp), batch):
        a, d = model.forward(xp[s:s + batch], xs[s:s + batch], None)
        if n_bins > 1:
            a = bin_centers(n_bins)[a.argmax(-1)]          # compare after decoding
        pa.append(a); pd.append(d)
    A = np.concatenate(pa, 0); D = np.concatenate(pd, 0)
    err = np.abs(A - ya)
    ss_res = float(np.sum((A - ya) ** 2))
    ss_tot = float(np.sum((ya - ya.mean(0)) ** 2))
    if err.ndim == 3:
        per_ch = err.mean((0, 1))
    else:
        per_ch = err.mean(0)
    dd_res = float(np.sum((D - yd) ** 2))
    dd_tot = float(np.sum((yd - yd.mean()) ** 2))
    return {
        "mae": float(err.mean()),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0,
        "dres_r2": 1.0 - dd_res / dd_tot if dd_tot > 1e-12 else 0.0,
        "per_channel_mae": [float(v) for v in per_ch],
    }


def listing(store) -> list[dict]:
    out = []
    for p in store.list("models", ".train.json"):
        meta = store.read_json(f"models/{p.split('/')[-1]}", {})
        if meta:
            meta.pop("history", None)
            out.append(meta)
    return out
