"""Stage 4: control-center dataset build (surface-conformance objective).

Produces two input streams and two label streams for the transformer:

    X_proprio (N, Tp, Cp)   machine state history (subsampled by token stride)
    X_surface (N, Ns, Ds)   SLAM ground minus plan-surface residual map
    Y_action  (N, 4)        joystick CAN commands (operator labels)
    Y_dres    (N,)          plan residual reduction over the next H s (normalized)
    W         (N,)          sample weights derived from Y_dres

W biases imitation toward actions that reduced the residual most, so the
model learns to converge on the plan rather than just mimic the operator.
"""
from __future__ import annotations

import time

import numpy as np

from ..model import advantage_weights
from ..plan import objective_spec
from .transfer import read_center_bundles


def resolve_channels(names: list[str], available: list[str]) -> list[str]:
    """Resolve short config names to actual channel ids."""
    out = []
    for n in names:
        for cand in (n, f"est.{n}", f"can.{n}", f"slam.{n}"):
            if cand in available:
                out.append(cand)
                break
        else:
            raise KeyError(f"Channel not found: {n}")
    return out


def _load_source(store):
    """Prefer data received at the control center; fall back to on-site raw files."""
    pack = read_center_bundles(store)
    if pack["data"].size:
        pack["source"] = "center"
        return pack
    raws = store.list("raw", ".npz")
    if not raws:
        return None
    data, surf, objs, objt, channels, rate, keys = [], [], [], [], [], 50.0, []
    epi = []
    for ei, p in enumerate(raws):
        with np.load(p, allow_pickle=False) as z:
            data.append(z["data"])
            epi.append(np.full(len(z["data"]), ei, np.int32))
            channels = [str(c) for c in z["channels"]]
            rate = float(z["rate_hz"])
            if "surf" in z.files:
                surf.append(z["surf"])
            if "obj_slam" in z.files:
                objs.append(z["obj_slam"])
            if "obj_truth" in z.files:
                objt.append(z["obj_truth"])
            if "obj_keys" in z.files:
                keys = [str(k) for k in z["obj_keys"]]
    return {
        "data": np.concatenate(data, 0), "channels": channels, "rate_hz": rate,
        "surf": np.concatenate(surf, 0) if surf else None,
        "obj_slam": np.concatenate(objs, 0) if objs else None,
        "obj_truth": np.concatenate(objt, 0) if objt else None,
        "obj_keys": keys, "source": "raw",
        "episode": np.concatenate(epi, 0),
    }


def build(cfg, store, name: str | None = None, progress=None) -> dict:
    dcfg = cfg.section("dataset")
    # Objective declared by the use case (machines/<kind>.json), defaults from dataset.objective
    ocfg = objective_spec(cfg, str(cfg.get("plan.task", "")))
    pack = _load_source(store)
    if pack is None:
        store.event("error", "dataset", "No data. Run acquire first.")
        return {"windows": 0}

    data, channels, rate = pack["data"], pack["channels"], pack["rate_hz"]
    surf = pack["surf"]
    if surf is None:
        store.event("error", "dataset",
                    "No SLAM residual field. If the data is in the old format, rerun acquire.")
        return {"windows": 0}

    obj_keys = pack["obj_keys"] or ["rmse_m", "mae_m", "conformance", "remaining_m3", "coverage"]
    use_slam = bool(ocfg.get("use_slam_residual", True))
    obj = pack["obj_slam"] if use_slam else pack["obj_truth"]
    if obj is None:
        obj = pack["obj_truth"] if pack["obj_truth"] is not None else pack["obj_slam"]
    metric = str(ocfg.get("metric", "rmse_m"))
    if metric not in obj_keys:
        store.event("error", "dataset", f"Objective metric {metric!r} is not in the recorded objective ({obj_keys}).")
        return {"windows": 0}
    # The label is the metric's drop over the horizon; metrics that grow with progress
    # (conformance) are negated so 'reduction' keeps its meaning.
    sign = -1.0 if metric in ("conformance", "coverage") else 1.0
    rmse_series = sign * obj[:, obj_keys.index(metric)].astype(np.float64)
    # Use-case cost (objective.cost): fuel and working time spent over the horizon count
    # against the reduction, in metric units per litre / per second.
    cost = ocfg.get("cost", {}) or {}
    fuel_w = float(cost.get("fuel_weight", 0.0))
    time_w = float(cost.get("time_weight", 0.0))
    if fuel_w and "fuel_l" in obj_keys:
        rmse_series = rmse_series + fuel_w * obj[:, obj_keys.index("fuel_l")]
    if time_w and "work_s" in obj_keys:
        rmse_series = rmse_series + time_w * obj[:, obj_keys.index("work_s")]

    obs_ids = resolve_channels(dcfg.get("obs_channels", []), channels)
    act_ids = resolve_channels(dcfg.get("act_channels", []), channels)
    oi = [channels.index(c) for c in obs_ids]
    ai = [channels.index(c) for c in act_ids]

    T = max(2, int(round(float(dcfg.get("window_s", 2.0)) * rate)))
    S = max(1, int(round(float(dcfg.get("stride_s", 0.25)) * rate)))
    tok = max(1, int(dcfg.get("proprio_token_stride", 4)))
    H = max(1, int(round(float(ocfg.get("horizon_s", 2.0)) * rate)))
    K = max(1, int(cfg.get("model.action_chunk", 1)))

    n = min(len(data), len(surf), len(rmse_series))
    ep = pack.get("episode")
    if ep is None or len(ep) < n:
        ep = np.zeros(n, np.int32)
    ep = ep[:n]

    # Work phase label read from observations: 0 dig / 1 carry and dump.
    # Dumping is only about 1/5 of the data; left alone it becomes a minority
    # class and the policy never learns to empty the bucket properly.
    def _ci(name: str) -> int | None:
        for cand in (name, "est." + name):
            if cand in channels:
                return channels.index(cand)
        return None

    i_pay, i_over = _ci("payload_m3"), _ci("truck.over_bed")
    i_h = _ci("tip_z_rel_ground")

    idx_in_window = np.arange(T - 1, -1, -tok)[::-1]        # always include the last step
    Xp, Xs, Ya, Dr, Ep, Ph = [], [], [], [], [], []
    for s in range(0, n - T - H, S):
        end = s + T - 1
        # Window and horizon must stay within one episode; crossing a boundary
        # resets the residual to the next episode's initial value and corrupts the label.
        if ep[s] != ep[min(end + max(H, K), n - 1)]:
            continue
        Xp.append(data[s:s + T][idx_in_window][:, oi])
        Xs.append(surf[end])
        Ya.append(data[end:end + K, ai])
        Dr.append(rmse_series[end] - rmse_series[end + H])
        Ep.append(int(ep[end]))
        pay = float(data[end, i_pay]) if i_pay is not None else 0.0
        over = float(data[end, i_over]) if i_over is not None else 0.0
        hgt = float(data[end, i_h]) if i_h is not None else 0.0
        # Loaded and lifted off the ground (heading to the truck),
        # or over the bed (dumping), counts as the loading phase
        Ph.append(1 if (over > 0.5 or (pay > 0.2 and hgt > 0.8)) else 0)
    Xp = [x for x in Xp]
    if not Xp or any(len(y) < K for y in Ya):
        Ya = [y for y in Ya if len(y) == K]
    if not Xp or not Ya:
        store.event("error", "dataset", "Not enough data to form a window.")
        return {"windows": 0}
    m = min(len(Xp), len(Ya))
    Xp, Xs, Ya, Dr, Ep, Ph = Xp[:m], Xs[:m], Ya[:m], Dr[:m], Ep[:m], Ph[:m]

    Xp = np.asarray(Xp, np.float32)
    Xs = np.asarray(Xs, np.float32)
    Ya = np.asarray(Ya, np.float32)
    Dr = np.asarray(Dr, np.float64)
    Ep = np.asarray(Ep, np.int32)
    Ph = np.asarray(Ph, np.int8)
    n_before = len(Xp)

    # --- drop idle segments ----------------------------------------------------
    cur = dcfg.get("curation", {})
    dropped_idle = 0
    if cur.get("drop_idle", True):
        eps = float(cur.get("idle_action_eps", 0.03))
        keep = np.abs(Ya).reshape(len(Ya), -1).max(axis=1) > eps
        dropped_idle = int((~keep).sum())
        Xp, Xs, Ya, Dr, Ep, Ph = (Xp[keep], Xs[keep], Ya[keep],
                                  Dr[keep], Ep[keep], Ph[keep])
    if len(Xp) == 0:
        store.event("error", "dataset", "No samples left after dropping idle segments.")
        return {"windows": 0}

    # --- balance work phases ---------------------------------------------------
    # Loading (carry to truck and dump) is about 1/5 of the data, so the policy
    # learned to dig but not to dump, and stalled with a full bucket.
    # Oversample the minority phase up to the target share.
    balanced = {}
    if cur.get("balance_by_phase", True) and len(np.unique(Ph)) > 1:
        want = float(cur.get("phase_min_share", 0.35))
        n_min = int((Ph == 1).sum())
        share = n_min / len(Ph)
        if 0 < share < want:
            need = int(want / (1.0 - want) * (len(Ph) - n_min)) - n_min
            src = np.flatnonzero(Ph == 1)
            pick = np.random.default_rng(int(cfg.get("train.seed", 0))).choice(
                src, size=max(0, need), replace=True)
            sel = np.concatenate([np.arange(len(Ph)), pick])
            Xp, Xs, Ya = Xp[sel], Xs[sel], Ya[sel]
            Dr, Ep, Ph = Dr[sel], Ep[sel], Ph[sel]
            balanced = {"phase_share_before": round(share, 3),
                        "phase_share_after": round(float((Ph == 1).mean()), 3),
                        "oversampled": int(max(0, need))}
            store.event("info", "dataset",
                        f"Loading phase share {share:.0%} → {(Ph == 1).mean():.0%} "
                        f"({max(0, need):,} windows duplicated)")

    # --- objective labels and sample weights -----------------------------------
    dr_sd = float(np.std(Dr)) or 1.0
    Yd = (Dr / dr_sd).astype(np.float32)                    # normalized residual reduction
    W = advantage_weights(Dr, beta=float(ocfg.get("advantage_beta", 1.0)),
                          lo=float(ocfg.get("weight_min", 0.25)),
                          hi=float(ocfg.get("weight_max", 3.0))).astype(np.float32)

    # --- normalization ---------------------------------------------------------
    p_mean = Xp.reshape(-1, Xp.shape[-1]).mean(0)
    p_std = Xp.reshape(-1, Xp.shape[-1]).std(0)
    p_std = np.where(p_std < 1e-6, 1.0, p_std)
    Xpn = (Xp - p_mean) / p_std

    s_mean = Xs.reshape(-1, Xs.shape[-1]).mean(0)
    s_std = Xs.reshape(-1, Xs.shape[-1]).std(0)
    s_std = np.where(s_std < 1e-6, 1.0, s_std)
    # Floor the std of near-constant dims. Outer-ring confidence was always 1.0 in
    # training (std 0.0016); a 0 on new terrain became 625σ and froze the policy.
    # Confidence and residual span 0-1m, so 0.05 keeps meaningful differences.
    s_std = np.maximum(s_std, float(dcfg.get("surface_std_floor", 0.05)))
    Xsn = (Xs - s_mean) / s_std

    # --- split by episode (mixing one episode across train/val leaks) -----------
    frac = float(dcfg.get("split", {}).get("train", 0.8))
    eps_u = np.unique(Ep)
    if len(eps_u) >= 2:
        # Splitting by filename order puts whole collection rounds on one side
        # (e.g. all DAgger in train, all teacher in val). Shuffle deterministically.
        shuffled = np.random.default_rng(12345).permutation(eps_u)
        n_tr = max(1, int(round(len(eps_u) * frac)))
        tr_eps = set(shuffled[:n_tr].tolist())
        mask = np.array([int(e) in {int(x) for x in tr_eps} for e in Ep])
        tr, va = np.flatnonzero(mask), np.flatnonzero(~mask)
        split_by = f"episode ({n_tr}/{len(eps_u)})"
    else:
        cut = int(len(Xpn) * frac)
        tr, va = np.arange(cut), np.arange(cut, len(Xpn))
        split_by = "position (single episode)"
    if len(va) == 0:
        cut = int(len(Xpn) * frac)
        tr, va = np.arange(cut), np.arange(cut, len(Xpn))
        split_by = "position (fallback)"

    name = name or f"ds_{int(time.time())}"
    path = store.path("datasets", f"{name}.npz")
    np.savez_compressed(
        path,
        xp_train=Xpn[tr], xs_train=Xsn[tr], ya_train=Ya[tr], yd_train=Yd[tr], w_train=W[tr],
        xp_val=Xpn[va], xs_val=Xsn[va], ya_val=Ya[va], yd_val=Yd[va], w_val=W[va],
        p_mean=p_mean.astype(np.float32), p_std=p_std.astype(np.float32),
        s_mean=s_mean.astype(np.float32), s_std=s_std.astype(np.float32),
        dr_scale=np.float32(dr_sd),
        obs_channels=np.array(obs_ids), act_channels=np.array(act_ids),
        rate_hz=np.float32(rate), window_T=np.int32(T),
        token_stride=np.int32(tok), horizon=np.int32(H),
    )
    result = {
        "name": name, "path": path, "source": pack["source"],
        "windows": int(len(Xpn)), "windows_before_curation": n_before,
        "dropped_idle": dropped_idle, **balanced,
        "train": int(len(tr)), "val": int(len(va)),
        "episodes": int(len(eps_u)), "split_by": split_by,
        "T": T, "action_chunk": int(K), "tokens_proprio": int(len(idx_in_window)),
        "tokens_surface": int(Xs.shape[1]), "surf_dim": int(Xs.shape[2]),
        "n_obs": len(obs_ids), "n_act": len(act_ids),
        "obs_channels": obs_ids, "act_channels": act_ids,
        "rate_hz": rate, "horizon_s": round(H / rate, 2),
        "residual_source": "slam" if use_slam else "truth",
        "objective_metric": metric,
        "cost_weights": {"fuel": fuel_w, "time": time_w},
        "task": cfg.get("plan.task"),
        "dres_scale_m": round(dr_sd, 5),
        "dres_mean_m": round(float(Dr.mean()), 5),
        "dres_max_m": round(float(Dr.max()), 5),
        "weight_range": [round(float(W.min()), 3), round(float(W.max()), 3)],
    }
    store.write_json(f"datasets/{name}.json", result)
    store.event("info", "dataset",
                f"Dataset {name}: {len(Xpn)} windows (train {len(tr)} / val {len(va)}), "
                f"proprio {result['tokens_proprio']} tokens×{len(obs_ids)}ch + "
                f"surface {result['tokens_surface']} tokens×{result['surf_dim']}ch "
                f"→ action {len(act_ids)}ch, {dropped_idle} idle dropped")
    store.event("info", "dataset",
                f"Objective label: plan residual reduction over {result['horizon_s']}s "
                f"(source {result['residual_source']}, mean {result['dres_mean_m']*1000:+.1f}mm, "
                f"max {result['dres_max_m']*1000:+.1f}mm), "
                f"sample weights {result['weight_range'][0]}~{result['weight_range'][1]}")
    return result


def load(store, name: str | None = None) -> dict:
    files = store.list("datasets", ".npz")
    if not files:
        raise FileNotFoundError("No dataset found. Run the dataset stage first.")
    path = files[-1]
    if name:
        from ..store import match_name
        match = match_name(files, name, ".npz")
        if not match:
            raise FileNotFoundError(f"Dataset not found: {name}")
        path = match[-1]
    z = np.load(path, allow_pickle=False)
    out = {"path": path, "name": path.split("/")[-1].replace(".npz", "")}
    for k in ("xp_train", "xs_train", "ya_train", "yd_train", "w_train",
              "xp_val", "xs_val", "ya_val", "yd_val", "w_val",
              "p_mean", "p_std", "s_mean", "s_std"):
        out[k] = z[k]
    out["obs_channels"] = [str(c) for c in z["obs_channels"]]
    out["act_channels"] = [str(c) for c in z["act_channels"]]
    out["rate_hz"] = float(z["rate_hz"])
    out["T"] = int(z["window_T"])
    out["token_stride"] = int(z["token_stride"])
    out["dr_scale"] = float(z["dr_scale"])
    out["horizon"] = int(z["horizon"])
    return out


def listing(store) -> list[dict]:
    out = []
    for p in store.list("datasets", ".json"):
        meta = store.read_json(f"datasets/{p.split('/')[-1]}", {})
        if meta:
            out.append(meta)
    return out
