"""Stage 6: pre-deployment validation gates.

Gates measure surface conformance, since a low action MAE is useless if the
policy cannot converge on the plan surface.

    1) holdout metrics        action MAE/R², residual-reduction R²
    2) surface rollout        does plan residual RMSE actually drop
    3) no overcut             cells dug below the plan surface
    4) zero safety violations geofence, stall
    5) inference latency      p99 on Orin

Failing any gate keeps the model out of the deployment manifest. During
rollout the model sees the SLAM ground estimate; scoring uses true terrain.
"""
from __future__ import annotations

import time

import numpy as np

from ..policy import PolicyRunner
from ..scene import Scene
from . import dataset as ds_mod
from . import train as train_mod
from .acquire import _inject_derived


def rollout(cfg, runner: PolicyRunner, episodes: int = 6,
            seconds: float = 30.0, seed: int = 0) -> dict:
    """Roll out the trained policy in the simulator and measure surface convergence."""
    rate = float(runner.meta.get("rate_hz", 50))
    dt = 1.0 / rate
    warm = max(2, runner.T // 10)

    rmse0, rmse1, conf0, conf1 = [], [], [], []
    overcut, violations, gains = [], 0, []
    loaded, spilled = [], []

    for ep in range(episodes):
        sc = Scene.build(cfg, seed=seed + ep * 31, with_operator=False)
        terrain, plan, truck, sim, slam = sc.terrain, sc.plan, sc.truck, sc.sim, sc.slam
        runner.reset()
        loader = None
        if cfg.get("deploy.hybrid_loading", True):
            from ..loading import LoadingPlanner
            loader = LoadingPlanner(cfg, truck, sim.geo)   # planner drives the loading phase

        t = 0.0
        res = slam.residual()
        o_start = slam.objective_truth()
        obj_s = slam.objective_slam()
        prev_a = np.zeros(4)
        carry = 0.0

        for i in range(int(seconds * rate)):
            tgt = plan.next_target(terrain)
            target_z = tgt[2] if tgt else None
            obs = sim.observation(target_z)
            obs["_resist_prev"] = carry
            _inject_derived(obs, sim.state, plan, slam, obj_s, prev_a,
                            soil_density=sim.soil_density, truck=truck)
            carry = obs["_resist_prev"]
            runner.push(obs)

            action = np.zeros(4) if i < warm else runner.act(res["tokens"])[0]
            if loader is not None and i >= warm:
                st = sim.state
                if loader.should_drive(st.bucket_fill_m3, st.tip_world):
                    action = loader.act(st.joints, st.tip_world, st.bucket_fill_m3)
            prev_a = action
            sim.step(action, dt, target_z)

            if slam.step(t, dt, sim.state.joints.swing) is not None:
                res = slam.residual()
                obj_s = slam.objective_slam()
            t += dt

            tip = sim.state.tip_world
            r = float(np.hypot(tip[0], tip[1]))
            if r > plan.radius_outer_m + 4.0 or r < 1.0:
                violations += 1
                break
            if sim.state.soil_resistance_kn > 260.0:
                violations += 1
                break

        o_end = slam.objective_truth()
        rmse0.append(o_start["rmse_m"]); rmse1.append(o_end["rmse_m"])
        conf0.append(o_start["conformance"]); conf1.append(o_end["conformance"])
        overcut.append(o_end["overcut_cells"])
        gains.append((o_start["rmse_m"] - o_end["rmse_m"]) / max(o_start["rmse_m"], 1e-6))
        loaded.append(truck.trucks_filled * truck.capacity_m3 + truck.load_m3)
        spilled.append(sim.spilled_m3)

    lat = runner.latency()
    return {
        "episodes": episodes,
        "rmse_start_m": float(np.mean(rmse0)),
        "rmse_end_m": float(np.mean(rmse1)),
        "rmse_reduction": float(np.mean(gains)),
        "conformance_start": float(np.mean(conf0)),
        "conformance_end": float(np.mean(conf1)),
        "overcut_cells": float(np.mean(overcut)),
        "loaded_m3": float(np.mean(loaded)),
        "spilled_m3": float(np.mean(spilled)),
        "load_accuracy": float(np.mean(loaded) / max(np.mean(loaded) + np.mean(spilled), 1e-9)),
        "safety_violations": violations,
        "inference_ms_mean": lat["mean"] or 0.0,
        "inference_ms_p99": lat["p99"] or 0.0,
    }


def run(cfg, store, model_name: str | None = None, episodes: int | None = None) -> dict:
    models = store.list("models", ".npz")
    if not models:
        store.event("error", "validate", "No model to validate.")
        return {"ok": False}
    path = models[-1]
    if model_name:
        from ..store import match_name
        match = match_name(models, model_name, ".npz")
        if not match:
            store.event("error", "validate", f"Model not found: {model_name}")
            return {"ok": False}
        path = match[-1]

    runner = PolicyRunner.load(path)
    meta = runner.meta
    name = path.split("/")[-1].replace(".npz", "")

    try:
        ds = ds_mod.load(store, meta.get("dataset"))
        ev = train_mod.evaluate(runner.model, ds["xp_val"], ds["xs_val"],
                                ds["ya_val"], ds["yd_val"])
        val_mae, val_r2 = float(ev["mae"]), float(ev["r2"])
        dres_r2, per_ch = float(ev["dres_r2"]), ev["per_channel_mae"]
    except Exception:
        val_mae = float(meta.get("val_mae", 9e9))
        val_r2 = float(meta.get("val_r2", -9e9))
        dres_r2 = float(meta.get("val_dres_r2", -9e9))
        per_ch = []

    n_ep = int(episodes if episodes is not None else cfg.get("validate.rollout_episodes", 6))
    secs = float(cfg.get("validate.rollout_seconds", 30))
    ro = rollout(cfg, runner, episodes=n_ep, seconds=secs,
                 seed=int(cfg.get("train.seed", 0)))

    gates = cfg.section("validate.gates")
    checks = [
        ("val_mae", val_mae, float(gates.get("val_mae_max", 1e9)), "<=",
         "행동 MAE", "Action MAE"),
        ("val_r2", val_r2, float(gates.get("val_r2_min", -1e9)), ">=",
         "행동 R²", "Action R²"),
        ("dres_r2", dres_r2, float(gates.get("dres_r2_min", -1e9)), ">=",
         "잔차감소 예측 R²", "Residual-gain R²"),
        ("rmse_reduction", ro["rmse_reduction"],
         float(gates.get("surface_rmse_reduction_min", 0.0)), ">=",
         "계획면 잔차 감소율", "Plan residual reduction"),
        ("conformance_end", ro["conformance_end"],
         float(gates.get("conformance_min", 0.0)), ">=",
         "공차 내 정합률", "Conformance"),
        ("overcut_cells", ro["overcut_cells"],
         float(gates.get("overcut_cells_max", 1e9)), "<=",
         "과굴착 셀 수", "Overcut cells"),
        ("safety_violations", ro["safety_violations"],
         float(gates.get("safety_violation_max", 0)), "<=",
         "안전 위반 건수", "Safety violations"),
        ("load_accuracy", ro["load_accuracy"],
         float(gates.get("load_accuracy_min", 0.0)), ">=",
         "상차 명중률", "Load accuracy"),
        ("inference_p99_ms", ro["inference_ms_p99"],
         float(gates.get("inference_p99_ms_max", 1e9)), "<=",
         "추론 지연 p99", "Inference p99"),
    ]
    results, ok = [], True
    for key, value, limit, op, ko, en in checks:
        passed = (value <= limit) if op == "<=" else (value >= limit)
        ok = ok and passed
        results.append({"gate": key, "label": en, "label_i18n": {"ko": ko, "en": en},
                        "value": round(float(value), 4), "limit": limit,
                        "op": op, "pass": bool(passed)})

    report = {
        "model": name, "path": path, "ok": bool(ok),
        "val_mae": round(val_mae, 5), "val_r2": round(val_r2, 5),
        "val_dres_r2": round(dres_r2, 5),
        "per_channel_mae": [round(v, 4) for v in per_ch],
        "act_channels": meta.get("act_channels", []),
        "rollout": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ro.items()},
        "gates": results, "checked_at": time.time(),
    }
    store.write_json(f"models/{name}.validate.json", report)
    store.event("info" if ok else "warn", "validate",
                f"Validation {'passed' if ok else 'failed'}: {name}: "
                f"plan residual {ro['rmse_start_m']:.3f} → {ro['rmse_end_m']:.3f}m "
                f"({ro['rmse_reduction']*100:+.1f}%), conformance "
                f"{ro['conformance_start']*100:.0f}% → {ro['conformance_end']*100:.0f}%, "
                f"overcut {ro['overcut_cells']:.0f} cells, loaded {ro['loaded_m3']:.2f}m³ "
                f"(accuracy {ro['load_accuracy']*100:.0f}%), "
                f"inference p99 {ro['inference_ms_p99']:.2f}ms")
    return report
