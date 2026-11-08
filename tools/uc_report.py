"""Per-use-case performance report: teacher vs models over time, training curves, summary chart.

    PYTHONPATH=. python tools/uc_report.py <kind> <model1,model2> [seconds] [seed]

Writes under runs/<kind>/reports/
    uc_<task>.csv        per-second log: t, rmse, conformance, overcut, remaining, completion per actor
    uc_<task>.png        residual RMSE / conformance / task completion vs time
    train_<model>.png    training curves of each model
    summary.png          final residual reduction and completion per use case and actor
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from earthloop import report as rp                    # noqa: E402
from earthloop.config import Config                   # noqa: E402
from earthloop.pipeline.autorun import SafetyMonitor  # noqa: E402
from earthloop.policy import PolicyRunner             # noqa: E402
from earthloop.scene import Scene                     # noqa: E402
from earthloop.store import Store                     # noqa: E402

import matplotlib.pyplot as plt                       # noqa: E402

KIND = sys.argv[1]
MODELS = [m for m in sys.argv[2].split(",") if m] if len(sys.argv) > 2 else []
SEC = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 201


def run(cfg, actor: str) -> list[dict]:
    sc = Scene.build(cfg, seed=SEED, with_operator=(actor == "teacher"))
    T, pl, tk, sim, sl, op, kit = sc.terrain, sc.plan, sc.truck, sc.sim, sc.slam, sc.operator, sc.kit
    safety = SafetyMonitor(cfg, pl, tk, adapter=kit.safety(cfg, pl, tk))
    runner = hyb = None
    if actor != "teacher":
        runner = PolicyRunner.load(os.path.join(cfg.workspace(), "models", f"{actor}.npz"))
        runner.reset()
        hyb = kit.hybrid(cfg, pl, tk, sim)
    dt, t = 1.0 / 50, 0.0
    prev, carry = kit.zeros(), 0.0
    res, objs = sl.residual(), sl.objective_slam()
    warm = 0 if runner is None else max(2, runner.T // 10)
    rows = []
    for i in range(int(SEC * 50)):
        tgt = pl.next_target(T)
        tz = tgt[2] if tgt else None
        if runner is None:
            a = op.act(dt)
        else:
            obs = sim.observation(tz); obs["_resist_prev"] = carry
            kit.derive(obs, sim.state, pl, sl, objs, prev, soil_density=sim.soil_density, truck=tk)
            carry = obs["_resist_prev"]; runner.push(obs)
            a = kit.zeros() if i < warm else runner.act(res["tokens"])[0]
            if i >= warm and hyb is not None:
                a = hyb.blend(a, sim.state, tgt)
                over = hyb.drive(sim.state, t, tgt, sl, T)
                if over is not None:
                    a = over
        prev = a
        safety.heartbeat(t); safety.check(sim.state, t)
        a, _ = safety.gate(a, dt, t)
        sim.step(a, dt, tz)
        st = sim.state
        if sl.step(t, dt, st.sensor_heading_deg, st.body_xy) is not None:
            res, objs = sl.residual(), sl.objective_slam()
        t += dt
        if i % 50 == 0 or i == int(SEC * 50) - 1:
            o = sl.objective_truth()
            done = kit.completion(sc)
            rows.append({"actor": actor, "t": round(t, 1), "rmse": o["rmse_m"], "conformance": o["conformance"],
                         "overcut": o["overcut_cells"], "remaining": o["remaining_m3"],
                         "completion": done["score"], "done": int(done["done"]),
                         "fuel_l": round(float(st.fuel_l), 3), "done_m3": round(pl.planned_volume(T) - pl.remaining_volume(T), 3)})
    return rows


def plot_uc(task: str, series: dict[str, list[dict]], out: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.4), dpi=140)
    fig.patch.set_facecolor("white")
    for k, (actor, rows) in enumerate(series.items()):
        t = [r["t"] for r in rows]
        c = rp.PALETTE[k % len(rp.PALETTE)]
        lw = 1.9 if actor == "teacher" else 1.4
        ls = "-" if actor == "teacher" else "--"
        axes[0].plot(t, [r["rmse"] for r in rows], color=c, linewidth=lw, linestyle=ls, label=actor)
        axes[1].plot(t, [r["conformance"] * 100 for r in rows], color=c, linewidth=lw, linestyle=ls, label=actor)
        axes[2].plot(t, [r["completion"] * 100 for r in rows], color=c, linewidth=lw, linestyle=ls, label=actor)
    unit = "compaction" if KIND == "roller" else "m"
    rp._style(axes[0], f"{KIND} · {task}: plan residual RMSE", "time (s)", f"RMSE ({unit})")
    rp._style(axes[1], "Conformance (cells within tolerance)", "time (s)", "%")
    rp._style(axes[2], "Task completion score", "time (s)", "%")
    axes[2].set_ylim(0, 100)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)


def plot_summary(table: dict[str, dict[str, dict]], out: str) -> None:
    tasks = list(table)
    actors = list(next(iter(table.values())))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=140)
    fig.patch.set_facecolor("white")
    w = 0.8 / max(1, len(actors))
    x = np.arange(len(tasks))
    for k, actor in enumerate(actors):
        red = [table[t][actor]["reduction"] * 100 for t in tasks]
        comp = [table[t][actor]["completion"] * 100 for t in tasks]
        axes[0].bar(x + (k - (len(actors) - 1) / 2) * w, red, w, color=rp.PALETTE[k % 6], label=actor)
        axes[1].bar(x + (k - (len(actors) - 1) / 2) * w, comp, w, color=rp.PALETTE[k % 6], label=actor)
    for ax, title, yl in ((axes[0], f"{KIND}: residual reduction after {SEC:.0f} s", "%"),
                          (axes[1], f"{KIND}: task completion after {SEC:.0f} s", "%")):
        rp._style(ax, title, "", yl)
        ax.set_xticks(x); ax.set_xticklabels(tasks, fontsize=8, color=rp.FG)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)


def main() -> None:
    base = Config.load(machine=KIND)
    out_dir = os.path.join(base.workspace(), "reports")
    os.makedirs(out_dir, exist_ok=True)
    tasks = [u["key"] for u in base.get("machine.use_cases", [])]
    table: dict[str, dict[str, dict]] = {}
    for task in tasks:
        cfg = Config.load(overrides=[f"plan.task={task}"], machine=KIND)
        series = {}
        for actor in ["teacher", *MODELS]:
            series[actor] = run(cfg, actor)
            r0, r1 = series[actor][0], series[actor][-1]
            table.setdefault(task, {})[actor] = {
                "reduction": (r0["rmse"] - r1["rmse"]) / max(r0["rmse"], 1e-9),
                "completion": r1["completion"], "conformance": r1["conformance"], "overcut": r1["overcut"],
                "fuel_l": r1["fuel_l"], "fuel_l_per_m3": r1["fuel_l"] / max(r1["done_m3"], 0.1)}
            print(f"{task:<18s} {actor:<10s} rmse {r0['rmse']:.3f}→{r1['rmse']:.3f} "
                  f"({table[task][actor]['reduction']*100:+.1f}%)  conformance {r1['conformance']*100:4.1f}%  "
                  f"completion {r1['completion']*100:3.0f}%  overcut {r1['overcut']}  "
                  f"fuel {r1['fuel_l']:.2f}l ({table[task][actor]['fuel_l_per_m3']:.3f} l/m3)", flush=True)
        with open(os.path.join(out_dir, f"uc_{task}.csv"), "w", newline="", encoding="utf-8") as fh:
            wri = csv.DictWriter(fh, fieldnames=list(series["teacher"][0]))
            wri.writeheader()
            for rows in series.values():
                wri.writerows(rows)
        plot_uc(task, series, os.path.join(out_dir, f"uc_{task}.png"))
    plot_summary(table, os.path.join(out_dir, "summary.png"))
    store = Store(base.workspace())
    for m in MODELS:
        try:
            rp.training_curves(store, m, out_path=os.path.join(out_dir, f"train_{m}.png"))
        except Exception as exc:                                # noqa: BLE001
            print(f"training curves for {m} skipped: {exc}")
    print("reports in", out_dir)


if __name__ == "__main__":
    main()
