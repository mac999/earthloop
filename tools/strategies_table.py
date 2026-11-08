"""Teacher-relative scores per learning strategy for one machine -> runs/<kind>/models/strategies.json.

    PYTHONPATH=. python tools/strategies_table.py <kind> <seconds> ref_model=strategy_key[,...]
    PYTHONPATH=. python tools/strategies_table.py <kind> chart          # redraw the chart only

Three suites, as for the excavator: std (standard plan, ±15 % terrain), div (randomized
scenario, ±15 %), hard (randomized, ±30 %), plus one standard-plan suite per use case.
Each row: residual reduction mean/min, conformance, and % of the teacher's reduction;
avg_pct over the suites. The training tab ranks presets by it. strategies.png is the chart.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
KIND, SEC = sys.argv[1], sys.argv[2]


def chart(table: list[dict], suites: list[str], out: str) -> None:
    """Grouped bars: residual reduction per suite, one bar per model, teacher first."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from earthloop.report import FG, MUTED, PALETTE, _pick_font, _style
    _pick_font()
    rows = sorted(table, key=lambda r: (r["kind"] != "teacher", -r["avg_pct"]))
    fig, ax = plt.subplots(figsize=(9.5, 3.8), dpi=130)
    x, w = np.arange(len(suites)), 0.8 / max(len(rows), 1)
    for i, r in enumerate(rows):
        vals = [r[k]["red"] for k in suites]
        label = r["name"] if r["kind"] == "teacher" else f"{r['name']} ({r['avg_pct']:.0f} %)"
        ax.bar(x + (i - (len(rows) - 1) / 2) * w, vals, w, label=label,
               color="#b8bec4" if r["kind"] == "teacher" else PALETTE[(i - 1) % len(PALETTE)])
    _style(ax, f"{KIND}: residual reduction per suite ({SEC} s), legend = mean % of teacher",
           "", "residual reduction [%]")
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("task:", "") for k in suites], color=FG)
    ax.legend(fontsize=8, frameon=False, labelcolor=MUTED, ncol=2)
    fig.tight_layout()
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)


if SEC == "chart":
    ws = subprocess.check_output([sys.executable, "-c",
        f"from earthloop.config import Config; print(Config.load(machine='{KIND}').workspace())"],
        cwd=ROOT, text=True).strip()
    tab = json.load(open(os.path.join(ws, "models", "strategies.json")))
    keys = [k for k in tab[0] if k not in ("kind", "name", "strategy", "avg_pct")]
    SEC = "150"
    chart(tab, keys, os.path.join(ws, "models", "strategies.png"))
    sys.exit(0)
MAP = dict(item.split("=") for item in sys.argv[3].split(","))        # model -> strategy key
SUITES = {"std": ("201,202,203,204", "0.15", "0", ""), "div": ("301,302,303,304", "0.15", "1", ""),
          "hard": ("401,402,403", "0.30", "1", "")}
WS, TASKS = subprocess.check_output([sys.executable, "-c",
    f"from earthloop.config import Config; c = Config.load(machine='{KIND}'); "
    "print(c.workspace()); print(','.join(u['key'] for u in c.get('machine.use_cases', [])))"],
    cwd=ROOT, text=True).strip().split("\n")
# One standard-plan suite per use case, so a model good at one task cannot hide a weak one
for task in [t for t in TASKS.split(",") if t]:
    SUITES[f"task:{task}"] = ("201,202,203", "0.15", "0", f"plan.task={task}")
rows = {}
for suite, (seeds, lv, scen, vs_set) in SUITES.items():
    out = os.path.join(WS, "models", f"vs_{suite.replace(':', '_')}.json")
    subprocess.run([sys.executable, "tools/vs_models.py", ",".join(MAP), seeds, lv, scen, SEC, out],
                   cwd=ROOT, check=True, env={**os.environ, "EARTHLOOP_MACHINE": KIND, "PYTHONPATH": ROOT, "VS_SET": vs_set})
    res = json.load(open(out))
    by = {}
    for r in res:
        by.setdefault(r["kind"], []).append(r)
    t_red = sum(r["red"] for r in by["teacher"]) / len(by["teacher"])
    for kind, rs in by.items():
        red = sum(r["red"] for r in rs) / len(rs) * 100
        rows.setdefault(kind, {})[suite] = {
            "red": round(red, 1), "min": round(min(r["red"] for r in rs) * 100, 1),
            "conf": round(sum(r["conf"] for r in rs) / len(rs) * 100, 1),
            "completion": round(sum(r["completion"] for r in rs) / len(rs) * 100, 1),
            "fuel_l_per_m3": round(sum(r["fuel_l"] / max(r["done_m3"], 0.1) for r in rs) / len(rs), 3),
            "pct_teacher": round(red / max(t_red * 100, 1e-9) * 100, 1)}
table = []
for kind, suites in rows.items():
    table.append({"kind": kind, "name": "Teacher" if kind == "teacher" else kind,
                  "strategy": "Rule-based reactive operator (uses true terrain); reference" if kind == "teacher" else MAP.get(kind, ""),
                  **suites, "avg_pct": round(sum(s["pct_teacher"] for s in suites.values()) / len(suites), 1)})
table.sort(key=lambda r: -r["avg_pct"])
json.dump(table, open(os.path.join(WS, "models", "strategies.json"), "w"), ensure_ascii=False, indent=1)
with open(os.path.join(WS, "models", "strategies.md"), "w", encoding="utf-8") as fh:
    fh.write(f"# {KIND}: learning strategies vs teacher ({SEC} s, suites std/div/hard)\n\n")
    keys = list(SUITES)
    fh.write("| Model | " + " | ".join(keys) + " | mean % of teacher | l/m3 (std) |\n|---|" + "---|" * len(keys) + "---|---|\n")
    for r in table:
        fh.write(f"| {r['name']} | " + " | ".join(f"{r[k]['red']} %" for k in keys) + f" | {r['avg_pct']} % | {r['std']['fuel_l_per_m3']} |\n")
chart(table, list(SUITES), os.path.join(WS, "models", "strategies.png"))
for r in table:
    print(f"{r['name']:<12s} " + "  ".join(f"{k} {r[k]['red']:5.1f}%" for k in SUITES) + f"  -> {r['avg_pct']:5.1f}% of teacher")
