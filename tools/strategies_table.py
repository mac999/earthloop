"""Teacher-relative scores per learning strategy for one machine -> runs/<kind>/models/strategies.json.

    PYTHONPATH=. python tools/strategies_table.py <kind> <seconds> ref_model=strategy_key[,...]

Three suites, as for the excavator: std (standard plan, ±15 % terrain), div (randomized
scenario, ±15 %), hard (randomized, ±30 %). Each row: residual reduction mean/min, conformance,
and % of the teacher's reduction; avg_pct over the suites. The training tab ranks presets by it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIND, SEC = sys.argv[1], sys.argv[2]
MAP = dict(item.split("=") for item in sys.argv[3].split(","))        # model -> strategy key
SUITES = {"std": ("201,202,203,204", "0.15", "0"), "div": ("301,302,303,304", "0.15", "1"),
          "hard": ("401,402,403", "0.30", "1")}
WS = subprocess.check_output([sys.executable, "-c",
    f"from earthloop.config import Config; print(Config.load(machine='{KIND}').workspace())"], cwd=ROOT, text=True).strip()
rows = {}
for suite, (seeds, lv, scen) in SUITES.items():
    out = os.path.join(WS, "models", f"vs_{suite}.json")
    subprocess.run([sys.executable, "tools/vs_models.py", ",".join(MAP), seeds, lv, scen, SEC, out],
                   cwd=ROOT, check=True, env={**os.environ, "EARTHLOOP_MACHINE": KIND, "PYTHONPATH": ROOT})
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
    fh.write("| Model | std | div | hard | mean % of teacher | l/m3 (std) |\n|---|---|---|---|---|---|\n")
    for r in table:
        fh.write(f"| {r['name']} | {r['std']['red']} % | {r['div']['red']} % | {r['hard']['red']} % | {r['avg_pct']} % | {r['std']['fuel_l_per_m3']} |\n")
for r in table:
    print(f"{r['name']:<12s} std {r['std']['red']:5.1f}%  div {r['div']['red']:5.1f}%  hard {r['hard']['red']:5.1f}%  -> {r['avg_pct']:5.1f}% of teacher")
