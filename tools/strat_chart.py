"""Models by learning strategy: summary table and chart of performance relative to the teacher.

Input:  runs/models/vm_{std,div,hard}_*.json (output of vs_models.py)
Output: runs/models/strategies.png, strategies.md, strategies.json
"""
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from earthloop.report import FG, MUTED, _style, _pick_font

_pick_font()
SUITES = [("std", "Standard plan ±15% (201–208)"), ("div", "Diversified ±15% (301–308)"),
          ("hard", "Diversified + strong deformation ±30% (401–405)")]

# (kind, short name, learning strategy description)
STRATS = [
    ("teacher",        "Teacher",                     "Rule-based reactive operator (uses true terrain and bucket load); reference"),
    ("sp_v2",          "BC only",                     "Behavior cloning of teacher demos only (no DAgger)"),
    ("sp_v3",          "BC + phase balance",          "BC + oversampled loading phase"),
    ("sp_dag1@noclip", "DAgger (no clip)",            "1 DAgger round, before the root-cause fix; no input clipping"),
    ("sp_dag1",        "DAgger + input clip",         "1 DAgger round + ±5σ inference input clipping (after the fix)"),
    ("sp_t2",          "Terrain-varied + DAgger",     "Trained from scratch on terrain-varied data + DAgger"),
    ("exp_b0",         "Std floor + clip",            "Surface std floor 0.05 + clipping in training and inference"),
    ("exp_b2",         "Surface masking",             "exp_b0 + random surface token masking"),
    ("exp_b1",         "Action chunking 25",          "exp_b0 + 25-step action chunking"),
    ("sp_div",         "Scenario-diverse (scratch)",  "Randomized lift, depth, soil and mid-job start + DART, from scratch"),
    ("sp_div_aug",     "Scenario-diverse + aug",      "Above + left/right mirror and input noise augmentation, from scratch"),
    ("sp_ft",          "Scenario-diverse fine-tune",  "Fine-tuned from sp_dag1 weights on diversified data (default)"),
    ("sp_ft_aug",      "Fine-tune + aug",             "Above + mirror and noise augmentation"),
]

data = {}
for key, _ in SUITES:
    uniq = {}
    for f in sorted(glob.glob(f"runs/models/vm_{key}_*.json")):
        for r in json.load(open(f)):
            uniq[(r["kind"], r["seed"])] = r
    data[key] = list(uniq.values())


def vals(suite, kind, k):
    return np.array([r[k] for r in data[suite] if r["kind"] == kind]) * 100


rows = []
for kind, short, desc in STRATS:
    row = {"kind": kind, "name": short, "strategy": desc}
    for key, _ in SUITES:
        v, c = vals(key, kind, "red"), vals(key, kind, "conf")
        t = vals(key, "teacher", "red").mean()
        if len(v) == 0:
            continue
        row[key] = {"red": round(float(v.mean()), 1), "min": round(float(v.min()), 1),
                    "ge20": f"{int((v >= 20).sum())}/{len(v)}",
                    "conf": round(float(c.mean()), 1),
                    "pct_teacher": round(float(v.mean() / t * 100), 0)}
    if all(k in row for k, _ in SUITES):
        row["avg_pct"] = round(float(np.mean([row[k]["pct_teacher"] for k, _ in SUITES])), 0)
        rows.append(row)

json.dump(rows, open("runs/models/strategies.json", "w"), ensure_ascii=False, indent=1)

# ── table (markdown)
md = ["| Rank | Model | Learning strategy | " + " | ".join(f"{t}: residual reduction / min / ≥20% / conformance / vs teacher" for _, t in SUITES)
      + " | Mean vs teacher |", "|---|---|---|" + "---|" * len(SUITES) + "---|"]
ranked = [r for r in rows if r["kind"] != "teacher"]
ranked.sort(key=lambda r: -r["avg_pct"])
for i, r in enumerate([next(x for x in rows if x["kind"] == "teacher")] + ranked):
    cells = []
    for key, _ in SUITES:
        d = r[key]
        cells.append(f"{d['red']}% / {d['min']}% / {d['ge20']} / {d['conf']}% / {d['pct_teacher']:.0f}%")
    md.append(f"| {'ref' if r['kind']=='teacher' else i} | {r['kind'].replace('@noclip',' (no clip)')} "
              f"| {r['strategy']} | " + " | ".join(cells) + f" | {r['avg_pct']:.0f}% |")
open("runs/models/strategies.md", "w").write(
    "# Performance by learning strategy, relative to the teacher\n\n"
    "Unseen terrains: 8 standard + 8 diversified (±15% ground deformation) + 5 diversified with strong deformation (±30%), 240 s each. "
    "Same deployment setup for all (input clipping, loading hybrid, stall recovery).\n\n" + "\n".join(md) + "\n")
print("\n".join(md))

# ── chart: % of teacher (horizontal bars, sorted by mean)
order = sorted(ranked, key=lambda r: r["avg_pct"])
fig, axes = plt.subplots(1, 4, figsize=(19, 6.4), dpi=140, sharey=True)
fig.patch.set_facecolor("white")
y = np.arange(len(order))
names = [r["name"] for r in order]
best = max(ranked, key=lambda r: r["avg_pct"])["kind"]
for ax, (key, ttl) in zip(axes[:3], SUITES):
    pv = [r[key]["pct_teacher"] for r in order]
    mn = [r[key]["min"] for r in order]
    cols = ["#4a6b8a" if r["kind"] == best else "#9aa5b1" for r in order]
    ax.barh(y, pv, 0.68, color=cols)
    ax.axvline(100, color="#8a6b4a", lw=1.2, ls="--")
    for yi, (p, r) in enumerate(zip(pv, order)):
        ax.text(p + 2, yi, f"{p:.0f}%  ({r[key]['red']:.1f}%)", va="center", fontsize=7.8, color=FG,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    ax.set_xlim(0, max(140, max(pv) + 35))
    _style(ax, ttl, "Residual reduction vs teacher (teacher = 100%)", "")
    ax.text(101, len(order) - 0.4, "Teacher", color="#8a6b4a", fontsize=8, va="bottom")
ax = axes[3]
for (key, _, mk, c), dy in zip((("std", "Standard", "o", "#4a6b8a"), ("div", "Diversified", "s", "#8a6b4a"), ("hard", "Strong deformation", "^", "#5f7a5f")), (-0.2, 0, 0.2)):
    ax.scatter([r[key]["conf"] for r in order], y + dy,
               marker=mk, color=c, s=26, label=dict(SUITES)[key].split(" (")[0], zorder=3)
for key, c in (("std", "#4a6b8a"), ("div", "#8a6b4a"), ("hard", "#5f7a5f")):
    t = next(r for r in rows if r["kind"] == "teacher")[key]["conf"]
    ax.axvline(t, color=c, lw=1, ls=":")
_style(ax, "Conformance within ±5 cm (dotted = teacher)", "%", "")
leg = ax.legend(frameon=True, fontsize=8, loc="lower right", labelcolor=FG, framealpha=1.0)
leg.get_frame().set_edgecolor("none")
leg.set_zorder(5)
axes[0].set_yticks(y)
axes[0].set_yticklabels(names, fontsize=8.6)
for t, r in zip(axes[0].get_yticklabels(), order):
    if r["kind"] == best:
        t.set_fontweight("bold")
fig.suptitle("Model performance by learning strategy: 21 unseen terrains × 240 s (in parentheses: absolute residual reduction); "
             "dark bar = default model", fontsize=9.5, color=FG, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("runs/models/strategies.png", bbox_inches="tight", facecolor="white")
print("saved runs/models/strategies.png")
