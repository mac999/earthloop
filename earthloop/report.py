"""Training curve and rollout convergence plots.

Muted, low-saturation palette. Color only separates series; values are read
from lines and axes.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

def _pick_font() -> None:
    """Use a CJK font if one is installed; otherwise keep the default."""
    from matplotlib import font_manager as fm
    have = {f.name for f in fm.fontManager.ttflist}
    for cand in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic",
                 "Malgun Gothic", "AppleGothic", "IPAGothic"):
        if cand in have:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


_pick_font()

PALETTE = ["#4a6b8a", "#8a6b4a", "#5f7a5f", "#7a5f73", "#6b6b6b", "#8a7a4a"]
GRID = "#d8dde2"
FG = "#2b3138"
MUTED = "#767f88"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10, color=FG, pad=8, loc="left")
    ax.set_xlabel(xlabel, fontsize=8.5, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=8.5, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)


def training_curves(store, model_name: str, out_path: str | None = None) -> str:
    """Training loss and validation metric curves."""
    meta_path = os.path.join(store.root, "models", f"{model_name}.meta.json")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    h = meta.get("history", [])
    if not h:
        raise ValueError("No training history")

    ep = [r["epoch"] for r in h]
    loss = [r["loss"] for r in h]
    mae = [r["val_mae"] for r in h]
    r2 = [r["val_r2"] for r in h]
    dr2 = [r.get("val_dres_r2", np.nan) for r in h]
    best = int(meta.get("best_epoch", ep[-1]))

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5), dpi=140)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.plot(ep, loss, color=PALETTE[0], linewidth=1.6)
    _style(ax, "Training loss (weighted cross-entropy + aux)", "Epoch", "loss")

    ax = axes[1]
    ax.plot(ep, mae, color=PALETTE[1], linewidth=1.6, label="Val action MAE")
    ax.axvline(best, color=MUTED, linewidth=0.9, linestyle="--")
    ax.annotate(f"best {best}", (best, max(mae)), textcoords="offset points",
                xytext=(4, -10), fontsize=7.5, color=MUTED)
    _style(ax, "Validation action MAE", "Epoch", "MAE (joystick -1..1)")

    ax = axes[2]
    ax.plot(ep, r2, color=PALETTE[2], linewidth=1.6, label="Action R²")
    ax.plot(ep, dr2, color=PALETTE[3], linewidth=1.4, linestyle="--",
            label="Residual reduction R²")
    ax.legend(frameon=False, fontsize=8, labelcolor=FG)
    ax.set_ylim(min(-0.1, float(np.nanmin(r2 + dr2))), 1.0)
    _style(ax, "Validation R²", "Epoch", "R²")

    sub = (f"{model_name} · params {meta.get('n_params', 0):,} · "
           f"dataset {meta.get('dataset', '')} · "
           f"train {meta.get('train_wall_s', 0):.0f}s")
    fig.suptitle(sub, fontsize=8.5, color=MUTED, y=1.0, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_path = out_path or store.path("models", f"{model_name}.curves.png")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def rollout_curves(series: dict, out_path: str, title: str = "Plan surface convergence") -> str:
    """{name: [(t, rmse, conformance), ...]} -> two-panel residual/conformance plot."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), dpi=140)
    fig.patch.set_facecolor("white")
    for i, (name, tr) in enumerate(series.items()):
        t = [p[0] for p in tr]
        axes[0].plot(t, [p[1] for p in tr], color=PALETTE[i % len(PALETTE)],
                     linewidth=1.7, label=name)
        axes[1].plot(t, [p[2] * 100 for p in tr], color=PALETTE[i % len(PALETTE)],
                     linewidth=1.7, label=name)
    _style(axes[0], "Plan surface residual RMSE", "Time (s)", "m")
    _style(axes[1], "Conformance within ±5 cm", "Time (s)", "%")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, labelcolor=FG)
    fig.suptitle(title, fontsize=9.5, color=FG, y=1.0, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def cycle_profile(rows: list[dict], out_path: str) -> str:
    """Cycle breakdown: time per phase and loaded volume."""
    names = [r["name"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), dpi=140)
    fig.patch.set_facecolor("white")

    phases = rows[0]["phases"].keys()
    bottom = np.zeros(len(rows))
    for i, ph in enumerate(phases):
        vals = np.array([r["phases"].get(ph, 0.0) for r in rows])
        axes[0].barh(names, vals, left=bottom, color=PALETTE[i % len(PALETTE)],
                     label=ph, height=0.55)
        bottom += vals
    axes[0].legend(frameon=False, fontsize=7, ncol=3, labelcolor=FG)
    _style(axes[0], "Time by work phase", "s", "")

    axes[1].barh(names, [r["loaded"] for r in rows], color=PALETTE[0],
                 height=0.3, label="Loaded to truck")
    axes[1].barh(names, [r["spill"] for r in rows], color=PALETTE[1],
                 height=0.3, left=[r["loaded"] for r in rows], label="Spilled outside bed")
    axes[1].legend(frameon=False, fontsize=8, labelcolor=FG)
    _style(axes[1], "Loaded volume", "m³", "")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def terrain_generalization(rows: dict, seeds: list, out_path: str,
                           title: str = "Generalization across terrains",
                           label_prefix: str = "terrain ") -> str:
    """{name: [(seed, residual_reduction, conformance, in_plan), ...]} -> per-terrain bar comparison."""
    names = list(rows)
    n, m = len(seeds), len(names)
    x = np.arange(n)
    w = 0.8 / max(m, 1)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), dpi=140)
    fig.patch.set_facecolor("white")
    panels = [("Plan residual reduction", 1), ("Conformance within tolerance", 2), ("Cut inside plan sector", 3)]
    for ax, (ttl, k) in zip(axes, panels):
        for i, nm in enumerate(names):
            vals = [r[k] * 100 for r in rows[nm]]
            ax.bar(x + i * w - 0.4 + w / 2, vals, width=w * 0.92,
                   color=PALETTE[i % len(PALETTE)], label=nm)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{label_prefix}{s}" for s in seeds], fontsize=8)
        _style(ax, ttl, "", "%")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=FG)
    fig.suptitle(title, fontsize=9.5, color=FG, y=1.0, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
