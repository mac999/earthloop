"""Stage 7: ship the model to site (packaging, signing, rollback).

Weights alone are not enough: normalization stats, observation channel order,
and config hash must travel with them to reproduce preprocessing. The deploy
unit is therefore a package of weights, metadata, and checksum.

The manifest keeps the active and previous versions so a watchdog timeout or
safety violation can roll back to the last good one.
"""
from __future__ import annotations

import json
import os
import shutil
import time

MANIFEST = "deploy/manifest.json"


def _manifest(store) -> dict:
    return store.read_json(MANIFEST, {"active": None, "history": [], "target": None}) or \
        {"active": None, "history": [], "target": None}


def package(cfg, store, model_name: str | None = None) -> dict:
    models = store.list("models", ".npz")
    if not models:
        store.event("error", "deploy", "No model to deploy.")
        return {"ok": False}
    path = models[-1]
    if model_name:
        from ..store import match_name
        match = match_name(models, model_name, ".npz")
        if not match:
            store.event("error", "deploy", f"Model not found: {model_name}")
            return {"ok": False}
        path = match[-1]
    name = os.path.basename(path).replace(".npz", "")
    meta_path = path.replace(".npz", ".meta.json")

    pkg_dir = store.path("deploy", f"{name}")
    os.makedirs(pkg_dir, exist_ok=True)
    shutil.copy2(path, os.path.join(pkg_dir, "weights.npz"))
    shutil.copy2(meta_path, os.path.join(pkg_dir, "meta.json"))

    pcfg = cfg.section("deploy.package")
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    card = {
        "model": name,
        "created": time.time(),
        "config_hash": cfg.hash() if pcfg.get("include_config_hash", True) else None,
        "obs_channels": meta.get("obs_channels"),
        "act_channels": meta.get("act_channels"),
        "rate_hz": meta.get("rate_hz"),
        "seq_len": meta.get("spec", {}).get("seq_len"),
        "norm": {"mean": meta.get("x_mean"), "std": meta.get("x_std")}
                if pcfg.get("include_norm_stats", True) else None,
        "val_mae": meta.get("val_mae"), "val_r2": meta.get("val_r2"),
    }
    with open(os.path.join(pkg_dir, "model_card.json"), "w", encoding="utf-8") as fh:
        json.dump(card, fh, ensure_ascii=False, indent=2)

    digest = store.sha256_file(os.path.join(pkg_dir, "weights.npz"))
    with open(os.path.join(pkg_dir, "SHA256"), "w", encoding="utf-8") as fh:
        fh.write(digest + "  weights.npz\n")

    store.event("info", "deploy", f"Package created {name} (sha256 {digest[:12]}…)")
    return {"ok": True, "name": name, "dir": pkg_dir, "sha256": digest, "card": card}


def send(cfg, store, model_name: str | None = None, force: bool = False) -> dict:
    """Send a package to site only if it passed the validation gates."""
    pkg = package(cfg, store, model_name)
    if not pkg.get("ok"):
        return pkg
    name = pkg["name"]

    report = store.read_json(f"models/{name}.validate.json", None)
    if report is None and not force:
        store.event("warn", "deploy", f"No validation record for {name}. Run validate first.")
        return {"ok": False, "reason": "not_validated", "name": name}
    if report is not None and not report.get("ok") and not force:
        failed = [g["label"] for g in report.get("gates", []) if not g["pass"]]
        store.event("error", "deploy", f"Send blocked, validation failed: {name} ({', '.join(failed)})")
        return {"ok": False, "reason": "gate_failed", "failed": failed, "name": name}

    man = _manifest(store)
    prev = man.get("active")
    entry = {
        "model": name, "sha256": pkg["sha256"],
        "sent_at": time.time(),
        "target": cfg.get("deploy.target"),
        "validated": bool(report.get("ok")) if report else False,
        "forced": bool(force),
    }
    man["active"] = entry
    man["target"] = cfg.get("deploy.target")
    hist = [prev] + man.get("history", []) if prev else man.get("history", [])
    man["history"] = [h for h in hist if h][: int(cfg.get("deploy.keep_previous_versions", 3))]
    store.write_json(MANIFEST, man)
    store.event("info", "deploy",
                f"Sent to site → {entry['target']} / active model {name}"
                + (" (validation bypassed)" if force else ""))
    return {"ok": True, "active": entry, "previous": prev}


def ensure_default(cfg, store) -> dict:
    """If no model is active, deploy deploy.default_model as the initial site model.

    Lets a fresh checkout run autonomous operation right away. The default is the
    best strategy from comparison runs (currently sp_ft: the DAgger model
    fine-tuned on diversified scenarios).
    """
    man = _manifest(store)
    if man.get("active"):
        return man
    name = cfg.get("deploy.default_model")
    if not name or not os.path.exists(store.path("models", f"{name}.npz")):
        return man
    store.event("info", "deploy", f"No active model; deploying default model {name}.")
    send(cfg, store, name, force=True)
    return _manifest(store)


def rollback(cfg, store, reason: str = "manual") -> dict:
    man = _manifest(store)
    hist = man.get("history", [])
    if not hist:
        store.event("warn", "deploy", "No previous version to roll back to.")
        return {"ok": False}
    prev = hist[0]
    man["history"] = hist[1:]
    dropped = man.get("active")
    man["active"] = prev
    store.write_json(MANIFEST, man)
    store.event("warn", "deploy",
                f"Rollback: {dropped['model'] if dropped else 'none'} → {prev['model']} (reason {reason})")
    return {"ok": True, "active": prev, "dropped": dropped, "reason": reason}


def status(store) -> dict:
    man = _manifest(store)
    return {
        "active": man.get("active"),
        "history": man.get("history", []),
        "target": man.get("target"),
    }
