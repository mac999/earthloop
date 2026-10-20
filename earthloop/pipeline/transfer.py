"""Stage 3: one-minute bundles and Wi-Fi uplink.

The on-site Orin packs compressed telemetry into one-minute bundles and sends
them to the control center. During Wi-Fi outages bundles are buffered on the
board (store-and-forward) and flushed in order on recovery. Each bundle
carries a SHA-256 checksum verified on receipt.
"""
from __future__ import annotations

import json
import os
import pickle
import time

import numpy as np

from .compress import compress_telemetry, decompress_telemetry


def _bundle_name(idx: int, t0: float) -> str:
    return time.strftime("%Y%m%dT%H%M%S", time.gmtime(t0)) + f"_{idx:04d}.cpb"


def make_bundles(cfg, store, progress=None) -> list[str]:
    """Split raw episodes into bundles of ``transfer.bundle_period_s``."""
    files = store.list("raw", ".npz")
    if not files:
        store.event("warn", "transfer", "No raw data to bundle.")
        return []

    period = float(cfg.get("transfer.bundle_period_s", 60))
    bits = int(cfg.get("compression.telemetry.float_quantize_bits", 16))
    level = int(cfg.get("compression.telemetry.zstd_level", 7))
    made: list[str] = []
    idx = 0
    t0 = time.time()

    # Skip sources already bundled (raw data keeps growing under DAgger)
    done = set(store.read_json("bundles/_sources.json", []) or [])
    files = [p for p in files if os.path.basename(p) not in done]
    if not files:
        store.event("info", "transfer", "No new raw data to bundle (all sent)")
        return []

    for fi, p in enumerate(files):
        with np.load(p, allow_pickle=False) as z:
            data = z["data"]
            channels = [str(c) for c in z["channels"]]
            rate = float(z["rate_hz"])
            surf = z["surf"] if "surf" in z.files else None
            obj_s = z["obj_slam"] if "obj_slam" in z.files else None
            obj_t = z["obj_truth"] if "obj_truth" in z.files else None
            obj_keys = [str(k) for k in z["obj_keys"]] if "obj_keys" in z.files else []
        chunk = max(1, int(period * rate))
        for s in range(0, len(data), chunk):
            seg = data[s:s + chunk]
            if len(seg) < 2:
                continue
            pack = compress_telemetry(seg, bits, level)
            payload = {
                "machine": cfg.get("machine.id"),
                "site": cfg.get("site.id"),
                "source": os.path.basename(p),
                "t_start": s / rate,
                "rate_hz": rate,
                "channels": channels,
                "samples": int(len(seg)),
                "telemetry": pack,
                # SLAM residual field is small (9×20 float @10Hz ≈ 1.8kB/s), so ship it as is
                "surface": None if surf is None else surf[s:s + chunk].astype(np.float16),
                "obj_slam": None if obj_s is None else obj_s[s:s + chunk].astype(np.float32),
                "obj_truth": None if obj_t is None else obj_t[s:s + chunk].astype(np.float32),
                "obj_keys": obj_keys,
                "format": cfg.get("transfer.format", "mcap_like"),
            }
            blob = pickle.dumps(payload, protocol=4)
            name = _bundle_name(idx, t0 + idx * period)
            path = store.path("bundles", name)
            with open(path, "wb") as fh:
                fh.write(blob)
            meta = {
                "name": name, "bytes": len(blob),
                "sha256": store.sha256(blob),
                "samples": payload["samples"], "source": payload["source"],
                "created": time.time(), "state": "pending",
            }
            store.write_json(f"bundles/{name}.json", meta)
            made.append(path)
            idx += 1
        if progress:
            progress(fi / len(files))

    done.update(os.path.basename(x) for x in files)
    store.write_json("bundles/_sources.json", sorted(done))
    total = sum(os.path.getsize(p) for p in made)
    store.event("info", "transfer",
                f"Created {len(made)} bundles (period {period:.0f}s, total {total/1e6:.1f}MB, "
                f"checksum {cfg.get('transfer.checksum')})")
    return made


def uplink(cfg, store, progress=None) -> dict:
    """Upload bundles to the control center over the Wi-Fi model; buffer during outages."""
    net = cfg.section("site.network")
    rng = np.random.default_rng(int(cfg.get("train.seed", 0)) + 7)
    mbps = float(net.get("nominal_mbps", 150))
    p_out = float(net.get("outage_probability", 0.0))
    loss = float(net.get("packet_loss_pct", 0.0)) / 100.0
    retries = cfg.section("transfer.retry")
    max_attempts = int(retries.get("max_attempts", 3))

    pend = [p for p in store.list("bundles", ".cpb")
            if (store.read_json(f"bundles/{os.path.basename(p)}.json", {}) or {}
                ).get("state") in (None, "pending", "buffered", "failed")]
    if not pend:
        store.event("info", "transfer", "No bundles to upload (all received)")
        return {"bundles": 0, "delivered": 0, "buffered": 0, "retransmits": 0,
                "bytes": 0, "nominal_mbps": mbps,
                "endpoint": cfg.get("transfer.control_center_endpoint")}
    sent, buffered, resent, bytes_sent = 0, 0, 0, 0
    outage_until = -1.0
    clock = 0.0
    period = float(cfg.get("transfer.bundle_period_s", 60))

    for i, p in enumerate(pend):
        name = os.path.basename(p)
        meta = store.read_json(f"bundles/{name}.json", {}) or {}
        size = os.path.getsize(p)
        clock += period

        if clock > outage_until and rng.random() < p_out:
            lo, hi = net.get("outage_duration_s", [20, 120])
            dur = float(rng.uniform(float(lo), float(hi)))
            outage_until = clock + dur
            store.event("warn", "transfer",
                        f"Wi-Fi outage {dur:.0f}s, switching to store-and-forward", bundle=name)

        if clock <= outage_until:
            meta["state"] = "buffered"
            buffered += 1
            store.write_json(f"bundles/{name}.json", meta)
            continue

        ok = False
        for attempt in range(max_attempts):
            if rng.random() < loss and attempt < max_attempts - 1:
                resent += 1
                continue
            ok = True
            break
        if not ok:
            meta["state"] = "failed"
            store.write_json(f"bundles/{name}.json", meta)
            store.event("error", "transfer", f"Bundle upload failed (retries exhausted): {name}")
            continue

        with open(p, "rb") as fh:
            blob = fh.read()
        if store.sha256(blob) != meta.get("sha256"):
            store.event("error", "transfer", f"Checksum mismatch: {name}")
            meta["state"] = "corrupt"
            store.write_json(f"bundles/{name}.json", meta)
            continue

        dst = store.path("center", name)
        with open(dst, "wb") as fh:
            fh.write(blob)
        meta["state"] = "delivered"
        meta["uplink_s"] = round(size * 8 / (mbps * 1e6), 3)
        store.write_json(f"bundles/{name}.json", meta)
        sent += 1
        bytes_sent += size
        if progress:
            progress(i / max(1, len(pend)))

    # Flush bundles buffered during the outage
    if buffered and net.get("store_and_forward", True):
        flushed = 0
        for p in pend:
            name = os.path.basename(p)
            meta = store.read_json(f"bundles/{name}.json", {}) or {}
            if meta.get("state") != "buffered":
                continue
            with open(p, "rb") as fh:
                blob = fh.read()
            with open(store.path("center", name), "wb") as fh:
                fh.write(blob)
            meta["state"] = "delivered_late"
            store.write_json(f"bundles/{name}.json", meta)
            flushed += 1
            bytes_sent += len(blob)
        store.event("info", "transfer", f"Link restored, flushed {flushed} buffered bundles")
        sent += flushed
        buffered = 0

    result = {
        "bundles": len(pend), "delivered": sent, "buffered": buffered,
        "retransmits": resent, "bytes": bytes_sent,
        "nominal_mbps": mbps,
        "endpoint": cfg.get("transfer.control_center_endpoint"),
    }
    store.write_json("logs/transfer.json", result)
    store.event("info", "transfer",
                f"Uplink done: {sent}/{len(pend)} bundles, {bytes_sent/1e6:.1f}MB, {resent} retransmits")
    return result


def read_center_bundles(store) -> dict:
    """Decode bundles received at the control center (telemetry, SLAM residual field, objectives)."""
    segs, surfs, objs, objt, epi = [], [], [], [], []
    channels, rate, obj_keys = None, 50.0, []
    sources: list[str] = []
    ep_index: dict[str, int] = {}
    for p in sorted(store.list("center", ".cpb")):
        with open(p, "rb") as fh:
            payload = pickle.load(fh)
        arr = decompress_telemetry(payload["telemetry"])
        if channels is None:
            channels = payload["channels"]
            rate = float(payload["rate_hz"])
            obj_keys = payload.get("obj_keys", [])
        segs.append(arr)
        src = payload.get("source", "")
        sources.append(src)
        ep_index.setdefault(src, len(ep_index))
        epi.append(np.full(len(arr), ep_index[src], np.int32))
        if payload.get("surface") is not None:
            surfs.append(np.asarray(payload["surface"], np.float32))
        if payload.get("obj_slam") is not None:
            objs.append(np.asarray(payload["obj_slam"], np.float32))
        if payload.get("obj_truth") is not None:
            objt.append(np.asarray(payload["obj_truth"], np.float32))
    if not segs:
        return {"data": np.zeros((0, 0), np.float32), "channels": [], "rate_hz": rate,
                "surf": None, "obj_slam": None, "obj_truth": None,
                "obj_keys": [], "sources": [], "episode": np.zeros(0, np.int32)}
    return {
        "data": np.concatenate(segs, 0),
        "channels": channels or [],
        "rate_hz": rate,
        "surf": np.concatenate(surfs, 0) if surfs else None,
        "obj_slam": np.concatenate(objs, 0) if objs else None,
        "obj_truth": np.concatenate(objt, 0) if objt else None,
        "obj_keys": obj_keys,
        "sources": sources,
        "episode": np.concatenate(epi, 0),
    }
