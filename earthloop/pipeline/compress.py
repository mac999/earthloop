"""Stage 2: real-time compression on the Orin board.

Point clouds are voxel-downsampled to one point per cell. Telemetry is
delta-encoded, fixed-point quantized per channel, then losslessly compressed.
The config says zstd; stdlib zlib is used here to avoid a dependency
(same pipeline structure, ratio reported only).
"""
from __future__ import annotations

import io
import zlib

import numpy as np


# ────────────────────────────────────────────────────────────── point cloud LOD
def voxel_downsample(points: np.ndarray, voxel_m: float) -> np.ndarray:
    """Keep one point per voxel cell."""
    if len(points) == 0 or voxel_m <= 0:
        return points
    keys = np.floor(points[:, :3] / voxel_m).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]


def lod_pyramid(points: np.ndarray, levels: list[float]) -> dict:
    """Point counts per configured LOD level (the control viewer picks by distance)."""
    out = {}
    for lv in levels:
        pts = voxel_downsample(points, float(lv))
        out[str(lv)] = {"voxel_m": float(lv), "points": int(len(pts))}
    return out


# ───────────────────────────────────────────────────── telemetry compression
def quantize(arr: np.ndarray, bits: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel min-max fixed-point quantization."""
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    span = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    qmax = (1 << bits) - 1
    q = np.round((arr - lo) / span * qmax).astype(np.uint16 if bits <= 16 else np.uint32)
    return q, lo.astype(np.float32), span.astype(np.float32)


def dequantize(q: np.ndarray, lo: np.ndarray, span: np.ndarray, bits: int = 16) -> np.ndarray:
    qmax = (1 << bits) - 1
    return q.astype(np.float32) / qmax * span + lo


def compress_telemetry(arr: np.ndarray, bits: int = 16, level: int = 7) -> dict:
    """Quantize, delta-encode, zlib. Returns sizes and parameters needed to decode."""
    raw_bytes = int(arr.astype(np.float32).nbytes)
    q, lo, span = quantize(arr, bits)
    # First row is absolute, the rest are deltas. Using prepend=q[:1] would zero
    # the first row and shift every channel by a constant (no longer lossless).
    qi = q.astype(np.int64)
    d = np.empty_like(qi, dtype=np.int64)
    d[0] = qi[0]
    if len(qi) > 1:
        d[1:] = np.diff(qi, axis=0)
    blob = zlib.compress(d.astype(np.int32).tobytes(), level)
    return {
        "blob": blob,
        "shape": arr.shape,
        "lo": lo,
        "span": span,
        "bits": bits,
        "raw_bytes": raw_bytes,
        "comp_bytes": len(blob),
        "ratio": round(raw_bytes / max(1, len(blob)), 2),
    }


def decompress_telemetry(pack: dict) -> np.ndarray:
    d = np.frombuffer(zlib.decompress(pack["blob"]), dtype=np.int32).reshape(pack["shape"])
    q = np.cumsum(d.astype(np.int64), axis=0)
    return dequantize(q, pack["lo"], pack["span"], pack["bits"])


# ─────────────────────────────────────────────────────────── pipeline
def roundtrip_error(arr: np.ndarray, bits: int = 16, level: int = 7) -> float:
    """Max relative roundtrip error; should stay within quantization resolution."""
    back = decompress_telemetry(compress_telemetry(arr, bits, level))
    span = np.maximum(arr.max(0) - arr.min(0), 1e-12)
    return float(np.max(np.abs(back - arr) / span))


def run(cfg, store, progress=None) -> dict:
    """Compress raw/*.npz, record statistics, and write intermediate output."""
    files = store.list("raw", ".npz")
    if not files:
        store.event("warn", "compress", "No raw data to compress. Run acquire first.")
        return {"files": 0}

    tcfg = cfg.section("compression.telemetry")
    pcfg = cfg.section("compression.pcd")
    bits = int(tcfg.get("float_quantize_bits", 16))
    level = int(tcfg.get("zstd_level", 7))

    total_raw = total_comp = 0
    per_file = []
    for i, p in enumerate(files):
        with np.load(p, allow_pickle=False) as z:
            data = z["data"]
            terrain_z = z["terrain_z"]
            grid = float(z["grid_m"])
        pack = compress_telemetry(data, bits, level)
        rt = roundtrip_error(data, bits, level)
        if rt > 2.0 / ((1 << bits) - 1):
            store.event("error", "compress",
                        f"Compression roundtrip error exceeds quantization resolution: "
                        f"{rt:.3e} ({p.split('/')[-1]})")
        total_raw += pack["raw_bytes"]
        total_comp += pack["comp_bytes"]

        # Point cloud LOD: use the terrain grid as a representative frame
        nx, ny = terrain_z.shape
        xs = (np.arange(nx) - (nx - 1) / 2) * grid
        ys = (np.arange(ny) - (ny - 1) / 2) * grid
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        cloud = np.stack([gx.ravel(), gy.ravel(), terrain_z.ravel()], 1)
        pyr = lod_pyramid(cloud, pcfg.get("lod_levels", [0.25]))

        per_file.append({
            "file": p.split("/")[-1],
            "samples": int(data.shape[0]),
            "raw_bytes": pack["raw_bytes"],
            "comp_bytes": pack["comp_bytes"],
            "ratio": pack["ratio"],
            "roundtrip_rel_err": rt,
            "pcd_lod": pyr,
        })
        if progress:
            progress(i / len(files))

    ratio = round(total_raw / max(1, total_comp), 2)
    result: dict = {
        "files": len(files),
        "raw_bytes": total_raw,
        "comp_bytes": total_comp,
        "ratio": ratio,
        "method_pcd": pcfg.get("method"),
        "default_lod_m": pcfg.get("default_lod_m"),
        "method_telemetry": tcfg.get("method"),
        "per_file": per_file,
    }
    store.write_json("logs/compress.json", result)
    worst = max((d["roundtrip_rel_err"] for d in per_file), default=0.0)
    result["roundtrip_rel_err_max"] = worst
    store.event("info", "compress",
                f"Telemetry compressed {total_raw/1e6:.1f}MB → {total_comp/1e6:.1f}MB (×{ratio}), "
                f"point cloud LOD {pcfg.get('default_lod_m')}m voxels, "
                f"max roundtrip rel. error {worst:.2e} (quantization step {1/((1<<bits)-1):.2e})")
    return result
