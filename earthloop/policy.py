"""Field inference wrapper, equivalent to the policy_runner node on the Orin.

Reproduces the training preprocessing exactly (channel order, normalization
stats, token stride). If this drifts, the model sees different inputs than in
training and misbehaves, so stats and channel order ship in the model package.
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from .model import SurfacePolicy, bin_centers


class PolicyRunner:
    def __init__(self, model: SurfacePolicy, meta: dict):
        self.model = model
        self.meta = meta
        self.obs_ids = [c.split(".", 1)[-1] if c.startswith("est.") else c
                        for c in meta["obs_channels"]]
        self.raw_ids = list(meta["obs_channels"])
        self.p_mean = np.asarray(meta["p_mean"], np.float32)
        self.p_std = np.asarray(meta["p_std"], np.float32)
        self.s_mean = np.asarray(meta["s_mean"], np.float32)
        self.s_std = np.asarray(meta["s_std"], np.float32)
        self.input_clip = float(meta.get("input_clip_sigma", 5.0))
        self.last_max_z = 0.0
        self.last_entropy = 0.0
        self.dr_scale = float(meta.get("dr_scale", 1.0))
        self.ablate_surface = bool(meta.get("ablate_surface", False))
        self.T = int(meta.get("window_T", model.spec.seq_len))
        self.stride = int(meta.get("token_stride", 1))
        self.idx = np.arange(self.T - 1, -1, -self.stride)[::-1]
        self.buf: np.ndarray | None = None
        self.latency_ms: list[float] = []
        self.chunk = int(getattr(model.spec, "chunk", 1))
        self.ens_decay = float(meta.get("ensemble_decay", 0.25))
        self._ens: deque = deque(maxlen=max(1, self.chunk))
        self.n_bins = int(getattr(model.spec, "n_bins", 1))
        self.centers = bin_centers(self.n_bins) if self.n_bins > 1 else None

    # ----------------------------------------------------------------- obs
    def _row(self, obs: dict) -> np.ndarray:
        out = np.empty(len(self.raw_ids), np.float32)
        for k, (raw, short) in enumerate(zip(self.raw_ids, self.obs_ids)):
            v = obs.get(raw)
            if v is None:
                v = obs.get(short, 0.0)
            out[k] = float(v)
        return out

    def push(self, obs: dict) -> None:
        row = self._row(obs)
        if self.buf is None or self.buf.shape != (self.T, len(row)):
            # Zero-filling on cold start is out of distribution; fill with the current obs.
            self.buf = np.tile(row, (self.T, 1))
        else:
            self.buf = np.roll(self.buf, -1, axis=0)
            self.buf[-1] = row

    def ready(self) -> bool:
        return self.buf is not None

    # ----------------------------------------------------------- inference
    def act(self, surf_tokens: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (4-channel joystick command, predicted residual reduction [m])."""
        assert self.buf is not None, "call push() first"
        xp = ((self.buf[self.idx] - self.p_mean) / self.p_std)[None, ...]
        st = np.asarray(surf_tokens, np.float32)
        if self.ablate_surface:
            st = np.zeros_like(st)                 # surface stream ablation
        xs = ((st - self.s_mean) / self.s_std)[None, ...]
        # Clip normalized inputs to ±clip σ. A near-constant training channel
        # (outer-radius confidence, std 0.0016) can hit hundreds of σ and saturate
        # the action head: with the truck occluding the map edge, one token at
        # 639σ gave zero cut for 240 s. Clipped, the same terrain yields 4.08 m³.
        if self.input_clip > 0:
            xp = np.clip(xp, -self.input_clip, self.input_clip)
            xs = np.clip(xs, -self.input_clip, self.input_clip)
        self.last_max_z = float(max(np.abs(xp).max(), np.abs(xs).max()))
        t0 = time.perf_counter()
        a, d = self.model.forward(xp, xs, None)
        self.latency_ms.append((time.perf_counter() - t0) * 1000.0)
        if len(self.latency_ms) > 500:
            del self.latency_ms[:-500]

        if self.n_bins > 1:
            # Policy uncertainty: normalized (0..1) entropy of the current bin
            # distribution. It tends to rise out of distribution, so it can signal
            # a handoff to the planner.
            lg = np.asarray(a)[0, 0]                          # (n_act, n_bins)
            lg = lg - lg.max(-1, keepdims=True)
            pr = np.exp(lg); pr /= pr.sum(-1, keepdims=True)
            ent = -(pr * np.log(pr + 1e-12)).sum(-1) / math.log(self.n_bins)
            self.last_entropy = float(ent.mean())
            # Discrete head: take the argmax bin. Averaging would collapse back
            # to a meaningless in-between value.
            a = self.centers[np.asarray(a).argmax(-1)]

        # Temporal ensemble: age-weighted mean of predictions for the current step.
        # age=0 is the newest; age=k was predicted k steps ago for "now".
        self._ens.append(np.asarray(a[0], float))
        acc = np.zeros(self.model.spec.n_act)
        wsum = 0.0
        for age, pred in enumerate(reversed(self._ens)):
            if age >= len(pred):
                continue
            w = math.exp(-self.ens_decay * age)
            acc += w * pred[age]
            wsum += w
        action = acc / max(wsum, 1e-9)
        return np.clip(action, -1.0, 1.0), float(d[0]) * self.dr_scale

    def reset(self) -> None:
        self.buf = None
        self._ens.clear()

    # --------------------------------------------------------------- stats
    def latency(self) -> dict:
        if not self.latency_ms:
            return {"mean": None, "p99": None, "n": 0}
        a = np.asarray(self.latency_ms)
        return {"mean": float(a.mean()), "p99": float(np.percentile(a, 99)), "n": int(a.size)}

    @classmethod
    def load(cls, path: str) -> "PolicyRunner":
        model, meta = SurfacePolicy.load(path)
        return cls(model, meta)
