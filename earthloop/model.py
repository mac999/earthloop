"""NumPy transformer: a behavior-cloning policy aimed at surface conformance.

In one line, the problem this model solves:

    "Emit joystick CAN signals that most reduce the gap between the current ground
     surface from SLAM and the plan surface."

So there are two input streams:

    1) Proprioceptive stream (B, Tp, Cp)
       time series of the machine's own state: joint angles, rates, hydraulics, bucket tip
    2) Surface residual stream (B, Ns, Ds)
       LiDAR SLAM ground minus plan. Each token is the cut profile along one bearing
       (n_r residuals + n_r confidences)

Both streams are concatenated as tokens into one encoder, so attention can directly
relate "my current pose" to "how much is left on which bearing".

There are also two outputs:

    action head   -> 4 joystick channels (label: CAN commands from the human operator)
    residual head -> plan residual reduction over the next H seconds (auxiliary task)

The loss is **residual-reduction-weighted behavior cloning**:

    L = Σ_i w_i · Huber(a_pred_i, a_label_i) / N  +  λ · MSE(Δr_pred, Δr_true)
    w_i = clip(exp(β · Â_i), w_min, w_max),  Â_i = normalized residual reduction

Actions taken at moments that cut the residual most are weighted most, so the policy
leans toward "the control that converges to the plan fastest" rather than plain
imitation. Forward, backward and Adam are implemented directly; no DL framework needed.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np


# ───────────────────────────────────────────────────────────── basic ops
def sinusoidal_pe(t_max: int, d_model: int) -> np.ndarray:
    pos = np.arange(t_max)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000.0, (2 * (i // 2)) / d_model)
    pe = np.zeros((t_max, d_model))
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def layernorm_forward(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    return g * xhat + b, (xhat, inv, g)


def layernorm_backward(dy, cache):
    xhat, inv, g = cache
    dg = np.sum(dy * xhat, axis=tuple(range(dy.ndim - 1)))
    db = np.sum(dy, axis=tuple(range(dy.ndim - 1)))
    dxhat = dy * g
    dx = inv * (dxhat - dxhat.mean(-1, keepdims=True)
                - xhat * (dxhat * xhat).mean(-1, keepdims=True))
    return dx, dg, db


def _split(x: np.ndarray, heads: int) -> np.ndarray:
    B, T, D = x.shape
    return x.reshape(B, T, heads, D // heads).transpose(0, 2, 1, 3)


def _merge(x: np.ndarray) -> np.ndarray:
    B, H, T, dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * dh)


# ────────────────────────────────────────────────────── encoder stack (shared)
class EncoderStack:
    """Post-LN transformer encoder. Works with any number of tokens."""

    def _init_layers(self, rng, d, heads, ff, n_layers) -> dict:
        self.d_model, self.n_heads, self.d_ff, self.n_layers = d, heads, ff, n_layers
        assert d % heads == 0, "d_model must be divisible by n_heads"
        self.dh = d // heads

        def xav(a, b):
            return rng.normal(0, math.sqrt(2.0 / (a + b)), size=(a, b))

        p: dict[str, np.ndarray] = {}
        for l in range(n_layers):
            p[f"l{l}.wq"] = xav(d, d); p[f"l{l}.wk"] = xav(d, d)
            p[f"l{l}.wv"] = xav(d, d); p[f"l{l}.wo"] = xav(d, d)
            p[f"l{l}.n1g"] = np.ones(d); p[f"l{l}.n1b"] = np.zeros(d)
            p[f"l{l}.f1w"] = xav(d, ff); p[f"l{l}.f1b"] = np.zeros(ff)
            p[f"l{l}.f2w"] = xav(ff, d); p[f"l{l}.f2b"] = np.zeros(d)
            p[f"l{l}.n2g"] = np.ones(d); p[f"l{l}.n2b"] = np.zeros(d)
        self._xav = xav
        return p

    def encode(self, h: np.ndarray, cache: dict | None) -> np.ndarray:
        p = self.params
        if cache is not None:
            cache["layers"] = []
        for l in range(self.n_layers):
            lc: dict = {"h_in": h}
            q = h @ p[f"l{l}.wq"]; k = h @ p[f"l{l}.wk"]; v = h @ p[f"l{l}.wv"]
            qh, kh, vh = _split(q, self.n_heads), _split(k, self.n_heads), _split(v, self.n_heads)
            scores = qh @ kh.transpose(0, 1, 3, 2) / math.sqrt(self.dh)
            att = softmax(scores, -1)
            ctx = att @ vh
            merged = _merge(ctx)
            res1 = h + merged @ p[f"l{l}.wo"]
            n1, c1 = layernorm_forward(res1, p[f"l{l}.n1g"], p[f"l{l}.n1b"])
            f1 = n1 @ p[f"l{l}.f1w"] + p[f"l{l}.f1b"]
            a1 = np.maximum(f1, 0.0)
            res2 = n1 + a1 @ p[f"l{l}.f2w"] + p[f"l{l}.f2b"]
            n2, c2 = layernorm_forward(res2, p[f"l{l}.n2g"], p[f"l{l}.n2b"])
            h = n2
            if cache is not None:
                lc.update(qh=qh, kh=kh, vh=vh, att=att, ctx=ctx, merged=merged,
                          c1=c1, n1=n1, f1=f1, a1=a1, c2=c2)
                cache["layers"].append(lc)
        return h

    def encode_backward(self, dh: np.ndarray, cache: dict, g: dict) -> np.ndarray:
        p = self.params
        for l in reversed(range(self.n_layers)):
            lc = cache["layers"][l]
            dres2, g[f"l{l}.n2g"], g[f"l{l}.n2b"] = layernorm_backward(dh, lc["c2"])
            df2 = dres2
            g[f"l{l}.f2w"] = np.einsum("btf,btd->fd", lc["a1"], df2)
            g[f"l{l}.f2b"] = df2.sum((0, 1))
            df1 = (df2 @ p[f"l{l}.f2w"].T) * (lc["f1"] > 0)
            g[f"l{l}.f1w"] = np.einsum("btd,btf->df", lc["n1"], df1)
            g[f"l{l}.f1b"] = df1.sum((0, 1))
            dn1 = dres2 + df1 @ p[f"l{l}.f1w"].T

            dres1, g[f"l{l}.n1g"], g[f"l{l}.n1b"] = layernorm_backward(dn1, lc["c1"])
            dattn = dres1
            g[f"l{l}.wo"] = np.einsum("btd,bte->de", lc["merged"], dattn)
            dctx = _split(dattn @ p[f"l{l}.wo"].T, self.n_heads)

            datt = dctx @ lc["vh"].transpose(0, 1, 3, 2)
            dvh = lc["att"].transpose(0, 1, 3, 2) @ dctx
            a = lc["att"]
            dscores = a * (datt - np.sum(datt * a, axis=-1, keepdims=True))
            scale = 1.0 / math.sqrt(self.dh)
            dqh = (dscores @ lc["kh"]) * scale
            dkh = (dscores.transpose(0, 1, 3, 2) @ lc["qh"]) * scale

            dq, dk, dv = _merge(dqh), _merge(dkh), _merge(dvh)
            hin = lc["h_in"]
            g[f"l{l}.wq"] = np.einsum("btd,bte->de", hin, dq)
            g[f"l{l}.wk"] = np.einsum("btd,bte->de", hin, dk)
            g[f"l{l}.wv"] = np.einsum("btd,bte->de", hin, dv)
            dh = dres1 + dq @ p[f"l{l}.wq"].T + dk @ p[f"l{l}.wk"].T + dv @ p[f"l{l}.wv"].T
        return dh

    # ------------------------------------------------------------- save/load
    def n_params(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def save(self, path: str, extra: dict | None = None) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(path, **self.params)
        meta = {"arch": type(self).__name__, "spec": self.spec.to_dict(),
                "saved_at": time.time()}
        meta.update(extra or {})
        with open(path.replace(".npz", ".meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        return path


# ══════════════════════════════════════════════ surface conformance policy (main model)
@dataclass
class SurfaceSpec:
    n_obs: int                 # number of proprioceptive channels
    n_act: int                 # number of action channels (4 joystick axes)
    seq_len: int               # number of proprioceptive tokens Tp
    n_surf_tokens: int         # number of bearing tokens Ns
    surf_dim: int              # token dim Ds = 2 * n_radial
    chunk: int = 1             # action steps predicted at once (action chunking)
    n_bins: int = 1            # >1 discretizes actions and solves as classification
    surf_feat: int = 8         # per-bearing dims fed to the action head (not averaged)
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class SurfacePolicy(EncoderStack):
    """Two-stream encoder + action head + residual-reduction head."""

    def __init__(self, spec: SurfaceSpec, seed: int = 0):
        self.spec = spec
        rng = np.random.default_rng(seed)
        p = self._init_layers(rng, spec.d_model, spec.n_heads, spec.d_ff, spec.n_layers)
        d = spec.d_model
        xav = self._xav
        p.update({
            "inp_w": xav(spec.n_obs, d), "inp_b": np.zeros(d),
            "ins_w": xav(spec.surf_dim, d), "ins_b": np.zeros(d),
            "type_p": np.zeros(d), "type_s": np.zeros(d),
            # The action head sees the global pool plus **per-bearing surface features**.
            # Averaging surface tokens loses "which bearing still has soil", so each
            # bearing is reduced to a small vector and **concatenated**.
            "surf_proj": xav(d, spec.surf_feat),
            "act_w": xav(d + spec.n_surf_tokens * spec.surf_feat,
                         spec.n_act * spec.chunk * max(1, spec.n_bins)),
            "act_b": np.zeros(spec.n_act * spec.chunk * max(1, spec.n_bins)),
            "dres_w": xav(d, 1), "dres_b": np.zeros(1),
        })
        self.params = p
        self.pe_t = sinusoidal_pe(max(spec.seq_len, 1), d)
        self.pe_s = sinusoidal_pe(max(spec.n_surf_tokens, 1), d)

    # --------------------------------------------------------------- forward
    def forward(self, xp: np.ndarray, xs: np.ndarray, cache: dict | None = None):
        """xp (B,Tp,Cp), xs (B,Ns,Ds) -> (action, dres)

        With ``n_bins > 1`` the action output is (B, K, n_act, n_bins) logits. The teacher
        is a state machine with sharp phase switches, so one observation can have several
        correct answers. Regression learns their mean (a meaningless value) and saturates
        in closed loop; classification keeps each mode alive.
        """
        p, s = self.params, self.spec
        B, Tp, _ = xp.shape
        Ns = xs.shape[1]

        hp = xp @ p["inp_w"] + p["inp_b"] + self.pe_t[:Tp][None] + p["type_p"]
        hs = xs @ p["ins_w"] + p["ins_b"] + self.pe_s[:Ns][None] + p["type_s"]
        h = np.concatenate([hp, hs], axis=1)

        if cache is not None:
            cache.update(xp=xp, xs=xs, Tp=Tp, Ns=Ns)
        h = self.encode(h, cache)

        pool_all = h.mean(axis=1)                 # action uses the full context
        pool_surf = h[:, Tp:, :].mean(axis=1)     # residual reduction uses surface tokens
        hs_out = h[:, Tp:, :]
        sfeat = (hs_out @ p["surf_proj"]).reshape(B, -1)   # (B, Ns*surf_feat)
        head_in = np.concatenate([pool_all, sfeat], axis=1)
        raw = head_in @ p["act_w"] + p["act_b"]
        if s.n_bins > 1:
            act = raw.reshape(B, s.chunk, s.n_act, s.n_bins)   # logits
        else:
            act = raw.reshape(B, s.chunk, s.n_act)
        dres = (pool_surf @ p["dres_w"] + p["dres_b"])[:, 0]
        if cache is not None:
            cache.update(pool_all=pool_all, pool_surf=pool_surf,
                         head_in=head_in, hs_out=hs_out, h_out=h)
        return act, dres

    # --------------------------------------------------------------- backward
    def backward(self, dact: np.ndarray, ddres: np.ndarray, cache: dict) -> dict:
        p, s = self.params, self.spec
        Tp, Ns = cache["Tp"], cache["Ns"]
        Ntot = Tp + Ns
        g: dict[str, np.ndarray] = {}

        da = np.asarray(dact).reshape(dact.shape[0], -1)
        g["act_w"] = cache["head_in"].T @ da
        g["act_b"] = da.sum(0)
        dhead = da @ p["act_w"].T
        D = self.spec.d_model
        dpool_all = dhead[:, :D]
        dsfeat = dhead[:, D:].reshape(dact.shape[0], Ns, self.spec.surf_feat)
        g["surf_proj"] = np.einsum("bnd,bnf->df", cache["hs_out"], dsfeat)
        dhs_act = dsfeat @ p["surf_proj"].T                # (B, Ns, d)

        dd = ddres[:, None]
        g["dres_w"] = cache["pool_surf"].T @ dd
        g["dres_b"] = dd.sum(0)
        dpool_surf = dd @ p["dres_w"].T

        dh = np.repeat(dpool_all[:, None, :], Ntot, axis=1) / Ntot
        dh[:, Tp:, :] += np.repeat(dpool_surf[:, None, :], Ns, axis=1) / Ns
        dh[:, Tp:, :] += dhs_act

        dh = self.encode_backward(dh, cache, g)

        dhp, dhs = dh[:, :Tp, :], dh[:, Tp:, :]
        g["inp_w"] = np.einsum("btc,btd->cd", cache["xp"], dhp)
        g["inp_b"] = dhp.sum((0, 1))
        g["type_p"] = dhp.sum((0, 1))
        g["ins_w"] = np.einsum("bnc,bnd->cd", cache["xs"], dhs)
        g["ins_b"] = dhs.sum((0, 1))
        g["type_s"] = dhs.sum((0, 1))
        return g

    # ----------------------------------------------------------------- load
    @classmethod
    def load(cls, path: str) -> tuple["SurfacePolicy", dict]:
        with open(path.replace(".npz", ".meta.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        model = cls(SurfaceSpec(**meta["spec"]))
        data = np.load(path)
        model.params = {k: data[k] for k in data.files}
        return model, meta


# ═══════════════════════════════════════ single-stream policy (comparison/compatibility)
@dataclass
class ModelSpec:
    n_obs: int
    n_act: int
    seq_len: int
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class TransformerBC(EncoderStack):
    """Baseline model that sees only proprioceptive signals, with no surface input."""

    def __init__(self, spec: ModelSpec, seed: int = 0):
        self.spec = spec
        rng = np.random.default_rng(seed)
        p = self._init_layers(rng, spec.d_model, spec.n_heads, spec.d_ff, spec.n_layers)
        d = spec.d_model
        p.update({"in_w": self._xav(spec.n_obs, d), "in_b": np.zeros(d),
                  "out_w": self._xav(d, spec.n_act), "out_b": np.zeros(spec.n_act)})
        self.params = p
        self.pe = sinusoidal_pe(max(spec.seq_len, 1), d)

    def forward(self, x: np.ndarray, cache: dict | None = None) -> np.ndarray:
        p = self.params
        B, T, _ = x.shape
        h = x @ p["in_w"] + p["in_b"] + self.pe[:T][None]
        if cache is not None:
            cache.update(x=x, T=T)
        h = self.encode(h, cache)
        pooled = h.mean(axis=1)
        if cache is not None:
            cache["pooled"] = pooled
        return pooled @ p["out_w"] + p["out_b"]

    def backward(self, dy: np.ndarray, cache: dict) -> dict:
        p = self.params
        T = cache["T"]
        g: dict[str, np.ndarray] = {}
        g["out_w"] = cache["pooled"].T @ dy
        g["out_b"] = dy.sum(0)
        dh = np.repeat((dy @ p["out_w"].T)[:, None, :], T, axis=1) / T
        dh = self.encode_backward(dh, cache, g)
        g["in_w"] = np.einsum("btc,btd->cd", cache["x"], dh)
        g["in_b"] = dh.sum((0, 1))
        return g

    @classmethod
    def load(cls, path: str) -> tuple["TransformerBC", dict]:
        with open(path.replace(".npz", ".meta.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        model = cls(ModelSpec(**meta["spec"]))
        data = np.load(path)
        model.params = {k: data[k] for k in data.files}
        return model, meta


# ───────────────────────────────────────────────────────── loss / optimization
def bin_centers(n: int) -> np.ndarray:
    return np.linspace(-1.0, 1.0, n)


def to_bins(y: np.ndarray, n: int) -> np.ndarray:
    """Continuous action -> nearest bin index."""
    c = bin_centers(n)
    return np.abs(np.asarray(y)[..., None] - c).argmin(-1).astype(np.int64)


def cross_entropy(logits: np.ndarray, targets: np.ndarray, weights=None):
    """Sample-weighted cross-entropy. logits (..., n_bins), targets are integer indices."""
    nb = logits.shape[-1]
    flat = logits.reshape(-1, nb)
    tgt = np.asarray(targets).reshape(-1)
    m = flat.max(-1, keepdims=True)
    e = np.exp(flat - m)
    sm = e / e.sum(-1, keepdims=True)
    n = len(tgt)
    ll = -np.log(np.clip(sm[np.arange(n), tgt], 1e-12, None))
    g = sm.copy()
    g[np.arange(n), tgt] -= 1.0
    if weights is not None:
        w = np.asarray(weights, float)
        rep = n // len(w)
        wf = np.repeat(w, rep)[:n]
        ll = ll * wf
        g = g * wf[:, None]
    return float(ll.mean()), (g / n).reshape(logits.shape)


def huber(pred, target, delta=0.5, weights=None):
    """Per-sample weighted Huber. weights is (B,), larger where the residual dropped most."""
    d = pred - target
    a = np.abs(d)
    quad = np.minimum(a, delta)
    lin = a - quad
    per = 0.5 * quad ** 2 + delta * lin                      # (B, J)
    gper = np.where(a <= delta, d, delta * np.sign(d))
    if weights is None:
        n = d.size
        return float(per.mean()), gper / n
    w = np.asarray(weights, float).reshape((-1,) + (1,) * (d.ndim - 1))
    n = d.size
    return float((per * w).sum() / n), (gper * w) / n


def mse(pred, target):
    d = np.asarray(pred, float) - np.asarray(target, float)
    return float(np.mean(d ** 2)), 2.0 * d / d.size


def advantage_weights(dres: np.ndarray, beta: float = 1.0,
                      lo: float = 0.25, hi: float = 3.0) -> np.ndarray:
    """Normalized residual reduction -> sample weights.

    Actions that reduced the plan residual most are learned most strongly.
    (advantage-weighted behavior cloning)
    """
    a = np.asarray(dres, float)
    sd = a.std()
    z = (a - a.mean()) / (sd if sd > 1e-9 else 1.0)
    return np.clip(np.exp(beta * z), lo, hi)


class Adam:
    def __init__(self, params: dict, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, weight_decay
        self.m = {k: np.zeros_like(v, dtype=float) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=float) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, clip: float | None = None) -> None:
        self.t += 1
        if clip:
            total = math.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
            if total > clip:
                scale = clip / (total + 1e-12)
                grads = {k: g * scale for k, g in grads.items()}
        for k, gp in grads.items():
            if self.wd and params[k].ndim > 1:
                gp = gp + self.wd * params[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * gp
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * gp ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)
