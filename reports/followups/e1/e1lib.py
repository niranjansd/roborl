"""Shared pieces of the E1 offline analysis (CPU only).

fast_velocity() is vla.model.Expert.velocity rewritten for the CPU when n inputs share one prefix (several noises or
noise levels for the same frame): the frozen language model's keys/values over the prefix are used once per frame
instead of being repeated n times and per query head (grouped-query attention without repeat_interleave); the
attention softmax runs jointly over [prefix keys, own suffix keys], as in the original. Numerically it matches
Expert.velocity to fp32 rounding (check_equivalence below; run by analyze.py before every checkpoint).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

BASE = "/home/lebeast/code/learnrl/roborl_base"  # frozen, unmodified code snapshot
if BASE not in sys.path:
    sys.path.insert(0, BASE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vla.model import Expert, ExpertCfg, rope_fn  # noqa: E402

DATA = Path.home() / "data/learnrl/reports/followups/e1"
CKPTS = Path.home() / "data/learnrl/vla_ckpt"


def load_expert(ckpt_dir: Path) -> Expert:
    import json

    cfg = json.loads((ckpt_dir / "config.json").read_text())
    if cfg["expert"].get("type", "adaln") != "adaln":  # the code below reads model.py Expert internals
        raise SystemExit(f"{ckpt_dir}: a {cfg['expert']['type']} expert; this code reads adaLN experts only")
    e = Expert(ExpertCfg(**cfg["expert"]))
    e.load_state_dict(torch.load(ckpt_dir / "expert.pt", map_location="cpu"))
    return e.eval()


def _layer(L, x, cond, rope, kp, vp, pre_bias, Bf, n):
    """One expert layer. x [N=Bf*n, T, w]; kp/vp [Bf, kv, Lp, hd] shared by the n rows of a frame;
    pre_bias [Bf, 1, 1, Lp] (0 or -inf for padded prefix tokens)."""
    c = L.c
    N, T, _ = x.shape
    kv, rep, hd = c.kv, c.heads // c.kv, c.hd
    Lp = kp.shape[2]
    h, g = L.n1(x, cond)
    q = rope(L.q(h).view(N, T, c.heads, hd).transpose(1, 2))  # [N, heads, T, hd]; head j uses kv head j // rep
    k = rope(L.k(h).view(N, T, kv, hd).transpose(1, 2))       # [N, kv, T, hd]
    v = L.v(h).view(N, T, kv, hd).transpose(1, 2)
    # layout [Bf, kv, n, rep*T, hd]: the n rows of a frame and the rep query heads of a kv head share one matmul
    qg = q.reshape(Bf, n, kv, rep * T, hd).transpose(1, 2)
    kg = k.reshape(Bf, n, kv, T, hd).transpose(1, 2)
    vg = v.reshape(Bf, n, kv, T, hd).transpose(1, 2)
    scale = 1.0 / math.sqrt(hd)
    s_pre = (qg.reshape(Bf, kv, n * rep * T, hd) @ kp.transpose(-1, -2)) * scale + pre_bias  # [Bf, kv, n*rep*T, Lp]
    s_pre = s_pre.view(Bf, kv, n, rep * T, Lp)
    s_suf = (qg @ kg.transpose(-1, -2)) * scale  # [Bf, kv, n, rep*T, T]
    m = torch.maximum(s_pre.amax(-1, keepdim=True), s_suf.amax(-1, keepdim=True))
    p_pre, p_suf = (s_pre - m).exp_(), (s_suf - m).exp_()
    z = p_pre.sum(-1, keepdim=True) + p_suf.sum(-1, keepdim=True)
    o = (p_pre.view(Bf, kv, n * rep * T, Lp) @ vp).view(Bf, kv, n, rep * T, hd) + p_suf @ vg
    o = (o / z).transpose(1, 2).reshape(N, kv, rep, T, hd).reshape(N, c.heads, T, hd)
    x = x + L.o(o.transpose(1, 2).flatten(2)) * g
    h, g = L.n2(x, cond)
    return x + L.down(F.gelu(L.gate(h), approximate="tanh") * L.up(h)) * g


@torch.no_grad()
def fast_velocity(e: Expert, x_t, t, s, kvs, pmask, lengths):
    """x_t [Bf, n, H, 14] normalised noisy actions, t [Bf, n], s [Bf, 30] normalised state, kvs per-layer prefix
    (K, V) [Bf, kv, Lp, hd], pmask [Bf, Lp], lengths [Bf] -> velocity [Bf, n, H, 14]."""
    Bf, n, H, A = x_t.shape
    N, T = Bf * n, 1 + H
    x = torch.cat([e.state_in(s).repeat_interleave(n, 0)[:, None], e.act_in(x_t.reshape(N, H, A))], 1)
    cond = e.time_embedding(t.reshape(N)).to(x.dtype)
    rope = rope_fn(lengths.repeat_interleave(n, 0)[:, None] + torch.arange(T), e.c.hd, e.c.rope_theta)
    pre_bias = torch.zeros(Bf, 1, 1, pmask.shape[1]).masked_fill_(~pmask[:, None, None], float("-inf"))
    for layer, (kp, vp) in zip(e.layers, kvs):
        x = _layer(layer, x, cond, rope, kp.float(), vp.float(), pre_bias, Bf, n)
    return e.act_out(e.norm(x, cond)[0])[:, 1:].reshape(Bf, n, H, A)


@torch.no_grad()
def check_equivalence(e: Expert, kvs, pmask, lengths, n=3, seed=0) -> float:
    """Max abs difference between fast_velocity and Expert.velocity on random inputs (should be ~1e-5)."""
    g = torch.Generator().manual_seed(seed)
    Bf = pmask.shape[0]
    x = torch.randn(Bf, n, 30, 14, generator=g)
    t = torch.rand(Bf, n, generator=g)
    s = torch.randn(Bf, 30, generator=g)
    fast = fast_velocity(e, x, t, s, kvs, pmask, lengths)
    rk = [(k.float().repeat_interleave(n, 0), v.float().repeat_interleave(n, 0)) for k, v in kvs]
    ref = e.velocity(x.reshape(Bf * n, 30, 14), t.reshape(-1), s.repeat_interleave(n, 0), rk,
                     pmask.repeat_interleave(n, 0), lengths.repeat_interleave(n, 0))
    return float((fast.reshape(ref.shape) - ref).abs().max()), float(ref.abs().max())
