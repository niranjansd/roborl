"""E1.1 / E1.2 probe: how a frozen action generator divides its noise space among the possible elementary actions,
and whether the rare ones can still be reached. Generator only: no simulator, no RL. GPU on Anyscale (job.sh);
--device cpu with tiny settings for local checks.

    python -I roadmap/vocab/probe.py --mode sample --bundle frames48.npz --ckpts <dir> --gens nano_12M_cos/ckpt_002000k \
        --out <dir> [--device cuda] [--dtype bf16]
    python -I roadmap/vocab/probe.py --mode invert ... [--iters 30 --budgets 0.5,inf --batch 256 --frames ...]
    python -I roadmap/vocab/probe.py --mode bench ...           # throughput and memory, writes bench.json

The generator. The nano VLA's action expert maps a starting noise z (a 30 x 14 Gaussian, 420 numbers) to an action
chunk by 10 Euler steps of its learned flow, conditioned on the robot state and the frozen VLM's prefix. In
representation-learning terms, z is the latent and the expert is a conditional decoder: the share of the Gaussian
noise space that decodes to an action is that action's probability.

--mode sample (E1.1, one-step action diversity). Per frame, n noises (default 1,024) at two scales: sigma 1 (z ~ N(0, I),
the generator's own distribution: RMS(z) ~ 1) and sigma 0.5 (z ~ N(0, 0.25 I): the region DSRL's actor steers in,
whose noise has RMS <= 0.5). Saves the raw first action (14 dims) and both arms' step-8 positions of every sample; the
binning into the reference grid (grid.py) happens in the analysis. The same noises (seed 0) for every generator.

--mode invert (E1.2, optimized action coverage). Per frame, arm and reference target (grid.targets(): 26 directions x 2
speeds + hold, and 6 negative controls beyond the demo range), at two noise budgets: RMS(z) <= 0.5 (what DSRL's actor
can use) and unconstrained ("is the action absent, or only improbable?"). First the frame's own E1.1 noises are
decoded (the same seed-0 draws: sigma 1 for the unconstrained budget, 0.5 x the sigma-0.5 draws, kept inside the
ball, for RMS 0.5): a target one of them already lands on is reached with no search. For every other target, search
z* = argmin_z |G(s, z)_1,arm - a*|^2 / max(|a*|, 1 mm)^2 by Adam (lr 0.05, --iters steps) through the differentiable
sampler, starting from the candidate noise whose move is nearest the target and projecting z back inside the budget
after every step. The other arm, the rotations and the grippers are free. A search stops when its move lands in the
target's bin. Every kept noise is re-checked in plain fp32; only confirmed landings count. Saved per (frame, budget,
arm, target): confirmed hit, step of the hit (0 = found by sampling), RMS(z) at the hit, how many of the candidate
noises already landed there (sampled), best loss, the move reached (mm) and the warm start's move.
Attention runs through PyTorch's fused kernel (checked against e1lib's explicit softmax to ~1e-6).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid  # noqa: E402
from vla.model import Expert, ExpertCfg, rope_fn  # noqa: E402

STEPS = 10
LR = 0.05
SIGMAS = (1.0, 0.5)


# ---------------------------------------------------------------- model (e1lib.fast_velocity, device-agnostic, grads)
def load_expert(d: Path, device) -> Expert:
    cfg = json.loads((d / "config.json").read_text())
    if cfg["expert"].get("type", "adaln") != "adaln":  # the code below reads model.py Expert internals
        raise SystemExit(f"{d}: a {cfg['expert']['type']} expert; this code reads adaLN experts only")
    ex = {k: v for k, v in cfg["expert"].items() if k in ExpertCfg.__dataclass_fields__}
    e = Expert(ExpertCfg(**ex))
    e.load_state_dict(torch.load(d / "expert.pt", map_location="cpu"))
    for p in e.parameters():
        p.requires_grad_(False)
    return e.eval().to(device)


def _layer(L, x, cond, rope, kp, vp, pre_bias, Bf, n):
    """One expert layer with the frame's prefix K/V shared by its n rows (e1lib._layer)."""
    c = L.c
    N, T, _ = x.shape
    kv, rep, hd = c.kv, c.heads // c.kv, c.hd
    Lp = kp.shape[2]
    h, g = L.n1(x, cond)
    q = rope(L.q(h).view(N, T, c.heads, hd).transpose(1, 2))
    k = rope(L.k(h).view(N, T, kv, hd).transpose(1, 2))
    v = L.v(h).view(N, T, kv, hd).transpose(1, 2)
    qg = q.reshape(Bf, n, kv, rep * T, hd).transpose(1, 2)
    kg = k.reshape(Bf, n, kv, T, hd).transpose(1, 2)
    vg = v.reshape(Bf, n, kv, T, hd).transpose(1, 2)
    scale = 1.0 / math.sqrt(hd)
    s_pre = (qg.reshape(Bf, kv, n * rep * T, hd) @ kp.transpose(-1, -2).to(qg.dtype)) * scale + pre_bias
    s_pre = s_pre.view(Bf, kv, n, rep * T, Lp)
    s_suf = (qg @ kg.transpose(-1, -2)) * scale
    m = torch.maximum(s_pre.amax(-1, keepdim=True), s_suf.amax(-1, keepdim=True))
    p_pre, p_suf = (s_pre - m).exp(), (s_suf - m).exp()
    z = p_pre.sum(-1, keepdim=True) + p_suf.sum(-1, keepdim=True)
    o = (p_pre.view(Bf, kv, n * rep * T, Lp) @ vp.to(p_pre.dtype)).view(Bf, kv, n, rep * T, hd) + p_suf @ vg
    o = (o / z).transpose(1, 2).reshape(N, kv, rep, T, hd).reshape(N, c.heads, T, hd)
    x = x + L.o(o.transpose(1, 2).flatten(2)) * g
    h, g = L.n2(x, cond)
    return x + L.down(F.gelu(L.gate(h), approximate="tanh") * L.up(h)) * g


def _layer_sdpa(L, x, cond, rope, kp, vp, mask, Bf, n):
    """The same layer with PyTorch's fused attention (scaled_dot_product_attention, grouped-query): the frame's prefix
    K/V are concatenated in front of each row's own keys, padded prefix tokens masked out. Far less memory than the
    explicit softmax above (no [rows x queries x prefix] score tensors kept for the backward pass)."""
    c = L.c
    N, T, _ = x.shape
    kv, hd = c.kv, c.hd
    h, g = L.n1(x, cond)
    q = rope(L.q(h).view(N, T, c.heads, hd).transpose(1, 2))
    k = rope(L.k(h).view(N, T, kv, hd).transpose(1, 2))
    v = L.v(h).view(N, T, kv, hd).transpose(1, 2)
    if mask is None:  # one frame per call (Bf = 1) and its prefix already cut to the valid tokens: no mask needed
        Lp = kp.shape[2]
        K = torch.cat([kp.expand(N, kv, Lp, hd).to(k.dtype), k], 2)
        V = torch.cat([vp.expand(N, kv, Lp, hd).to(v.dtype), v], 2)
    else:
        Lp = kp.shape[2]
        K = torch.cat([kp[:, None].expand(Bf, n, kv, Lp, hd).reshape(N, kv, Lp, hd).to(k.dtype), k], 2)
        V = torch.cat([vp[:, None].expand(Bf, n, kv, Lp, hd).reshape(N, kv, Lp, hd).to(v.dtype), v], 2)
    rep = c.heads // kv  # grouped-query attention: query head j uses kv head j // rep (explicit, so the fused
    K, V = K.repeat_interleave(rep, 1), V.repeat_interleave(rep, 1)  # kernels, not the math fallback, are used)
    o = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)  # [N, heads, T, hd]
    x = x + L.o(o.transpose(1, 2).flatten(2)) * g
    h, g = L.n2(x, cond)
    return x + L.down(F.gelu(L.gate(h), approximate="tanh") * L.up(h)) * g


ATTN = "sdpa"  # "manual" = e1lib's explicit softmax (the reference the sdpa path is checked against)


def velocity(e, x_t, t, s, kvs, pmask, lengths):
    Bf, n, H, A = x_t.shape
    N, T = Bf * n, 1 + H
    x = torch.cat([e.state_in(s).repeat_interleave(n, 0)[:, None], e.act_in(x_t.reshape(N, H, A))], 1)
    cond = e.time_embedding(t.reshape(N)).to(x.dtype)
    rope = rope_fn(lengths.repeat_interleave(n, 0)[:, None] + torch.arange(T, device=x.device), e.c.hd, e.c.rope_theta)
    if ATTN == "sdpa":
        if Bf == 1:  # right-padded prefix (lengths = valid tokens): cut the padding instead of masking it
            Lv = int(lengths[0])
            kvs = [(kp[:, :, :Lv], vp[:, :, :Lv]) for kp, vp in kvs]
            mask = None
        else:
            mask = torch.cat([pmask.repeat_interleave(n, 0), torch.ones(N, T, dtype=torch.bool, device=x.device)], 1)
            mask = mask[:, None, None, :]  # [N, 1, 1, Lp + T]: True = attend
        for layer, (kp, vp) in zip(e.layers, kvs):
            x = _layer_sdpa(layer, x, cond, rope, kp, vp, mask, Bf, n)
    else:
        pre_bias = torch.zeros(Bf, 1, 1, pmask.shape[1], device=x.device).masked_fill(~pmask[:, None, None],
                                                                                      float("-inf"))
        for layer, (kp, vp) in zip(e.layers, kvs):
            x = _layer(layer, x, cond, rope, kp, vp, pre_bias, Bf, n)
    return e.act_out(e.norm(x, cond)[0])[:, 1:].reshape(Bf, n, H, A)


def sample(e, z, s, kvs, pmask, lengths, ckpt=False):
    """10 Euler steps (t = 1 -> 0) from z [Bf, n, H, 14] -> normalised chunk."""
    x = z
    Bf, n = z.shape[:2]
    for i in range(STEPS):
        t = torch.full((Bf, n), 1 - i / STEPS, device=z.device)
        if ckpt:
            v = torch.utils.checkpoint.checkpoint(velocity, e, x, t, s, kvs, pmask, lengths, use_reentrant=False)
        else:
            v = velocity(e, x, t, s, kvs, pmask, lengths)
        x = x - v.float() / STEPS
    return x


class Frames:
    def __init__(self, path: Path, device):
        b = np.load(path)
        self.b, self.device = b, device
        self.n = len(b["idx"])

    def inputs(self, e, i):
        """Frame i -> (normalised state [1, 30], per-layer prefix (K, V) [1, kv, Lp, hd] fp32, pmask, lengths)."""
        b, dev = self.b, self.device
        s = (torch.from_numpy(b["state"][i:i + 1]).float().to(dev) - e.state_mean) / e.state_std
        kv = torch.from_numpy(b["kv"][i].astype(np.float32)).to(dev)  # [layers, 2, kv, Lp, hd]
        kvs = [(kv[j, 0][None], kv[j, 1][None]) for j in range(kv.shape[0])]
        pm = torch.from_numpy(b["pmask"][i:i + 1]).to(dev)
        ln = torch.from_numpy(b["lengths"][i:i + 1]).to(dev)
        return s, kvs, pm, ln


def raw_first(e, x):
    """Normalised chunk [.., H, 14] -> raw first action [.., 14]."""
    return x[..., 0, :] * e.act_std[0] + e.act_mean[0]


def autocast(device, dtype):
    if dtype == "fp32":
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


# ---------------------------------------------------------------- E1.1
def run_sample(e, Fr, frames, n, dtype, batch, log):
    dev = next(e.parameters()).device
    g = torch.Generator().manual_seed(0)
    z0 = torch.randn(len(SIGMAS), n, 30, 14, generator=g)  # the same draws for every frame and generator
    first = np.zeros((Fr.n, len(SIGMAS), n, 14), np.float32)
    step8 = np.zeros((Fr.n, len(SIGMAS), n, 6), np.float32)
    done = np.zeros(Fr.n, bool)
    for i in frames:
        s, kvs, pm, ln = Fr.inputs(e, i)
        for si, sig in enumerate(SIGMAS):
            for a in range(0, n, batch):
                z = (sig * z0[si, a:a + batch]).to(dev)[None]
                with torch.no_grad(), autocast(dev, dtype):
                    x = sample(e, z, s, kvs, pm, ln)[0].float()
                raw = x * e.act_std + e.act_mean
                first[i, si, a:a + batch] = raw[:, 0].cpu().numpy()
                step8[i, si, a:a + batch] = raw[:, 7][:, [0, 1, 2, 6, 7, 8]].cpu().numpy()
        done[i] = True
        log(f"sample frame {i}")
    return dict(first=first.astype(np.float16), step8=step8, done=done, sigmas=np.array(SIGMAS), n=n)


# ---------------------------------------------------------------- E1.2
def problems(budgets, restarts):
    """Flattened problem list: (budget index, arm, target index, restart) and the target points/bins (mm)."""
    pts, bins = grid.targets("0.05s")
    P = [(bi, arm, ti, r) for bi in range(len(budgets)) for arm in range(2) for ti in range(len(pts))
         for r in range(restarts)]
    return np.array(P), pts, bins


def bin_torch(d_mm, h=grid.HORIZONS["0.05s"]):
    D = torch.as_tensor(grid.DIRS, dtype=torch.float32, device=d_mm.device)
    n = d_mm.norm(dim=-1)
    di = (d_mm @ D.T / n.clamp(min=1e-12)[..., None]).argmax(-1)
    b = torch.where(n < h["split"], di, di + grid.N_DIR)
    b = torch.where(n < h["hold"], torch.full_like(b, grid.HOLD_BIN), b)
    return torch.where(n >= h["max"], torch.full_like(b, grid.OVER_BIN), b)


def candidates(e, Fr, i, n, dtype, batch, budgets):
    """The E1.1 noises of frame i (seed 0, the same as --mode sample) as warm starts, per budget: sigma 1 draws for an
    unconstrained budget, 0.5 x the sigma-0.5 draws (scaled back onto the ball if their RMS exceeds it) otherwise.
    Returns per budget (z [n, 30, 14] cpu, both arms' first moves [n, 2, 3] mm)."""
    dev = next(e.parameters()).device
    z0 = torch.randn(len(SIGMAS), n, 30, 14, generator=torch.Generator().manual_seed(0))
    s, kvs, pm, ln = Fr.inputs(e, i)
    out = []
    for b in budgets:
        z = z0[0].clone() if not math.isfinite(b) else SIGMAS[1] * z0[1]
        if math.isfinite(b):
            r = z.pow(2).mean((1, 2), keepdim=True).sqrt()
            z = z * torch.clamp(b / r, max=1.0)
        moves = []
        for a in range(0, n, batch):
            with torch.no_grad(), autocast(dev, dtype):
                x = sample(e, z[a:a + batch].to(dev)[None], s, kvs, pm, ln)[0].float()
            raw = raw_first(e, x)
            moves.append(1000 * torch.stack([raw[:, 0:3], raw[:, 6:9]], 1).cpu())
        out.append((z, torch.cat(moves)))
    return out


def run_invert(e, Fr, frames, budgets, iters, dtype, batch, log, prev=None, n_cand=1024):
    """E1.2 for the given frames. Problems: (budget, arm, target) for the 53 reference targets + 6 negative controls.
    A target counts as reached if one of the frame's own n_cand noises within the budget already lands in its bin
    (it_hit = 0, no search); otherwise Adam (lr 0.05, `iters` steps) starts from the candidate noise whose move is
    nearest the target (warm start) and keeps z inside the budget. All kept noises are re-checked in fp32."""
    dev = next(e.parameters()).device
    P, pts, bins = problems(budgets, 1)
    nP = len(P)
    shape = (Fr.n, nP)
    out = prev or dict(hit=np.zeros(shape, bool), it_hit=np.full(shape, -1, np.int16),
                       rms_hit=np.full(shape, np.nan, np.float32), best_loss=np.full(shape, np.nan, np.float32),
                       d_end=np.full(shape + (3,), np.nan, np.float32), d_start=np.full(shape + (3,), np.nan, np.float32),
                       rms_end=np.full(shape, np.nan, np.float32), sampled=np.zeros(shape, np.int16),
                       done=np.zeros(Fr.n, bool))
    tgt_all = torch.from_numpy(pts[P[:, 2]]).float()
    tbin_all = torch.from_numpy(bins[P[:, 2]])
    scale_all = tgt_all.norm(dim=-1).clamp(min=1.0)
    b1, b2, ae = 0.9, 0.999, 1e-8
    for i in frames:
        if out["done"][i]:
            continue
        t0 = time.time()
        cands = candidates(e, Fr, i, n_cand, dtype, batch, budgets)
        z_init = torch.zeros(nP, 30, 14)
        seen = np.zeros(nP, bool)
        for j, (bi, arm, ti, _) in enumerate(P):
            zc, mv = cands[bi]
            d = mv[:, arm]  # [n, 3]
            inb = torch.from_numpy(grid.assign(d.numpy()) == bins[ti])
            out["sampled"][i, j] = int(inb.sum())
            if inb.any():
                seen[j] = True
                z_init[j] = zc[int(torch.nonzero(inb)[0])]
            else:
                loss = (d - tgt_all[j]).pow(2).sum(-1) / scale_all[j] ** 2
                z_init[j] = zc[int(loss.argmin())]
        s, kvs, pm, ln = Fr.inputs(e, i)
        z_keep_all = z_init.clone()
        it_all = torch.where(torch.from_numpy(seen), 0, -1)
        best_all = torch.full((nP,), float("inf"))
        dstart_all = torch.full((nP, 3), float("nan"))
        todo = np.flatnonzero(~seen)
        for a in range(0, len(todo), batch):
            idx = torch.from_numpy(todo[a:a + batch])
            z = z_init[idx].clone().to(dev)
            T, TB, SC = tgt_all[idx].to(dev), tbin_all[idx].to(dev), scale_all[idx].to(dev)
            AR = torch.from_numpy(P[idx.numpy(), 1]).to(dev)
            BU = torch.tensor([budgets[b] for b in P[idx.numpy(), 0]], device=dev)
            lim = torch.where(torch.isfinite(BU), BU, torch.full_like(BU, 1e9))[:, None, None]
            m1, m2 = torch.zeros_like(z), torch.zeros_like(z)
            nb = len(idx)
            hit_it = torch.full((nb,), -1, dtype=torch.long, device=dev)
            z_keep = z.clone()
            best = torch.full((nb,), float("inf"), device=dev)
            d_start = torch.full((nb, 3), float("nan"), device=dev)
            active = torch.arange(nb, device=dev)
            for it in range(iters + 1):
                if not len(active):
                    break
                zz = z[active].clone().requires_grad_(it < iters)
                with autocast(dev, dtype), torch.set_grad_enabled(it < iters):
                    x = sample(e, zz[None], s, kvs, pm, ln, ckpt=True)[0]
                    raw = raw_first(e, x.float())
                    pos = torch.stack([raw[:, 0:3], raw[:, 6:9]], 1)
                    d = 1000 * pos[torch.arange(len(active), device=dev), AR[active]]
                    loss = (d - T[active]).pow(2).sum(-1) / SC[active].pow(2)
                with torch.no_grad():
                    if it == 0:
                        d_start[active] = d.detach()
                    lb = loss.detach()
                    better = lb < best[active]
                    best[active[better]] = lb[better]
                    z_keep[active[better]] = zz.detach()[better]
                    landed = bin_torch(d.detach()) == TB[active]
                    hit_it[active[landed]] = it
                    z_keep[active[landed]] = zz.detach()[landed]
                if it == iters:
                    break
                gr, = torch.autograd.grad(loss.sum(), zz)
                with torch.no_grad():
                    keep = ~landed
                    ak, gk = active[keep], gr[keep]
                    m1[ak] = b1 * m1[ak] + (1 - b1) * gk
                    m2[ak] = b2 * m2[ak] + (1 - b2) * gk * gk
                    mh, vh = m1[ak] / (1 - b1 ** (it + 1)), m2[ak] / (1 - b2 ** (it + 1))
                    z[ak] -= LR * mh / (vh.sqrt() + ae)
                    r = z[ak].pow(2).mean((1, 2), keepdim=True).sqrt()
                    z[ak] *= torch.clamp(lim[ak] / (r + 1e-12), max=1.0)
                    active = ak
            z_keep_all[idx] = z_keep.cpu()
            it_all[idx] = hit_it.cpu()
            best_all[idx] = best.cpu()
            dstart_all[idx] = d_start.cpu()
        # fp32 re-check (no TF32) of every kept noise, sampled or searched
        tf = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        dk = torch.zeros(nP, 3)
        for a in range(0, nP, batch):
            with torch.no_grad():
                xr = sample(e, z_keep_all[a:a + batch].to(dev)[None], s, kvs, pm, ln)[0]
            rr = raw_first(e, xr)
            pos = 1000 * torch.stack([rr[:, 0:3], rr[:, 6:9]], 1).cpu()
            dk[a:a + batch] = pos[torch.arange(pos.shape[0]), torch.from_numpy(P[a:a + batch, 1])]
        torch.backends.cuda.matmul.allow_tf32 = tf
        ok = (torch.from_numpy(grid.assign(dk.numpy())) == tbin_all) & (it_all >= 0)
        rk = z_keep_all.pow(2).mean((1, 2)).sqrt()
        out["hit"][i] = ok.numpy()
        out["it_hit"][i] = torch.where(ok, it_all, -1).numpy()
        out["rms_hit"][i] = torch.where(ok, rk, float("nan")).numpy()
        out["best_loss"][i] = torch.where(torch.from_numpy(seen), 0.0, best_all).numpy()
        out["d_end"][i] = dk.numpy()
        out["d_start"][i] = dstart_all.numpy()
        out["rms_end"][i] = rk.numpy()
        out["done"][i] = True
        h = out["hit"][i]
        log(f"invert frame {i}: {time.time() - t0:.0f}s, searched {len(todo)} of {nP}; reached " + ", ".join(
            f"budget {budgets[b]}: sampled {seen[(P[:, 0] == b) & (P[:, 2] < 53)].mean():.2f} -> "
            f"{h[(P[:, 0] == b) & (P[:, 2] < 53)].mean():.2f} (negatives {h[(P[:, 0] == b) & (P[:, 2] >= 53)].mean():.2f})"
            for b in range(len(budgets))))
    out.update(problems=P, target_pts=pts, target_bins=bins, budgets=np.array(budgets, dtype=np.float64),
               restarts=1, iters=iters, lr=LR, n_cand=n_cand)
    return out


# ---------------------------------------------------------------- bench
def run_bench(e, Fr, dtype_list, log):
    dev = next(e.parameters()).device
    s, kvs, pm, ln = Fr.inputs(e, 0)
    res = []
    for dtype in dtype_list:
        for n in (256, 512):
            torch.cuda.empty_cache() if dev.type == "cuda" else None
            z = torch.randn(1, n, 30, 14, device=dev)
            with torch.no_grad(), autocast(dev, dtype):
                sample(e, z, s, kvs, pm, ln)
            sync(dev)
            t0 = time.time()
            with torch.no_grad(), autocast(dev, dtype):
                for _ in range(3):
                    sample(e, z, s, kvs, pm, ln)
            sync(dev)
            r = dict(kind="sample", dtype=dtype, n=n, chunks_per_s=3 * n / (time.time() - t0))
            res.append(r)
            log(json.dumps(r))
        for n in (64, 128, 256):
            torch.cuda.empty_cache() if dev.type == "cuda" else None
            try:
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                z = torch.randn(1, n, 30, 14, device=dev, requires_grad=True)
                t0 = None
                for k in range(4):
                    if k == 1:
                        sync(dev)
                        t0 = time.time()
                    with autocast(dev, dtype):
                        x = sample(e, z, s, kvs, pm, ln, ckpt=True)
                        loss = x[..., 0, :3].float().pow(2).sum()
                    torch.autograd.grad(loss, z)
                sync(dev)
                mem = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")
                r = dict(kind="grad", dtype=dtype, n=n, chunk_grads_per_s=3 * n / (time.time() - t0), peak_gb=mem)
            except torch.OutOfMemoryError:
                r = dict(kind="grad", dtype=dtype, n=n, oom=True)
                torch.cuda.empty_cache()
            res.append(r)
            log(json.dumps(r))
    return res


def bench_agreement(e, Fr, log, frames=8, n=1024):
    """Does the bf16 forward bin moves like fp32? Same noises; share of samples whose first move (both arms, 0.05 s
    grid) and step-8 move (0.4 s grid) land in the same bin."""
    dev = next(e.parameters()).device
    z0 = torch.randn(1, n, 30, 14, generator=torch.Generator().manual_seed(0)).to(dev)
    agree1, agree8 = [], []
    for i in range(min(frames, Fr.n)):
        s, kvs, pm, ln = Fr.inputs(e, i)
        outs = {}
        tf = torch.backends.cuda.matmul.allow_tf32
        for name, dtype, tf32 in (("fp32", "fp32", False), ("tf32", "fp32", True), ("bf16", "bf16", tf)):
            torch.backends.cuda.matmul.allow_tf32 = tf32
            for a in range(0, n, 256):
                with torch.no_grad(), autocast(dev, dtype):
                    x = sample(e, z0[:, a:a + 256], s, kvs, pm, ln)[0].float()
                outs.setdefault(name, []).append((x * e.act_std + e.act_mean).cpu().numpy() * 1000)
        torch.backends.cuda.matmul.allow_tf32 = tf
        outs = {k: np.concatenate(v) for k, v in outs.items()}
        for (lo, hi) in grid.ARMS_POS:
            ref1, ref8 = grid.assign(outs["fp32"][:, 0, lo:hi]), grid.assign(outs["fp32"][:, 7, lo:hi], "0.4s")
            agree1.append([(grid.assign(outs[k][:, 0, lo:hi]) == ref1).mean() for k in ("tf32", "bf16")])
            agree8.append([(grid.assign(outs[k][:, 7, lo:hi], "0.4s") == ref8).mean() for k in ("tf32", "bf16")])
    a1, a8 = np.array(agree1), np.array(agree8)
    r = dict(kind="bins_vs_pure_fp32", frames=min(frames, Fr.n), n=n, tf32_0p05s=float(a1[:, 0].mean()),
             bf16_0p05s=float(a1[:, 1].mean()), tf32_0p4s=float(a8[:, 0].mean()), bf16_0p4s=float(a8[:, 1].mean()),
             worst_tf32_0p05s=float(a1[:, 0].min()))
    log(json.dumps(r))
    return r


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("sample", "invert", "bench"), required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--ckpts", required=True, help="dir holding <run>/<ckpt>/{config.json,expert.pt}")
    p.add_argument("--gens", required=True, help="comma-separated run/ckpt names")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="fp32", choices=("bf16", "fp32"), help="fp32 runs with TF32 matmuls")
    p.add_argument("--frames", default="", help="comma-separated frame indices into the bundle (default: all)")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--budgets", default="0.5,inf")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--max-min", type=float, default=0, help="stop starting new frames after this many minutes")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True  # bulk work; the E1.2 hit re-check turns it off
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Fr = Frames(Path(a.bundle), dev)
    frames = [int(x) for x in a.frames.split(",")] if a.frames else list(range(Fr.n))
    budgets = [float(x) for x in a.budgets.split(",")]
    T0 = time.time()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] [{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)

    for name in a.gens.split(","):
        e = load_expert(Path(a.ckpts) / name, dev)
        tagn = name.replace("/", "__")
        if a.mode == "bench":
            res = [bench_agreement(e, Fr, log)] + run_bench(e, Fr, ["fp32", "bf16"], log)
            (out / "bench.json").write_text(json.dumps(dict(generator=name, device=str(dev), results=res), indent=1))
            return
        dst = out / f"e1{'1' if a.mode == 'sample' else '2'}_{tagn}.npz"
        todo = list(frames)
        prev = None
        if dst.exists():
            old = dict(np.load(dst))
            prev = {k: old[k] for k in ("hit", "it_hit", "rms_hit", "best_loss", "d_end", "d_start", "rms_end", "sampled",
                                        "done") if k in old} if a.mode == "invert" else None
            todo = [i for i in frames if not old["done"][i]]
            if not todo:
                log(f"{name}: already done")
                continue
        for i in todo:
            if a.max_min and (time.time() - T0) / 60 > a.max_min:
                log(f"time box reached ({a.max_min} min); stopping before frame {i}")
                return
            if a.mode == "sample":
                if prev is None and dst.exists():
                    prev = dict(np.load(dst))
                r = run_sample(e, Fr, [i], a.n, a.dtype, a.batch, log)
                if prev is not None:
                    for k in ("first", "step8"):
                        r[k][prev["done"]] = prev[k][prev["done"]]
                    r["done"] |= prev["done"]
                prev = r
            else:
                r = run_invert(e, Fr, [i], budgets, a.iters, a.dtype, a.batch, log, prev, a.n)
                prev = {k: r[k] for k in ("hit", "it_hit", "rms_hit", "best_loss", "d_end", "d_start", "rms_end",
                                          "sampled", "done")}
            np.savez(dst.with_suffix(".part.npz"), generator=name, dtype=a.dtype, **r)
            dst.with_suffix(".part.npz").replace(dst)
        log(f"{name}: wrote {dst.name}")


if __name__ == "__main__":
    main()
