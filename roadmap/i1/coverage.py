"""I1 (c) demo-anchored coverage at the noise budget DSRL can reach (RMS <= 0.5). CPU only.

    ~/code/learnrl/.venv-vla/bin/python -I roadmap/i1/coverage.py --gens 0,5 --threads 4 [--self]

Per frame: can some noise inside the RMS-0.5 ball make the generator reproduce the demo's executed segment?
  target    the demo chunk's first k = min(8, H) steps (0.4 s at H = 30), the 12 continuous dims (positions +
            rotation vectors, cumulative from the chunk start; grippers are thresholded and left out).
  search    Adam on the noise z [H, 14] through the differentiable 10-step Euler sampler, lr 0.05, 30 steps, one
            start at the zero noise (inside the ball), projected back onto RMS(z) <= 0.5 after every step. Loss: mean
            squared error in the model's normalised action space over the k steps x 12 dims (padded steps masked).
            One start and 30 steps make this a LOWER bound on what the ball contains.
  readout   position error = mean over the k steps and both arms of the end-effector distance (mm); rotation error =
            the same for the rotation vector (degrees). Covered = pos <= 5 mm and rot <= 3 deg at some step of the
            search (frames stop once covered). Also: the zero noise's error (step 0), the best error reached, the
            steps to tolerance, and RMS(z) when covered (the budget actually needed).
  --self    sanity check: targets are the model's OWN chunks from noises of RMS 0.4 (inside the ball); must be
            reached ~100% with the same search.
Frames: the first 2 held-out and the first training frame of each task in the modes frame set (24).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i1lib  # noqa: E402

BUDGET = 0.5
LR, ITERS = 0.05, 30
TOL_MM, TOL_DEG = 5.0, 3.0


def cov_frames() -> np.ndarray:
    idx = np.load(i1lib.OUT / "frames_modes.npy")  # per task: 3 held-out then 3 training frames
    return np.concatenate([idx[t * 6:t * 6 + 2] for t in range(8)] + [idx[t * 6 + 3:t * 6 + 4] for t in range(8)])


def errors(e, x, tgt_raw, m, k):
    """x [B, 1, H, 14] normalised, tgt_raw [B, k, 14] raw, m [B, k] -> (pos mm [B], rot deg [B])."""
    raw = i1lib.to_raw(e, x)[:, 0, :k]
    pe = 1000 * torch.stack([(raw[..., a:b] - tgt_raw[..., a:b]).norm(dim=-1) for a, b in i1lib.ARMS_POS]).mean(0)
    re = torch.rad2deg(torch.stack([(raw[..., a:b] - tgt_raw[..., a:b]).norm(dim=-1) for a, b in i1lib.ARMS_ROT]).mean(0))
    den = m.sum(1).clamp(min=1)
    return (pe * m).sum(1) / den, (re * m).sum(1) / den


def search(e, F, s, kvs_all, tgt_raw, m, k):
    """Batched search over all frames; covered frames leave the batch. Returns per-frame dict lists."""
    n = len(tgt_raw)
    H = e.H
    tgt_n = (torch.cat([tgt_raw, torch.zeros(n, H - k, 14)], 1) - e.act_mean) / e.act_std  # normalised, padded
    z = torch.zeros(n, 1, H, 14)
    st = torch.zeros(n, 1, H, 14)  # Adam state per frame (manual, so frames can leave the batch)
    sq = torch.zeros(n, 1, H, 14)
    res = dict(zero_pos=np.full(n, np.nan), zero_rot=np.full(n, np.nan), best_pos=np.full(n, np.inf),
               best_rot=np.full(n, np.inf), steps=np.full(n, -1), rms_at=np.full(n, np.nan))
    active = np.arange(n)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for it in range(ITERS + 1):
        if not len(active):
            break
        zz = z[active].clone().requires_grad_(True)
        kv = [(K[active], V[active]) for K, V in kvs_all]
        x = i1lib.sample(e, zz, s[active], kv, F.pmask[active], F.lengths[active], checkpoint=True)
        with torch.no_grad():
            pe, re = errors(e, x, tgt_raw[active], m[active], k)
        pe, re = pe.numpy(), re.numpy()
        if it == 0:
            res["zero_pos"][active], res["zero_rot"][active] = pe, re
        better = pe < res["best_pos"][active]
        res["best_pos"][active[better]] = pe[better]
        res["best_rot"][active[better]] = re[better]
        done = (pe <= TOL_MM) & (re <= TOL_DEG)
        res["steps"][active[done]] = it
        res["rms_at"][active[done]] = z[active[done]].pow(2).mean((1, 2, 3)).sqrt().numpy()
        if it == ITERS:
            break
        keep = ~done
        if not keep.any():
            break
        d = (x[:, :, :k, :12] - tgt_n[active, None, :k, :12]) * m[active, None, :, None]
        loss = d.pow(2).sum((1, 2, 3)) / (m[active].sum(1) * 12).clamp(min=1)
        g, = torch.autograd.grad(loss.sum(), zz)
        with torch.no_grad():
            a = active[keep]
            g = g[keep]
            st[a] = b1 * st[a] + (1 - b1) * g
            sq[a] = b2 * sq[a] + (1 - b2) * g * g
            mh, vh = st[a] / (1 - b1 ** (it + 1)), sq[a] / (1 - b2 ** (it + 1))
            z[a] -= LR * mh / (vh.sqrt() + eps)
            r = z[a].pow(2).mean((1, 2, 3), keepdim=True).sqrt()
            z[a] *= torch.clamp(BUDGET / (r + 1e-12), max=1.0)
        active = a
    return res


def run(name: str, threads: int, self_check: bool) -> dict:
    torch.set_num_threads(threads)
    e = i1lib.load_expert(name)
    H, k = e.H, min(8, e.H)
    idx = cov_frames()
    if self_check:
        idx = idx[0:16:2]  # one held-out frame per task
    F = i1lib.Frames(idx)
    s = (F.state - e.state_mean) / e.state_std
    kvs_all = F.kvs(np.arange(len(idx)))
    if self_check:  # the model's own chunks from RMS-0.4 noises
        rng = np.random.default_rng(7)
        w = rng.standard_normal((len(idx), 1, H, 14)).astype(np.float32)
        w *= 0.4 / np.sqrt((w ** 2).mean((1, 2, 3), keepdims=True))
        with torch.no_grad():
            x = i1lib.sample(e, torch.from_numpy(w), s, kvs_all, F.pmask, F.lengths)
        tgt_raw = i1lib.to_raw(e, x)[:, 0, :k]
        m = torch.ones(len(idx), k)
    else:
        tgt_raw = F.actions[:, :k].clone()
        m = torch.from_numpy(~F.pad[:, :k]).float()
    t0 = time.time()
    res = search(e, F, s, kvs_all, tgt_raw, m, k)
    secs = time.time() - t0
    moved = 1000 * torch.stack([tgt_raw[:, -1, a:b].norm(dim=-1) for a, b in i1lib.ARMS_POS]).mean(0).numpy()
    rows = [dict(frame=int(f), task=i1lib.TASKS[F.task[i]], val=bool(F.is_val[i]), demo_move_mm=float(moved[i]),
                 **{kk: (float(v[i]) if np.isfinite(v[i]) else None) for kk, v in res.items()}) for i, f in
            enumerate(idx)]
    out = dict(generator=name, H=H, k=k, budget=BUDGET, iters=ITERS, lr=LR, tol_mm=TOL_MM, tol_deg=TOL_DEG,
               self_check=self_check, frames=len(idx), seconds=round(secs, 1), rows=rows)
    cov = res["steps"] >= 0
    zero_cov = (res["zero_pos"] <= TOL_MM) & (res["zero_rot"] <= TOL_DEG)
    for split, sel in (("all", np.ones(len(idx), bool)), ("val", F.is_val), ("train", ~F.is_val)):
        out[f"coverage_{split}"] = float(cov[sel].mean())
        out[f"zero_coverage_{split}"] = float(zero_cov[sel].mean())
        out[f"best_pos_median_{split}"] = float(np.median(res["best_pos"][sel]))
        out[f"zero_pos_median_{split}"] = float(np.median(res["zero_pos"][sel]))
        nz = sel & ~zero_cov
        out[f"coverage_nontrivial_{split}"] = float(cov[nz].mean()) if nz.any() else None
    out["rms_needed_median"] = float(np.nanmedian(res["rms_at"])) if cov.any() else None
    out["steps_median"] = float(np.median(res["steps"][cov])) if cov.any() else None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gens", default="")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--self", dest="self_check", action="store_true")
    a = p.parse_args()
    sub = "coverage_self" if a.self_check else "coverage"
    (i1lib.OUT / sub).mkdir(parents=True, exist_ok=True)
    gens = [i1lib.GENERATORS[int(i)] for i in a.gens.split(",")] if a.gens else i1lib.GENERATORS
    for name, group, samples in gens:
        dst = i1lib.OUT / sub / f"{i1lib.tag(name)}.json"
        if dst.exists():
            continue
        out = run(name, a.threads, a.self_check)
        out.update(group=group, samples=samples)
        dst.write_text(json.dumps(out, indent=1))
        print(f"{sub} {name}: covered {out['coverage_all']:.2f} (zero noise {out['zero_coverage_all']:.2f}; "
              f"non-trivial {out['coverage_nontrivial_all']}) best pos median {out['best_pos_median_all']:.1f} mm, "
              f"zero {out['zero_pos_median_all']:.1f} mm ({out['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
