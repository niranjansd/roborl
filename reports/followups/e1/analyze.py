"""E1 offline analysis, step 3: run one or more checkpoints on the fixed frames with common random numbers.

    CUDA_VISIBLE_DEVICES= ../.venv-vla/bin/python -I reports/followups/e1/analyze.py nano_12M_cos/ckpt_012000k ...

Every checkpoint sees the same frames, the same noise-level (t) draws and the same Gaussian noise (draws.npz, made once):
  beta   all 4096 frames (2048 held-out, then 2048 training) x 2 draws of t ~ Beta(1.5, 1) * 0.999 + 0.001 (training's
         distribution). Draw 0 is exactly train.py's held-out t (torch.manual_seed(1000 + s) per batch of 64; its noise
         came from the CUDA generator, which a CPU cannot replay, so the noise is ours); draw 1 is an independent draw.
  grid   1024 held-out + 512 training frames x t in {0.05, 0.15, ..., 0.95}, one noise per (frame, t).
  sample 1024 held-out (the grid's) + 256 training frames: the full 10-step Euler sampler from the zero noise and from
         K = 4 fixed N(0, I) noises (temperature 1).
Writes the raw outputs (squared errors per frame / draw / step / dim, and the generated chunks) to
~/data/learnrl/reports/followups/e1/raw/<run>__<ckpt>.npz; metrics.py turns them into tables.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1lib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

GRID_T = np.round(np.arange(0.05, 1.0, 0.1), 2)
K = 4
STEPS = 10
N_GRID_VAL, N_GRID_TRAIN, N_SAMP_TRAIN = 1024, 512, 256
ROWS = 128  # expert rows per forward (fastest on 8 CPU threads)


def make_draws(path: Path, n_val: int, n_train: int) -> None:
    N = n_val + n_train
    t0 = np.zeros(N, np.float32)
    for off, n in ((0, n_val), (n_val, n_train)):  # train.py's held-out t draws (same seeds for the training half)
        for s in range(0, n, 64):
            torch.manual_seed(1000 + s)
            b = min(64, n - s)
            t0[off + s:off + s + b] = (torch.distributions.Beta(1.5, 1.0).sample((b,)) * 0.999 + 0.001).numpy()
    rng = np.random.default_rng(20261211)
    t1 = (rng.beta(1.5, 1.0, N) * 0.999 + 0.001).astype(np.float32)
    beta_eps = rng.standard_normal((N, 2, 30, 14), np.float32)
    grid_val = np.sort(rng.choice(n_val, N_GRID_VAL, replace=False))
    grid_train = n_val + np.sort(rng.choice(n_train, N_GRID_TRAIN, replace=False))
    grid_idx = np.r_[grid_val, grid_train]
    grid_eps = rng.standard_normal((len(grid_idx), len(GRID_T), 30, 14), np.float32)
    samp_idx = np.r_[grid_val, np.sort(rng.choice(grid_train, N_SAMP_TRAIN, replace=False))]
    noise = rng.standard_normal((len(samp_idx), K, 30, 14), np.float32)
    np.savez(path, beta_t=np.stack([t0, t1], 1), beta_eps=beta_eps, grid_t=GRID_T.astype(np.float32),
             grid_idx=grid_idx, grid_eps=grid_eps, samp_idx=samp_idx, noise=noise)


def chunks_of(idx: np.ndarray, size: int):
    for s in range(0, len(idx), size):
        yield idx[s:s + size]


@torch.no_grad()
def run_ckpt(name: str, frames, draws, kv_mm, pmask_all, len_all, out: Path) -> dict:
    e = e1lib.load_expert(e1lib.CKPTS / name)
    N = len(frames["task"])
    state = torch.from_numpy(frames["state"]).float()
    actions = torch.from_numpy(frames["actions"]).float()
    s_norm = (state - e.state_mean) / e.state_std
    a_norm = (actions - e.act_mean) / e.act_std  # [N, 30, 14]
    beta_t = torch.from_numpy(draws["beta_t"])
    beta_eps = torch.from_numpy(draws["beta_eps"])
    grid_t = torch.from_numpy(draws["grid_t"])
    grid_idx, samp_idx = draws["grid_idx"], draws["samp_idx"]
    grid_pos = {int(f): i for i, f in enumerate(grid_idx)}
    samp_pos = {int(f): i for i, f in enumerate(samp_idx)}
    grid_eps = torch.from_numpy(draws["grid_eps"])
    noise = torch.from_numpy(draws["noise"])
    G, n_s = len(grid_t), 1 + noise.shape[1]
    beta_err = np.zeros((N, 2, 30, 14), np.float16)
    grid_err = np.zeros((len(grid_idx), G, 30, 14), np.float16)
    chunks = np.zeros((len(samp_idx), n_s, 30, 14), np.float32)
    t_start, equiv = time.time(), None
    block = 64
    for b0 in range(0, N, block):
        fids = np.arange(b0, min(N, b0 + block))
        kvb = torch.from_numpy(np.ascontiguousarray(kv_mm[fids[0]:fids[-1] + 1]))  # [B, 30, 2, 3, Lp, 64] fp16
        pm, ln = torch.from_numpy(pmask_all[fids]), torch.from_numpy(len_all[fids])

        def kvs_for(local):
            sub = kvb[local]
            return [(sub[:, i, 0], sub[:, i, 1]) for i in range(sub.shape[1])]

        if equiv is None:  # the rewritten attention must match Expert.velocity on this checkpoint
            loc = np.arange(4)
            equiv = e1lib.check_equivalence(e, kvs_for(loc), pm[loc], ln[loc])
            assert equiv[0] < 1e-3 * max(1.0, equiv[1]), equiv
        # 1) Beta draws, n = 2 per frame
        for loc in chunks_of(np.arange(len(fids)), ROWS // 2):
            f = fids[loc]
            t = beta_t[f]  # [b, 2]
            eps, a = beta_eps[f], a_norm[f][:, None]
            x_t = t[..., None, None] * eps + (1 - t[..., None, None]) * a
            v = e1lib.fast_velocity(e, x_t, t, s_norm[f], kvs_for(loc), pm[loc], ln[loc])
            beta_err[f] = (v - (eps - a)).pow(2).numpy().astype(np.float16)
        # 2) uniform t grid, n = 10 per frame
        gl = np.array([i for i, f in enumerate(fids) if int(f) in grid_pos], int)
        for loc in chunks_of(gl, max(1, ROWS // G)):
            f = fids[loc]
            gi = np.array([grid_pos[int(x)] for x in f])
            t = grid_t[None].expand(len(f), G)
            eps, a = grid_eps[gi], a_norm[f][:, None]
            x_t = t[..., None, None] * eps + (1 - t[..., None, None]) * a
            v = e1lib.fast_velocity(e, x_t, t, s_norm[f], kvs_for(loc), pm[loc], ln[loc])
            grid_err[gi] = (v - (eps - a)).pow(2).numpy().astype(np.float16)
        # 3) full sampler from the zero noise and K fixed noises, n = 1 + K per frame
        sl = np.array([i for i, f in enumerate(fids) if int(f) in samp_pos], int)
        for loc in chunks_of(sl, max(1, ROWS // n_s)):
            f = fids[loc]
            si = np.array([samp_pos[int(x)] for x in f])
            x = torch.cat([torch.zeros(len(f), 1, 30, 14), noise[si]], 1)
            kv_l = kvs_for(loc)
            for i in range(STEPS):
                t = torch.full((len(f), n_s), 1 - i / STEPS)
                x = x - e1lib.fast_velocity(e, x, t, s_norm[f], kv_l, pm[loc], ln[loc]) / STEPS
            chunks[si] = (x * e.act_std + e.act_mean).numpy()
        if b0 % 1024 == 0:
            print(f"  {name}: {b0 + len(fids)}/{N} frames, {time.time() - t_start:.0f}s", flush=True)
    secs = time.time() - t_start
    cfg = json.loads((e1lib.CKPTS / name / "config.json").read_text())
    info = dict(ckpt=name, samples=int(cfg.get("samples", 0)), warm_started=bool(cfg["args"].get("init_from")),
                seconds=round(secs), equiv_maxabs=equiv[0], equiv_ref_absmax=equiv[1])
    np.savez(out, beta_err=beta_err, grid_err=grid_err, chunks=chunks, info=json.dumps(info))
    return info


@torch.no_grad()
def sanity(name: str, frames, draws, kv_mm, pmask_all, len_all) -> float:
    """Held-out loss with train.py's t draws (draw 0) and train.py's aggregation (mean over batches of 64)."""
    e = e1lib.load_expert(e1lib.CKPTS / name)
    vi = np.flatnonzero(frames["is_val"])
    keep = torch.from_numpy(~frames["pad"]).float()
    losses = []
    for s in range(0, len(vi), 64):
        f = vi[s:s + 64]
        kvb = torch.from_numpy(np.ascontiguousarray(kv_mm[f[0]:f[-1] + 1]))
        kvs = [(kvb[:, i, 0], kvb[:, i, 1]) for i in range(kvb.shape[1])]
        st = (torch.from_numpy(frames["state"][f]) - e.state_mean) / e.state_std
        a = ((torch.from_numpy(frames["actions"][f]) - e.act_mean) / e.act_std)[:, None]
        t = torch.from_numpy(draws["beta_t"][f, :1])
        eps = torch.from_numpy(draws["beta_eps"][f, :1])
        x_t = t[..., None, None] * eps + (1 - t[..., None, None]) * a
        v = e1lib.fast_velocity(e, x_t, t, st, kvs, torch.from_numpy(pmask_all[f]), torch.from_numpy(len_all[f]))
        err = (v - (eps - a)).pow(2).mean(-1)[:, 0]
        losses.append(float((err * keep[f]).sum() / keep[f].sum()))
    return float(np.mean(losses))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+", help="<run>/<ckpt> under ~/data/learnrl/vla_ckpt")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--sanity", action="store_true", help="only the held-out loss with train.py's t draws")
    a = p.parse_args()
    torch.set_num_threads(8)
    fr = e1lib.DATA / "frames"
    frames = dict(np.load(fr / "frames.npz"))
    n_val = int(frames["is_val"].sum())
    dpath = e1lib.DATA / "draws.npz"
    if not dpath.exists():
        make_draws(dpath, n_val, len(frames["is_val"]) - n_val)
    draws = dict(np.load(dpath))
    kv_mm = np.load(e1lib.DATA / "prefix/kv.npy", mmap_mode="r")
    m = np.load(e1lib.DATA / "prefix/mask.npz")
    raw = e1lib.DATA / "raw"
    raw.mkdir(exist_ok=True)
    if a.sanity:
        for name in a.ckpts:
            t0 = time.time()
            print(f"SANITY {name}: held-out loss {sanity(name, frames, draws, kv_mm, m['pmask'], m['lengths']):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return
    for name in a.ckpts:
        out = raw / (name.replace("/", "__") + ".npz")
        if out.exists() and not a.redo:
            print("skip (done)", name)
            continue
        info = run_ckpt(name, frames, draws, kv_mm, m["pmask"], m["lengths"], out)
        print("DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
