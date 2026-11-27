"""Trivial predictors of the demo action chunks on held-out episodes, to put the trainer's
pos_err_mm_step8/30 in context (CPU only; reads actions/episode/pad/frame.npy of cached variations).

    python3 -I baselines.py <dir with <variation>/{actions,episode,pad,frame}.npy> [...variations]

Same held-out rule as vla/train.py (every 20th episode of each variation, index 10). Per arm, error of the
hand position at chunk step 8 and 30, mm, mean over held-out frames x arms:
  zero      : predict no motion (displacement 0)
  mean      : predict the training-set mean chunk, per (step, dim)
  constvel  : repeat the hand's displacement over the previous k steps (k = 8 or 30), same episode
"""
import sys
from pathlib import Path

import numpy as np

POS = ((0, 3), (6, 9))
root = Path(sys.argv[1])
vars_ = sys.argv[2:] or sorted(p.name for p in root.iterdir() if (p / "actions.npy").exists())
A, P, EP, FR, VAL = [], [], [], [], []
for v in vars_:
    a, pad = np.load(root / v / "actions.npy"), np.load(root / v / "pad.npy")
    ep, fr = np.load(root / v / "episode.npy"), np.load(root / v / "frame.npy")
    uniq, inv = np.unique(ep, return_inverse=True)
    val = ((np.arange(len(uniq)) % 20) == 10)[inv]
    A.append(a); P.append(pad); EP.append(ep + 100_000 * len(A)); FR.append(fr); VAL.append(val)
a, pad, ep, fr, val = (np.concatenate(x) for x in (A, P, EP, FR, VAL))
usable = ~pad.all(1)
tr, va = np.flatnonzero(~val & usable), np.flatnonzero(val & usable)
w = (~pad[tr])[..., None]
mean = (a[tr] * w).sum(0) / np.maximum(w.sum(0), 1)
print(f"{len(vars_)} variations, {len(tr)} train / {len(va)} held-out frames")
for k in (8, 30):
    s = k - 1
    ok = va[~pad[va, s]]
    res = {}
    for name in ("zero", "mean", "constvel"):
        errs = []
        for p0, p1 in POS:
            tgt = a[ok, s, p0:p1]
            if name == "zero":
                pred = np.zeros_like(tgt)
            elif name == "mean":
                pred = np.broadcast_to(mean[s, p0:p1], tgt.shape)
            else:  # chunk of the frame k steps earlier, same episode: its step-k displacement
                prev = ok - k
                same = (prev >= 0) & (ep[np.maximum(prev, 0)] == ep[ok]) & (fr[ok] - fr[np.maximum(prev, 0)] == k)
                pred = np.where(same[:, None], a[np.maximum(prev, 0), s, p0:p1], 0.0)
            errs.append(np.linalg.norm(pred - tgt, axis=-1))
        res[name] = 1000 * np.concatenate(errs).mean()
    disp = 1000 * np.concatenate([np.linalg.norm(a[ok, s, p0:p1], axis=-1) for p0, p1 in POS])
    print(f"step {k:2d}: mean hand displacement {disp.mean():.1f} mm (median {np.median(disp):.1f}); "
          + "  ".join(f"{n} {e:.1f} mm" for n, e in res.items()))
