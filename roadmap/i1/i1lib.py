"""I1 probe kit (generator only, no simulator), shared pieces. CPU only.

Runs a checkpoint's action expert on a fixed subset of E1's frames, using E1's precomputed prefix keys/values (the
VLM is frozen, so the prefix is the same for every checkpoint). velocity() is e1lib.fast_velocity without no_grad, so
the 10-step Euler sampler is differentiable with respect to the starting noise.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
E1 = Path(__file__).resolve().parents[2] / "reports/followups/e1"
if str(E1) not in sys.path:
    sys.path.insert(0, str(E1))
import e1lib  # noqa: E402  (puts the frozen code snapshot roborl_base first on sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vla.model import Expert, ExpertCfg, rope_fn  # noqa: E402

DATA_E1 = Path.home() / "data/learnrl/reports/followups/e1"
CKPTS = Path.home() / "data/learnrl/vla_ckpt"
OUT = Path.home() / "data/learnrl/reports/roadmap/i1"
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")
ARMS_POS = ((0, 3), (6, 9))
ARMS_ROT = ((3, 6), (9, 12))
CONT = np.r_[0:12]  # the 12 continuous dims (positions + rotation vectors); grippers 12:14 are thresholded
STEPS = 10
FRAME_SEED = 20261213

# generators: (name = run/ckpt, group, samples seen); group: cosine snapshots of the 12M run, E(b) snapshots,
# finished runs (schedule ended), cool-downs, E5 chunk lengths (1M samples, finished)
GENERATORS = [
    ("nano_12M_cos/ckpt_002000k", "12M-run snapshot", 2_000_000),
    ("nano_12M_cos/ckpt_004000k", "12M-run snapshot", 4_000_000),
    ("nano_12M_cos/ckpt_006000k", "12M-run snapshot", 6_000_000),
    ("nano_12M_cos/ckpt_008000k", "12M-run snapshot", 8_000_000),
    ("nano_12M_cos/ckpt_010000k", "12M-run snapshot", 10_000_000),
    ("nano_12M_cos/ckpt_012000k", "12M-run (finished)", 12_000_000),
    ("nano_eb_6M_cos/ckpt_001000k", "6M-run snapshot", 1_000_000),
    ("nano_eb_6M_cos/ckpt_002000k", "6M-run snapshot", 2_000_000),
    ("nano_eb_6M_cos/ckpt_003000k", "6M-run snapshot", 3_000_000),
    ("nano_eb_6M_cos/ckpt_004000k", "6M-run snapshot", 4_000_000),
    ("nano_eb_6M_cos/ckpt_005000k", "6M-run snapshot", 5_000_000),
    ("nano_eb_6M_cos/ckpt_006000k", "6M-run (finished)", 6_000_000),
    ("nano_eb_cool2M/ckpt_000400k", "cool-down", 2_400_000),
    ("nano_eb_cool4M/ckpt_000800k", "cool-down", 4_800_000),
    ("nano_bc1/ckpt_003000k", "finished", 3_000_000),
    ("nano_ea_1M_cos/ckpt_001000k", "finished", 1_000_000),
    ("nano_h20_1M/ckpt_001000k", "E5 chunk length", 1_000_000),
    ("nano_h10_1M/ckpt_001000k", "E5 chunk length", 1_000_000),
    ("nano_h5_1M/ckpt_001000k", "E5 chunk length", 1_000_000),
    ("nano_h2_1M/ckpt_001000k", "E5 chunk length", 1_000_000),
    ("nano_h1_1M/ckpt_001000k", "E5 chunk length", 1_000_000),
]


def tag(name: str) -> str:
    return name.replace("/", "__")


def load_expert(name: str) -> Expert:
    """Any checkpoint, including the E5 chunk-length ones (horizon H != 30: only the normalisation buffers differ)."""
    d = CKPTS / name
    cfg = json.loads((d / "config.json").read_text())
    if cfg["expert"].get("type", "adaln") != "adaln":  # the code below reads model.py Expert internals
        raise SystemExit(f"{d}: a {cfg['expert']['type']} expert; this code reads adaLN experts only")
    ex = dict(cfg["expert"])
    H = int(ex.pop("horizon", cfg.get("horizon", 30)) or 30)
    e = Expert(ExpertCfg(**{k: v for k, v in ex.items() if k in ExpertCfg.__dataclass_fields__}))
    if H != 30:
        e.register_buffer("act_mean", torch.zeros(H, 14))
        e.register_buffer("act_std", torch.ones(H, 14))
    e.load_state_dict(torch.load(d / "expert.pt", map_location="cpu"))
    e.H = H
    for p in e.parameters():
        p.requires_grad_(False)
    return e.eval()


def frame_subset(per_task_val: int, per_task_train: int, seed: int = FRAME_SEED) -> np.ndarray:
    """Fixed, seeded, task-stratified frame indices into E1's 4,096 (held-out first, then training, per task)."""
    fr = np.load(DATA_E1 / "frames/frames.npz")
    rng = np.random.default_rng(seed)
    out = []
    for ti in range(len(TASKS)):
        for is_val, n in ((True, per_task_val), (False, per_task_train)):
            pool = np.flatnonzero((fr["task"] == ti) & (fr["is_val"] == is_val))
            out.append(np.sort(rng.choice(pool, n, replace=False)))
    return np.concatenate(out)


class Frames:
    """The chosen frames' state, demo chunk, pad mask and prefix K/V (fp16 in RAM, fp32 per batch)."""

    def __init__(self, idx: np.ndarray):
        fr = np.load(DATA_E1 / "frames/frames.npz")
        self.idx = idx
        self.task = fr["task"][idx].astype(int)
        self.is_val = fr["is_val"][idx]
        self.state = torch.from_numpy(fr["state"][idx]).float()
        self.actions = torch.from_numpy(fr["actions"][idx]).float()  # raw demo chunks [F, 30, 14]
        self.pad = fr["pad"][idx]
        kv = np.load(DATA_E1 / "prefix/kv.npy", mmap_mode="r")
        self.kv = torch.from_numpy(np.stack([np.asarray(kv[i]) for i in idx]))  # [F, 30, 2, 3, Lp, 64] fp16
        m = np.load(DATA_E1 / "prefix/mask.npz")
        self.pmask = torch.from_numpy(m["pmask"][idx])
        self.lengths = torch.from_numpy(m["lengths"][idx])

    def kvs(self, loc):
        sub = self.kv[loc].float()
        return [(sub[:, i, 0], sub[:, i, 1]) for i in range(sub.shape[1])]


def velocity(e: Expert, x_t, t, s, kvs, pmask, lengths):
    """e1lib.fast_velocity with gradients allowed. x_t [Bf, n, H, 14], t [Bf, n], s [Bf, 30] -> [Bf, n, H, 14]."""
    Bf, n, H, A = x_t.shape
    N, T = Bf * n, 1 + H
    x = torch.cat([e.state_in(s).repeat_interleave(n, 0)[:, None], e.act_in(x_t.reshape(N, H, A))], 1)
    cond = e.time_embedding(t.reshape(N)).to(x.dtype)
    rope = rope_fn(lengths.repeat_interleave(n, 0)[:, None] + torch.arange(T), e.c.hd, e.c.rope_theta)
    pre_bias = torch.zeros(Bf, 1, 1, pmask.shape[1]).masked_fill_(~pmask[:, None, None], float("-inf"))
    for layer, (kp, vp) in zip(e.layers, kvs):
        x = e1lib._layer(layer, x, cond, rope, kp, vp, pre_bias, Bf, n)
    return e.act_out(e.norm(x, cond)[0])[:, 1:].reshape(Bf, n, H, A)


def sample(e: Expert, z, s_norm, kvs, pmask, lengths, checkpoint: bool = False):
    """10 Euler steps from noise z [Bf, n, H, 14] (t = 1 -> 0) -> normalised chunk. checkpoint=True recomputes each
    step's activations in the backward pass (memory: one step instead of ten)."""
    x = z
    Bf, n = z.shape[:2]
    for i in range(STEPS):
        t = torch.full((Bf, n), 1 - i / STEPS)
        if checkpoint:
            v = torch.utils.checkpoint.checkpoint(velocity, e, x, t, s_norm, kvs, pmask, lengths, use_reentrant=False)
        else:
            v = velocity(e, x, t, s_norm, kvs, pmask, lengths)
        x = x - v / STEPS
    return x


def to_raw(e: Expert, xn):
    return xn * e.act_std + e.act_mean
