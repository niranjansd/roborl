"""E1.1 / E1.2 reference grid: the possible elementary actions, fixed from the demo data's range only, never from
model outputs (roadmap brainstorm 2026-12-12, E1.1: "Define a reference space of physically feasible elementary
actions, independently of model outputs").

An elementary action is one arm's end-effector move over the first action of a chunk (0.05 s at 20 Hz; the action's
position dims are cumulative from the chunk start, so the first action IS the 0.05 s move). Secondary horizon: the
0.4 s segment one RL decision executes (step 8). Per arm, a move falls in one of K = 53 reference bins:
  hold                 |d| < HOLD
  26 directions x 2    direction = nearest of the 26 cube directions (3x3x3 minus the centre: 6 faces, 12 edges,
  speeds                8 corners, by cosine); speed band slow [HOLD, SPLIT) or fast [SPLIT, MAX)
plus "over" (|d| >= MAX), outside the reference: beyond the demonstrations' range, reported separately.

Thresholds come from the 4,096 E1 demo frames (2,048 held-out + 2,048 training, 8 tasks), per-arm first-step |d|:
  10/25/50/75/90/99/100th percentile = 0.13/1.1/3.5/10.8/22.3/42.5/74.9 mm (arm 0), 0.17/1.5/5.2/14.3/24.3/47.0/83.6
  mm (arm 1). HOLD = 1 mm (about the 25th percentile), SPLIT = 8 mm (about the 70th), MAX = 60 mm (above the 99th).
  Step 8 (0.4 s): 2.5/8.1/22.3/60.9/125.7/244/326 mm and 2.9/12/33.9/79.4/143.5/250/348 mm: HOLD 8, SPLIT 50, MAX 350.
Target points for E1.2 (noise inversion) are the bin centres: the unit direction times the band's geometric mean
(slow sqrt(HOLD*SPLIT), fast sqrt(SPLIT*MAX)); hold is the zero move. Negative controls: the 6 face directions at
NEG_MM (2.5x the largest demo first step), outside the reference.

Per degree of freedom (E1.1 "diversity along each physical degree of freedom"): each of the 12 continuous action dims
(per arm x/y/z position, x/y/z rotation vector) at the first step, binned into 8 bins of equal demo mass (edges = the
pooled demo deciles, computed by edges_per_dof() from the demo frames), and the two gripper commands (open/closed).
"""
from __future__ import annotations

import itertools

import numpy as np

ARMS_POS = ((0, 3), (6, 9))
DIRS = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)], dtype=np.float64)
DIR_NAMES = ["".join(f"{'+' if c > 0 else '-'}{ax}" for c, ax in zip(v, "xyz") if c) for v in DIRS.astype(int)]
DIRS = DIRS / np.linalg.norm(DIRS, axis=1, keepdims=True)
N_DIR = len(DIRS)  # 26
FACE = [i for i, v in enumerate(DIRS) if (np.abs(v) > 0.99).any()]  # the 6 face directions

HORIZONS = {  # step index (0-based, into the chunk) -> thresholds in mm
    "0.05s": dict(step=0, hold=1.0, split=8.0, max=60.0),
    "0.4s": dict(step=7, hold=8.0, split=50.0, max=350.0),
}
K = 2 * N_DIR + 1  # 53 reference bins: 0..25 slow, 26..51 fast, 52 hold
HOLD_BIN, OVER_BIN = 2 * N_DIR, 2 * N_DIR + 1  # 52, 53 (over: outside the reference)
NEG_MM = 150.0
N_DOF_BINS = 8


def bin_names() -> list[str]:
    return [f"slow {n}" for n in DIR_NAMES] + [f"fast {n}" for n in DIR_NAMES] + ["hold", "over"]


def assign(d_mm: np.ndarray, horizon: str = "0.05s") -> np.ndarray:
    """Moves [..., 3] in mm -> bin index [...] in 0..53 (52 = hold, 53 = over)."""
    h = HORIZONS[horizon]
    d = np.asarray(d_mm, dtype=np.float64)
    n = np.linalg.norm(d, axis=-1)
    di = np.argmax(d @ DIRS.T / np.maximum(n, 1e-12)[..., None], axis=-1)
    b = np.where(n < h["split"], di, di + N_DIR)
    b = np.where(n < h["hold"], HOLD_BIN, b)
    return np.where(n >= h["max"], OVER_BIN, b)


def targets(horizon: str = "0.05s") -> tuple[np.ndarray, np.ndarray]:
    """E1.2 targets for one arm: (points [53 + 6, 3] in mm, bin each must land in [53 + 6]); the last 6 are the
    negative controls (face directions at NEG_MM; 'landing' = the over bin)."""
    h = HORIZONS[horizon]
    slow, fast = np.sqrt(h["hold"] * h["split"]), np.sqrt(h["split"] * h["max"])
    pts = np.concatenate([DIRS * slow, DIRS * fast, np.zeros((1, 3)), DIRS[FACE] * NEG_MM])
    bins = np.r_[np.arange(N_DIR), N_DIR + np.arange(N_DIR), HOLD_BIN, np.full(len(FACE), OVER_BIN)]
    return pts, bins


def edges_per_dof(first_actions: np.ndarray) -> np.ndarray:
    """Demo first actions [N, 14] (raw) -> interior bin edges [12, 7] for the 12 continuous dims (pooled deciles at
    equal mass, so the demo marginal is uniform over the 8 bins)."""
    q = np.linspace(0, 1, N_DOF_BINS + 1)[1:-1]
    return np.stack([np.quantile(first_actions[:, j], q) for j in range(12)])


def entropy(counts: np.ndarray, axis: int = -1) -> np.ndarray:
    """Shannon entropy (nats) of counts along axis."""
    c = np.asarray(counts, dtype=np.float64)
    p = c / np.maximum(c.sum(axis=axis, keepdims=True), 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, -p * np.log(p), 0.0)
    return t.sum(axis=axis)
