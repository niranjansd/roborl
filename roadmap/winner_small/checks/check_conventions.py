"""Conventions of scripted (rollout.py) stores vs the released demos (HF parquet), checked numerically.
usage: python check_conventions.py <demo raw variation dirs (parquet)>... -- <scripted store dirs>...
1. shapes: state 36, state_gripper 2, actions 14 in both
2. the same action representation: per-step ee-delta magnitudes (pos m/step, rot rad/step), gripper commands in {0,1}
3. alignment: lag from a gripper command switch (action k) to the first frame whose gripper opening has moved.
   demos (row t = obs AFTER a_t) should show it 1 frame earlier than rollout stores (frame t = obs BEFORE a_t).
4. state mapping: the first frame's 14 arm joints and 2 gripper openings, demos vs scripted, per family."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

args = sys.argv[1:]
cut = args.index("--")
demo_dirs, store_dirs = args[:cut], args[cut + 1:]


def demo_episodes(d):
    fam = Path(d).name
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "state", "state_gripper", "actions"])
                    for f in sorted(glob.glob(f"{d}/data/chunk-*/*.parquet"))])
    for _, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        yield fam, np.stack(g.state.values), np.stack(g.state_gripper.values), np.stack(g.actions.values)


def store_episodes(d):
    meta = json.loads((Path(d) / "meta.json").read_text())
    eps = json.loads((Path(d) / "episodes.json").read_text())
    A = {k: np.load(Path(d) / "arrays" / f"{k}.npy")[: meta["num_frames"]] for k in ("state", "state_gripper", "actions")}
    for e in eps:
        s, n = e["start"], e["length"]
        yield e["family"], A["state"][s:s + n], A["state_gripper"][s:s + n], A["actions"][s:s + n]


def lags(sg, a):
    out = []
    for arm in (0, 1):
        g = a[:, 12 + arm]
        for k in np.flatnonzero(np.diff(g) != 0) + 1:  # a_k differs from a_{k-1}
            ref = sg[k - 1, arm] if k >= 1 else sg[0, arm]
            moved = np.flatnonzero(np.abs(sg[k:, arm] - ref) > 1e-6)
            if len(moved):
                out.append(int(moved[0]))  # frames after row k
    return out


def summary(name, eps):
    eps = list(eps)
    st = np.concatenate([e[1] for e in eps]); sg = np.concatenate([e[2] for e in eps]); a = np.concatenate([e[3] for e in eps])
    dpos = np.linalg.norm(np.stack([a[:, 0:3], a[:, 6:9]], 1), axis=-1).ravel()
    drot = np.linalg.norm(np.stack([a[:, 3:6], a[:, 9:12]], 1), axis=-1).ravel()
    L = [x for e in eps for x in lags(e[2], e[3])]
    print(f"{name}: {len(eps)} episodes, {len(a)} frames | shapes state {st.shape[1]} grip {sg.shape[1]} actions {a.shape[1]}")
    print(f"   |dpos| m/step median {np.median(dpos):.5f} p95 {np.percentile(dpos, 95):.5f} max {dpos.max():.5f}; "
          f"|drot| rad/step median {np.median(drot):.5f} p95 {np.percentile(drot, 95):.5f}")
    print(f"   gripper commands: values {np.unique(a[:, 12:14]).round(3)[:6]}; openings range {sg.min():.2f}..{sg.max():.2f}")
    print(f"   gripper switch -> first moved frame (rows after row k): n={len(L)}, histogram "
          f"{dict(zip(*np.unique(L, return_counts=True)))}")
    return eps


D = [e for d in demo_dirs for e in demo_episodes(d)]
S = [e for d in store_dirs for e in store_episodes(d)]
summary("DEMOS (HF parquet)", D)
summary("SCRIPTED (rollout.py stores)", S)
print("first frame, arm joints (14) and gripper openings, demos vs scripted, per family:")
for fam in sorted({e[0] for e in S} & {e[0] for e in D}):
    d0 = np.stack([np.r_[e[1][0][np.r_[0:7, 9:16]], e[2][0]] for e in D if e[0] == fam])
    s0 = np.stack([np.r_[e[1][0][np.r_[0:7, 9:16]], e[2][0]] for e in S if e[0] == fam])
    print(f"  {fam}: max |mean demo - mean scripted| joints {np.abs(d0[:, :14].mean(0) - s0[:, :14].mean(0)).max():.4f} rad; "
          f"demo spread {d0[:, :14].std(0).max():.4f}; grippers demo {d0[:, 14:].mean(0).round(2)} scripted {s0[:, 14:].mean(0).round(2)}")
