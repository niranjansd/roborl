"""Exactly what the nano VLA trained on, counted from the feature cache's small arrays (CPU, system python3 -I).

    python3 -I count_data.py [cache_small dir]   # default ~/data/learnrl/reports/e2e/cache_small

The cache dir holds, per variation, the small files cache_features.py wrote next to feats.npy (meta.json, episode.npy,
frame.npy, pad.npy, task.npy); fetch them from $ROBORL_S3/vla/cache/v1/<variation>/ (15 MB in total, not the 91.7 GB
of features). The split below copies vla/train.py's Demos class line for line (val_every = 20, the last row of every
episode unusable), so the counts are the ones the training run used.
Writes data_by_variation.csv and data_by_family.csv next to the cache dir and prints the totals.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "data/learnrl/reports/e2e/cache_small"
OUT = ROOT.parent
LAYOUTS = ("PositionAndOrientation", "Position", "Orientation")  # longest suffix first; no suffix = base
RUN_SAMPLES = {"1M": 1_000_000, "3M": 3_000_000}


def split_name(v):
    for s in LAYOUTS:
        if v.endswith(s) and v != s:
            return v[: -len(s)], s
    return v, "base"


def main():
    dirs = sorted(d for d in ROOT.iterdir() if (d / "meta.json").exists())
    ep = [np.load(d / "episode.npy") for d in dirs]
    pad = [np.load(d / "pad.npy") for d in dirs]
    var = np.concatenate([np.full(len(e), i, np.int16) for i, e in enumerate(ep)])
    episode = np.concatenate(ep)
    usable = ~np.concatenate(pad).all(1)
    key = var.astype(np.int64) * 100_000 + episode  # same as train.py
    uniq, inv = np.unique(key, return_inverse=True)
    val_ep = (np.arange(len(uniq)) % 20) == 10
    is_val = val_ep[inv]
    train = ~is_val & usable
    val = is_val & usable
    n_train = int(train.sum())
    rows = []
    for i, d in enumerate(dirs):
        m = var == i
        meta = json.loads((d / "meta.json").read_text())
        fam, layout = split_name(d.name)
        lens = np.bincount(episode[m])
        lens = lens[lens > 0]
        rows.append(dict(variation=d.name, family=fam, layout=layout, episodes=int(len(lens)), frames=int(m.sum()),
                         meta_frames=meta["frames"], usable_frames=int((m & usable).sum()),
                         train_episodes=int(len(np.unique(episode[m & train]))), train_frames=int((m & train).sum()),
                         val_episodes=int(len(np.unique(episode[m & val]))), val_frames=int((m & val).sum()),
                         median_episode_s=round(float(np.median(lens)) / 20, 1),
                         share_of_training=round((m & train).sum() / n_train, 5)))
    for r in rows:
        for k, s in RUN_SAMPLES.items():
            r[f"draws_{k}"] = round(s * r["share_of_training"])
    with open(OUT / "data_by_variation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fams = {}
    for r in rows:
        a = fams.setdefault(r["family"], dict(family=r["family"], episodes=0, frames=0, train_frames=0, val_frames=0,
                                              pr_train_frames=0, variations=0))
        a["episodes"] += r["episodes"]
        a["frames"] += r["frames"]
        a["train_frames"] += r["train_frames"]
        a["val_frames"] += r["val_frames"]
        a["variations"] += 1
        if r["layout"] == "PositionAndOrientation":
            a["pr_train_frames"] += r["train_frames"]
    frows = sorted(fams.values(), key=lambda a: -a["train_frames"])
    for a in frows:
        a["share_of_training"] = round(a["train_frames"] / n_train, 4)
        a["pr_share_within_family"] = round(a["pr_train_frames"] / a["train_frames"], 4)
        for k, s in RUN_SAMPLES.items():
            a[f"draws_{k}"] = round(s * a["train_frames"] / n_train)
            a[f"draws_pr_{k}"] = round(s * a["pr_train_frames"] / n_train)
    with open(OUT / "data_by_family.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frows[0]))
        w.writeheader()
        w.writerows(frows)
    tot = lambda k: sum(r[k] for r in rows)  # noqa: E731
    print(f"variations {len(rows)}  episodes {tot('episodes')}  frames {tot('frames')} (meta {tot('meta_frames')})  "
          f"usable {tot('usable_frames')}  train {tot('train_frames')} frames / {tot('train_episodes')} episodes  "
          f"held-out {tot('val_frames')} frames / {tot('val_episodes')} episodes")
    print(f"passes over the training frames: 1M = {1e6 / n_train:.2f}, 3M = {3e6 / n_train:.2f}")
    by_layout = {}
    for r in rows:
        by_layout[r["layout"]] = by_layout.get(r["layout"], 0) + r["train_frames"]
    print("training share by layout:", {k: f"{v / n_train:.1%}" for k, v in by_layout.items()})
    for a in frows:
        print(f"{a['family']:<24} eps {a['episodes']:4d} frames {a['frames']:6d} train {a['train_frames']:6d} "
              f"({a['share_of_training']:.1%})  eval-layout frames {a['pr_train_frames']:6d} "
              f"({a['pr_share_within_family']:.0%} of family)  draws 3M {a['draws_3M']:7d}, eval-layout {a['draws_pr_3M']:7d}")


if __name__ == "__main__":
    main()


def still_frames(actions_root=Path.home() / "data/learnrl/reports/e2e/cache_actions"):
    """Share of training frames the 1st-place solution would drop as 'static' (its dataset.py _future_motion):
    max over the next 30 commanded steps of |dpos_L| + |dpos_R| + 0.1 (|drot_L| + |drot_R|) summed from now, weight
    0 below 1 mm, linear to 1 at 4 mm, gripper toggles count as motion. Our cached chunks are cumulative relative poses
    (rotation composed rather than summed, a negligible difference at these sizes) and start at the next action, the
    same anchor the solution uses with shift = 1."""
    dirs = sorted(d for d in ROOT.iterdir() if (d / "meta.json").exists())
    tot_w, tot_n, zero, by_fam = 0.0, 0, 0, {}
    ep_all = [np.load(d / "episode.npy") for d in dirs]
    var = np.concatenate([np.full(len(e), i, np.int16) for i, e in enumerate(ep_all)])
    key = var.astype(np.int64) * 100_000 + np.concatenate(ep_all)
    uniq, inv = np.unique(key, return_inverse=True)
    is_val = ((np.arange(len(uniq)) % 20) == 10)[inv]
    off = 0
    for d, ep in zip(dirs, ep_all):
        a = np.load(actions_root / d.name / "actions.npy", mmap_mode="r")
        pad = np.load(d / "pad.npy")
        n = len(ep)
        train = ~is_val[off: off + n] & ~pad.all(1)
        off += n
        a = np.asarray(a[train], np.float64)
        p = pad[train]
        m = (np.linalg.norm(a[..., 0:3], axis=-1) + np.linalg.norm(a[..., 6:9], axis=-1)
             + 0.1 * (np.linalg.norm(a[..., 3:6], axis=-1) + np.linalg.norm(a[..., 9:12], axis=-1)))
        m = np.where(p, 0.0, m).max(1)
        g = a[..., 12:14] > 0.5
        toggled = ((g != g[:, :1]) & ~p[..., None]).any((1, 2))
        m = np.where(toggled, np.inf, m)
        w = np.clip((m - 0.001) / 0.003, 0.0, 1.0)
        fam = split_name(d.name)[0]
        f = by_fam.setdefault(fam, [0.0, 0, 0])
        f[0] += w.sum(); f[1] += len(w); f[2] += int((w == 0).sum())
        tot_w += w.sum(); tot_n += len(w); zero += int((w == 0).sum())
    print(f"still frames (weight 0): {zero / tot_n:.1%} of training frames; mean weight {tot_w / tot_n:.3f}")
    for fam, (sw, n, z) in sorted(by_fam.items(), key=lambda kv: -kv[1][2] / kv[1][1]):
        print(f"  {fam:<24} weight-0 {z / n:.1%}  mean weight {sw / n:.3f}")
