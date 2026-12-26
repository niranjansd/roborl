"""Why BC with the scripted demos lost the book tasks: who starts with a gripper closed?

For each source, the share of the first 40 steps of an episode in which at least one gripper is commanded closed
(action dims 12, 13 = 1), per task:
- training data: the human-demo cache (v1_micro16) and the scripted cache (v1_micro16_scripted), PositionAndOrientation;
- test behaviour: the 320-scene evaluations of PT 6M and of BC with the scripted demos (their rollout stores).
Also the paired success split into the two book tasks and the other six.

    python3 -I checks/gripper_start.py      (research-training python: numpy, scipy; aws CLI for the small arrays)

Only the small arrays are fetched (actions, episode and frame indices; no features, no images) into
$ROBORL_DATA/reports/roadmap/winner_small/checks/data/. Writes checks/gripper_start.txt.
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROBORL = Path.home() / "code" / "learnrl" / "roborl"
ENV = dict(ln.split("=", 1) for ln in (ROBORL / ".env").read_text().splitlines() if "=" in ln and not ln.startswith("#"))
S3 = ENV["ROBORL_S3"].strip('"').rstrip("/")
PROFILE = ENV.get("ROBORL_AWS_PROFILE", "default").strip('"')
DATA = Path(os.environ.get("ROBORL_DATA", Path.home() / "data" / "learnrl"))
OUT = DATA / "reports" / "roadmap" / "winner_small" / "checks"  # by absolute path, as the other scripts
CACHE = OUT / "data"
FAMS = ["PickSingleBookFromTable", "StackSingleBookShelf", "CubeHandover", "LiftPot", "LiftTray", "PackBox",
        "RotateValve", "StackTwoBlocks"]
BOOKS = {"PickSingleBookFromTable", "StackSingleBookShelf"}
EVALS = {"PT 6M (test)": "smolvla_pt_6M_cos_eval40", "PT 6M + scripted (test)": "smolvla_pt_6M_cos_scripted_eval40"}
FIRST = 40


def aws_cp(src, dst, recursive_include=None):
    if dst.exists() and not recursive_include:
        return
    cmd = ["aws", "--profile", PROFILE, "s3"]
    if recursive_include:
        cmd += ["sync", "--only-show-errors", src, str(dst), "--exclude", "*"] + \
            sum([["--include", p] for p in recursive_include], [])
    else:
        cmd += ["cp", "--only-show-errors", src, str(dst)]
    subprocess.run(cmd, check=True)


def training(src):
    out = {}
    for f in FAMS:
        d = CACHE / src / f
        d.mkdir(parents=True, exist_ok=True)
        for a in ("actions.npy", "frame.npy"):
            aws_cp(f"{S3}/vla/cache/{src}/{f}PositionAndOrientation/{a}", d / a)
        g = np.load(d / "actions.npy", mmap_mode="r")[:, 0, 12:14]
        early = np.load(d / "frame.npy") < FIRST
        out[f] = float(np.asarray(g[early]).max(1).mean())
    return out


def test(run):
    vals = {f: [] for f in FAMS}
    for w in ("w00", "w01", "w02"):
        d = CACHE / run / w
        if not (d / "episodes.json").exists():
            aws_cp(f"{S3}/vla/eval/{run}/stores/{w}/", d, ["episodes.json", "arrays/actions.npy",
                                                           "arrays/episode_index.npy", "arrays/frame_index.npy"])
        eps = json.loads((d / "episodes.json").read_text())
        a = np.load(d / "arrays" / "actions.npy")
        ei, fi = np.load(d / "arrays" / "episode_index.npy"), np.load(d / "arrays" / "frame_index.npy")
        for k, e in enumerate(eps):
            idx = np.where(ei == k)[0]
            idx = idx[np.argsort(fi[idx])][:FIRST]
            vals[e["family"]].append(a[idx][:, 12:14].max(1).mean())
    return {f: float(np.mean(v)) for f, v in vals.items()}


def paired():
    def load(r):
        return {(e["family"], e["seed"]): bool(e["success"])
                for e in map(json.loads, open(DATA / "vla_eval" / r / "episodes.jsonl"))}
    A, B = load(EVALS["PT 6M (test)"]), load(EVALS["PT 6M + scripted (test)"])
    assert A.keys() == B.keys()
    lines = []
    for name, keep in (("the two book tasks", lambda f: f in BOOKS), ("the other six", lambda f: f not in BOOKS),
                       ("all eight", lambda f: True)):
        K = [k for k in A if keep(k[0])]
        a, b = np.array([A[k] for k in K]), np.array([B[k] for k in K])
        oa, ob = int((a & ~b).sum()), int((b & ~a).sum())
        d = b.astype(float) - a
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() * 100 for _ in range(10000)]
        p = binomtest(ob, oa + ob).pvalue if oa + ob else 1.0
        lines.append(f"{name:18s} scenes {len(K):3d}  PT 6M {a.mean() * 100:5.1f}%  +scripted {b.mean() * 100:5.1f}%  "
                     f"gap {d.mean() * 100:+5.1f} (95% bootstrap {np.percentile(bs, 2.5):+.1f} to "
                     f"{np.percentile(bs, 97.5):+.1f})  McNemar p {p:.4f}  solved only by PT {oa}, only by +scripted {ob}")
    return lines


def main():
    R = {"human demos (training)": training("v1_micro16"), "scripted demos (training)": training("v1_micro16_scripted")}
    R.update({k: test(r) for k, r in EVALS.items()})
    lines = [f"Share of the first {FIRST} steps with at least one gripper commanded closed",
             f"{'':24s}" + "".join(f"{k:>27s}" for k in R)]
    for f in FAMS:
        lines.append(f"{f:24s}" + "".join(f"{R[k][f]:>27.2f}" for k in R))
    lines += ["", "Success on the same 320 scenes, paired by scene"] + paired()
    text = "\n".join(lines) + "\n"
    (OUT / "gripper_start.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
