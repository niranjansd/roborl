"""The lever-study ledger: every arm against its reference, on the scenes both played (CPU, system python3 -I).

    python3 -I ledger.py            # syncs missing eval runs from $ROBORL_S3/vla/eval/, writes ledger.csv + figure

ARMS below is the study's registry: one row per arm, with the eval run that scored it and the arm it is compared
with. Each comparison is paired: only (task, seed) scenes both runs played count; the change in success and in stage
progress gets a 95% bootstrap interval that resamples scenes within each task (paired.py's `boot`), and the success
change an exact McNemar p on the scenes where the two disagree. Absolute success is reported with a Wilson interval.
Writes ~/data/learnrl/reports/levers/ledger.csv and fig_levers.png.
"""
import csv
import json
import os
import subprocess
import sys
from math import sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlapilot"))
from paired import boot, mcnemar  # noqa: E402

EVAL = Path.home() / "data/learnrl/vla_eval"
OUT = Path.home() / "data/learnrl/reports/levers"
# (arm, lever family, eval run, reference arm or None, one-line description)
ARMS = [
    ("nano 3M", "reference", "nano_bc1_3M", None, "pilot: 3M samples, 7.7 passes, schedule ends at 3M"),
    ("nano 3M rerun", "noise floor", "nano_bc1_3M_eval40", "nano 3M", "same checkpoint, same scenes, new policy noise"),
    ("nano 1M (mid-schedule)", "schedule", "nano_bc1_1M", "nano 3M", "pilot's 1M checkpoint, lr still at 78% of peak"),
    ("E(a) 1M full schedule", "schedule", "nano_ea_1M_cos_eval40", "nano 3M rerun", "1M samples, schedule ends at 1M"),
    ("E(b) 6M", "scale", "nano_eb_6M_cos_eval40", "nano 3M rerun", "6M samples, 15.4 passes"),
    ("E(c) 1st-place sampler", "data mix", "nano_ec_1M_winner_eval40", "E(a) 1M full schedule",
     "E(a) + eval layout x2, task balance 0.5, post-success trim"),
]
FAMILIES = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
            "PickSingleBookFromTable", "RotateValve")


def sync(run: str) -> Path | None:
    f = EVAL / run / "episodes.jsonl"
    if f.exists():
        return f
    s3 = os.environ.get("ROBORL_S3")
    if not s3:
        return None
    f.parent.mkdir(parents=True, exist_ok=True)
    for name in ("episodes.jsonl", "summary.json", "status.json"):
        subprocess.run(["aws", "s3", "cp", "--quiet", f"{s3}/vla/eval/{run}/{name}", str(f.parent / name)],
                       capture_output=True)
    return f if f.exists() else None


def load(run):
    f = sync(run)
    return None if f is None else {(e["family"], e["seed"]): e for e in map(json.loads, open(f))}


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def compare(A, B):
    keys = sorted(set(A) & set(B))
    per = {f: [k for k in keys if k[0] == f] for f in FAMILIES}
    ds = [[float(B[k]["success"]) - float(A[k]["success"]) for k in per[f]] for f in FAMILIES]
    dp = [[B[k]["metrics"]["tp"] - A[k]["metrics"]["tp"] for k in per[f]] for f in FAMILIES]
    sa = np.array([A[k]["success"] for k in keys], bool)
    sb = np.array([B[k]["success"] for k in keys], bool)
    lo, hi = boot(ds)
    plo, phi = boot(dp)
    flat = lambda xs: float(np.mean(np.concatenate([np.asarray(x, float) for x in xs if len(x)])))  # noqa: E731
    return dict(n_common=len(keys), d_success=flat(ds), d_lo=float(lo), d_hi=float(hi),
                only_ref=int((sa & ~sb).sum()), only_arm=int((~sa & sb).sum()),
                mcnemar_p=mcnemar((sa & ~sb).sum(), (~sa & sb).sum()),
                d_progress=flat(dp), dp_lo=float(plo), dp_hi=float(phi))


def main():
    runs = {a: load(r) for a, _, r, _, _ in ARMS}
    rows = []
    for arm, fam, run, ref, desc in ARMS:
        E = runs[arm]
        if E is None:
            print(f"{arm:<26} pending ({run})")
            continue
        k = sum(e["success"] for e in E.values())
        lo, hi = wilson(k, len(E))
        row = dict(arm=arm, lever=fam, run=run, reference=ref or "", description=desc, episodes=len(E),
                   success=k / len(E), success_lo=lo, success_hi=hi,
                   progress=float(np.mean([e["metrics"]["tp"] for e in E.values()])))
        if ref and runs.get(ref) is not None:
            row.update(compare(runs[ref], E))
        rows.append(row)
        extra = (f"  vs {ref}: {row['d_success'] * 100:+.1f} pts [{row['d_lo'] * 100:+.1f}, {row['d_hi'] * 100:+.1f}] "
                 f"on {row['n_common']} scenes (+{row['only_arm']}/-{row['only_ref']}, p={row['mcnemar_p']:.3f})"
                 if "d_success" in row else "")
        print(f"{arm:<26} {row['success']:.1%} of {len(E)} [{lo:.0%}, {hi:.0%}]{extra}")
    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99)
    with open(OUT / "ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    figure([r for r in rows if "d_success" in r])


def figure(rows):
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    INK, GREY = "#1f2328", "#8a919c"
    colours = {"noise floor": GREY, "schedule": "#2a6fdb", "scale": "#7b4fd6", "data mix": "#0f8a7e",
               "inference": "#c2410c", "rl": "#b8860b"}
    fig, ax = plt.subplots(figsize=(13, 1.2 + 0.75 * len(rows)), dpi=130)
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        c = colours.get(r["lever"].lower(), INK)
        ax.plot([r["d_lo"] * 100, r["d_hi"] * 100], [yi, yi], color=c, lw=2.4, alpha=0.6)
        ax.plot(r["d_success"] * 100, yi, "o", color=c, ms=10, mec="white", mew=2)
        ax.text(1.02, yi, f"{r['success']:.0%} absolute · vs {r['reference']}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=11.5, color=INK)
    ax.axvline(0, color=GREY, lw=1.5)
    ax.set_yticks(y, [r["arm"] for r in rows])
    ax.set_xlabel("change in success vs the arm's reference (percentage points, 95% interval, same scenes)")
    ax.set_title("Lever study: each arm against its reference", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_levers.png", bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "fig_levers.png")


if __name__ == "__main__":
    main()
