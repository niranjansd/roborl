"""Two eval runs of the pilot compared seed by seed (CPU only).

    python3 -I paired.py "<label A>=<episodes.jsonl>" "<label B>=<episodes.jsonl>" [--out DIR]

Both runs saw the same scenes (same seeds), so the comparison is paired: each seed is its own control, and what
matters is the seeds where the two runs disagree. Per task and overall:
  - the 2x2 table of outcomes (both succeed / only A / only B / neither) and an exact McNemar test on the
    disagreeing seeds (under "no difference" each disagreement is a fair coin);
  - the change in success rate and in task progress (share of the task's sub-goals ever reached, the `tp` metric),
    B minus A, with a 95% bootstrap interval that resamples seeds within each task.
Writes fig_pilot_paired.png and paired.csv into --out (default ~/data/learnrl/reports/vlapilot).
"""
import csv
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

OUT = Path.home() / "data/learnrl/reports/vlapilot"
FAMILIES = ("LiftPot", "LiftTray", "CubeHandover", "StackTwoBlocks", "PackBox", "RotateValve",
            "PickSingleBookFromTable", "StackSingleBookShelf")


def load(spec):
    label, path = spec.split("=", 1)
    return label, {(e["family"], e["seed"]): e for e in map(json.loads, open(path))}


def mcnemar(b, c):
    """Exact two-sided McNemar p: b, c = seeds where only A / only B succeeded."""
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot(diff_by_task, reps=10000, seed=0):
    """95% interval of the mean paired difference, resampling seeds within each task (keeps the task mix fixed)."""
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(d, float) for d in diff_by_task if len(d)]
    n = sum(len(a) for a in arrs)
    means = np.zeros(reps)
    for a in arrs:
        means += a[rng.integers(0, len(a), (reps, len(a)))].sum(1)
    means /= n
    return np.percentile(means, [2.5, 97.5])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else OUT
    (la, A), (lb, B) = load(args[0]), load(args[1])
    common = sorted(set(A) & set(B))
    rows = []
    for fam in FAMILIES + ("All tasks",):
        fams = FAMILIES if fam == "All tasks" else (fam,)
        per = {f: [k for k in common if k[0] == f] for f in fams}
        keys = [k for f in fams for k in per[f]]
        sa = np.array([A[k]["success"] for k in keys], bool)
        sb = np.array([B[k]["success"] for k in keys], bool)
        both, only_a, only_b, neither = (sa & sb).sum(), (sa & ~sb).sum(), (~sa & sb).sum(), (~sa & ~sb).sum()
        ds = [[float(B[k]["success"]) - float(A[k]["success"]) for k in per[f]] for f in fams]
        dp = [[B[k]["metrics"]["tp"] - A[k]["metrics"]["tp"] for k in per[f]] for f in fams]
        lo_s, hi_s = boot(ds)
        lo_p, hi_p = boot(dp)
        rows.append(dict(task=fam, n=len(keys), A=la, B=lb, succ_A=int(sa.sum()), succ_B=int(sb.sum()),
                         both=int(both), only_A=int(only_a), only_B=int(only_b), neither=int(neither),
                         mcnemar_p=round(mcnemar(only_a, only_b), 4),
                         d_success=round(float(np.mean(np.concatenate(ds))), 4), d_success_lo=round(lo_s, 4),
                         d_success_hi=round(hi_s, 4),
                         progress_A=round(float(np.mean([A[k]["metrics"]["tp"] for k in keys])), 4),
                         progress_B=round(float(np.mean([B[k]["metrics"]["tp"] for k in keys])), 4),
                         d_progress=round(float(np.mean(np.concatenate(dp))), 4), d_progress_lo=round(lo_p, 4),
                         d_progress_hi=round(hi_p, 4)))
    with open(out / "paired.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['task']:<24} n={r['n']:3d} {la} {r['succ_A']:3d}  {lb} {r['succ_B']:3d}  only {la} {r['only_A']:2d}  "
              f"only {lb} {r['only_B']:2d}  p={r['mcnemar_p']:.3f}  d_succ {r['d_success']:+.3f} "
              f"[{r['d_success_lo']:+.3f},{r['d_success_hi']:+.3f}]  progress {r['progress_A']:.2f}->{r['progress_B']:.2f} "
              f"d {r['d_progress']:+.3f} [{r['d_progress_lo']:+.3f},{r['d_progress_hi']:+.3f}]")
    figure(rows, la, lb, out)


def figure(rows, la, lb, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    INK, BLUE, GREY = "#1f2328", "#2a6fdb", "#8a919c"
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), dpi=130, sharey=True)
    y = np.arange(len(rows))[::-1]
    for a, key, title in ((ax[0], "success", f"Success rate, {lb} minus {la}"),
                          (ax[1], "progress", f"Task progress, {lb} minus {la}")):
        for yi, r in zip(y, rows):
            col = INK if r["task"] == "All tasks" else BLUE
            a.plot([r[f"d_{key}_lo"] * 100, r[f"d_{key}_hi"] * 100], [yi, yi], color=col, lw=2.2, alpha=0.6)
            a.plot(r[f"d_{key}"] * 100, yi, "o", color=col, ms=8)
        a.axvline(0, color=GREY, lw=1.5)
        a.set(title=title, xlabel="percentage points, 95% interval")
    ax[0].set_yticks(y, [f"{r['task']}  (+{r['only_B']} / −{r['only_A']})" for r in rows])
    ax[0].set_ylabel(f"(+ seeds only {lb} solved / − only {la})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "fig_pilot_paired.png", bbox_inches="tight", facecolor="white")
    print("wrote", out / "fig_pilot_paired.png")


if __name__ == "__main__":
    main()
