"""The lever-study ledger: every arm against ONE baseline, E(a), on the scenes both played (CPU, system python3 -I).

    python3 -I ledger.py            # syncs missing runs from $ROBORL_S3/vla/{eval,runs}/, writes CSVs + figures

The baseline is E(a): the nano VLA trained for 1M samples (2.6 passes over the 388,443 training frames) with a
learning-rate schedule that ends at 1M. Every arm differs from it in one choice (ARMS below says which), and every
difference on the page is taken against it, so all arms sit on one axis. Comparisons are paired: only (task, seed)
scenes both runs played count. The change in success and in stage progress gets a 95% bootstrap interval that
resamples scenes within each task (paired.py's `boot`); the success change also an exact McNemar p on the scenes where
the two disagree. Absolute success has a Wilson interval. The noise floor (the same 3M policy evaluated twice) is
reported beside the arms, not as an arm: it is how much two runs of one policy disagree.

Writes to ~/data/learnrl/reports/levers/:
  ledger.csv           one row per arm: absolute success and progress, change vs E(a), interval, discordant scenes, p
  ledger_by_task.csv   the same per task (40 scenes per task where both ran 320; 20 on the pilot's 160)
  fig_levers.png       change in success vs E(a), overall, with the noise floor
  fig_levers_by_task.png  the same per task
  fig_selection.png    closed-loop success vs the held-out metrics logged during training (which offline number
                       tracks success?)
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
BASE = dict(arm="E(a) 1M, full schedule", lever="baseline", run="nano_ea_1M_cos_eval40",
            train=("nano_ea_1M_cos", 1_000_000), desc="1M samples (2.6 passes), learning rate annealed to its floor at 1M")
# (arm, lever family, eval run, (training run, samples at the evaluated checkpoint), what differs from E(a))
ARMS = [
    ("1M, schedule not finished", "schedule", "nano_bc1_1M", ("nano_bc1", 1_000_000),
     "pilot's 1M checkpoint: same samples, but the schedule was set for 3M, so lr is still 78% of peak"),
    ("3M, 3x the passes", "passes", "nano_bc1_3M_eval40", ("nano_bc1", 3_000_000),
     "3M samples (7.7 passes), schedule ends at 3M (the re-run on 320 scenes)"),
    ("E(b) 6M, 6x the passes", "passes", "nano_eb_6M_cos_eval40", ("nano_eb_6M_cos", 6_000_000),
     "6M samples (15.4 passes), schedule ends at 6M"),
    ("E(c) 1st-place sampler", "data mix", "nano_ec_1M_winner_eval40", ("nano_ec_1M_winner", 1_000_000),
     "eval layout x2, task balance frames^-0.5, post-success frames dropped"),
]
NOISE = dict(arm="noise floor: 3M twice", run_a="nano_bc1_3M", run_b="nano_bc1_3M_eval40")
FAMILIES = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
            "PickSingleBookFromTable", "RotateValve")
SHORT = {"PickSingleBookFromTable": "PickSingleBook", "StackSingleBookShelf": "StackBookShelf"}
# validated with the dataviz skill's validate_palette.js (light surface): all checks pass
COLOURS = {"schedule": "#2a6fdb", "passes": "#7b4fd6", "data mix": "#0a9384", "inference": "#c2410c",
           "baseline": "#1f2328", "noise": "#8a919c"}
INK, GREY = "#1f2328", "#8a919c"
LABEL = {"E(a) 1M, full schedule": "E(a) 1M", "1M, schedule not finished": "1M, lr not annealed", "3M, 3x the passes": "3M",
         "E(b) 6M, 6x the passes": "E(b) 6M", "E(c) 1st-place sampler": "E(c) sampler"}


def s3_get(key: str, dest: Path) -> bool:
    s3 = os.environ.get("ROBORL_S3")
    if dest.exists():
        return True
    if not s3:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "cp", "--quiet", f"{s3}/{key}", str(dest)], capture_output=True)
    return dest.exists()


def load(run):
    f = EVAL / run / "episodes.jsonl"
    if not s3_get(f"vla/eval/{run}/episodes.jsonl", f):
        return None
    for name in ("summary.json", "status.json"):
        s3_get(f"vla/eval/{run}/{name}", f.parent / name)
    return {(e["family"], e["seed"]): e for e in map(json.loads, open(f))}


def train_metrics(run, samples):
    """The held-out row logged at `samples` (train.py's evaluate(): flow loss, and the error of sampled chunks)."""
    f = EVAL / f"{run}_metrics.jsonl"
    if not s3_get(f"vla/runs/{run}/metrics.jsonl", f):
        return None
    # the checkpoint row: train.py logs an evaluation at every 250k samples rounded down to whole batches (999,936)
    # and again at the very end (1,000,000), so take the last row within 0.1% of the target
    rows = [r for r in map(json.loads, open(f)) if "val_loss" in r and abs(r["samples"] - samples) <= 1e-3 * samples]
    return rows[-1] if rows else None


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def compare(A, B, families=FAMILIES):
    """B minus A on the scenes both played."""
    keys = sorted(set(A) & set(B))
    per = {f: [k for k in keys if k[0] == f] for f in families}
    ds = [[float(B[k]["success"]) - float(A[k]["success"]) for k in per[f]] for f in families]
    dp = [[B[k]["metrics"]["tp"] - A[k]["metrics"]["tp"] for k in per[f]] for f in families]
    sa = np.array([A[k]["success"] for k in keys], bool)
    sb = np.array([B[k]["success"] for k in keys], bool)
    lo, hi = boot(ds)
    plo, phi = boot(dp)
    flat = lambda xs: float(np.mean(np.concatenate([np.asarray(x, float) for x in xs if len(x)])))  # noqa: E731
    return dict(n_common=len(keys), ref_success=float(sa.mean()), arm_success=float(sb.mean()),
                d_success=flat(ds), d_lo=float(lo), d_hi=float(hi),
                only_ref=int((sa & ~sb).sum()), only_arm=int((~sa & sb).sum()),
                mcnemar_p=mcnemar((sa & ~sb).sum(), (~sa & sb).sum()),
                d_progress=flat(dp), dp_lo=float(plo), dp_hi=float(phi))


def absolute(E):
    k = sum(e["success"] for e in E.values())
    lo, hi = wilson(k, len(E))
    return dict(episodes=len(E), success=k / len(E), success_lo=lo, success_hi=hi,
                progress=float(np.mean([e["metrics"]["tp"] for e in E.values()])))


def main():
    base = load(BASE["run"])
    if base is None:
        sys.exit(f"baseline {BASE['run']} not found")
    rows, by_task = [], []
    rows.append(dict(arm=BASE["arm"], lever="baseline", run=BASE["run"], description=BASE["desc"], **absolute(base),
                     **(train_metrics(*BASE["train"]) or {})))
    print(f"{BASE['arm']:<30} {rows[0]['success']:.1%} of {rows[0]['episodes']}  (baseline)")
    for arm, lever, run, train, desc in ARMS:
        E = load(run)
        if E is None:
            print(f"{arm:<30} pending ({run})")
            continue
        row = dict(arm=arm, lever=lever, run=run, description=desc, **absolute(E), **compare(base, E),
                   **(train_metrics(*train) or {}))
        rows.append(row)
        for f in FAMILIES:
            c = compare({k: v for k, v in base.items() if k[0] == f}, {k: v for k, v in E.items() if k[0] == f}, (f,))
            by_task.append(dict(arm=arm, lever=lever, task=f, **c))
        print(f"{arm:<30} {row['success']:.1%} of {len(E)} [{row['success_lo']:.0%}, {row['success_hi']:.0%}]  "
              f"vs E(a): {row['d_success'] * 100:+.1f} pts [{row['d_lo'] * 100:+.1f}, {row['d_hi'] * 100:+.1f}] "
              f"on {row['n_common']} scenes (+{row['only_arm']}/-{row['only_ref']}, p={row['mcnemar_p']:.3f}); "
              f"progress {row['d_progress'] * 100:+.1f} [{row['dp_lo'] * 100:+.1f}, {row['dp_hi'] * 100:+.1f}]")
    A, B = load(NOISE["run_a"]), load(NOISE["run_b"])
    noise = dict(arm=NOISE["arm"], lever="noise", run=f"{NOISE['run_b']} vs {NOISE['run_a']}",
                 description="same 3M checkpoint, same scenes, new policy noise", **absolute(B), **compare(A, B))
    rows.append(noise)
    print(f"{noise['arm']:<30} {noise['d_success'] * 100:+.1f} pts [{noise['d_lo'] * 100:+.1f}, "
          f"{noise['d_hi'] * 100:+.1f}] on {noise['n_common']} scenes (+{noise['only_arm']}/-{noise['only_ref']})")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "ledger.csv", rows)
    write_csv(OUT / "ledger_by_task.csv", by_task)
    fig_overall([r for r in rows if "d_success" in r])
    fig_by_task(by_task)
    fig_selection([r for r in rows if "val_loss" in r])


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def style(plt):
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "xtick.color": INK, "ytick.color": INK})


def fig_overall(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    fig, ax = plt.subplots(figsize=(13, 1.4 + 0.8 * len(rows)), dpi=130)
    y = np.arange(len(rows))[::-1].astype(float)
    y[-1] -= 0.5  # the noise floor sits apart from the arms
    for yi, r in zip(y, rows):
        c = COLOURS.get(r["lever"], INK)
        ax.plot([r["d_lo"] * 100, r["d_hi"] * 100], [yi, yi], color=c, lw=2.4, alpha=0.65, solid_capstyle="round")
        ax.plot(r["d_success"] * 100, yi, "o", color=c, ms=10, mec="white", mew=2)
        ax.text(1.01, yi, f"{r['d_success'] * 100:+.1f} pts · {r['success']:.0%} absolute · {r['n_common']} scenes",
                transform=ax.get_yaxis_transform(), va="center", fontsize=12, color=INK)
    ax.axvline(0, color=GREY, lw=1.5)
    ax.set_yticks(y, [r["arm"] for r in rows])
    ax.set_xlabel("change in task success vs E(a) (percentage points; 95% interval over scenes; same scenes)")
    ax.set_title("Each lever against E(a) (1M samples, full schedule: 24% success)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_levers.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_levers.png")


def fig_by_task(by_task):
    if not by_task:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    arms = list(dict.fromkeys(r["arm"] for r in by_task))
    fig, ax = plt.subplots(figsize=(13, 9), dpi=130)
    gap = 0.8 / max(1, len(arms))
    for j, arm in enumerate(arms):
        rs = {r["task"]: r for r in by_task if r["arm"] == arm}
        for i, f in enumerate(FAMILIES):
            r = rs.get(f)
            if r is None or r["n_common"] == 0:
                continue
            yi = len(FAMILIES) - 1 - i + 0.4 - gap / 2 - j * gap
            c = COLOURS.get(r["lever"], INK)
            ax.plot([r["d_lo"] * 100, r["d_hi"] * 100], [yi, yi], color=c, lw=2.2, alpha=0.6, solid_capstyle="round")
            ax.plot(r["d_success"] * 100, yi, "o", color=c, ms=8, mec="white", mew=1.5,
                    label=arm if i == 0 else None)
    for i in range(len(FAMILIES) - 1):
        ax.axhline(i + 0.5, color="#e6e8eb", lw=1)
    ax.axvline(0, color=GREY, lw=1.5)
    ax.set_yticks(np.arange(len(FAMILIES))[::-1], [SHORT.get(f, f) for f in FAMILIES])
    ax.set_ylim(-0.6, len(FAMILIES) - 0.4)
    ax.set_xlabel("change in success vs E(a) on that task (percentage points; 95% interval; 20-40 scenes per task)")
    ax.set_title("Per task: each lever against E(a)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=len(arms), frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_levers_by_task.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_levers_by_task.png")


def fig_selection(rows):
    """Closed-loop success against two held-out numbers logged during training, one point per evaluated checkpoint."""
    if len(rows) < 3:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=130, sharey=True)
    for ax, key, label in ((axes[0], "val_loss", "held-out flow-matching loss (lower = better fit)"),
                           (axes[1], "pos_err_mm_step8", "held-out hand position error at action 8 (mm)")):
        for r in rows:
            c = COLOURS.get(r["lever"], INK)
            x = r[key]
            ax.plot([x, x], [r["success_lo"] * 100, r["success_hi"] * 100], color=c, lw=2.2, alpha=0.5)
            ax.plot(x, r["success"] * 100, "o", color=c, ms=10, mec="white", mew=2)
            ax.annotate(LABEL.get(r["arm"], r["arm"]), (x, r["success"] * 100),
                        xytext=(8, 6), textcoords="offset points", fontsize=11, color=INK)
        ax.set_xlabel(label)
        ax.invert_xaxis()  # better to the right in both panels
    axes[0].set_ylabel("closed-loop task success (%), 95% interval")
    fig.suptitle("Which offline number tracks success? Each point is one evaluated checkpoint (x axes reversed: "
                 "better to the right)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig_selection.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_selection.png")


if __name__ == "__main__":
    main()
