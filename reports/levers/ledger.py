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
  fig_headline.png     success of every checkpoint at its training length, under the learning-rate schedule it
                       followed, with the two paired changes that split the pilot's 1M -> 3M gain
  fig_levers_by_task.png  absolute success on each task, one dot per checkpoint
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
    ("1M, schedule not finished", "schedule", ("nano_bc1_1M_eval40", "nano_bc1_1M"), ("nano_bc1", 1_000_000),
     "pilot's 1M checkpoint: same samples, but the schedule was set for 3M, so lr is still 78% of peak"),
    ("3M, 3x the passes", "passes", "nano_bc1_3M_eval40", ("nano_bc1", 3_000_000),
     "3M samples (7.7 passes), schedule ends at 3M (the re-run on 320 scenes)"),
    ("E(b) 6M, 6x the passes", "passes", "nano_eb_6M_cos_eval40", ("nano_eb_6M_cos", 6_000_000),
     "6M samples (15.4 passes), schedule ends at 6M"),
    ("E(c) 1st-place sampler", "data mix", "nano_ec_1M_winner_eval40", ("nano_ec_1M_winner", 1_000_000),
     "eval layout x2, task balance frames^-0.5, post-success frames dropped"),
]
# the same checkpoint evaluated twice on the same scenes: how far two evaluations of one policy disagree
NOISE = [dict(arm="noise floor: 3M twice", run_a="nano_bc1_3M", run_b="nano_bc1_3M_eval40"),
         dict(arm="noise floor: 1M twice", run_a="nano_bc1_1M", run_b="nano_bc1_1M_eval40")]
FAMILIES = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
            "PickSingleBookFromTable", "RotateValve")
SHORT = {"PickSingleBookFromTable": "PickSingleBook", "StackSingleBookShelf": "StackBookShelf"}
WHAT = {"LiftPot": "lift a pot with both grippers", "LiftTray": "lift a tray with both grippers",
        "StackTwoBlocks": "put one cube on the other", "StackSingleBookShelf": "move a book onto a shelf",
        "CubeHandover": "pass an object between grippers", "PackBox": "close a box's two flaps",
        "PickSingleBookFromTable": "pick a book up off a table", "RotateValve": "turn two valves"}  # vla/common.py
# validated with the dataviz skill's validate_palette.js (light surface): all checks pass
COLOURS = {"schedule": "#2a6fdb", "passes": "#7b4fd6", "data mix": "#0a9384", "inference": "#c2410c",
           "baseline": "#1f2328", "noise": "#8a919c"}
INK, GREY = "#1f2328", "#8a919c"
# every figure names a checkpoint by what it is, so a figure reads without the page around it
NAME = {"E(a) 1M, full schedule": "E(a), the baseline: 1M samples, schedule ends at 1M",
        "1M, schedule not finished": "pilot run at 1M samples (learning rate still 78% of peak)",
        "3M, 3x the passes": "pilot run at 3M samples (end of its schedule)",
        "E(b) 6M, 6x the passes": "E(b): 6M samples, schedule ends at 6M",
        "E(c) 1st-place sampler": "E(c): as E(a), with the 1st-place solution's data sampling"}
SHORTNAME = {"E(a) 1M, full schedule": "E(a) baseline, 1M", "1M, schedule not finished": "pilot at 1M (lr still 78% of peak)",
             "3M, 3x the passes": "pilot at 3M", "E(b) 6M, 6x the passes": "E(b) 6M",
             "E(c) 1st-place sampler": "E(c) 1M, 1st-place data mix"}
# one colour per checkpoint, the same in every figure (validated with the dataviz skill's validate_palette.js)
CKPT_COLOUR = {"E(a) 1M, full schedule": INK, "1M, schedule not finished": "#2a6fdb", "3M, 3x the passes": "#7b4fd6",
               "E(b) 6M, 6x the passes": "#c2410c", "E(c) 1st-place sampler": "#0a9384"}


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
        runs = run if isinstance(run, tuple) else (run,)  # first one found wins
        E, run = next(((x, r) for r in runs if (x := load(r)) is not None), (None, runs[-1]))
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
    for nz in NOISE:
        A, B = load(nz["run_a"]), load(nz["run_b"])
        if A is None or B is None:
            continue
        noise = dict(arm=nz["arm"], lever="noise", run=f"{nz['run_b']} vs {nz['run_a']}",
                     description="same checkpoint, same scenes, new policy noise", **absolute(B), **compare(A, B))
        rows.append(noise)
        print(f"{noise['arm']:<30} {noise['ref_success']:.1%} then {noise['arm_success']:.1%}: "
              f"{noise['d_success'] * 100:+.1f} pts [{noise['d_lo'] * 100:+.1f}, {noise['d_hi'] * 100:+.1f}] on "
              f"{noise['n_common']} scenes (+{noise['only_arm']}/-{noise['only_ref']}); outcome flips on "
              f"{(noise['only_arm'] + noise['only_ref']) / noise['n_common']:.0%} of scenes")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "ledger.csv", rows)
    write_csv(OUT / "ledger_by_task.csv", by_task)
    fig_headline([r for r in rows if r["lever"] != "noise"])
    fig_by_task(by_task, base, rows)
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


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    return plt


TRAIN = {BASE["arm"]: BASE["train"], **{a[0]: a[3] for a in ARMS}}
RUN_LINE = {  # the learning-rate schedule of each training run, as the headline's top panel names it
    "nano_bc1": ("pilot run: schedule set for 3M samples", GREY, "-"),
    "nano_ea_1M_cos": ("E(a): schedule set for 1M samples", INK, "-"),
    "nano_ec_1M_winner": ("E(c): the same schedule as E(a)", "#0a9384", (0, (4, 3))),
    "nano_eb_6M_cos": ("E(b): schedule set for 6M samples", "#c2410c", "-"),
}
X_NUDGE = {"1M, schedule not finished": -0.09, "E(c) 1st-place sampler": +0.09}  # three checkpoints share x = 1M
SETUP = ("Policy: a 99M-parameter action head on a frozen 256M vision-language model, trained by imitation on 3,060 "
         "human demos (388,443 frames) of 8 two-arm tasks.\nTest: the same 320 simulated scenes for every checkpoint "
         "(8 tasks × 40 random object layouts); success = the task's official success flag.")


def lr_curve(run):
    f = EVAL / f"{run}_metrics.jsonl"
    rows = [r for r in map(json.loads, open(f)) if "lr" in r] if f.exists() else []
    return np.array([0] + [r["samples"] for r in rows]) / 1e6, np.array([0] + [r["lr"] for r in rows]) / 1e-4 * 100


def fig_headline(rows):
    """Success of every checkpoint at its training length (bottom) under the learning-rate schedule it followed (top)."""
    plt = _plt()
    by = {r["arm"]: r for r in rows}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 11), dpi=130, sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 2.2], hspace=0.32))
    xmax = max(TRAIN[a][1] for a in by) / 1e6 + 0.45
    # A. learning-rate schedules
    for run in dict.fromkeys(TRAIN[a][0] for a in by):
        label, c, ls = RUN_LINE[run]
        x, y = lr_curve(run)
        a1.plot(x, y, color=c, lw=2.4 if run != "nano_ec_1M_winner" else 2.0, ls=ls, label=label)
    for arm, r in by.items():
        run, n = TRAIN[arm]
        x, y = lr_curve(run)
        big = arm == BASE["arm"]  # E(c) sits on the same spot: draw E(a) larger underneath
        a1.plot(n / 1e6, np.interp(n / 1e6, x, y), "o", color=CKPT_COLOUR[arm], ms=15 if big else 9, mec="white",
                mew=2, zorder=4 if big else 5)
    a1.annotate("pilot's 1M checkpoint: learning\nrate still 78% of peak", (1.0, 78),
                xytext=(1.2, 98), fontsize=12, color=INK, va="top",
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
    a1.annotate("E(a) and E(c) end at 1M with the\nlearning rate decayed to its floor", (1.0, 2.5),
                xytext=(1.25, 42), fontsize=12, color=INK, va="top",
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.4))
    a1.set_ylim(0, 108)
    a1.set_yticks([0, 50, 100])
    a1.set_ylabel("learning rate\n(% of peak, 1e-4)")
    a1.legend(loc="upper right", frameon=False, fontsize=12)
    a1.set_title("A · The learning-rate schedule each run followed: a short warm-up, then a cosine decay that reaches "
                 "its floor\n     at the run's last sample. Dots: the checkpoints scored in B, in the same colours.", loc="left",
                 fontsize=13)
    # B. success of each checkpoint
    ea = by[BASE["arm"]]
    a2.axhline(ea["success"] * 100, color=GREY, lw=1.3, ls=(0, (5, 4)), zorder=0)
    a2.text(xmax - 0.02, ea["success"] * 100 + 0.8, f"baseline E(a): {ea['success']:.1%}", ha="right", va="bottom",
            fontsize=12, color=INK)
    pos = {}
    for arm, r in by.items():
        x = TRAIN[arm][1] / 1e6 + X_NUDGE.get(arm, 0)
        y = r["success"] * 100
        pos[arm] = (x, y)
        c = CKPT_COLOUR[arm]
        a2.plot([x, x], [r["success_lo"] * 100, r["success_hi"] * 100], color=c, lw=2.4, alpha=0.55,
                solid_capstyle="round")
        a2.plot(x, y, "o", color=c, ms=12, mec="white", mew=2, zorder=5)
    labels = {  # (text, offset in points, ha)
        BASE["arm"]: ("E(a), the baseline:\n1M samples,\nschedule ends at 1M\n{s}", (-34, 44), "right"),
        "1M, schedule not finished": ("pilot run, checkpoint at 1M samples\n(schedule set for 3M, so the learning "
                                      "rate is still 78% of peak)\n{s}", (30, -62), "left"),
        "E(c) 1st-place sampler": ("E(c): as E(a), but trained on the\n1st-place solution's data sampling\n{s}"
                                   "\nvs E(a): {d}, within noise", (30, 64), "left"),
        "3M, 3x the passes": ("pilot run at 3M samples\n(end of its schedule)\n{s}", (-26, 34), "right"),
        "E(b) 6M, 6x the passes": ("E(b): 6M samples,\nschedule ends at 6M\n{s}", (-26, 34), "right"),
    }
    for arm, (x, y) in pos.items():
        text, off, ha = labels[arm]
        r = by[arm]
        d = (f"{r['d_success'] * 100:+.1f} [{r['d_lo'] * 100:+.1f}, {r['d_hi'] * 100:+.1f}]"
             if "d_success" in r else "")
        txt = text.format(s=f"{r['success']:.1%}  ·  {r['episodes']} scenes", d=d)
        a2.annotate(txt, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=12,
                    color=INK, arrowprops=dict(arrowstyle="-", color=CKPT_COLOUR[arm], lw=1.2, alpha=0.8))

    def delta(a_from, a_to, text, at):
        (x0, y0), (x1, y1) = pos[a_from], pos[a_to]
        a2.annotate("", (x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2.0,
                    shrinkA=9, shrinkB=9, mutation_scale=18))
        a2.text(*at, text, ha="center", va="center", fontsize=12.5, color=INK, fontweight="bold")

    mid = by.get("1M, schedule not finished")
    if mid:  # the arm is "mid minus E(a)"; the arrow runs from mid to E(a), so the sign flips
        note = (f"\non the {mid['n_common']} scenes\nboth played (E(a):\n{mid['ref_success']:.1%} there)"
                if mid["n_common"] < ea["episodes"] else "")
        delta("1M, schedule not finished", BASE["arm"],
              f"finishing the schedule\n(same samples,\nsame order):\n{-mid['d_success'] * 100:+.1f} points "
              f"[{-mid['d_hi'] * 100:+.1f}, {-mid['d_lo'] * 100:+.1f}]" + note, (0.43, 16.5 if note else 18.5))
    p3 = by.get("3M, 3x the passes")
    if p3:
        delta(BASE["arm"], "3M, 3x the passes",
              f"3× the passes over the data,\nboth schedules finished:\n{p3['d_success'] * 100:+.1f} points "
              f"[{p3['d_lo'] * 100:+.1f}, {p3['d_hi'] * 100:+.1f}]", ((pos[BASE["arm"]][0] + pos["3M, 3x the passes"][0]) / 2, 19.5))
    a2.set_xlim(0, xmax)
    a2.set_ylim(0, max(r["success_hi"] for r in rows) * 100 + 12)
    a2.set_ylabel("task success on the test scenes (%)")
    a2.set_xlabel("training samples seen, millions  (1M samples = 2.6 passes over the 388,443 training frames)")
    a2.set_title("B · Task success of each checkpoint (vertical line: 95% interval). Bold: change between two "
                 "checkpoints,\n     paired on the scenes both played, with its 95% interval. The three 1M checkpoints "
                 "are spread sideways\n     so they do not overlap.", loc="left", fontsize=13)
    fig.suptitle("Small robot policy: how long it trained and how its learning rate was scheduled, against task success",
                 x=0.01, y=0.995, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.01, 0.955, SETUP, ha="left", va="top", fontsize=12, color=INK)
    fig.subplots_adjust(top=0.865)
    fig.savefig(OUT / "fig_headline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_headline.png")


def fig_by_task(by_task, base, rows):
    """Absolute success on each task, one dot per checkpoint, every checkpoint on the scenes it played."""
    plt = _plt()
    loaded = {BASE["arm"]: base}
    for arm, _, run, _, _ in ARMS:
        r = next((x for x in rows if x["arm"] == arm), None)
        if r is not None:
            loaded[arm] = load(r["run"])
    order = [a for a in (BASE["arm"], "1M, schedule not finished", "E(c) 1st-place sampler", "3M, 3x the passes",
                         "E(b) 6M, 6x the passes") if a in loaded]
    fig, ax = plt.subplots(figsize=(13, 11), dpi=130)
    gap = 0.8 / len(order)
    for j, arm in enumerate(order):
        E = loaded[arm]
        for i, f in enumerate(FAMILIES):
            eps = [e for (fam, _), e in E.items() if fam == f]
            k, n = sum(e["success"] for e in eps), len(eps)
            lo, hi = wilson(k, n)
            yi = len(FAMILIES) - 1 - i + 0.4 - gap / 2 - j * gap
            c = CKPT_COLOUR[arm]
            ax.plot([lo * 100, hi * 100], [yi, yi], color=c, lw=2.2, alpha=0.45, solid_capstyle="round")
            ax.plot(k / n * 100, yi, "o", color=c, ms=9 if arm != BASE["arm"] else 10, mec="white", mew=1.5,
                    label=f"{NAME[arm]}  ({len(E)} scenes)" if i == 0 else None, zorder=5)
            if f == "CubeHandover" and arm == BASE["arm"]:
                ax.annotate(f"E(a) succeeds on {k} of {n} CubeHandover scenes;\nevery other checkpoint on 22-30%",
                            (k / n * 100, yi), xytext=(48, yi + 0.1), textcoords="data", fontsize=12,
                            color=INK, va="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    for i in range(len(FAMILIES) - 1):
        ax.axhline(i + 0.5, color="#e6e8eb", lw=1)
    ax.set_yticks(np.arange(len(FAMILIES))[::-1], [f"{SHORT.get(f, f)}\n{WHAT[f]}" for f in FAMILIES], fontsize=12)
    ax.set_ylim(-0.6, len(FAMILIES) - 0.4)
    ax.set_xlim(-2, 100)
    ax.set_xlabel("success on that task (%): one dot per checkpoint, line = 95% interval "
                  "(40 test scenes per task, 20 for a 160-scene run)")
    ax.set_title("Success on each of the 8 tasks, for each trained checkpoint (number of test scenes in the legend)\n"
                 "With 40 scenes per task, a difference under ~20 points is within noise.", loc="left", fontsize=13)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.075), ncol=1, frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_levers_by_task.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_levers_by_task.png")


def fig_selection(rows):
    """Closed-loop success against two held-out numbers logged during training, one point per evaluated checkpoint."""
    if len(rows) < 3:
        return
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), dpi=130, sharey=True)
    panels = ((axes[0], "val_loss", "held-out flow-matching loss\n(the training objective, on held-out frames)",
               "held-out flow-matching loss does not track success"),
              (axes[1], "pos_err_mm_step8", "held-out hand-position error of a generated chunk\nat its 8th action, mm "
               "(mean of both hands)", "held-out position error ranks them in success order"))
    for ax, key, label, title in panels:
        for r in rows:
            c = CKPT_COLOUR.get(r["arm"], INK)
            x = r[key]
            ax.plot([x, x], [r["success_lo"] * 100, r["success_hi"] * 100], color=c, lw=2.2, alpha=0.5)
            ax.plot(x, r["success"] * 100, "o", color=c, ms=11, mec="white", mew=2)
            # labels sit clear of the neighbouring checkpoint's interval: E(c) and E(a) are close on both axes
            left = (key, r["arm"]) in {("val_loss", "E(c) 1st-place sampler"), ("pos_err_mm_step8", BASE["arm"])}
            ax.annotate(SHORTNAME[r["arm"]], (x, r["success"] * 100), xytext=(-10 if left else 10, 0),
                        textcoords="offset points", fontsize=12, color=INK, va="center",
                        ha="right" if left else "left")
        ax.set_xlabel(label + "\n← worse          better →")
        ax.set_title(title, loc="left", fontsize=13)
        ax.invert_xaxis()  # better to the right in both panels
        ax.margins(x=0.25)
    axes[0].set_ylabel("task success on the test scenes (%)\n95% interval")
    fig.suptitle("Can a number measured on held-out demos during training pick the best checkpoint, without running "
                 "the robot?\nEach dot is one trained checkpoint; both numbers use the same 19,655 frames from 153 "
                 "demos the model never trained on.", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig_selection.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_selection.png")


if __name__ == "__main__":
    main()
