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
# Every arm differs from E(a) in one choice. group: "length" = how long it trained and whether the schedule finished
# (the headline), "recipe" = a change to the 1M recipe. runs: eval runs, the first one found wins. train: (training run,
# samples at the evaluated checkpoint, prefix of its held-out metrics: "ema_" for EMA weights). offset: samples the
# run started from (a cooldown branch of E(b)), so the checkpoint has seen offset + samples in total.
A = lambda arm, lever, runs, train, desc, group, offset=0: dict(  # noqa: E731
    arm=arm, lever=lever, runs=runs if isinstance(runs, tuple) else (runs,), train=train, desc=desc, group=group,
    offset=offset)
ARMS = [
    A("1M, schedule not finished", "schedule", ("nano_bc1_1M_eval40", "nano_bc1_1M"), ("nano_bc1", 1_000_000),
      "pilot's 1M checkpoint: same samples, but the schedule was set for 3M, so lr is still 78% of peak", "length"),
    A("2.4M, cooldown from E(b)", "passes", "nano_eb_cool2M_eval40", ("nano_eb_cool2M", 400_000),
      "E(b)'s 2M checkpoint (lr 77% of peak) + 0.4M samples of 1-sqrt cooldown to the floor", "length", 2_000_000),
    A("3M, 3x the passes", "passes", "nano_bc1_3M_eval40", ("nano_bc1", 3_000_000),
      "3M samples (7.7 passes), schedule ends at 3M (the re-run on 320 scenes)", "length"),
    A("4.8M, cooldown from E(b)", "passes", "nano_eb_cool4M_eval40", ("nano_eb_cool4M", 800_000),
      "E(b)'s 4M checkpoint (lr 27% of peak) + 0.8M samples of 1-sqrt cooldown to the floor", "length", 4_000_000),
    A("E(b) 6M, 6x the passes", "passes", "nano_eb_6M_cos_eval40", ("nano_eb_6M_cos", 6_000_000),
      "6M samples (15.4 passes), schedule ends at 6M", "length"),
    A("12M, 12x the passes", "passes", "nano_12M_cos_eval40", ("nano_12M_cos", 12_000_000),
      "12M samples (30.9 passes), schedule ends at 12M", "length"),
    A("E(a) again, new seed", "training noise", "nano_ea_1M_cos_s1_eval40", ("nano_ea_1M_cos_s1", 1_000_000),
      "the E(a) recipe with seed 1: new initialisation and data order", "recipe"),
    A("E(a) again, same seed", "training noise", "nano_ema_1M_eval40", ("nano_ema_1M", 1_000_000),
      "the raw weights of the EMA run: E(a)'s recipe and seed, so it differs only by GPU nondeterminism", "recipe"),
    A("EMA of weights", "averaging", "nano_ema_1M_ema_eval40", ("nano_ema_1M", 1_000_000, "ema_"),
      "the same run's exponential moving average of the weights, decay 0.999 (~1k steps)", "recipe"),
    A("Peak lr 3e-5", "learning rate", "nano_lr3e5_1M_eval40", ("nano_lr3e5_1M", 1_000_000),
      "peak learning rate 3e-5 instead of 1e-4 (floor 7.5e-7, the same 2.5% of peak)", "recipe"),
    A("Weight decay 0.5", "regularisation", "nano_wd05_1M_eval40", ("nano_wd05_1M", 1_000_000),
      "AdamW weight decay 0.5 instead of 0 (averaging timescale 1/(lr x wd) = 20k steps at peak)", "recipe"),
    A("E(c) 1st-place sampler", "data mix", "nano_ec_1M_winner_eval40", ("nano_ec_1M_winner", 1_000_000),
      "eval layout x2, task balance frames^-0.5, post-success frames dropped", "recipe"),
    A("Peak lr 3e-4", "learning rate", "nano_lr3e4_1M_eval40", ("nano_lr3e4_1M", 1_000_000),
      "peak learning rate 3e-4 instead of 1e-4 (floor 7.5e-6, the same 2.5% of peak)", "recipe"),
    A("E(c) again, new seed", "data mix", "nano_ec_1M_winner_s1_eval40", ("nano_ec_1M_winner_s1", 1_000_000),
      "the E(c) recipe with seed 1: new initialisation and data order", "recipe"),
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
        "12M, 12x the passes": "12M samples, schedule ends at 12M",
        "E(c) 1st-place sampler": "E(c): as E(a), with the 1st-place solution's data sampling",
        "2.4M, cooldown from E(b)": "E(b) at 2M + a cooldown: 2.4M samples, learning rate decayed to its end",
        "4.8M, cooldown from E(b)": "E(b) at 4M + a cooldown: 4.8M samples, learning rate decayed to its end",
        "E(a) again, new seed": "the E(a) recipe again with a new seed",
        "E(a) again, same seed": "the E(a) recipe again with the same seed",
        "EMA of weights": "E(a) recipe, evaluated with an average of its weights (EMA)",
        "Peak lr 3e-5": "E(a) recipe with peak learning rate 3e-5 instead of 1e-4",
        "Weight decay 0.5": "E(a) recipe with weight decay 0.5 instead of 0",
        "Peak lr 3e-4": "E(a) recipe with peak learning rate 3e-4 instead of 1e-4",
        "E(c) again, new seed": "the E(c) recipe again with a new seed"}
SHORTNAME = {"E(a) 1M, full schedule": "E(a) baseline, 1M", "1M, schedule not finished": "pilot at 1M\n(lr still 78% of peak)",
             "3M, 3x the passes": "pilot at 3M samples", "E(b) 6M, 6x the passes": "E(b), 6M samples",
             "12M, 12x the passes": "12M samples",
             "E(c) 1st-place sampler": "E(c) 1M, 1st-place data mix", "2.4M, cooldown from E(b)": "2.4M (cooldown)",
             "4.8M, cooldown from E(b)": "4.8M (cooldown)", "E(a) again, new seed": "E(a) new seed",
             "E(a) again, same seed": "E(a) same seed", "EMA of weights": "EMA of weights",
             "Peak lr 3e-5": "peak lr 3e-5", "Weight decay 0.5": "weight decay 0.5", "Peak lr 3e-4": "peak lr 3e-4",
             "E(c) again, new seed": "E(c) new seed"}
# one colour per checkpoint, the same in every figure (validated with the dataviz skill's validate_palette.js)
# colours mean a kind of checkpoint, not a run: ink = the baseline; blue = schedule not finished; purple = schedule
# finished after longer training; teal = a change to the 1M recipe; grey = the same recipe again (training noise)
PURPLE, TEAL, BLUE = "#7b4fd6", "#0a9384", "#2a6fdb"
CKPT_COLOUR = {"E(a) 1M, full schedule": INK, "1M, schedule not finished": BLUE, "3M, 3x the passes": PURPLE,
               "E(b) 6M, 6x the passes": PURPLE, "12M, 12x the passes": PURPLE, "2.4M, cooldown from E(b)": PURPLE, "4.8M, cooldown from E(b)": PURPLE,
               "E(c) 1st-place sampler": TEAL, "Peak lr 3e-5": TEAL, "Weight decay 0.5": TEAL, "EMA of weights": TEAL,
               "E(a) again, new seed": GREY, "E(a) again, same seed": GREY, "Peak lr 3e-4": TEAL,
               "E(c) again, new seed": TEAL}


def s3_get(key: str, dest: Path) -> bool:
    s3 = os.environ.get("ROBORL_S3")
    if dest.exists():
        return True
    if not s3:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    prof = os.environ.get("ROBORL_AWS_PROFILE")  # from roborl/.env, so the sync does not depend on the shell's AWS_PROFILE
    subprocess.run(["aws", "s3", "cp", "--quiet", f"{s3}/{key}", str(dest)] + (["--profile", prof] if prof else []),
                   capture_output=True)
    return dest.exists()


def load(run):
    f = EVAL / run / "episodes.jsonl"
    if not s3_get(f"vla/eval/{run}/episodes.jsonl", f):
        return None
    for name in ("summary.json", "status.json"):
        s3_get(f"vla/eval/{run}/{name}", f.parent / name)
    return {(e["family"], e["seed"]): e for e in map(json.loads, open(f))}


def train_metrics(run, samples, prefix=""):
    """The held-out row logged at `samples` (train.py's evaluate(): flow loss, and the error of sampled chunks); with
    prefix "ema_", the row's EMA-weight metrics under the plain names."""
    f = EVAL / f"{run}_metrics.jsonl"
    if not s3_get(f"vla/runs/{run}/metrics.jsonl", f):
        return None
    # the checkpoint row: train.py logs an evaluation at every 250k samples rounded down to whole batches (999,936)
    # and again at the very end (1,000,000), so take the last row within 0.1% of the target
    rows = [r for r in map(json.loads, open(f)) if prefix + "val_loss" in r and abs(r["samples"] - samples) <= 1e-3 * samples]
    if not rows:
        return None
    r = rows[-1]
    return {k[len(prefix):]: v for k, v in r.items() if k.startswith(prefix)} | {"samples": r["samples"]} if prefix else r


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
    rows.append(dict(arm=BASE["arm"], lever="baseline", group="both", run=BASE["run"], description=BASE["desc"],
                     **absolute(base), **(train_metrics(*BASE["train"]) or {})))
    print(f"{BASE['arm']:<30} {rows[0]['success']:.1%} of {rows[0]['episodes']}  (baseline)")
    for spec in ARMS:
        arm, lever, desc = spec["arm"], spec["lever"], spec["desc"]
        E, run = next(((x, r) for r in spec["runs"] if (x := load(r)) is not None), (None, spec["runs"][-1]))
        if E is None:
            print(f"{arm:<30} pending ({run})")
            continue
        tm = train_metrics(*spec["train"]) or {}
        tm.pop("samples", None)
        row = dict(arm=arm, lever=lever, group=spec["group"], run=run, description=desc, **absolute(E),
                   **compare(base, E), samples=spec["offset"] + spec["train"][1], **tm)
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
    length = [r for r in rows if r.get("group") in ("both", "length")]
    recipe = [r for r in rows if r.get("group") in ("both", "recipe")]
    longest = max((r for r in length if r["arm"] in ORDER[2:]), key=lambda r: r["samples"])
    unfinished = next((r for r in length if r["arm"] == ORDER[0]), None)
    fig_headline(length, "fig_headline.png", ORDER,
                 f"Training longer kept paying up to {longest['samples'] / 1e6:g}M samples "
                 f"({100 * longest['d_success']:+.1f} vs the baseline)"
                 + (f"; stopping mid-schedule cost {-100 * unfinished['d_success']:.1f}" if unfinished else ""))
    if len(recipe) > 1:
        rerun = any(r["arm"].startswith("E(a) again") for r in recipe)
        runs = [r["success"] for r in recipe if r["arm"] == BASE["arm"] or r["arm"].startswith("E(a) again")]
        moved = [r["arm"] for r in recipe if r["arm"] != BASE["arm"] and (r["d_lo"] > 0 or r["d_hi"] < 0)]
        title = (f"At 1M training samples, only {MOVED_NAME.get(moved[0], moved[0])} moves success beyond scoring noise"
                 if len(moved) == 1 else "Changes to the 1M recipe: task success against the baseline"
                 + (", and the same recipe run again" if rerun else ""))
        fig_headline(recipe, "fig_recipe.png", RECIPE_ORDER, title,
                     band=(min(runs), max(runs)) if len(runs) > 1 else None)
    fig_schedules([r for r in length if r["arm"] != "12M, 12x the passes"])  # 12M would squash the 1M detail
    fig_by_task(base, length, ORDER, "fig_levers_by_task.png",
                "Success on each task (%): the baseline solves 1 of 40 CubeHandover scenes, longer-trained checkpoints 10–30")
    if len(recipe) > 1:
        fig_by_task(base, recipe, RECIPE_ORDER, "fig_recipe_by_task.png")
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


# (training run, samples at the checkpoint, samples the run started from) per arm, for the schedule figure
TRAIN = {BASE["arm"]: (BASE["train"][0], BASE["train"][1], 0),
         **{a["arm"]: (a["train"][0], a["train"][1], a["offset"]) for a in ARMS}}


def lr_curve(run, offset=0):
    f = EVAL / f"{run}_metrics.jsonl"
    rows = [r for r in map(json.loads, open(f)) if "lr" in r] if f.exists() else []
    x = np.array([0] + [r["samples"] for r in rows], float) + offset
    y = np.array([0 if not offset else rows[0]["lr"] if rows else 0] + [r["lr"] for r in rows]) / 1e-4 * 100
    return x / 1e6, y


BIG = {"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14}
# each headline names a checkpoint by what it is and how it differs from the baseline, in plain words
BAR_LABEL = {
    "1M, schedule not finished": "Pilot run,\n1M samples,\nlearning rate\nNOT yet decayed",
    "E(a) 1M, full schedule": "E(a): BASELINE,\n1M samples,\nlearning rate\ndecayed to its end",
    "2.4M, cooldown from E(b)": "2.4M samples\nE(b) at 2M\n+ cooldown",
    "3M, 3x the passes": "Pilot run,\n3M samples,\nlearning rate\ndecayed to its end",
    "4.8M, cooldown from E(b)": "4.8M samples\nE(b) at 4M\n+ cooldown",
    "E(b) 6M, 6x the passes": "E(b),\n6M samples,\nlearning rate\ndecayed to its end",
    "12M, 12x the passes": "12M run,\n12M samples,\nlearning rate\ndecayed to its end",
    "E(a) again, new seed": "E(a) recipe\nagain,\nnew seed",
    "E(a) again, same seed": "E(a) recipe\nagain,\nsame seed",
    "EMA of weights": "same-seed run,\nscored with its\naverage weights",
    "Peak lr 3e-5": "E(a) recipe,\npeak learning\nrate 3e-5",
    "Weight decay 0.5": "E(a) recipe,\nweight\ndecay 0.5",
    "E(c) 1st-place sampler": "E(c): E(a) recipe,\n1st-place\ndata mix",
    "Peak lr 3e-4": "E(a) recipe,\npeak learning\nrate 3e-4",
    "E(c) again, new seed": "E(c) again,\nnew seed",
}
MOVED_NAME = {"Peak lr 3e-5": "the lower peak learning rate (3e-5)"}  # names in a figure title
ORDER = ["1M, schedule not finished", "E(a) 1M, full schedule", "2.4M, cooldown from E(b)", "3M, 3x the passes",
         "4.8M, cooldown from E(b)", "E(b) 6M, 6x the passes", "12M, 12x the passes"]
RECIPE_ORDER = ["E(a) 1M, full schedule", "E(a) again, new seed", "E(a) again, same seed", "EMA of weights",
                "Peak lr 3e-5", "Peak lr 3e-4", "Weight decay 0.5", "E(c) 1st-place sampler",
                "E(c) again, new seed"]


def fig_headline(rows, fname, order, title, band=None):
    """One column per checkpoint: success with its interval, and the change against E(a), same sign everywhere."""
    plt = _plt()
    plt.rcParams.update(BIG)
    by = {r["arm"]: r for r in rows}
    arms = [a for a in order if a in by]
    ea = by[BASE["arm"]]
    fig, ax = plt.subplots(figsize=(max(13, 2.45 * len(arms)), 7.2), dpi=130)
    if band:  # the spread of the baseline recipe over its reruns, so the reader sees what "within noise" means
        ax.axhspan(band[0] * 100, band[1] * 100, color=GREY, alpha=0.18, lw=0, zorder=0)
    for i, arm in enumerate(arms):
        r, c = by[arm], CKPT_COLOUR[arm]
        ax.bar(i, r["success"] * 100, width=0.64, color=c, alpha=0.95 if arm == BASE["arm"] else 0.8)
        ax.plot([i, i], [r["success_lo"] * 100, r["success_hi"] * 100], color=INK, lw=1.8, alpha=0.55)
        ax.text(i, 1.2, f"{r['success']:.1%}", ha="center", va="bottom", fontsize=17 if len(arms) > 5 else 18,
                fontweight="bold", color="white" if c in (INK, BLUE, PURPLE) else INK)
        if arm == BASE["arm"]:
            top = "baseline"
        else:
            top = f"{r['d_success'] * 100:+.1f} vs\nbaseline\n[{r['d_lo'] * 100:+.1f}, {r['d_hi'] * 100:+.1f}]"
            top += "\nwithin\nnoise" if r["d_lo"] < 0 < r["d_hi"] else "\nbeyond\nnoise"
            if arm == "EMA of weights" and "E(a) again, same seed" in by:
                top += f"\n({100 * (r['success'] - by['E(a) again, same seed']['success']):+.1f} vs its own\nlast weights)"
            if r["n_common"] < ea["episodes"]:
                top += f"\non its {r['n_common']} scenes\n(baseline {r['ref_success']:.1%} there)"
        y_txt = max(r["success_hi"] * 100, ea["success"] * 100 + 1.0) + 1.2  # never on top of the baseline line
        ax.text(i, y_txt, top, ha="center", va="bottom", fontsize=14, color=INK, fontweight="bold")
    ax.axhline(ea["success"] * 100, color=INK, lw=1.6, ls=(0, (5, 4)), zorder=0)
    ax.set_xticks(range(len(arms)), [BAR_LABEL[a] for a in arms], fontsize=13.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(arms) - 0.5)
    ax.set_ylim(0, max(60, max(r["success_hi"] for r in rows) * 100 + 22))
    ax.set_ylabel("task success (%)")
    ax.set_title(title, loc="left", pad=74 if band else 52, fontsize=16.5)
    ax.text(0, 1.015, "Same 320 simulated test scenes for every checkpoint (8 two-arm tasks × 40 random layouts). Thin "
            "line: 95% interval.\nDashed line: the baseline. Above each column: its change against the baseline, "
            "scene by scene, with its 95% interval." + (f"\nGrey band: the range of the three runs of the "
            f"baseline recipe ({band[0]:.1%} to {band[1]:.1%}; first three columns). Black: the baseline; grey: "
            f"its recipe again; teal: one change each." if band else ""),
            transform=ax.transAxes, fontsize=13, color=INK, va="bottom")
    fig.savefig(OUT / fname, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / fname)


def fig_schedules(rows):
    """The learning-rate schedules behind the checkpoints, with the point where each checkpoint was taken."""
    plt = _plt()
    plt.rcParams.update(BIG)
    by = {r["arm"]: r for r in rows}
    fig, ax = plt.subplots(figsize=(13, 5.4), dpi=130)
    line_colour = {"nano_bc1": GREY, "nano_ea_1M_cos": INK, "nano_eb_6M_cos": "#c2410c",
                   "nano_eb_cool2M": PURPLE, "nano_eb_cool4M": PURPLE}
    curves = {}
    for arm in by:
        run, n, off = TRAIN[arm]
        if run in curves or run not in line_colour:
            continue
        x, y = lr_curve(run, off)
        curves[run] = (x, y)
        ax.plot(x, y, color=line_colour[run], lw=3 if not off else 2.4, ls="-" if not off else (0, (4, 2)))
    line_label = {"nano_ea_1M_cos": ("1M schedule\n(E(a))", 0.12, 4),
                  "nano_bc1": ("3M schedule\n(the pilot run)", 0.62, 36),
                  "nano_eb_6M_cos": ("6M schedule (E(b))", 3.6, 62),
                  "nano_eb_cool2M": ("cooldown branch:\nE(b) at 2M, ends 2.4M", 2.45, 28),
                  "nano_eb_cool4M": ("cooldown branch:\nE(b) at 4M, ends 4.8M", 4.12, 30)}
    for run, (txt, x, y) in line_label.items():
        if run not in curves:
            continue
        if run == "nano_bc1":  # the label sits between two curves, so a leader line says which one it names
            cx, cy = curves[run]
            ax.annotate(txt, (1.45, float(np.interp(1.45, cx, cy))), xytext=(x, y), fontsize=13, color=INK,
                        ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
        else:
            ax.text(x, y, txt, fontsize=13, color=INK, ha="left", va="bottom")
    marks = [("1M, schedule not finished", "pilot's checkpoint at 1M:\nlearning rate still 78% of peak", (40, 6)),
             (BASE["arm"], "E(a) at 1M:\ndecayed to its end", (14, 4)),
             ("3M, 3x the passes", "pilot at 3M", (14, 22)),
             ("2.4M, cooldown from E(b)", "", (0, 0)), ("4.8M, cooldown from E(b)", "", (0, 0)),
             ("E(b) 6M, 6x the passes", "E(b) at 6M", (-12, 30))]
    for arm, txt, off in marks:
        if arm not in by:
            continue
        run, n, o = TRAIN[arm]
        x, y = curves[run]
        xx = (o + n) / 1e6
        yy = float(np.interp(xx, x, y))
        ax.plot(xx, yy, "o", color=CKPT_COLOUR[arm], ms=14, mec="white", mew=2.5, zorder=5)
        if txt:
            ax.annotate(txt, (xx, yy), xytext=off, textcoords="offset points", fontsize=14, color=INK,
                        ha="left" if off[0] > 0 else "right", va="bottom",
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
    ax.set_xlim(0, max((TRAIN[a][1] + TRAIN[a][2]) for a in by) / 1e6 + 0.25)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("learning rate (% of peak)")
    ax.set_xlabel("training samples seen (millions; 1M = 2.6 passes over the training frames)")
    ax.set_title("The learning-rate schedules, and where each checkpoint was taken (dots)", loc="left", pad=30)
    ax.text(0, 1.02, "Not drawn: the 12M run, whose schedule is E(b)'s cosine stretched to 12M samples, decayed to "
            "its end at 12M.", transform=ax.transAxes, fontsize=13, color=INK, va="bottom")
    fig.savefig(OUT / "fig_schedules.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_schedules.png")


COLHEAD = {"1M, schedule not finished": "Pilot 1M\nlr not\ndecayed", "E(a) 1M, full schedule": "E(a)\nbaseline\n1M",
           "2.4M, cooldown from E(b)": "2.4M\n(cool-\ndown)", "3M, 3x the passes": "Pilot\n3M",
           "4.8M, cooldown from E(b)": "4.8M\n(cool-\ndown)", "E(b) 6M, 6x the passes": "E(b)\n6M", "12M, 12x the passes": "12M\nrun",
           "E(a) again, new seed": "E(a)\nagain,\nnew seed", "E(a) again, same seed": "E(a)\nagain,\nsame seed",
           "EMA of weights": "EMA of\nweights", "Peak lr 3e-5": "peak lr\n3e-5", "Weight decay 0.5": "weight\ndecay\n0.5",
           "E(c) 1st-place sampler": "E(c)\n1st-place\ndata", "Peak lr 3e-4": "peak lr\n3e-4",
           "E(c) again, new seed": "E(c)\nagain,\nnew seed"}


def fig_by_task(base, rows, order, fname, title="Success on each task (%), per checkpoint"):
    """Success on each task for each checkpoint, as a table of numbers shaded by value."""
    plt = _plt()
    plt.rcParams.update(BIG)
    loaded = {BASE["arm"]: base}
    for r in rows:
        if r["arm"] != BASE["arm"]:
            loaded[r["arm"]] = load(r["run"])
    cols = [a for a in order if a in loaded]
    M = np.zeros((len(FAMILIES) + 1, len(cols)))
    N = np.zeros_like(M, dtype=int)
    for j, arm in enumerate(cols):
        E = loaded[arm]
        for i, f in enumerate(FAMILIES):
            eps = [e for (fam, _), e in E.items() if fam == f]
            M[i, j], N[i, j] = 100 * np.mean([e["success"] for e in eps]), len(eps)
        M[-1, j], N[-1, j] = 100 * np.mean([e["success"] for e in E.values()]), len(E)
    fig, ax = plt.subplots(figsize=(4.5 + 1.45 * len(cols), 10.5), dpi=130)
    cmap = plt.get_cmap("Blues")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            y = i + (0.35 if i == M.shape[0] - 1 else 0)  # the "all tasks" row sits apart
            ax.add_patch(plt.Rectangle((j, y), 0.96, 0.92, color=cmap(0.08 + 0.8 * min(v, 60) / 60)))
            ax.text(j + 0.48, y + 0.46, f"{v:.1f}".removesuffix(".0") + "%", ha="center", va="center",
                    fontsize=16 if len(cols) > 5 else 17,
                    fontweight="bold" if i == M.shape[0] - 1 else "normal", color="white" if v > 38 else INK)
    bi, bj = FAMILIES.index("CubeHandover"), cols.index(BASE["arm"])
    ax.add_patch(plt.Rectangle((bj, bi), 0.96, 0.92, fill=False, ec=INK, lw=4))
    ax.set_xlim(-0.05, len(cols) + 0.05)
    ax.set_ylim(M.shape[0] + 0.4, -0.1)
    ax.set_xticks(np.arange(len(cols)) + 0.48, [COLHEAD[a] for a in cols], fontsize=13.5)
    ax.xaxis.tick_top()
    ax.set_yticks(list(np.arange(len(FAMILIES)) + 0.46) + [len(FAMILIES) + 0.81],
                  [f"{SHORT.get(f, f)}\n{WHAT[f]}" for f in FAMILIES] + ["All 8 tasks"], fontsize=14)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", pad=16, fontsize=17)
    others = [M[bi, j] for j in range(len(cols)) if j != bj]
    partial = " (20 for a 160-scene checkpoint)" if N[-1].min() < N[-1].max() else ""
    rng = (f"the other checkpoint solves {others[0]:g}%" if len(others) == 1 else
           f"the other checkpoints solve {min(others):g}–{max(others):g}%")
    ax.text(0, -0.03, f"40 test scenes per task{partial}: two cells must differ by ~20 points\nbefore it means "
            f"anything. Black box: the baseline solves {M[bi, bj] * 0.4:.0f} of 40 CubeHandover scenes;\n{rng}.",
            transform=ax.transAxes, fontsize=14, color=INK, va="top")
    fig.savefig(OUT / fname, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / fname)


CLUSTER = {"E(a) 1M, full schedule", "E(a) again, new seed", "E(a) again, same seed", "EMA of weights",
           "Weight decay 0.5", "Peak lr 3e-4", "E(c) 1st-place sampler", "E(c) again, new seed"}
CLUSTER_TXT = {"val_loss": (0.80, 29.0), "pos_err_mm_step8": (41.6, 21.5)}  # empty corners of each panel
# labels that would cross another checkpoint's interval: to its left, or out to an empty corner with a leader line
LABEL_LEFT = {("val_loss", "E(c) 1st-place sampler"), ("val_loss", "3M, 3x the passes"),
              ("pos_err_mm_step8", "2.4M, cooldown from E(b)")}
LABEL_AT = {("val_loss", "1M, schedule not finished"): (0.80, 16.2), ("val_loss", "Peak lr 3e-5"): (0.80, 11.0),
            ("pos_err_mm_step8", "1M, schedule not finished"): (48.6, 33.0),
            ("val_loss", "4.8M, cooldown from E(b)"): (0.60, 36.3),
            ("pos_err_mm_step8", "Peak lr 3e-5"): (48.3, 12.0)}


def fig_selection(rows):
    """Closed-loop success against two held-out numbers logged during training, one point per evaluated checkpoint."""
    if len(rows) < 3:
        return
    plt = _plt()
    plt.rcParams.update(BIG)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), dpi=130, sharey=True)
    def agree(key):  # pairs of checkpoints that the held-out number orders the same way as success (lower = better)
        pairs = [(r, q) for i, r in enumerate(rows) for q in rows[i + 1:] if r["success"] != q["success"]]
        same = sum((r[key] < q[key]) == (r["success"] > q["success"]) for r, q in pairs)
        far = [(r, q) for r, q in pairs if abs(r["success"] - q["success"]) > 0.07]
        same_far = sum((r[key] < q[key]) == (r["success"] > q["success"]) for r, q in far)
        return (f"orders {same} of {len(pairs)} pairs as task success does\n({same_far} of the {len(far)} pairs "
                f"more than 7 points apart)")
    panels = ((axes[0], "val_loss", "held-out flow-matching loss\n(the training objective,\non held-out frames)",
               "Flow-matching loss " + agree("val_loss")),
              (axes[1], "pos_err_mm_step8", "held-out hand-position error\nof a generated chunk at its 8th\naction, "
               "mm (mean of both hands)", "Position error " + agree("pos_err_mm_step8")))
    cluster = [r for r in rows if r["arm"] in CLUSTER]
    for ax, key, label, title in panels:
        if len(cluster) > 2:
            cx = np.mean([r[key] for r in cluster])
            cy = np.mean([r["success"] for r in cluster]) * 100
            lo, hi = min(r["success"] for r in cluster) * 100, max(r["success"] for r in cluster) * 100
            ax.annotate(f"1M samples, schedule finished:\nE(a) baseline (black), 2 reruns,\nEMA, weight decay, peak lr 3e-4,\n"
                        f"E(c) twice: {lo:.1f}–{hi:.1f}% success",
                        (cx, cy), xytext=CLUSTER_TXT[key], textcoords="data", fontsize=12, color=INK, va="top",
                        ha="left", arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2, shrinkA=0, shrinkB=12))
        for r in rows:
            c = CKPT_COLOUR.get(r["arm"], INK)
            x = r[key]
            ax.plot([x, x], [r["success_lo"] * 100, r["success_hi"] * 100], color=c, lw=2.2, alpha=0.5)
            ax.plot(x, r["success"] * 100, "o", color=c, ms=11, mec="white", mew=2)
            if len(cluster) > 2 and r["arm"] in CLUSTER:
                continue
            # labels sit clear of the neighbouring checkpoint's interval: E(c) and E(a) are close on both axes
            if (key, r["arm"]) in LABEL_AT:  # placed in an empty corner, with a leader line
                ax.annotate(SHORTNAME[r["arm"]], (x, r["success"] * 100), xytext=LABEL_AT[key, r["arm"]],
                            textcoords="data", fontsize=12, color=INK, va="center", ha="left",
                            arrowprops=dict(arrowstyle="-", color=GREY, lw=1.0, shrinkA=2, shrinkB=7))
                continue
            left = (key, r["arm"]) in LABEL_LEFT
            ax.annotate(SHORTNAME[r["arm"]], (x, r["success"] * 100), xytext=(-10 if left else 10, 0),
                        textcoords="offset points", fontsize=12, color=INK, va="center",
                        ha="right" if left else "left")
        ax.set_xlabel(label + "\n← worse          better →")
        ax.set_title(title, loc="left", fontsize=13)
        ax.invert_xaxis()  # better to the right in both panels
        ax.margins(x=0.3)
    axes[0].set_ylabel("task success (%), bar = 95% interval")
    fig.suptitle("Held-out position error tracks task success; the held-out training loss runs the other way"
                 "\nEach dot is one trained checkpoint; both numbers use the same 19,655 frames from 153 "
                 "demos the model never trained on.\nPurple: trained longer than 1M samples. Teal: a change to "
                 "the 1M recipe. Grey: the 1M recipe again. Black: the baseline. Blue: the pilot at 1M.",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "fig_selection.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_selection.png")


if __name__ == "__main__":
    main()
