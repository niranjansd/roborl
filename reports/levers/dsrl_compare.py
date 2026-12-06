"""DSRL v1 vs v2 on LiftTray: does a smaller RL action (one 14-number noise repeated over the chunk) fix v1?

    python3 -I dsrl_compare.py          # after dsrl_diag.py has synced both runs

v1 (dsrl_lifttray1): the RL actor picks the full 30 x 14 = 420-number starting noise of the frozen imitation policy's
flow. v2 (dsrl_lifttray2): it picks one 14-number noise, repeated over the 30 steps (--latent repeat). Everything else
is the same: the same starting policy (pilot at 3M), the same SAC settings, 3,000 training attempts, tests on the same
40 LiftTray scenes every 500 attempts.

The figure plots stage progress, not success, because v2's success is 0 in every test and progress is where the two
runs differ: v1 starts high and falls, v2 starts near zero and climbs part of the way back. Success is printed beside
each run's last test.

Writes ~/data/learnrl/reports/levers/fig_dsrl_v1v2.png and dsrl_v1v2.csv.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsrl_diag import BASE, GREY, INK, OUT, _plt  # noqa: E402

EVAL = Path.home() / "data/learnrl/vla_eval"
RUNS = [("dsrl_lifttray1", "v1: actor picks all 420 noise numbers", "#c2410c"),
        ("dsrl_lifttray2", "v2: actor picks 14 numbers, repeated 30x", "#2a6fdb")]


def load(run):
    eps = [json.loads(x) for x in open(EVAL / run / "episodes.jsonl")]
    train = [e for e in eps if e["mode"] == "train"]
    evals = [json.loads(x) for x in open(EVAL / run / "evals.jsonl")]
    cfg = json.load(open(EVAL / run / "config.json"))["cfg"]
    warm = cfg["warmup_episodes"]
    return dict(warm=warm,
                warm_prog=float(np.mean([e["progress"] for e in train[:warm]])),
                warm_succ=float(np.mean([e["success"] for e in train[:warm]])),
                actor=[e for e in evals if e["arm"] == "actor"],
                base=[e for e in evals if e["arm"] == "base"])


def main():
    data = {run: load(run) for run, _, _ in RUNS}
    rows = []
    for run, label, _ in RUNS:
        d = data[run]
        rows.append(dict(run=run, what="warm-up attempts, random noise", attempts=f"0-{d['warm']}",
                         progress=d["warm_prog"], success=d["warm_succ"], n=d["warm"]))
        for e in d["base"]:
            rows.append(dict(run=run, what=f"imitation policy alone, test round {e['round']}",
                             attempts=e["train_done"], progress=e["progress"], success=e["success"], n=e["n"]))
        for e in d["actor"]:
            rows.append(dict(run=run, what=f"RL actor, test round {e['round']}", attempts=e["train_done"],
                             progress=e["progress"], success=e["success"], n=e["n"]))
    with open(OUT / "dsrl_v1v2.csv", "w") as f:
        f.write("run,what,attempts,progress,success,n\n")
        for r in rows:
            f.write(f"{r['run']},{r['what']},{r['attempts']},{r['progress']:.3f},{r['success']:.3f},{r['n']}\n")
        print("wrote", OUT / "dsrl_v1v2.csv")
    for r in rows:
        print(f"{r['run']:15s} {r['what']:40s} {str(r['attempts']):>6s}  progress {100 * r['progress']:5.1f}%  "
              f"success {100 * r['success']:5.1f}% of {r['n']}")
    fig(data)


def fig(data):
    plt = _plt()
    f, ax = plt.subplots(figsize=(13, 6.4), dpi=130)
    base = [100 * e["progress"] for d in data.values() for e in d["base"]]
    base_s = [100 * e["success"] for d in data.values() for e in d["base"]]
    ax.axhspan(min(base), max(base), color=BASE, alpha=0.14, lw=0, zorder=0)
    rnd = lambda v: int(v + 0.5)  # half up, as the page rounds (82.5 -> 83)
    ax.text(1650, (min(base) + max(base)) / 2, f"imitation policy alone, 4 tests: {rnd(min(base))}–{rnd(max(base))}% "
            f"of stages ({rnd(min(base_s))}–{rnd(max(base_s))}% success)", ha="center", va="center", fontsize=14, color=INK)
    for run, label, c in RUNS:
        d = data[run]
        x = [e["train_done"] for e in d["actor"]]
        y = [100 * e["progress"] for e in d["actor"]]
        ax.plot(x, y, "-o", color=c, lw=2.4, ms=10, mec="white", mew=2, zorder=3)
        ax.plot(d["warm"] / 2, 100 * d["warm_prog"], "s", ms=11, mfc="white", mec=c, mew=2.4, zorder=3)
        last = d["actor"][-1]
        ax.text(x[-1] + 70, y[-1], f"{label}\nlast test: {y[-1]:.0f}% of stages, {100 * last['success']:.0f}% success",
                va="center", ha="left", fontsize=14, color=INK)
        wy = 100 * d["warm_prog"]
        ax.text(d["warm"] / 2 + 90, wy + (7 if wy > 50 else 0), f"{label[:2]} warm-up, random noise: {wy:.0f}% of "
                f"stages, {100 * d['warm_succ']:.0f}% success", va="center", ha="left", fontsize=13, color=INK)
    ax.set_xlim(-60, 3090)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax.set_xlabel("training attempts on LiftTray")
    ax.set_ylabel("share of LiftTray's stages completed (%)")
    ax.grid(axis="y", color=GREY, alpha=0.25)
    f.suptitle("DSRL v2: repeating one 14-number noise over the chunk broke the frozen policy before RL began", x=0.01, ha="left",
               fontsize=17, fontweight="bold", y=1.0)
    f.text(0.01, 0.95, "An RL actor chooses the frozen imitation policy's starting noise. Dots: the actor tested on the "
           "same 40 LiftTray scenes every 500\nattempts (mean share of the task's stages done; success = every stage). "
           "Hollow squares: the first 100 attempts, random noise in the\nactor's format, before any learning. "
           "Band: the imitation policy alone (pilot at 3M training samples) with its usual random noise.",
           fontsize=13.5, color=INK, va="top")
    f.subplots_adjust(left=0.08, right=0.66, top=0.80, bottom=0.12)
    f.savefig(OUT / "fig_dsrl_v1v2.png", bbox_inches="tight")
    plt.close(f)
    print("wrote", OUT / "fig_dsrl_v1v2.png")


if __name__ == "__main__":
    main()
