"""Test-time settings on E(b): the same checkpoint scored seven more times, one run-time setting changed each time.

    cd roborl/reports/levers && set -a && source ../../.env && set +a && python3 -I testtime.py

Every comparison is paired with E(b)'s own scoring (nano_eb_6M_cos_eval40, default settings: noise temperature 1.0,
speed 1.0, replan every 8 actions, 10 flow steps, gripper threshold 0.5) on the scenes both played. This is the page's
second deliberate exception to "everything against E(a)": the question is about one checkpoint run two ways, so the
reference is that checkpoint's default scoring. The change gets a 95% bootstrap interval resampling scenes within each
task (ledger.compare), and an exact McNemar p.

Writes to ~/data/learnrl/reports/levers/:
  testtime.csv          one row per setting: success, change vs E(b) [interval], discordant scenes, p, timeouts
  testtime_by_task.csv  change per task
  fig_testtime.png      change vs E(b) per setting, with the range predicted before the runs drawn behind it
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import (BIG, FAMILIES, GREY, INK, OUT, SHORT, _plt, absolute, compare, load,  # noqa: E402
                    write_csv)

REF = "nano_eb_6M_cos_eval40"
# (run, label, knob, predicted change in points, written 2026-11-28 11:25 UTC before any job started)
SETTINGS = [
    ("nano_eb_6M_temp03_eval40", "Noise temperature 0.3\n(default 1.0)", "noise", (0, 5)),
    ("nano_eb_6M_speed13_eval40", "Actions played 1.3x faster\n(default 1.0x)", "speed", (-3, 6)),
    ("nano_eb_6M_replan4_eval40", "Replan every 4 actions\n(default 8)", "replan", (-4, 3)),
    ("nano_eb_6M_replan16_eval40", "Replan every 16 actions\n(default 8)", "replan", (-8, 0)),
    ("nano_eb_6M_steps5_eval40", "5 flow steps\n(default 10)", "steps", (-3, 1)),
    ("nano_eb_6M_steps20_eval40", "20 flow steps\n(default 10)", "steps", (-1, 2)),
    ("nano_eb_6M_grip07_eval40", "Gripper closes above 0.7\n(default 0.5)", "gripper", (-5, 2)),
]
COLOUR = {"noise": "#2a6fdb", "speed": "#c2410c", "replan": "#7b4fd6", "steps": "#0a9384", "gripper": "#b8860b"}


def timeouts(E):
    fails = [e for e in E.values() if not e["success"]]
    return sum(e["termination"] == "budget" for e in fails), len(fails)


def main():
    ref = load(REF)
    assert ref, REF
    rows, by_task = [], []
    t_ref, f_ref = timeouts(ref)
    rows.append(dict(setting="E(b), default settings", run=REF, **absolute(ref), timeouts=t_ref, failures=f_ref,
                     steps_success_median=float(np.median([e["steps"] for e in ref.values() if e["success"]]))))
    for run, label, knob, pred in SETTINGS:
        E = load(run)
        if not E:
            print(f"missing: {run}")
            continue
        t, f = timeouts(E)
        c = compare(ref, E)
        rows.append(dict(setting=label.replace("\n", " "), label=label, run=run, knob=knob, pred_lo=pred[0], pred_hi=pred[1],
                         **absolute(E), **c, timeouts=t, failures=f,
                         steps_success_median=float(np.median([e["steps"] for e in E.values() if e["success"]]))))
        for fam in FAMILIES:
            cf = compare({k: v for k, v in ref.items() if k[0] == fam}, {k: v for k, v in E.items() if k[0] == fam},
                         families=(fam,))
            by_task.append(dict(setting=label.replace("\n", " "), task=SHORT.get(fam, fam), n=cf["n_common"],
                                ref=cf["ref_success"], arm=cf["arm_success"], d=cf["d_success"]))
    write_csv(OUT / "testtime.csv", rows)
    write_csv(OUT / "testtime_by_task.csv", by_task)
    for r in rows:
        d = f"{100 * r['d_success']:+5.1f} [{100 * r['d_lo']:+.1f}, {100 * r['d_hi']:+.1f}] p={r['mcnemar_p']:.3f}" \
            if "d_success" in r else ""
        print(f"{r['setting'][:44]:44s} {100 * r['success']:5.1f}%  n={r['episodes']}  {d}  "
              f"timeouts {r['timeouts']}/{r['failures']}  median steps (success) {r['steps_success_median']:.0f}")
    if len(rows) > 1:
        fig(rows)


def fig(rows):
    plt = _plt()
    plt.rcParams.update(BIG)
    ref, arms = rows[0], rows[1:]
    fig_, ax = plt.subplots(figsize=(13, 1.05 * len(arms) + 2.6), dpi=130)
    ys = np.arange(len(arms))[::-1]
    for y, r in zip(ys, arms):
        c = COLOUR[r["knob"]]
        ax.add_patch(plt.Rectangle((r["pred_lo"], y - 0.32), r["pred_hi"] - r["pred_lo"], 0.64, color=c, alpha=0.16,
                                   lw=0, zorder=0))
        ax.plot([100 * r["d_lo"], 100 * r["d_hi"]], [y, y], color=c, lw=2.4, zorder=2)
        ax.plot(100 * r["d_success"], y, "o", ms=11, color=c, mec="white", mew=2, zorder=3)
        verdict = (f"interval excludes 0, p = {r['mcnemar_p']:.3f}" if r["d_lo"] > 0 or r["d_hi"] < 0
                   else "within noise")
        ax.text(1.01, y, f"{100 * r['success']:.1f}%  ({100 * r['d_success']:+.1f}, {verdict})",
                transform=ax.get_yaxis_transform(), va="center", fontsize=14, color=INK)
    ax.axvline(0, color=INK, lw=1.6, ls=(0, (5, 4)), zorder=1)
    ax.set_yticks(ys, [r["label"] for r in arms])
    ax.set_ylim(-0.7, len(arms) - 0.3)
    lo = min(min(100 * r["d_lo"] for r in arms), min(r["pred_lo"] for r in arms)) - 2
    hi = max(max(100 * r["d_hi"] for r in arms), max(r["pred_hi"] for r in arms)) + 2
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Change in task success vs E(b) with its default settings (percentage points, setting minus E(b))")
    ax.text(0, len(arms) - 0.45, f" E(b), default settings: {100 * ref['success']:.1f}%", ha="left", va="bottom",
            fontsize=14, color=INK)
    ax.grid(axis="x", color=GREY, alpha=0.25)
    n = ref["episodes"]
    fig_.suptitle(TITLE(arms), x=0.01, ha="left", fontsize=17, fontweight="bold", y=1.0)
    fig_.text(0.01, 0.955, f"E(b) (trained on 6M samples) scored again with one run-time setting changed, on the same "
              f"{n} test scenes. Dot and line: change\nand its 95% interval. Shaded box: the range predicted before "
              f"the runs. Right: success with the setting. Colour: setting family.\nWith seven settings tried, one "
              f"false gain by luck alone is ~16% likely (1 − 0.975⁷, if independent), so a gain counts only once "
              f"it repeats on new scenes.", fontsize=14, color=INK, va="top")
    fig_.subplots_adjust(left=0.27, right=0.74, top=0.82, bottom=0.12)
    fig_.savefig(OUT / "fig_testtime.png", bbox_inches="tight")
    plt.close(fig_)
    print("wrote", OUT / "fig_testtime.png")


def TITLE(arms):  # noqa: N802
    """A count, so the title stays one line; the rows name the settings."""
    up = sum(r["d_lo"] > 0 for r in arms)
    down = sum(r["d_hi"] < 0 for r in arms)
    if not up and not down:
        return f"None of the {len(arms)} run-time settings moves E(b)'s success beyond scoring noise"
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
    if up == 1 and not down:
        r = next(r for r in arms if r["d_lo"] > 0)
        name = r["label"].split("\n")[0]
        return (f"Of {words[len(arms)]} run-time settings, only {name[0].lower() + name[1:]} may lift E(b)'s success "
                f"(+{100 * r['d_success']:.1f}, unconfirmed)")
    return (f"Of {words[len(arms)]} run-time settings on E(b), {words[up]} raise{'s' if up == 1 else ''} success and "
            f"{words[down]} lower{'s' if down == 1 else ''} it beyond scoring noise")


if __name__ == "__main__":
    main()
