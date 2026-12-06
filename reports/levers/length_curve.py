"""Training length from 1M to 12M samples: did the 12M run land on the line fitted before it ran, and is it better than E(b)?

    cd roborl/reports/levers && set -a && source ../../.env && set +a && python3 -I length_curve.py

The curve uses the checkpoints whose learning-rate schedule finished, all scored on the same 320 test scenes:
E(a) at 1M, E(b)'s two cooldown branches (2.4M, 4.8M), the pilot at 3M, E(b) at 6M and the 12M run. Success is
fitted as a straight line in log2(training samples), so the slope reads "points per doubling of training".

The prediction for 12M was written on 2026-11-28 11:25 UTC from the five points before it: 50% with E(a)'s 24.4% as the
1M point, 52% with the mean of the baseline recipe's three 1M runs (21.8%); 47% on the seven tasks other than
CubeHandover; 45-57% allowing for scoring and training noise.

Intervals resample the 320 scenes within each task (as ledger.compare does), the same draw for every checkpoint, so
they carry scoring noise only. Training noise (three runs of E(a)'s recipe: 24.4 / 21.6 / 19.4%, SD 2.5 points) is
not in them.

Writes to ~/data/learnrl/reports/levers/:
  length_curve.csv      one row per checkpoint: samples, success on 8 and on 7 tasks, residual from each fit
  length_12M_by_task.csv  12M minus E(b) per task
  fig_length_curve.png  success against training samples (log scale) with the line fitted before 12M ran
  fig_heldout_12M.png   held-out loss and position error over training, for the 6M and 12M runs
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledger import (BIG, EVAL, FAMILIES, GREY, INK, OUT, PURPLE, SHORT, _plt, compare, load, wilson,  # noqa: E402
                    write_csv)

# (label, eval run, training samples in millions); all finished schedules
POINTS = [("E(a), baseline", "nano_ea_1M_cos_eval40", 1.0),
          ("E(b) at 2M\n+ cooldown", "nano_eb_cool2M_eval40", 2.4),
          ("pilot", "nano_bc1_3M_eval40", 3.0),
          ("E(b) at 4M\n+ cooldown", "nano_eb_cool4M_eval40", 4.8),
          ("E(b)", "nano_eb_6M_cos_eval40", 6.0),
          ("12M run", "nano_12M_cos_eval40", 12.0)]
RERUNS_1M = ["nano_ea_1M_cos_s1_eval40", "nano_ema_1M_eval40"]  # E(a)'s recipe again: new seed, same seed
SEVEN = tuple(f for f in FAMILIES if f != "CubeHandover")
PRED = dict(lo=45, hi=57, point=(50, 52), seven=47)
ORANGE = "#c2410c"
B = 2000


def success(E, fams=FAMILIES, keys=None):
    keys = keys if keys is not None else [k for k in E if k[0] in fams]
    return 100 * float(np.mean([E[k]["success"] for k in keys]))


def fit(x, y):
    """Least-squares line in log2(samples): (slope per doubling, intercept at 1M)."""
    b, a = np.polyfit(np.log2(x), y, 1)
    return b, a


def boot_keys(scenes, rng):
    """One scene-bootstrap draw: resample the scenes of each task with replacement."""
    out = []
    for f in FAMILIES:
        ks = [k for k in scenes if k[0] == f]
        out += [ks[i] for i in rng.integers(0, len(ks), len(ks))]
    return out


def main():
    runs = {lab: load(run) for lab, run, _ in POINTS}
    missing = [run for (lab, run, _) in POINTS if runs[lab] is None]
    if missing:
        sys.exit(f"missing: {missing}")
    reruns = [load(r) for r in RERUNS_1M]
    scenes = sorted(set.intersection(*(set(E) for E in runs.values())))
    assert len(scenes) == 320, len(scenes)
    x = np.array([s for _, _, s in POINTS])
    labs = [lab for lab, _, _ in POINTS]
    pre = x < 12  # the five points the prediction was fitted to

    def curve(keys, fams, mean1m):
        y = np.array([success(runs[lab], keys=[k for k in keys if k[0] in fams]) for lab in labs])
        if mean1m:
            y[0] = np.mean([y[0]] + [success(E, keys=[k for k in keys if k[0] in fams]) for E in reruns])
        return y

    res, rows = {}, []
    rng = np.random.default_rng(0)
    draws = [boot_keys(scenes, rng) for _ in range(B)]
    for name, fams, mean1m in (("8 tasks", FAMILIES, False), ("8 tasks, 1M = three-run mean", FAMILIES, True),
                               ("7 tasks", SEVEN, False)):
        y = curve(scenes, fams, mean1m)
        b5, a5 = fit(x[pre], y[pre])
        b6, a6 = fit(x, y)
        pred12 = a5 + b5 * np.log2(12)
        bs = []
        for keys in draws:
            yb = curve(keys, fams, mean1m)
            bb5, ab5 = fit(x[pre], yb[pre])
            bb6, _ = fit(x, yb)
            bs.append((bb5, bb6, yb[-1] - (ab5 + bb5 * np.log2(12)), yb[-1] - yb[-2]))
        bs = np.array(bs)
        q = lambda c: np.percentile(bs[:, c], [2.5, 97.5])  # noqa: E731
        res[name] = dict(y=y, b5=b5, a5=a5, b6=b6, a6=a6, pred12=pred12, resid12=y[-1] - pred12,
                         b5_ci=q(0), b6_ci=q(1), resid_ci=q(2), step_ci=q(3),
                         rms5=float(np.sqrt(np.mean((y[pre] - (a5 + b5 * np.log2(x[pre]))) ** 2))),
                         rms6=float(np.sqrt(np.mean((y - (a6 + b6 * np.log2(x))) ** 2))))
        r = res[name]
        print(f"{name}: success {' / '.join(f'{v:.1f}' for v in y)} at {' / '.join(f'{v:g}M' for v in x)}")
        print(f"  five-point line (before 12M): {b5:.1f} pts/doubling [{r['b5_ci'][0]:.1f}, {r['b5_ci'][1]:.1f}], "
              f"predicts {pred12:.1f}% at 12M; 12M is {y[-1]:.1f}%: residual {r['resid12']:+.1f} "
              f"[{r['resid_ci'][0]:+.1f}, {r['resid_ci'][1]:+.1f}]; rms {r['rms5']:.1f}")
        print(f"  six-point line: {b6:.1f} pts/doubling [{r['b6_ci'][0]:.1f}, {r['b6_ci'][1]:.1f}]; rms {r['rms6']:.1f}; "
              f"6M -> 12M step {y[-1] - y[-2]:+.1f} [{r['step_ci'][0]:+.1f}, {r['step_ci'][1]:+.1f}]")
        for lab, s, v in zip(labs, x, y):
            rows.append(dict(curve=name, checkpoint=lab.replace("\n", " "), samples_M=s, success=round(v, 2),
                             resid_five_point_line=round(v - (a5 + b5 * np.log2(s)), 2),
                             resid_six_point_line=round(v - (a6 + b6 * np.log2(s)), 2)))
    write_csv(OUT / "length_curve.csv", rows)

    eb, m12 = runs["E(b)"], runs["12M run"]
    by_task = []
    for fams, name in ((FAMILIES, "all 8 tasks"), (SEVEN, "7 tasks without CubeHandover")):
        c = compare({k: v for k, v in eb.items() if k[0] in fams}, {k: v for k, v in m12.items() if k[0] in fams},
                    families=fams)
        print(f"12M vs E(b), {name}: {100 * c['ref_success']:.1f} -> {100 * c['arm_success']:.1f}: "
              f"{100 * c['d_success']:+.1f} [{100 * c['d_lo']:+.1f}, {100 * c['d_hi']:+.1f}], "
              f"+{c['only_arm']}/-{c['only_ref']}, p={c['mcnemar_p']:.3f}; progress {100 * c['d_progress']:+.1f} "
              f"[{100 * c['dp_lo']:+.1f}, {100 * c['dp_hi']:+.1f}]")
        by_task.append(dict(task=name, n=c["n_common"], eb=c["ref_success"], m12=c["arm_success"],
                            d=c["d_success"], d_lo=c["d_lo"], d_hi=c["d_hi"], only_12M=c["only_arm"],
                            only_eb=c["only_ref"], p=c["mcnemar_p"]))
    for f in FAMILIES:
        c = compare({k: v for k, v in eb.items() if k[0] == f}, {k: v for k, v in m12.items() if k[0] == f},
                    families=(f,))
        by_task.append(dict(task=SHORT.get(f, f), n=c["n_common"], eb=c["ref_success"], m12=c["arm_success"],
                            d=c["d_success"], d_lo=c["d_lo"], d_hi=c["d_hi"], only_12M=c["only_arm"],
                            only_eb=c["only_ref"], p=c["mcnemar_p"]))
        print(f"  {SHORT.get(f, f):16s} E(b) {100 * c['ref_success']:5.1f}  12M {100 * c['arm_success']:5.1f}  "
              f"{100 * c['d_success']:+6.1f}  (+{c['only_arm']}/-{c['only_ref']})")
    write_csv(OUT / "length_12M_by_task.csv", by_task)
    for lab in ("E(b)", "12M run"):
        E = runs[lab]
        fails = [e for e in E.values() if not e["success"]]
        print(f"{lab}: time-outs {sum(e['termination'] == 'budget' for e in fails)} of {len(fails)} failures; "
              f"median steps of a success {np.median([e['steps'] for e in E.values() if e['success']]):.0f}")
    fig_curve(x, labs, res, runs)
    heldout()


def fig_curve(x, labs, res, runs):
    plt = _plt()
    plt.rcParams.update(BIG)
    fig, ax = plt.subplots(figsize=(13, 6.8), dpi=130)
    r8, r7 = res["8 tasks"], res["7 tasks"]
    xx = np.linspace(1, 12, 200)
    # the prediction made before the run: the five-point line, dashed past 6M, and the 45-57% range at 12M
    ax.add_patch(plt.Rectangle((11.0, PRED["lo"]), 2.0, PRED["hi"] - PRED["lo"], color=PURPLE, alpha=0.12, lw=0))
    ax.text(13.6, 37.5, f"shaded box: predicted\nbefore the run,\n{PRED['lo']}–{PRED['hi']}%", ha="left", va="top",
            fontsize=13, color=INK)
    for r, c in ((r8, PURPLE), (r7, GREY)):
        line = r["a5"] + r["b5"] * np.log2(xx)
        ax.plot(xx[xx <= 6], line[xx <= 6], color=c, lw=1.6, alpha=0.7)
        ax.plot(xx[xx >= 6], line[xx >= 6], color=c, lw=1.6, alpha=0.7, ls=(0, (5, 4)))
    # label offsets (points) chosen so no label sits on another checkpoint's dot or interval
    place = {0: (10, -10, "left", "top"), 1: (-12, 10, "right", "bottom"), 2: (10, -12, "left", "top"),
             3: (10, -12, "left", "top"), 4: (-12, 10, "right", "bottom")}
    for i, (lab, s) in enumerate(zip(labs, x)):
        E = runs[lab]
        k = sum(e["success"] for e in E.values())
        lo, hi = wilson(k, len(E))
        ax.plot([s, s], [100 * lo, 100 * hi], color=PURPLE, lw=2.2, alpha=0.45)
        ax.plot(s, r7["y"][i], "o", ms=9, mfc="white", mec=GREY, mew=2.2, zorder=3)  # hollow: a different task set
        ax.plot(s, r8["y"][i], "o", ms=12, color=INK if i == 0 else PURPLE, mec="white", mew=2, zorder=4)
        if i in place:
            dx, dy, ha, va = place[i]
            ax.annotate(f"{lab}: {r8['y'][i]:.1f}%".replace("\n+ cooldown:", "\n+ cooldown:"), (s, r8["y"][i]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=13, color=INK)
    ax.annotate(f"12M run: {r8['y'][-1]:.1f}%\nline said {r8['pred12']:.0f}%\n({res['8 tasks, 1M = three-run mean']['pred12']:.0f}% "
                f"with the 1M mean)", (12, r8["y"][-1]), xytext=(-18, 6), textcoords="offset points", ha="right",
                va="bottom", fontsize=14, color=INK, fontweight="bold")
    ax.text(13.6, r8["y"][-1] + 1.0, f"all 8 tasks\n(line fitted to\n1M–6M: +{r8['b5']:.1f}\nper doubling)",
            fontsize=13.5, color=INK, va="bottom")
    ax.text(13.6, r7["y"][-1] - 1.0, f"hollow: 7 tasks other\nthan CubeHandover:\n{r7['y'][-1]:.1f}% (line said "
            f"{r7['pred12']:.0f}%;\n+{r7['b5']:.1f} per doubling)", fontsize=13.5, color=INK, va="top")
    ax.set_xscale("log", base=2)
    ticks = [1, 2, 3, 4, 6, 8, 12]
    ax.set_xticks(ticks, [f"{t}M" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.85, 26)
    ax.set_ylim(10, 62)
    ax.set_xlabel("training samples (log scale; 1M = 2.6 passes over the 388,443 training frames)")
    ax.set_ylabel("task success (%), bar = 95% interval")
    ax.grid(axis="y", color=GREY, alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    resid = r8["resid12"]
    noise = "within noise" if r8["resid_ci"][0] < 0 < r8["resid_ci"][1] else "beyond noise"
    fig.suptitle(f"12M samples: {r8['y'][-1]:.1f}% success, {abs(resid):.1f} points "
                 f"{'above' if resid > 0 else 'below'} the line fitted before it ran ({noise})", x=0.01, ha="left", fontsize=17, fontweight="bold", y=1.0)
    fig.text(0.01, 0.945, "Each dot is a checkpoint whose learning-rate schedule finished, scored on the same 320 test "
             "scenes. Purple: all 8 tasks.\nHollow grey: the 7 tasks other than CubeHandover. Solid line: fitted to the five "
             "checkpoints up to 6M; dashed: the same line\nextended to 12M, as written down before the 12M run.",
             fontsize=13.5, color=INK, va="top")
    fig.subplots_adjust(top=0.80)
    fig.savefig(OUT / "fig_length_curve.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_length_curve.png")


def metrics(run):
    rows = [json.loads(x) for x in open(EVAL / f"{run}_metrics.jsonl")]
    ev = {r["samples"]: r for r in rows if "val_loss" in r}
    s = np.array(sorted(ev)) / 1e6
    return s, np.array([ev[k]["val_loss"] for k in sorted(ev)]), np.array([ev[k]["pos_err_mm_step8"] for k in sorted(ev)])


def heldout():
    """Held-out loss and position error over training, for E(b)'s 6M run and the 12M run (both from scratch)."""
    m = {run: metrics(run) for run in ("nano_eb_6M_cos", "nano_12M_cos")}
    s, loss, pos = m["nano_12M_cos"]
    i_min = int(np.argmin(loss[s > 0.2])) + int((s <= 0.2).sum())
    late = (s >= 8.99) & (s <= 12.01)
    at = lambda arr, v: arr[int(np.argmin(np.abs(s - v)))]  # noqa: E731  logged at whole batches (5.999936M)
    print(f"12M run: held-out loss lowest {loss[i_min]:.3f} at {s[i_min]:.2f}M, {loss[-1]:.3f} at 12M "
          f"({loss[-1] / loss[i_min]:.1f}x); position error {at(pos, 6):.2f} at 6M, {at(pos, 8):.2f} at 8M, "
          f"{at(pos, 10):.2f} at 10M, {pos[-1]:.2f} at 12M; 9-12M range {pos[late].min():.2f}-{pos[late].max():.2f}")
    se, le, pe = m["nano_eb_6M_cos"]
    print(f"E(b) run: loss {le[-1]:.3f} and position error {pe[-1]:.2f} at 6M; the 12M run at 6M: loss "
          f"{at(loss, 6):.3f}, position error {at(pos, 6):.2f}")
    plt = _plt()
    plt.rcParams.update(BIG)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), dpi=130)
    for ax, k, ylab in ((axes[0], 1, "held-out flow-matching loss\n(the training objective)"),
                        (axes[1], 2, "held-out hand-position error of a\ngenerated chunk, 8th action (mm)")):
        for run, c, lab in (("nano_eb_6M_cos", ORANGE, "6M run (E(b))"), ("nano_12M_cos", PURPLE, "12M run")):
            ss, yy = m[run][0], m[run][k]
            keep = ss > 0.2  # the step-0 value (untrained) would flatten the scale
            ax.plot(ss[keep], yy[keep], color=c, lw=2.4)
            ax.plot(ss[-1], yy[-1], "o", color=c, ms=10, mec="white", mew=2)
            txt = f"{lab}\nends at {yy[-1]:.2f}" if k == 2 else f"{lab}\nends at {yy[-1]:.3f}"
            if run == "nano_12M_cos":
                ax.annotate(txt, (ss[-1], yy[-1]), xytext=(8, 0), textcoords="offset points", fontsize=13, color=INK,
                            va="center")
            else:  # above-left of its end, clear of the 12M run's line
                ax.annotate(txt, (ss[-1], yy[-1]), xytext=(-14 if k == 1 else 0, 34), textcoords="offset points",
                            fontsize=13, color=INK, ha="right" if k == 1 else "center", va="bottom",
                            arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
        ax.set_xlim(0, 14.6)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
        ax.set_xlabel("training samples (millions)")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color=GREY, alpha=0.25)
    axes[0].annotate(f"12M run's lowest:\n{loss[i_min]:.3f} at {s[i_min]:.2f}M", (s[i_min], loss[i_min]), xytext=(0.5, 0.42),
                     textcoords="data", va="bottom", fontsize=13, color=INK,
                     arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
    axes[1].annotate(f"9–12M: {pos[late].min():.1f}–{pos[late].max():.1f} mm", (10.5, pos[late].max()),
                     xytext=(-10, 40), textcoords="offset points", fontsize=13, color=INK, ha="center",
                     arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
    fig.suptitle(f"Held-out loss rose {loss[-1] / loss[i_min]:.1f}× from its low; position error fell, then held "
                 f"from ~9M", x=0.01, ha="left", fontsize=17,
                 fontweight="bold", y=1.02)
    fig.text(0.01, 0.96, "Both numbers are logged every 0.25M samples on the same 19,655 frames from 153 demos the "
             "model never trains on. Lower is better in both.\nThe two runs share the recipe and seed; only the length "
             "of the schedule differs. Task success: 44.7% for the 6M run, 53.4% for the 12M run.",
             fontsize=13.5, color=INK, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "fig_heldout_12M.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_heldout_12M.png")


if __name__ == "__main__":
    main()
