"""E1 figures: task success vs training length / held-out loss / position error, and the mechanism figures.

    python3 reports/followups/e1/plots.py      # from the roborl folder (system python: matplotlib + pandas)

Reads the tables of metrics.py (reports/followups/e1/results/*.csv) and every eval summary it finds:
  results/eval/<run>_eval40/summary.json            finished runs (committed copies)
  ~/data/learnrl/vla_eval/<name>_eval40/summary.json the same, plus the intermediate checkpoints scored for E1
                                                     (nano_12M_cos_ckpt<N>M_eval40, nano_eb_6M_cos_ckpt<N>M_eval40)
Writes PNGs (1690 x 715 px: 13 x 5.5 in at 130 dpi) to ~/data/learnrl/reports/followups/e1/ and the joined table to
results/success_join.csv. Missing evals are left out, so the script can be rerun as summaries arrive; titles are
computed from the data.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RES = HERE / "results"
FIG = Path.home() / "data/learnrl/reports/followups/e1"
EVAL_DIRS = (REPO / "results/eval", Path.home() / "data/learnrl/vla_eval")
TASKS = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
         "PickSingleBookFromTable", "RotateValve")

BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
SEQ = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]  # light = early, dark = late
RUN_STYLE = {"nano_12M_cos": (BLUE, "12M run"), "nano_eb_6M_cos": (ORANGE, "6M run")}

# eval name -> (run, ckpt, total samples, label): runs whose learning-rate schedule finished at that length
FINISHED = {
    "nano_ea_1M_cos": ("nano_ea_1M_cos", "ckpt_001000k", 1.0e6, "1M"),
    "nano_eb_cool2M": ("nano_eb_cool2M", "ckpt_000400k", 2.4e6, "2.4M cooldown"),
    "nano_bc1_3M": ("nano_bc1", "ckpt_003000k", 3.0e6, "3M"),
    "nano_eb_cool4M": ("nano_eb_cool4M", "ckpt_000800k", 4.8e6, "4.8M cooldown"),
    "nano_eb_6M_cos": ("nano_eb_6M_cos", "ckpt_006000k", 6.0e6, "6M"),
    "nano_12M_cos": ("nano_12M_cos", "ckpt_012000k", 12.0e6, "12M"),
}
REPEATS_1M = {  # the 1M recipe again (new seed / GPU nondeterminism): the noise band of one recipe
    "nano_ea_1M_cos_s1": ("nano_ea_1M_cos_s1", "ckpt_001000k"),
    "nano_ema_1M": ("nano_ema_1M", "ckpt_001000k"),
}
INTERMEDIATE = re.compile(r"^(nano_12M_cos|nano_eb_6M_cos)_ckpt_?0*(\d+(?:\.\d+)?)(M|k)")

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 15, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left",
    "figure.dpi": 130, "savefig.dpi": 130, "lines.linewidth": 2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
})


def fmt_m(s: float) -> str:
    m = s / 1e6
    return f"{m:.0f}M" if abs(m - round(m)) < 1e-6 else f"{m:.1f}M"


def title(fig, line1: str, line2: str = ""):
    """Bold message on top, the numbers behind it underneath."""
    fig.text(0.01, 0.985, line1, ha="left", va="top", fontsize=min(17, 17 * 86 / len(line1)), fontweight="bold",
             color=INK)
    if line2:
        fig.text(0.01, 0.925, line2, ha="left", va="top", fontsize=min(14.5, 14.5 * 118 / len(line2)), color=INK2)


def finish(fig, name: str, top: float = 0.84):
    fig.tight_layout(rect=(0, 0, 1, top))
    place_labels(fig)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    print("wrote", FIG / name)


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def spearman(x, y) -> float:
    return float(pd.Series(np.asarray(x)).rank().corr(pd.Series(np.asarray(y)).rank()))


def read_summary(p: Path) -> dict | None:
    s = json.loads(p.read_text())
    fam = s.get("per_family", {})
    if not all(t in fam for t in TASKS):
        return None
    n = sum(s.get("counts", {}).get(t, {}).get("episodes", 40) for t in TASKS)
    return dict(success=float(np.mean([fam[t]["success"] for t in TASKS])), episodes=int(n),
                **{f"success_{t}": float(fam[t]["success"]) for t in TASKS})


def load_success() -> pd.DataFrame:
    rows, seen = [], set()
    for root in EVAL_DIRS:
        for p in sorted(root.glob("*_eval40*/summary.json")):
            name = p.parent.name.split("_eval40")[0]
            if name in seen:
                continue
            m = INTERMEDIATE.match(name)
            if name in FINISHED:
                run, ckpt, samples, label = FINISHED[name]
                kind = "finished"
            elif name in REPEATS_1M:
                (run, ckpt), samples, label, kind = REPEATS_1M[name], 1e6, "1M repeat", "repeat"
            elif m:
                n = float(m.group(2)) * (1e6 if m.group(3) == "M" else 1e3)
                run, ckpt, samples = m.group(1), f"ckpt_{int(round(n / 1e3)):06d}k", n
                label, kind = fmt_m(n), "intermediate"
            else:
                continue
            s = read_summary(p)
            if s is None:
                continue
            seen.add(name)
            rows.append(dict(eval=name, run=run, ckpt=ckpt, samples=samples, label=label, kind=kind, **s))
    return pd.DataFrame(rows)


def run_series(df: pd.DataFrame, run: str) -> pd.DataFrame:
    """A run's intermediate checkpoints plus its final one, in training order."""
    fin = [k for k, v in FINISHED.items() if v[0] == run]
    d = df[(df.run == run) & ((df.kind == "intermediate") | df["eval"].isin(fin))]
    return d.sort_values("samples")


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_m(t) for t in ticks])
    ax.minorticks_off()


def log_y(ax, ticks=(0.03, 0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 2, 3, 5)):
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    t = [v for v in ticks if lo <= v <= hi]
    ax.set_yticks(t)
    ax.set_yticklabels([f"{v:g}" for v in t])
    ax.minorticks_off()


def end_label(ax, x, y, text, color, dy=0):
    """Queue a label at the end of a line; place_labels() spreads them apart vertically before saving."""
    ax.__dict__.setdefault("_end_labels", []).append((x, y, text, color))


def place_labels(fig, min_gap_px=24):
    fig.canvas.draw()
    for ax in fig.axes:
        items = ax.__dict__.pop("_end_labels", [])
        if not items:
            continue
        disp = [ax.transData.transform((x, y))[1] for x, y, _, _ in items]
        order = np.argsort(disp)
        placed = []
        for k in order:
            yk = disp[k] if not placed else max(disp[k], placed[-1][1] + min_gap_px)
            placed.append((k, yk))
        shift = max(0.0, placed[-1][1] - (ax.bbox.y1 + 6))  # keep the top label inside the axes area
        for k, yk in placed:
            x, y, text, color = items[k]
            ax.annotate(text, (x, y), xytext=(8, (yk - shift - disp[k]) * 72 / fig.dpi), textcoords="offset points",
                        va="center", color=color, fontsize=13, annotation_clip=False)


# ---------------------------------------------------------------------------------------------------------- (a)
def fig_success_vs_samples(succ: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for run, (col, lab) in RUN_STYLE.items():
        d = run_series(succ, run)
        if len(d):
            ax.plot(d.samples, 100 * d.success, "-o", color=col, ms=8, zorder=3)
            k = int(np.argmax(d.success.values)) if run == "nano_12M_cos" else 0
            ax.annotate(f"{lab}: checkpoints of one schedule", (d.samples.iloc[k], 100 * d.success.iloc[k]),
                        xytext=(-12, 12) if run == "nano_12M_cos" else (12, -6), textcoords="offset points",
                        ha="right" if run == "nano_12M_cos" else "left", color=col, fontsize=14, fontweight="bold")
    fin = succ[succ.kind == "finished"].sort_values("samples")
    for _, r in fin.iterrows():
        lo, hi = wilson(r.success, r.episodes)
        ax.errorbar(r.samples, 100 * r.success, yerr=[[100 * (r.success - lo)], [100 * (hi - r.success)]],
                    fmt="D", color=AQUA, ms=11, mec="white", mew=1.5, elinewidth=1.2, capsize=0, zorder=4)
        ax.annotate(r.label, (r.samples, 100 * r.success), xytext=(10, -4), textcoords="offset points",
                    ha="left", va="top", fontsize=13, color=INK2)
    rep = succ[succ.kind == "repeat"]
    ax.scatter(rep.samples, 100 * rep.success, s=50, color=GREY, zorder=3)
    ax.plot([], [], "D", color=AQUA, ms=10, label="schedule finished at that length (95% interval)")
    ax.scatter([], [], s=50, color=GREY, label="1M recipe, retrained")
    ax.legend(loc="upper left", frameon=False)
    log2_axis(ax, [1e6, 2e6, 4e6, 8e6, 12e6])
    ax.set_xlim(0.8e6, 15e6)
    ax.set_xlabel("training samples (frames seen, log scale)")
    ax.set_ylabel("task success, 320 scenes (%)")
    n_int = int((succ.kind == "intermediate").sum())
    f = fin.set_index("samples").success
    title(fig, "Task success keeps rising with training length",
          f"finished schedules: {100 * f.iloc[0]:.0f}% at {fmt_m(f.index[0])} → {100 * f.iloc[-1]:.0f}% at "
          f"{fmt_m(f.index[-1])}; " + (f"{n_int} mid-schedule checkpoints scored" if n_int else
                                       "mid-schedule checkpoints not scored yet"))
    finish(fig, "fig_a_success_vs_samples.png")


# ---------------------------------------------------------------------------------------------------- (b), (c)
def fig_success_vs(succ, summ, col, xlabel, fname, good_msg, bad_msg, inverted_msg):
    j = succ.merge(summ[["run", "ckpt", col]], on=["run", "ckpt"], how="inner")
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for run, (c, lab) in RUN_STYLE.items():
        d = run_series(j, run)
        if len(d) == 0:
            continue
        ax.plot(d[col], 100 * d.success, "-o", color=c, ms=8, zorder=3)
        for _, r in d.iterrows():
            ax.annotate(fmt_m(r.samples), (r[col], 100 * r.success), xytext=(6, 6), textcoords="offset points",
                        fontsize=12, color=c)
        if len(d) > 1:
            ax.plot([], [], "-o", color=c, label=f"{lab}, along one schedule")
    f = j[j.kind == "finished"]
    ax.scatter(f[col], 100 * f.success, marker="D", s=110, color=AQUA, edgecolor="white", linewidth=1.5, zorder=4,
               label="schedule finished at that length")
    for _, r in f[~f.run.isin(list(RUN_STYLE))].iterrows():
        ax.annotate(r.label, (r[col], 100 * r.success), xytext=(8, -16), textcoords="offset points",
                    fontsize=12, color=INK2)
    rep = j[j.kind == "repeat"]
    if len(rep):
        ax.scatter(rep[col], 100 * rep.success, s=50, color=GREY, zorder=3, label="1M recipe, retrained")
    ax.legend(loc="best", frameon=False, fontsize=13)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("task success, 320 scenes (%)")
    rho = spearman(j[col], j.success) if len(j) >= 3 else float("nan")
    title(fig, good_msg if rho < -0.5 else inverted_msg if rho > 0.5 else bad_msg,
          f"rank correlation with success {rho:+.2f} over {len(j)} checkpoints scored on the same 320 scenes "
          f"(−1 = lower is always better)")
    finish(fig, fname)
    return j


def fig_predictors(succ, summ):
    """(e) which offline number orders the checkpoints by success?"""
    j = succ.merge(summ, on=["run", "ckpt"], how="inner")
    if len(j) < 4:
        return
    cand = [("loss", "held-out flow loss"), ("loss_train", "training-frame flow loss"),
            ("loss_t0.0_0.2", "held-out loss, t < 0.2"), ("loss_t0.4_0.6", "held-out loss, t 0.4–0.6"),
            ("loss_t0.9_1.0", "held-out loss, t > 0.9"), ("q50", "median frame loss"),
            ("energy_s8", "energy score, step 8"), ("calib_s8", "error / spread, step 8"),
            ("spread_s8", "spread of samples, step 8"), ("zero_s8", "zero-noise chunk error, step 8"),
            ("best_s8", "best-of-4 error, step 8"), ("pos_err_s8", "sampled chunk error, step 8"),
            ("pos_err_s30", "sampled chunk error, step 30"), ("pos_err_s8_train", "sampled error, training frames")]
    rows = [(lab, spearman(j[c], j.success)) for c, lab in cand if c in j]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(13, 5.5))
    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    ax.barh(y, vals, color=[BLUE if v < 0 else "#ec4647" for v in vals], height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-1, 1)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for yi, v in zip(y, vals):  # value beside the zero line, on the side away from the bar
        ax.annotate(f"{v:+.2f}", (0, yi), xytext=(-6 if v >= 0 else 6, 0), textcoords="offset points",
                    ha="right" if v >= 0 else "left", va="center", fontsize=12, color=INK2)
    ax.set_xlabel("rank correlation with task success (−1: lower value = more success, every time)")
    best, dd = rows[0], dict(rows)
    title(fig, f"Held-out flow loss ranks checkpoints backwards ({dd['held-out flow loss']:+.2f}), "
          f"{best[0]} ranks them right ({best[1]:+.2f})" if dd["held-out flow loss"] > 0.5 else
          f"Best offline predictor of success: {best[0]} ({best[1]:+.2f})",
          f"rank correlation with task success over {len(j)} checkpoints with a 320-scene score; blue: lower is better, "
          f"red: higher is better")
    finish(fig, "fig_e_success_predictors.png")


# ------------------------------------------------------------------------------------------------- mechanism
def seq_color(i, n):
    return SEQ[1 + int(round(i * (len(SEQ) - 2) / max(1, n - 1)))]


def fig_loss_by_t(lt: pd.DataFrame):
    """(d1) held-out and training loss at each noise level t, every checkpoint of the 12M run."""
    run = "nano_12M_cos"
    d = lt[lt.run == run]
    ck = sorted(d.samples.unique())
    if len(ck) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, split, name in ((axes[0], "val", "held-out demos"), (axes[1], "train", "training demos")):
        for i, s in enumerate(ck):
            e = d[(d.split == split) & (d.samples == s)].sort_values("t")
            col = seq_color(i, len(ck))
            ax.plot(e.t, e.loss, "-o", color=col, ms=5)
            if i in (0, len(ck) - 1):
                ax.annotate(fmt_m(s), (e.t.iloc[-1], e.loss.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                            va="center", fontsize=13, color=col, fontweight="bold")
        log_y(ax)
        ax.set_xlabel("noise level t (0 = clean action, 1 = pure noise)")
        ax.set_title(name)
        ax.set_xlim(0, 1.1)
    axes[0].set_ylabel("flow-matching loss (log scale)")
    v = d[d.split == "val"]
    lo, hi = v[v.samples == ck[0]].set_index("t").loss, v[v.samples == ck[-1]].set_index("t").loss
    r = hi / lo
    tr = d[d.split == "train"]
    rt = tr[tr.samples == ck[-1]].set_index("t").loss / tr[tr.samples == ck[0]].set_index("t").loss
    title(fig, "Held-out loss rises at mid noise levels; training loss falls at every noise level",
          f"12M run, {fmt_m(ck[0])} → {fmt_m(ck[-1])} (light → dark), held-out: x{r.max():.1f} at t = {r.idxmax():.2f}, "
          f"x{r.iloc[0]:.2f} at t = {r.index[0]:.2f}, x{r.iloc[-1]:.2f} at t = {r.index[-1]:.2f}")
    finish(fig, "fig_d1_loss_by_t.png")


def fig_rise_by_t(summ: pd.DataFrame):
    """(d2) where the rise of the average held-out loss comes from: each t bin's contribution, 12M run."""
    bins = [c for c in summ.columns if c.startswith("contrib_t") and not c.endswith("_train")]
    d = summ[summ.run == "nano_12M_cos"].sort_values("samples")
    if len(d) < 2:
        return
    first, last = d.iloc[0], d.iloc[-1]
    edges = [tuple(float(x) for x in b.replace("contrib_t", "").split("_")) for b in bins]
    mass = [b ** 1.5 - a ** 1.5 for a, b in edges]  # Beta(1.5, 1) probability of each bin
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    x = np.arange(len(bins))
    for i, (_, r) in enumerate(d.iloc[1:].iterrows()):
        delta = [r[b] - first[b] for b in bins]
        col = seq_color(i, len(d) - 1)
        ax.plot(x, delta, "-o", color=col, ms=6)
    ax.text(0.98, 0.97, f"each line: a later checkpoint minus {fmt_m(first.samples)}\n"
            f"light = {fmt_m(d.samples.iloc[1])}, dark = {fmt_m(d.samples.iloc[-1])}", transform=ax.transAxes,
            ha="right", va="top", fontsize=13, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:.1f}–{b:.1f}" for a, b in edges], fontsize=13)
    ax.set_xlabel("noise level t (bins of training's Beta(1.5, 1) draws)")
    ax.set_ylabel("added to the mean held-out loss")
    ax.set_title("held-out demos: rise per t bin")
    ax = axes[1]
    loss_first = [first[b.replace("contrib", "loss")] for b in bins]
    loss_last = [last[b.replace("contrib", "loss")] for b in bins]
    ax.plot(x, loss_first, "-o", color=SEQ[1], ms=6)
    ax.plot(x, loss_last, "-o", color=SEQ[6], ms=6)
    ax.plot(x, [first[b.replace("contrib", "loss") + "_train"] for b in bins], "--o", color=SEQ[1], ms=6, mfc="white")
    ax.plot(x, [last[b.replace("contrib", "loss") + "_train"] for b in bins], "--o", color=SEQ[6], ms=6, mfc="white")
    end_label(ax, x[-1], loss_last[-1], f"{fmt_m(last.samples)} held-out", SEQ[6])
    end_label(ax, x[-1], loss_first[-1], f"{fmt_m(first.samples)} held-out", SEQ[1])
    end_label(ax, x[-1], last[bins[-1].replace("contrib", "loss") + "_train"], f"{fmt_m(last.samples)} training",
              SEQ[6])
    end_label(ax, x[-1], first[bins[-1].replace("contrib", "loss") + "_train"], f"{fmt_m(first.samples)} training",
              SEQ[1])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:.1f}" for a, _ in edges], fontsize=13)
    ax.set_xlim(-0.3, len(bins) + 1.3)
    ax.set_xlabel("noise level t (bin start)")
    ax.set_ylabel("mean loss in the bin")
    ax.set_title("loss per t bin")
    tot = last["loss"] - first["loss"]
    mid = sum(last[b] - first[b] for b, (a, e) in zip(bins, edges) if a >= 0.2 - 1e-9 and e <= 0.8 + 1e-9)
    mid_mass = sum(m for m, (a, e) in zip(mass, edges) if a >= 0.2 - 1e-9 and e <= 0.8 + 1e-9)
    title(fig, f"{100 * mid / tot:.0f}% of the held-out loss rise comes from noise levels t = 0.2–0.8",
          f"12M run, {fmt_m(first.samples)} → {fmt_m(last.samples)}: held-out loss {first['loss']:.3f} → "
          f"{last['loss']:.3f}; that band holds {100 * mid_mass:.0f}% of training's t draws")
    finish(fig, "fig_d2_rise_by_t_bin.png")


def fig_quantiles(summ: pd.DataFrame, rise: pd.DataFrame):
    """(d3) mean vs quantiles of the per-frame held-out loss over training."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, run in zip(axes, RUN_STYLE):
        d = summ[summ.run == run].sort_values("samples")
        if len(d) < 2:
            continue
        for col, lab, c in (("q99", "99th percentile", SEQ[6]), ("q90", "90th", SEQ[5]),
                            ("q75", "75th", SEQ[3]), ("gridloss", "mean", INK), ("q50", "median", SEQ[1])):
            ax.plot(d.samples, d[col], "-o", color=c, ms=6, lw=2.5 if col == "gridloss" else 2)
            end_label(ax, d.samples.iloc[-1], d[col].iloc[-1], lab, c, dy=-5 if col == "gridloss" else 0)
        log2_axis(ax, [1e6, 2e6, 4e6, 8e6, 12e6] if run == "nano_12M_cos" else [1e6, 2e6, 4e6, 6e6])
        log_y(ax)
        ax.set_title(RUN_STYLE[run][1], color=RUN_STYLE[run][0])
        ax.set_xlabel("training samples (log scale)")
        ax.set_xlim(d.samples.min() / 1.2, d.samples.max() * 2.2)
    axes[0].set_ylabel("held-out loss of a frame (log scale)")
    d = summ[summ.run == "nano_12M_cos"].sort_values("samples")
    if len(d) >= 2:
        a, b = d.iloc[0], d.iloc[-1]
        rr = rise[(rise.frm.str.endswith(a.ckpt)) & (rise.to.str.endswith(b.ckpt)) &
                  rise.frm.str.startswith("nano_12M_cos") & (rise.estimate == "grid")]
        l2 = (f"12M run, {fmt_m(a.samples)} → {fmt_m(b.samples)}: median x{b.q50 / a.q50:.1f}, 90th percentile "
              f"x{b.q90 / a.q90:.1f}, 99th x{b.q99 / a.q99:.1f}")
        if len(rr):
            r = rr.iloc[0]
            l2 += (f"; {100 * r.frac_frames_rising:.0f}% of frames rise, the worst 10% carry "
                   f"{100 * r.share_top10pct_frames_by_rise:.0f}% of the rise")
        broad = b.q50 / a.q50 > 1.4
        title(fig, "The rise is broad: nearly every held-out frame gets worse, the worst ones most" if broad else
              "The rise is a tail: a few held-out frames get much worse", l2)
    finish(fig, "fig_d3_loss_quantiles.png")


def fig_gap(summ: pd.DataFrame):
    """(d4) held-out vs training loss over training: the memorisation gap."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for run, (c, lab) in RUN_STYLE.items():
        d = summ[summ.run == run].sort_values("samples")
        if len(d) < 2:
            continue
        ax.plot(d.samples, d["loss"], "-o", color=c, ms=7)
        ax.plot(d.samples, d["loss_train"], "--o", color=c, ms=7, mfc="white")
        end_label(ax, d.samples.iloc[-1], d["loss"].iloc[-1], f"{lab}, held-out demos", c)
        end_label(ax, d.samples.iloc[-1], d["loss_train"].iloc[-1], f"{lab}, training demos", c)
    log2_axis(ax, [1e6, 2e6, 4e6, 8e6, 12e6])
    ax.set_xlim(0.85e6, 30e6)
    log_y(ax)
    ax.set_xlabel("training samples (log scale)")
    ax.set_ylabel("flow-matching loss (log scale)")
    d = summ[summ.run == "nano_12M_cos"].sort_values("samples")
    if len(d) >= 2:
        a, b = d.iloc[0], d.iloc[-1]
        title(fig, "Training loss keeps falling while held-out loss rises: the expert memorises its demos",
              f"12M run, {fmt_m(a.samples)} → {fmt_m(b.samples)}: training frames {a.loss_train:.3f} → "
              f"{b.loss_train:.3f}, held-out frames {a.loss:.3f} → {b.loss:.3f} (gap x{b.loss / b.loss_train:.1f})")
    finish(fig, "fig_d4_train_vs_heldout.png")


def fig_error_vs_spread(summ: pd.DataFrame):
    """(d5) sampled-chunk position error vs spread across noises; what a sample, the zero-noise chunk and the
    best of 4 achieve over training."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axes[0]
    for run, (c, lab) in RUN_STYLE.items():
        d = summ[summ.run == run].sort_values("samples")
        if len(d) == 0:
            continue
        ax.plot(d.spread_s8, d.pos_err_s8, "-o", color=c, ms=7, label=f"{lab}, along one schedule")
        for i in sorted({0, len(d) - 1}):
            r = d.iloc[i]
            ax.annotate(fmt_m(r.samples), (r.spread_s8, r.pos_err_s8), xytext=(-8, 4) if i == 0 else (6, 6),
                        ha="right" if i == 0 else "left", textcoords="offset points", fontsize=12, color=c)
    f = summ[summ.finished & ~summ.run.isin(list(RUN_STYLE))]
    ax.scatter(f.spread_s8, f.pos_err_s8, marker="D", s=80, color=AQUA, edgecolor="white", zorder=4,
               label="other finished schedules")
    for _, r in f.iterrows():
        ax.annotate(fmt_m(r.samples), (r.spread_s8, r.pos_err_s8), xytext=(6, -14), textcoords="offset points",
                    fontsize=12, color=INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    ax.set_xlabel("spread between 4 sampled chunks (mm)")
    ax.set_ylabel("error of a sampled chunk (mm)")
    ax.set_title("held-out, step 8: error vs spread")
    ax = axes[1]
    d = summ[summ.run == "nano_12M_cos"].sort_values("samples")
    for col, lab, c, ls in (("pos_err_s8", "a sampled chunk", BLUE, "-"), ("meanchunk_s8", "mean of 4 chunks", "#6a4ce2", "-"),
                            ("zero_s8", "zero-noise chunk", INK, "-"), ("best_s8", "best of 4", BLUE, "--"),
                            ("spread_s8", "spread of 4", GREY, ":")):
        if len(d):
            ax.plot(d.samples, d[col], ls, marker="o", color=c, ms=6)
            end_label(ax, d.samples.iloc[-1], d[col].iloc[-1], lab, c, dy={"zero_s8": -7, "meanchunk_s8": 7}.get(col, 0))
    log2_axis(ax, [2e6, 4e6, 8e6, 12e6])
    ax.set_xlim(1.7e6, 40e6)
    ax.set_xlabel("training samples, 12M run (log scale)")
    ax.set_ylabel("held-out, step 8 (mm)")
    ax.set_title("what changes over training")
    if len(d) >= 2:
        a, b = d.iloc[0], d.iloc[-1]
        title(fig, "A sample gets closer to the demo because samples spread less; the mode does not move",
              f"12M run, {fmt_m(a.samples)} → {fmt_m(b.samples)}, step 8: spread {a.spread_s8:.0f} → {b.spread_s8:.0f} mm; "
              f"error of a sample {a.pos_err_s8:.1f} → {b.pos_err_s8:.1f} mm, of the zero-noise chunk {a.zero_s8:.1f} → "
              f"{b.zero_s8:.1f} mm")
    finish(fig, "fig_d5_error_vs_spread.png")


def fig_calibration(summ: pd.DataFrame):
    """(d7) are the sampled chunks calibrated? error-to-spread ratio at step 8, held-out vs training frames."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, sfx, name in ((axes[0], "", "held-out demos"), (axes[1], "_train", "training demos")):
        for run, (c, lab) in RUN_STYLE.items():
            d = summ[summ.run == run].sort_values("samples")
            if len(d) < 2:
                continue
            ax.plot(d.samples, d[f"pos_err_s8{sfx}"], "-o", color=c, ms=7)
            ax.plot(d.samples, d[f"spread_s8{sfx}"], ":o", color=c, ms=6, mfc="white")
            short = lab.split()[0]
            end_label(ax, d.samples.iloc[-1], d[f"pos_err_s8{sfx}"].iloc[-1], f"{short}: error to demo", c)
            end_label(ax, d.samples.iloc[-1], d[f"spread_s8{sfx}"].iloc[-1], f"{short}: spread", c)
        log2_axis(ax, [1e6, 2e6, 4e6, 8e6, 12e6])
        ax.set_xlim(0.85e6, 45e6)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("training samples (log scale)")
        ax.set_title(name)
    axes[0].set_ylabel("hand position at step 8 (mm)")
    d = summ[summ.run == "nano_12M_cos"].sort_values("samples")
    if len(d) >= 2:
        a, b = d.iloc[0], d.iloc[-1]
        title(fig, "Calibrated on training demos, over-confident on held-out demos",
              f"error / spread (1 = the demo looks like one more sample), 12M run {fmt_m(a.samples)} → "
              f"{fmt_m(b.samples)}: held-out {a.calib_s8:.1f} → {b.calib_s8:.1f}, training {a.calib_s8_train:.2f} → "
              f"{b.calib_s8_train:.2f}")
    finish(fig, "fig_d7_calibration.png")


def fig_per_task(pt: pd.DataFrame, succ: pd.DataFrame):
    """(d6) per task, 12M run, earliest vs last checkpoint: held-out loss, sampled-chunk error, spread, success."""
    run = "nano_12M_cos"
    d = pt[(pt.run == run) & (pt.split == "val")]
    ck = sorted(d.samples.unique())
    if len(ck) < 2:
        return
    a, b = d[d.samples == ck[0]].set_index("task"), d[d.samples == ck[-1]].set_index("task")
    order = list((b["loss"] / a["loss"]).sort_values().index)
    sa = succ[(succ.run == run) & (succ.samples == ck[0])]
    sb = succ[(succ.run == run) & (succ.samples == ck[-1])]
    panels = [("loss", "flow loss"), ("pos_s8", "error, step 8 (mm)"), ("spread_s8", "spread, step 8 (mm)")]
    if len(sa) and len(sb):
        panels.append(("success", "success (%)"))
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 5.5), sharey=True)
    y = np.arange(len(order))
    for ax, (col, name) in zip(axes, panels):
        if col == "success":
            va = [100 * sa.iloc[0][f"success_{t}"] for t in order]
            vb = [100 * sb.iloc[0][f"success_{t}"] for t in order]
        else:
            va, vb = a.loc[order, col].values, b.loc[order, col].values
        for i in range(len(order)):
            ax.plot([va[i], vb[i]], [y[i], y[i]], color="#d0d0d0", lw=3, zorder=1)
        ax.scatter(va, y, s=70, color=SEQ[1], zorder=2, label=fmt_m(ck[0]))
        ax.scatter(vb, y, s=70, color=SEQ[6], zorder=3, label=fmt_m(ck[-1]))
        ax.set_title(name, fontsize=14)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order, fontsize=13)
    up = int((b["loss"] > a["loss"]).sum())
    down = int((b["pos_s8"] < a["pos_s8"]).sum())
    sp = int((b["spread_s8"] < a["spread_s8"]).sum())
    l2 = f"12M run, {fmt_m(ck[0])} → {fmt_m(ck[-1])} (light → dark), held-out frames, ~128 per task"
    if len(sa) and len(sb):
        su = sum(sb.iloc[0][f"success_{t}"] > sa.iloc[0][f"success_{t}"] for t in TASKS)
        l2 += f"; success rises in {su} of 8"
    title(fig, f"In every task the pattern repeats: loss up in {up} of 8, error down in {down}, spread down in {sp}"
          if min(up, down, sp) == 8 else
          f"Per task: loss up in {up} of 8, sampled error down in {down}, spread down in {sp}", l2)
    finish(fig, "fig_d6_per_task.png")


def main():
    succ = load_success()
    summ = pd.read_csv(RES / "ckpt_summary.csv")
    lt = pd.read_csv(RES / "loss_by_t_grid.csv")
    rise = pd.read_csv(RES / "rise_top10.csv") if (RES / "rise_top10.csv").stat().st_size > 5 else pd.DataFrame(
        columns=["frm", "to", "estimate"])
    j = succ.merge(summ, on=["run", "ckpt"], how="left", suffixes=("", "_offline"))
    j.to_csv(RES / "success_join.csv", index=False, float_format="%.5g")
    print(succ[["eval", "run", "ckpt", "samples", "kind", "success"]].to_string())
    fig_success_vs_samples(succ)
    fig_success_vs(succ, summ, "loss", "held-out flow-matching loss (2048 frames, training's t distribution)",
                   "fig_b_success_vs_loss.png", "Lower held-out flow loss goes with higher success",
                   "Held-out flow loss does not order checkpoints by success",
                   "Held-out flow loss orders checkpoints backwards: the higher the loss, the higher the success")
    fig_success_vs(succ, summ, "pos_err_s8", "hand position error at step 8 of a sampled chunk (mm, 1024 held-out frames)",
                   "fig_c_success_vs_pos_err.png", "Position error of a sampled chunk orders checkpoints by success",
                   "Position error of a sampled chunk does not order checkpoints by success",
                   "Position error of a sampled chunk orders checkpoints backwards")
    fig_predictors(succ, summ)
    fig_loss_by_t(lt)
    fig_rise_by_t(summ)
    fig_quantiles(summ, rise)
    fig_gap(summ)
    fig_error_vs_spread(summ)
    fig_calibration(summ)
    fig_per_task(pd.read_csv(RES / "per_task.csv"), succ)


if __name__ == "__main__":
    main()
