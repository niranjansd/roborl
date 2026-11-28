"""Figures for tab "Learning-rate schedules" (CPU, system python3 -I).

    python3 -I make_lr_figs.py      # needs ~/data/learnrl/vla_eval/<run>_metrics.jsonl (ledger.py syncs them)

fig_lr_ours.png    held-out hand-position error vs training samples for the three cosine runs (1M, 3M, 6M schedules):
                   at equal samples, the run whose learning rate has decayed further has the lower error
fig_lr_shapes.png  the schedule shapes the literature compares, drawn for a 1M-sample run
fig_lr_ema.png     one run's last weights against their running average (EMA 0.999) during a 1M cosine
"""
import json
from pathlib import Path

import numpy as np

EVAL = Path.home() / "data/learnrl/vla_eval"
OUT = Path.home() / "data/learnrl/reports/lrsched"
INK, GREY = "#1f2328", "#8a919c"
RUNS = [("pilot run: schedule set for 3M", EVAL / "nano_bc1_metrics.jsonl", GREY, 3.0),
        ("E(a): schedule set for 1M", EVAL / "nano_ea_1M_cos_metrics.jsonl", INK, 1.0),
        ("E(b): schedule set for 6M", EVAL / "nano_eb_6M_cos_metrics.jsonl", "#c2410c", 6.0)]


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": GREY, "xtick.color": INK, "ytick.color": INK})
    return plt


def rows(f):
    r = [json.loads(x) for x in open(f)]
    v = {}
    for x in r:
        if "val_loss" in x:
            v[x["samples"]] = x  # the last row at a sample count wins (the end-of-run duplicate)
    t = [x for x in r if "lr" in x]
    return sorted(v.values(), key=lambda x: x["samples"]), t


def at(f, samples):
    v, t = rows(f)
    r = min(v, key=lambda x: abs(x["samples"] - samples))
    lr = np.interp(r["samples"], [x["samples"] for x in t], [x["lr"] for x in t]) / 1e-4
    return r["pos_err_mm_step8"], lr


def fig_ours():
    """Held-out error at equal training, grouped by sample count, one bar per run, labelled with its learning rate."""
    plt = plt_()
    fig, ax = plt.subplots(figsize=(13, 6), dpi=130)
    groups = [(1e6, [RUNS[1], RUNS[0], RUNS[2]]), (3e6, [RUNS[0], RUNS[2]])]
    xt, xl = [], []
    x0 = 0
    for samples, runs in groups:
        for k, (label, f, c, _) in enumerate(runs):
            err, lr = at(f, samples)
            x = x0 + k
            # dots, not bars: the axis does not start at zero, and a truncated bar would exaggerate the gap
            ax.plot(x, err, "o", color=c, ms=24, mec="white", mew=2.5, zorder=5)
            ax.text(x, err + 0.45, f"{err:.1f} mm", ha="center", va="bottom", fontsize=16, fontweight="bold",
                    color=INK)
            xt.append(x)
            xl.append(f"{label.split(':')[0]}\nlearning rate\nat {lr:.1%} of peak".replace(".0%", "%"))
        ax.text(x0 + (len(runs) - 1) / 2, 48.3, f"after {samples / 1e6:.0f}M samples", ha="center", fontsize=16,
                color=INK)
        x0 += len(runs) + 0.8
    ax.set_xticks(xt, xl, fontsize=13)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(39, 49.5)
    ax.grid(axis="y", color="#e6e8eb", lw=1)
    ax.set_axisbelow(True)
    ax.set_ylabel("held-out hand-position error\nat the 8th action (mm, lower = better)")
    ax.set_title("Our runs: held-out error at equal training, by how far the learning rate had decayed", loc="left",
                 pad=58)
    ax.text(0, 1.02, "One recipe, three cosine schedules: E(a) set for 1M samples, the pilot run for 3M, E(b) for 6M. "
            "Error measured\non 19,655 frames from held-out demos. One run per dot; one run's consecutive measurements"
            "\nmove by up to 1.4 mm, so gaps under ~1 mm are not resolved.", transform=ax.transAxes, fontsize=13,
            color=INK, va="bottom")
    fig.savefig(OUT / "fig_lr_ours.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_lr_ours.png")


def fig_shapes():
    plt = plt_()
    n, warm = 1.0, 0.064  # 1M samples; 1,000 steps of 64 = 64k samples of warm-up
    x = np.linspace(0, n, 800)
    lin_warm = np.clip(x / warm, 0, 1)
    f = np.clip((x - warm) / (n - warm), 0, 1)
    shapes = [
        ("cosine to 2.5% (ours now)", INK, "-", lin_warm * (0.025 + 0.975 * 0.5 * (1 + np.cos(np.pi * f)))),
        ("linear to zero", "#2a6fdb", "-", lin_warm * (1 - f)),
        ("warmup-stable-decay: constant, then a 20% cooldown to zero", "#c2410c", "-",  # 1 - sqrt cooldown, as ours
         lin_warm * np.where(x < 0.8 * n, 1.0, 1 - np.sqrt(np.clip((x - 0.8 * n) / (0.2 * n), 0, 1)))),
        ("cosine to a 10% floor", GREY, "--", lin_warm * (0.10 + 0.90 * 0.5 * (1 + np.cos(np.pi * f)))),
    ]
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=130)
    for label, c, ls, y in shapes:
        ax.plot(x, y * 100, color=c, ls=ls, lw=3)
    ax.annotate("cosine to 2.5% (ours now)", (0.30, 85.4), xytext=(0.12, 30), fontsize=14, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=1.2))
    fl = lambda xx: 100 * (1 - (xx - warm) / (n - warm))  # noqa: E731  the linear schedule, for its label
    fc = lambda xx: 100 * (0.10 + 0.45 * (1 + np.cos(np.pi * (xx - warm) / (n - warm))))  # noqa: E731
    ax.annotate("linear to zero", (0.40, fl(0.40)), xytext=(0.50, 80), fontsize=14, color="#2a6fdb",
                arrowprops=dict(arrowstyle="-", color="#2a6fdb", lw=1.2))
    ax.annotate("cosine to a 10% floor: the schedule\nthe literature's 0.8–3% loss gaps are against",
                (0.90, fc(0.90)), xytext=(0.50, 58), fontsize=14, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=1.2))
    ax.text(0.52, 103.5, "warmup-stable-decay: constant, then a 20% cooldown to zero (rate × (1 − √fraction done))",
            fontsize=14, color="#c2410c", ha="center")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("fraction of the run")
    ax.set_ylabel("learning rate (% of peak)")
    ax.set_title("The schedule shapes the literature compares, for one run", loc="left")
    fig.savefig(OUT / "fig_lr_shapes.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_lr_shapes.png")


# peak lr and batch size as each source states them (see tab "Learning-rate schedules" for the references)
PEAKS = [("1st-place RoboEval solution (π0.5), base rate", 1.36e-4, 2816, "#c2410c"),
         ("1st-place solution, its action expert (2× base)", 2.72e-4, 2816, "#c2410c"),
         ("openpi π0 / π0.5 fine-tune default", 2.5e-5, 32, "#c2410c"),
         ("openpi π0.5 LIBERO fine-tune", 5e-5, 256, "#c2410c"),
         ("ACT (ALOHA)", 1e-5, 8, GREY),
         ("GR00T N1 post-training", 1e-4, 128, GREY),
         ("Diffusion Policy", 1e-4, 64, GREY),
         ("SmolVLA (simulation fine-tune)", 1e-4, 64, GREY),
         ("ours (copied from SmolVLA)", 1e-4, 64, INK),
         ("Octo fine-tune", 3e-4, 256, GREY)]


def fig_peaks():
    """Peak learning rates, rescaled to our batch of 64 with the square-root rule for Adam (lr ~ sqrt(batch))."""
    plt = plt_()
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=130)
    rows_ = sorted(PEAKS, key=lambda r: r[1] * (64 / r[2]) ** 0.5)
    for i, (name, lr, b, c) in enumerate(rows_):
        v = lr * (64 / b) ** 0.5
        ax.plot(v, i, "o", color=c, ms=15, mec="white", mew=2, zorder=5)
        ax.text(v * 1.12, i, f"{v:.1e}".replace("e-0", "e-"), va="center", fontsize=14, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(8e-6, 3e-4)
    ax.set_yticks(range(len(rows_)), [f"{r[0]}\nbatch {r[2]:,}" for r in rows_], fontsize=13)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([1e-5, 3e-5, 1e-4, 3e-4], ["1e-5", "3e-5", "1e-4", "3e-4"])
    ax.grid(axis="x", color="#e6e8eb", lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("peak learning rate, rescaled to batch 64 (log scale)")
    ax.set_title("Peak learning rates in robot policies, at our batch size", loc="left", pad=62)
    ax.text(0, 1.02, "Rescaled with the square-root rule for Adam, lr × sqrt(64 / batch): a heuristic.\nOrange: the "
            "π0 family, including the 1st-place solution.\nGrey: other robot policies. Black: ours.",
            transform=ax.transAxes, fontsize=13, color=INK, va="bottom")
    fig.savefig(OUT / "fig_lr_peaks.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_lr_peaks.png")


def fig_ema():
    """One run's last weights against its running average, on held-out frames, through a 1M-sample cosine."""
    f = EVAL / "nano_ema_1M_metrics.jsonl"
    if not f.exists():
        return
    v, t = rows(f)
    v = [r for r in v if "ema_pos_err_mm_step8" in r]
    x = np.array([r["samples"] for r in v]) / 1e6
    raw = np.array([r["pos_err_mm_step8"] for r in v])
    ema = np.array([r["ema_pos_err_mm_step8"] for r in v])
    lr = np.interp(x * 1e6, [r["samples"] for r in t], [r["lr"] for r in t]) / 1e-4
    plt = plt_()
    fig, ax = plt.subplots(figsize=(13, 6), dpi=130)
    ax.plot(x, raw, "o-", color=INK, lw=2.4, ms=11, mec="white", mew=2)
    ax.plot(x, ema, "o-", color="#0f8a7e", lw=2.4, ms=11, mec="white", mew=2)
    ax.text(x[0] + 0.03, raw[0], f"last weights: {raw[0]:.1f} mm", ha="left", va="center", fontsize=15, color=INK)
    ax.text(x[0] - 0.03, ema[0], f"average of weights\n(EMA 0.999): {ema[0]:.1f} mm", ha="right", va="center",
            fontsize=15, color=INK)
    ax.text(x[-1] + 0.02, (raw[-1] + ema[-1]) / 2, f"last {raw[-1]:.1f}, average {ema[-1]:.1f} mm:\nthe same within noise",
            ha="left", va="center", fontsize=15, color=INK)
    ax.set_xticks(x, [f"{s:.2f}M\nrate {l:.0%}\nof peak" if l >= 0.1 else f"{s:.2f}M\nrate {l:.1%}\nof peak"
                      for s, l in zip(x, lr)], fontsize=13.5)
    ax.set_xlim(-0.2, 1.48)
    ax.set_ylabel("held-out hand-position error\nat the 8th action (mm, lower = better)")
    ax.set_xlabel("training samples seen, and the learning rate at that point (cosine set for 1M samples)")
    ax.grid(axis="y", color="#e6e8eb", lw=1)
    ax.set_axisbelow(True)
    ax.set_title("Weight averaging helps while the learning rate is high, and adds nothing measurable once it has decayed",
                 loc="left", pad=40)
    ax.text(0, 1.02, "One training run (E(a)'s recipe, same seed), scored two ways on 19,655 frames from held-out "
            "demos. One run's consecutive\nmeasurements move by up to 1.4 mm, so gaps under ~1 mm are not resolved.",
            transform=ax.transAxes, fontsize=13, color=INK, va="bottom")
    fig.savefig(OUT / "fig_lr_ema.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / "fig_lr_ema.png")


if __name__ == "__main__":
    fig_ours()
    fig_shapes()
    fig_peaks()
    fig_ema()
