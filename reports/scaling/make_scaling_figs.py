"""Figures and tables for the "Pretraining scaling laws" tab: what a 2M -> 100M robot-pretraining sweep would need.

    python3 -I make_scaling_figs.py

Inputs: family.json (bench_scaling_family.py, measured on this PC's RTX 5090), the demo counts of the public
RoboEval dataset (HF meta/info.json, summed in the session), the L0 recording rate, and published dataset sizes.
Outputs: fig_data_hours.png, fig_isoflop.png, sweep.csv.
"""
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "scaling"  # figures and data live outside the repo
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
RAMP = ["#a9cdf5", "#5fa3ec", "#257de0", "#16559e"]          # sequential blue, light -> dark = small -> large budget
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12.5,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})

fam = json.loads((HERE / "family.json").read_text())
TOK = fam["tokens_per_sample"]
sizes = {k: (v["params"], v["samples_per_s"]) for k, v in fam["train"].items()}

# ---- data facts -----------------------------------------------------------------------------------------------
ROBOEVAL_FRAMES, ROBOEVAL_HZ = 411_158, 20          # all 30 variants, HF meta/info.json
DROID_HOURS, DROID_HZ = 350, 15                      # DROID paper: 350 h; 15 Hz is my assumption for the frame count
DROID_FRAMES = DROID_HOURS * 3600 * DROID_HZ
GEN_FRAMES_PER_H = (140 * 130, 400 * 130)            # L0 recording rate (eps/h, measured / est.) x ~130 frames/episode
EPOCH_CAP = 4                                        # repeats beyond ~4 epochs start to cost (Muennighoff et al. 2023)

hours = [
    ("Pearce et al. 2024, game BC scaling study\n(1.63B frames at 10 Hz)", 1.63e9 / 10 / 3600, None, GREY),
    ("π0 robot pre-training\n(own data, besides OXE/DROID/Bridge)", 10_000, None, BLUE),
    ("DROID, open Franka dataset", DROID_HOURS, None, GREY),
    ("one week of scripted RoboEval demos\non this PC (CPU rendering, est.)",
     7 * 24 * GEN_FRAMES_PER_H[0] / (ROBOEVAL_HZ * 3600), 7 * 24 * GEN_FRAMES_PER_H[1] / (ROBOEVAL_HZ * 3600), ORANGE),
    ("RoboEval human demos (all 30 variants)", ROBOEVAL_FRAMES / ROBOEVAL_HZ / 3600, None, ORANGE),
]

fig, ax = plt.subplots(figsize=(13, 5.6))
for y, (lab, lo, hi, c) in zip(range(len(hours))[::-1], hours):
    top = hi or lo
    ax.barh(y, top, height=0.55, color=c, edgecolor="white", lw=2)
    if hi:
        ax.barh(y, lo, height=0.55, color=c, edgecolor="white", lw=2, alpha=0.55)
    txt = f"{lo:,.0f}–{hi:,.0f} h" if hi else (f"{lo:,.0f} h" if lo >= 10 else f"{lo:.1f} h")
    ax.text(top * 1.3, y, txt, va="center", fontsize=12.5)
ax.set_xscale("log")
ax.set_xlim(1, 3e5)
ax.set_yticks(range(len(hours))[::-1], [h[0] for h in hours])
ax.set_xlabel("hours of demonstration data (log scale)")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_title("Data, not compute, is the gap: π0 pre-trained on ~10,000 robot hours; we have 6", loc="left", pad=12)
fig.savefig(HERE / "fig_data_hours.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- iso-FLOP sweep plan --------------------------------------------------------------------------------------
BUDGETS = [1e16, 1e17, 1e18, 1e19]
rows = []
for C in BUDGETS:
    for name, (n, sps) in sizes.items():
        samples = C / (6 * n * TOK)
        rows.append(dict(budget_flops=C, size=name, params=n, samples=samples, gpu_h=samples / sps / 3600,
                         epochs_roboeval=samples / ROBOEVAL_FRAMES, epochs_droid=samples / DROID_FRAMES))
with open(HERE / "sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

fig, ax = plt.subplots(figsize=(13, 6))
ns = [v[0] for v in sizes.values()]
for C, c in zip(BUDGETS, RAMP):
    pts = [r for r in rows if r["budget_flops"] == C]
    tot = sum(r["gpu_h"] for r in pts)
    xs, ys = [r["params"] for r in pts], [r["samples"] for r in pts]
    ax.plot(xs, ys, color=c, lw=2.2, zorder=2)
    for r in pts:
        clean = r["epochs_droid"] <= EPOCH_CAP
        ax.scatter(r["params"], r["samples"], s=70, zorder=3, color=c if clean else "white", edgecolor=c, lw=2)
    tot_s = f"{tot:,.0f}" if tot >= 10 else f"{tot:.1f}"
    ax.text(xs[-1] * 1.12, ys[-1], f"{C:.0e} FLOPs · {tot_s} GPU-h for all 6 sizes".replace("e+", "e"),
            va="center", fontsize=12.5, color=INK)
for cap, lab, c in [(EPOCH_CAP * ROBOEVAL_FRAMES, "4 epochs of the RoboEval human demos", ORANGE),
                    (EPOCH_CAP * DROID_FRAMES, "4 epochs of DROID", INK2)]:
    ax.hlines(cap, 1.6e6, 1.08e8, color=c, lw=2, ls="--", zorder=1, label=f"{lab} ({cap / 1e6:,.1f}M samples)")
ax.legend(loc="upper right", frameon=False)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1.6e6, 1.5e9)
ax.set_xticks(ns, [k for k in sizes])
ax.minorticks_off()
ax.set_xlabel("trained parameters")
ax.set_ylabel("training samples per run")
ax.grid(color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_title("Iso-FLOP sweep on the RTX 5090: compute is cheap, unique data runs out (hollow = over 4 epochs of DROID)",
             loc="left", fontsize=14, pad=12)
fig.savefig(HERE / "fig_isoflop.png", dpi=130, bbox_inches="tight")
plt.close(fig)

for C in BUDGETS:
    pts = [r for r in rows if r["budget_flops"] == C]
    print(f"C={C:.0e}: total {sum(r['gpu_h'] for r in pts):6.1f} GPU-h; " + "  ".join(
        f"{r['size']}: {r['samples']/1e6:7.1f}M samp, {r['gpu_h']:5.2f} h, {r['epochs_roboeval']:6.1f} ep RE, "
        f"{r['epochs_droid']:5.2f} ep DROID" for r in pts))
print("DROID frames", DROID_FRAMES, "roboeval hours", ROBOEVAL_FRAMES / 20 / 3600,
      "gen hours/week", [7 * 24 * g / 72000 for g in GEN_FRAMES_PER_H], "pearce h", 1.63e9 / 36000)
