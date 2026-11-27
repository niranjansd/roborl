"""Figures and table for the "Small-model track" tab: what a ~100M policy costs on this PC vs the real recipe.

    python3 -I make_smallmodel_figs.py

Inputs: bench.json (bench_small_policy.py, measured on this PC's RTX 5090), the L0 run timings
(~/code/learnrl/runs/l0_eval, l0_record), the demo dataset's meta/info.json counts, and the real-recipe costs of
RoboEval tab 9 (cost_h200.csv). Outputs: fig_cost_ladder.png, fig_throughput.png, fig_mini_arch.png, costs.csv.
"""
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "smallmodel"  # figures and data live outside the repo
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12.5,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})

bench = json.loads((HERE / "bench.json").read_text())
thr = {(r["n_cams"], r["res"]): max(x["samples_per_s"] for x in bench["train"]
                                     if (x["n_cams"], x["res"]) == (r["n_cams"], r["res"])) for r in bench["train"]}

# ---- assumptions (all stated on the page) -------------------------------------------------------------------
BC_SAMPLES = 20e6            # my assumption: ~49 epochs of all 411k demo frames, ~165 of the 121k PR frames
POWER_USD_H = (0.10, 0.35)   # whole PC under load ~0.65-0.85 kW at $0.15-0.40/kWh (assumption)
OVERHEAD = (1.0, 1.5)        # data loading + periodic eval on top of measured pure compute (assumption)
# pi0.5 on 1x H200, derived in RoboEval tab 9: 42k steps x batch 96 = 4.03M samples in 106-161 GPU-h
PI05_SPS = (42_000 * 96 / (161 * 3600), 42_000 * 96 / (106 * 3600))

h128 = BC_SAMPLES / thr[(3, 128)] / 3600
h256 = BC_SAMPLES / thr[(5, 256)] / 3600
rows = [  # (group, label, hours_lo, hours_hi, usd_lo, usd_hi, basis)
    ("mini", "100M BC · 3 cams 128 px", h128 * OVERHEAD[0], h128 * OVERHEAD[1], None, None, "measured compute + assumed overhead"),
    ("mini", "100M BC · 5 cams 256 px", h256 * OVERHEAD[0], h256 * OVERHEAD[1], None, None, "measured compute + assumed overhead"),
    ("mini", "100M RL loop · 2 days", 48, 48, None, None, "wall-clock, as the paper's L3"),
    ("mini", "100M full recipe · 9–25 days", 9 * 24, 25 * 24, None, None, "author's 9 days; up to 25 with CPU rendering"),
    ("real", "π0.5 L2 · BC", None, None, 80, 600, "RoboEvalSolution tab 9"),
    ("real", "π0.5 L3 · 2-day RL loop", None, None, 180, 3170, "RoboEvalSolution tab 9"),
    ("real", "π0.5 L4 · full recipe", None, None, 7000, 20100, "RoboEvalSolution tab 9"),
]
out = []
for g, lab, hlo, hhi, ulo, uhi, basis in rows:
    if g == "mini":
        ulo, uhi = hlo * POWER_USD_H[0], hhi * POWER_USD_H[1]
    out.append(dict(group=g, rung=lab, hours_lo=hlo, hours_hi=hhi, usd_lo=ulo, usd_hi=uhi, basis=basis))
with open(HERE / "costs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    for r in out:
        w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


def money(x):
    return f"\\${x:,.0f}" if x >= 10 else (f"\\${x:.1f}" if x >= 1 else f"\\${x:.2f}")  # \$: not mathtext


# ---- Fig 1: cost ladder -----------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 6))
ys = [7, 6, 5, 4, 2, 1, 0]
for y, r in zip(ys, out):
    c = ORANGE if r["group"] == "mini" else BLUE
    lo, hi = r["usd_lo"], r["usd_hi"]
    ax.barh(y, hi - lo if hi > lo * 1.02 else lo * 0.06, left=lo, height=0.52, color=c, edgecolor="white", lw=2)
    ax.text(hi * 1.25, y, f"{money(lo)}–{money(hi)}", va="center", fontsize=12.5, color=INK)
ax.set_xscale("log")
ax.set_xlim(0.15, 3e5)
ax.set_yticks(ys, [r["rung"] for r in out])
ax.set_xlabel("cost per run, US$ (log scale; bar = range)")
ax.axhline(3, color=GRID, lw=1.5)
ax.text(0.17, 7.45, "on this PC: electricity only", color=ORANGE, fontsize=12.5, fontweight="bold", va="bottom")
ax.text(0.17, 2.45, "rented H200s (tab 9)", color=BLUE, fontsize=12.5, fontweight="bold", va="bottom")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_title("A 100M-parameter policy costs dollars on this PC; the 2.83B π0.5 recipe costs hundreds to thousands",
             loc="left", fontsize=14.5, pad=14)
fig.savefig(HERE / "fig_cost_ladder.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- Fig 2: training throughput -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 4.6))
bars = [("π0.5 2.83B · 5 cams 256 px · 1× H200 (derived)", PI05_SPS, BLUE),
        ("mini 98M · 5 cams 256 px · RTX 5090 (measured)", (thr[(5, 256)],) * 2, ORANGE),
        ("mini 97M · 3 cams 128 px · RTX 5090 (measured)", (thr[(3, 128)],) * 2, ORANGE)]
for y, (lab, (lo, hi), c) in zip([2, 1, 0], bars):
    ax.barh(y, hi, height=0.5, color=c, edgecolor="white", lw=2, hatch="//" if c == BLUE else None)
    txt = f"{lo:.0f}–{hi:.0f} samples/s" if hi > lo * 1.02 else f"{hi:,.0f} samples/s"
    hrs = BC_SAMPLES / ((lo + hi) / 2) / 3600
    ax.text(hi * 1.15, y, f"{txt}   →  {hrs:,.0f} GPU-h for 20M samples", va="center", fontsize=12.5)
ax.set_xscale("log")
ax.set_xlim(1, 2e5)
ax.set_yticks([2, 1, 0], [b[0] for b in bars])
ax.set_xlabel("training samples per second (log scale)")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_title("Training speed: the mini policy on this PC vs π0.5 on a rented H200", loc="left")
fig.savefig(HERE / "fig_throughput.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- Fig 3: mini policy architecture ------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, ls="-", fs=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=2,
                                ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.8))


LB, LO, LG = "#dceafb", "#fde3d6", "#eeeeee"
box(0.2, 4.0, 2.4, 1.1, "3 cameras\n128×128 RGB", LB, BLUE)
box(3.1, 4.0, 2.6, 1.1, "ResNet-18, shared\n11.2M · 4×4 grid/cam", LB, BLUE)
box(6.2, 4.0, 1.9, 1.1, "48 image\ntokens", LB, BLUE)
box(0.2, 2.25, 2.4, 1.3, "task · advantage\n(good / bad / null)\nstate · flow time t", LO, ORANGE)
box(3.1, 2.25, 2.6, 1.3, "embeddings\n4 tokens\n(adv. dropped → CFG)", LO, ORANGE)
box(0.2, 0.5, 2.4, 1.3, "noisy action chunk\n30 × 14\n+ value query", LG, GREY)
box(3.1, 0.5, 2.6, 1.3, "linear in\n31 tokens", LG, GREY)
box(8.6, 1.2, 2.0, 3.2, "Transformer\n12 layers\nd = 768\n85M\n\n83 tokens", "#f6f6f6", INK2, fs=12.5)
box(11.0, 3.0, 1.85, 1.2, "velocity\n30 × 14", LG, GREY)
box(11.0, 1.3, 1.85, 1.2, "17 values\n(critic)", LG, GREY)
for (x0, y0, x1, y1) in [(2.6, 4.55, 3.1, 4.55), (5.7, 4.55, 6.2, 4.55), (8.1, 4.55, 8.6, 3.9), (2.6, 2.9, 3.1, 2.9),
                         (5.7, 2.9, 8.6, 2.8), (2.6, 1.15, 3.1, 1.15), (5.7, 1.15, 8.6, 1.7), (10.6, 3.4, 11.0, 3.5),
                         (10.6, 2.0, 11.0, 1.9)]:
    arrow(x0, y0, x1, y1)
ax.text(0.2, 5.35, "Mini policy, 97M parameters: the author's token layout (task, advantage, state, action chunk, value query) at ~1/29 the size",
        fontsize=14.5, color=INK)
ax.text(6.2, 0.12, "π0.5 in the same slots: SigLIP 400M → 1,280 image tokens · Gemma 2B · 300M action expert "
        "· ≈ 2.83B trained", fontsize=12, color=INK2, ha="center")
fig.savefig(HERE / "fig_mini_arch.png", dpi=130, bbox_inches="tight")
plt.close(fig)

for r in out:
    print(f"{r['rung']:34s} h {r['hours_lo'] or 0:7.1f}-{r['hours_hi'] or 0:7.1f}  $ {r['usd_lo']:9.2f}-{r['usd_hi']:9.2f}")
print("pi05 sps", PI05_SPS, "thr", thr, "h128", h128, "h256", h256)
