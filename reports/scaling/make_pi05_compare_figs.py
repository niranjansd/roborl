"""Figures for the "Pretraining plan vs π0.5" tab.

    python3 -I make_pi05_compare_figs.py   -> fig_pi05_pipeline.png, fig_pi05_ratio.png

π0.5 numbers: π0.5 paper (arXiv 2504.16054) and the openpi config in this repo (pi05=True: 3.35B parameters,
action horizon 50, 224 px images = 256 tokens each). Our numbers: tab 11 plan, family.json, features.json.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "scaling"  # figures and data live outside the repo
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
LB, LO = "#e3eefc", "#fde8dd"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12.5,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})

# ---- Fig 1: the two pipelines, stage by stage ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 7.6))
ax.set_xlim(0, 13)
ax.set_ylim(0, 7.75)
ax.axis("off")
X = [0.05, 3.3, 6.55, 9.8]
W = 3.1
stages = ["1 · Starting point", "2 · Pre-training", "3 · Post-training / fine-tuning", "4 · Inference"]
pi05 = ["PaliGemma VLM\nSigLIP 415M + Gemma 2B\ntrained by Google on\nweb image–text pairs",
        "280k steps, next-token loss\non text and FAST tokens\nMM 400 h · ME · CE (+OXE)\nHL · WD · no action expert",
        "80k steps: add a new\nflow expert (~0.4B params)\nMM + ME successes · WD\nHL · VI (verbal instr.)",
        "predict subtask in text,\nthen a 50-step chunk\n4 cameras · 3.35B params\n(Larchenko fine-tunes this)"]
ours = ["frozen ImageNet CNN\nResNet-18, 11M\nfeatures computed once\n(v2: SigLIP-B, 86M)",
        "6 sizes, 2M → 100M\n1e16–1e18 FLOPs\nflow-matching loss only\nDROID 350 h, 1 robot",
        "fine-tune on RoboEval\nPR-variant demos\npretrained vs from-scratch\ntwins at every size",
        "task token, then a\n30-step chunk\n3 cameras at 128 px\n50 episodes/task in sim"]
verdict = ["↓ ~260× smaller, frozen\n✗ no language model",
           "✓ many sources → then target\n✗ FAST stage, web, subtasks",
           "✓ same idea: post-train\non the target robot",
           "✗ no subtask step\n✓ action chunking kept"]
for i, s in enumerate(stages):
    ax.text(X[i] + W / 2, 7.5, s, ha="center", va="center", fontsize=13.5, fontweight="bold")
for lane, texts, fc, ec, y in [("π0.5", pi05, LB, BLUE, 4.55), ("our plan", ours, LO, ORANGE, 0.35)]:
    ax.text(0.05, y + 2.2, lane, fontsize=13.5, fontweight="bold", color=ec, va="bottom")
    for i, t in enumerate(texts):
        ax.add_patch(FancyBboxPatch((X[i], y), W, 2.05, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=2))
        ax.text(X[i] + W / 2, y + 1.02, t, ha="center", va="center", fontsize=12.2)
        if i < 3:
            ax.annotate("", xy=(X[i + 1] - 0.02, y + 1.02), xytext=(X[i] + W + 0.02, y + 1.02),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.8))
for i, v in enumerate(verdict):
    ax.text(X[i] + W / 2, 3.45, v, ha="center", va="center", fontsize=12, color=INK,
            bbox=dict(boxstyle="round,pad=0.35", fc="#f4f4f4", ec=GREY, lw=1.2))
ax.text(13, 0.02, "✓ kept   ↓ scaled down   ✗ dropped", ha="right", va="bottom", fontsize=12, color=INK2)
fig.savefig(HERE / "fig_pi05_pipeline.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---- Fig 2: ours / π0.5 per ingredient ----------------------------------------------------------------------
rows = [  # label, ours_lo, ours_hi, pi05, note
    ("trained parameters", 2.07e6, 99.8e6, 3.35e9, "2M–100M vs 3.35B"),
    ("robot hours in pre-training", 355.7, None, 10_000, "DROID + RoboEval vs π0's ~10k h*"),
    ("image tokens per frame", 48, None, 768, "3×16 vs 3 cameras × 256"),
    ("robot embodiments", 2, None, 22, "2 vs ≥ 22 (OXE alone has 22)"),
    ("action chunk length", 30, None, 50, "30 vs 50 steps"),
    ("training scenes", 564, None, 100, "DROID 564 scenes vs ~100 MM homes*"),
]
fig, ax = plt.subplots(figsize=(13, 5.6))
for y, (lab, lo, hi, ref, note) in zip(range(len(rows))[::-1], rows):
    r_lo, r_hi = lo / ref, (hi or lo) / ref
    left, right = min(r_lo, 1), max(r_hi, 1)
    if hi:
        ax.barh(y, 1 - r_hi, left=r_hi, height=0.5, color=ORANGE, alpha=0.45, edgecolor="white", lw=2)
        ax.barh(y, r_hi - r_lo, left=r_lo, height=0.5, color=ORANGE, edgecolor="white", lw=2)
    else:
        ax.barh(y, right - left, left=left, height=0.5, color=ORANGE, edgecolor="white", lw=2)

    def frac(r):
        return f"1/{1 / r:,.0f}" if r < 0.5 else f"{r:.1f}×"
    txt = f"{frac(r_lo)} – {frac(r_hi)}" if hi else frac(r_lo)
    x_txt = right * 1.35
    ax.text(x_txt, y, f"{txt}   ({note})", va="center", fontsize=12.2)
ax.axvline(1, color=BLUE, lw=2.2)
ax.text(1.05, len(rows) - 0.45, "π0.5 = 1", color=BLUE, fontsize=12.5, fontweight="bold", va="bottom")
ax.set_xscale("log")
ax.set_xlim(2e-4, 1e3)
ax.set_ylim(-0.6, len(rows) - 0.1)
ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
ax.set_xlabel("our plan ÷ π0.5 (log scale)")
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.set_title("Where our plan is smaller than π0.5: model size most of all, then robot hours and image tokens",
             loc="left", pad=12)
fig.text(0.01, -0.06, "Darker bar = the range of our model sizes. * π0.5 does not publish its total robot hours or its "
         "ME/CE scenes;\nπ0's ~10k h and π0.5's ~100 mobile-manipulation homes are the nearest published figures. "
         "Web data, language and subtask labels: ours = 0.", fontsize=11.5, color=INK2, ha="left")
fig.savefig(HERE / "fig_pi05_ratio.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("ok")
