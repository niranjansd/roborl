"""Figures for the "Nano VLA end to end" tab (CPU only, system python3 -I).

    python3 -I make_e2e_figs.py      # needs data_by_variation.csv / data_by_family.csv from count_data.py

fig_e2e_pipeline.png: every stage from the human demos to the sim score, with the count at each stage.
fig_e2e_data.png: training frames per task, split by object layout; the eval runs only the PositionAndOrientation one.
"""
import csv
from pathlib import Path

OUT = Path.home() / "data/learnrl/reports/e2e"
INK, BLUE, GREY, TEAL = "#1f2328", "#2a6fdb", "#8a919c", "#0f8a7e"
LAYOUT_ORDER = ("PositionAndOrientation", "Position", "Orientation", "base")
LAYOUT_LABEL = {"PositionAndOrientation": "random position + rotation (the eval's layout)",
                "Position": "random position only", "Orientation": "random rotation only", "base": "fixed layout"}


def load():
    var = list(csv.DictReader(open(OUT / "data_by_variation.csv")))
    for r in var:
        for k, v in r.items():
            if k not in ("variation", "family", "layout"):
                r[k] = float(v)
    return var


def pipeline(var):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    t = lambda k: int(sum(r[k] for r in var))  # noqa: E731
    n_train = t("train_frames")
    pr = int(sum(r["train_frames"] for r in var if r["layout"] == "PositionAndOrientation"))
    W1, W2, H1, H2, Y1, Y2 = 3.45, 4.65, 1.2, 1.2, 1.5, -0.1
    boxes = [  # (x, y, w, h, title, body, edge, fill, dashed)
        (0.0, Y1, W1, H1, "1 · Human demos",
         "3,812 VR-teleoperated demos\nRoboEval's own, at 500 Hz:\npeople driving the sim robot", GREY, "#f2f3f5", False),
        (3.7, Y1, W1, H1, "2 · Public dataset",
         f"kept if its 20 Hz replay scores:\n{t('episodes'):,} episodes\n{t('frames'):,} frames = 5.7 h\n"
         "8 tasks × 3–4 layouts = 30", GREY, "#f2f3f5", False),
        (7.4, Y1, W1, H1, "3 · Feature cache (~$3)",
         "3 of 5 cameras, 256 → 512 px\nfrozen SigLIP + connector\n→ 3 × 64 tokens per frame\n+ state + next 30 actions",
         GREY, "white", True),
        (11.1, Y1, W1, H1, "4 · Split",
         f"drop each episode's last row\nhold out {t('val_episodes'):,} episodes (5%)\n→ {n_train:,} training frames\n"
         f"from {t('train_episodes'):,} episodes", GREY, "#f2f3f5", False),
        (9.9, Y2, W2, H2, "5 · Training (~$4.6, one L4 GPU)",
         f"46,875 steps × 64 random frames\n= 3.0M samples = {3e6 / n_train:.1f} passes\n"
         f"(the 1M checkpoint = {1e6 / n_train:.1f} passes)\nonly the 99.3M action expert learns", BLUE, "#e8f0fc", False),
        (4.95, Y2, W2, H2, "6 · Policy in the loop",
         "3 images + state → frozen SmolVLM2\n→ expert, 10 denoising steps\n→ 30 actions; execute 8 (0.4 s),\n"
         "look again, re-plan", BLUE, "#e8f0fc", False),
        (0.0, Y2, W2, H2, "7 · Sim eval (~$0.5 per run)",
         "random position + rotation layout only\n8 tasks × 20 new scenes (fixed seeds)\n10–40 s each; success = the task's\n"
         "own geometric check", TEAL, "#e6f4f2", False),
    ]
    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=130)
    for x, y, w, h, title, body, edge, fill, dashed in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge,
                                    lw=2.2, ls=(0, (4, 3)) if dashed else "-"))
        ax.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=12, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.36, body, ha="center", va="top", fontsize=10.5, color=INK, linespacing=1.3)
    arrow = dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=16)
    ym1, ym2 = Y1 + H1 / 2, Y2 + H2 / 2
    for x0, x1 in ((W1, 3.7), (3.7 + W1, 7.4), (7.4 + W1, 11.1)):
        ax.annotate("", (x1, ym1), (x0, ym1), arrowprops=arrow)
    ax.annotate("", (11.1 + W1 / 2, Y2 + H2), (11.1 + W1 / 2, Y1), arrowprops=arrow)
    for x0, x1 in ((9.9, 4.95 + W2), (4.95, W2)):
        ax.annotate("", (x1, ym2), (x0, ym2), arrowprops=arrow)
    ax.text(7.27, -0.42, f"Training mixes all 30 variations in proportion to their frames; only {pr / n_train:.0%} of the "
            "training frames have the layout the eval uses.", ha="center", fontsize=11.5, color=INK, style="italic")
    ax.set_xlim(-0.1, 14.65)
    ax.set_ylim(-0.55, 2.75)
    ax.axis("off")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=GREY, lw=2.2, label="data"),
                       Line2D([], [], color=GREY, lw=2.2, ls=(0, (4, 3)), label="computed once with frozen models"),
                       Line2D([], [], color=BLUE, lw=2.2, label="our trained model"),
                       Line2D([], [], color=TEAL, lw=2.2, label="evaluation")],
              loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False, fontsize=11.5)
    fig.savefig(OUT / "fig_e2e_pipeline.png", bbox_inches="tight", facecolor="white")


def data_bars(var):
    import matplotlib.pyplot as plt
    import numpy as np

    fams = {}
    for r in var:
        fams.setdefault(r["family"], {})[r["layout"]] = r["train_frames"]
    order = sorted(fams, key=lambda f: sum(fams[f].values()))
    n_train = sum(r["train_frames"] for r in var)
    colours = {"PositionAndOrientation": BLUE, "Position": "#b9c0ca", "Orientation": "#d3d8de", "base": "#e6e9ed"}
    fig, ax = plt.subplots(figsize=(13, 5.8), dpi=130)
    y = np.arange(len(order))
    for f_i, f in zip(y, order):
        left = 0
        for lay in LAYOUT_ORDER:
            v = fams[f].get(lay, 0) / 1000
            if v:
                ax.barh(f_i, v, left=left, color=colours[lay], edgecolor="white", linewidth=2, height=0.72)
                left += v
        pr = fams[f].get("PositionAndOrientation", 0)
        tot = sum(fams[f].values())
        ax.text(left + 0.6, f_i, f"{tot / 1000:.0f}k frames ({tot / n_train:.0%} of training) · eval layout {pr / 1000:.1f}k "
                f"→ ~{3e6 * pr / n_train / 1000:.0f}k draws at 3M", va="center", fontsize=11.5, color=INK)
    ax.set_yticks(y, order)
    ax.set_xlim(0, 125)
    ax.set_xlabel("training frames (thousands) · each frame was drawn ~7.7 times by 3M samples, ~2.6 times by 1M")
    ax.set_title("What the model trained on: 388k frames from 30 variations; the eval uses only the blue layout",
                 loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colours[l], label=LAYOUT_LABEL[l]) for l in LAYOUT_ORDER], loc="upper center",
              bbox_to_anchor=(0.45, -0.13), ncol=2, frameon=False, fontsize=11.5)
    ax.grid(axis="x", color=GREY, alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2e_data.png", bbox_inches="tight", facecolor="white")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    var = load()
    pipeline(var)
    data_bars(var)
    print("wrote", OUT / "fig_e2e_pipeline.png", OUT / "fig_e2e_data.png")


if __name__ == "__main__":
    main()
