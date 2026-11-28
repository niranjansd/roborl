"""Figures for the "Small-VLA pilot" report (CPU only):

    CUDA_VISIBLE_DEVICES="" python3 -I make_pilot_figs.py [pipeline|curves|tasks|all]

pipeline : the pilot's data flow (cache once -> train the expert -> run in the simulator), frozen vs trained parts
curves   : training curves from the run's metrics.jsonl (train/held-out flow loss, sampled-action error)
tasks    : success and task progress per task family, pilot vs the released π0.5 solution on the same seeds
Data and figures live in ~/data/learnrl/reports/vlapilot/.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path.home() / "data/learnrl/reports/vlapilot"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
INK, MUTED = "#1f2328", "#59636e"
BLUE, ORANGE, GREEN, GREY = "#2a78c4", "#d9822b", "#2e9e5b", "#8c959f"
FILL = {BLUE: "#e3eefa", ORANGE: "#fcebd9", GREEN: "#ddf3e5", GREY: "#f0f2f4"}


def box(ax, x, y, w, h, title, body, color, frozen=False, cached=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", lw=2.2, ec=color,
                       fc=FILL[color], ls=(0, (5, 3)) if frozen else "-", hatch="///" if cached else None)
    if cached:
        p.set_hatch_linewidth(0.6) if hasattr(p, "set_hatch_linewidth") else None
    ax.add_patch(p)
    bg = dict(boxstyle="round,pad=0.08", fc=FILL[color], ec="none") if cached else None  # keep text off the hatch
    ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top", fontsize=13.5, weight="bold", color=INK, bbox=bg)
    ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=11.5, color=INK, linespacing=1.35,
            bbox=bg)


def arrow(ax, x0, y0, x1, y1, text="", color=INK, dy=0.12, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=1.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, text, ha="center", va="bottom", fontsize=11, color=MUTED)


def pipeline():
    fig, ax = plt.subplots(figsize=(15, 9.5), dpi=115)
    ax.set_xlim(0, 15)
    ax.set_ylim(0.1, 9.5)
    ax.axis("off")
    # lane labels
    for y, lab in [(7.55, "① once: cache the image features (~3 h, one L4 GPU)"), (4.55, "② every training step (expert only learns)"),
                   (1.75, "③ in the simulator (policy)")]:
        ax.text(0.05, y + 0.62, lab, fontsize=14, weight="bold", color=INK, va="bottom")
    # ① cache
    box(ax, 0.1, 6.25, 2.7, 1.35, "RoboEval demos", "3,060 episodes · 5.7 h\n411k frames · 20 Hz", GREY)
    box(ax, 3.3, 6.25, 2.7, 1.35, "3 cameras", "head + 2 wrists\n256 px, upscaled to 512", BLUE)
    box(ax, 6.5, 6.25, 2.6, 1.35, "Image encoder", "SigLIP-B/16 · 86M\n1024 patches / camera", BLUE, frozen=True)
    box(ax, 9.6, 6.25, 2.4, 1.35, "Connector", "7M · merges patches\n→ 64 tokens / camera", BLUE, frozen=True)
    box(ax, 12.5, 6.25, 2.4, 1.35, "Feature cache", "3 cams × 64 tokens\n× 576 dims · 91 GB", BLUE, cached=True)
    for x0, x1 in [(2.8, 3.3), (6.0, 6.5), (9.1, 9.6), (12.0, 12.5)]:
        arrow(ax, x0, 6.92, x1, 6.92)
    # ② training
    box(ax, 0.1, 3.0, 2.9, 1.8, "Prompt: 221 tokens", "192 image tokens\n(3 cameras × 64)\n+ the task instruction", ORANGE)
    box(ax, 3.6, 3.0, 2.8, 1.8, "Language model", "SmolLM2-135M · 30 layers\nforward pass only\nkeys/values → expert",
        ORANGE, frozen=True)
    box(ax, 7.2, 3.0, 3.6, 1.8, "Action expert", "99M · TRAINED · 30 layers\nattends to LM K/V at every\nlayer + its own tokens", GREEN)
    box(ax, 11.6, 3.0, 3.3, 1.8, "Flow-matching loss", "x_t = t·noise + (1−t)·actions\npredict v = noise − actions\nMSE on 30 × 14 targets", GREEN)
    arrow(ax, 13.7, 6.25, 1.55, 4.8, "", color=BLUE, rad=-0.06)
    ax.text(5.6, 5.72, "cached image tokens (read from disk: no vision encoder in training)", ha="center", fontsize=11.5, color=BLUE)
    arrow(ax, 3.0, 3.9, 3.6, 3.9)
    arrow(ax, 6.4, 3.9, 7.2, 3.9, "K/V")
    arrow(ax, 10.8, 3.9, 11.6, 3.9, "v")
    ax.text(9.7, 2.93, "expert inputs: robot state (30 numbers: joint angles, grippers, joint speeds) + one noisy token\n"
            "per future step (30 steps × 14 numbers: each hand's move and turn, 3 + 3, and 2 grippers) + flow time t",
            ha="center", va="top", fontsize=11.5, color=MUTED)
    # ③ policy
    box(ax, 0.1, 0.65, 2.9, 1.6, "Simulator", "MuJoCo · RoboEval\n8 tasks · 20 Hz", GREY)
    box(ax, 3.6, 0.65, 2.8, 1.6, "Same frozen VLM", "encoder + LM run live\n(no cache here)", BLUE,
        frozen=True)
    box(ax, 7.2, 0.65, 3.6, 1.6, "Expert: 10 Euler steps", "noise → 30-step chunk\n(1.5 s of motion)", GREEN)
    box(ax, 11.6, 0.65, 3.3, 1.6, "Execute 8 steps", "then look again\nand replan (0.4 s)", GREY)
    arrow(ax, 3.0, 1.45, 3.6, 1.45)
    arrow(ax, 6.4, 1.45, 7.2, 1.45, "K/V")
    arrow(ax, 10.8, 1.45, 11.6, 1.45, "chunk")
    ax.plot([13.25, 13.25, 1.55], [0.65, 0.25, 0.25], color=MUTED, lw=1.9)
    arrow(ax, 1.55, 0.25, 1.55, 0.65, color=MUTED)
    ax.text(7.4, 0.32, "8 actions applied, new observation", ha="center", va="bottom", fontsize=11, color=MUTED)
    # legend: outline = what happens to the weights; fill colour = which path
    ax.text(0.05, 9.25, "The nano VLA: a frozen pretrained vision-language model (SmolVLM2-256M: image encoder, "
            "connector, language model) and a trained action expert", fontsize=13, color=INK, va="center")
    lx, ly = 0.1, 8.7
    for x, (lab, kw) in zip((0.1, 3.25), [("dashed: frozen, pretrained", dict(ls=(0, (5, 3)))),
                                          ("hatched: computed once, cached", dict(ls="-", hatch="///"))]):
        ax.add_patch(FancyBboxPatch((x, ly), 0.32, 0.22, boxstyle="round,pad=0.01", lw=1.8, ec=INK,
                                    fc="white", **kw))
        ax.text(x + 0.42, ly + 0.11, lab, va="center", fontsize=11, color=INK)
    for i, (lab, c) in enumerate([("images", BLUE), ("language model", ORANGE),
                                  ("action expert (the only trained part)", GREEN), ("data, simulator", GREY)]):
        x = [7.2, 8.45, 10.75, 14.6][i]
        ax.add_patch(FancyBboxPatch((x, ly), 0.32, 0.22, boxstyle="round,pad=0.01", lw=1.8, ec=c, fc=c, alpha=0.35))
        ax.text(x + 0.42, ly + 0.11, lab, va="center", fontsize=11, color=INK)
    fig.savefig(OUT / "fig_pilot_pipeline.png", bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "fig_pilot_pipeline.png")


STILL_MM = (55.0, 119.1)  # "predict no motion" on held-out demos, step 8 / 30 (reports/vlapilot/baselines.py, 8 tasks)


def curves(metrics=OUT / "metrics.jsonl"):
    rows = [json.loads(l) for l in open(metrics)]
    tr = [r for r in rows if "train_loss" in r and r.get("train_loss") is not None]
    ev = [r for r in rows if "val_loss" in r]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)
    ax[0].plot([r["samples"] / 1e6 for r in tr], [r["train_loss"] for r in tr], color=BLUE, lw=2, label="training (smoothed)")
    ax[0].plot([r["samples"] / 1e6 for r in ev], [r["val_loss"] for r in ev], "o-", color=ORANGE, lw=2.2, ms=6,
               label="held-out episodes")
    ax[0].set(xlabel="training samples (millions)", ylabel="flow-matching loss", title="Loss (both start at 2.3, off scale)")
    ax[0].set_ylim(0.15, 0.45)
    best = min(ev, key=lambda r: r["val_loss"])
    ax[0].annotate(f"held-out minimum {best['val_loss']:.3f}", (best["samples"] / 1e6, best["val_loss"]),
                   (best["samples"] / 1e6 - 0.4, 0.40), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2), color=INK)
    ax[0].legend(frameon=False, loc="lower left")
    for a in ax:  # the checkpoints that were run in the simulator
        for x in (1.0, 3.0):
            a.axvline(x, color=INK, lw=1, alpha=0.25)
    ax[1].text(1.0, 2, " simulated", color=INK, alpha=0.7, fontsize=11)
    ax[1].text(3.0, 2, "simulated ", color=INK, alpha=0.7, fontsize=11, ha="right")
    ax[1].plot([r["samples"] / 1e6 for r in ev], [r["pos_err_mm_step8"] for r in ev], "o-", color=GREEN, lw=2.2, ms=6,
               label="after 8 steps (0.4 s, what one call executes)")
    ax[1].plot([r["samples"] / 1e6 for r in ev], [r["pos_err_mm_step30"] for r in ev], "s--", color=GREY, lw=2, ms=5,
               label="after 30 steps (1.5 s, end of chunk)")
    for y, ls, lab in ((STILL_MM[0], ":", "predict no motion, 8 steps"), (STILL_MM[1], "-.", "predict no motion, 30 steps")):
        ax[1].axhline(y, color=INK, lw=1.6, ls=ls, label=lab)
    ax[1].set(xlabel="training samples (millions)", ylabel="hand position error (mm)",
              title="Sampled actions vs the demonstrator, held-out")
    ax[1].set_ylim(bottom=0)
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pilot_curves.png", bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "fig_pilot_curves.png")


FAMILIES = ("LiftPot", "LiftTray", "StackTwoBlocks", "StackSingleBookShelf", "CubeHandover", "PackBox",
            "PickSingleBookFromTable", "RotateValve")
L0 = Path.home() / "code/learnrl/runs/l0_eval/episodes.jsonl"


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def episodes(path):
    return {(e["family"], e["seed"]): e for e in map(json.loads, open(path))}


def tasks(runs):
    """runs: [(label, episodes.jsonl)] of pilot checkpoints. Every number is on the seeds that the pilot run AND the
    released solution's run (L0, the one baseline) both finished. Writes fig_pilot_tasks.png and tasks.csv."""
    base = episodes(L0)
    pil = [(lab, episodes(p)) for lab, p in runs]
    common = set(base).intersection(*[set(e) for _, e in pil])
    series = [("released π0.5 solution", base, GREY)] + [(lab, e, c) for (lab, e), c in zip(pil, (GREEN, BLUE, ORANGE))]
    rows = []
    for fam in FAMILIES + ("All tasks",):
        keys = sorted(k for k in common if fam == "All tasks" or k[0] == fam)
        for lab, eps, _ in series:
            s = [float(eps[k]["success"]) for k in keys]
            tp = [float(eps[k]["metrics"].get("tp", 0.0)) for k in keys]
            sc = [float(eps[k]["score_ep"]["score"]) for k in keys]
            lo, hi = wilson(sum(s), len(s))
            rows.append(dict(task=fam, policy=lab, n=len(keys), success=sum(s) / max(1, len(s)), lo=lo, hi=hi,
                             progress=sum(tp) / max(1, len(tp)), score=sum(sc) / max(1, len(sc))))
    with open(OUT / "tasks.csv", "w") as f:
        f.write("task,policy,n,success,success_lo95,success_hi95,stage_progress,episode_score\n")
        for r in rows:
            f.write(f"{r['task']},{r['policy']},{r['n']},{r['success']:.3f},{r['lo']:.3f},{r['hi']:.3f},"
                    f"{r['progress']:.3f},{r['score']:.3f}\n")
    order = list(FAMILIES) + ["All tasks"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.2), dpi=120, sharey=True)
    h = 0.8 / len(series)
    for j, (lab, _, col) in enumerate(series):
        rs = {r["task"]: r for r in rows if r["policy"] == lab}
        y = [i + (j - (len(series) - 1) / 2) * h for i in range(len(order))]
        sv = [100 * rs[t]["success"] for t in order]
        err = [[100 * (rs[t]["success"] - rs[t]["lo"]) for t in order], [100 * (rs[t]["hi"] - rs[t]["success"]) for t in order]]
        ax[0].barh(y, sv, height=h * 0.92, color=col, label=lab, xerr=err, error_kw=dict(lw=1.3, capsize=3, ecolor=INK))
        ax[1].barh(y, [100 * rs[t]["progress"] for t in order], height=h * 0.92, color=col, label=lab)
    labels = [f"{t}  (n={next(r['n'] for r in rows if r['task'] == t)})" for t in order]
    ax[0].set_yticks(range(len(order)), labels)
    ax[0].invert_yaxis()
    ax[0].set(xlabel="success (%), 95% Wilson interval", xlim=(0, 105), title="Task success")
    ax[1].set(xlabel="stage progress (%): share of task stages reached", xlim=(0, 105), title="How far it gets")
    ax[0].axhline(len(order) - 1.5, color=MUTED, lw=1)
    ax[1].axhline(len(order) - 1.5, color=MUTED, lw=1)
    hs, ls = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(hs, ls, loc="upper center", ncol=len(series), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / "fig_pilot_tasks.png", bbox_inches="tight", facecolor="white")
    print("wrote", OUT / "fig_pilot_tasks.png", "and tasks.csv;", len(common), "common episodes")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "pipeline"
    if what in ("pipeline", "all"):
        pipeline()
    if what in ("curves", "all"):
        curves(*sys.argv[2:3])
    if what == "tasks":  # make_pilot_figs.py tasks "<label>=<episodes.jsonl>" [...]
        tasks([tuple(a.split("=", 1)) for a in sys.argv[2:]])
