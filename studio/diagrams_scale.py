"""(b) The 1st-place pi0.5 policy vs the nano VLA, to scale: parameter bars by component, frozen vs trained, the
ratios, and the component-by-component differences.

Sources (numbers are read from files where they exist, otherwise quoted from these notes):
  ~/data/learnrl/reports/smallvla/params.csv   counts from building both shapes in code (openpi config shapes for
      pi0.5): pi05 vision 412.4M, connector+LM+embeddings 2510.9M, expert 430.1M, total 3353.5M;
      nano vision 86.4M, connector+LM+embeddings 170.1M (its expert row, 99.4M, is the benchmark's 32-dim, 50-step
      variant; the trained expert is taken from the checkpoint instead)
  ~/data/learnrl/vla_ckpt/nano_bc1/ckpt_003000k/config.json   trainable 99,327,614
  ~/data/learnrl/reports/roboeval/tabs/t2_model.md   1st-place model: "fine-tuned end to end", "about 2.7B";
      5 cameras at 256x256, 1,280 image tokens, SigLIP So400m, Gemma 2B (18 layers), Gemma-300M expert,
      learned task token instead of a prompt, 30-step chunk of 14-D actions; the unused 257k-row vocab table is
      replaced by a 1-row dummy
  ~/data/learnrl/reports/smallvla/fig_smallvla_arch.png   pi0.5 expert: 18 layers, width 1024
  ~/data/learnrl/reports/roboeval/tabs/t5_inference.md   5 to 19 Euler steps, tuned per task
  ~/data/learnrl/reports/roboeval/tabs/t10_small_model.md   "1/28 the size" framing (2.7B vs ~100M)
"""
from __future__ import annotations

import csv
import functools

from studio import common
from studio import diagrams_arch as A
from studio import diagrams_style as S

PARAMS_CSV = common.DATA / "reports/smallvla/params.csv"
# The 1st-place model replaces pi0.5's 257,152 x 2,048 vocab table (526.6M) with a 1-row dummy
# (RoboEvalSolution src/roboeval_solution/models/pi_modified.py, "The 257K-row Gemma vocab table is never used"), and
# trains everything else: 3,353.5M - 526.6M = 2,826.9M, before its small added heads. t2_model.md's "about 2.7B" is
# slightly low; t12's correction to 3.35B holds for pi0.5 itself, not for the 1st-place variant.
VOCAB_M = 257_152 * 2_048 / 1e6
PI_TRAINED_B = None  # computed from params.csv in the figure: (pi0.5 total - VOCAB_M) / 1000


@functools.lru_cache(maxsize=1)
def counts() -> dict:
    rows = {r["variant"]: r for r in csv.DictReader(PARAMS_CSV.open())}
    pi, na = rows["pi05"], rows["nano"]
    expert = A.facts()["trainable"] / 1e6
    return dict(
        pi=[("vision", float(pi["vision_M"])), ("language model", float(pi["connector_lm_embed_M"])),
            ("expert", float(pi["expert_M"]))],
        nano=[("vision", float(na["vision_M"])), ("connector + LM", float(na["connector_lm_embed_M"])),
              ("expert", expert)],
        pi_total=float(pi["total_M"]), nano_expert=expert)


TABLE = [  # (row, pi0.5 1st place, nano)   t2 / t5 / smallvla fig  |  vla/common.py, model.py, config.json
    ("cameras", "5, 256 px", "3, 256 px renders → 512"),
    ("image tokens", "1,280  (5 × 256)", "192  (3 × 64)"),
    ("vision", "SigLIP So400m · trained", "SigLIP-B/16 · frozen"),
    ("language model", "Gemma 2B, 18 layers · trained", "SmolLM2-135M, 30 layers · frozen"),
    ("action expert", "18 layers, width 1024", "30 layers, width 432"),
    ("task input", "learned task token", "instruction words"),
    ("chunk", "30 steps × 14", "30 steps × 14"),
    ("flow steps", "5–19, tuned per task", "10"),
    ("training", "BC, then off-policy RL", "BC only"),
]


def _fmt(m: float) -> str:
    return f"{m / 1000:.2f}B" if m >= 1000 else f"{m:.0f}M"


def render_still(theme: str, W: int, H: int, params: dict | None = None):
    pal = S.palette(theme)
    with S.RENDER_LOCK:
        fig = S.new_fig(W, H, pal)
        ax = S.board(fig, W, H)
        draw(ax, pal, W, H)
        return S.to_image(fig)


def draw(ax, pal, W, H):
    u = W / 1080
    m = 34 * u
    fg, mu = pal["fg"], pal["muted"]
    C = counts()
    pi_total = sum(v for _, v in C["pi"])
    nano_total = sum(v for _, v in C["nano"])
    x0, x1 = m + 170 * u, W - m - 110 * u
    k = (x1 - x0) / pi_total
    y = 40 * u
    S.text(ax, m, y, "Parameters, to scale", 24 * u, fg, "semibold")
    S.pill(ax, m + S.text_width("Parameters, to scale", 24 * u, "semibold") + 18 * u, y - 8 * u, "TRAINED", 16 * u,
           "#ffffff", pal["trained"])
    xx = m + S.text_width("Parameters, to scale", 24 * u, "semibold") + 18 * u + S.text_width("TRAINED", 16 * u,
                                                                                         "bold") + 36 * u
    S.pill(ax, xx, y - 8 * u, "FROZEN", 16 * u, "#ffffff", pal["frozen"])
    # axis
    ay = y + 40 * u
    for b in range(0, 4):
        gx = x0 + b * 1000 * k
        ax.plot([gx, gx], [ay + 10 * u, ay + 250 * u], color=pal["faint"], lw=1.2 * u, zorder=1)
        S.text(ax, gx, ay, f"{b}B" if b else "0", 18 * u, mu, ha="center")
    bh = 50 * u
    # pi0.5 bar
    by = ay + 26 * u
    S.text(ax, m, by + bh / 2 - 2 * u, "π0.5", 26 * u, fg, "bold")
    S.text(ax, m, by + bh / 2 + 24 * u, "public config", 18 * u, mu)
    xc = x0
    for i, (nm, v) in enumerate(C["pi"]):
        w = v * k
        S.box(ax, xc, by, w - 2 * u, bh, pal["trained"], "none", lw=0, r=4 * u, z=3)
        lab = f"{nm} {_fmt(v)}" + (" (incl. 257k-row vocab table)" if nm == "language model" else "")
        if S.text_width(lab, 19 * u, "semibold") < w - 18 * u:
            S.text(ax, xc + 10 * u, by + bh / 2 + 7 * u, lab, 19 * u, "#ffffff", "semibold", zorder=5)
        else:
            S.text(ax, xc + w / 2, by + bh + 26 * u, nm, 18 * u, mu, ha="center")
            S.text(ax, xc + w / 2, by + bh + 48 * u, _fmt(v), 18 * u, mu, ha="center")
        xc += w
    S.text(ax, xc + 12 * u, by + bh / 2 + 9 * u, f"{pi_total / 1000:.2f}B", 24 * u, fg, "bold")
    # nano bar
    ny = by + bh + 92 * u
    S.text(ax, m, ny + bh / 2 - 2 * u, "nano", 26 * u, fg, "bold")
    S.text(ax, m, ny + bh / 2 + 24 * u, "ours", 18 * u, mu)
    xc = x0
    segs = []
    for nm, v in C["nano"]:
        col = pal["trained"] if nm == "expert" else pal["frozen"]
        S.box(ax, xc, ny, v * k - 2 * u, bh, col, "none", lw=0, r=3 * u, z=3)
        segs.append((xc, v * k, nm, v, col))
        xc += v * k
    S.text(ax, xc + 12 * u, ny + bh / 2 + 9 * u, f"{nano_total:.0f}M", 24 * u, fg, "bold")
    # zoom: the nano bar stretched to the full width
    zy = ny + bh + 64 * u
    zk = (x1 - x0) / nano_total
    ax.fill([x0, xc, x1, x0], [ny + bh + 4 * u, ny + bh + 4 * u, zy - 6 * u, zy - 6 * u],
            color=S.mix(pal["bg"], pal["muted"], 0.12), zorder=1, lw=0)
    S.text(ax, x1 - 4 * u, zy - 14 * u, f"nano, zoomed {pi_total / nano_total:.1f}×", 18 * u, mu, ha="right")
    xz = x0
    for (_, _, nm, v, col) in segs:
        w = v * zk
        S.box(ax, xz, zy, w - 2 * u, bh * 0.8, col, "none", lw=0, r=4 * u, z=3)
        lab = f"{nm} {v:.1f}M"
        S.text(ax, xz + 10 * u, zy + bh * 0.4 + 7 * u, lab, 19 * u, "#ffffff", "semibold", zorder=5)
        xz += w
    y = zy + bh * 0.8 + 34 * u
    pi_trained_b = (pi_total - VOCAB_M) / 1000
    S.text(ax, x0, y, f"The 1st-place variant swaps the vocab table for a 1-row dummy: \u2248{pi_trained_b:.1f}B, "
           "all of it trained.", 18 * u, mu)

    # ratio tiles
    y += 34 * u
    tiles = [(f"{pi_total / nano_total:.1f}×", "the parameters", "3.35B vs 356M"),
             (f"≈{pi_trained_b * 1000 / C['nano_expert']:.0f}×", "the trained parameters",
              f"≈{pi_trained_b:.1f}B (all) vs 99.3M"),
             ("6.7×", "the image tokens", "1,280 vs 192")]
    tw = (W - 2 * m - 2 * 16 * u) / 3
    th = 140 * u
    for i, (big, what, sub) in enumerate(tiles):
        tx = m + i * (tw + 16 * u)
        S.box(ax, tx, y, tw, th, pal["box"], pal["edge"], lw=1.2, r=12 * u)
        S.text(ax, tx + 16 * u, y + 52 * u, big, 42 * u, fg, "bold")
        S.text(ax, tx + 16 * u, y + 88 * u, what, 20 * u, fg)
        S.text(ax, tx + 16 * u, y + 118 * u, sub, 18 * u, mu)
    y += th + 44 * u

    # the component table (as many rows as fit)
    c1, c2 = m + 196 * u, m + 196 * u + (W - 2 * m - 196 * u) / 2 + 10 * u
    S.text(ax, c1, y, "π0.5, 1st place", 21 * u, fg, "semibold")
    S.text(ax, c2, y, "nano", 21 * u, fg, "semibold")
    y += 14 * u
    rh = 40 * u
    note = ("Counts: both models built in code from their public configs (params.csv); nano's expert from its "
            "checkpoint. 1st-place details: the solution notes.")
    note_lines = S.wrap(note, 17 * u, W - 2 * m)
    for i, (row, a, b) in enumerate(TABLE):
        if y + rh + 30 * u + len(note_lines) * 24 * u > H:
            break
        if i % 2 == 0:
            S.box(ax, m - 8 * u, y, W - 2 * m + 16 * u, rh, pal["box"], "none", lw=0, r=6 * u, z=1)
        S.text(ax, m + 4 * u, y + rh / 2 + 7 * u, row, 19 * u, mu)
        S.text(ax, c1, y + rh / 2 + 7 * u, a, 19 * u, fg)
        S.text(ax, c2, y + rh / 2 + 7 * u, b, 19 * u, fg)
        y += rh
    y += 34 * u
    for line in note_lines:
        if y > H - 6 * u:
            break
        S.text(ax, m, y, line, 17 * u, mu)
        y += 24 * u
