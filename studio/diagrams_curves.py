"""(e) Training curves of nano_bc1, drawing themselves: the held-out flow loss bottoms near 1.5M samples and rises
while the sampled hand error keeps falling. Message: don't early-stop a flow policy on its flow loss.

Data: ~/data/learnrl/reports/vlapilot/metrics_nano_bc1.jsonl (vla/train.py's metrics: held-out val_loss with fixed
noise and times, pos_err_mm_step8 / step30 from the full 10-step sampler, train_loss = EMA of the batch loss).
Checked against ~/data/learnrl/reports/vlapilot/explainer.md sec. 2: minimum 0.298 at 1.5M, 0.316 at 3M, training
loss 0.204 at the end, hand error 46 -> 41 mm (0.4 s) and 86 -> 78 mm (1.5 s) after the minimum. The success rates
(1M: 17%, 27/160; 3M: 39%, 62/160) and the "predict no motion" baselines (55 mm, 119 mm) are from that explainer.
"""
from __future__ import annotations

import functools
import json

import numpy as np

from studio import common
from studio import diagrams_style as S

METRICS = common.DATA / "reports/vlapilot/metrics_nano_bc1.jsonl"
EVALS = [(1.0, "17%", "27/160"), (3.0, "39%", "62/160")]   # vlapilot explainer: simulated checkpoints
NO_MOTION = {8: 55.0, 30: 119.0}                            # vlapilot explainer sec. 2 table, "Predict no motion"


@functools.lru_cache(maxsize=1)
def data() -> dict:
    val, tr = [], []
    for line in METRICS.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "val_loss" in r:
            val.append((r["samples"] / 1e6, r["val_loss"], r["pos_err_mm_step8"], r["pos_err_mm_step30"]))
        if r.get("train_loss") is not None:
            tr.append((r["samples"] / 1e6, r["train_loss"]))
    val = np.array(sorted({round(v[0], 2): v for v in val}.values()))  # 2,999,808 and 3,000,000 both logged: keep one
    tr = np.array(tr)
    i = int(np.argmin(val[:, 1]))
    return dict(val=val, train=tr, min_x=float(val[i, 0]), min_y=float(val[i, 1]))


def _reveal(xs, ys, xmax):
    """The part of a polyline with x <= xmax, ending exactly at xmax (interpolated)."""
    keep = xs <= xmax
    X, Y = list(xs[keep]), list(ys[keep])
    j = int(keep.sum())
    if 0 < j < len(xs) and xs[j] > xmax:
        f = (xmax - xs[j - 1]) / (xs[j] - xs[j - 1])
        X.append(xmax)
        Y.append(ys[j - 1] + f * (ys[j] - ys[j - 1]))
    return np.array(X), np.array(Y)


def draw(fig, pal, W, H, s: float):
    u = W / 1080
    fg, mu = pal["fg"], pal["muted"]
    D = data()
    val, tr = D["val"], D["train"]
    xmax = 3.0 * s
    blue = S._EXTRA[pal["theme"]]["frozen"]
    aqua = pal["modeB"]
    wide = W / H > 1.35
    if wide:
        b1, b2 = (0.075, 0.25, 0.40, 0.58), (0.575, 0.25, 0.40, 0.58)
    else:
        b1, b2 = (0.115, 0.605, 0.83, 0.315), (0.115, 0.165, 0.83, 0.315)
    fs = 19 * u

    def frame(ax, ylim, yticks, ylab):
        S.style_axes(ax, pal, fs)
        ax.set_xlim(-0.05, 3.12)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
        ax.set_xticklabels(["0", "0.5M", "1M", "1.5M", "2M", "2.5M", "3M"])
        ax.set_yticks(yticks)
        S.fix_tick_fonts(ax)
        S.text(ax, 0.0, 1.10, ylab, 21 * u, fg, "semibold", transform=ax.transAxes)
        for x, pct, n in EVALS:
            if xmax >= x - 1e-9:
                ax.axvline(x, color=S.mix(pal["bg"], fg, 0.45), lw=1.6 * u, zorder=1)

    # 1: the loss
    ax1 = fig.add_axes(b1)
    frame(ax1, (0.15, 0.45), [0.2, 0.3, 0.4], "Flow loss  (lower = better fit)")
    X, Y = _reveal(tr[:, 0], tr[:, 1], xmax)
    if len(X):
        ax1.plot(X, Y, color=S.mix(pal["bg"], mu, 0.75), lw=2.2 * u, zorder=3)
    X, Y = _reveal(val[:, 0], val[:, 1], xmax)
    ax1.plot(X, Y, color=blue, lw=3.2 * u, zorder=4, solid_capstyle="round")
    pts = val[(val[:, 0] <= xmax) & (val[:, 0] > 0)]
    ax1.scatter(pts[:, 0], pts[:, 1], s=(9 * u) ** 2, color=blue, zorder=5, edgecolors=pal["bg"], linewidths=2 * u)
    S.text(ax1, 0.02, 0.2, "both start at 2.3 (off scale)", 16 * u, mu, transform=ax1.transAxes)
    if xmax > 2.4:
        S.text(ax1, 2.4, 0.282, "held-out", fs, blue, "semibold", ha="center", va="center")
    if xmax > 1.7:
        S.text(ax1, 1.62, 0.232, "training", fs, mu, "semibold", ha="center", va="center")
    if xmax >= D["min_x"]:
        ax1.scatter([D["min_x"]], [D["min_y"]], s=(15 * u) ** 2, color=pal["hilite"], zorder=6,
                    edgecolors=pal["bg"], linewidths=2.5 * u)
        S.text(ax1, D["min_x"], D["min_y"] + 0.052, f"minimum {D['min_y']:.3f}", fs, pal["hilite"], "semibold",
               ha="center", zorder=7)
        S.text(ax1, D["min_x"], D["min_y"] + 0.03, "early stopping would end here", 16 * u, mu, ha="center",
               zorder=7)
    if xmax >= 2.99:
        S.text(ax1, 3.0, val[-1, 1] + (0.05 if wide else 0.024), f"{val[-1, 1]:.3f} and rising", fs, blue,
               ha="right", zorder=7)

    # 2: the sampled hand error
    ax2 = fig.add_axes(b2)
    frame(ax2, (0, 205), [0, 50, 100, 150, 200], "Hand error of sampled actions, mm" +
          ("" if wide else "  (lower = better)"))
    for step, ls, lab in ((30, (0, (5, 3)), "1.5 s ahead"), (8, "-", "0.4 s ahead")):
        col = 3 if step == 30 else 2
        X, Y = _reveal(val[:, 0], val[:, col], xmax)
        ax2.plot(X, Y, color=aqua, lw=3.2 * u if step == 8 else 2.4 * u, ls=ls, zorder=4, solid_capstyle="round")
        pts = val[val[:, 0] <= xmax]
        ax2.scatter(pts[:, 0], pts[:, col], s=(8 * u) ** 2, color=aqua, zorder=5, edgecolors=pal["bg"],
                    linewidths=2 * u, marker="o" if step == 8 else "s")
        ax2.axhline(NO_MOTION[step], color=S.mix(pal["bg"], mu, 0.6), lw=1.5 * u, ls=(0, (1.5, 2.5)), zorder=2)
        if xmax > 0.45:
            S.text(ax2, 0.42, val[2, col] + (-13 if step == 8 else 12), lab, 17 * u, fg, va="center", zorder=7)
        if len(X) and xmax > 0.3:
            S.text(ax2, X[-1], Y[-1] + (11 if step == 30 else -12), f"{Y[-1]:.0f} mm", 17 * u, fg, "semibold",
                   ha="right" if X[-1] > 2.7 else "center", va="center", zorder=7)
    S.text(ax2, 3.1, NO_MOTION[30] + 4, "predict no motion", 15 * u, mu, ha="right", va="bottom")
    S.text(ax2, 3.1, NO_MOTION[8] + 4, "predict no motion", 15 * u, mu, ha="right", va="bottom")
    ax2.set_xlabel("training samples", fontsize=fs, color=mu, family=S.FAMILY, labelpad=6 * u)
    if wide:
        ax1.set_xlabel("training samples", fontsize=fs, color=mu, family=S.FAMILY, labelpad=6 * u)

    # simulated checkpoints: pills on the loss panel
    for x, pct, n in EVALS:
        if xmax >= x - 1e-9:
            for ax, yf in ((ax1, 0.06), ):
                S.text(ax, x + (0.04 if x > 2.5 else 0), ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * yf,
                       f" {x:.0f}M: {pct} success ", 17 * u, "#ffffff", "bold", ha="center" if x < 2.5 else "right",
                       va="bottom", zorder=8,
                       bbox=dict(boxstyle="round,pad=0.35", fc=pal["trained"], ec="none"))
    # the message
    if s >= 0.999:
        ax0 = fig.add_axes((0, 0, 1, 1), zorder=-1)
        ax0.set_xlim(0, W)
        ax0.set_ylim(H, 0)
        ax0.axis("off")
        y = H - (60 * u if not wide else 16 * u)
        i = int(np.argmin(val[:, 1]))
        dl = val[-1, 1] / val[i, 1] - 1
        de = 1 - val[-1, 2] / val[i, 2]
        S.text(ax0, W / 2, y, f"after the minimum: loss +{dl:.0%}, hand error (0.4 s) \u2212{de:.0%}; "
               f"success {EVALS[0][1]} at 1M \u2192 {EVALS[1][1]} at 3M", 18 * u, fg, ha="center")


def render_still(theme: str, W: int, H: int, params: dict | None = None):
    return render_frame(theme, W, H, 1.0)


def render_frame(theme: str, W: int, H: int, s: float):
    pal = S.palette(theme)
    with S.RENDER_LOCK:
        fig = S.new_fig(W, H, pal)
        draw(fig, pal, W, H, float(np.clip(s, 0, 1)))
        return S.to_image(fig)


def frame_times(fps: int = 20) -> list[float]:
    """Draw over 6 s with an ease-out, hold the end 2.5 s."""
    run, hold = int(6 * fps), int(2.5 * fps)
    return [1 - (1 - (i + 1) / run) ** 1.6 for i in range(run)] + [1.0] * hold
