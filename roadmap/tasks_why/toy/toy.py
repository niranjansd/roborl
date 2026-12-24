"""Toy model: RL that steers a frozen BC generator's input noise, and why its ceiling can fall, stay flat or rise
with BC training.

    python3 -I toy.py            # writes fig_toy_archetypes.png, fig_toy_phase.png, toy_summary.json to
                                 # ~/data/learnrl/reports/roadmap/tasks_why/toy

One decision, one action dimension, everything in units of D (the scene-specific correction: the part of the right
action that the demos show but a BC model cannot predict for a new scene, i.e. its irreducible held-out error).

  scene:      the right action is t; the BC model's mean action is m. Error e = m - t ~ N(0, b^2 + D^2):
              b = learnable bias (falls with BC training), D = irreducible scene-specific part.
  generator:  a = m + s * z. s = the generator's spread (falls with BC training: mode sharpening).
  success:    |a - t| <= eps (the task's tolerance).
  BC:         z ~ N(0, 1)         -> p_bc   = 2 Phi(eps / sqrt(b^2 + D^2 + s^2)) - 1
  RL ceiling: z chosen in [-k, k] -> p_ceil = 2 Phi((eps + k s) / sqrt(b^2 + D^2)) - 1   (some z succeeds)
  episode:    H independent critical decisions -> p^H.

Training schedule (n = BC samples in millions): s = s2 (n/2)^-alpha, b = b2 (n/2)^-beta.
alpha = 0.6 from our measured sample spread (35 -> 12 mm from 2M to 12M, a 2.9x fall over 6x samples);
beta = 0.5 (a generic power law; the toy's conclusions only need beta > 0).

The steerable margin M = (eps + k s) / sqrt(b^2 + D^2) sets the ceiling; its log-slope with training is
    d ln M / d ln n = beta * b^2/(b^2 + D^2)  -  alpha * k s/(eps + k s)
                      (reducible share of the error)   (share of the margin that is steerable spread)
Positive -> the ceiling rises with BC training, negative -> it falls, near 0 -> flat.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import norm

OUT = Path.home() / "data/learnrl/reports/roadmap/tasks_why/toy"
ALPHA, BETA, K = 0.6, 0.5, 1.0
S2 = 1.5          # generator spread at 2M samples, in units of D
H = 1             # critical decisions per episode in the phase diagram (archetypes set their own)
MODELS = [2, 2.4, 6, 6, 12]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
INK, INK2 = "#1a1a1a", "#555555"


def sched(n, b2, s2=S2):
    return s2 * (n / 2) ** -ALPHA, b2 * (n / 2) ** -BETA


def p_bc(n, eps, b2, h=H, d=1.0):
    s, b = sched(n, b2)
    return (2 * norm.cdf(eps / np.sqrt(b**2 + d**2 + s**2)) - 1) ** h


def p_ceil(n, eps, b2, h=H, d=1.0, k=K):
    s, b = sched(n, b2)
    return (2 * norm.cdf((eps + k * s) / np.sqrt(b**2 + d**2)) - 1) ** h


def trend_index(n, eps, b2, d=1.0, k=K):
    s, b = sched(n, b2)
    return BETA * b**2 / (b**2 + d**2) - ALPHA * k * s / (eps + k * s)


def monte_carlo(n, eps, b2, h=H, d=1.0, k=K, scenes=20000, seed=0):
    """Check the closed forms: BC samples z ~ N(0,1); the oracle searches z on a grid in [-k, k]."""
    rng = np.random.default_rng(seed)
    s, b = sched(n, b2)
    e = rng.normal(0, np.sqrt(b**2 + d**2), size=(scenes, h))
    z = rng.normal(size=(scenes, h))
    bc = np.all(np.abs(e + s * z) <= eps, axis=1).mean()
    grid = np.linspace(-k, k, 201)
    ok = (np.abs(e[..., None] + s * grid) <= eps).any(-1)
    return float(bc), float(np.all(ok, axis=1).mean())


ARCH = [  # name, eps, b2, critical decisions, colour
    ("tolerant task\n(LiftTray-like: high, nearly flat)", 1.2, 1.0, 1, "#2a9d5c"),
    ("error mostly irreducible\n(PackBox-like: falls)", 0.6, 0.6, 1, "#d1495b"),
    ("early model strongly biased\n(StackTwoBlocks-like: rises)", 1.0, 5.0, 2, "#257de0"),
]


def fig_archetypes():
    n = np.geomspace(1.5, 16, 200)
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.0), sharey=True)
    rows = []
    for ax, (name, eps, b2, h, col) in zip(axes, ARCH):
        ax.plot(n, 100 * p_bc(n, eps, b2, h), color=INK2, lw=2, ls="--")
        ax.plot(n, 100 * p_ceil(n, eps, b2, h), color=col, lw=3)
        # any noise, not just the box (k = 3 spreads: what BC's pass@k with z ~ N(0, 1) can eventually find)
        ax.plot(n, 100 * p_ceil(n, eps, b2, h, k=3.0), color=col, lw=1.6, ls=":")
        for m in sorted(set(MODELS)):
            bc_mc, ce_mc = monte_carlo(m, eps, b2, h)
            ax.plot([m], [100 * ce_mc], "o", color=col, ms=8, mec="white", mew=1.2, zorder=4)
            ax.plot([m], [100 * bc_mc], "o", color=INK2, mfc="white", ms=7, mew=1.5, zorder=4)
            rows.append(dict(arch=name.split("\n")[0], n=m, bc=bc_mc, ceiling=ce_mc,
                             bc_closed=float(p_bc(m, eps, b2, h)), ceiling_closed=float(p_ceil(m, eps, b2, h)),
                             trend_index=float(trend_index(m, eps, b2))))
        ax.set_xscale("log")
        ax.set_xticks([2, 4, 6, 12], ["2M", "4M", "6M", "12M"])
        ax.minorticks_off()
        ax.set_title(name, fontsize=13, loc="left")
        ax.set_xlabel("BC training samples")
        ax.set_ylim(-3, 112)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        hi = p_ceil(15, eps, b2, h) > 0.85  # near the dotted line: label below the thick one
        ax.text(15, 100 * p_ceil(15, eps, b2, h) + (-4 if hi else 7), "RL ceiling", ha="right",
                va="top" if hi else "bottom", color=col, fontsize=12.5, fontweight="bold")
        ax.text(15, 100 * p_bc(15, eps, b2, h) - 4, "BC", ha="right", va="top", color=INK2, fontsize=12.5)
        ax.text(1.6, 100 * p_ceil(1.6, eps, b2, h, k=3.0) + 2, "best noise anywhere", ha="left", va="bottom",
                color=col, fontsize=11.5)
        low = p_ceil(2, eps, b2, h) > 0.8  # high curves: put the parameters at the bottom
        ax.text(0.97 if low else 0.03, 0.04 if low else 0.80, f"tolerance {eps:g} D, bias at 2M {b2:g} D,\n{h} critical decision{'s' if h > 1 else ''}",
                transform=ax.transAxes, fontsize=11.5, color=INK2, va="bottom" if low else "top",
                ha="right" if low else "left")
    axes[0].set_ylabel("success (%)")
    fig.suptitle("Toy: the same mechanism gives a falling, a flat-high or a rising RL ceiling as BC trains",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.01, 0.905, "Thick: the RL ceiling with the noise inside the box. Dotted: the best noise anywhere (3 spreads), the toy's "
             "pass@k at large k.\nDashed: BC with random noise. Dots: Monte Carlo, 20,000 scenes. BC always rises; the "
             "in-box ceiling follows the steerable\nmargin, (tolerance + reachable spread) over the model's held-out "
             "error. Units: the scene-specific error D.", fontsize=12, color=INK2,
             va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.83))
    fig.savefig(OUT / "fig_toy_archetypes.png", dpi=130)
    plt.close(fig)
    return rows


def fig_phase():
    eps = np.geomspace(0.05, 5, 160)
    b2 = np.geomspace(0.1, 10, 160)
    E, B = np.meshgrid(eps, b2)
    d_ceil = 100 * (p_ceil(12, E, B) - p_ceil(2, E, B))
    lvl = 100 * p_ceil(6, E, B)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.0))
    ax = axes[0]
    lim = np.nanmax(np.abs(d_ceil))
    im = ax.pcolormesh(E, B, d_ceil, cmap="RdBu", norm=TwoSlopeNorm(0, -lim, lim), shading="auto")
    cs = ax.contour(E, B, lvl, levels=[20, 50, 80, 95], colors=INK, linewidths=1.0)
    ax.clabel(cs, fmt=lambda v: f"{v:.0f}%", fontsize=11)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("task tolerance / scene-specific error")
    ax.set_ylabel("learnable bias at 2M / scene-specific error")
    ax.set_title("Ceiling change 2M → 12M (colour) and level at 6M (lines)", loc="left", fontsize=13)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("points (red: falls, blue: rises)")
    for name, e_, b_, h, col in ARCH:
        ax.plot([e_], [b_], "o", ms=11, color=col, mec="white", mew=1.5)
        left = b_ > 3  # keep the top label inside the axes
        ax.annotate(name.split("\n")[1].strip("()").split(":")[0], (e_, b_), xytext=(-8, 8) if left else (8, 6),
                    textcoords="offset points", ha="right" if left else "left", fontsize=11.5, color=INK,
                    fontweight="bold")
    # right: the trend index decomposition along tolerance, for small and large bias
    ax = axes[1]
    for b_, ls in ((0.6, "-"), (5.0, "--")):
        s, b = sched(4.0, b_)
        red = BETA * b**2 / (b**2 + 1)
        steer = ALPHA * K * s / (eps + K * s)
        ax.plot(eps, steer, color="#d1495b", lw=2.5, ls=ls)
        ax.plot(eps, np.full_like(eps, red), color="#257de0", lw=2.5, ls=ls)
        ax.text(0.055, red + 0.012, f"bias share (bias {b_:g} at 2M)", color="#257de0", fontsize=11.5)
    ax.text(0.9, 0.36, "spread share of the margin", color="#d1495b", fontsize=11.5)
    ax.set_xscale("log")
    ax.set_xlabel("task tolerance / scene-specific error")
    ax.set_ylabel("contribution to d ln(margin) / d ln(samples)")
    ax.set_title("Rises where the bias term beats the spread term", loc="left", fontsize=13)
    ax.set_ylim(0, 0.65)
    fig.suptitle("Toy phase diagram: tolerance and learnable bias decide the sign of the trend",
                 x=0.01, ha="left", fontsize=16, fontweight="bold", y=0.995)
    fig.text(0.01, 0.915, f"{H} critical decision; spread falls as samples^-{ALPHA}, bias as samples^-{BETA}; "
             f"spread at 2M = {S2:g} D; the actor can move the action up to {K:g} spread.", fontsize=12,
             color=INK2, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "fig_toy_phase.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    rows = fig_archetypes()
    fig_phase()
    (OUT / "toy_summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)
