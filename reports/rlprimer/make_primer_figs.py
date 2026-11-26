"""Figures for the RL primer (learnrl): toy computations that make one idea visible each.

    python3 -I make_primer_figs.py            # writes fig_*.png next to this file, prints the numbers the tabs quote

Everything here is computed, nothing is transcribed. The toys are illustrations of mechanisms, not evidence about
RoboEval. Two pieces of the RoboEval repo are run directly: data/score_reward.py (the score and its gradient,
fig_reward_episode) and tuning/param_search.py (the Thompson sampler, fig_thompson).

The flow-matching toys (fig_modes, fig_cfg, fig_loop) use the *ideal* velocity field of a weighted data set, in
closed form: with x_t = t*eps + (1-t)*a (t = 1 is noise, as in pi0.5) and the data smoothed by a Gaussian kernel of
width h (standing in for a network's generalisation), the field a perfectly trained network would learn is the
posterior-weighted average of the per-sample conditional velocities. Sampling integrates dx/dt = v from t = 1 to 0.
"""
from __future__ import annotations

import math
import sys
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "rlprimer"  # figures and data live outside the repo
REPO = (Path.home() / "code/learnrl/RoboEvalSolution")
sys.path.insert(0, str(REPO / "src"))

from roboeval_solution.data import score_reward as sr  # noqa: E402

sr._REFERENCE_PATH = HERE.parent / "roboeval" / "src" / "human_reference.json"
from roboeval_solution.tuning.param_search import Param, ParamSearch  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID, GREY = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": False, "font.family": "DejaVu Sans",
})
NUM: dict[str, object] = {}


def save(fig, name):
    p = HERE / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", p)


def tint(hex_, a=0.14):
    h = hex_.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def box(ax, x, y, w, h, text, color, fs=12.5, fill=0.14, weight="normal", ec=None, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                fc=tint(color, fill), ec=ec or color, lw=1.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight,
            linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color=INK2, lw=1.8, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=16, color=color, lw=lw,
                                 ls=ls, shrinkA=0, shrinkB=0))


def canvas(w=13, h=5.5):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


# ── ideal flow-matching sampler (closed form) ────────────────────────────────────────────────────────────────────
def ideal_v(x, t, data, w, h):
    """Velocity a perfectly trained flow model learns for the weighted data set smoothed by N(0, h^2).
    x_t = t*eps + (1-t)*a, eps ~ N(0,1); returns E[eps - a | x_t = x]."""
    s2 = t ** 2 + (1 - t) ** 2 * h ** 2
    y = x[:, None] - (1 - t) * data[None, :]  # [M, N]
    logp = -y ** 2 / (2 * s2) + np.log(np.maximum(w, 1e-300))[None, :]
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    p /= p.sum(1, keepdims=True)
    u = y * (t - (1 - t) * h ** 2) / s2 - data[None, :]
    return (p * u).sum(1)


def sample_flow(n, rng, cond=None, uncond=None, w_cfg=1.0, h=0.15, steps=20, return_path=False):
    """cond/uncond: (data, weights). CFG: v = v_u + w (v_c - v_u). With only `uncond`, plain sampling."""
    x = rng.standard_normal(n)
    ts = np.linspace(1.0, 0.0, steps + 1)
    path = [x.copy()]
    for i in range(steps):
        t, dt = ts[i], ts[i] - ts[i + 1]
        vu = ideal_v(x, t, *uncond, h)
        v = vu if cond is None else vu + w_cfg * (ideal_v(x, t, *cond, h) - vu)
        x = x - dt * v
        path.append(x.copy())
    return (x, np.array(path), ts) if return_path else x


# ── P0: route map ────────────────────────────────────────────────────────────────────────────────────────────────
def fig_route():
    fig, ax = canvas(13, 6.2)
    ax.set_xlim(-0.012, 1.0)
    groups = [
        ("Idea 1 · Your outputs become\nyour next inputs", BLUE, "builds on: conditional models,\nregression, generative models",
         ["1 · Robots for ML people", "2 · Imitation learning"], "RoboEval 1, 2"),
        ("Idea 2 · Credit assignment", VIOLET, "builds on: regression targets,\nloss weighting, pseudo-labels",
         ["3 · From score to reward", "4 · Values and advantages", "5 · Improving a policy\nwith supervised learning"],
         "RoboEval 3, 4"),
        ("Idea 3 · You generate\nyour own training data", ORANGE, "builds on: active learning,\nself-training, Bayesian opt.",
         ["6 · The RL loop", "7 · Exploration and\nrecovery data", "8 · Test-time search\nand tuning"],
         "RoboEval 4, 5, 6"),
    ]
    gw, gap, x0 = 0.300, 0.035, 0.0
    for gi, (title, col, builds, tabs, unlocks) in enumerate(groups):
        x = x0 + gi * (gw + gap)
        ax.add_patch(FancyBboxPatch((x, 0.13), gw, 0.85, boxstyle="round,pad=0.006,rounding_size=0.015",
                                    fc=tint(col, 0.07), ec=col, lw=1.6))
        ax.text(x + gw / 2, 0.915, title, ha="center", va="center", fontsize=14, weight="bold", color=INK,
                linespacing=1.25)
        ax.text(x + gw / 2, 0.79, builds, ha="center", va="center", fontsize=11.5, color=INK2, linespacing=1.3)
        n = len(tabs)
        bh, top = 0.115, 0.70
        for k, tname in enumerate(tabs):
            y = top - k * (bh + 0.035) - bh
            box(ax, x + 0.03, y, gw - 0.06, bh, tname, col, fs=12.5, fill=0.22)
            if k < n - 1:
                arrow(ax, x + gw / 2, y, x + gw / 2, y - 0.035, color=col, lw=1.6)
        ax.text(x + gw / 2, 0.06, f"unlocks  {unlocks}", ha="center", va="center", fontsize=12.5, color=INK,
                weight="bold")
        if gi < 2:
            arrow(ax, x + gw + 0.004, 0.55, x + gw + gap - 0.004, 0.55, color=INK2, lw=2.2)
    ax.text(0.5, -0.03, "Tab 0 is this map; tab 9 is the study plan. Read left to right; each tab takes 10–15 minutes.",
            ha="center", va="center", fontsize=12, color=INK2)
    save(fig, "fig_route.png")


# ── P1: arm kinematics ───────────────────────────────────────────────────────────────────────────────────────────
def fig_arm():
    L1, L2 = 0.40, 0.35
    n = 31
    s = np.linspace(0, 1, n)
    mj = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5  # minimum-jerk timing
    p0, p1 = np.array([0.62, -0.05]), np.array([0.12, 0.50])
    P = p0[None] + mj[:, None] * (p1 - p0)[None]
    x, y = P[:, 0], P[:, 1]
    c2 = (x ** 2 + y ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    th2 = -np.arccos(np.clip(c2, -1, 1))  # elbow up
    th1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(th2), L1 + L2 * np.cos(th2))
    t = np.arange(n) / 20.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    ax = axes[0]
    for k, i in enumerate([0, 9, 15, 21, 30]):
        a = 0.25 + 0.75 * k / 4
        e = np.array([L1 * np.cos(th1[i]), L1 * np.sin(th1[i])])
        hnd = P[i]
        ax.plot([0, e[0], hnd[0]], [0, e[1], hnd[1]], color=BLUE, lw=5, alpha=a, solid_capstyle="round")
        ax.plot(*e, "o", color="white", mec=BLUE, mew=2, ms=9, alpha=a)
        ax.plot(*hnd, "o", color=ORANGE, ms=9, alpha=a)
    ax.plot(x, y, color=ORANGE, lw=2.2, ls=(0, (4, 3)))
    ax.add_patch(Rectangle((-0.08, -0.06), 0.16, 0.06, fc=GREY, ec=INK2))
    ax.text(p0[0] + 0.02, p0[1] - 0.06, "start", color=INK2, fontsize=12)
    ax.text(p1[0] - 0.02, p1[1] + 0.04, "end", color=INK2, fontsize=12)
    ax.text(0.30, 0.62, "hand moves in a\nstraight line", color=ORANGE, fontsize=12.5, ha="center")
    ax.set_aspect("equal")
    ax.set_xlim(-0.32, 0.8)
    ax.set_ylim(-0.12, 0.72)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("A 2-joint arm, 5 snapshots over 1.5 s", loc="left")
    ax = axes[1]
    ax.plot(t, np.degrees(th1), color=BLUE, lw=2.5, label="θ1 shoulder")
    ax.plot(t, np.degrees(th2), color=VIOLET, lw=2.5, label="θ2 elbow")
    ygrid(ax)
    ax.set_xlabel("time (s); one action every 50 ms")
    ax.set_ylabel("joint angle (degrees)")
    ax.set_title("The same motion in joint space is curved and non-uniform", loc="left")
    ax.legend(frameon=False, loc="center left")
    fig.tight_layout()
    save(fig, "fig_arm.png")
    NUM["arm_th1_range"] = (float(np.degrees(th1.min())), float(np.degrees(th1.max())))


# ── P1: control timeline ─────────────────────────────────────────────────────────────────────────────────────────
def fig_timeline():
    H, replan, keep, T = 30, 8, 4, 44
    fig, ax = plt.subplots(figsize=(13, 5.6))
    calls = range(0, 33, replan)
    for k, s0 in enumerate(calls):
        y = len(list(calls)) - k
        end = min(s0 + H, T)
        ax.add_patch(Rectangle((s0, y - 0.32), end - s0, 0.64, fc=tint(GREY, 0.18), ec=GREY, lw=1))
        if s0 + H > T:
            ax.text(T + 0.3, y, "…", va="center", color=INK2)
        ax.add_patch(Rectangle((s0, y - 0.32), replan, 0.64, fc=BLUE, ec=BLUE, lw=1))
        if k > 0:
            ax.add_patch(Rectangle((s0, y - 0.32), keep, 0.64, fc="none", ec=ORANGE, lw=2.2, hatch="///"))
        ax.text(-0.6, y, f"call {k + 1}", ha="right", va="center", fontsize=12.5)
    ytop = len(list(calls)) + 0.95
    for s in range(T):
        ax.plot([s, s], [ytop - 0.18, ytop + 0.18], color=INK2, lw=1)
    ax.text(0, ytop + 0.45, "an observation every 50 ms: 5 camera images + 30-D joint state", fontsize=12.5,
            color=INK2)
    ax.annotate("one chunk = 30 actions = 1.5 s", xy=(15, 5.4), xytext=(15, 5.4), fontsize=12.5, ha="center",
                color=INK)
    ax.annotate("executed (replan = 8)", xy=(4, 5 - 0.32), xytext=(1.0, 0.05), fontsize=12.5, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.4))
    ax.annotate("first 4 pinned to the previous plan (keep = 4)", xy=(10, 4 - 0.32), xytext=(12.5, 0.05),
                fontsize=12.5, color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.4))
    ax.text(31, 4.0, "planned, never executed:\nreplaced by the next call", fontsize=12, color=INK2, va="center")
    ax.set_xlim(-4.5, T + 1)
    ax.set_ylim(-0.3, ytop + 0.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    xt = np.arange(0, T + 1, 8)
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{v}\n{v / 20:.1f} s" for v in xt])
    ax.set_xlabel("control step (20 Hz)")
    ax.set_title("Receding-horizon control: plan 1.5 s, execute 0.4 s, re-plan from the new observation", loc="left")
    save(fig, "fig_timeline.png")


# ── P2: compounding errors ───────────────────────────────────────────────────────────────────────────────────────
def fig_compound():
    T = 800
    t = np.arange(T + 1)
    rho = 0.1
    fig, ax = plt.subplots(figsize=(13, 5.6))
    cols = {0.001: BLUE, 0.005: VIOLET, 0.02: ORANGE}
    for eps, c in cols.items():
        bc = (1 - eps) ** t
        on = np.empty(T + 1)
        on[0] = 1
        for i in range(T):
            on[i + 1] = on[i] * (1 - eps) + (1 - on[i]) * rho
        ax.plot(t / 20, bc, color=c, lw=2.5, label=f"slip rate ε = {eps:.1%} per step, never recovers")
        ax.plot(t / 20, on, color=c, lw=2.2, ls=(0, (5, 3)), label=f"ε = {eps:.1%}, trained to recover (ρ = 10%/step)")
        NUM[f"compound_eps{eps}_400"] = (float(bc[400]), float(on[400]))
        NUM[f"compound_eps{eps}_200"] = (float(bc[200]), float(on[200]))
        NUM[f"compound_eps{eps}_800"] = (float(bc[800]), float(on[800]))
    for s, lab in [(10, "10 s: lift pot / tray"), (20, "20 s: most tasks"), (40, "40 s: book to shelf")]:
        ax.axvline(s, color=GREY, lw=1.3, ls=(0, (2, 3)))
        ax.text(s - 0.4, 1.03, lab, ha="right" if s == 40 else "center", fontsize=11.5, color=INK2)
    ygrid(ax)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(0, 40.5)
    ax.set_xlabel("time into the episode (s), 20 actions per second")
    ax.set_ylabel("P(still on states the demos cover)")
    ax.set_title("A per-step error that looks tiny compounds over hundreds of steps", loc="left", pad=26)
    ax.legend(frameon=False, fontsize=11.5, loc="upper left", ncol=2, bbox_to_anchor=(0.0, -0.13))
    save(fig, "fig_compound.png")


# ── P2: multimodal demos ─────────────────────────────────────────────────────────────────────────────────────────
def fig_modes():
    rng = np.random.default_rng(0)
    N = 600
    side = rng.random(N) < 0.5
    demos = np.where(side, -1.0, 1.0) + 0.18 * rng.standard_normal(N)
    mse = demos.mean()
    w = np.ones(N)
    xs, path, ts = sample_flow(40, rng, uncond=(demos, w), h=0.10, steps=20, return_path=True)
    samp = sample_flow(4000, rng, uncond=(demos, w), h=0.10, steps=20)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, gridspec_kw={"width_ratios": [1.5, 1.0]})
    ax = axes[0]
    for i in range(path.shape[1]):
        c = BLUE if path[-1, i] < 0 else VIOLET
        ax.plot(ts, path[:, i], color=c, lw=1.6, alpha=0.75)
    ax.axhspan(-0.4, 0.4, color=tint(RED, 0.18), lw=0)
    ax.text(0.02, 0.0, "obstacle", color=RED, va="center", ha="right", fontsize=12.5,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.invert_xaxis()
    ax.set_xlabel("flow time t  (1 = pure noise  →  0 = action)")
    ax.set_ylabel("action: sideways step (left −, right +)")
    ax.set_title("Flow matching: integrate a learned velocity from noise", loc="left")
    ax = axes[1]
    bins = np.linspace(-2.2, 2.2, 45)
    ax.hist(demos, bins=bins, orientation="horizontal", color=tint(GREY, 0.45), ec="white", label="demos")
    ax.hist(samp, bins=bins, orientation="horizontal", histtype="step", color=BLUE, lw=2.4,
            weights=np.full(len(samp), N / len(samp)), label="flow policy samples")
    ax.axhline(mse, color=ORANGE, lw=3, label=f"MSE regression: {mse:+.2f}")
    ax.axhspan(-0.4, 0.4, color=tint(RED, 0.18), lw=0)
    ax.set_xlabel("count")
    ax.set_title("What each policy outputs", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=11.5)
    fig.tight_layout()
    save(fig, "fig_modes.png")
    NUM["modes_mse"] = float(mse)
    NUM["modes_flow_in_obstacle"] = float(np.mean(np.abs(samp) < 0.4))


# ── P3: score -> per-step reward ─────────────────────────────────────────────────────────────────────────────────
def fig_reward_episode():
    fam = "StackTwoBlocks"
    MI = sr.MI
    mbar = np.zeros(13)
    for k, v in dict(success=0.95, tp=0.97, cpl=1.06, jpl=3.6, opl=2.5, ct=6.0, scc=0.0, ecc=0.1, sc=0.05,
                     mjj=80.0, mcj=19.0, bavd=0.45, bgvd=0.055).items():
        mbar[MI[k]] = v
    S_bar, g = sr.task_score_and_grad(fam, mbar)
    T = 120
    t = np.arange(T)
    speed = np.exp(-0.5 * ((t[:, None] - np.array([20, 58, 96])[None]) / 9.0) ** 2).sum(1) + 0.15
    speed /= speed.sum()
    inc = np.zeros((T, 13))
    inc[:, MI["cpl"]] = 1.06 * speed
    inc[:, MI["jpl"]] = 3.6 * speed
    inc[:, MI["opl"]] = 2.5 * speed
    inc[:, MI["ct"]] = 1 / 20
    inc[52, MI["ecc"]] = 1.0
    for s in (38, 76, 112):
        inc[s, MI["tp"]] = 1 / 3
    inc[T - 1, MI["success"]] = 1.0
    r = sr.step_rewards(inc, g)
    parts = {
        "task progress + success": inc[:, [MI["success"], MI["tp"]]] @ g[[MI["success"], MI["tp"]]],
        "time + path length": inc[:, [MI["cpl"], MI["jpl"], MI["opl"], MI["ct"]]]
        @ g[[MI["cpl"], MI["jpl"], MI["opl"], MI["ct"]]],
        "collision": inc[:, [MI["ecc"]]] @ g[[MI["ecc"]]],
    }
    mT = inc.sum(0)
    mT[MI["mjj"]], mT[MI["mcj"]], mT[MI["bavd"]], mT[MI["bgvd"]] = 80.0, 19.0, 0.45, 0.055
    S_T, _ = sr.task_score_and_grad(fam, mT)
    lin = S_bar + g @ (mT - mbar)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axes[0]
    cols = [GREEN, BLUE, RED]
    for (lab, v), c in zip(parts.items(), cols):
        nz = np.abs(v) > 1e-12
        tot = v.sum()
        ax.vlines(t[nz], 0, v[nz], color=c, lw=2.6 if c != BLUE else 2.0, label=f"{lab}: total {tot:+.3f}")
    ax.axhline(0, color=INK2, lw=1)
    ygrid(ax)
    ax.set_ylabel("reward r_t = g · Δm_t")
    ax.set_title("One stack-blocks episode: the score's gradient turns metric changes into per-step rewards",
                 loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=11.5)
    for s, lab in [(38, "block 1 lifted"), (76, "stage 2"), (112, "stacked")]:
        ax.text(s, parts["task progress + success"][s] + 0.006, lab, ha="center", fontsize=11, color=INK2)
    ax.text(52, parts["collision"][52] - 0.012, "bumps\nthe table", ha="center", va="top", fontsize=11, color=RED)
    ax.text(60, 0.22, "every step also costs about −0.001 for time and path length:\ntoo small to see here, it is the slow downward drift below",
            fontsize=11.5, color=BLUE)
    ax = axes[1]
    ax.plot(t, np.cumsum(r), color=INK, lw=2.4)
    ygrid(ax)
    ax.set_ylabel("Σ rewards so far")
    ax.set_xlabel("control step (20 Hz), 6 s episode")
    fig.tight_layout()
    save(fig, "fig_reward_episode.png")
    NUM.update(reward_sum=float(r.sum()), score_exact=float(S_T), score_linear=float(lin), score_bar=float(S_bar),
               reward_const=float(S_bar - g @ mbar), reward_parts={k: float(v.sum()) for k, v in parts.items()},
               reward_per_step_eff=float(parts["time + path length"].mean()),
               g={k: float(g[MI[k]]) for k in ("success", "tp", "cpl", "ct", "ecc")})
    # how good is the linearisation across plausible episodes?
    rng = np.random.default_rng(1)
    errs, spread = [], []
    for _ in range(4000):
        m = mbar.copy()
        succ = rng.random() < 0.95
        m[MI["success"]] = float(succ)
        m[MI["tp"]] = 1.0 if succ else rng.choice([0, 1 / 3, 2 / 3])
        m[MI["ct"]] = 20.0 if not succ else float(np.clip(rng.normal(6.0, 1.2), 3, 19))
        scale = m[MI["ct"]] / 6.0 * rng.lognormal(0, 0.15)
        for k, v in (("cpl", 1.06), ("jpl", 3.6), ("opl", 2.5)):
            m[MI[k]] = v * scale
        m[MI["ecc"]] = rng.poisson(0.1)
        S, _ = sr.task_score_and_grad(fam, m)
        errs.append((S_bar + g @ (m - mbar)) - S)
        spread.append(S)
    errs, spread = np.array(errs), np.array(spread)
    NUM["lin_err_sd"] = float(errs.std())
    NUM["score_sd"] = float(spread.std())
    NUM["lin_corr"] = float(np.corrcoef(spread, spread + errs)[0, 1])
    from scipy.stats import spearmanr
    NUM["lin_spearman"] = float(spearmanr(spread, spread + errs)[0])


# ── P4: GAE bias-variance ────────────────────────────────────────────────────────────────────────────────────────
def fig_lambda():
    rng = np.random.default_rng(2)
    Ns, slip, cost = 9, 0.2, 0.01  # states 1..9, terminals 0 and 10
    # exact values under the 50/50 policy: move right w.p. 0.5 overall; reward -cost per step, +1 on right exit
    A = np.zeros((Ns, Ns))
    b = np.zeros(Ns)
    for s in range(1, Ns + 1):
        i = s - 1
        A[i, i] = 1
        b[i] = -cost
        for s2, p in ((s + 1, 0.5), (s - 1, 0.5)):
            if 1 <= s2 <= Ns:
                A[i, s2 - 1] -= p
            elif s2 == Ns + 1:
                b[i] += p * 1.0
    V = np.zeros(Ns + 2)
    V[1:Ns + 1] = np.linalg.solve(A, b)

    def Q(s, a):  # a = +1 right, -1 left
        out = -cost
        for d, p in ((a, 1 - slip), (-a, slip)):
            s2 = s + d
            out += p * (1.0 if s2 == Ns + 1 else V[s2])
        return out

    Atrue = {(s, a): Q(s, a) - V[s] for s in range(1, Ns + 1) for a in (-1, 1)}
    n_ep, L = 6000, 400
    S = np.zeros((n_ep, L + 1), int)
    act = np.zeros((n_ep, L), int)
    R = np.zeros((n_ep, L))
    alive = np.zeros((n_ep, L), bool)
    s = np.full(n_ep, 5)
    S[:, 0] = s
    live = np.ones(n_ep, bool)
    for k in range(L):
        a = np.where(rng.random(n_ep) < 0.5, 1, -1)
        d = np.where(rng.random(n_ep) < 1 - slip, a, -a)
        s2 = np.where(live, s + d, s)
        alive[:, k] = live
        act[:, k] = a
        R[:, k] = np.where(live, -cost + (s2 == Ns + 1), 0.0)
        S[:, k + 1] = s2
        live = live & (s2 >= 1) & (s2 <= Ns)
        s = s2
    assert not live.any(), "raise L"
    At = np.vectorize(lambda s_, a_: Atrue.get((s_, a_), 0.0))(S[:, :L], act)
    lams = np.linspace(0, 1, 21)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharex=True)
    cols = [GREEN, BLUE, VIOLET, ORANGE]
    best = {}
    for sd_b, c in zip((0.0, 0.03, 0.10, 0.25), cols):
        rmse = np.zeros(len(lams))
        bias2 = np.zeros(len(lams))
        n_crit = 40
        key = (S[:, :L] * 2 + (act > 0))[alive]
        for _ in range(n_crit):
            Vh = V.copy()
            Vh[1:Ns + 1] += sd_b * rng.standard_normal(Ns)
            Vh[0] = Vh[Ns + 1] = 0.0
            vs, vs2 = Vh[S[:, :L]], Vh[S[:, 1:]]
            delta = np.where(alive, R + vs2 - vs, 0.0)
            for li, lam in enumerate(lams):
                adv = np.zeros_like(delta)
                acc = np.zeros(n_ep)
                for k in range(L - 1, -1, -1):
                    acc = delta[:, k] + lam * acc
                    adv[:, k] = acc
                err = (adv - At)[alive]
                rmse[li] += np.mean(err ** 2) / n_crit
                cnt = np.bincount(key, minlength=2 * Ns + 4)
                gm = np.bincount(key, weights=err, minlength=2 * Ns + 4) / np.maximum(cnt, 1)
                bias2[li] += (cnt * gm ** 2).sum() / cnt.sum() / n_crit
        rmse = np.sqrt(rmse)
        bias = np.sqrt(bias2)
        axes[1].plot(lams, bias, color=c, lw=2.5, marker="o", ms=5)
        j = int(np.argmin(bias))
        axes[1].plot(lams[j], bias[j], "o", ms=13, mfc="none", mec=c, mew=2.5)
        NUM.setdefault("lambda_bias_best", {})[sd_b] = (float(lams[j]), float(bias[j]))
        ax = axes[0]
        ax.plot(lams, rmse, color=c, lw=2.5, marker="o", ms=5,
                label=f"critic error sd {sd_b:.2f}" + ("  (perfect critic)" if sd_b == 0 else ""))
        i = int(np.argmin(rmse))
        ax.plot(lams[i], rmse[i], "o", ms=13, mfc="none", mec=c, mew=2.5)
        NUM.setdefault("lambda_bias", {})[sd_b] = {float(lams[j]): round(float(np.sqrt(bias2[j])), 4) for j in (0, 10, 19, 20)}
        best[sd_b] = (float(lams[i]), float(rmse[i]), float(rmse[0]), float(rmse[-1]),
                      float(rmse[np.argmin(np.abs(lams - 0.95))]))
    for ax in axes:
        ax.axvline(0.95, color=GREY, lw=1.4, ls=(0, (2, 3)))
        ax.text(0.935, ax.get_ylim()[1] * 0.97, "RoboEval\nλ = 0.95", ha="right", va="top", fontsize=12, color=INK2)
        ygrid(ax)
        ax.set_xlabel("GAE λ")
    axes[0].set_ylabel("error of one estimate (RMSE)")
    axes[0].set_title("Total error of one estimate", loc="left")
    axes[1].set_ylabel("systematic error (RMS bias)")
    axes[1].set_title("The part that does not average out", loc="left")
    axes[0].legend(frameon=False, loc="upper left", fontsize=11.5)
    fig.tight_layout()
    save(fig, "fig_lambda.png")
    NUM["lambda_best"] = best
    NUM["lambda_true_adv"] = float(np.abs(At[alive]).mean())
    NUM["lambda_mean_len"] = float(alive.sum(1).mean())


# ── P5/P6 shared toy ─────────────────────────────────────────────────────────────────────────────────────────────
def score_fn(a):
    return np.where(np.abs(a) < 1.0, 1.0 - 0.3 * np.abs(a), 0.0)


def mixed_policy(n, rng):
    careful = rng.random(n) < 0.55
    return np.where(careful, 0.6 * rng.standard_normal(n), 1.8 + 0.9 * rng.standard_normal(n))


def label(score):
    """RoboEval-style: normalise per task, -0.2, clip +-2; token prob ramps 0.5 -> 0.9 over A in [0, 2]; weight e^A."""
    A = np.clip((score - score.mean()) / (score.std() + 1e-9) - 0.2, -2, 2)
    tt = np.clip(A / 2.0, 0, 1)
    p_neutral = np.where(A < 0, 1.0, (1 - tt) * 0.5 + tt * 0.1)
    return A, 1 - p_neutral, np.exp(A)


def fig_cfg():
    rng = np.random.default_rng(3)
    a = mixed_policy(1000, rng)
    sc = score_fn(a)
    A, p_tok, wexp = label(sc)
    cond = (a, wexp * p_tok)
    unc = (a, wexp * (1 - p_tok))
    n = 6000
    bc = sample_flow(n, rng, uncond=(a, np.ones_like(a)))
    ws = [0, 1, 2, 3, 4, 6, 8, 10]
    res = {}
    samples = {}
    for w in ws:
        x = sample_flow(n, rng, cond=cond, uncond=unc, w_cfg=w)
        res[w] = (float(score_fn(x).mean()), float(np.mean(np.abs(x) < 1)))
        samples[w] = x
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    bins = np.linspace(-3, 5, 81)
    ax.axvspan(-1, 1, color=tint(GREEN, 0.10), lw=0)
    ax.text(-2.9, 1.55, "green band:\nsuccess zone,\nscore highest at 0", ha="left", va="top", fontsize=11.5, color=GREEN)
    ax.hist(a, bins=bins, density=True, color=tint(GREY, 0.45), ec="white", label="collected data (BC learns this)")
    for w, c, lab in ((0, GREY, "w = 0: no token, exp(A) weighting only"), (1, BLUE, "w = 1: conditioned on 'good'"),
                      (3, GREEN, "w = 3: guided"), (8, ORANGE, "w = 8: strongly guided")):
        ax.hist(samples[w], bins=bins, density=True, histtype="step", lw=2.3, color=c, label=lab,
                ls=(0, (4, 2)) if w == 0 else "-")
    ax.set_xlim(-3, 5)
    ax.set_ylim(0, 1.65)
    ax.set_xlabel("action (e.g. grasp offset, cm)")
    ax.set_ylabel("density")
    ax.set_title("Same data, different conditioning", loc="left")
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    ax = axes[1]
    ax.axvspan(2.5, 9.4, color=tint(VIOLET, 0.10), lw=0)
    ax.text(5.95, 0.08, "range of the final\nRoboEval settings", ha="center", fontsize=11.5, color=VIOLET)
    ax.plot(ws, [res[w][0] for w in ws], color=BLUE, lw=2.5, marker="o", label="mean score")
    ax.plot(ws, [res[w][1] for w in ws], color=GREEN, lw=2.5, marker="s", label="success rate")
    bsc, bsu = float(score_fn(bc).mean()), float(np.mean(np.abs(bc) < 1))
    ax.axhline(bsc, color=BLUE, lw=1.5, ls=(0, (2, 3)))
    ax.axhline(bsu, color=GREEN, lw=1.5, ls=(0, (2, 3)))
    ax.text(10, bsc - 0.02, f"BC score {bsc:.2f}", ha="right", va="top", fontsize=11, color=BLUE)
    ax.text(10, bsu + 0.015, f"BC success {bsu:.2f}", ha="right", va="bottom", fontsize=11, color=GREEN)
    ygrid(ax)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("guidance scale w")
    ax.set_title("Guidance strength vs outcome", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    fig.tight_layout()
    save(fig, "fig_cfg.png")
    NUM["cfg"] = {w: res[w] for w in ws}
    NUM["cfg_bc"] = (bsc, bsu)
    NUM["cfg_data"] = (float(sc.mean()), float(np.mean(np.abs(a) < 1)))
    NUM["cfg_token_share"] = float((p_tok * wexp).sum() / wexp.sum())


def run_loop(arm, seed, rounds=10, M=400, w_cfg=3.0, decay=0.8):
    rng = np.random.default_rng(100 + seed)
    demos = mixed_policy(1000, rng)
    d_ok = score_fn(demos) > 0
    hist, dens = [], {}
    roll_a, roll_s, roll_age, roll_lab = [], [], [], []
    for r in range(rounds + 1):
        if r == 0:
            x = sample_flow(M, rng, uncond=(demos, np.ones_like(demos)))
        else:
            ra = np.concatenate(roll_a)
            age_w = np.concatenate([np.full(len(x_), decay ** (r - 1 - k)) for k, x_ in enumerate(roll_a)])
            if arm == "self":
                data = np.concatenate([demos, ra])
                w = np.concatenate([np.full(len(demos), age_w.sum() / len(demos)), age_w])
                x = sample_flow(M, rng, uncond=(data, w))
            elif arm == "filter":
                ok = np.concatenate(roll_s) > 0
                data = np.concatenate([demos[d_ok], ra[ok]])
                w = np.concatenate([np.full(d_ok.sum(), age_w[ok].sum() / d_ok.sum()), age_w[ok]])
                x = sample_flow(M, rng, uncond=(data, w))
            else:  # advantage-conditioned + CFG
                p_tok = np.concatenate([lab[1] for lab in roll_lab])
                wexp = np.concatenate([lab[2] for lab in roll_lab])
                rw = age_w * wexp
                demo_w = np.full(len(demos), rw.sum() / len(demos))  # demo share 0.5, always neutral (A = -1)
                unc = (np.concatenate([demos, ra]), np.concatenate([demo_w, rw * (1 - p_tok)]))
                cond = (ra, rw * p_tok)
                x = sample_flow(M, rng, cond=cond, uncond=unc, w_cfg=w_cfg)
        s = score_fn(x)
        hist.append(float(s.mean()))
        if r in (0, 3, rounds):
            dens[r] = x
        roll_a.append(x)
        roll_s.append(s)
        roll_lab.append(label(s))
    return np.array(hist), dens


def fig_loop():
    arms = {"self": ("self-training on own rollouts, no reward", GREY),
            "filter": ("filtered BC: imitate successes only", BLUE),
            "adv": ("advantage token + CFG (w = 3), RoboEval-style", GREEN)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax = axes[0]
    out = {}
    dens_adv = None
    for arm, (lab, c) in arms.items():
        H = []
        for seed in range(5):
            h, dens = run_loop(arm, seed)
            H.append(h)
            if arm == "adv" and seed == 0:
                dens_adv = dens
        H = np.array(H)
        r = np.arange(H.shape[1])
        ax.fill_between(r, H.min(0), H.max(0), color=tint(c, 0.25), lw=0)
        ax.plot(r, H.mean(0), color=c, lw=2.6, marker="o", ms=5, label=lab)
        out[arm] = (float(H.mean(0)[0]), float(H.mean(0)[3]), float(H.mean(0)[-1]))
    ygrid(ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("round (collect → label → retrain)")
    ax.set_ylabel("mean score of the round's rollouts")
    ax.set_title("Repeated supervised learning on your own data", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=11.5)
    ax = axes[1]
    bins = np.linspace(-3, 5, 61)
    ax.axvspan(-1, 1, color=tint(GREEN, 0.10), lw=0)
    for r_, c in ((0, GREY), (3, BLUE), (10, GREEN)):
        ax.hist(dens_adv[r_], bins=bins, density=True, histtype="step", lw=2.4, color=c, label=f"round {r_}")
    ax.set_xlabel("action")
    ax.set_ylabel("density")
    ax.set_title("The RoboEval-style policy, round by round", loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_loop.png")
    NUM["loop"] = out


# ── P7: reachability ─────────────────────────────────────────────────────────────────────────────────────────────
def fig_reach():
    p = np.linspace(0.05, 1.0, 200)
    per_collect = 250
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    ax = axes[0]
    cols = [AQUA, BLUE, VIOLET, MAGENTA, ORANGE]
    for k, c in zip(range(1, 6), cols):
        ax.plot(p, per_collect * p ** k, color=c, lw=2.4, label=f"reach stage {k}")
    ax.axhline(1, color=RED, lw=1.5, ls=(0, (3, 3)))
    ax.text(0.06, 1.25, "one example per collect", color=RED, fontsize=11.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 400)
    ygrid(ax)
    ax.set_xlabel("P(clear each stage | reached the previous one)")
    ax.set_ylabel("episodes per collect (250 per task)")
    ax.set_title("Later stages are seen exponentially less", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=11.5)
    ax = axes[1]
    pp = np.array([0.3, 0.5, 0.7])
    xs = np.arange(len(pp))
    wbar = 0.26
    vals = {"from reset (5 stages)": (1 / pp ** 5, GREY),
            "from a saved state 2 stages before the end": (1 / pp ** 2, BLUE),
            "scripted expert with privileged state": (np.full(3, 1 / 0.995), GREEN)}
    for i, (lab, (v, c)) in enumerate(vals.items()):
        bars = ax.bar(xs + (i - 1) * wbar, v, wbar * 0.92, color=c, label=lab)
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv * 1.12, f"{vv:.0f}" if vv >= 10 else f"{vv:.1f}",
                    ha="center", fontsize=11.5)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 8000)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"p = {v}" for v in pp])
    ygrid(ax)
    ax.set_ylabel("attempts per full success")
    ax.set_title("Three ways to get examples of the last stage", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    fig.tight_layout()
    save(fig, "fig_reach.png")
    NUM["reach_p05_stage5"] = 250 * 0.5 ** 5


# ── P8: best-of-N with a verifier ────────────────────────────────────────────────────────────────────────────────
def fig_bestofn():
    rng = np.random.default_rng(4)
    n_sit, Nmax, c = 200_000, 16, 0.5
    theta = -1.2815516  # 10% base failure
    zs = rng.standard_normal((n_sit, 1))
    zi = rng.standard_normal((n_sit, Nmax))
    q = math.sqrt(c) * zs + math.sqrt(1 - c) * zi
    e = rng.standard_normal((n_sit, Nmax))
    Ns = np.arange(1, Nmax + 1)
    fig, ax = plt.subplots(figsize=(13, 5.6))
    res = {}
    for rho, col in ((0.0, GREY), (0.3, AQUA), (0.6, BLUE), (0.9, VIOLET), (1.0, ORANGE)):
        v = rho * zi + math.sqrt(1 - rho ** 2) * e
        fails = []
        for N in Ns:
            pick = np.argmax(v[:, :N], 1)
            qq = q[np.arange(n_sit), pick]
            fails.append(np.mean(qq < theta))
        fails = np.array(fails) * 100
        lab = "no verifier (random pick)" if rho == 0 else ("perfect verifier" if rho == 1 else
                                                              f"verifier correlation ρ = {rho}")
        ax.plot(Ns, fails, color=col, lw=2.5, marker="o", ms=5, label=lab)
        res[rho] = (float(fails[0]), float(fails[5]), float(fails[-1]))
    floor = np.mean(math.sqrt(c) * zs[:, 0] + math.sqrt(1 - c) * zi.max(1) < theta) * 100
    ax.axvline(6, color=GREY, lw=1.4, ls=(0, (2, 3)))
    ax.text(6.15, 10.3, "RoboEval server: N = 6", fontsize=12, color=INK2)
    ygrid(ax)
    ax.set_ylim(0, 11)
    ax.set_xlabel("candidates sampled per call (N)")
    ax.set_ylabel("failure rate (%)")
    ax.set_title("Best-of-N only fixes what varies between candidates, and only as well as the verifier ranks",
                 loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    save(fig, "fig_bestofn.png")
    NUM["bestofn"] = res
    NUM["bestofn_floor16"] = float(floor)


# ── P8: the repo's Thompson sampler on a known problem ───────────────────────────────────────────────────────────
def true_p(w, tau):
    return np.clip(0.95 - 0.8 * np.log(w / 6.0) ** 2 - 3.0 * (tau - 0.15) ** 2, 0, 1)


def fig_thompson():
    space = (Param("noise_temperature", "continuous", 0.05, 0.7, 0.3),
             Param("cfg_scale", "continuous", 2.6, 10.0, 5.0, log=True))
    task = "LiftPot"
    n_ep = 2000
    rng = np.random.default_rng(5)
    ps = ParamSearch(space, [task], seed=5)
    draws, succ, snaps = [], [], {}
    pcfg = space[1]
    grid_u = pcfg.grid()
    grid_w = pcfg.from_u(grid_u)
    for i in range(1, n_ep + 1):
        cfg = ps.sample(task)
        p = float(true_p(cfg["cfg_scale"], cfg["noise_temperature"]))
        r = float(rng.random() < p)
        ps.update(task, cfg, r)
        draws.append((cfg["cfg_scale"], cfg["noise_temperature"], p))
        succ.append(r)
        if i in (50, 250, 2000):
            _, mean = ps._posterior()
            wt, mu, m2 = ps.moments[task]
            sd = math.sqrt(m2 / wt)
            snaps[i] = ps._curve(mean, task, 1, grid_u) * sd
    draws = np.array(draws)
    truth = true_p(grid_w, 0.15)
    truth = truth - truth.mean()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    ax = axes[0]
    ep = np.arange(1, n_ep + 1)
    ax.scatter(ep, draws[:, 0], s=9, color=BLUE, alpha=0.35, lw=0)
    ax.axhline(6.0, color=GREEN, lw=2, label="true best w = 6.0")
    ax.axhline(5.0, color=GREY, lw=1.5, ls=(0, (3, 3)), label="prior default w = 5.0")
    ax.set_yscale("log")
    ax.set_yticks([3, 4, 5, 6, 8, 10])
    ax.set_yticklabels(["3", "4", "5", "6", "8", "10"])
    ax.minorticks_off()
    ygrid(ax)
    ax.set_xlabel("episode")
    ax.set_ylabel("CFG scale drawn for the episode")
    ax.set_title("What the sampler tries, episode by episode", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=11.5)
    ax = axes[1]
    ax.plot(grid_w, truth, color=INK, lw=3, label="true effect (known here)")
    for (n, cur), c in zip(snaps.items(), (AQUA, BLUE, VIOLET)):
        ax.plot(grid_w, cur, color=c, lw=2.2, label=f"posterior mean after {n} episodes")
    ax.set_xscale("log")
    ax.set_xticks([3, 4, 5, 6, 8, 10])
    ax.set_xticklabels(["3", "4", "5", "6", "8", "10"])
    ax.minorticks_off()
    ygrid(ax)
    ax.set_xlabel("CFG scale")
    ax.set_ylabel("effect on success rate (centred)")
    ax.set_title("What it believes", loc="left")
    ax.legend(frameon=False, loc="lower center", fontsize=11)
    fig.tight_layout()
    save(fig, "fig_thompson.png")
    first, last = draws[:200], draws[-500:]
    NUM["ts"] = dict(p_first200=float(first[:, 2].mean()), p_last500=float(last[:, 2].mean()),
                     p_default=float(true_p(5.0, 0.3)), p_opt=0.95,
                     w_last500_median=float(np.median(last[:, 0])), tau_last500_median=float(np.median(last[:, 1])),
                     best=ps.best(task))


if __name__ == "__main__":
    which = sys.argv[1:] or [k for k in list(globals()) if k.startswith("fig_")]
    for k in which:
        globals()[k]()
    for k, v in NUM.items():
        print(f"{k}: {v}")
