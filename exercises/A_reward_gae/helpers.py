"""Shared plumbing for Exercise A: repo paths, the reference implementation, data generators and plots.

Nothing here is part of the exercise. You may read it, but you never need to edit it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LEARNRL = Path(__file__).resolve().parents[2]  # ~/code/learnrl
REPO = LEARNRL / "RoboEvalSolution"
RUNS = LEARNRL / "runs"
for _p in (REPO / "src", REPO / "RoboEval", REPO / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from roboeval_solution.data import score_reward as sr  # noqa: E402  the repo's implementation (the reference)

try:  # the challenge's own scorer: pure Python, so it imports without the simulator
    from roboeval.challenge import scoring as official  # noqa: E402
except Exception:  # pragma: no cover
    official = None

import test_score_reward as repo_tests  # noqa: E402  the repo's unit tests for score_reward.py

# ── constants you will use (identical to the official scorer; the repo's tests check that) ──
METRIC13 = sr.METRIC13  # metric order of every 13-vector
MI = sr.MI  # metric name -> index
OUTCOME_SPLIT = sr.OUTCOME_SPLIT  # {"success": 0.7, "tp": 0.3}
WEIGHTS = sr.WEIGHTS  # {"outcome": 0.4, "safety": 0.3, "efficiency": 0.2, "coordination": 0.1}
FAMILIES = sr.FAMILIES  # behaviour families -> their metrics
COUNT_METRICS = sr.COUNT_METRICS  # ("scc", "ecc", "sc")
RELATIVE_FLOOR = sr.RELATIVE_FLOOR  # 0.1
CONTROL_HZ = sr.CONTROL_HZ  # 20
BUDGET_SECONDS = sr.BUDGET_SECONDS
STAGE_COUNT = sr.STAGE_COUNT
TASKS = list(BUDGET_SECONDS)


def human_reference() -> dict[str, dict[str, float]]:
    """{task: {metric: median over successful human demos}}."""
    return sr.human_reference()


def as_vec(m) -> np.ndarray:
    """A metrics dict -> a [13] vector in METRIC13 order (vectors pass through)."""
    return sr._as_vec(m)


def random_metrics(rng, task, scale=(0.5, 3.0), success=None) -> dict:
    """A plausible random episode-metric dict for `task` (the repo tests' generator)."""
    return repo_tests._random_metrics(rng, task, scale, success)


def synthetic_episode(rng, task="LiftPot", T=120, termination="budget", success=False, budget=None, path=0.05):
    """(arrays, ep) for one synthetic but internally consistent episode (the repo tests' generator).

    arrays["m_run"]       [T, 13] running official metrics after each action (METRIC13 order)
    arrays["stage_flags"] [T, 5]  1 once a stage has been reached
    arrays["ev_acc"]      [T, 8]  running accumulators for the four average-type metrics (jerk, coordination)
    arrays["rb_counts"]   [T, 3]  smoothed collision/slip counts (ignored in this exercise)
    ep: task family, termination ("success" | "budget" | "fail" | "unhealthy"), stage_count J, budget_steps.
    path: the per-step path increments are uniform on [0, path] (m or rad).
    """
    return repo_tests.synthetic_episode(rng, task, T, termination, success, budget, path)


def jerk_coord_increments(arrays: dict, ep: dict) -> dict[str, np.ndarray]:
    """Per-step increments of the four average-type metrics (mjj, mcj, bavd, bgvd), whose sums are the averages.

    These are ratios of running sums (total jerk / number of jerk samples), so each step's share is its change in
    the numerator divided by the final denominator. Given, not part of the exercise.
    """
    acc = np.asarray(arrays["ev_acc"], np.float64)
    a0 = np.asarray(ep.get("ev_acc_reset") or np.zeros(8), np.float64)

    def diff(x, x0):
        return x - np.r_[x0, x[:-1]]

    T = len(acc)
    out = {k: np.zeros(T) for k in ("mjj", "mcj", "bavd", "bgvd")}
    n_jerk, n_vel, n_z = acc[-1, 2], acc[-1, 4], acc[-1, 6]
    if n_jerk > 0:
        out["mjj"] = diff(acc[:, 0], a0[0]) / n_jerk
        out["mcj"] = diff(acc[:, 1], a0[1]) / n_jerk
    if n_vel > 0:
        out["bavd"] = diff(acc[:, 3], a0[3]) / n_vel
    if n_z > 0:
        out["bgvd"] = diff(acc[:, 5], a0[5]) / n_z
    return out


# ── primer 4's slippery walk ──
WALK = {"n_states": 9, "slip": 0.2, "cost": 0.01, "start": 5}


def simulate_walk(n_episodes=6000, seed=2, n_states=9, slip=0.2, cost=0.01, start=5, max_len=400):
    """Roll out the 50/50 random policy on the slippery walk. States 1..n_states; 0 and n_states+1 are terminal.

    Each step: pick right (+1) or left (-1) with probability 1/2; the move goes the other way with probability
    `slip`. Reward is -cost per step, plus 1 for leaving on the right. Episodes are padded to `max_len` steps.

    Returns S [n, L+1] states, act [n, L] actions, R [n, L] rewards, alive [n, L] (True while the episode runs).
    """
    rng = np.random.default_rng(seed)
    L = max_len
    S = np.zeros((n_episodes, L + 1), int)
    act = np.zeros((n_episodes, L), int)
    R = np.zeros((n_episodes, L))
    alive = np.zeros((n_episodes, L), bool)
    s = np.full(n_episodes, start)
    S[:, 0] = s
    live = np.ones(n_episodes, bool)
    for k in range(L):
        a = np.where(rng.random(n_episodes) < 0.5, 1, -1)
        d = np.where(rng.random(n_episodes) < 1 - slip, a, -a)
        s2 = np.where(live, s + d, s)
        alive[:, k] = live
        act[:, k] = a
        R[:, k] = np.where(live, -cost + (s2 == n_states + 1), 0.0)
        S[:, k + 1] = s2
        live = live & (s2 >= 1) & (s2 <= n_states)
        s = s2
    assert not live.any(), "raise max_len"
    return S, act, R, alive


# ── recorded episodes (from the L0 run) ──
def find_recorded_episode(task="StackTwoBlocks", success=None):
    """(arrays, meta) of one recorded episode under ~/code/learnrl/runs/*/stores, or None if there is none yet."""
    from roboeval_solution.data.store import StoreReader, list_stores

    for root in sorted(list_stores(sorted(RUNS.glob("*/stores")))):
        r = StoreReader(root)
        for e in r.episodes:
            if e.get("family") != task or not e.get("recording_ok"):
                continue
            if success is not None and bool(e.get("success")) != success:
                continue
            sl = slice(int(e["start"]), int(e["start"]) + int(e["length"]))
            return {k: v[sl] for k, v in r.arrays.items()}, e
    return None


# ── plots ──
def _style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def plot_episode_rewards(r: np.ndarray, incr: np.ndarray, g: np.ndarray, title=""):
    """Top: the per-step reward split into outcome (success, stages) and behaviour parts. Bottom: its running sum."""
    plt = _style()
    t = np.arange(len(r)) / CONTROL_HZ
    outcome = incr[:, [MI["success"], MI["tp"]]] @ g[[MI["success"], MI["tp"]]]
    behaviour = r - outcome
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].bar(t, outcome, width=1 / CONTROL_HZ, color="#2a6fdb", label="outcome part (success, stages)")
    ax[0].plot(t, behaviour, color="#d9622b", lw=1.5, label="behaviour part (time, path, collisions, ...)")
    ax[0].set_ylabel("r_t")
    ax[0].legend(frameon=False)
    ax[0].set_title(title, loc="left")
    ax[1].plot(t, np.cumsum(r), color="#222", lw=2)
    ax[1].set_ylabel("running sum of r")
    ax[1].set_xlabel("seconds")
    fig.tight_layout()
    return fig


def plot_lambda(lams, rmse: dict, bias: dict):
    """rmse / bias: {critic error sd: array over lams}. Left: total error of one estimate; right: its bias part."""
    plt = _style()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for sd, y in rmse.items():
        ax[0].plot(lams, y, marker="o", ms=4, lw=2, label=f"critic error sd {sd:.2f}")
    for sd, y in bias.items():
        ax[1].plot(lams, y, marker="o", ms=4, lw=2)
    for a in ax:
        a.axvline(0.95, color="grey", ls=":", lw=1.5)
        a.set_xlabel("GAE λ")
    ax[0].set_ylabel("RMSE of one estimate")
    ax[1].set_ylabel("RMS bias (does not average out)")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_real_episode(t_s, p_success, r, A, title=""):
    plt = _style()
    fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    ax[0].plot(t_s, p_success, color="#2a6fdb", lw=2)
    ax[0].set_ylabel("P̂(success)")
    ax[0].set_ylim(-0.02, 1.02)
    ax[0].set_title(title, loc="left")
    ax[1].plot(t_s, r, color="#222", lw=1.5)
    ax[1].set_ylabel("shaped r_t")
    ax[2].plot(t_s, A, color="#d9622b", lw=2)
    ax[2].axhline(0, color="grey", lw=1)
    ax[2].set_ylabel("advantage A_t")
    ax[2].set_xlabel("seconds")
    fig.tight_layout()
    return fig
