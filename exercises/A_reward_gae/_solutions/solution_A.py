"""Reference solutions for Exercise A. Try the notebook first; open this only to compare once your checks pass."""
from __future__ import annotations

import numpy as np

from helpers import (BUDGET_SECONDS, CONTROL_HZ, COUNT_METRICS, FAMILIES, MI, OUTCOME_SPLIT, RELATIVE_FLOOR,
                     STAGE_COUNT, WEIGHTS, human_reference, jerk_coord_increments)


# ── Part 1: the score ──
def metric_score(key, v, ref):
    c = max(RELATIVE_FLOOR * ref, 1.0 if key in COUNT_METRICS else 0.0, 1e-9)
    v = np.asarray(v, np.float64)
    return np.where(v <= ref, 1.0, (ref + c) / (v + c))


def task_score(task, m):
    ref = human_reference()[task]
    m = np.asarray(m, np.float64)
    O = OUTCOME_SPLIT["success"] * m[MI["success"]] + OUTCOME_SPLIT["tp"] * m[MI["tp"]]
    B = sum(WEIGHTS[f] / len(ks) * float(metric_score(k, m[MI[k]], ref[k])) for f, ks in FAMILIES.items() for k in ks)
    return float(WEIGHTS["outcome"] * O + O * B)


# ── Part 2: its gradient ──
def score_grad(task, mbar, outcome_override=1.0):
    ref = human_reference()[task]
    m = np.asarray(mbar, np.float64)
    O = OUTCOME_SPLIT["success"] * m[MI["success"]] + OUTCOME_SPLIT["tp"] * m[MI["tp"]]
    O_b = O if outcome_override is None else outcome_override
    g = np.zeros(13)
    B = 0.0
    for f, ks in FAMILIES.items():
        w = WEIGHTS[f] / len(ks)
        for k in ks:
            r, v = ref[k], m[MI[k]]
            c = max(RELATIVE_FLOOR * r, 1.0 if k in COUNT_METRICS else 0.0, 1e-9)
            B += w * float(metric_score(k, v, r))
            g[MI[k]] = 0.0 if v <= r else -O_b * w * (r + c) / (v + c) ** 2
    g[MI["success"]] = OUTCOME_SPLIT["success"] * (WEIGHTS["outcome"] + B)
    g[MI["tp"]] = OUTCOME_SPLIT["tp"] * (WEIGHTS["outcome"] + B)
    return g


# ── Part 3: per-step increments and rewards ──
def step_increments(arrays, ep):
    m_run = np.asarray(arrays["m_run"], np.float64)
    T = len(m_run)
    task = ep["family"]
    J = int(ep.get("stage_count") or STAGE_COUNT[task])

    def diff(x):
        return x - np.r_[0.0, x[:-1]] if x.ndim == 1 else x - np.vstack([np.zeros((1,) + x.shape[1:]), x[:-1]])

    incr = np.zeros((T, 13))
    incr[:, MI["success"]] = m_run[:, MI["success"]]
    flags = np.asarray(arrays["stage_flags"], np.float64)[:, :J]
    incr[:, MI["tp"]] = diff(flags).sum(1) / J
    for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc"):
        incr[:, MI[k]] = diff(m_run[:, MI[k]])
    incr[:, MI["ct"]] = 1.0 / CONTROL_HZ
    for k, v in jerk_coord_increments(arrays, ep).items():
        incr[:, MI[k]] = v
    budget = int(ep.get("budget_steps") or round(BUDGET_SECONDS[task] * CONTROL_HZ))
    if ep.get("termination") in ("fail", "unhealthy") and T < budget:
        R = budget - T
        incr[-1, MI["ct"]] += R / CONTROL_HZ
        for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc"):
            incr[-1, MI[k]] += R * incr[:, MI[k]].sum() / T
    return incr


def step_rewards(incr, g):
    return np.asarray(incr, np.float64) @ np.asarray(g, np.float64)


# ── Part 4: does the linearisation hold? ──
def loo_influence(task, M):
    M = np.asarray(M, np.float64)
    S_all = task_score(task, M.mean(0))
    n = len(M)
    return np.array([S_all - task_score(task, (M.sum(0) - M[i]) / (n - 1)) for i in range(n)])


# ── Part 5: returns and GAE ──
def returns_to_go(r):
    return np.cumsum(np.asarray(r, np.float64)[::-1])[::-1].copy()


def gae(r, V, lam=0.95):
    r, V = np.asarray(r, np.float64), np.asarray(V, np.float64)
    delta = r + np.r_[V[1:], 0.0] - V
    A = np.empty(len(r))
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = delta[t] + lam * acc
        A[t] = acc
    return A


# ── Part 6: the slippery walk ──
def walk_values(n_states=9, slip=0.2, cost=0.01):
    N = n_states
    A = np.eye(N)
    b = np.full(N, -cost)
    for s in range(1, N + 1):
        for s2 in (s - 1, s + 1):  # the 50/50 policy moves each way w.p. 1/2 whatever the slip
            if 1 <= s2 <= N:
                A[s - 1, s2 - 1] -= 0.5
            elif s2 == N + 1:
                b[s - 1] += 0.5
    V = np.zeros(N + 2)
    V[1:N + 1] = np.linalg.solve(A, b)
    return V


def true_advantage(V, slip=0.2, cost=0.01):
    N = len(V) - 2
    Adv = np.zeros((N + 2, 2))
    for s in range(1, N + 1):
        for j, a in enumerate((-1, 1)):
            q = -cost
            for d, p in ((a, 1 - slip), (-a, slip)):
                s2 = s + d
                q += p * (1.0 if s2 == N + 1 else V[s2])
            Adv[s, j] = q - V[s]
    return Adv


def gae_batch(R, V_s, V_next, alive, lam):
    delta = np.where(alive, R + V_next - V_s, 0.0)
    A = np.zeros_like(delta)
    acc = np.zeros(len(R))
    for k in range(R.shape[1] - 1, -1, -1):
        acc = delta[:, k] + lam * acc
        A[:, k] = acc
    return np.where(alive, A, 0.0)


# ── Part 7: RoboEval's additions ──
def completion_rewards(C, success, weight=0.3):
    phi = weight * np.nan_to_num(np.asarray(C, np.float64))
    return np.r_[phi[1:], weight * float(bool(success))] - phi


def alpha_cv(G, V, ep_id):
    G, V = np.asarray(G, np.float64), np.asarray(V, np.float64)
    _, inv, counts = np.unique(ep_id, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    mg, mv = np.sum(w * G) / w.sum(), np.sum(w * V) / w.sum()
    cov = np.sum(w * (G - mg) * (V - mv)) / w.sum()
    var = np.sum(w * (V - mv) ** 2) / w.sum()
    return float(np.clip(cov / var, 0.0, 1.0))


def normalise_advantages(A, shift=0.2, clip=2.0):
    A = np.asarray(A, np.float64)
    return np.clip((A - A.mean()) / A.std() - shift, -clip, clip)


def good_token_prob(A_norm, p_at_zero=0.5, p_at_max=0.1, a_max=2.0):
    A_norm = np.asarray(A_norm, np.float64)
    t = np.clip(A_norm / a_max, 0.0, 1.0)
    p_neutral = np.where(A_norm < 0, 1.0, (1 - t) * p_at_zero + t * p_at_max)
    return 1.0 - p_neutral
