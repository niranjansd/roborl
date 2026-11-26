"""Checks for Exercise A. Each check_* function runs your code against the repo's implementation (score_reward.py),
the challenge's official scorer, Monte Carlo estimates, or known properties, and prints one line per sub-check:

    ✓ passed      ✗ failed (with the numbers)      · not implemented yet

Checks never raise, so the notebook keeps running. `summary()` prints the tally.
(This file contains reference computations. Reading it before you finish is like reading the answer key.)
"""
from __future__ import annotations

import contextlib
import traceback

import numpy as np

import helpers as H
from helpers import MI, METRIC13, TASKS, official, sr

RESULTS: dict[str, dict[str, str]] = {}


def _run(part: str, name: str, fn) -> bool:
    res = RESULTS.setdefault(part, {})
    try:
        msg = fn()
        print(f"  ✓ {name}" + (f": {msg}" if msg else ""))
        res[name] = "pass"
        return True
    except NotImplementedError:
        print(f"  · {name}: not implemented yet")
        res[name] = "todo"
    except AssertionError as e:
        print(f"  ✗ {name}: {e}")
        res[name] = "fail"
    except Exception as e:  # a crash in your code: show where
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"  ✗ {name}: {type(e).__name__}: {e}  (at {tb.filename.split('/')[-1]}:{tb.lineno})")
        res[name] = "fail"
    return False


def _header(part):
    RESULTS[part] = {}
    print(part)


def _official_score(task, m):
    if official is not None:
        return official.task_scores(task, {**{k: float(m[MI[k]]) for k in METRIC13}, "tl": 0.0})["score"]
    return sr.task_score_and_grad(task, m, None)[0]


# ── Part 1 ──
def check_part1(metric_score, task_score):
    _header("Part 1 · score")
    ref_all = H.human_reference()

    def ms():
        worst = 0.0
        for task in TASKS:
            ref = ref_all[task]
            for k in sr.BEHAVIOUR:
                for v in (0.0, 0.5 * ref[k], ref[k], 1.5 * ref[k] + 0.3, 3 * ref[k] + 2.0):
                    want = official.metric_score(k, v, ref[k]) if official else float(sr._phi(k, v, ref[k]))
                    got = float(np.asarray(metric_score(k, v, ref[k])))
                    worst = max(worst, abs(got - want))
                    assert abs(got - want) < 1e-12, f"{task}/{k} at v={v:.4g} (ref {ref[k]:.4g}): got {got:.6f}, want {want:.6f}"
        return f"matches the official metric_score on {len(TASKS) * 50} cases (max error {worst:.1e})"

    def ts():
        rng = np.random.default_rng(0)
        worst = 0.0
        for i in range(200):
            task = TASKS[i % len(TASKS)]
            m = H.as_vec(H.random_metrics(rng, task))
            got, want = float(task_score(task, m)), _official_score(task, m)
            worst = max(worst, abs(got - want))
            assert abs(got - want) < 1e-10, f"{task}: got {got:.6f}, official {want:.6f}"
        return f"matches the official task score on 200 random episodes (max error {worst:.1e})"

    def anchors():
        task = "StackTwoBlocks"
        ref = ref_all[task]
        human = np.array([1.0, 1.0] + [ref[k] for k in METRIC13[2:]])
        nothing = human.copy()
        nothing[:2] = 0.0
        s1, s0 = float(task_score(task, human)), float(task_score(task, nothing))
        assert abs(s1 - 1.0) < 1e-12, f"human-level success should score 1.0, got {s1:.4f}"
        assert abs(s0) < 1e-12, f"no success and no progress should score 0, got {s0:.4f}"
        return "human-level success scores 1.0; doing nothing scores 0"

    for name, fn in (("metric_score", ms), ("task_score", ts), ("anchors", anchors)):
        _run("Part 1 · score", name, fn)


# ── Part 2 ──
def _away_from_kinks(rng, task):
    ref = H.human_reference()[task]
    while True:
        m = H.random_metrics(rng, task)
        if all(abs(m[k] - ref[k]) >= 0.02 * max(ref[k], 1e-3) for k in sr.BEHAVIOUR):
            return H.as_vec(m)


def check_part2(score_grad, task_score):
    part = "Part 2 · gradient"
    _header(part)

    def fd():
        rng = np.random.default_rng(1)
        worst = 0.0
        for i in range(40):
            task = TASKS[i % len(TASKS)]
            m = _away_from_kinks(rng, task)
            g = np.asarray(score_grad(task, m, outcome_override=None), np.float64)
            assert g.shape == (13,), f"shape {g.shape}, want (13,)"
            for j in range(13):
                h = 1e-6 * max(abs(m[j]), 1e-3)
                mp, mm = m.copy(), m.copy()
                mp[j] += h
                mm[j] -= h
                f = (_official_score(task, mp) - _official_score(task, mm)) / (2 * h)
                err = abs(f - g[j]) / max(abs(f), 1e-6)
                worst = max(worst, err if abs(f) > 1e-6 else 0.0)
                assert abs(f - g[j]) <= 1e-4 * max(abs(f), 1e-6) + 1e-9, \
                    f"{task}/{METRIC13[j]}: yours {g[j]:.6g}, finite difference {f:.6g}"
        return f"outcome_override=None matches finite differences of the official score (40 episodes, max rel. error {worst:.1e})"

    def repo():
        rng = np.random.default_rng(2)
        for i in range(80):
            task = TASKS[i % len(TASKS)]
            m = H.as_vec(H.random_metrics(rng, task))
            for oo in (1.0, None):
                got = np.asarray(score_grad(task, m, outcome_override=oo))
                want = sr.task_score_and_grad(task, m, oo)[1]
                bad = np.flatnonzero(~np.isclose(got, want, rtol=1e-10, atol=1e-14))
                assert not len(bad), (f"{task}, outcome_override={oo}: {METRIC13[bad[0]]} yours {got[bad[0]]:.6g}, "
                                      f"repo {want[bad[0]]:.6g}")
        return "matches the repo's task_score_and_grad, with outcome_override 1.0 and None (80 episodes)"

    def kink():
        task = "LiftPot"
        ref = H.human_reference()[task]
        m = np.array([1.0, 1.0] + [0.5 * ref[k] for k in METRIC13[2:]])
        g = np.asarray(score_grad(task, m))
        assert np.all(g[2:] == 0), "every behaviour metric is better than the human median here, so its gradient must be 0"
        return "zero behaviour gradient below the human reference"

    for name, fn in (("finite differences", fd), ("repo", repo), ("saturation", kink)):
        _run(part, name, fn)


# ── Part 3 ──
def _no_rb(arrays):
    return {k: v for k, v in arrays.items() if k != "rb_counts"}


def check_part3(step_increments, step_rewards):
    part = "Part 3 · per-step reward"
    _header(part)
    cases = [("LiftPot", 120, "budget", False), ("StackTwoBlocks", 90, "success", True),
             ("PackBox", 100, "fail", False), ("RotateValve", 60, "unhealthy", False), ("CubeHandover", 400, "budget", False)]

    def vs_repo():
        for i, (task, T, term, succ) in enumerate(cases):
            arrays, ep = H.synthetic_episode(np.random.default_rng(10 + i), task, T, term, succ)
            arrays = _no_rb(arrays)
            got = np.asarray(step_increments(arrays, ep))
            want = sr.step_increments(arrays, ep)
            assert got.shape == want.shape, f"shape {got.shape}, want {want.shape}"
            bad = np.argwhere(~np.isclose(got, want, rtol=1e-9, atol=1e-12))
            if len(bad):
                t, j = bad[0]
                raise AssertionError(f"{task} ({term}): Δ{METRIC13[j]} at step {t} is {got[t, j]:.6g}, repo {want[t, j]:.6g}"
                                     f" ({len(bad)} entries differ)")
        return "Δm_t matches the repo on 5 episodes (success, budget, fail, unhealthy)"

    def sums():
        arrays, ep = H.synthetic_episode(np.random.default_rng(4), "LiftPot", 90)
        arrays = _no_rb(arrays)
        tot = np.asarray(step_increments(arrays, ep)).sum(0)
        for k in ("cpl", "jpl", "opl", "scc", "ecc", "sc", "tp"):
            assert np.isclose(tot[MI[k]], arrays["m_run"][-1, MI[k]], atol=1e-5), \
                f"Σ_t Δ{k} = {tot[MI[k]]:.5g} but the episode's final {k} is {arrays['m_run'][-1, MI[k]]:.5g}"
        assert np.isclose(tot[MI["ct"]], 90 / 20), f"Σ_t Δct = {tot[MI['ct']]:.4g}, want 4.5 s"
        return "column sums equal the episode's final metrics"

    def fine():
        arrays, ep = H.synthetic_episode(np.random.default_rng(2), "LiftPot", 100, "fail")
        arrays = _no_rb(arrays)
        plain = np.asarray(step_increments(arrays, {**ep, "termination": "budget"}))
        fined = np.asarray(step_increments(arrays, ep))
        R = ep["budget_steps"] - 100
        d = fined.sum(0) - plain.sum(0)
        assert np.isclose(d[MI["ct"]], R / 20), f"fail fine adds {d[MI['ct']]:.4g} s, want {R / 20:.4g} s"
        assert np.isclose(d[MI["cpl"]], R * plain[:, MI["cpl"]].sum() / 100), "fail fine on cpl is wrong"
        assert np.array_equal(fined[:-1], plain[:-1]), "the fine belongs on the last step only"
        return f"a failure 100 steps into a {ep['budget_steps']}-step budget is charged {R} more steps at the same pace"

    def rewards():
        rng = np.random.default_rng(5)
        incr, g = rng.normal(size=(50, 13)), rng.normal(size=13)
        got = np.asarray(step_rewards(incr, g))
        assert got.shape == (50,) and np.allclose(got, incr @ g), "r_t should be g · Δm_t"
        return "r_t = g · Δm_t"

    for name, fn in (("increments vs repo", vs_repo), ("sums", sums), ("fail fine", fine), ("rewards", rewards)):
        _run(part, name, fn)


# ── Part 4 ──
def check_part4(loo_influence, score_grad):
    part = "Part 4 · linearisation"
    _header(part)

    def exact():
        rng = np.random.default_rng(8)
        task = "PackBox"
        M = np.stack([H.as_vec(H.random_metrics(rng, task, (0.8, 2.0), success=rng.random() < 0.6)) for _ in range(30)])
        got = np.asarray(loo_influence(task, M))
        mbar = M.mean(0)
        S = sr.task_score_and_grad(task, mbar, None)[0]
        want = np.array([S - sr.task_score_and_grad(task, np.delete(M, i, 0).mean(0), None)[0] for i in range(30)])
        assert got.shape == (30,), f"shape {got.shape}, want (30,)"
        assert np.allclose(got, want, atol=1e-12), f"first episode: yours {got[0]:.6g}, exact {want[0]:.6g}"
        return "leave-one-out influence matches"

    def corr():
        rng = np.random.default_rng(8)
        out = []
        for task in TASKS:
            M = np.stack([H.as_vec(H.random_metrics(rng, task, (0.8, 2.0), success=rng.random() < 0.6)) for _ in range(50)])
            dS = np.asarray(loo_influence(task, M))
            R = M @ np.asarray(score_grad(task, M.mean(0), outcome_override=None))
            c = np.corrcoef(dS, R)[0, 1]
            out.append(c)
            assert c > 0.99, f"{task}: correlation {c:.4f} between exact influence and g·m_i"
        return f"exact influence vs g·m_i: correlation ≥ {min(out):.5f} on all 8 tasks"

    for name, fn in (("exact influence", exact), ("linear ≈ exact", corr)):
        _run(part, name, fn)


# ── Part 5 ──
@contextlib.contextmanager
def patched(**fns):
    """Temporarily replace functions in the repo's score_reward module (so the repo's own tests run on yours)."""
    old = {k: getattr(sr, k) for k in fns}
    try:
        for k, f in fns.items():
            setattr(sr, k, f)
        yield
    finally:
        for k, f in old.items():
            setattr(sr, k, f)


def check_part5(returns_to_go, gae):
    part = "Part 5 · returns and GAE"
    _header(part)
    rng = np.random.default_rng(6)
    r, V = rng.normal(size=50), rng.normal(size=50)

    def rtg():
        got = np.asarray(returns_to_go(r))
        assert np.allclose(got, sr.returns_to_go(r)), f"G_0: yours {got[0]:.4f}, repo {sr.returns_to_go(r)[0]:.4f}"
        return "G_t matches"

    def vs_repo():
        for lam in (0.0, 0.5, 0.9, 0.95, 1.0):
            got, want = np.asarray(gae(r, V, lam)), sr.gae(r, V, lam)
            assert np.allclose(got, want, atol=1e-12), f"λ={lam}: A_0 yours {got[0]:.5f}, repo {want[0]:.5f}"
        return "matches the repo's gae at λ = 0, 0.5, 0.9, 0.95, 1"

    def limits():
        G = sr.returns_to_go(r)
        assert np.allclose(gae(r, V, 1.0), G - V), "λ = 1 should give G_t − V_t (Monte Carlo)"
        delta = r + np.r_[V[1:], 0.0] - V
        assert np.allclose(gae(r, V, 0.0), delta), "λ = 0 should give δ_t (one-step TD)"
        return "λ = 1 is Monte Carlo, λ = 0 is one-step TD"

    def repo_test():
        with patched(gae=gae, returns_to_go=returns_to_go):
            H.repo_tests.test_gae()
        return "the repo's own test_gae passes on your functions"

    for name, fn in (("returns_to_go", rtg), ("gae vs repo", vs_repo), ("limits", limits), ("repo test", repo_test)):
        _run(part, name, fn)


# ── Part 6 ──
def _ref_walk(n=9, slip=0.2, cost=0.01):
    A = np.eye(n)
    b = np.full(n, -cost)
    for s in range(1, n + 1):
        for s2 in (s - 1, s + 1):
            if 1 <= s2 <= n:
                A[s - 1, s2 - 1] -= 0.5
            elif s2 == n + 1:
                b[s - 1] += 0.5
    V = np.zeros(n + 2)
    V[1:n + 1] = np.linalg.solve(A, b)
    return V


def check_part6(walk_values, true_advantage, gae_batch, gae):
    part = "Part 6 · the walk"
    _header(part)

    def values_mc():
        V = np.asarray(walk_values(9, 0.2, 0.01))
        assert V.shape == (11,), f"shape {V.shape}, want (11,): states 0..10 with V = 0 at the two terminals"
        assert V[0] == 0 and V[10] == 0, "terminal states must have V = 0"
        rows = []
        for s in (1, 5, 9):
            _, _, R, _ = H.simulate_walk(20000, seed=100 + s, start=s)
            G = R.sum(1)
            se = G.std() / np.sqrt(len(G))
            rows.append(f"V({s}) {V[s]:+.3f} vs MC {G.mean():+.3f}")
            assert abs(V[s] - G.mean()) < 4 * se, f"V({s}) = {V[s]:.4f}, Monte Carlo {G.mean():.4f} ± {se:.4f}"
        return "; ".join(rows)

    def adv():
        V = _ref_walk()
        A = np.asarray(true_advantage(V, 0.2, 0.01))
        assert A.shape == (11, 2), f"shape {A.shape}, want (11, 2): [state, (left, right)]"
        assert np.allclose(A[1:10].mean(1), 0, atol=1e-12), "under the 50/50 policy, E_a[A(s, a)] must be 0"
        assert np.all(A[1:10, 1] > 0), "moving right should always have positive advantage"
        ref = np.zeros((11, 2))
        for s in range(1, 10):
            for j, a in enumerate((-1, 1)):
                q = -0.01 + sum(p * (1.0 if s + d == 10 else V[s + d]) for d, p in ((a, 0.8), (-a, 0.2)))
                ref[s, j] = q - V[s]
        assert np.allclose(A, ref, atol=1e-12), f"A(5, right): yours {A[5, 1]:.5f}, want {ref[5, 1]:.5f}"
        return f"E_a[A] = 0; A(5, right) = {A[5, 1]:+.4f}"

    def batch():
        S, act, R, alive = H.simulate_walk(60, seed=7)
        V = _ref_walk() + np.r_[0, np.random.default_rng(1).normal(0, 0.1, 9), 0]
        Vs, Vn = V[S[:, :-1]], V[S[:, 1:]]
        got = np.asarray(gae_batch(R, Vs, Vn, alive, 0.9))
        assert got.shape == R.shape, f"shape {got.shape}, want {R.shape}"
        for i in range(60):
            T = alive[i].sum()
            want = np.asarray(gae(R[i, :T], V[S[i, :T]], 0.9))
            assert np.allclose(got[i, :T], want, atol=1e-10), f"episode {i}: differs from your scalar gae"
            assert np.all(got[i, T:] == 0), "steps after the episode ends must be 0"
        return "matches your scalar gae on 60 episodes"

    for name, fn in (("values vs Monte Carlo", values_mc), ("true advantage", adv), ("gae_batch", batch)):
        _run(part, name, fn)


def check_lambda_sweep(lams, rmse, bias):
    part = "Part 6 · λ sweep"
    _header(part)
    lams = np.asarray(lams)

    def perfect():
        r0, r1 = rmse[0.0][np.argmin(np.abs(lams - 0))], rmse[0.0][np.argmin(np.abs(lams - 1))]
        assert 0.07 < r0 < 0.10, f"perfect critic, λ = 0: RMSE {r0:.3f}, primer 4 found 0.086"
        assert 0.42 < r1 < 0.56, f"perfect critic, λ = 1: RMSE {r1:.3f}, primer 4 found 0.49"
        return f"RMSE {r0:.3f} at λ = 0, {r1:.3f} at λ = 1 (primer 4: 0.086, 0.49)"

    def bias_min():
        out = []
        for sd in (0.1, 0.25):
            lb = float(lams[int(np.argmin(bias[sd]))])
            out.append(f"λ = {lb:.2f} for critic sd {sd}")
            assert 0.7 <= lb <= 0.95, f"critic sd {sd}: bias is lowest at λ = {lb:.2f}, expected 0.7–0.95"
        return "bias is lowest at " + " and ".join(out) + " (primer 4: 0.85–0.9)"

    for name, fn in (("perfect critic", perfect), ("bias minimum", bias_min)):
        _run(part, name, fn)


# ── Part 7 ──
def check_part7(completion_rewards, alpha_cv, normalise_advantages, good_token_prob):
    part = "Part 7 · RoboEval's additions"
    _header(part)
    rng = np.random.default_rng(9)

    def shaping():
        C = np.clip(np.cumsum(rng.normal(0.01, 0.05, 80)), 0, 1)
        C[10] = np.nan
        for succ in (True, False):
            got, want = np.asarray(completion_rewards(C, succ, 0.3)), sr.completion_rewards(C, succ, 0.3)
            assert np.allclose(got, want), f"success={succ}: differs from the repo at step {np.argmax(~np.isclose(got, want))}"
            tele = 0.3 * float(succ) - 0.3 * C[0]
            assert np.isclose(got.sum(), tele), f"Σ F_t = {got.sum():.4f}, should telescope to {tele:.4f}"
        return "matches the repo; Σ_t F_t telescopes to 0.3·[success] − Φ_0"

    def alpha():
        n_eps, T = 200, 30
        ep_id = np.repeat(np.arange(n_eps), T)
        V = np.repeat(rng.normal(0, 1.0, n_eps), T) + rng.normal(0, 0.3, n_eps * T)
        G = V + rng.normal(0, 0.5, n_eps * T)
        Vo = V + rng.normal(0, 0.8, n_eps * T)
        got = float(alpha_cv(G, Vo, ep_id))
        want = sr.fit_alpha(G, Vo, 0 * Vo, ep_id, prior={"alpha": 0.5}, prior_episodes=0, n_boot=0)["alpha"]
        assert abs(got - want) < 1e-9, f"α: yours {got:.4f}, repo (no prior) {want:.4f}"
        ok = float(alpha_cv(G, V, ep_id))
        assert abs(ok - 1) < 0.1, f"a calibrated critic should get α ≈ 1, got {ok:.3f}"
        assert alpha_cv(G, -V, ep_id) == 0.0, "an anti-correlated critic must be clipped to α = 0"
        return f"α = {got:.3f} for a noisy critic (repo {want:.3f}), {ok:.3f} for a calibrated one, 0 for an anti-correlated one"

    def norm():
        A = rng.normal(0.3, 2.0, 5000)
        got = np.asarray(normalise_advantages(A))
        want = np.clip((A - A.mean()) / A.std() - 0.2, -2, 2)
        assert np.allclose(got, want), "normalise per task, subtract 0.2, clip to ±2"
        return f"{(got > 0).mean():.0%} of frames end up positive"

    def token():
        A = np.array([-1.0, -1e-9, 0.0, 1.0, 2.0, 3.0])
        got = np.asarray(good_token_prob(A))
        want = np.array([0.0, 0.0, 0.5, 0.7, 0.9, 0.9])
        assert np.allclose(got, want), f"P(good token) at A = {list(A)}: yours {np.round(got, 3).tolist()}, want {want.tolist()}"
        return "0 below zero, 0.5 at zero, rising to 0.9 at A ≥ 2"

    for name, fn in (("completion shaping", shaping), ("α", alpha), ("normalise", norm), ("token", token)):
        _run(part, name, fn)


# ── Part 8 ──
def check_part8(mine: dict, repo: dict):
    part = "Part 8 · a real episode"
    _header(part)
    for k in ("r", "G", "A"):
        def f(k=k):
            assert np.allclose(mine[k], repo[k], atol=1e-8), f"{k} differs from the repo pipeline (max |Δ| {np.abs(mine[k] - repo[k]).max():.3g})"
            return ""
        _run(part, f"{k} matches the repo pipeline", f)


# ── final ──
def run_repo_tests(task_score, score_grad, returns_to_go, gae, completion_rewards):
    part = "Final · the repo's own tests on your code"
    _header(part)

    def tsg(task, m, outcome_override=1.0):  # the repo's signature; its tests pass metric dicts
        m = H.as_vec(m)
        return task_score(task, m), np.asarray(score_grad(task, m, outcome_override))

    for name in ("test_score_grad", "test_linearisation", "test_gae"):
        def f(name=name):
            with patched(task_score_and_grad=tsg, returns_to_go=returns_to_go, gae=gae,
                         completion_rewards=completion_rewards):
                getattr(H.repo_tests, name)()
            return ""
        _run(part, name, f)


def summary():
    total = sum(len(v) for v in RESULTS.values())
    passed = sum(x == "pass" for v in RESULTS.values() for x in v.values())
    todo = sum(x == "todo" for v in RESULTS.values() for x in v.values())
    for part, res in RESULTS.items():
        n = sum(x == "pass" for x in res.values())
        print(f"{'✓' if n == len(res) else '·'} {part}: {n}/{len(res)}")
    print(f"\n{passed}/{total} checks pass, {todo} not implemented yet.")
    if passed == total and total > 0:
        print("ALL CHECKS PASS")
    return passed, total
