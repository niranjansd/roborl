"""Builds exercise_A.ipynb. Cells tagged "todo" are the ones you fill in; verify.py swaps them for the solutions.

    ../.venv/bin/python build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s, todo=None):
    c = nbf.v4.new_code_cell(s.strip())
    if todo:
        c.metadata["tags"] = ["todo"]
        c.metadata["solution_names"] = todo
    cells.append(c)


def answer(q, a):
    md(f"**Think.** {q}\n\n<details><summary>Answer</summary>\n\n{a}\n\n</details>")


# ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
md(r"""
# Exercise A · From score to reward to advantage

You will rebuild, from scratch, the chain that turns RoboEval's leaderboard score into a per-frame training label:

**episode metrics m → score S(m̄) → gradient g → per-step reward r_t → return G_t → baseline V̂ → GAE advantage A_t → normalised label → P(good token)**

This is the whole "RL" part of the winning solution's data pipeline. Everything after it, i.e. training the policy, is supervised learning with a conditioning token and a loss weight.

**How it works.** Each part explains one idea, starting from something you know from supervised learning. You then fill in one to three functions in a cell marked `TODO`, and run the check cell below it. Checks compare your code with the repo's implementation (`score_reward.py`), with the challenge's official scorer, with Monte Carlo estimates, or with known properties:

- `✓` passed · `✗` failed, with the numbers · `·` not implemented yet

**Reading.** Primer 3 (score → reward) and primer 4 (values and advantages). Sutton & Barto ch. 6 and 12.1–12.5. Schulman et al. 2016, "High-dimensional continuous control using generalized advantage estimation".

**Time.** About 4–6 hours. Parts 1–5 are the core; 6 is the λ experiment; 7–8 are RoboEval-specific.

**Solutions** are in `_solutions/solution_A.py`. Open them only to compare once your checks pass.
""")
code(r"""
import numpy as np
import matplotlib.pyplot as plt
from helpers import *   # constants (METRIC13, MI, WEIGHTS, ...), human_reference(), data generators, plots
import checks
np.set_printoptions(precision=4, suppress=True)
print("repo:", REPO)
print("official scorer available:", official is not None)
""")

# ── Part 1 ──
md(r"""
## Part 1 · The score is a fixed function of averages

**You already know:** corpus-level metrics such as F1 or BLEU. They are computed from aggregate counts over the whole test set, not by averaging a per-example score.

RoboEval's score is the same kind of object. For each task, the evaluator averages 13 metrics over the episodes into m̄ and then applies a fixed nonlinear function S. The suite score is the mean of the 8 task scores.

| metric | meaning | unit |
|---|---|---|
| `success` | the task was completed | 0/1 |
| `tp` | task progress: fraction of the task's stages reached | 0–1 |
| `cpl`, `jpl`, `opl` | Cartesian, joint and orientation path length of the hands | m, rad, rad |
| `ct` | completion time | s |
| `scc`, `ecc`, `sc` | self-collision, environment-collision and slip counts | count |
| `mjj`, `mcj` | mean joint jerk and mean Cartesian jerk | – |
| `bavd`, `bgvd` | bimanual arm-velocity difference and gripper height difference | – |

The formula, with r_k the median human value of metric k for this task (`human_reference()[task][k]`):

- **Outcome:** O = 0.7·success + 0.3·tp
- **Each behaviour metric** scores φ_k(v) = 1 if v ≤ r_k, else (r_k + c_k) / (v + c_k), where c_k = max(0.1·r_k, 1 if k is a count, 1e-9). So φ is 1 at human level or better and about 0.5 at twice the human value.
- **Behaviour:** B = 0.3·mean(φ over safety) + 0.2·mean(φ over efficiency) + 0.1·mean(φ over coordination). The families are in `FAMILIES`.
- **Task score:** S = 0.4·O + O·B

Vectors are in `METRIC13` order, and `MI[k]` gives the index of metric k.
""")
code(r"""
def metric_score(key, v, ref):
    # φ_k(v) for metric `key` with human reference `ref`. Should also work when v is an array.
    raise NotImplementedError


def task_score(task, m):
    # S for one task from a [13] metric vector m (METRIC13 order). Use human_reference()[task].
    raise NotImplementedError
""", todo=["metric_score", "task_score"])
code("checks.check_part1(metric_score, task_score)")
answer("Why (r + c)/(v + c) and not simply r/v?",
       "Many human references are 0, for example collision counts: humans rarely collide. r/v would be 0 for any "
       "collision at all. The floor c (one event for counts, 10% of the reference otherwise) keeps the score finite and "
       "makes one collision cost a bounded amount: with r = 0 and c = 1, one collision gives φ = 0.5.")
answer("S multiplies behaviour by outcome (O·B) instead of adding them. What does that do to a policy that never succeeds?",
       "With O = 0 its behaviour counts for nothing, so it cannot score well by being smooth and short. Behaviour is "
       "rewarded only in proportion to outcome.")

# ── Part 2 ──
md(r"""
## Part 2 · The gradient says what each metric is worth

**You already know:** first-order Taylor expansions, and the delta method.

Let m̄ be the average metric vector over N episodes. Adding one more episode with metrics m_i moves the average by (m_i − m̄)/N, so to first order it changes the score by

ΔS ≈ g · (m_i − m̄) / N, with g = ∇S(m̄).

Up to a constant and a 1/N that are the same for every episode, **the episode's contribution to the score is R_i = g · m_i**. That linear function is what RL will maximise.

Differentiating S = 0.4·O + O·B:

- ∂S/∂success = 0.7·(0.4 + B) and ∂S/∂tp = 0.3·(0.4 + B)
- ∂S/∂m_k = O · w_k · φ_k'(m_k) for a behaviour metric, where w_k is its family weight divided by the family size, and φ_k'(v) = 0 for v ≤ r_k, else −(r_k + c_k)/(v + c_k)².

**One subtlety.** Early in training O is small, so the behaviour gradient O·w_k·φ' almost vanishes and the policy gets no signal about smoothness or speed. The repo therefore evaluates the behaviour entries with O := 1 (`outcome_override=1.0`, the default). `outcome_override=None` means the true O, which is the exact gradient.
""")
code(r"""
def score_grad(task, mbar, outcome_override=1.0):
    # ∇S at mbar, a [13] vector in METRIC13 order. Behaviour entries use O := outcome_override (None = the true O).
    raise NotImplementedError
""", todo=["score_grad"])
code("checks.check_part2(score_grad, task_score)")
md("What one unit of each metric is worth, for stack blocks at an average episode 30% worse than the human median with 90% success:")
code(r"""
try:
    ref = human_reference()["StackTwoBlocks"]
    mbar = np.array([0.9, 0.95] + [1.3 * ref[k] + (0.3 if k in COUNT_METRICS else 0) for k in METRIC13[2:]])
    g = score_grad("StackTwoBlocks", mbar)
    for k in METRIC13:
        print(f"{k:8s} {g[MI[k]]:+.4f}  per unit   (human median {ref[k]:.3g})")
except NotImplementedError:
    print("implement score_grad first")
""")
answer("Why evaluate the gradient at the current average episode m̄, rather than at a perfect episode?",
       "At a perfect episode every behaviour metric is at or below its human reference, on the flat part of φ, so the "
       "behaviour gradient there is exactly zero: no signal. The expansion has to be accurate where the policy is now. "
       "The repo re-estimates m̄ (a bootstrap over recent successful episodes, smoothed by an EMA) as the policy improves.")

# ── Part 3 ──
md(r"""
## Part 3 · Spread the episode's reward over its steps

**You already know:** a linear function of a sum is a sum of linear functions.

Most metrics are sums over steps: path length is the sum of per-step distances, and time is the sum of 1/20 s steps. Write m = Σ_t Δm_t. Then

R = g · m = Σ_t g · Δm_t, so **r_t = g · Δm_t**

is a per-step reward whose sum is exactly the episode's (linearised) score. This is how the repo turns one number per episode into one number per frame.

The recorded episode gives running metrics `m_run[t]`, the value after action t, in a [T, 13] array. Build Δm_t channel by channel:

| channel | Δm_t |
|---|---|
| `success` | `m_run[t, success]` (it is 1 only on the step that succeeds) |
| `tp` | (Σ_j flags[t, j] − flags[t−1, j]) / J over the first J stage columns of `arrays["stage_flags"]`, with flags[−1] = 0 and J = `ep["stage_count"]` |
| `cpl`, `jpl`, `opl`, `scc`, `ecc`, `sc` | `m_run[t] − m_run[t−1]`, with m_run[−1] = 0 |
| `ct` | 1/20 every step |
| `mjj`, `mcj`, `bavd`, `bgvd` | these are averages, not sums. They are given: `jerk_coord_increments(arrays, ep)` returns a dict of [T] arrays. |

**The fail fine.** An episode that ends early with `ep["termination"]` in ("fail", "unhealthy"), after T < `ep["budget_steps"]` steps, is charged as if it had continued to the time limit at the same pace. With R = budget − T remaining steps, add R/20 s to the last step's `ct`, and for each of cpl, jpl, opl, scc, ecc, sc add R × (that channel's mean increment per step) to the last step. Without the fine, failing early would be cheap: a short failure has small time and path costs.

(The repo also replaces the 0/1 collision and slip counts with smoothed expected counts, `arrays["rb_counts"]`, to cut variance. We skip that, and the checks compare against the repo without it.)
""")
code(r"""
def step_increments(arrays, ep):
    # [T, 13] per-step increments Δm_t (METRIC13 order), including the fail fine on the last step.
    raise NotImplementedError


def step_rewards(incr, g):
    # [T] per-step rewards r_t = g · Δm_t
    raise NotImplementedError
""", todo=["step_increments", "step_rewards"])
code("checks.check_part3(step_increments, step_rewards)")
code(r"""
try:
    arrays, ep = synthetic_episode(np.random.default_rng(3), "StackTwoBlocks", T=120, termination="success", success=True, path=0.02)
    ref = human_reference()["StackTwoBlocks"]
    mbar = np.array([0.9, 0.95] + [1.3 * ref[k] + (0.3 if k in COUNT_METRICS else 0) for k in METRIC13[2:]])
    g = score_grad("StackTwoBlocks", mbar)
    incr = step_increments(arrays, ep)
    r = step_rewards(incr, g)
    plot_episode_rewards(r, incr, g, "One synthetic stack-blocks episode: per-step reward and its running sum");
    print(f"Σ r_t = {r.sum():+.4f}; outcome part {(incr[:, :2] @ g[:2]).sum():+.4f}, behaviour part {(incr[:, 2:] @ g[2:]).sum():+.4f}")
except NotImplementedError:
    print("implement Parts 2 and 3 first")
""")
answer("The behaviour part of r_t is tiny on every step, yet over the episode it adds up to more than one stage is worth. "
       "What does that teach the policy?",
       "To be quick and direct. Each step's time and path cost is about 0.001, invisible next to a stage (+0.1) or success "
       "(+0.7), but over a few seconds it sums to more than a stage. A policy that dawdles loses real score.")

# ── Part 4 ──
md(r"""
## Part 4 · Does the linearisation hold?

**You already know:** influence functions, i.e. how much one training example moves a quantity.

The exact influence of episode i on a task's score is the leave-one-out change

ΔS_i = S(m̄) − S(m̄ without episode i).

Part 2 claimed ΔS_i ≈ g·m_i up to a constant and a 1/N. Check it: if the two correlate almost perfectly across episodes, the per-step reward ranks episodes the way the leaderboard would.
""")
code(r"""
def loo_influence(task, M):
    # [N] exact leave-one-out influence S(mean of M) − S(mean of M without row i), for M of shape [N, 13]. Use your task_score.
    raise NotImplementedError
""", todo=["loo_influence"])
code("checks.check_part4(loo_influence, score_grad)")
code(r"""
try:
    rng = np.random.default_rng(8)
    task = "StackTwoBlocks"
    M = np.stack([as_vec(random_metrics(rng, task, (0.8, 2.0), success=rng.random() < 0.6)) for _ in range(50)])
    dS, R = loo_influence(task, M), M @ score_grad(task, M.mean(0), outcome_override=None)
    plt.figure(figsize=(6, 5)); plt.scatter(R, dS, s=25)
    plt.xlabel("linear: g · m_i"); plt.ylabel("exact: leave-one-out ΔS_i"); plt.title(task, loc="left")
except NotImplementedError:
    print("implement loo_influence first")
""")
answer("Where would the linearisation break down?",
       "Near the kinks of φ at the human reference, where the gradient jumps from a negative value to 0 (the repo smooths "
       "this by averaging g over bootstrap resamples of m̄). Also when one episode is a large share of the set (small N), "
       "and when O is far from where g was computed, because the behaviour terms scale with O.")

# ── Part 5 ──
md(r"""
## Part 5 · Returns and GAE

**You already know:** labels and pseudo-labels, and the bias–variance trade-off.

- **Return-to-go** G_t = Σ_{τ ≥ t} r_τ. RoboEval uses no discount (γ = 1): episodes are short and the score does not care when things happen.
- **Value** V(s) = E[G_t | s_t = s]: a regressor trained on (state, return) pairs. Its prediction V̂ is a baseline.
- **TD error** δ_t = r_t + V̂_{t+1} − V̂_t, with V̂_T = 0 after the last step. It is a one-step pseudo-label: "what happened in one step, plus what the critic now expects, minus what it expected before".
- **GAE** A_t = δ_t + λ·A_{t+1}, with A_T = 0, i.e. A_t = Σ_k λ^k δ_{t+k}.

At λ = 1 the sum telescopes to G_t − V̂_t: the real but noisy label, minus a baseline. At λ = 0 it is δ_t: the critic's own pseudo-label, low-variance but biased by the critic's errors. λ blends the two. The repo uses λ = 0.95.
""")
code(r"""
def returns_to_go(r):
    # [T] G_t = sum of r from t to the end
    raise NotImplementedError


def gae(r, V, lam=0.95):
    # [T] GAE advantages with γ = 1 and V_T = 0 after the last step. Loop backwards over t.
    raise NotImplementedError
""", todo=["returns_to_go", "gae"])
code("checks.check_part5(returns_to_go, gae)")
answer("The repo's baseline has no constant term: it is α·V̂, not α·V̂ + a. Why would a constant be harmful here? "
       "(The repo's test_gae checks exactly this.)",
       "With γ = 1 and V̂_T = 0 forced after the last step, a constant c in the baseline does not cancel at the end: the last "
       "δ is r_{T−1} + 0 − (V̂_{T−1} + c). It leaks into the advantages as −c·λ^(T−1−t), pushing the final frames of every "
       "episode down (or up). The token labels \"good\" only frames with A ≥ 0 after normalisation, so the shift changes "
       "which frames get labelled good.")

# ── Part 6 ──
md(r"""
## Part 6 · Choosing λ on a problem with known answers

**You already know:** to evaluate an estimator, test it on synthetic data where the ground truth is known.

This is primer 4's slippery walk. States 1–9; you start at 5. Each step the policy picks right or left with probability ½, the move goes the other way with probability 0.2 (the slip), every step costs 0.01, and leaving on the right pays +1. States 0 and 10 end the episode.

**Exact values.** Because the 50/50 policy moves each way with probability ½ whatever the slip, the Bellman equation

V(s) = −0.01 + ½·V(s−1) + ½·V(s+1), with V(0) = 0 and the exit to 10 paying 1 instead of V(10),

is a 9×9 linear system. Solve it with `np.linalg.solve`.

**Exact advantages.** Q(s, a) = −0.01 + 0.8·[payoff of moving a] + 0.2·[payoff of moving −a], where the payoff of reaching s' is V(s'), or 1 for reaching 10. A(s, a) = Q(s, a) − V(s).

**Batched GAE.** To sweep λ over 6,000 episodes quickly, write GAE over a padded [N, L] batch: loop backwards over time and vectorise over episodes. `alive[i, t]` is True while episode i is running; V_next is V̂ of the next state, and it is already 0 at the terminal states.
""")
code(r"""
def walk_values(n_states=9, slip=0.2, cost=0.01):
    # [n_states + 2] exact V for the 50/50 policy; V[0] = V[n_states + 1] = 0 (terminals)
    raise NotImplementedError


def true_advantage(V, slip=0.2, cost=0.01):
    # [n_states + 2, 2] exact A(s, a); column 0 = left (−1), column 1 = right (+1); terminal rows are 0
    raise NotImplementedError


def gae_batch(R, V_s, V_next, alive, lam):
    # [N, L] GAE for a padded batch: δ = R + V_next − V_s where alive (0 elsewhere); A_t = δ_t + λ·A_{t+1}; 0 where not alive
    raise NotImplementedError
""", todo=["walk_values", "true_advantage", "gae_batch"])
code("checks.check_part6(walk_values, true_advantage, gae_batch, gae)")
md(r"""
**The experiment** (given). Simulate 6,000 episodes. Build critics V̂ = V + noise with error sd 0, 0.03, 0.10 and 0.25, 20 random critics each. For each λ, compare the GAE estimate with the true advantage of the action actually taken:

- **RMSE** of a single estimate: what one frame's label looks like.
- **RMS bias**: average the error within each (state, action) group first, then take the RMS. This is the part that does not average out over many frames, and so the part that steers training.

It takes about 20 s.
""")
code(r"""
try:
    S, act, R, alive = simulate_walk(6000, seed=2)
    L = int(alive.sum(1).max()); S, act, R, alive = S[:, :L + 1], act[:, :L], R[:, :L], alive[:, :L]
    V = walk_values(); Atrue = true_advantage(V)
    A_star = Atrue[S[:, :-1], (act > 0).astype(int)]
    key = (S[:, :-1] * 2 + (act > 0))[alive]
    lams = np.r_[np.linspace(0, 1, 11), 0.85, 0.95]; lams.sort()
    rng = np.random.default_rng(0)
    rmse, bias = {}, {}
    for sd in (0.0, 0.03, 0.10, 0.25):
        e2, b2 = np.zeros(len(lams)), np.zeros(len(lams))
        for _ in range(20):
            Vh = V + np.r_[0, sd * rng.standard_normal(9), 0]
            for i, lam in enumerate(lams):
                err = (gae_batch(R, Vh[S[:, :-1]], Vh[S[:, 1:]], alive, lam) - A_star)[alive]
                e2[i] += np.mean(err ** 2) / 20
                cnt = np.bincount(key, minlength=22)
                gm = np.bincount(key, weights=err, minlength=22) / np.maximum(cnt, 1)
                b2[i] += (cnt * gm ** 2).sum() / cnt.sum() / 20
        rmse[sd], bias[sd] = np.sqrt(e2), np.sqrt(b2)
    plot_lambda(lams, rmse, bias)
    print(f"mean |true advantage| = {np.abs(A_star[alive]).mean():.3f}; mean episode length {alive.sum(1).mean():.1f} steps")
    checks.check_lambda_sweep(lams, rmse, bias)
except NotImplementedError:
    print("implement Part 6 first")
""")
answer("Why does the bias rise again as λ → 1, even though λ = 1 uses the real return?",
       "Write the critic as V̂ = V + e. Then the GAE error is −e(s_t) + (1 − λ)·Σ_{k≥1} λ^(k−1)·e(s_{t+k}). At λ = 1 "
       "only −e(s_t) remains: the critic's error at the current state, identical on every visit, so it never averages "
       "out. At λ = 0 the error is e(s_{t+1}) − e(s_t), which also depends on the action. In between, the discounted "
       "future errors partly cancel the −e(s_t) term, so the bias is lowest at λ ≈ 0.85–0.9. Training averages over "
       "millions of frames, so bias matters more than variance, which is why the repo uses a high λ (0.95).")

# ── Part 7 ──
md(r"""
## Part 7 · RoboEval's additions

**7a · Completion shaping.** The model has a head that predicts task completion Ĉ_t. The repo adds F_t = Φ_{t+1} − Φ_t to the reward, with Φ_t = 0.3·Ĉ_t (NaN counts as 0), and the potential after the last step pinned to Φ_T = 0.3·[success]. Summed over an episode it telescopes to 0.3·[success] − Φ_0. It moves credit earlier, to the frames where predicted completion rises, and adds a small success bonus. (Ng et al. 1999: with a fixed final potential this would not change which policy is optimal; pinning Φ_T to the outcome deliberately adds the bonus.)

**7b · Shrink an unreliable critic.** **You already know:** the optimal control-variate coefficient. For a baseline b = α·V̂, the variance of G − α·V̂ is smallest at α = Cov(G, V̂)/Var(V̂), the regression slope of the return on the critic. The repo computes it per task with every episode weighted equally (frame weights w = 1/T_i, using the weighted mean, covariance and variance) and clips it to [0, 1]. A useless critic gets α ≈ 0 and is switched off. The repo also shrinks α toward last round's value, as if 30 extra episodes had been seen; skip that here.

**7c · From advantage to label.** Per task: normalise A to zero mean and unit sd, subtract 0.2, clip to ±2. During training, the "good" advantage token is shown with probability 0 for A < 0. For A ≥ 0 the probability rises linearly from 0.5 at A = 0 to 0.9 at A ≥ 2. Otherwise the token is neutral, which is what makes classifier-free guidance possible (primer 5).
""")
code(r"""
def completion_rewards(C, success, weight=0.3):
    # [T] F_t = Φ_{t+1} − Φ_t with Φ_t = weight·Ĉ_t (NaN -> 0) and Φ_T = weight·[success]
    raise NotImplementedError


def alpha_cv(G, V, ep_id):
    # α = Cov(G, V)/Var(V) with frame weights 1/T_i (every episode counts once), clipped to [0, 1]
    raise NotImplementedError


def normalise_advantages(A, shift=0.2, clip=2.0):
    # one task's frames: (A − mean)/sd − shift, clipped to ±clip
    raise NotImplementedError


def good_token_prob(A_norm, p_at_zero=0.5, p_at_max=0.1, a_max=2.0):
    # probability that training shows the "good" token: 0 for A < 0; else 1 − P(neutral), with P(neutral) ramping p_at_zero -> p_at_max over [0, a_max]
    raise NotImplementedError
""", todo=["completion_rewards", "alpha_cv", "normalise_advantages", "good_token_prob"])
code("checks.check_part7(completion_rewards, alpha_cv, normalise_advantages, good_token_prob)")
answer("Why is the token shown with probability at most 0.9, even for the best frames?",
       "So that the model also learns the unconditional distribution from good frames. Classifier-free guidance needs both "
       "p(a | s, good) and p(a | s), and the neutral token is how the same network learns the second. Negative frames "
       "only ever train the neutral version.")

# ── Part 8 ──
md(r"""
## Part 8 · One real episode

Now run your whole pipeline on an episode the released policy actually played, recorded during L0 (`~/code/learnrl/runs/*/stores`). The recording stores the running metrics and the model's own head predictions at every frame, so you can rebuild exactly what the repo computes for training:

1. Δm_t from your `step_increments` (ignoring the smoothed counts), and r_t from your `step_rewards` plus your completion shaping on the smoothed Ĉ_t. The repo evaluates g at the average of recent successful episodes; with one episode we use its own behaviour, with success = tp = 1.
2. G_t from your `returns_to_go`.
3. The critic V̂_t from the model's heads. `sr.value_blocks` turns P̂(success), P̂(stage) and the behaviour-to-go head into the expected remaining reward in the same units as r. We use α = 1.
4. A_t from your `gae` with λ = 0.95.

The check runs the repo's own functions on the same inputs.
""")
code(r"""
rec = find_recorded_episode("StackTwoBlocks")
if rec is None:
    print("No recorded episode yet: run the L0 recording step first (see README).")
else:
    try:
        arrays, meta = rec
        task, J = meta["family"], int(meta["stage_count"])
        arrays_plain = {k: v for k, v in arrays.items() if k != "rb_counts"}
        mbar = as_vec(meta["metrics"]); mbar[:2] = 1.0          # this episode's behaviour, at success = tp = 1
        g = score_grad(task, mbar)
        C = sr.ema_hold(arrays["pred_completion"], 0.2)
        preds = {"success": sr.ema_hold(arrays["pred_success"], 0.2), "stage": sr.ema_hold(arrays["pred_stage"], 0.2),
                 "togo": sr.ema_hold(arrays["pred_togo"], 0.2)}
        Vo, Vb = sr.value_blocks(preds, sr.flags_before(arrays["stage_flags"], meta.get("stage_flags_reset")), g, task, J, 0.3)
        V = (Vo - 0.3 * np.nan_to_num(C)) + Vb

        def pipeline(step_increments, step_rewards, completion_rewards, returns_to_go, gae):
            incr = step_increments(arrays_plain, meta)
            r = step_rewards(incr, g) + completion_rewards(C, bool(meta["success"]), 0.3)
            return {"r": r, "G": returns_to_go(r), "A": gae(r, V, 0.95)}

        mine = pipeline(step_increments, step_rewards, completion_rewards, returns_to_go, gae)
        repo = pipeline(sr.step_increments, sr.step_rewards, sr.completion_rewards, sr.returns_to_go, sr.gae)
        checks.check_part8(mine, repo)
        t_s = np.arange(len(mine["r"])) / 20
        plot_real_episode(t_s, preds["success"], mine["r"], mine["A"],
                          f"{task}, {'success' if meta['success'] else 'failure'}, {len(t_s) / 20:.1f} s")
        print(f"G_0 = {mine['G'][0]:+.3f}, V̂_0 = {V[0]:+.3f}; most negative A at {t_s[np.argmin(mine['A'])]:.1f} s, most positive at {t_s[np.argmax(mine['A'])]:.1f} s")
    except NotImplementedError:
        print("implement Parts 2, 3, 5 and 7 first")
""")
answer("The recorded episodes are clean successes by a policy that succeeds ~99% of the time. P̂(success) sits near 1 "
       "throughout, and every A_t is small and positive. What does that tell you about where the training signal "
       "comes from at this stage, and what would a failed episode look like?",
       "A positive A everywhere means the episode went slightly better than the critic expected: a bit faster or more "
       "direct. With success saturated, what is left to learn is mostly behaviour (time, path, smoothness), worth "
       "hundredths of a point per frame. A failure or a regrasp looks very different: P̂(success) drops at the slip or "
       "missed grasp, A goes strongly negative there, and positive again where a recovery works. That is primer 4's "
       "fumble-and-regrasp picture. Collect runs in L1/L3 (`rollout.py --record` on more episodes, or the recovery "
       "cascade) give you such episodes; `find_recorded_episode(task, success=False)` picks one once it exists.")

# ── final ──
md(r"""
## Final · The repo's own tests on your code

The repo's unit tests for `score_reward.py`, run with your functions substituted for the repo's. `test_score_grad` checks your score and gradient against the official scorer with finite differences.
""")
code(r"""
checks.run_repo_tests(task_score, score_grad, returns_to_go, gae, completion_rewards)
print()
checks.summary();
""")
md(r"""
## What next

- **Exercise B** (week 3): a small trained flow-matching policy in PyTorch with the advantage token and classifier-free guidance, on a 2-D version of primer 5's toy. It consumes exactly the labels you built here.
- **Go deeper:** read `scripts/compute_advantages.py` end to end. You now know every function it calls except the bootstrap for g (`score_weights`) and the ridge on α (`fit_alpha`).
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "learnrl", "display_name": "learnrl (exercises)", "language": "python"}
nbf.write(nb, HERE / "exercise_A.ipynb")
print("wrote", HERE / "exercise_A.ipynb", len(cells), "cells")
