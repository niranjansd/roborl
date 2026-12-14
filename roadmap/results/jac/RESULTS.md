# Stage A, probe kit: value predictability from noise and outcome diversity (2026-12-13)

**Scope.** Trimmed by the user to two "do first" metrics, both computed from E3's stored records for the 2M, 6M and 12M snapshots of `nano_12M_cos`, and compared against sample spread:
- (a) value predictability from noise;
- (b) outcome-level diversity.

The Jacobian, SVD, smoothness, path-length and VLM re-encoding parts were dropped before anything ran. No simulation and no model runs: this re-reads E3's records, which took about 15 s of CPU.

## Data and method

- **States.** 12 LiftTray episodes from the 12M checkpoint's 40-scene eval, each at 3 stages (start, pre-grasp, pre-lift). That gives 36 states, all reached by 12M's own rollouts.
- **Noises and outcomes.** Each checkpoint has the same fixed set of 256 N(0, I) noises plus the zero noise. Each noise's chunk was run open loop from the exact state (a bit-exact fork), so the outcomes carry no rerun noise.
- **Label.** gain8: within one decision (8 executed steps), the chunk newly sets a LiftTray sub-goal flag. gainS is the same over the whole chunk (30 steps).
- **(a) Value predictability (VP).** An out-of-fold AUC over pairs of noises within a state, pooled over a stage's states. A state is used only if it has at least 5 noises of each outcome.
  - Predictors:
    - `noise_lr`: the 420 noise numbers, StandardScaler and L2 logistic regression. C is chosen by inner 4-fold CV over {1e-3, 1e-2, 1e-1, 1}. Outer CV is StratifiedKFold(5), with probabilities averaged over 3 shuffles (seeds 0–2).
    - `noise_knn`: 15 nearest neighbours on the noise.
    - `chunk_lr`: the executed chunk (commanded fingertip offsets in mm plus gripper commands, steps 1–8). This is the ceiling: what is predictable once the chunk is known.
  - Derived metric: VP_rel = (AUC_noise − 0.5) / (AUC_chunk − 0.5).
  - Intervals: bootstrap over states, 2,000 resamples.
  - Learning curve: noise_lr fit on the first 64, 128 or 256 noises of each state.
- **(b) Outcome diversity.** A noise's outcome is the set of 4 latched flags at the end of the window, plus how the window ended (success, failure or still running).
  - Per state: the entropy (bits) over the 256 noises and the number of distinct outcomes.
  - Also per state: the gain rate (share of noises reaching the next sub-goal) and whether the state is "mixed", meaning the noise decides the outcome (at least 5 noises of each).
  - Intervals: paired bootstrap over the 12 states of a stage.
- **Baseline.** Sample spread, E1's metric, computed on the same states: the mean pairwise distance of the commanded fingertip after step 8 across the 256 chunks, averaged over hands. E1's checkpoint-level LiftTray held-out spread is 42.9, 26.4 and 14.0 mm.
- **RL reference (E2).** LiftTray after DSRL v4: 2M 92.5%, 6M 92.5%, 12M 73.8%.

## Results

### (b) Outcome diversity

![Outcome entropy, noise-decided states and sample spread, indexed to 2M](/api/file?path=~/data/learnrl/reports/roadmap/jac/fig_outcome_vs_spread.png)

| Stage | Metric | 2M | 6M | 12M | 6M − 2M (95%) | 12M − 6M (95%) |
|---|---|---:|---:|---:|---|---|
| Pre-grasp | sample spread, step 8 (mm) | 40.7 | 24.8 | 13.2 | [−20.7, −11.2] | [−14.1, −9.5] |
| Pre-grasp | outcome entropy, one decision (bits) | 1.00 | 0.72 | 0.67 | [−0.55, −0.02] | [−0.31, +0.22] |
| Pre-grasp | states where the noise decides | 10/12 | 6/12 | 6/12 | [−7, −1] states | [−3, +3] |
| Pre-grasp | gain rate (mean over states) | 0.43 | 0.48 | 0.58 | [−0.03, +0.15] | [+0.02, +0.20] |
| Pre-lift | sample spread, step 8 (mm) | 68.5 | 39.6 | 18.8 | [−35.7, −21.9] | [−26.0, −16.1] |
| Pre-lift | outcome entropy, one decision (bits) | 0.41 | 0.43 | 0.15 | [−0.17, +0.20] | **[−0.47, −0.09]** |
| Pre-lift | states where the noise decides | 7/12 | 5/12 | 2/12 | [−5, 0] | [−6, 0] |
| Pre-lift | gain rate (mean over states) | 0.36 | 0.39 | 0.56 | [−0.04, +0.12] | [+0.05, +0.31] |
| Pre-lift | best of 256 reaches a sub-goal | 8/12 | 7/12 | 7/12 | — | — |

- **Pre-lift matches RL's pattern; spread does not.** Outcome entropy stays flat from 2M to 6M (0.41 → 0.43 bits, interval spanning 0) and drops at 12M (0.15 bits, interval excluding 0). RL's endpoint has the same shape: 92.5%, 92.5%, then 73.8%. Sample spread at the same states falls at every step: 69 → 40 → 19 mm.
- **Pre-grasp does not match.** Entropy drops from 2M to 6M (1.00 → 0.72 bits; the interval only just excludes 0), then holds.
- **The mechanism is commitment, not lost reach.** Training raises the mean gain rate (pre-lift 0.36 → 0.56), but per state the outcome becomes all or nothing. At 12M only 2 of 12 pre-lift states are still decided by the noise, against 7 of 12 at 2M. Best-of-256 reach barely changes (8 → 7 → 7 of 12). So the later checkpoint has no fewer reachable outcomes from these states; it has fewer states where choosing the noise matters, which is what DSRL acts on.
- **Not a proxy for spread.** Across states and checkpoints, entropy and spread correlate only moderately: Spearman ρ = 0.51 at pre-lift and 0.30 at pre-grasp, over 36 rows each.
- **Start states carry no signal.** No noise sets a sub-goal within one decision from t = 0, so the entropy is 0 for every checkpoint.

### (a) Value predictability from noise

![AUC from noise vs from chunk, and the learning curve](/api/file?path=~/data/learnrl/reports/roadmap/jac/fig_vp.png)

| Stage | Checkpoint | States | AUC noise_lr | AUC noise_knn | AUC chunk_lr | VP_rel |
|---|---|---:|---:|---:|---:|---:|
| Pre-grasp | 2M | 10 | 0.68 [0.66, 0.70] | 0.60 | 0.98 | 0.38 |
| Pre-grasp | 6M | 6 | 0.66 [0.59, 0.70] | 0.63 | 0.95 | 0.36 |
| Pre-grasp | 12M | 6 | 0.65 [0.62, 0.70] | 0.60 | 0.86 | 0.42 |
| Pre-lift | 2M | 7 | 0.67 [0.59, 0.72] | 0.58 | 0.96 | 0.37 |
| Pre-lift | 6M | 5 | 0.75 [0.72, 0.77] | 0.61 | 0.96 | 0.54 |
| Pre-lift | 12M | 2 | 0.79 [0.73, 0.81] | 0.64 | 0.99 | 0.58 |

- **The noise predicts one-decision success weakly at every checkpoint;** the chunk predicts it well. This reproduces E3 under a fixed, documented protocol.
- **No separation at pre-grasp.** The noise AUC is 0.65–0.68 while spread falls 3×. On the 5 states common to all three checkpoints: 0.68, 0.68 and 0.64.
- **At pre-lift, VP rises with training** (0.67 → 0.75 → 0.79), the opposite of RL's pattern. But it rests on 7, 5 and 2 states, because the 12M checkpoint has almost no mixed states left.
- **The metric is sample-limited at 256 noises per state.** On the same state-checkpoint units, the noise AUC rises with the number of noises used to fit:
  - pre-grasp: 0.57 → 0.60 → 0.67 (17 units);
  - pre-lift: 0.56 → 0.64 → 0.72 (10 units).

  So E3's reading, "barely predictable from the noise", partly reflects 256 samples in 420 dimensions. How predictable the noise really is remains unknown.

## Answer to the key comparison

Neither metric separates the checkpoints by more than sample spread does on 3 checkpoints. That is expected: any monotone metric ranks 3 points of one run perfectly.

What they add is shape:
- **Outcome diversity at pre-lift** has RL's shape (flat, then a drop at 12M), where spread falls at every step. It also names a mechanism: fewer states where the noise decides the outcome.
- **Value predictability from noise** does not track RL. It is flat at pre-grasp and rises at pre-lift. At n = 256 it measures the estimator's sample size as much as the map.

Against the bets recorded in "my take":
- **The E1 bet:** "outcome coverage flat 2M → 6M, drops at 12M" holds at pre-lift but not at pre-grasp. It used N(0, I) noise, not the RMS 0.5 budget the bet specified.
- **The E4.3 bet:** "value predictability adds signal beyond spread" gets no support here.

## Caveats

- Three checkpoints, all snapshots of one cosine run, so training length and learning-rate state are confounded.
- 12 states per stage, taken from the 12M checkpoint's own episodes: on-policy for 12M, off-policy for 2M and 6M.
- One task (LiftTray).
- Outcomes are for open-loop chunks from one fixed state. They do not test closed-loop recovery.
- The noises are N(0, I), RMS about 1. DSRL can reach only RMS ≤ 0.5, so "outcome coverage at RMS 0.5" is not measured here.
- The VP state sets differ by checkpoint (mixed states only). Per-state AUCs vary from 0.43 to 0.81.

## Recommendation for Stage B

1. **Carry outcome-level metrics forward: the share of noise-decided states and outcome entropy.**
   - Score them on at least 40 states per stage from a common set (demo states, or each checkpoint's own rollouts).
   - Add at least 2 more tasks.
   - Use noise drawn within the RMS 0.5 budget, alongside N(0, I).
   - Cost: this runs in the existing E3 fork harness on the CPU or in an L4 job.
2. **Do not adopt VP as a probe-kit metric yet.**
   - First re-measure it at 1,024 noises per state (I1's spec) to get past the sample-size regime.
   - Add the shared-across-states variant (one model for all states of a stage, leave one state out), which is closer to what DSRL's critic learns.
3. **Pre-register outcome entropy and noise-decided states, not VP, as candidates against the "BC success + spread" baseline in E4.3.**

## Files

- **Code:**
  - `~/code/learnrl/roborl/roadmap/jac/vp_outcomes.py` (per-state metrics, 6 processes);
  - `~/code/learnrl/roborl/roadmap/jac/vp_outcomes_report.py` (tables and figures).
- **Data:** `~/data/learnrl/reports/roadmap/jac/`:
  - `vp_outcomes_raw.json` (108 state rows, 221 AUC units);
  - `summary_outcomes.csv`, `summary_vp.csv`, `summary_vp_curve.csv`;
  - `fig_outcome_vs_spread.png`, `fig_vp.png`.
- **Rerun:**
  ```
  cd ~/code/learnrl/roborl
  python3 -I roadmap/jac/vp_outcomes.py
  python3 -I roadmap/jac/vp_outcomes_report.py
  ```
