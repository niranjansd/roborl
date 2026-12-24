# Is DSRL bounded by what the BC model can already sometimes do? BC pass@k on 8 tasks x 5 BC models (tasks_why / A)

**Question.** DSRL v4 leaves the BC model frozen and only learns which input noise to feed it. Is that RL therefore bounded by what the BC model already does sometimes, the way Yue et al. (2025) found for RL on language models (the base model's best-of-k catches up with the RL model)? And does the order of BC's best-of-k across the five BC models explain each task's trend group (RL best falling, flat or rising with BC training)?

**Answer in short.**
- **RL mostly sharpens.** RL's best test is worth a median of **2 BC tries** (2M: 8, 2.4M cool: 3, 6M: 1.6, 6M fin: 2.0, 12M: 1.3). It sits below BC's fitted best-of-10 in **34 of 40 runs**. It is never above that fit's 90% band.
- **Most of RL's gain comes from scenes BC failed in both tries, but that label is mostly luck.** RL solves 51% of those scenes. BC's own next try would solve an estimated 25% of them, and 10 more BC tries 74%. On LiftTray, 10 fresh BC tries (from b1) solved 24 of the 33 such scenes.
- **A small residue looks like discovery.** Pooling all 15 BC tries per scene (5 models), 23 of 320 scenes were never solved by BC. RL solved 18 of them, but only on 15% of its tries. These scenes are mostly in StackTwoBlocks (8), PackBox (4) and CubeHandover (3). They account for 2.4% of RL's successes at its best test. LiftTray has none, even with 48 BC tries per scene.
- **The order of BC pass@k across models does not explain the trend groups.**
  - Within a task, the Spearman ρ between BC pass@k and RL best averages −0.08 to +0.08 for k = 1 to 10, and +0.19 at k = 100 (n.s.). Chance alone gives a spread of ±0.18.
  - Crossings (a later model ahead at k = 1 but behind at k = 10) match the RL order in PackBox and partly PickBook, not in LiftTray or LiftPot. They also show up in the flat tasks.
  - StackTwoBlocks fits for 2M (near zero BC coverage) but not for the 2.4M cooldown: it has BC best-of-2 at 40%, yet RL ended at 10%.
- **What changes with BC training is how much of the coverage RL captures, not the coverage.**
  - Coverage rises: BC best-of-2 goes from 34% to 55–65%.
  - RL best stays at 59–68%.
  - RL minus fitted best-of-10 goes from −7 points (2M) to −21 to −32 points (later models).
  - Falling tasks are the ones where 2M already had most of the coverage (exploratory, 8 tasks).
- **Extrapolation holds to k = 10, not beyond.**
  - Predicting LiftTray's best-of-10 from 2 tries per scene: the error is +2 to +7 points across runs, and +1 to +3 points when b1 is resampled in the same design.
  - The fit cannot see the 3–10% of LiftTray scenes that BC essentially never solves (they show up in b1's 10-try data). So pass@100 and pass@1000 here are model assumptions.

![BC pass@k per model with RL best at the right, per task](../../../../results/reports/fig/roadmap/tasks_why/fig_passk.png)

![RL success split by how BC did on the same scene](../../../../results/reports/fig/roadmap/tasks_why/fig_decomp.png)

## Setup: what was counted

- **BC models.** Five checkpoints of one nano VLA, in BC training order:
  - **2M:** snapshot after 2 million training samples.
  - **2.4M cool:** 2.4M samples with the learning rate cooled down.
  - **6M:** snapshot after 6M samples.
  - **6M fin:** the finished 6M run.
  - **12M:** the finished 12M run.
- **RL.** DSRL v4: one run per task x model, 40 runs in total. A SAC actor picks the noise every 8 environment steps, with noise RMS ≤ 0.5.
  - LiftTray runs went to 3,000 attempts, with 6 actor tests.
  - The other tasks went to 1,268–1,500 attempts, with 3 actor tests.
  - The PackBox 2M and 6M reruns to 3,000 attempts are not in these folders. The original 1,500-attempt runs are used.
- **Test scenes.** The same 40 scenes per task (seeds 200000–200039) in every run and every test.
- **BC tries per test scene: 2.** BC is the frozen model with random N(0, I) noise. It was tried once before training (round 0) and once in the final round. All 80 tries are used; the table in vocab/tasks_rl drops 9 first-in-slot tries.
- **Zero-noise try per test scene: 1.** Noise 0 is inside RL's box.
- **Warm-up.** 95–100 training episodes per run with index < 100 and no actor decision. This is pure BC with random noise, on distinct training scenes (seeds 2000000+), so it gives 1 try per scene.
- **RL best.** The run's best single 40-scene test (rl_max). Each scene counts as solved or not at that test.
  - "RL pooled" averages each scene over all actor tests at ≥ 1,000 attempts: 2 tests per scene, 5 on LiftTray.
- **Validation data (b1, LiftTray only).** 10 further BC tries and 3 RL tries per scene, on 120 scenes. These include the same 40 test scenes, for 2M, 6M and 12M (the same checkpoints).
- **Trend groups**, as given:
  - Falling: LiftTray, PackBox, LiftPot, PickBook.
  - Flat: RotateValve, CubeHandover, BookShelf.
  - Rising: StackTwoBlocks.

## 1. BC success on one try, three ways

Averaged over the 8 tasks (percent; per-cell values are in the appendix and cells.csv):

| Model | BC test (80 tries) | BC warm-up (~100) | zero noise (40) | BC best-of-2, observed | BC best-of-10, fit | RL best | RL − best-of-2 obs | RL − best-of-10 fit | RL worth k BC tries (median; all data / test-only fit) | within-scene correlation ρ (fit / moments) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2M | 20 | 28 | 23 | 34 | 73 | 66.3 | +32 | −7 | 8.0 / 11.0 | 0.16 / 0.09 |
| 2.4M cool | 36 | 44 | 38 | 55 | 92 | 65.0 | +10 | −27 | 3.0 / 3.6 | 0.15 / 0.12 |
| 6M | 43 | 48 | 40 | 64 | 94 | 63.1 | −1 | −31 | 1.6 / 2.0 | 0.13 / 0.08 |
| 6M fin | 43 | 53 | 46 | 59 | 89 | 67.8 | +8 | −21 | 2.0 / 2.8 | 0.29 / 0.27 |
| 12M | 47 | 55 | 43 | 65 | 92 | 59.1 | −6 | −32 | 1.3 / 1.7 | 0.27 / 0.25 |

- **Warm-up tries succeed more often than test tries:** +7.8 points on average, higher in 35 of 40 cells (Wilcoxon p = 2e-7).
  - Both use the same time limit. Either the training scenes are easier, or the warm-up phase runs differently (for example batch-dependent GPU arithmetic; reruns of the same scene are known not to repeat exactly).
  - Mixing them raises the fitted pass@1 above the test-scene rate. Every conclusion below also holds with a fit on test tries only ("test-only" columns in cells.csv).
- **Zero noise** is about as good as random noise on average. It differs a lot by task: it is 0% on CubeHandover for 2M–6M, and 50% on BookShelf for 2M against 9% with random noise.
- **"RL worth k BC tries"** is the k at which the fitted BC best-of-k equals RL best. It is 1 when RL best is below BC's own fitted single-try rate.
  - The median over 40 cells is 2.0. It is only large for 2M-type models on some tasks: LiftTray 2M 16, PickBook 2M 10, CubeHandover 2M 11, BookShelf 2M 42. The intervals are wide, e.g. LiftTray 2M 4.8–349.
  - This repeats b1's LiftTray finding on all 8 tasks: 12M ≈ 2 tries, 6M ≈ 5, 2M > 10.

## 2. Hypothesis: RL's gain comes from scenes BC already solves sometimes

**Test.** Classify each test scene by its 2 BC tries: never (0 of 2), sometimes (1 of 2), always (2 of 2). Then ask how often RL solves each class at its best test. Gain = RL's per-scene success − BC's per-scene rate (0, 0.5 or 1). "Share of gain" sums that gain within a class.

Pooled over the 40 runs (1,600 scene-model pairs):

| BC class (2 tries) | pairs | RL solves at best test | RL pooled (≥ 1,000 attempts) | share of RL's gain over BC (best / pooled) |
|---|---:|---:|---:|---:|
| never (0 of 2) | 714 | 51% | 44% | 87% / 95% |
| sometimes (1 of 2) | 561 | 69% | 64% | 25% / 23% |
| always (2 of 2) | 325 | 85% | 81% | −12% / −19% |

- By model, RL solves 56, 51, 46, 54 and 45% of never-scenes (2M, 2.4M cool, 6M, 6M fin, 12M).
- On 12M, RL loses so much on always-scenes (−49% of its gain) that the never-share exceeds 100% (131%).

**Read literally, 87% of the gain is "new" scenes. It is not: two tries are far too few to call a scene never-solved.**
- **Regression to the mean.** The same 2 tries define both the class and the BC baseline, so even an RL that copied BC would "gain" on never-scenes and "lose" on always-scenes.
- **What BC itself would do on these scenes** (beta-binomial fit, pooled over the 714 never-pairs):
  - next try: 25%
  - best of 2: 40%
  - best of 5: 61%
  - best of 10: 74%
  - best of 100: 94%
- **RL's 51% is between BC's best-of-2 and best-of-5 on these scenes, and below its best-of-10 in all 8 tasks.** On LiftTray the gap is only 1 point (RL 85% vs BC 86%); elsewhere it is 11 to 41 points (figure 2, hollow vs filled red dots).
- **Direct check with b1's 10 fresh BC tries on the same LiftTray scenes** (class_calibration_b1.csv):

  | Model | never (0 of 2) scenes | still never after 10 more BC tries | BC rate per try on them in b1 | RL best on the still-never scenes |
  |---|---:|---:|---:|---:|
  | 2M | 17 | 6 | 22% | 3 of 6 |
  | 6M | 8 | 1 | 29% | 1 of 1 |
  | 12M | 8 | 2 | 23% | 1 of 2 |

  24 of 33 "never" scenes were ordinary scenes that BC solves about 1 time in 4. RL solved 5 of the 9 scenes that stayed unsolved after 12 BC tries; b1's own RL tries solved 83–100% of them.

**Conclusion: supported.** RL's gain sits on scenes BC solves sometimes. The 2-try "never" class is mostly sometimes-scenes.

## 3. Hypothesis: RL never solves a scene that no BC model ever solved

**Test.** Per task, pool every BC try on each test scene over all 5 models: 15 tries (10 random-noise, 5 zero-noise). For LiftTray, b1's 33 further tries (2M, 6M, 12M) are also added, 48 in total. Then count scenes that RL solved at any test of any model (15 RL tries per scene; 30 on LiftTray) but that no BC try solved.

| Task | scenes no BC try solved (15 tries) | of which RL solved (any test) | at a best test | RL success per try on them | scenes BC solved but RL never did | which models' RL solved them |
|---|---:|---:|---:|---:|---:|---|
| LiftTray | 0 (0 with 48 tries) | 0 | 0 | – | 0 | – |
| PackBox | 7 | 4 | 4 | 8/105 | 0 | 2M:4 2.4Mc:1 6M:0 6Mf:1 12M:1 |
| LiftPot | 1 | 1 | 1 | 7/15 | 0 | 2M:1 2.4Mc:1 6M:1 6Mf:0 12M:1 |
| PickBook | 0 | 0 | 0 | – | 0 | – |
| RotateValve | 3 | 1 | 1 | 3/45 | 0 | 2M:1 2.4Mc:1 6Mf:1 |
| CubeHandover | 3 | 3 | 2 | 11/45 | 0 | one or two per model |
| BookShelf | 1 | 1 | 1 | 3/15 | 0 | 6M:1 6Mf:1 |
| StackTwoBlocks | 8 | 8 | 7 | 20/120 | 4 | 2M:2 6M:5 6Mf:5 12M:3 |
| **all** | **23 of 320** | **18** | **16** | **52/345 = 15%** | **4** | |

- **Yes, RL reaches beyond the BC union, a little.** BC's 345 tries on these 23 scenes all failed. RL succeeded on 15% of its tries there, against about 64% of its tries overall. So these scenes are hard for RL too.
- **They are 25 of RL's 1,028 best-test successes (2.4%).**
- **At equal tries (15 vs 15, the 7 non-LiftTray tasks)** RL covers more scenes than BC: 271 vs 257 of 280. This is the opposite of the crossing Yue et al. report for language models. But 15 is not "large k".
- **StackTwoBlocks is the only task with a real residue in both directions.** RL from 6M, 6M fin and 12M solved all 8 BC-never scenes. Meanwhile 4 scenes that BC solved were never solved by any RL test.

**Conclusion: mostly supported.** RL is almost always inside BC's 15-try coverage. The exceptions are rare successes on scenes where BC's rate is very low, concentrated in StackTwoBlocks, PackBox and CubeHandover.

## 4. BC pass@k extrapolation, and how far it can be trusted

**Method.** Per run, fit a beta-binomial (MLE) to:
- the 40 test scenes x 2 BC tries (0, 1 or 2 successes);
- the ~100 warm-up scenes as 1-try observations.

pass@k = 1 − E[(1 − p)^k] = 1 − B(α, β + k) / B(α, β). Bands come from 300 bootstraps over scenes. A test-only fit (no warm-up) is in cells.csv as passT*.

**What the fit allows.**
- With 2 tries per scene, the fit has two numbers to work with: the mean, and how often the two tries agree (the within-scene correlation ρ = 1 / (α + β + 1)).
  - In 9 of 40 cells the 1-of-2 share is at or above what a uniform p would give. 8 fits have ρ < 0.01, and 2 sit at the optimiser's bound. There the fit treats all scenes as equally hard, and pass@k shoots to 100% by k ≈ 10.
- A plain beta has no point mass at p = 0, so "mass at p > 0" is always 100% by construction. The fits put 0–32% of scenes below p = 0.01 (mean 2.7%). Above 5% only for BookShelf 2M 32%, PackBox 6M fin 14%, CubeHandover 2M 14%, CubeHandover 2.4M cool 11%, RotateValve 6M fin 11%, PackBox 12M 7%.
- Fitted pass@100 ≥ 99% in 25 of 40 cells, and pass@1000 ≥ 99% in 33.

**Validation on b1 LiftTray (10 BC tries per scene, 120 scenes; validation_b1*.csv).**

| Check | k | 2M | 6M | 12M |
|---|---:|---:|---:|---:|
| V2, inside b1, same design as the runs (40 scenes x 2 random tries of 10 + 80 scenes x 1 try; 400 draws): error of the predicted best-of-k on all 120 scenes, mean (RMSE) | 5 | +0.8 (8.5) | +1.7 (4.8) | +1.2 (4.2) |
| | 10 | +3.1 (9.0) | +1.8 (3.6) | +1.2 (2.9) |
| V1, across runs: the DSRL run's own fit vs b1's 10 fresh tries on the same 40 scenes | 1 | +7.9 | +4.3 | +5.1 |
| | 5 | +1.7 | +2.8 | +8.0 |
| | 10 | +3.4 | +1.6 | +7.1 |
| V1 with the test-only fit | 10 | +2.8 | +2.1 | +6.8 |

- **Error at k = 1 is drift between runs, not the fit.** On the same 40 scenes BC's test tries succeeded 40%, 64% and 59% in the DSRL runs, against 33%, 58% and 58% in the b1 rerun: 0.5 to 7 points higher. The warm-up tries add the rest of the k = 1 error.
- **12M's +7 points at k = 10:** the 2-try fit looks like near-uniform difficulty (ρ = 0.13). Yet 3 of the 40 scenes failed all 10 b1 tries.
- **The 10-try data show a hard core the beta cannot model.**
  - The beta-binomial fitted to all 10 tries predicts 9.6, 1.6 and 1.4 scenes (2M, 6M, 12M) with 0 of 10. The observed counts are 15, 5 and 4.
  - A zero-inflated fit puts 10%, 3.7% and 2.8% of scenes at p = 0 (likelihood-ratio p = 0.001, 0.003, 0.01).
  - The runs' 2-try fits put 1.1%, 0.1% and 0.0% below p = 0.01.

**Conclusion.**
- **Interpolating to k = 10 is usable:** the bias is about +1 to +7 points, and the error per run is up to about ±9 points.
- **Extrapolating to k = 100 and 1000 is not.** On LiftTray at least 3–10% of scenes look out of BC's reach, and 2 tries cannot reveal them.
- The data support pass@1, observed pass@2, the 15-try union, and fitted pass@k up to about 10.

## 5. Hypothesis: the order of BC pass@k across the 5 models explains each task's trend

**Test.** Within each task, take the Spearman ρ across the 5 models between BC pass@k and RL best. Fitted values are rounded to 0.01 so that saturated values do not get spurious ranks. Then average over the 8 tasks. A permutation null for that mean has SD 0.18.

| Mean within-task ρ with RL best | obs pass@1 | obs pass@2 | fit pass@1 | fit pass@2 | fit pass@5 | fit pass@10 | fit pass@100 | fit pass@1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all 8 tasks | −0.07 | −0.08 | +0.08 | +0.04 | +0.04 | +0.04 | +0.19 (p = 0.28) | undefined in 4 tasks (all models at 100%) |
| falling (4) | −0.39 | −0.32 | −0.44 | −0.35 | −0.06 | −0.01 | +0.23 | |
| flat (3) | +0.31 | +0.26 | +0.60 | +0.39 | +0.25 | +0.24 | +0.30 | |
| StackTwoBlocks | +0.03 | −0.16 | +0.56 | +0.58 | −0.15 | −0.36 | −0.29 | |

- **Falling tasks.** At k = 1 the better BC models get the worse RL (ρ −0.44). Larger k removes that negative relation (−0.01 at k = 10), but no positive relation appears.
- **Crossings at k = 10** (a later model ahead at k = 1, behind at k = 10; spearman.csv):
  - **PackBox (falling): yes.** 6 pairs cross: 6M, 6M fin and 12M fall below 2M. ρ goes from −0.60 at k = 1 to +0.60 at k ≥ 5, matching RL's order (2M best).
    - Mechanism: 6M fin and 12M are the most scene-consistent BC models (ρ ≈ 0.5). Their failures repeat on the same scenes, so their best-of-10 stays at 71% and 81%, against 92% for 2M.
  - **PickBook (falling): partly.** 12M drops below 2.4M cool, 6M and 6M fin (ρ −0.80 → −0.10).
  - **LiftPot (falling): no.** 12M stays at the top at every k (fit 100% at k = 10), while its RL best is the lowest (52.5%).
  - **LiftTray (falling): no.** On these 40 scenes, 12M's observed BC best-of-10 in b1 (92.5%) is above 2M's (85%) and close to 6M's (95%). Yet 12M has the lowest RL best (80%).
  - **Flat tasks** show 2–3 crossings each, with no RL trend.
  - **StackTwoBlocks (rising): half.**
    - 2M is near zero at every observed k (2.5% single try, 5% best of 2). That is consistent with its RL failure (15%).
    - But 2.4M cool has best-of-2 at 40%, above 6M's 35%, and RL still failed (10%). Coverage explains 2M, not the cooldown.

**Conclusion: not supported.** Across checkpoints, BC pass@k ranks the models no better than chance for RL best, at any k the data can support.

**Exploratory, post hoc (posthoc.py, 8 tasks, treat as a lead):** RL captures less of BC's coverage on later checkpoints.
- **Capture by model.** RL best − fitted best-of-10 is −7 points for 2M and −28 points on average for the later four. That holds in 7 of 8 tasks (Wilcoxon p = 0.02). RotateValve is the exception, and its 2M run was cut at 1,303 attempts.
- **The model-free version agrees.** RL best − observed best-of-2 is +32, +10, −1, +8 and −6 points.
- **Across tasks, RL rises with BC training where the later models add the most coverage over 2M** (ρ = +0.71, p = 0.05, observed best-of-2).
- **It falls where 2M already had most of it.** 2M's fitted best-of-10 is 88% on average in the falling tasks, against 67% in the flat tasks and 33% in StackTwoBlocks.
- **A reading consistent with all of this:** coverage rises with BC training and saturates, while RL's ability to convert coverage into one-try success drops. The trend group then depends on which of the two moves more on that task. Earlier reports found the same noise moves later models' hands less; that would explain the falling conversion. This analysis does not test it.

## Caveats

- **40 scenes per test, 2 BC tries per scene.** This is thin.
  - A 40-try success rate has a 95% interval of about ±15 points.
  - The per-scene "never" label is mostly luck (section 2).
  - Five models per task make each within-task ρ very coarse.
- **RL best is the maximum of 3 tests (6 on LiftTray).** It reads about 4–10 points above the run's true level, more so on LiftTray. The comparisons with BC therefore favour RL slightly. Section 2's pooled-rounds column is the conservative version.
- **One RL run per cell.** Run-to-run RL variation is unknown and could be as large as the model differences.
- **Reruns of the same scene do not repeat exactly**, even with zero noise: about 1 in 5 flips (b1). BC also drifts up to 7 points between runs on the same scenes. "Scene difficulty" therefore includes simulator noise.
- **The warm-up scenes succeed about 8 points more often than the test scenes**, so the main fit mixes two slightly different populations. The test-only fit gives the same conclusions.
- **The PackBox 2M and 6M reruns to 3,000 attempts are not included.**

## Files

Code in `roadmap/tasks_why/A/`, tables in `roadmap/results/tasks_why/A/`, figures in `results/reports/fig/roadmap/tasks_why/` (paths from the repo root):
- **coverage.py:** all computations (python3 -I coverage.py, about 6 min on CPU). It writes:
  - cells.csv: 40 rows, every number above per task x model.
  - seeds.csv: 1,600 rows, per scene: BC count, zero, RL at each test.
  - union.csv
  - class_calibration_b1.csv
  - validation_b1.csv
  - validation_b1_fit10.csv
  - spearman.csv
  - summary.json
  - _curves.npy: curves for the figure.
- **figures.py:** fig_passk.png and fig_decomp.png.
- **posthoc.py:** the exploratory cross-task check; writes posthoc.csv.

## Appendix: every run

Percent. BC pass@2 obs = share of the 40 test scenes solved by at least one of the 2 BC tries. "RL worth k" = the k at which the fitted BC best-of-k equals RL best (90% bootstrap interval). never / some / always = scenes by BC's 2 tries. P(RL | never) = RL best on the never-scenes. Last column = fitted BC best-of-10 on those same never-scenes.

| Task | Model | BC warm-up (n) | BC test (80) | zero (40) | BC pass@2 obs | BC pass@10 fit [90%] | RL best | RL worth k BC tries [90%] | never / some / always | P(RL \| never) | BC pass@10 \| never (fit) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| LiftTray | 2M | 41 (99) | 40 | 65 | 57 | 88 [72, 99] | 92.5 | 15.7 [4.8, 349] | 17 / 14 / 9 | 82 | 76 |
| LiftTray | 2.4M cool | 56 (99) | 49 | 57 | 75 | 100 [97, 100] | 95.0 | 4.0 [3.3, 8] | 10 / 21 / 9 | 80 | 100 |
| LiftTray | 6M | 61 (100) | 64 | 50 | 80 | 97 [86, 100] | 97.5 | 12.6 [3.7, 292] | 8 / 13 / 19 | 100 | 88 |
| LiftTray | 6M fin | 59 (98) | 57 | 55 | 72 | 93 [81, 99] | 95.0 | 15.1 [4.8, 510] | 11 / 12 / 17 | 91 | 77 |
| LiftTray | 12M | 67 (99) | 59 | 38 | 80 | 100 [96, 100] | 80.0 | 1.7 [1.4, 2] | 8 / 17 / 15 | 75 | 99 |
| PackBox | 2M | 36 (100) | 21 | 2 | 38 | 92 [70, 98] | 80.0 | 5.6 [4.0, 25] | 25 / 13 / 2 | 72 | 88 |
| PackBox | 2.4M cool | 44 (99) | 32 | 30 | 55 | 99 [87, 100] | 60.0 | 1.8 [1.5, 3] | 18 / 18 / 4 | 39 | 99 |
| PackBox | 6M | 38 (98) | 26 | 12 | 42 | 87 [68, 99] | 45.0 | 1.6 [1.3, 2] | 23 / 13 / 4 | 30 | 78 |
| PackBox | 6M fin | 41 (98) | 34 | 40 | 45 | 71 [54, 89] | 50.0 | 2.0 [1.3, 6] | 22 / 9 / 9 | 41 | 46 |
| PackBox | 12M | 50 (98) | 42 | 40 | 55 | 81 [68, 94] | 42.5 | 1.0 [1.0, 1] | 18 / 10 / 12 | 11 | 56 |
| LiftPot | 2M | 39 (99) | 28 | 15 | 45 | 91 [74, 99] | 75.0 | 4.3 [2.9, 11] | 22 / 14 / 4 | 82 | 84 |
| LiftPot | 2.4M cool | 53 (100) | 44 | 40 | 68 | 99 [91, 100] | 60.0 | 1.4 [1.2, 2] | 13 / 19 / 8 | 62 | 99 |
| LiftPot | 6M | 62 (100) | 51 | 65 | 80 | 100 [100, 100] | 70.0 | 1.4 [1.2, 2] | 8 / 23 / 9 | 50 | 100 |
| LiftPot | 6M fin | 56 (98) | 46 | 42 | 62 | 91 [79, 99] | 65.0 | 1.7 [1.3, 3] | 15 / 13 / 12 | 40 | 76 |
| LiftPot | 12M | 58 (100) | 50 | 42 | 78 | 100 [98, 100] | 52.5 | 1.0 [1.0, 1] | 9 / 22 / 9 | 44 | 100 |
| PickBook | 2M | 33 (99) | 21 | 38 | 35 | 79 [57, 97] | 80.0 | 10.4 [4.5, 217] | 26 / 11 / 3 | 69 | 68 |
| PickBook | 2.4M cool | 47 (97) | 39 | 65 | 57 | 93 [77, 100] | 87.5 | 6.3 [3.4, 39] | 17 / 15 / 8 | 82 | 85 |
| PickBook | 6M | 53 (97) | 48 | 75 | 70 | 99 [89, 100] | 65.0 | 1.6 [1.3, 2] | 12 / 18 / 10 | 50 | 97 |
| PickBook | 6M fin | 69 (99) | 45 | 72 | 70 | 100 [96, 100] | 77.5 | 1.8 [1.5, 2] | 12 / 20 / 8 | 58 | 100 |
| PickBook | 12M | 64 (98) | 50 | 70 | 65 | 92 [83, 99] | 62.5 | 1.2 [1.0, 2] | 14 / 12 / 14 | 64 | 75 |
| RotateValve | 2M | 32 (99) | 28 | 8 | 52 | 97 [94, 99] | 62.5 | 2.7 [2.2, 3] | 19 / 20 / 1 | 58 | 97 |
| RotateValve | 2.4M cool | 62 (98) | 54 | 45 | 68 | 91 [79, 98] | 72.5 | 2.0 [1.3, 4] | 13 / 11 / 16 | 54 | 70 |
| RotateValve | 6M | 53 (98) | 66 | 60 | 85 | 98 [88, 100] | 67.5 | 1.4 [1.1, 2] | 6 / 15 / 19 | 33 | 95 |
| RotateValve | 6M fin | 56 (98) | 59 | 70 | 68 | 80 [67, 90] | 60.0 | 1.2 [1.0, 3] | 13 / 7 / 20 | 38 | 44 |
| RotateValve | 12M | 57 (99) | 61 | 55 | 72 | 86 [75, 97] | 70.0 | 2.1 [1.3, 4] | 11 / 9 / 20 | 36 | 59 |
| CubeHandover | 2M | 20 (98) | 15 | 0 | 25 | 61 [36, 89] | 62.5 | 11.0 [4.3, 619] | 30 / 8 / 2 | 53 | 49 |
| CubeHandover | 2.4M cool | 36 (98) | 30 | 0 | 42 | 72 [56, 91] | 65.0 | 5.9 [2.8, 38] | 23 / 10 / 7 | 52 | 52 |
| CubeHandover | 6M | 58 (98) | 40 | 0 | 68 | 100 [98, 100] | 62.5 | 1.4 [1.2, 2] | 13 / 22 / 5 | 54 | 100 |
| CubeHandover | 6M fin | 59 (98) | 42 | 15 | 65 | 99 [91, 100] | 75.0 | 2.0 [1.7, 3] | 14 / 18 / 8 | 71 | 97 |
| CubeHandover | 12M | 68 (98) | 50 | 25 | 70 | 98 [91, 100] | 70.0 | 1.4 [1.1, 2] | 12 / 16 / 12 | 50 | 93 |
| BookShelf | 2M | 14 (98) | 9 | 50 | 15 | 43 [20, 73] | 62.5 | 42.1 [7.1, >10^6] | 34 / 5 / 1 | 56 | 33 |
| BookShelf | 2.4M cool | 26 (96) | 20 | 50 | 35 | 86 [55, 96] | 70.0 | 5.4 [3.8, 41] | 26 / 12 / 2 | 65 | 82 |
| BookShelf | 6M | 25 (95) | 31 | 32 | 50 | 87 [69, 97] | 50.0 | 2.3 [1.8, 3] | 20 / 15 / 5 | 40 | 81 |
| BookShelf | 6M fin | 42 (96) | 35 | 48 | 57 | 99 [85, 100] | 72.5 | 2.7 [2.3, 4] | 17 / 18 / 5 | 71 | 99 |
| BookShelf | 12M | 30 (97) | 29 | 40 | 45 | 82 [62, 97] | 52.5 | 2.6 [1.9, 5] | 22 / 13 / 5 | 55 | 72 |
| StackTwoBlocks | 2M | 5 (100) | 2 | 8 | 5 | 33 [3, 47] | 15.0 | 4.1 [2.6, >10^6] | 38 / 2 / 0 | 13 | 33 |
| StackTwoBlocks | 2.4M cool | 27 (99) | 21 | 18 | 40 | 94 [77, 97] | 10.0 | 1.0 [1.0, 1] | 24 / 15 / 1 | 4 | 94 |
| StackTwoBlocks | 6M | 37 (99) | 20 | 22 | 35 | 88 [66, 98] | 47.5 | 2.0 [1.5, 3] | 26 / 12 / 2 | 42 | 81 |
| StackTwoBlocks | 6M fin | 39 (99) | 21 | 25 | 35 | 81 [60, 97] | 47.5 | 1.9 [1.4, 3] | 26 / 11 / 3 | 42 | 68 |
| StackTwoBlocks | 12M | 48 (97) | 34 | 35 | 52 | 93 [81, 100] | 42.5 | 1.0 [1.0, 1] | 19 / 15 / 6 | 42 | 86 |
