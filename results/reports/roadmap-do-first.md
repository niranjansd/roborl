<!-- Exported from the lab notebook tab "RoboRL roadmap · do-first results" (2026-12-14). Figures are in fig/roadmap/; the per-episode records in ../eval/roadmap_b12_*/; the analysis code and tables in ../../roadmap/. -->

# Why does more imitation training leave RL less to gain? Six hypotheses tested (2026-12-13)

## The question

We train a robot policy in two stages:
1. **Imitation (BC):** the policy learns to copy human demonstrations.
2. **RL:** a small extra network, the **RL controller**, learns by trial and error to steer that policy towards success.

Earlier this month (experiment E2) we ran RL on three copies of the same imitation model, saved after 2, 6 and 12 million training examples. On the tray-lifting task, RL ended at:
- **92.5%** for the 2M model;
- **92.5%** for the 6M model;
- **74%** for the 12M model.

The longest-trained model, which is the best one before RL, ended worst after RL.

This round tested six hypotheses about why, and about what RL actually does. Each section below states one hypothesis and then gives its test, results, analysis and conclusion. Other findings come at the end.

## Words used in this report

| Term | Meaning |
|---|---|
| **The 2M, 6M and 12M models** | The same imitation model, saved after 2, 6 and 12 million training examples. Same data, same settings; only training length differs. |
| **Noise** | The model turns a random input, the noise, into a 1.5 s arm movement. A different noise gives a different movement. Without RL the noise is drawn at random. |
| **BC try** | One attempt at the task with random noise: the imitation model alone. |
| **RL controller** | A small network that looks at the situation and chooses the noise, instead of drawing it at random. This is the only way RL changes the robot's behaviour: the imitation model itself is never changed. |
| **Small noise (the RL controller's limit)** | The RL controller may only choose noise at most half the size of a typical random draw. This keeps the movements realistic. |
| **Scene** | One random layout of the lifting task (tray position etc.). |
| **Situation** | One moment of a demonstration or a try: a camera image plus the robot's pose. |
| **Spread** | Draw 4 random movements for the same situation and measure how far apart the hands end up after 0.4 s, in mm. Large spread means the model is unsure; small spread means it is confident. |
| **Unseen demos** | Demonstrations the model never trained on. "Training demos" are ones it did train on. |

**The yardstick: spread.** Spread falls steadily with training (35 → 23 → 13 mm for 2M / 6M / 12M). Across 16 imitation models it predicts imitation success almost perfectly: rank correlation −0.95, where −1 would be perfect. It is free to compute. So any new measurement is only interesting if it tells us something spread does not. In particular, RL's result is the same for 2M and 6M and lower for 12M, a pattern spread cannot produce because it changes at every step.

## The six hypotheses at a glance

| # | Hypothesis | Verdict |
|---|---|---|
| H1 | Longer training leaves fewer distinct movements to choose from | **No.** Training mostly removes jitter, not alternatives |
| H2 | Longer training moves demonstrated movements out of the RL controller's reach on new situations | **Weak yes.** Reachable unseen demos: 50% → 56% → 25%, on only 16 demos |
| H3 | In the 12M model, the choice of noise stops mattering just before the lift, so the RL controller cannot steer there | **Yes, by two independent tests** |
| H4 | If good noises can be told from bad ones by looking at the noise alone, RL has an easy job | **No support.** The measurement is too noisy |
| H5 | RL only picks the best of what imitation already does | **True for 12M** (RL ≈ best of 2 imitation tries), **mostly for 6M** (best of 5), **false for 2M** (RL beats best of 10) |
| H6 | An RL controller trained on one model works on the others | **Only from less-trained to more-trained models** |

![Only two cheap measurements match RL's result: same at 2M and 6M, lower at 12M](fig/roadmap/fig_overview.png)

The figure puts RL's final success (top left) next to each cheap measurement on the same three models.
- Two measurements share RL's pattern (same at 2M and 6M, lower at 12M): reachable unseen demos (H2) and the variety of outcomes just before the lift (H3).
- Spread and distinct movements fall at every step. Noise predictability rises.
- Every panel has only three points, and the intervals are wide.

---

## H1 · Longer training leaves fewer distinct movements to choose from

**The idea.** A less-trained model might propose several clearly different ways to act in a situation, for example approaching the left handle or the right one. A more-trained model might commit to one. The RL controller can only choose among what the model proposes, so fewer alternatives would mean less room for RL.

**The test.**
- **Data:** 48 situations from demonstrations (8 tasks; half unseen in training). For each situation, each model produced 32 movements from random noise.
- **Counting:** we counted the clearly separate groups among those 32 movements. A single wide cloud of similar movements counts as one, so jitter does not inflate the count.
- **Models:** 21 in all; the main comparison uses the 16 that plan 1.5 s movements.

**Results.**

![Training cuts the spread 35 → 21 → 12 mm, but distinct movements only 1.50 → 1.29 → 1.19 per situation](fig/roadmap/fig_i1_vs_training.png)

| Model | Spread, this test (mm) | Spread, E1's larger measurement (mm) | Distinct movements per situation | Situations with 2 or more |
|---|---:|---:|---:|---:|
| 2M | 34.6 | 34.9 | 1.50 | 31% |
| 6M | 20.8 | 22.6 | 1.29 | 19% |
| 12M | 11.6 | 13.0 | 1.19 | 15% |

The two spread columns measure the same thing on different samples: this test uses 32 movements in each of 24 situations; E1 used 4 movements in each of 1,024. They agree to within 2 mm.

- Spread falls about 3× (35 → 21 → 12 mm for 2M / 6M / 12M), but distinct movements fall only from 1.50 to 1.29 to 1.19. Most situations have a single movement at every training length.
- The count falls at every step, like spread. It cannot explain why 2M and 6M end equal after RL.
- **As a predictor of imitation success:** rank correlation −0.76 across the 16 models. Once spread is accounted for, it adds nothing (extra correlation 0.00).

**Conclusion: not supported.** Longer training mostly tightens the scatter around the same movement; it rarely removes an alternative. Distinct movements will not be used as a predictor.

---

## H2 · Longer training moves demonstrated movements out of the RL controller's reach on new situations

**The idea.** The RL controller can only use small noise. If, in a situation the model has not seen, the right movement needs a large noise, the controller cannot get there. Longer training might make the model better on its training demos but more rigid elsewhere, like overfitting.

**The test.**
- **Data:** 24 demo situations, 16 unseen in training and 8 from training.
- **The search:** for each situation and model, we searched for a small noise (within the RL controller's limit) that makes the model reproduce the demonstrated 0.4 s movement to within 5 mm and 3°. The search follows gradients for 30 steps from a single start, so it may miss some: the results are a lower bound.
- **Sanity check:** the search must find movements the model itself produced from small noise. It did, in 8 of 8 situations for each of 3 models.

**Results.**

![Unseen demos stay reachable to 6M, then drop (50% → 56% → 25%); training demos rise (75% → 88% → 100%)](fig/roadmap/fig_i1_coverage.png)

| Model | Unseen demos reachable (of 16) | Training demos reachable (of 8) |
|---|---:|---:|
| 2M | 50% (8) | 75% (6) |
| 6M | 56% (9) | 88% (7) |
| 12M | 25% (4) | 100% (8) |

- **Unseen and training demos move in opposite directions.**
  - From 2M to 6M, no unseen demo was lost and 1 was gained.
  - From 6M to 12M, 5 unseen demos became unreachable and none became reachable. That would happen by chance about 6% of the time.
  - We also have a second, shorter training run that stopped at 6 million examples. It shows the same shape on a smaller scale: unseen demos reachable 50% at 1M, 56% at 4M, 38% at 6M; training demos 75% → 88%.
- **This is overfitting seen through the RL controller's eyes.** In E1, longer training lowered the error on training demos and raised it on unseen ones. Here the unseen demos drift out of the region the controller can reach.
- **It has RL's pattern.** Reachable unseen demos are the same at 2M and 6M and lower at 12M, unlike spread.
- **As a predictor of imitation success (not RL):** it adds nothing beyond spread (extra correlation +0.05). That was expected: it measures room for RL, not how well imitation does unaided.

![Neither distinct movements (H1) nor reachability (H2) predicts imitation success better than spread alone](fig/roadmap/fig_i1_beyond_spread.png)

**Conclusion: weakly supported.** The pattern matches RL's, but it rests on 16 unseen demos and three models; the intervals overlap. The next test is cheap: 64 unseen demos and 3 search starts per demo, on the same models plus two others, which takes about 1.5 h on the local CPU.

**My prediction beforehand** ("reachability with small noise stays flat from 2M to 6M and drops at 12M") matches, weakly.

---

## H3 · In the 12M model, the choice of noise stops mattering just before the lift

**The idea.** The RL controller acts only by choosing the noise. In some situations, different noises lead to different outcomes (success or failure). There, choosing well helps. In others, nearly every noise leads to the same outcome, and choosing is useless. If the 12M model has fewer situations of the first kind at the critical moment, RL has nothing to work with there.

**Test A: what different noises lead to, from fixed situations.**
- **Situations:** 12 lifting episodes, each frozen at 3 moments (the start, just before the grasp, just before the lift): 36 situations.
- **Tries:** from an exact copy of each situation, each model played 256 different noises for one 0.4 s step. We recorded which sub-goal each reached.
- **Measures:**
  - how varied the outcomes are across the 256 noises;
  - the number of situations where the noise decides the outcome (at least 5 noises succeed and at least 5 fail).

**Test B: where the tries fail, on 120 new scenes.** For each model, 10 BC tries and 3 RL controller tries per scene. Each failed try is classified by the furthest step it reached: never touched the tray, one hand on it, both hands on it, holding it but not lifted, or lifted and then failed.

**Results, test A.**

![Just before the lift, outcome variety holds to 6M, then drops, like RL's success (92.5% → 92.5% → 73.8%)](fig/roadmap/fig_outcome_vs_spread.png)

| Just before the lift | 2M | 6M | 12M |
|---|---:|---:|---:|
| Situations where the noise decides the outcome (of 12) | 7 | 5 | 2 |
| Variety of outcomes (entropy, bits) | 0.41 | 0.43 | 0.15 |
| Situations where at least 1 of the 256 noises succeeds (of 12) | 8 | 7 | 7 |
| Spread at these situations (mm) | 69 | 40 | 19 |

- **Just before the lift, outcome variety is the same at 2M and 6M and drops at 12M** (0.41 → 0.43 → 0.15). Only the 6M → 12M drop is larger than the measurement's own noise. Spread falls at every step.
- **The number of situations where the noise decides the outcome falls at every step** (7 → 5 → 2 of 12), with the biggest drop at 12M. Neither step on its own is beyond chance with 12 situations. So of the two measures, only outcome variety has RL's same-then-lower pattern.
- **The good movements still exist in the 12M model.** Some noise still succeeds in 8, 7 and 7 of the 12 situations (2M / 6M / 12M), almost unchanged. But the noise decides the outcome in only 7, 5 and 2 of them: in the 12M model nearly all noises lead to the same outcome. The model has become committed.
- **Just before the grasp, the pattern does not hold.** Variety drops from 2M to 6M (1.00 → 0.72 bits) and then stays put (0.67).

**Results, test B.**

![RL fixes 'holding the tray but not lifting it' on the 2M and 6M models, not on 12M](fig/roadmap/fig_b1_stages.png)

Share of all tries that fail at each step, imitation (BC) → RL controller:

| Furthest step reached in a failed try | 2M | 6M | 12M |
|---|---:|---:|---:|
| Never touched the tray | 7% → 0% | 1% → 0% | 2% → 2% |
| One hand on it | 22% → 1% | 11% → 3% | 12% → 4% |
| Both hands on it | 9% → 1% | 6% → 3% | 5% → 4% |
| **Holding it, not lifted** | **22% → 4%** | **22% → 2%** | **17% → 12%** |
| Lifted, then failed | 8% → 0% | 3% → 1% | 3% → 2% |
| **All failures** | 67% → 5% | 43% → 9% | 39% → 24% |

- **On 2M and 6M, RL removes failures at every step, including the lift.**
- **On 12M, RL fixes the grasp but not the lift.** "One hand on it" falls from 12% to 4%, but "holding it, not lifted" only from 17% to 12%. Half of the 12M model's remaining failures happen while it holds the tray.

**Conclusion: supported by two independent tests.** Just before the lift, the 12M model gives the controller little to choose from (test A), and the lift is exactly where RL fails on 12M (test B).

**Caveats:**
- Test A used only 12 situations, all from the 12M model's own episodes.
- Test A used full-size random noise, not the controller's small-noise limit.
- Both tests cover one task.

---

## H4 · If good noises can be told from bad ones by looking at the noise alone, RL has an easy job

**The idea.** The RL controller has to learn which noise works in which situation. If success can be predicted from the noise by a simple rule, that should be easy to learn. If not, the controller has a harder job.

**The test.**
- **Data:** the same situations and 256 noises per situation as in H3's test A.
- **Prediction:** within each situation, a simple classifier predicts from the noise's 420 numbers whether the step succeeds. It is scored from 0.5 (coin flip) to 1 (perfect).
- **Ceiling:** the same prediction made from the movement the noise produces.

**Results.**

![Success is only weakly predictable from the noise (0.58–0.79), and the estimate is limited by sample size](fig/roadmap/fig_vp.png)

| | 2M | 6M | 12M |
|---|---:|---:|---:|
| Just before the grasp, from the noise | 0.68 | 0.66 | 0.65 |
| Just before the lift, from the noise | 0.67 | 0.75 | 0.79 |
| From the movement (ceiling) | 0.96–0.98 | 0.95–0.96 | 0.86–0.99 |

- **The noise predicts success only weakly;** the movement predicts it well.
- **Just before the lift, predictability rises with training.** That is the opposite of RL's result. It also rests on only 7, 5 and 2 situations, because only those had both successes and failures.
- **The measurement is limited by sample size.** With 64, 128 and 256 noises per situation, the score rises 0.56 → 0.64 → 0.72. With 256 examples for 420 numbers, we underestimate how predictable the noise really is.

**Conclusion: no support, and the measurement is not reliable yet.** It will not be used as a predictor unless it is re-measured with about 1,000 noises per situation.

**My prediction beforehand** ("this adds information beyond spread") gets no support.

---

## H5 · RL only picks the best of what imitation already does

**The idea.** RL could be creating new behaviour, or merely making the model's good attempts more frequent. If it only selects, then simply trying the imitation model a few times and keeping the best attempt would match it.

The same question has been asked of language models: Yue et al. (2025) found that the base model, given a few attempts, catches up with the RL-tuned one.

**The test.**
- **Data:** 120 lifting scenes: the 40 from E2 plus 80 never used before. For each model, every scene got 10 BC tries and 3 RL controller tries.
- **Best of k:** a scene counts as solved by "BC, best of k" if any of its first k BC tries succeeds. We compare that with the RL controller's single try.
- **Scenes BC never solved:** we also looked at the scenes where all 10 BC tries failed.

**Results.**

![Taking BC's best of k tries matches RL with k = 2 on 12M, 5 on 6M, and not even 10 on 2M](fig/roadmap/fig_b1_passk.png)

| Model | BC, one try | BC, best of 10 | RL controller, one try | BC tries needed to match RL |
|---|---:|---:|---:|---|
| 2M | 33% | 88% | 95% | more than 10 |
| 6M | 57% | 96% | 91% | 5 |
| 12M | 61% | 97% | 76% | 2 |

![RL solves most scenes that BC never solved in 10 tries](fig/roadmap/fig_b1_sources.png)

| Model | Scenes BC never solved (of 120) | RL controller's success on them |
|---|---:|---:|
| 2M | 15 | 78% (35 of 45 tries; 95% interval 64–87%) |
| 6M | 5 | 73% (11 of 15) |
| 12M | 4 | 92% (11 of 12) |

- **On 12M, RL is worth about 2 imitation tries.** That is consistent with pure selection.
- **On 6M, RL is worth about 5 imitation tries.** That is still within what imitation can do, given a handful of attempts.
- **On 2M, RL beats the best of 10 imitation tries** and solves most scenes imitation never solved.
- **On the never-solved scenes, imitation mostly failed early, on all three models:**

  | Imitation's furthest step on the never-solved scenes | 2M (150 tries) | 6M (50) | 12M (40) |
  |---|---:|---:|---:|
  | Never touched the tray | 28 | 3 | 1 |
  | One hand on it | 59 | 20 | 27 |
  | Both hands on it | 19 | 7 | 4 |
  | Holding it, not lifted | 34 | 13 | 6 |
  | Lifted, then failed | 10 | 7 | 2 |

**Conclusion: true for 12M, mostly true for 6M, false for 2M.** On the 2M model, RL either finds movements that imitation produces less than 1 time in 10, or combines steps in a way imitation does not. This test cannot tell the two apart. A direct search for a successful noise in the failed situations could.

**My prediction beforehand** was wrong. I predicted that most rescues would come at the grasp, and that scenes imitation never solves would be lift failures RL cannot fix. In fact those scenes were mostly grasp failures, and RL fixed most of them.

---

## H6 · An RL controller trained on one model works on the others

**The idea.** The three models came from the same training run and receive exactly the same inputs. If a given noise means roughly the same movement in all three, a controller trained on one should work on the others. If it does not transfer, each model needs its own RL. The swap also shows whether the 12M model or its controller limits the 12M result.

**The test.** Each model's trained RL controller was run, unchanged, on the other two models: 40 scenes × 2 tries per pairing.

**Results.**

![A controller trained on a less-trained model works on a more-trained one, not the reverse](fig/roadmap/fig_b2_swap.png)

"Gain kept" = (swapped controller − BC) / (own controller − BC). 100% means as good as the model's own controller; 0% means no better than imitation alone.

| Controller trained on → run on | Success | Gain kept |
|---|---:|---:|
| 2M → 6M | 92.5% | 97% |
| 2M → 12M | 80% | 121% |
| 6M → 12M | 84% | 142% |
| 6M → 2M | 71% | 62% |
| 12M → 6M | 72.5% | 41% |
| 12M → 2M | 25% | −13% (worse than imitation's 33%) |

Each model's own controller, on the same scenes: 95% (2M), 94% (6M), 76% (12M).

- **Forward works.** Controllers move from less-trained to more-trained models: 97–142% of the gain is kept.
- **Backward fails.** Every pairing in this direction is clearly worse than the model's own controller (each would arise by chance less than 1 time in 500).
- **The 12M model stays lowest whichever controller drives it.** Its best is 84%, against 95% for the 2M model and 94% for the 6M model with their own controllers. The borrowed controllers do slightly better on 12M than its own (80% and 84% against 76%), but that difference is within chance. So it is the 12M model, not just its controller, that limits the result.
- **A possible reason, not tested.** The same noise moves the hands less the longer a model is trained (spread 35, 23 and 13 mm for 2M, 6M and 12M). A controller trained on the 12M model may push too hard when it drives the 2M model. The reverse, a gentle controller on a stiffer model, does little harm.
- **All three controllers use noise of similar size** (84–95% of their limit), so the difference is not about how hard each controller pushes overall.

**Conclusion: supported in one direction only.**

**My prediction beforehand** was wrong in direction. I predicted partial transfer between 2M and 6M and poor transfer to 12M; transfer to 12M is the direction that works.

---

## Other findings

1. **Rerunning the same scene does not always give the same result.**
   - **With no noise at all,** so the input is identical, 1 in 5 reruns flips between success and failure. Many reruns do not even take the same number of steps.
   - **With the same random noise,** results agree barely more often than a completely fresh try would.

   | Rerun of E2's 40 scenes | 2M | 6M | 12M |
   |---|---:|---:|---:|
   | No noise: same result | 33 of 40 | 31 of 40 | 32 of 40 |
   | No noise: same number of steps | 12 of 40 | 16 of 40 | 21 of 40 |
   | Same random noise: same result | 57 of 80 (71%) | 59 of 80 (74%) | 55 of 80 (69%) |
   | Expected if the rerun were a fresh try | 59% | 63% | 64% |

   - The cause is not found yet. Likely suspects are GPU arithmetic that depends on how many scenes share a batch, or the simulator's threading.
   - **Consequence:** labels like "BC never solves this scene" are partly luck. The RL controller's own 3 tries disagree on 9, 17 and 40 of 120 scenes (2M, 6M, 12M). Test A of H3 used exact copies of the simulator state, so it is not affected.
2. **Turning the noise off (zero noise) behaves very differently across models.**
   - 2M: zero noise gives 61%, against 33% for random noise. Turning the noise off already gets almost half of RL's gain.
   - 6M: 49% against 57%.
   - 12M: 43% against 61%. The model's "middle" movement is worse than a random one.
3. **The 12M controller is the least consistent.** Its 3 tries on a scene disagree on 40 of 120 scenes, against 9 for 2M and 17 for 6M.
4. **The setup checks out.**
   - On E2's 40 scenes, the controllers scored 95.8%, 93.3% and 80.0%, against E2's 92.5%, 92.5% and 73.8%.
   - The 80 new scenes give similar rates. RL controller, E2's scenes vs new: 95.8 vs 94.2% (2M), 93.3 vs 89.6% (6M), 80.0 vs 73.3% (12M). Imitation: 33.0 vs 32.4%, 57.8 vs 56.9%, 58.2 vs 62.1%.
   - All 5,520 tries ran with no errors.

## What this adds up to

- **A working story** (a hypothesis to test, not a finding):
  - longer imitation training makes the model more committed;
  - it reproduces its training demos better, but drifts away from demos it has not seen (H2);
  - just before the lift, almost every noise produces the same outcome (H3);
  - the RL controller can only act through the noise, so on the 12M model it fixes the grasp but cannot fix the lift (H3, test B), while on 2M and 6M it fixes both;
  - how much RL adds beyond simply retrying imitation shrinks with training: more than 10 tries' worth on 2M, about 5 on 6M, about 2 on 12M (H5).
- **For the prediction study (filed before any new RL run):**
  - **Keep:** reachability of unseen demos with small noise (H2); outcome variety at critical moments (H3), with the noise-decided count as a secondary measure.
  - **Drop:** distinct movements (H1) and noise predictability (H4).
  - **Yardstick:** spread plus imitation success, unchanged.
- **Every per-scene comparison needs repeats,** because a rerun flips 1 result in 5.

**Cost.** The three cloud jobs cost $4.30 (5,520 tries, about 1.4 h). Everything else ran on the local CPU for free. The project has spent $176.47 of its $250 limit.

## Files

- **Code:** `roadmap/` in this repo:
  - `i2_eval.py`, `jobs/i2_eval.sh`, `plans/`: the 120-scene evaluator, its cloud job and the episode lists;
  - `b12/analyze_b12.py`: H3 test B, H5, H6 and the other findings;
  - `i1/`: H1 and H2;
  - `jac/`: H3 test A and H4;
  - `report/overview.py`: the overview figure.
- **Tables:** `roadmap/results/` (`b12/`, `i1/`, `jac/`, and `i2/` for the evaluator's notes).
- **Raw tries:** `results/eval/roadmap_b12_{2M,6M,12M}/` (one line per episode, plus the plan of every episode) and
  the job logs in `results/logs/jobs/`.
