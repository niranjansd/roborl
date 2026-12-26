<!-- Exported from the lab notebook tab "Next size: micro16 five-checkpoint RL test" (2026-12-26). Figures are in fig/roadmap/next_size/; the code in ../../roadmap/next_size/, the tables in ../../roadmap/results/next_size/, the RL runs in ../dsrl/dsrl4t_*/. -->

# Next size: micro16 five-checkpoint RL test

**Does a bigger model help, before and after RL?** *24 Dec 2026.* **The size test is finished**: 40 RL runs on each model. The follow-up, a robot-pretrained action expert ("option B"), is running and has its own tab, "Pretrained action expert (option B)".

## The question

Our small robot policy, **nano**, controls two simulated arms on 8 tasks. It is a vision-language-action model (VLA): a frozen pretrained vision-language model reads three camera images and the task instruction, and a trained **action expert** turns those features into the next 30 actions.
- **Step 1, imitation.** The action expert is trained by supervised learning on 5.7 hours of demonstrations. In robotics this is called behaviour cloning, **BC**.
- **Step 2, RL.** The BC model stays frozen. RL then learns, per task, how to steer it.

The question: **does the next size up, micro16, do better, before and after RL?** micro16 was trained exactly like nano, and the same RL was run on it.

## Words used here

| Term | Meaning |
|---|---|
| Action expert | The trained part of the model: a flow-matching network that turns random noise into an action chunk (30 actions for both arms, 1.5 s at 20 Hz) in 10 steps, conditioned on the frozen model's features |
| BC model | The action expert after imitation training. "Samples" counts the training examples it saw, each one frame with its 30 actions. 2M samples is about 5 passes over the 411k demonstration frames |
| DSRL | The RL used here ("diffusion steering", Wagenmaker et al. 2025). The BC model is frozen; a small RL policy learns which starting noise to feed the action expert, so the actions it produces succeed more often |
| Scene | One randomised start of a task (object positions and so on), fixed by a seed, so both models can face identical scenes |
| Success | The simulator's own check that the task is done (e.g. the book is on the shelf) before the episode's step limit |
| Attempt | One RL training episode, on a fresh random scene |
| Test | The current RL policy tried once on each of 40 fixed scenes of a task, every 500 attempts. Both models get the same 40 scenes |
| Best test | The highest of a run's tests: 3 per task, 6 on LiftTray, which gets 3,000 attempts. The earlier tabs report this, so it is kept here |
| Cell | One task × one BC model. Each model has one RL run per cell: 8 tasks × 5 BC models = 40 cells |
| Points | Percentage points of success |

## The answer

![Mean success over the 8 tasks for nano (blue) and micro16 (orange), before RL and after RL, for each of the five BC models](fig/roadmap/next_size/fig_r1_levels.png)

*Figure 1.* Each pair of bars is one BC model; the setup below says what "snapshot" and "own run" mean. The bold numbers are micro16's lead in points.
- **Left:** imitation alone, on 320 scenes (40 per task), the same scenes for both models.
- **Right:** after RL, the mean over the 8 tasks of each run's best test.
- The left and right panels use different scenes, so RL's gain is not the height difference. Figure 3 measures before and after RL on the same scenes.

- **micro16 is about 4 to 5 points better, before RL and after it.**
  - Before RL: +4.1 on average over the five BC models (standard error 1.5; McNemar p 0.009 over all 1,600 paired scenes). A single BC model's gap is only good to about ±7 points.
  - After RL: +5.4 on average over the 40 cells (standard error 1.7; p 0.006).
- **The lead after RL is consistent.** It is positive at every BC model and for every task, though two tasks favour micro16 by only 1 point. It stays at +4.9 to +6.3 whichever test is scored.
- **RL adds about the same to both models,** about 26 points on average. micro16's lead after RL is the lead it already had before RL; RL neither creates it nor erases it.
- **The lead is small next to what RL adds.** RL adds 10 to 45 points, depending on the BC model.
- **For the plan:** at 5.7 hours of demonstrations, one size step is a small, real gain of about 5 points, not a large one. Candidates to test next:
  - a robot-pretrained action expert (option B, running);
  - RL that updates the model's weights rather than only steering its noise.
- **Cost:** $190.23, against $189 estimated.

## What was compared

**The two models.** micro16's frozen part is exactly SmolVLA's: a published 450M-parameter open VLA from Hugging Face, built on SmolVLM2-500M. Its action expert is our own design scaled up, not SmolVLA's; option B tests SmolVLA's.

| Part | nano | micro16 |
|---|---|---|
| Vision encoder (frozen): SigLIP-B/16, 64 tokens per camera | 86M | 86M |
| Connector (frozen): maps image features to the language model's width | 7M | 12M |
| Language model kept (frozen) | 163M: SmolVLM2-256M's 30 layers, width 576 | 205M: SmolVLM2-500M's first 16 of 32 layers, width 960 |
| **Action expert (trained)** | **99M**: 30 layers, width 432 | **148M**: 16 layers, width 720 |
| **Total** | **356M** | **451M** |

**Five BC models per size.** A BC model's quality depends on how long it trained, and on whether its learning rate had finished decaying. Tab "Nano lever study" found that stopping before the learning rate has decayed costs nano 5–7.5 points. So each size was trained five ways, the same for both:

| Label in the figures | Training samples | What it is |
|---|---|---|
| 2M snapshot | 2M | taken partway through the 12M-sample run below, while its learning rate was still high |
| 2.4M own run | 2.4M | the 2M point of the separate 6M run below, then 0.4M more samples while the learning rate decays to its floor |
| 6M snapshot | 6M | the 12M-sample run, halfway |
| 6M own run | 6M | a separate 6M-sample run, its learning rate fully decayed |
| 12M end of run | 12M | the end of the 12M-sample run |

**The 8 tasks:**
- LiftTray;
- PickBook (PickSingleBookFromTable);
- PackBox;
- StackTwoBlocks;
- CubeHandover;
- LiftPot;
- BookShelf (StackSingleBookShelf);
- RotateValve.

**RL.** Each BC model got one DSRL run per task: 1,500 attempts, or 3,000 on LiftTray, with a test every 500 attempts.
- nano's 40 runs come from the earlier per-task RL study on nano: tabs "Reach vs RL per task" and "Why RL differs by task".
- micro16's 40 runs used the same settings, except for longer wall-clock limits per job, so that every run could reach its attempts. Four of nano's runs had stopped on their wall-clock limit, at 1,268 to 1,473 attempts.

**Two ways the BC models are measured.**
1. **The BC evaluation:** 320 scenes (40 per task), each tried once. Figure 1 (left) and Result 1 use it.
2. **Inside each RL run:** as a control, the frozen BC model is also tried on the run's own 40 test scenes twice, once at the start of the run and once at the end (about 80 tries per task). The two should agree, since the BC model does not change. Figure 3's "BC alone" points and the Result 3 table use it. It shares its scenes with the RL tests, so before and after RL can be compared directly.

They are different scenes, so the numbers differ. **On averages the two agree** (micro16 +4.1 and +4.4). **Per BC model they differ by up to 7 points:** a single gap measured on 320 tries is only good to about ±7 points (95% interval).

**Best test is optimistic.** It is the maximum of several tests on the same scenes it is scored on. On average it is 5–6 points above the 1,500-attempt test, by about the same amount for both models. "How sure this is" therefore repeats the comparison with tests that are not selected.

## Result 1. Before RL: about 4 points ahead on average; single BC models are too noisy to rank

| BC model | BC eval: nano | BC eval: micro16 | micro16 − nano (BC eval) | 95% interval, p | micro16 − nano (RL runs' scenes) |
|---|---|---|---|---|---|
| 2M snapshot | 21.9% | 20.3% | −1.6 | −7.3 to +4.2, p 0.67 | +2.8 |
| 2.4M own run | 35.3% | 37.5% | +2.2 | −4.4 to +8.8, p 0.58 | +2.3 |
| 6M snapshot | 41.3% | 48.8% | +7.5 | +0.3 to +14.7, p 0.05 | +0.9 |
| 6M own run | 44.7% | 52.5% | +7.8 | +0.8 to +14.8, p 0.04 | +4.8 |
| 12M end of run | 53.4% | 57.8% | +4.4 | −2.5 to +11.3, p 0.25 | +11.4 |
| **Mean** | | | **+4.1** | | **+4.4** |

The BC eval is paired scene by scene (McNemar test). The last column is from the RL runs' own test scenes, about 80 tries per task.

- **Averaged over the five BC models, micro16 is about 4 points ahead,** and both measurements agree. Pooled over all 1,600 paired scenes of the BC eval: +4.1, standard error 1.5, McNemar p 0.009.
- **At the smallest BC model the two are level** in both measurements.
- **Single BC models cannot be ranked.** The 6M snapshot is +7.5 on one set of scenes and +0.9 on the other; 12M is +4.4 and +11.4. Neither measurement alone says at which training length micro16's lead appears.

## Result 2. After RL: micro16 ends about 5 points higher, at every BC model and on every task

![After RL, micro16 minus nano for each task and BC model, as a heat map with the numbers, with task means on the right and BC-model means at the bottom](fig/roadmap/next_size/fig_r2_tasks.png)

*Figure 2.* Each cell compares one micro16 RL run with the nano RL run on the same task and BC model. Single cells are noisy: one cell's difference has a standard deviation of about 10 points from test noise alone. The signal is in the means at the right and bottom.

- **Over all 40 cells: +5.4 points.** Standard error 1.7; Wilcoxon signed-rank p 0.006. micro16 is higher in 25 cells, lower in 9 and level in 6.
- **Every task mean favours micro16,** from +1.0 (PackBox, RotateValve) to +13.0 (StackTwoBlocks).
- **Every BC-model mean favours micro16,** from +3.1 to +10.0.
- **The largest cells, StackTwoBlocks on the 2M and 2.4M models (+22.5, +32.5), are not explained by nano's runs stopping early.**
  - Those two nano runs did stop early.
  - But at the 1,000-attempt test, when both models had trained equally long, micro16 was already far ahead: 30% vs 2.5%, and 42.5% vs 5%.

## Result 3. RL adds the same to both models, so the gap after RL is the gap it started with

![Mean success over the 8 tasks against RL attempts, nano (blue) and micro16 (orange), one panel per BC model](fig/roadmap/next_size/fig_r3_curves.png)

*Figure 3.* Each point is the mean over the 8 tasks of one test (40 scenes per task); no best-of selection.
- "BC alone" is the BC model on these same scenes, before RL.
- The x-axis stops at 1,500 attempts, the budget every task shares; LiftTray's later tests are not shown.
- For the four nano runs that stopped early, the last point is their final test, at 1,268 to 1,473 attempts.
- These levels sit 5–6 points below Figure 1's after-RL bars, which take each run's best test.

| BC model | RL adds, nano | RL adds, micro16 | micro16's lead before RL | micro16's lead after RL |
|---|---|---|---|---|
| 2M snapshot | +45.0 | +45.3 | +2.8 | +3.1 |
| 2.4M own run | +27.9 | +29.9 | +2.3 | +4.4 |
| 6M snapshot | +18.4 | +23.8 | +0.9 | +6.3 |
| 6M own run | +24.7 | +23.1 | +4.8 | +3.1 |
| 12M end of run | +11.5 | +10.1 | +11.4 | +10.0 |
| **Mean** | **+25.5** | **+26.4** | **+4.4** | **+5.4** |

All on the RL runs' own test scenes. "RL adds" is each run's best test minus the BC model on the same scenes, averaged over the 8 tasks.

- **RL lifts weak BC models far more than strong ones:** about 45 points from the 2M snapshot, about 11 from 12M. So both sizes end at 59–71% from every BC model, as [Why RL differs by task](roadmap-tasks-why.md) found for nano alone.
- **The size gap passes through RL almost unchanged on average:** +4.4 before, +5.4 after. A bigger model gives RL a slightly better place to start; RL does not work better on it.
- **Why micro16 stays at about 69% after RL while nano drops at 12M.**
  - micro16's 12M BC model was already ahead before RL, in both measurements: +4.4 on the BC eval, +11.4 on these scenes. Result 1 explains why those differ.
  - RL kept a lead of +10.
  - A bigger model holding up better after long training is the opposite of what I predicted (P4d below).

## How sure this is

- **The test scored does not matter.** micro16's lead over the 40 cells:
  - best test: +5.4 (p 0.006);
  - the test after 1,500 attempts, or the final test of a run that stopped early: +6.3 (p 0.007);
  - the tests after 1,000 and 1,500 attempts pooled: +5.2 (p 0.012);
  - the mean of the tests at 500, 1,000 and 1,500 attempts: +4.9 (p 0.005).
- **nano's four early-stopped runs do not drive it.** Without those cells: +4.1 (p 0.03) on the best test, +5.1 (p 0.03) on the 1,500-attempt test.
- **No single task drives it.** Leaving out any one task gives +4.3 to +6.0.
- **The p-values above are optimistic.** The 40 cells are not independent: a BC model's 8 cells share one training run, and a task's 5 cells share their 40 test scenes. Coarser counts are safer:
  - all 8 task means are positive (sign test p 0.008);
  - all 5 BC-model means are positive (p 0.06).
- **Run-to-run variation is not measured.** No BC or RL run was repeated with a new seed. The nano lever study found that retraining a BC model moves its score about as much as test noise does: about ±7 points (95% interval) on a paired change.

**In short:** a lead of about 5 points after RL is real at these settings. Its exact size is uncertain by a few points, and single cells say little.

## What I predicted, and how it came out

The predictions were written on 20 Dec, before any micro16 run (that file is kept private). P1 and P4 were registered on the 12M run's three snapshots (2M, 6M, 12M). The two own-run BC models were added later and are shown for reference.

| | Prediction, in plain words | Result | Verdict |
|---|---|---|---|
| P1 | Before RL, micro16 is within ±5 points of nano. Counted as wrong only if it is 7 or more points off at two of the three snapshots. | −1.6, +7.5 and +4.4 (own runs, not part of P1: +2.2, +7.8) | **Stands, by its own rule:** only the 6M snapshot crossed 7. The rule was lenient; on average micro16 is 4 points ahead |
| P2 | After RL, within ±5 points on average. Wrong if 7 or more. | +5.4 | **Failed narrowly:** outside the ±5 predicted, but short of the 7 set as a clear refutation |
| P3 | RL ends within 12 points of "BC's best of 2 tries" in 70% of cells. That is the chance that at least one of two tries of the BC model succeeds; [Why RL differs by task](roadmap-tasks-why.md) found nano's RL ends about there. | micro16: 24 of 40 cells (60%); nano: 22 of 40 | **Failed, for both models alike.** micro16 by BC model: 0 of 8 at 2M, 4 of 8 at 2.4M, then 6, 7 and 7 of 8. From weak BC models RL ends far above BC's best of 2 |
| P4a | After RL, the 2M and 6M snapshots end within 10 points of each other on 6 of 8 tasks | 3 of 8 (nano 4 of 8) | **Failed,** as it does for nano |
| P4b | The 12M model ends below the better of 2M and 6M on LiftTray, PickBook and PackBox | 3 of 3 | **Held** |
| P4c | StackTwoBlocks gets better with more BC training | 37.5% after RL from 2M, 57.5% from 12M | **Held** |
| P4d | The bigger model loses more from long BC training, at 12M | after RL, micro16's 12M is 0.3 points below the mean of its 2M and 6M snapshots; nano's 5.6 below. The difference is 5.3 points (SE 2.0 over the 8 tasks) | **Wrong:** the opposite happened |

**The decision rule (P5), fixed before the runs:**
- If micro16's BC is clearly better (7 or more points at two snapshots), run RL in full. It was run in full anyway, at your request.
- If BC and RL both come out level, size is not the lever at 5.7 hours of demonstrations, and the next step is RL that updates the weights.

The outcome falls between the two: BC is level by P1's rule, and after RL micro16 is about 5 points ahead. My reading: size is a small, real lever, not the main one.

## What it means for the plan

- **micro16 is a better default than nano for new work, but only by about 5 points.** It costs about the same to use:
  - its 40 RL runs cost $140, against about $148 at nano's per-run cost;
  - its BC training is about 9% slower.
- **Do not expect much from a further size step alone.** The one tested step bought about 5 points, against RL's 10 to 45.
- **Option B, finished 24 Dec:** SmolVLA's action expert on micro16's backbone gives no head start from its robot pretraining, and ends 5.9 points ahead of the same expert trained from scratch (63.4% against 57.5%; 95% interval −0.1 to +11.9). Both beat micro16 with its own expert (52.5%). See [Pretrained action expert (option B)](roadmap-option-b.md), which also holds the one decision it raises.
- **Next:** the step the decision rule names, RL that updates the model's weights. The RoboEval winning solution this project studies does that (tabs "RoboEval 0–12").

## Cost of the size test

**$190.23 for 45 jobs,** against $189 estimated on 20 Dec. The jobs were the feature cache, three BC training runs (which produced the five BC models and their evaluations), one evaluation job, and the 40 RL runs:
- $37.37: the feature cache, BC training and evaluations. The feature cache stores the frozen model's image features once, so training never reruns the vision encoder;
- $140.37: the 40 RL runs;
- $12.49: 30 submissions that never got a machine; AWS had no capacity on 22–23 Dec. They are counted from submission to failure, an upper bound; no machine ran.

---

## Appendix A. Every cell after RL

Each run's best 40-scene test, in %, as nano / micro16:

| Task | 2M snapshot | 2.4M own run | 6M snapshot | 6M own run | 12M end of run |
|---|---|---|---|---|---|
| LiftTray | 92.5 / 97.5 | 95.0 / 95.0 | 97.5 / 92.5 | 95.0 / 97.5 | 80.0 / 90.0 |
| PickBook | 80.0 / 70.0 | 87.5 / 82.5 | 65.0 / 82.5 | 77.5 / 77.5 | 62.5 / 77.5 |
| PackBox | 80.0 / 67.5 | 60.0 / 62.5 | 45.0 / 52.5 | 50.0 / 52.5 | 42.5 / 47.5 |
| StackTwoBlocks | 15.0ᵃ / 37.5 | 10.0ᵇ / 42.5 | 47.5 / 40.0 | 47.5 / 50.0 | 42.5 / 57.5 |
| CubeHandover | 62.5 / 67.5 | 65.0 / 57.5 | 62.5 / 80.0 | 75.0 / 80.0 | 70.0 / 85.0 |
| LiftPot | 75.0 / 95.0 | 60.0 / 72.5 | 70.0 / 70.0 | 65.0 / 80.0 | 52.5 / 67.5 |
| BookShelf | 62.5 / 57.5 | 70.0 / 82.5 | 50.0 / 70.0 | 72.5 / 57.5 | 52.5 / 52.5 |
| RotateValve | 62.5ᶜ / 62.5 | 72.5 / 60.0 | 67.5 / 67.5 | 60.0ᵈ / 72.5 | 70.0 / 75.0 |
| **Mean of 8** | **66.3 / 69.4** | **65.0 / 69.4** | **63.1 / 69.4** | **67.8 / 70.9** | **59.1 / 69.1** |

nano's run stopped on its wall-clock limit at ᵃ 1,268, ᵇ 1,312, ᶜ 1,303 and ᵈ 1,473 attempts. The gaps quoted elsewhere are computed from unrounded means, so they can differ from these rounded means by 0.1.

## Appendix B. Method details

- **BC training:** the same demonstrations, recipe and seed for both sizes, on the cached image features. Peak learning rate 1e-4, cosine decay to the same floor, batch 64.
- **BC evaluation:** 40 scenes per task, the same for both sizes, so differences are paired scene by scene. McNemar test, with the 95% interval from the paired standard error.
- **RL:** our fourth DSRL configuration ("v4"), with nano's settings throughout.
  - Critic: the RL value estimate is trained on observed returns ("Monte Carlo") and is an ensemble of 10 networks.
  - Steering: the noise the RL policy chooses is limited to a root-mean-square of 0.5, so it stays near the noise the BC model was trained with.
  - Updates: 5 learning updates per simulator step.
  - Step limits per episode: 200 steps on LiftTray and LiftPot, 300 on PickBook, 800 on BookShelf, 400 on the other four tasks.
  - micro16's wall-clock limits per job were longer than nano's. A job is billed only for the time it uses.
- **Tests:** differences between cells use the Wilcoxon signed-rank test, with zero differences dropped.
- **Files:**
  - the scorer, `roadmap/next_size/compare.py`, which also reproduces the earlier write-ups' nano numbers exactly;
  - this write-up's extra analyses, `roadmap/next_size/analysis_full.py`;
  - the figures, `roadmap/next_size/fig_report.py`;
  - the job scripts, `roadmap/next_size/jobs/` (`submit_*.sh` submit the BC and RL jobs, `due.sh` decided what was
    due as checkpoints landed, `sync_*.sh` copy results back);
  - the tables, `roadmap/results/next_size/` (`compare_cells.csv`: one row per task × BC model × size;
    `curves.csv`: success against RL attempts; `compare.json`, `analysis_full.json`: the scored predictions and tests);
  - the raw records: BC training in `results/training/micro16_*/`, BC evaluations in `results/eval/micro16_*/`, RL
    runs in `results/dsrl/dsrl4t_*_m16_*/` (micro16) and `results/dsrl/dsrl4t_*/`, `results/dsrl/dsrl4_*/` (nano);
  - the predictions were written before any run and are kept private.

## Appendix C. Timeline

- **20 Dec:** you asked for the five-BC-model test at the next size. The plan, the cost estimate ($189) and the predictions were written. The micro16 feature cache was built ($3.37).
- **22 Dec:** you approved the full 40-cell test, and the cap went to $565. The 12M BC run trained from 07:35 that day until early on 23 Dec.
  - I found that micro16's action expert is not SmolVLA's, so a test of SmolVLA's pretrained expert would need new code. The options went back to you.
- **22–23 Dec:** AWS had no free GPU machines for long stretches; 30 submissions failed to start, 19 of them at once on 23 Dec. My job checker missed this for 8 hours; it was fixed, and every job was resubmitted.
- **24 Dec, 04:57 UTC:** the last micro16 RL run ended.
- **24 Dec:** you chose option B. It runs from 09:29 UTC; see its tab.
