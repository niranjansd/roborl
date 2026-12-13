# Follow-ups E1–E5 on the nano VLA

**What this page is.**
- Four follow-up studies of the nano VLA:
  - **What it is:** a frozen SmolVLM2-256M plus a 99M-parameter flow-matching action expert, trained by behaviour cloning (BC) on the 3,060 RoboEval demos.
  - **Why the follow-ups:** they answer questions the lever study raised about how imitation training, RL and chunk length interact.
  - **The four studies:**
    - **E1:** why the longest-trained model succeeds most while its held-out loss is worst.
    - **E2:** whether more imitation makes a worse base for RL.
    - **E3:** whether RL over the starting noise is limited by exploration or by what the frozen generator can do.
    - **E5:** how long the predicted action chunk should be.
- The request also asked to "repeat E4" for each chunk length, but there was no E4 in it.
  - We read that as "run the RL test (E2's protocol) and the noise probe (E3's) on each chunk length".
  - The probe is done locally at no cost.
  - The RL runs on each chunk length needed more than the $200 cap. You approved raising it to $250 on 2026-12-12, and they ran that day.
- **Status (2026-12-13, 01:45 UTC): all done.**
  - E1, E2 and E3;
  - E5's imitation half (five trainings, their scores, the noise probe);
  - E5's RL on the 1.5 s, 1 s, 0.5 s and 0.25 s models;
  - all executed-length controls.

**Findings.**
- **E1: held-out flow loss ranks checkpoints backwards. The model gets better by committing, not by becoming more accurate.**
  - Along the 12M-sample run:
    - success goes from 21.9% to 53.4%;
    - held-out loss goes from 0.30 to 0.73;
    - training-frame loss falls from 0.25 to 0.075.
  - The 2M checkpoint is within 0.003 of the run's lowest held-out loss, and it is the run's worst checkpoint.
  - Across all 16 scored checkpoints, the rank correlation between held-out loss and success is +0.90: the higher the loss, the higher the success.
  - **Mechanism:** with more training, the 4 chunks sampled for one frame spread less, from 35 mm apart to 13 mm.
    - The zero-noise chunk, which stands in for the model's typical chunk, does not get closer to the held-out demo: 37.8 → 38.3 mm away.
    - So a random sample lands nearer the demo only because it lands nearer that typical chunk.
  - On held-out demos the model ends up 3× over-confident. Its samples agree with each other far more than with the demo.
    - The flow loss charges for that.
    - Closed-loop control rewards it.
  - **Cross-check, from E2's runs:** replacing the random noise with zero noise gains +15 points for the 2M checkpoint on LiftTray. It gains nothing for the already-committed 12M one.
- **E2: the best imitation checkpoint is not the best base for RL.**
  - RL over the noise lifts LiftTray success:
    - 2M checkpoint: 40% → 92.5%;
    - 6M checkpoint: 64% → 92.5%;
    - 12M checkpoint, best at imitation: 59% → 74%.
  - The 12M checkpoint gains the least, and it never reaches 80% over 3,000 attempts; the other two pass 80% within about 900.
  - The 18.75-point gap at the end is beyond test noise (p = 0.002 on the 80 test episodes). There is one RL run per checkpoint, though, so differences between RL runs are not yet measured.
  - This needed a fix to the RL: the critic is now trained by regression on the returns episodes actually earned (DSRL v4). The bootstrapped critic (v3) rated its own data 2–7× too high, and its policy got worse.
- **E3: the answer depends on the moment.**
  - **Before the grasp, exploration is enough.** In 11 of 12 states, some of 256 random noises grasp within one decision, and on average 43–58% of noises do.
  - **Before the lift, in episodes that failed, the behaviour is mostly missing.** In 4–5 of 6 such states, no noise lifts the tray within one decision. That is a limit of what the generator can express, not of exploration.
  - **More imitation training narrows the fan of trajectories 3×.** The average noise gets better; the best noise does not. That matches E1 and E2.
  - **The raw noise is a poor coordinate for learning.** From the noise alone, a classifier tells good noises from bad only weakly (AUC 0.60–0.67). From the chunk the noise produces, it does so well (AUC 0.94).
- **E5: at 1M samples, every shorter chunk does worse, and there is no intermediate optimum between one action and 1.5 s.**
  - Success by chunk length:

    | Chunk | Success |
    |---|---:|
    | 1.5 s (three trainings) | 19–24% |
    | 1 s | 18.1% |
    | 0.5 s | 15.6% |
    | 0.25 s | 12.8% |
    | 0.1 s | 6.3% |
    | one action (0.05 s) | 6.3% |

  - **Predicted length matters on its own.** Executing the same 2 steps per decision, the model that predicts 0.25 s ahead scores twice the one that predicts 0.1 s (12.8% vs 6.3%).
  - **Short chunks lose on the way in, not at the finish.** On LiftTray, the 0.1 s and one-action models never succeed from the start (0 of 40). Put in the same mid-task states as the 1.5 s model, they finish as often (40–43% vs 45%).
  - **For RL, short chunks mean small decisions.** One decision's chance of reaching the next sub-goal falls from about 50% (1–1.5 s chunks) to 0–2% at pre-grasp (0.25 s and shorter). Episodes need 4–9× more decisions.
  - So the hypothesis's cost is real: a heavier exploration and credit-assignment job. Its benefit, more flexibility, did not show up in imitation.
- **E5's RL half: RL lifts the 1 s and 0.5 s models to 90% and 95% on LiftTray. The 0.25 s model learns far more slowly and ends at 55%.**
  - **Results.** BC alone scores 15–33%. After RL (last two tests, 80 episodes each): 71% (1.5 s), 90% (1 s), 95% (0.5 s) and 55% (0.25 s).
  - **0.5 s.** It starts slower than 1 s and 1.5 s (72.5% after 1,000 attempts, against 85–90%) but ends highest. The 0.5 s and 1 s results differ by less than the test noise.
  - **1.5 s: the test policy dropped, not the learning.** Its training attempts still succeed about 86–90% at the end. Its tests peaked at 90%, then fell to 65% and 77.5%. One run per length, so this may be run-to-run variation; E2's 2M run on a 1.5 s model held 92.5%.
  - **0.25 s: slower, and lower at the end.** It reaches 80% training success after 2,286 attempts, against 780–1,043 for the longer chunks. Its last two tests average 55%, well below 1 s and 0.5 s (p < 10⁻⁶). Its attempts still take about 65 decisions at the end, against 10–21.
  - **Controls: predicting further ahead is what helps, not replanning less often.**
    - When every model replans every 0.1 s, the 0.5–1.5 s models score 17–21% on the 320 scenes, the 0.25 s model 13% and the 0.1 s model 6%.
    - Replanning more often than designed moves a model by −6 to +4 points, within scoring noise.

## Setup

| | |
|---|---|
| **Policy** | Frozen SmolVLM2-256M reads 3 camera images and the instruction. A trained 99M-parameter action expert turns 10 Euler steps of flow matching into a chunk of H actions: 14 numbers per action (two hands: move, turn, gripper). The default chunk is H = 30 steps at 20 Hz (1.5 s); the robot executes the first 8 actions (one **decision**), then the policy looks again. |
| **Noise** | Each chunk starts from Gaussian noise of the chunk's shape (30 × 14 = 420 numbers). The same observation with a different noise gives a different chunk. |
| **Training data** | 388,443 training frames from 2,907 demos; 19,655 held-out frames (every 20th demo, 153 demos). One **sample** = one frame with the actions that followed it; **1M samples = 2.6 passes** over the training frames. |
| **Runs** | The **12M run**: one training run of 12M samples (30.9 passes). Its learning rate warms up to 1e-4 and then follows a cosine to 2.5e-6 at 12M. Checkpoints were saved at 2, 4, 6, 8 and 10M, so those are mid-schedule. The **6M run** (E(b)) is the same recipe with a 6M-sample schedule; checkpoints at 1–5M. **E(a)** is the same recipe with a 1M-sample schedule. |
| **Benchmark test** | 320 simulated scenes: 8 tasks × 40 object layouts, the same scenes for every checkpoint. **Success** = the task's official success flag within its time limit. One score has a 95% interval of about ±5 points. |
| **RL test (DSRL)** | LiftTray only. The BC policy is frozen; an actor network chooses the starting noise for each decision, and a critic network predicts the return. Each run gets 3,000 training attempts and is tested every 500 attempts on 40 fixed scenes. The BC policy alone (random noise) is tested before and after on the same scenes. |

## E1 · Behaviour-cloning loss vs task success

**Question.** Why does the 12M-sample model succeed most while its held-out flow-matching loss is the worst? We scored the mid-schedule checkpoints of the 12M run (2, 4, 6, 8, 10M) and of the 6M run (1–5M) on the same 320 scenes as every other model, with the same seeds and inference settings. Then we took the loss apart offline on the local CPU: by noise level, on training vs held-out frames, and through sampled chunks.

**The lowest-loss checkpoint is the 2M one, and it is the worst.** The 12M run's logged held-out loss is lowest at 2.25M samples (0.304). The 2M checkpoint is at 0.306. The 6M run's minimum is at 1.5M (0.301); its 2M checkpoint is at 0.304. So the 2M checkpoints stand in for "the minimum-validation-loss checkpoint" without retraining.

![Task success along each run. Every checkpoint of both runs, and every run whose schedule finished, on the same 320 scenes](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e1/fig_a_success_vs_samples.png)

| 12M run at | 2M | 4M | 6M | 8M | 10M | 12M (end) |
|---|---:|---:|---:|---:|---:|---:|
| success (320 scenes) | **21.9%** | 41.3% | 41.3% | 52.5% | 50.3% | **53.4%** |
| held-out flow loss | **0.303** | 0.338 | 0.409 | 0.531 | 0.662 | **0.729** |
| training-frame flow loss | 0.247 | 0.180 | 0.135 | 0.102 | 0.083 | 0.075 |

The 6M run tells the same story: success 14.1% → 44.7% while held-out loss goes 0.307 → 0.441.

![Success against held-out flow loss: higher loss, more success](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e1/fig_b_success_vs_loss.png)

**The expert memorises its demos.**
- Training-frame loss falls at every noise level, while held-out loss rises. At 12M the two differ ×9.7.
- To a supervised-learning eye this is textbook overfitting. Yet task success keeps rising, so the useful question is which part of the loss grows.

![Training loss falls while held-out loss rises](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e1/fig_d4_train_vs_heldout.png)

**The rise sits at mid noise levels.**
- Flow matching trains on a mix of the true chunk and noise: noise level t = 1 is pure noise, t = 0 is the clean chunk.
- From 2M to 12M, held-out loss grows ×4.6 at t = 0.45, but only ×1.15 at t = 0.95 and ×0.89 at t = 0.05.
- t between 0.2 and 0.8 carries 87% of the rise.
- So the model's job when given pure noise (predict an average chunk) is unchanged. What gets worse is denoising a half-noised held-out chunk: the model pulls it toward chunks it has memorised.

![Held-out loss by noise level rises in the middle; training loss falls everywhere](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e1/fig_d1_loss_by_t.png)

**Why success still rises: the samples commit.**
- For 1,024 held-out frames, we sampled 4 chunks each, plus the zero-noise chunk, and measured hand positions at step 8, the end of one decision.
- From 2M to 12M:
  - the 4 samples' spread falls from 34.9 to 13.0 mm;
  - the zero-noise chunk's error to the demo stays flat, 37.8 → 38.3 mm;
  - a random sample's error falls from 45.2 to 39.4 mm.
- All of that fall comes from samples collapsing onto the model's typical chunk. That chunk never gets closer to the held-out demos.

![Error of a sample falls only because the spread falls](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e1/fig_d5_error_vs_spread.png)

- **Calibration.** On training demos, the demo sits like one more sample: the error/spread ratio is 1.17 → 1.05. On held-out demos the ratio climbs 1.29 → 3.04.
- **The energy score agrees.** This proper scoring rule for the sampled distribution worsens 27.7 → 32.9, in line with the flow loss.
- So as a model of the distribution of human demos, the 12M checkpoint really is worse. It is also more decisive, and decisiveness is what a closed-loop controller needs. Successive chunks agree, so the robot doesn't dither between ways of doing the task.

![Which offline number orders checkpoints by success](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e1/fig_e_success_predictors.png)

- **Rank correlations with success** over the 16 checkpoints:

  | Measure | Rank correlation |
  |---|---:|
  | sample spread | −0.95 |
  | training-frame loss | −0.95 |
  | a sampled chunk's error | −0.90 |
  | held-out loss | +0.90 (backwards) |
  | zero-noise chunk's error | +0.32 |
  | best-of-4 error | +0.38 |

  - Nearly everything moves with training length, so these correlations alone don't prove the mechanism.
- **Two interventions point the same way.**
  - **Temperature 0.3 in the lever study.** Shrinking the starting noise lifted the 6M run's final checkpoint from 44.7% to 52.2%, close to the 12M run's 53.4%.
  - **Zero noise in E2's tests.** Using zero noise instead of random noise:
    - helps the uncommitted 2M checkpoint: +15 points on LiftTray (80 paired episodes; zero noise wins 24 scenes, random noise 12);
    - does nothing at 6M (−1);
    - slightly hurts at 12M (−7.5).

**What we learn.**
- Held-out flow loss is not a usable stand-in for closed-loop success here. The two objectives genuinely diverge:
  - the loss rewards matching the spread of human demos;
  - control rewards a consistent, committed sample.
- **Cheap checks that would confirm it** (about $6 each, not run):
  - score the 2M checkpoint at temperature 0 or 0.3 on all 320 scenes;
  - score the 12M checkpoint at temperature 1.5.

## E2 · Behaviour-cloning quality vs RL adaptability

**Question.** Can more imitation training constrain later RL?

**Design.**
- We froze three checkpoints of the 12M run and trained DSRL on each, independently:
  - 2M, early (the lowest held-out loss);
  - 6M, middle;
  - 12M, late (the best BC model).
- DSRL is RL over the flow's starting noise: an actor network picks the noise, the frozen policy turns it into a chunk.
- Each run: LiftTray, 3,000 training attempts, tested every 500 attempts on 40 fixed scenes.

**The first attempt failed, and the fix is what made E2 answerable.**
- **DSRL v3:**
  - clipped critic targets;
  - an ensemble of 10 critics, with the actor scored by mean − 1 standard deviation;
  - a budget on how far the noise may move.
- The critic still learns by **bootstrapping**: its target is the reward plus its own estimate of the next state's value. Its errors compound.
- We compared its value of the replayed data with the returns those attempts actually earned. It ran 2–7× too high, and its test success fell (2M: 40% → 0%).
- **DSRL v4** changes one thing: it trains the critic by plain regression on the observed return-to-go of each transition (Monte-Carlo targets).
  - In supervised terms, the critic becomes a regression model of "how much reward followed this noise from this state".
  - Its mean prediction on its data now matches the observed returns (bias 0.000).
  - The actor's predicted value of its own choices (about 2.8) matches what its tests returned (about 3.0).
  - The price: the actor improves one step on the data-collecting policy instead of fully optimising. That was enough here.

![v3's bootstrapped critic overrates its data and its actor degrades; v4's Monte-Carlo critic is calibrated](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e2/fig_e2_v3_vs_v4.png)

![Test success every 500 attempts, and rolling success of the training attempts](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e2/fig_e2_curves.png)

| Checkpoint | BC alone, all 8 tasks (320) | BC alone, LiftTray (DSRL's 40 scenes, tested before and after: 80) | Attempts to 80% rolling success | BC + DSRL, last two tests (80) | Gain |
|---|---:|---:|---:|---:|---:|
| 2M (early) | 21.9% | 40.0% | 811 | **92.5%** | +52.5 |
| 6M (middle) | 41.3% | 63.8% | 886 | **92.5%** | +28.8 |
| 12M (late, best BC) | 53.4% | 58.8% | never (plateau ≈ 77%) | **73.8%** | +15.0 |

![BC success rises with training length; success after DSRL does not](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e2/fig_e2_bc_vs_rl.png)

**Reading it.**
- **Starting point.** The three checkpoints begin within about 25 points of each other on LiftTray.
- **End point.** The two earlier ones end at 92.5%; the late one plateaus near 75% in both test and training success.
- **Significance.** 74 vs 59 successes out of 80 is beyond test noise (p = 0.002, two-proportion test).
- **Caveat: one RL run per checkpoint.** Some of that gap could be differences between RL runs, which these three runs cannot measure.
- **E3 supplies the mechanism.** The late checkpoint's chunks fan out 3× less, so the noise has less to choose from; its best available noise is no better than the early checkpoint's.
- **BC alone on LiftTray is measured twice, on the same 40 scenes (seeds 200000–039).** The 320-scene benchmark scored 37.5%, 50% and 55% with one noise draw. DSRL's tests scored 40%, 63.8% and 58.8% with two draws. The gaps come from the noise drawn and are within test noise. (Corrected 2026-12-12: an earlier version said the two used different scene sets.)

**What we learn.** On this task, the best standalone BC model is not the best foundation for RL. Imitation past the point where the samples commit trades away the variety RL needs. The early and middle checkpoints adapt equally well; whether the optimum lies between them would take more RL runs.

## E3 · The noise-to-action map

**Question.** Is DSRL limited by exploration, or by what the frozen flow can express?

**Design.** All local on the CPU, $0.
- **States:** 12 LiftTray episodes recorded by the 12M checkpoint (6 successes, 6 failures), at three moments:
  - the start;
  - just before the grippers close (pre-grasp);
  - just before the lift (pre-lift).
- **Replay:** each state was replayed exactly from the recording. All 108 states reproduce the recording bit for bit.
- **Probe:** from each state and checkpoint, the same 256 seeded noises (plus zero) are decoded. Each chunk is executed from that exact state, as a forked copy of the simulator.
- **Measured:**
  - the spread of the resulting trajectories;
  - whether one decision (8 steps) reaches the next sub-goal: grasp, or tray lifted 5 cm;
  - how outcomes respond to small noise perturbations;
  - for 4 noises per state, the rest of the episode run closed-loop.

![The 256 noises' fingertip paths from one pre-grasp state, for the three checkpoints: the later checkpoints fan out less](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e3/fig_paths_pregrasp_topview.png)

![Spread after one decision, and what one decision achieves on average vs at best](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e3/fig_e3_fan.png)

- **The fan narrows 3× with more imitation.**
  - Spread after one decision: pre-grasp 40.7 → 24.8 → 13.2 mm; pre-lift 68.5 → 39.6 → 18.8 mm (2M → 6M → 12M).
  - The average noise's chance of reaching the next sub-goal in one decision rises: pre-grasp 43% → 58%, pre-lift 36% → 56%.
  - The best of 256 does not rise: pre-grasp 11/12 states throughout; pre-lift 8/12 → 7/12 → 7/12.
  - More imitation moves probability onto good chunks the generator could already make. It doesn't add new ones, and it removes some variety.

![Where episodes fail (pre-lift), almost no noise lifts the tray](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e3/fig_e3_failed.png)

- **Exploration vs expressivity, state by state.**
  - **Pre-grasp: exploration suffices.** In recorded failures, 5 of 6 states have a noise that grasps within one decision, and on average a third to a half of noises do.
  - **Pre-lift in failed episodes: the behaviour is mostly missing.** In 4 of 6 states at 2M, and 5 of 6 at 6M and 12M, none of the 256 noises lifts the tray within one decision.
  - The full 30-step chunk does no better: the best-of-256 share is the same.
  - For those states, RL over the noise cannot help. The fix would have to come from the generator, or from more decisions earlier in the episode.

![One decision matters, but the noise is a poor handle on it](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e3/fig_e3_signal.png)

- **One decision matters.**
  - When the first noise's chunk reached the sub-goal, the episode then succeeded 86% of the time at pre-lift, against 6% when it didn't.
  - At pre-grasp: 71% vs 33%.
- **The raw noise is a poor coordinate.**
  - Among noises of the same state, a classifier predicts "reaches the sub-goal in one decision" with AUC 0.60–0.67 from the noise, but 0.94 from the executed chunk.
  - The chunk moves smoothly with the noise. At pre-grasp, the outcome flips for 5% of noises once a random perturbation reaches 30% of the noise's size; for the 12M checkpoint, at 10%.
  - So good noises do not sit in a region that is simple to describe in noise space.
  - A critic that sees the noise has a weak signal to learn from. A critic that sees the chunk, as in the "noise-aliased" DSRL variant, would see a strong one. That is a cheap next step.

**What we learn.**
- Where the policy can already succeed, useful behaviour sits inside the frozen generator and is easy to find: DSRL's gains in E2 come from there.
- Where it fails late (the lift), the behaviour is effectively out of reach for a one-decision change.
- More imitation narrows the reachable set without raising its ceiling.

## E5 · Action chunk size as motor tokenisation

**Question.** Is there a time scale at which imitation learns reusable motor pieces and RL learns to compose them? The hypothesis: shorter chunks compose more flexibly but make exploration and credit assignment harder.

**Design.**
- **Control rate:** fixed at 20 Hz.
- **Predicted chunk length H:**
  - 1 s (20 steps);
  - 0.5 s (10);
  - 0.25 s (5);
  - 0.1 s (2);
  - one action (0.05 s, i.e. no chunking; our reading of "0 seconds").
  - The existing 1.5 s models (H = 30) are the reference.
- **Training:** E(a)'s recipe exactly (1M samples, cosine schedule, seed 0); only H changes. The targets are the first H steps of the cached 30-step chunks.
- **Predicted vs executed length:** each model executes half its chunk before replanning (k = 10, 5, 2, 2, 1), as Diffusion Policy does; the 1.5 s reference executes 8.
- **Controls (done 2026-12-12):** holding the executed length fixed at k = 2 while H varies; see "E5 · RL and controls by chunk length".

![Success by chunk length](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_success.png)

| Predicted chunk | Executes before replanning | Success (320 scenes) | Policy calls per episode | Held-out position error at step min(8, H) | At the chunk's last step |
|---|---|---:|---:|---:|---:|
| 1.5 s (H = 30), 3 trainings | 8 (0.4 s) | 19.4 / 21.6 / 24.4% | 42 | 44 mm | 86 mm |
| 1 s (H = 20) | 10 (0.5 s) | 18.1% | 34 | 45 mm | 74 mm |
| 0.5 s (H = 10) | 5 (0.25 s) | 15.6% | 69 | 45 mm | 53 mm |
| 0.25 s (H = 5) | 2 (0.1 s) | 12.8% | 179 | 33 mm | 33 mm |
| 0.1 s (H = 2) | 2 (0.1 s) | 6.3% | 180 | 15 mm | 15 mm |
| one action (H = 1) | 1 (0.05 s) | 6.3% | 376 | 7.6 mm | 7.6 mm |

![Offline error by chunk length, and decisions per episode](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_offline.png)

**Results.**
- **Per-step accuracy doesn't depend on chunk length.** Position error at step 8 is the same for H = 30, 20 and 10 (44–45 mm). Shorter chunks score lower error only because they predict less far ahead.
- **Held-out flow loss rises as chunks get shorter:** 0.30 (H = 30) → 0.58 (H = 1). That is not a quality signal; it is a different task (no neighbouring steps to lean on), and E1 already showed the loss is a poor guide.
- **Success falls steadily as the chunk shortens:** 18.1% at 1 s, 15.6% at 0.5 s, 12.8% at 0.25 s, and 6.3% at both 0.1 s and one action, against the reference's 19–24% at 1.5 s.
  - **Caveat: one training per length.** One step on its own is within run-to-run noise (about 7 points).
  - **The trend over six lengths is not noise:** from 1.5 s to 0.1 s it drops 15 points.
  - **Most tasks follow it** (figure below). LiftTray and RotateValve fall hardest: from 28% and 31% at 1.5 s to 0–8% at 0.1 s and one action. PackBox is the exception; it holds at 15–23% down to 0.1 s.
- **Predicted vs executed length.** The 0.25 s and 0.1 s models both execute 2 steps before replanning, so they differ only in how far they predict.
  - Predicting further ahead doubles success (12.8% vs 6.3%).
  - In imitation, the longer prediction acts as a useful auxiliary target even when most of it is thrown away.
  - The planned controls (all lengths at k = 2) would separate the two effects fully.

![Per-task success by chunk length](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_per_task.png)

**The RL side (probe).**
- We ran the E3 probe on each chunk-length model, each at its own executed length k:
  - the same 36 states;
  - 128 noises each;
  - the 1.5 s model trained on the same 1M samples as reference.
- **What one decision can change shrinks with k.** At pre-grasp, the 128 noises put the hands:
  - 44 mm apart after one decision of the 1.5 s model;
  - 60 mm after one decision of the 1 s model (10 steps);
  - 17–20 mm after one 2-step decision;
  - 11 mm after one action.
- **Per unit time, diversity is not higher.** After the first step (0.05 s), every model's noises spread 9–11 mm.
- **One decision's chance of reaching the next sub-goal collapses:**

  | Chunk | Pre-grasp | Pre-lift |
  |---|---:|---:|
  | 1 s | 53% | 42% |
  | 1.5 s | 47% | 37% |
  | 0.5 s | 18% | 32% |
  | 0.25 s | 2% | 13% |
  | 0.1 s | 2% | 16% |
  | one action | 0% | 4% |

  - Whatever a short-chunk agent achieves, it achieves through long sequences of decisions. An RL agent must learn to credit across those.
- So a shorter chunk hands RL many more, smaller decisions without more variety per second: the exploration and credit-assignment burden the hypothesis predicted.

![What one decision can change, by chunk length](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_probe_reach.png)

**Closed loop from the same states.** Each model took over at 12 of the states, 6 pre-grasp and 6 pre-lift: 4 first noises × 2 continuation seeds, run to the end of the episode.
- **Every chunk length finishes about as often:** 40–57%, with no trend (±13 points per model).
  - Yet from the start of the episode, the 0.1 s and one-action models never complete LiftTray (0 of 40); the 1.5 s models do in 28%.
  - So the short chunks lose in getting to the grasp. Once there, they can finish.
  - A likely reason, not tested here: the usual case for chunking, that a short-horizon policy can switch between demonstrated ways of approaching from one decision to the next.
- **They need up to 9× more decisions to do it:** 7 for the 1.5 s chunk, 27–31 at 2 steps, 61 at one action.
- **How much of the outcome the first decision sets is too small to measure** at any length with this design (4 noises × 2 seeds per state). The variance it explains is within ±0.03 of zero for every model.

![Continuations from the same states](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_probe_outcome.png)

## E5 · RL and controls by chunk length

**What it is.**
- E2's RL test, run on the 1M-sample model of each chunk length:
  - DSRL v4 on LiftTray: 3,000 training attempts, with a test on 40 fixed scenes every 500 attempts.
  - An actor network picks the flow's starting noise. A critic is fitted by regression to the return each attempt actually earned.
- **In supervised terms:** the BC model stays frozen as a generator. RL tunes only the noise fed into it, and learns from reward instead of labels.

**What it measures, and why.**
- E5's imitation half showed that shorter chunks imitate worse.
- The hypothesis also says shorter chunks should compose more flexibly under RL, at the price of more, smaller decisions to assign credit across.
- This test measures which effect wins: how fast, and how far, RL lifts each chunk length.

**What it decides.** The chunk length for our RL recipe, and for the ~100M mini policy of "RoboEval 10". If short chunks do not catch up under RL, keep 1–1.5 s.

**Design.**
- **Models:** the 1M-sample BC models with chunks of:
  - 1.5 s (H = 30; the reference, trained the same way);
  - 1 s;
  - 0.5 s;
  - 0.25 s.
- **Execution:** each model runs half its chunk per decision (k = 8, 10, 5, 2), as in E5.
- **Left out:** the 0.1 s and one-action models.
  - They start at 0 of 40 on LiftTray.
  - The probe showed that one of their decisions reaches the next sub-goal only 0–2% of the time.
- **Same discount per second.** A decision lasts k steps, so the discount per decision is 0.99^(k/8), which is E2's value at k = 8.
  - The end of an attempt's 200-step budget is then discounted by the same 0.78 for every length.
  - Only the chunk length changes.
- **Everything else** is E2's v4 setup: a 10-critic ensemble, Monte-Carlo critic targets and the noise budget.

![RL by chunk length: tests every 500 attempts, and rolling training success](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_rl_curves.png)

| Chunk | Steps run per decision | BC alone (80 tests) | Tests after 500 / 1,000 / 1,500 / 2,000 / 2,500 / 3,000 attempts (%) | BC + DSRL, last two tests (80) | Attempts to 80% rolling success | Decisions per attempt (first 200 → last 200) |
|---|---:|---:|---|---:|---:|---|
| 1.5 s | 8 | 28.8% [20, 40] | 75 / 85 / 90 / 87.5 / 65 / 77.5 | **71.3%** [61, 80] | 788 | 21 → 12 |
| 1 s | 10 | 32.5% [23, 43] | 57.5 / 90 / 92.5 / 92.5 / 85 / 95 | **90.0%** [82, 95] | 780 | 17 → 10 |
| 0.5 s | 5 | 20.0% [13, 30] | 50 / 72.5 / 97.5 / 92.5 / 95 / 95 | **95.0%** [88, 98] | 1,043 | 36 → 21 |
| 0.25 s | 2 | 14.9% [8, 25] (74 tests) | 2.5 / 30 / 57.5 / 65 / 50 / 60 (the last after 2,698) | **55.0%** [44, 65] | 2,286 | 98 → 65 |

- **BC alone** pools the random-noise tests before RL (round 0) and after it (round 6): the same 40 scenes, with fresh noise. The two draws differ by up to 20 points (1 s: 22.5% then 42.5%).
- **Brackets** are 95% intervals.
- **The 0.25 s run stopped at 2,698 attempts.** Its attempts take 65–98 decisions, so the job's 15 h limit came before 3,000. Its final test ran after 2,698 attempts. The limit also cut that test's BC-alone half at 34 of 40 episodes, so its BC-alone figure pools 74. Anyscale marks the job failed for that reason; every other record is complete.

![Success after RL, and the decisions per attempt that RL must assign credit across](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_rl_summary.png)

**Results.**
- **RL lifts every chunk length, by 40–75 points.** The 1 s and 0.5 s models end at 90% and 95%, like E2's 2M and 6M checkpoints (92.5%).
- **1 s and 0.5 s end level.** 72 vs 76 of 80 is within test noise.
- **0.5 s is slower early and catches up.**
  - It reaches 80% rolling success at 1,043 attempts, against about 785 for the longer chunks.
  - It sits 13–18 points behind after 1,000 attempts, then is level or ahead from 1,500 on.
- **The 1.5 s run ends lower, at 71%. Its deterministic test policy dropped; the learning did not.**
  - Its training attempts, which use the stochastic actor, still succeed about 86–90% at the end.
  - Its tests went 90 → 87.5 → 65 → 77.5%.
  - The end gap to 1 s (57 vs 72 of 80) is beyond test noise (p ≈ 0.003). But there is one RL run per length, and E2's run on another 1.5 s model held 92.5%.
  - **Read it as run-to-run variation until a second seed says otherwise.**
- **0.25 s learns, but slowly, and ends lowest.**
  - It reaches 80% rolling training success at 2,286 attempts, about 2–3× later than the longer chunks.
  - Its tests went 2.5 → 30 → 57.5 → 65 → 50 → 60%. The last two average 55% [44, 65]: 44 of 80, against 72 (1 s) and 76 (0.5 s); p < 10⁻⁶ for both.
  - Its training attempts (stochastic actor) end at 84% success over the last 200, well above its deterministic tests. The 1.5 s run shows the same gap (training 86%, tests 65–77.5%). In the 1 s and 0.5 s runs the tests keep up with training (training 92% and 98.5%, tests 85–95%).
  - Decisions per attempt fall as it learns (98 → 65), but stay 3–6× the longer chunks' 10–21.
- **The hypothesis, at 1M samples:** shorter chunks did not compose better under RL. The 0.5 s model matches 1 s at the end, at the price of a slower start. At 0.25 s the credit-assignment cost dominates: 3–6× more decisions per attempt, 2–3× more attempts to reach 80% training success, and a lower end point (55%).
- **An aside from the baseline round:** zero noise (each model's "typical" chunk) scores:
  - 25% for 1.5 s;
  - 50% for 1 s;
  - 0% for both 0.5 s and 0.25 s.
  - For short chunks, the typical chunk on its own fails every time. Not yet explained.

**Executed-length controls (done).**
- E5's design changes two things at once: how far a model predicts (H) and how often it replans (k).
- The controls:
  - hold k at 2 steps (0.1 s) for every H;
  - also run the 0.1 s model at k = 1;
  - score on the usual 320 scenes (8 tasks × 40).

![Executed-length controls: success by predicted length at a fixed replanning rate](/api/file?path=/home/lebeast/data/learnrl/reports/followups/e5/fig_e5_controls.png)

| Predicts | Success, replanning as designed (k) | Success, replanning every 0.1 s (k = 2) | Change |
|---|---:|---:|---:|
| 1.5 s | 24.4% (k = 8) | 18.4% | −6.0 |
| 1 s | 18.1% (k = 10) | 20.6% | +2.5 |
| 0.5 s | 15.6% (k = 5) | 16.6% | +0.9 |
| 0.25 s | 12.8% (k = 2) | 12.8% | (same run) |
| 0.1 s | 6.3% (k = 2) | 6.3%; **10.3% at k = 1** | +4.1 (k = 1) |
| one action | 6.3% (k = 1) | — | — |

- **Predicting further ahead is what helps.** When every model replans every 0.1 s:
  - the 0.5–1.5 s models score 17–21%;
  - the 0.25 s model 13%;
  - the 0.1 s model 6%.
  - The gap between 1 s and 0.1 s (14 points) is beyond the scoring noise (±6.6 on a paired change).
- **How often a model replans barely matters.**
  - Replanning more often than designed changes a model by −6 to +4 points. Every one of those changes is within noise, and they point both ways.
  - The interim reading ("about a third of the drop comes from replanning more often") rested on the 1.5 s model alone. It does not hold up.
- So E5's imitation result is about **prediction length**:
  - a model trained to predict 0.5 s or more acts better even when only its first 0.1 s is used;
  - one trained on 0.1 s does not, however often it replans.
  - Caveat: one training and one score per cell.

## What it adds up to

- **Imitation and RL want different things from the generator.**
  - Behaviour cloning, run long, makes the generator commit (E1). That is good for control on its own, but it narrows the set of behaviours RL can choose from (E3), so the most-imitated model adapts least (E2).
  - The useful stopping point for BC-as-RL-base is earlier than the best BC score, and held-out flow loss does not mark it.
  - The sample spread does mark the transition, and it is cheap to measure offline.
- **The two limits are both real.** Where the policy almost works, the good behaviour is inside the generator, and DSRL finds it (pre-grasp, E2's gains). Where the policy fails late, the generator cannot produce what is needed in one decision; no noise search fixes that.
- **The noise is an awkward action space for RL.** Near-unpredictable from the noise, easy from the chunk (E3). A critic over the chunk, or DSRL's noise-aliased variant, is the natural next step.
- **As motor "tokens", longer chunks win at this scale (E5).**
  - From 1.5 s down to one action, imitation gets steadily worse, and the loss is in reaching the critical states, not in finishing from them.
  - One RL decision gets steadily weaker, and episodes need up to 9× more of them.
  - The tokenisation analogy holds in one respect: predicting a longer chunk helps even when only its start is used, much as predicting more future tokens shapes a language model's representation.
  - The hoped-for compositional benefit of short chunks did not show at 1M samples. Under RL, 0.5 s ends level with 1 s (95% vs 90%) after a slower start; 0.25 s ends at 55%, with 3–6× more decisions per attempt.
  - With the replanning rate held fixed, predicting further still helps (17–21% for 0.5–1.5 s, 6% for 0.1 s): the gain is in what the model learns, not in how often it replans.
  - Whether a longer chunk than 1.5 s, or more training, changes this is open.

## Next (decisions for you)

1. **Decided 2026-12-12: the total cloud cap went from $200 to $250** for a reduced E5 RL phase and the executed-length controls.
   - **Six jobs:**
     - RL on the 1.5 s, 1 s, 0.5 s and 0.25 s models;
     - the k = 2 controls;
     - the 0.1 s model at k = 1.
   - **Status:** all six ended; five by 18:06 UTC on 2026-12-12, the 0.25 s RL run at 01:29 UTC on 2026-12-13.
   - **Cost:** $49.80 at worst-case caps; $39.47 measured (39.2 GPU-hours).
   - **The cap:** the guard counts worst-case caps, so it stands at $246.95 of $250 and nothing new can be submitted.
   - **One job beyond the proposal:** the 1.5 s RL run (about $4). It gives the RL comparison a reference trained the same way; E2's RL ran on checkpoints from the 12M run.
2. **Optional, about $6 each:**
   - the temperature checks in E1 (2M checkpoint at temperature 0.3; 12M at 1.5);
   - a second RL run on the 12M and 2M checkpoints, to measure differences between RL runs in E2;
   - a second RL run on the 1.5 s E5 model, to tell whether its late drop (90% → 71%) is run-to-run variation.

## Cost, provenance, files

- **Cloud jobs (Anyscale, one L4 GPU each)** for these follow-ups:

  | Experiment | Jobs | Capped at | Actual |
  |---|---|---:|---:|
  | E1 evals | 2 | $10.26 | about $8.0 |
  | E2 DSRL v3 | 3 | $19.92 | about $13.4 |
  | E2 DSRL v4 | 3 | $15.39 | about $11.3 |
  | E5 | 5 | $27.99 | about $21.5 |
  | E5 RL + controls | 6 | $49.80 | $39.5 |

- **Local work:** E1's offline analysis, E3 and the E5 probe ran on the local CPU, at no cloud cost.
- **Code** (repo `roborl`):
  - `vla/dsrl.py` (v3/v4 flags);
  - `vla/model.py`, `vla/train.py` (`--horizon`);
  - `vla/noise_probe.py`, `vla/noise_probe_server.py`;
  - `anyscale/jobs/eval_many.sh`, `anyscale/jobs/train_eval.sh` (`EVAL_REPLANS`);
  - `reports/followups/` (plan, analysis and figure scripts per experiment).
- **Records:** `results/eval/` (the scores), `results/dsrl/` (the RL runs) and `results/training/` (the E5 runs).
  - The E5 RL runs are `results/dsrl/dsrl5_h30`, `_h20`, `_h10` and `_h5`, all final.
  - The E5 RL and control figures come from `reports/followups/e5/plots_e5_rl.py`; `sync_e5.sh` pulls the runs and redraws them.
