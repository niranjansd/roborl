<!-- Exported from the lab notebook tab "Nano lever study" (last edited 2026-12-06). Figures are in fig/; the training and eval records behind them are in ../training, ../eval, ../dsrl, ../levers and ../logs. -->

# Nano lever study

**What this page is.**
- We trained a small robot policy, the **nano VLA**, by imitation: it copies human demonstrations. "Nano" because only 99M parameters are trained. We then scored it in a simulator on 8 two-arm manipulation tasks. Depending on how it was trained, it succeeds on 14–53% of test scenes.
- The 1st-place solution of the RoboEval challenge scores ~100% on the same tasks. It uses π0.5, a 2.8B-parameter model pretrained on real robot data. We are not trying to close that gap here.
- The goal is to learn what each piece of the recipe is worth. We change one choice at a time (a **lever**: the learning-rate schedule, training length, data mix, RL, how the policy is run, …), retrain or re-run, and measure how far task success moves.
- **Status (2026-11-29, 10:30 UTC).**
  - Done: the 12M-sample run reported at 09:53 UTC with 53.4% success, our best checkpoint, close to where the line through the earlier checkpoints said it would land. With it, all eleven cloud jobs you approved on 2026-11-28 have reported: a higher peak learning rate, a second run of the 1st-place data mix (E(c)), a second RL attempt (DSRL v2), seven run-time settings on E(b) (6M samples, 44.7%), and the 12M run. Fifteen checkpoints are now scored on the same 320 test scenes.
  - Running: nothing.
  - Four decisions are waiting for you, at the end of "Next".

**Findings so far.**
- **Training longer is the biggest lever, and it kept paying up to 12M samples.** Success rose from 24.4% at 1M training samples to 44.7% at 6M and 53.4% at 12M, about +8 points per doubling. The 12M run landed within scoring noise of the line fitted before it ran (50–52%). Its gain over E(b), +8.8 points, is just beyond scoring noise, and about half of it comes from one task, CubeHandover.
- **The peak learning rate is at or near its best at 1e-4.** At 1M samples, 3.3× lower (3e-5) scored 14.4%, 7.4 points below the baseline recipe's three-run mean of 21.8% (10.0 below E(a)); 3× higher (3e-4) scored 21.6%, level with that mean.
- **One run-time setting may add +7.5 points to E(b): noise temperature 0.3 (scaling down the random noise the action generator starts from), 44.7% → 52.2%.** It is the only one of seven whose 95% interval excludes zero, and only just (p = 0.053), so it waits for a re-score on new scenes. Acting faster, replanning more or less often, more or fewer flow steps and a higher gripper-close threshold show no measurable effect.
- **Weight averaging, weight decay and the 1st-place data mix show no measurable effect at 1M.** The data mix's two runs average +3.5 over the baseline recipe, under the +4.5 bar set before the second run.
- **RL that steers the policy's input noise (DSRL) failed twice on LiftTray.** In v1, the critic (the network that predicts future reward) ran ~125× too high, and the actor chased its errors. In v2 the RL could choose only one 14-number noise vector, repeated over the chunk; that noise pattern alone dropped the frozen policy to 0% before any learning.
- **Three runs of the baseline recipe scored 24.4%, 21.6% and 19.4%.** They differ from each other no more than two scorings of one checkpoint do.

## Setup: the policy, the data, the test

![How the policy is built, trained and run. Only the green action expert is trained; the image features are computed once and cached](fig/_v/fig_pilot_pipeline.d24451a6e9.png)

| | |
|---|---|
| **Policy** | A frozen, pretrained vision-language model (SmolVLM2-256M: an image encoder, a connector and a 135M language model) reads 3 camera images and the task instruction. A trained 99M-parameter "action expert" turns that into the next 30 actions. Each action is 14 numbers: per hand, a move (3) and a turn (3), plus one open/close command per gripper. |
| **How it generates actions** | Flow matching, the continuous cousin of diffusion. It starts from random noise and refines it into an action chunk in 10 steps. The same observation with different noise gives different, equally plausible chunks. |
| **Training data** | 3,060 human demos of the 8 tasks, 411,158 frames at 20 Hz. Each demo's last frame has no actions after it and is dropped (3,060 frames). Of the rest, 388,443 frames train; 19,655 frames (every 20th demo, 153 demos) are held out. |
| **Training sample** | One frame (3 images + joint state) with the 30 actions that followed it, drawn at random with replacement. 1M samples = 2.6 passes over the training frames. |
| **Optimiser** | AdamW, batch 64. The learning rate warms up over 1,000 steps to 1e-4, then follows a cosine down to 2.5e-6 at the run's last sample. 1M samples cost ~$2.5 on one L4 GPU, including the test. |
| **Test** | 320 simulated scenes: 8 tasks × 40 random object layouts (position and rotation). Every checkpoint gets the same 320 scenes. The policy runs closed-loop: it predicts 30 actions, executes 8, looks again. |
| **Score** | **Success**: the task's official success flag, within its time limit. **Stage progress**: the fraction of the task's sub-goals reached, a finer signal. |
| **Comparison** | Every checkpoint is compared with one baseline, E(a), on the scenes both played. The paired difference gets a 95% interval from resampling scenes. |

**The 320 scenes are our validation set.** Every choice on this page is made on them, so to a supervised reader they are a validation set, not a held-out test. The re-score on new scenes proposed in "Next" (decision 1) would be the first held-out check. The 12M run is less exposed than most: it was one pre-planned run, not the best of several tries.

## The checkpoints compared

| Name | What it is | What comparing it with E(a) isolates |
|---|---|---|
| **E(a), the baseline** | 1M samples (2.6 passes); the learning-rate schedule ends at 1M | The reference: the cheapest fully trained model |
| **Pilot at 1M** | Our first run was set for 3M samples. This is its checkpoint at 1M, with the learning rate still 78% of peak | Same samples in the same order as E(a); only the learning-rate schedule differs. Isolates **finishing the schedule** |
| **2.4M (cooldown)** | E(b)'s checkpoint at 2M samples, trained 0.4M more while its learning rate decays to the floor: 2.4M samples (6.2 passes) in all | Training length, with the schedule finished |
| **Pilot at 3M** | The pilot run at its end: 3M samples (7.7 passes), schedule finished | Training length, with the schedule finished |
| **4.8M (cooldown)** | The same from E(b)'s 4M checkpoint: 4.8M samples (12.4 passes) | Training length, with the schedule finished |
| **E(b)** | 6M samples (15.4 passes), schedule set for 6M and finished | Training length, with the schedule finished |
| **12M run** | 12M samples (30.9 passes), schedule set for 12M and finished. E(b)'s recipe and seed, peak learning rate 1e-4 | Training length, with the schedule finished |
| **E(a) again, new seed** | E(a)'s recipe with a different random seed (new initial weights, new sample order) | **Training noise**: how far two runs of one recipe land apart |
| **E(a) again, same seed** | E(a)'s recipe and seed again. Only the GPU's nondeterministic arithmetic differs | Training noise from the GPU alone |
| **EMA of weights** | The same-seed run above, scored with a running average of its weights (each step, 0.1% new weights) instead of its last weights | Does **averaging** help on top of a finished schedule? |
| **Peak lr 3e-5** | E(a) with a 3.3× lower peak learning rate (and floor), the π0 family's value at our batch size | Is our **learning rate** of 1e-4 too high? |
| **Peak lr 3e-4** | E(a) with a 3× higher peak learning rate; the floor is scaled with it (7.5e-6, 2.5% of peak) | Is our learning rate **too low**? |
| **Weight decay 0.5** | E(a) with AdamW weight decay 0.5 instead of 0 | Does **regularising the weights** help? |
| **E(c)** | E(a), but with the 1st-place solution's way of sampling the data. Three changes: (1) the test's layout type, random position and rotation, gets 2× sampling weight, which raises its share of samples from 29.6% to 45.7%; (2) the tasks are balanced; (3) the frames after a demo succeeded are dropped (10.6% of frames) | Does **which data** the model sees matter at this scale? |
| **E(c) again, new seed** | E(c)'s recipe with a different seed | Is E(c)'s result the data mix or one lucky run? |

Why the cooldowns: E(b)'s checkpoints at 2M and 4M were saved partway down its cosine, with the learning rate at 77% and 27% of peak. Scored as they are, they would mix training length with an unfinished schedule, which the pilot at 1M shows costs 7.5 points. A short branch that decays the learning rate gives a finished model at each length, for ~$1.6–2.5 each instead of a new run from scratch.

## Result: training longer kept paying up to 12M samples (+29.1 points); stopping mid-schedule cost 7.5

![Task success of each checkpoint on the same 320 test scenes, with each one's change against the baseline](fig/_v/fig_headline.b13855f2b0.png)

**How to read it.** Each column is one trained checkpoint, ordered by training length; the dashed line is the baseline, E(a). The number above a column is that checkpoint minus the baseline, so a column below the line carries a minus sign and a column above it a plus sign.
- **Left column:** the same data in the same order as the baseline, but the learning rate was never decayed. Stopping mid-schedule costs 7.5 points.
- **Purple columns:** every one has its learning rate decayed to the floor, and each is trained longer than the baseline. Success climbs with training: from the baseline's 24.4% at 1M to 33–35% at 2.4–3M, 39.1% at 4.8M, 44.7% at 6M and 53.4% at 12M.

Where each checkpoint sits on its learning-rate schedule:

![The learning-rate schedules and the point where each checkpoint was taken](fig/_v/fig_schedules.9bc499f381.png)

| Checkpoint | Samples (passes) | Success [95% interval] | Change vs E(a) [95% interval] | Scenes only it / only E(a) solved | p | Stage progress change |
|---|---|---|---|---|---|---|
| **12M run** | 12M (30.9) | 53.4% [48, 59] | **+29.1 [+22.5, +35.6]** | 125 / 32 | <0.001 | +25.7 [+20.8, +30.5] |
| **E(b)** | 6M (15.4) | 44.7% [39, 50] | **+20.3 [+14.1, +26.6]** | 96 / 31 | <0.001 | +20.4 [+15.6, +25.1] |
| 4.8M (cooldown) | 4.8M (12.4) | 39.1% [34, 45] | **+14.7 [+8.4, +20.9]** | 84 / 37 | <0.001 | +18.1 [+13.9, +22.3] |
| 2.4M (cooldown) | 2.4M (6.2) | 35.3% [30, 41] | **+10.9 [+4.7, +17.2]** | 73 / 38 | 0.001 | +13.1 [+8.3, +17.7] |
| Pilot at 3M | 3M (7.7) | 33.1% [28, 38] | **+8.8 [+2.8, +15.0]** | 68 / 40 | 0.009 | +10.4 [+5.4, +15.2] |
| **E(a), baseline** | 1M (2.6) | **24.4% [20, 29]** | – | – | – | – |
| Pilot at 1M | 1M (2.6) | 16.9% [13, 21] | **−7.5 [−12.8, −2.2]** | 31 / 55 | 0.013 | −5.7 [−10.0, −1.5] |

*All checkpoints are scored on the same 320 scenes.*

### The 12M run: close to the predicted line, and +8.8 over E(b)

![Task success against training samples on a log scale, with the line fitted to the checkpoints up to 6M and extended to 12M before the 12M run](fig/_v/fig_length_curve.59a43c4b69.png)

- **It landed within noise of the line.** The line fitted to the five finished checkpoints up to 6M predicted 50.0% at 12M (51.5% with the baseline recipe's three-run mean as the 1M point). The 12M run scored 53.4%, +3.4 points [−4.0, +10.8] above the line. On the seven tasks other than CubeHandover, the line said 47.4% and the run scored 50.4% (+3.0 [−5.0, +11.1]).
- **Refitted through all six points, the slope is 8.0 points per doubling [6.3, 9.6].** With the three-run mean at 1M it is 8.6; on the seven tasks, 6.3 [4.5, 8.0]. The points sit within 2.9 points of the line (root-mean-square 1.9), about the scoring noise of one 320-scene score.
  - These intervals resample scenes only. They leave out training noise: three runs of one recipe at 1M spread with a standard deviation of 2.5 points. And the six points come from four training runs; two of the points are branches of E(b). So the true uncertainty is wider.
- **Against E(b), the 12M run gains +8.8 points [+1.2, +15.9], p = 0.027** (53.44% − 44.69% before rounding). 89 scenes only it solved, 61 only E(b) did. That is one doubling at about the slope of the line, and just beyond scoring noise. Stage progress rises +5.3 [+0.4, +10.1].
- **About half of that gain is one task.** CubeHandover goes from 17 to 30 of 40 scenes: 13 more successes out of 320 scenes, 4.1 of the 8.8 points. On the other seven tasks, measured on their own 280 scenes, success rises +5.4 points [−2.5, +13.2], p = 0.21: in the line's direction, but not resolved on its own.
- **Per task** (40 scenes each, so only differences of ~20 points count): CubeHandover +32.5 and PackBox +25 (10 → 20 of 40) clear that bar. StackTwoBlocks and StackBookShelf gain +12.5 each and LiftTray +2.5; RotateValve loses 2.5, LiftPot 5 and PickSingleBook 7.5, all within noise.
- **Failures are still mostly time-outs:** 133 of the 12M run's 149 failures ran out of time (E(b): 164 of 177). Successes take a median of 110 steps (E(b): 112).
- **The two checkpoints disagree on 150 of 320 scenes (47%).** E(b) scored again with run-time settings that changed nothing measurable flips 37–43% (section "How big a difference can we trust?"), so most scene-level differences between them are scoring noise.
- **Why peak 1e-4:** the rule written before the learning-rate result was to train 12M at 3e-4 only if it clearly beat 1e-4 at 1M samples: at least 27.6% success (1e-4's three-run mean plus two run-to-run standard deviations) and a held-out position error below 43.8 mm. It scored 21.6%, a tie (section "Changes to the 1M recipe"), so the 12M run kept the recipe of the 1M–6M points and extends their curve.

### The whole curve, 1M to 12M

- **Training longer: about +8 points per doubling of training up to 12M, with no sign yet of levelling off in success.**
  - Before the 12M run, the line through the five finished points up to 6M gained 7.2 points per doubling (8.2 with the baseline recipe's three-run mean of 21.8% as the 1M point, next sections). Those five points sat within 2.6 points of it (root-mean-square 1.8).
  - That is about the scoring noise of a single 320-scene score: 2.0–2.4 points (one standard deviation, from the 26–36% of scenes that flip when one checkpoint is scored twice).
- **The 4.8M checkpoint landed where the line said: 39.1%, against 41% predicted from the other four points** (the prediction and the range 36–46% were written before the run). This is a weak check: 4.8M shares its first 4M samples with E(b).
- **But one task carries much of 4.8M's gain.** It solves 22 of 40 CubeHandover scenes against E(a)'s 1, which alone adds 6.6 points to its +14.7.
  - On the other seven tasks, success at 1M / 2.4M / 3M / 4.8M / 6M / 12M is 27.5 / 36.8 / 33.6 / 36.8 / 45.0 / 50.4%: flat from 2.4M to 4.8M, then up at 6M and 12M.
  - The line through those seven-task points gains 6.3 points per doubling (5.6 through the five points up to 6M), with residuals up to 4 points; each point is ~2 points of noise.
  - So training longer still pays on the other tasks (+17.5 points from 1M to 6M, +22.9 to 12M), but whether the gain is steady or comes in steps is not resolved.
- **E(b)'s gain is not one task.** Without CubeHandover, the task the baseline recipe is unusually bad at (section "Per task"), E(b) is still +17.5 points.
- **The 2.4M and 3M checkpoints agree within noise** (35.3% and 33.1%), though they come from two different runs with two different schedules. That is a first sign that finished checkpoints along one curve are interchangeable however the schedule got there. One pair is not proof.
- **Memorising the demos has not stopped success rising.** E(b)'s held-out loss, logged during training, rose by 45% from its lowest point (0.301 at 1.5M samples) to 0.437 at 6M. Over the same stretch the finished checkpoints improved, from 35.3% at 2.4M through 39.1% at 4.8M to 44.7% at 6M. The 12M run's held-out loss ended 2.4× above its lowest point, at 53.4% success (figure in "Can we pick checkpoints without running the robot?").
- **Finishing the schedule: 7.5 points.** The pilot at 1M and E(a) saw the same 1M samples in the same order (same seed, same sampler); by design only the learning-rate schedule differs. Sharing a seed does not remove training noise (next sections), so this is a comparison of two single runs like the others.
  - The supervised reading carries over: a checkpoint taken mid-cosine is not a finished model; the weights settle in the low-learning-rate tail.
  - On all 320 scenes the interval excludes zero, and the exact test on the 86 scenes where the two disagree gives p = 0.013.
  - Training noise does not change that. Two more runs of E(a)'s recipe landed 2.8 and 5.0 points below E(a), and scenes flipped between runs about as often as between two scorings of one checkpoint (section "How big a difference can we trust?").
  - E(a) is the best of its recipe's three runs, though: they average 21.8%, and the pilot at 1M scored 16.9%. The cost of an unfinished schedule may be nearer 5 points than 7.5.
- **The six training-length points come from four training runs:** E(a), the pilot, E(b) with its two cooldown branches, and the 12M run. The 2.4M and 4.8M checkpoints share E(b)'s first 2M or 4M samples, so they are not independent of E(b). The 12M run shares E(b)'s recipe and seed but not its weights: its learning rate differs from E(b)'s from the end of warm-up on.

## Changes to the 1M recipe: a lower learning rate costs 10 points; nothing else is resolved

![Task success of each change to the 1M recipe against the baseline, on the same 320 test scenes](fig/_v/fig_recipe.89581264ef.png)

Each column is E(a)'s recipe (1M samples, schedule finished) with one change. The first three columns are the same recipe trained three times; the grey band spans them. The EMA column is not a new training run: it is the same-seed run (third column) scored with the running average of its weights. The last two columns are E(c)'s two runs.

![Success on each task for the baseline and each change to its recipe](fig/_v/fig_recipe_by_task.b774da86d2.png)

| Checkpoint | Success [95% interval] | Change vs E(a) [95% interval] | Scenes only it / only E(a) solved | p | Stage progress change |
|---|---|---|---|---|---|
| E(c), 1st-place data mix | 27.5% [23, 33] | +3.1 [−3.1, +9.4] | 58 / 48 | 0.38 | +4.2 [−0.7, +9.1] |
| **E(a), baseline** | **24.4% [20, 29]** | – | – | – | – |
| E(c) again, new seed | 23.1% [19, 28] | −1.2 [−6.9, +4.4] | 41 / 45 | 0.75 | +0.8 [−3.3, +5.1] |
| E(a) again, same seed | 21.6% [17, 26] | −2.8 [−8.1, +2.5] | 34 / 43 | 0.36 | −3.7 [−8.1, +0.8] |
| Peak lr 3e-4 | 21.6% [17, 26] | −2.8 [−8.4, +3.1] | 42 / 51 | 0.41 | +0.2 [−4.3, +4.7] |
| Weight decay 0.5 | 20.6% [17, 25] | −3.8 [−9.4, +1.9] | 38 / 50 | 0.24 | −1.3 [−5.8, +3.2] |
| EMA of weights | 20.0% [16, 25] | −4.4 [−10.0, +1.2] | 37 / 51 | 0.17 | −3.6 [−8.1, +0.8] |
| E(a) again, new seed | 19.4% [15, 24] | −5.0 [−10.6, +0.6] | 37 / 53 | 0.11 | −3.4 [−8.0, +1.2] |
| Peak lr 3e-5 | 14.4% [11, 19] | **−10.0 [−15.3, −4.7]** | 26 / 58 | 0.001 | −9.2 [−13.6, −4.7] |

- **The peak learning rate: 1e-4 sits at or near the best.**
  - 3.3× lower (3e-5, the π0 family's rate at our batch size) scored 14.4%, below all three runs of the baseline recipe (19.4–24.4%): −10.0 against E(a), −7.4 against the three-run mean.
  - 3× higher (3e-4) scored 21.6%, the three-run mean almost exactly (21.8%). Training was stable throughout.
  - Its held-out numbers are the best of the nine finished 1M checkpoints. Its loss, 0.290 against 0.297–0.302 for the baseline recipe's runs, EMA, weight decay and E(c), leads by 0.006, twice the 0.003 spread of the baseline recipe's three runs: a larger step fits the held-out frames better in the same number of steps. Its position error, 43.66 mm against 43.84–44.65, is best by 0.2 mm, far inside the ~1 mm that consecutive measurements of one run move. Success followed neither.
  - In supervised terms: in a step-size sweep at this budget, success is flat from 1e-4 to 3e-4 and falls off steeply below, so 1e-4 sits on the plateau near its low edge. In language models the best learning rate falls as training gets longer (Bjorck et al. 2024, arXiv 2409.19913), so 1e-4 was the safer choice for the 12M run.
  - Our predictions, written before: 3e-5 "within ±5" was wrong; 3e-4 "20–32%, stable" was right.
- **The 1st-place data mix is not adopted.**
  - The second run scored 23.1%, against the first's 27.5%. The two-run mean, 25.3%, beats the baseline recipe's three-run mean by 3.5 points. The bar written before the second run was +4.5 (a new run of at least 25.1%), so uniform sampling stays.
  - Part of E(c)'s CubeHandover edge repeated: 6 of 40 scenes in the second run and 9 in the first, against 1, 1 and 4 for the baseline recipe's three runs. The second run gave back the rest, notably on StackBookShelf (7 → 3 of 40) and RotateValve (16 → 11).
  - The two E(c) runs differ by −4.4 [−10.9, +2.2] and flip 34% of scenes: further apart than any pair of the baseline recipe's runs (24–28%), but within the 26–43% that re-scoring one checkpoint flips.
  - One bias, noted before the run: E(c) was re-run because its first run scored high, so its two-run mean leans high. Even so it misses the bar.
- **Weight averaging shows no measurable gain on top of a finished schedule.**
  - The averaged weights scored 20.0%, against 21.6% for the same run's last weights: −1.6 points [−6.9, +3.8] on the same scenes. This comparison is taken against that run's own last weights, not E(a), because the question is about one run's two sets of weights.
  - The held-out numbers show why. The average beats the last weights early in training (position error 48.9 against 51.3 mm at 0.25M samples). By 1M the two agree within 0.1 mm.
  - With a 0.999 average, the window is the last ~1,000 of 15,625 steps, when the cosine has already brought the learning rate below 4% of peak. The weights barely move there, so the average equals the last weights.
  - The literature predicted this: averaging stands in for decay, and its gain becomes minor once the schedule has decayed (Sanyal et al. 2023, arXiv 2306.03241). Prediction "0 to +3": −1.6 [−6.9, +3.8], an interval that still contains the whole predicted range.
- **Weight decay 0.5 shows no measurable effect at 1M.**
  - It scored 20.6%, inside the baseline recipe's 19.4–24.4%.
  - Its held-out loss, 0.297, met the prediction (no higher than E(a)'s 0.299). But the new-seed run, with no weight decay, reached the same 0.297, so the difference is not resolved.
  - Whether it helps where memorising sets in (past 1.5M samples, when the held-out loss rises) is untested.

## Run-time settings on E(b): only a lower noise temperature moved success (+7.5, not yet confirmed)

![Change in E(b)'s task success with each of seven run-time settings, against its default settings, with the predicted range behind each](fig/_v/fig_testtime.3cda7b7b5c.png)

E(b)'s final checkpoint was scored seven more times on the same 320 scenes, with one run-time setting changed each time and no retraining. Each scoring is paired scene by scene with E(b)'s own scoring at the default settings (44.7%). Like the weight-averaging comparison, it is taken against E(b) at its default settings, not E(a), because the question is about one checkpoint run two ways. Each job's recorded settings were checked: all eight scorings used E(b)'s 6M checkpoint, and each differed from the default in its one setting only.

| Setting (default) | Success [95% interval] | Change vs E(b) [95% interval] | Scenes only it / only E(b) solved | p | Failures that ran out of time | Median steps to succeed | Predicted change |
|---|---|---|---|---|---|---|---|
| Noise temperature 0.3 (1.0) | 52.2% [47, 58] | **+7.5 [+0.6, +14.7]** | 83 / 59 | 0.053 | 144 of 153 | 125 | 0 to +5 |
| Gripper closes above 0.7 (0.5) | 47.2% [42, 53] | +2.5 [−4.4, +9.1] | 66 / 58 | 0.53 | 157 of 169 | 116 | −5 to +2 |
| 5 flow steps (10) | 45.9% [41, 51] | +1.2 [−5.6, +8.1] | 64 / 60 | 0.79 | 160 of 173 | 112 | −3 to +1 |
| Replan every 4 actions (8) | 45.6% [40, 51] | +0.9 [−5.6, +7.5] | 60 / 57 | 0.85 | 158 of 174 | 128 | −4 to +3 |
| **E(b), default settings** | **44.7% [39, 50]** | – | – | – | 164 of 177 | 112 | – |
| Actions played 1.3× faster (1.0×) | 44.7% [39, 50] | +0.0 [−7.2, +6.9] | 68 / 68 | 1.0 | 165 of 177 | 89 | −3 to +6 |
| Replan every 16 actions (8) | 44.7% [39, 50] | +0.0 [−6.9, +6.9] | 64 / 64 | 1.0 | 164 of 177 | 120 | −8 to 0 |
| 20 flow steps (10) | 40.6% [35, 46] | −4.1 [−10.9, +2.8] | 56 / 69 | 0.28 | 178 of 190 | 121 | −1 to +2 |

*A step is one action at 20 Hz, so 112 steps is 5.6 s. Predictions were written at 11:25 UTC, before the jobs started.*

- **Noise temperature 0.3: +7.5 points, the one setting whose interval excludes zero, and only just.**
  - The bootstrap interval clears zero by 0.6 points. The exact test on the 142 scenes where the two scorings disagree gives p = 0.053. The gain is above the predicted 0 to +5.
  - In supervised terms: the flow turns a noise vector into an action chunk, and scaling the noise by 0.3 pulls it toward the centre of its distribution. That trades variety for typical chunks, like sampling a language model at low temperature or the truncation trick in GANs. The 1st place runs at 0.1–0.4.
  - The gain is not uniform across tasks. It is +15 to +25 points on five tasks and +2.5 on LiftPot, but −25 on CubeHandover (17 → 7 of 40 scenes) and −10 on RotateValve. Per-task changes have intervals of ~±20 points. The −25 and +25 (PickSingleBook) exceed that, but with 56 per-task comparisons across the seven settings, a few that size are expected by chance.
  - Stage progress barely moves (+1.2 [−3.7, +6.1]). More scenes finish, but scenes that fail get no further.
  - Not adopted yet. The rule, written before the runs, is that a gain counts only if it shows again on 320 new scenes. With seven settings tried, one false gain by luck alone is ~16% likely (each setting's interval has a 2.5% chance of one; 1 − 0.975⁷ ≈ 16%, if independent; ~30% for an interval excluding zero in either direction). The re-score is decision 1 below.
- **Acting faster does not turn failures into successes.** We expected speed to help because 164 of E(b)'s 177 failures end by running out of time. It did not: at 1.3× speed successes take 89 steps instead of 112, but 68 scenes are gained and 68 lost, and 165 of 177 failures still time out. Running out of time is what getting stuck looks like, not a slow success.
- **Replanning every 4 or every 16 actions changes nothing measurable** (+0.9 and 0.0). How often the policy looks again does not limit it.
- **The number of flow steps does not limit it either.** 5 steps: +1.2; 20 steps: −4.1; both within noise. 5 steps would halve the action expert's share of inference time at no measurable cost.
- **Gripper threshold 0.7: +2.5, within noise.**
- **Predictions:** the measured change fell inside the predicted range for 3 of the 7 settings. Noise temperature landed 2.5 points above its range and 20 flow steps 3.1 below; 5 flow steps and the gripper threshold missed by 0.2 and 0.5 points. None of the misses is beyond scoring noise: every setting's interval overlaps its predicted range.

## Per task: the baseline recipe is unusually bad at one task

![Success on each task for each checkpoint, as a table of numbers shaded by value](fig/_v/fig_levers_by_task.31837a7f07.png)

- **The baseline recipe at 1M almost never passes the object in CubeHandover.**
  - CubeHandover means passing an object from one gripper to the other.
  - E(a) succeeds on 1 of 40 scenes; its recipe's two reruns on 1 and 4 (recipe section's per-task figure).
  - Every longer-trained checkpoint gets 25–75% (the 12M run 75%); the pilot at 1M (schedule not finished) 10%; E(c)'s two runs 22.5% and 15%.
  - E(a) grasps the object with the first hand on 19 of 40 scenes, but the second hand takes it on only 4.
  - Earlier we suspected a one-run fluke. The reruns show it is the recipe.
- **This one task moves every comparison against E(a).** Without it: 12M +22.9 (instead of +29.1), E(b) +17.5 (instead of +20.3), 4.8M +9.3 (instead of +14.7), 2.4M +9.3 (instead of +10.9), pilot at 3M +6.1 (instead of +8.8), E(c) +0.7 (instead of +3.1), pilot at 1M −9.6 (instead of −7.5).
- **E(b) gains by more than 30 points on three tasks**, each large enough to stand on its own 40 scenes: picking a book off a table (7 → 25 of 40 scenes), passing an object between grippers (1 → 17) and moving a book onto a shelf (3 → 16). Its other changes, from 0 to +20 points, are individually within noise or, at +20 (LiftTray), at its edge.
- **Most per-task differences are noise.** With 40 scenes per task, a difference under ~20 points between two cells is not resolved. Read this table as where to look, not as results.

## How big a difference can we trust?

| Noise source | How measured | Size |
|---|---|---|
| **Evaluation**: the policy draws fresh random noise each time it acts | The pilot-3M checkpoint scored twice on the same 160 scenes | 38.8%, then 33.8%. The outcome flipped on 36% of those scenes. With that flip rate, a paired difference on 320 scenes has a 95% interval of about ±7 points (1.96 × √(0.36/320) = 6.6 points) |
| Evaluation, a second checkpoint | The pilot-1M checkpoint scored twice on the same 160 scenes | 16.9%, then 19.4%. The outcome flipped on 26% of those scenes |
| Evaluation at 6M | E(b) re-scored with run-time settings that changed nothing measurable (1.3× speed, replanning every 4 or 16, 5 flow steps) | The outcome flipped on 37–43% of scenes, so the ~±7-point interval holds at 6M too |
| Evaluation, small test set | DSRL's frozen imitation policy, scored twice on 40 LiftTray scenes, in each of the two DSRL runs | 52.5% then 60%; 45% then 60%: re-scoring alone moved 40-scene success by 7.5–15 points |
| **Training**: two runs of the same recipe with different seeds | E(a)'s recipe with a new seed, against E(a) | 19.4% against 24.4%: −5.0 [−10.6, +0.6]. The outcome flipped on 28% of scenes |
| **Training, GPU only**: the same recipe and the same seed | The weight-averaging run's last weights. That run used E(a)'s seed, and keeping an average draws no random numbers, so it repeated E(a) except for the GPU's order of floating-point additions | 21.6% against 24.4%: −2.8 [−8.1, +2.5]. The outcome flipped on 24% of scenes. Both runs start from identical weights (same held-out loss at step 0) and drift apart within the first 0.25M samples |
| Training, the two reruns against each other | New seed against same seed | 19.4% against 21.6%: −2.2 [−7.5, +3.4]. The outcome flipped on 26% of scenes |
| Training, a second recipe | E(c)'s two runs (new seed against the first) | 23.1% against 27.5%: −4.4 [−10.9, +2.2]. The outcome flipped on 34% of scenes |

The pilot's checkpoints were first scored on 20 scenes per task (160 in all), then on 40 per task (320, including those 160). The 320-scene numbers everywhere on this page are the second scoring.

**What the repeated runs show.**
- **Retraining moves scenes as much as re-scoring does, and no more.**
  - Three runs of one recipe: 24.4%, 21.6%, 19.4%. Their standard deviation is 2.5 points. Scoring alone gives about 2.0 points at 1M (from the 26% of scenes that flip when the pilot's 1M checkpoint is scored twice).
  - The three pairs of runs flip 24–28% of scenes, about the 26% that re-scoring a 1M checkpoint flips. E(c)'s two runs flip 34%, inside the range seen for re-scoring one checkpoint (26–43%).
  - So retraining adds little visible noise on top of scoring noise. Five runs of two recipes cannot pin it down, though: they are consistent with a training spread of ~1.5 points (one standard deviation) and do not rule out a few points. The intervals on this page cover scoring noise only, so differences of a few points between single runs stay provisional.
- **Same seed does not give the same weights.** The two same-seed runs start from identical weights (identical held-out numbers at step 0) and differ from 0.25M samples on. In success the rerun is 2.8 points lower, within noise, like the new seed's 5.0. Fixing the seed buys no tighter comparison.
- **E(a) happens to be the best of its recipe's three runs** (mean 21.8%). Every change measured against it therefore reads about 2.6 points lower than it would against the recipe's average. That is small next to the intervals, but it is one-sided.
- **The supervised analogy:** one seed per config is fine for big effects and misleading for small ones. Here a 5-point difference between two single runs is within noise; E(b)'s +20.3 and the lower learning rate's −10.0 are not.

## Can we pick checkpoints without running the robot?

![Task success against two numbers measured on held-out demos during training](fig/_v/fig_selection.0e3c74dc83.png)

Training logs two numbers on the 19,655 held-out frames.

There are fifteen scored checkpoints, so 105 pairs; two of them score the same 21.6%, which leaves 104 pairs with an order to match. Eight of the nine 1M checkpoints with a finished schedule (all but peak lr 3e-5) sit close together: the baseline recipe's three runs, the same-seed run scored with its average weights, weight decay 0.5, peak lr 3e-4 and E(c)'s two runs. They span 19.4–27.5%, and most of their pairs differ by less than 7 points, which tests nothing. The counts below are therefore also given for the 64 pairs more than 7 points apart (two of them are E(c)'s first run against two of the other seven). The figure groups the eight under one label.

**The flow-matching loss** is the training objective on held-out data. It does **not** track success. It orders only 29 of the 104 pairs as success does, and 10 of the 64 clearly separated pairs, worse than a coin flip:
- The 12M run has by far the worst loss (0.719) and the best success (53.4%); E(b) is second on both (0.437, 44.7%).
- In E(b)'s training log, this loss is lowest at 1.5M samples (0.301), then climbs every time it is measured, to 0.437 at 6M. The pilot's log does the same (lowest 0.298 at 1.5M, 0.316 at 3M), and so does the 12M run's (lowest 0.304 at 2.25M, 0.719 at 12M; figure below). The model is memorising the training demos.

**The hand-position error of a fully generated chunk**, at its 8th action (the last one executed before the policy looks again), averaged over both hands:
- It orders 89 of the 104 pairs as success does, and 63 of the 64 clearly separated pairs.
- Over E(b)'s run it falls overall, from 43.6 mm at 1.5M to 40.1 mm at 6M, while the loss rises 45%. The 12M run ends lowest of all, at 38.3 mm.
- It also caught the lower learning rate: 45.6 mm, worse than every other finished 1M run (43.7–44.7), matching that run's 10-point loss in success.

**The two numbers over a whole run.** The 6M run (E(b)) and the 12M run share recipe and seed; only the length of the schedule differs.

![Held-out flow-matching loss and held-out position error over training, for the 6M run (E(b)) and the 12M run](fig/_v/fig_heldout_12M.1708c03a48.png)

- **The loss rises from ~2M samples in both runs.** It climbs faster in the 6M run, whose learning rate falls sooner, and in the 12M run it ends 2.4× above its lowest point.
- **The position error keeps falling until ~9M, then holds**: in the 12M run, 39.8 mm at 6M, 38.8 at 8M, then 38.2–38.5 from 9M to 12M, while the learning rate decays from 17% to 2.5% of peak.
- **What it says about longer training: little.** The flat stretch spans 0.3 mm, under the ~1 mm that one run's consecutive measurements move. Position error also misses differences in this low-learning-rate tail: E(b) and the 4.8M checkpoint differ by 0.1 mm but by 5.6 points of success (below). And the 8M–11.75M values come from mid-schedule weights, not finished models. Whether training past 12M still pays needs a longer run.

The lesson is a supervised one: the held-out loss is a proxy, and here the proxy and the target part ways once the model memorises. The flow-matching loss scores one denoising step at a random noise level; the position error scores the action the policy actually produces after all 10 steps. Robot-learning practice has the same finding (robomimic, Mandlekar et al. 2021, arXiv 2108.03298: the checkpoint with the lowest validation loss is not the most successful). Of the two numbers, position error is the one to choose with, but mainly to separate short training from long. It cannot rank checkpoints that are close:
- It orders 2.4M and the pilot at 3M wrongly (42.0 against 41.1 mm).
- E(b) and 4.8M differ by 0.1 mm but by 5.6 points of success.
- The higher learning rate has the best position error of any 1M run (43.7 mm) and middling success (21.6%).
- One run's consecutive measurements move by up to 1.4 mm (typically under 1 mm), so gaps under ~1 mm mean nothing.

## RL on top of the imitation policy (DSRL v1): it made LiftTray worse

**What DSRL is, in supervised terms.**
- The imitation policy is a frozen generator: an observation plus a noise vector in, a 30-step action chunk out. Normally the noise is random.
- DSRL ("diffusion steering via RL") trains a small actor network to choose the noise for each observation, so the frozen generator's output lands on chunks that succeed. Think of optimising a GAN's input latent rather than its weights.
- The simulator's reward is not differentiable, so the actor learns from a critic. The critic, Q(state, noise), is a regressor trained to predict the future reward of choosing that noise; the actor moves toward the noise the critic rates highest. The algorithm is soft actor-critic (SAC).
- DSRL can only pick among chunks the imitation policy can already produce. It cannot teach it new motions.

**The run.** One task (LiftTray, lifting a tray with both grippers), starting from the pilot-3M policy:
- The actor chooses all 420 noise numbers (30 steps × 14).
- One **transition** is one policy decision: the observation, the chosen noise, the reward earned while its 8 actions run, and the next observation.
- During training the actor adds random noise to its choice (**exploration**); test rounds use its choice as is.
- 3,000 training attempts on one L4 GPU; 10 critic updates per new transition; future rewards discounted by γ = 0.99 per decision.
- A test round every 500 attempts on 40 fixed scenes: the same 40 scene seeds as the LiftTray part of the 320-scene test, played through DSRL's own loop. Training attempts use other seeds (from 2,000,000), so the actor never trains on a test scene.
- The pilot-3M policy alone scored 45% on these scenes in the 320-scene test, and 45–60% in DSRL's four rounds of it: evaluation noise on 40 scenes.

![LiftTray success during DSRL v1: the imitation policy alone against the policy with the RL actor choosing its noise](fig/_v/fig_dsrl_dsrl_lifttray1_success.e6a3a291d4.png)

| Test round, 40 LiftTray scenes | After training attempts | Success [95% interval] |
|---|---|---|
| Imitation policy alone, random noise | 0 | 52.5% [38, 67] |
| Imitation policy alone, noise set to zero (the flow starts from the mean of its noise distribution) | 0 | 55% [40, 69] |
| Actor's chosen noise | 500 | 2.5% [0, 13] |
| Actor's chosen noise | 1,000 | 32.5% [20, 48] |
| Actor's chosen noise | 1,500 | 25% [14, 40] |
| Actor's chosen noise | 2,000 | 0% [0, 9] |
| Actor's chosen noise | 2,500 | 0% [0, 9] |
| Actor's chosen noise | 3,000 | 5% [1, 17] |
| Imitation policy alone, random noise (re-run) | 3,000 | 60% [45, 74] |

**Result.**
- During the first 100 attempts, with random noise, the policy succeeded 57% of the time.
- Once the actor chose the noise, that fell to ~9% and never recovered.
- The actor never beat the policy alone: 2.5% at 500 attempts, a partial recovery to 32.5% at 1,000, then 0–5% from 2,000 on.
- Our prediction was 65% → 75–85%, from the pilot-3M's LiftTray score in its first scoring (65% on 20 scenes; that first scoring used 20 scenes per task, 160 in all). Got: much worse than not using RL at all.

**Why: the critic's predictions ran away from reality.**

![The critic's predicted return against the return actually earned, on a log scale](fig/_v/fig_dsrl_dsrl_lifttray1_critic.ab37b2c54d.png)

- The most any attempt can earn is 3.33: progress 1, plus a success bonus of 2.33.
- The stored transitions actually earned 0.36 on average.
- The critic's prediction on those same transitions rose from 1.9 to a peak of 57.5 and ended at 45.6, ~125× too high.
- The actor is trained to pick the noise the critic rates highest, so it chased the critic's errors.
- This is the textbook failure of off-policy actor-critic (off-policy: it learns from stored transitions collected by earlier versions of the actor), overestimation. Maximising over a learned function finds its upward errors. The training targets are built from the critic's own predictions, so they feed those errors back.
- It happened despite the standard guard of taking the minimum of two critics.
- Bug ruled out: each attempt's last transition is stored as **terminal** (the critic adds no future value beyond it), so no value leaks from one attempt into the next.

**Suspected cause, tested in v2: 420 action dimensions.** With ~72k transitions, the critic must extrapolate across a 420-dimensional input, and the actor has 420 directions in which to find an error. The DSRL paper (Wagenmaker et al. 2025, "Steering Your Diffusion Policy with Latent Space Reinforcement Learning", arXiv 2506.15799) steered its comparable model, π0, with one action-sized noise vector repeated over the chunk. Our other settings were within the paper's range: critic updates per transition (10, against its 5 in simulation and 20–30 on real robots), network sizes, learning rates.

## DSRL v2: a 14-number noise broke the policy before RL began

![LiftTray stage progress in DSRL's test rounds for v1 and v2, with each run's random-noise warm-up and the imitation policy alone](fig/_v/fig_dsrl_v1v2.d2cf962326.png)

**What changed from v1.** One setting: the actor chooses one 14-number noise vector, repeated over the chunk's 30 steps, instead of all 420 numbers (the paper's format for π0, applied to our 14 action numbers and 30-step chunks). The starting policy (pilot at 3M), the 3,000 attempts, the 40 test scenes and the SAC settings are v1's.

| LiftTray, 40 test scenes unless stated | After attempts | v1 success | v2 success | v1 stages done | v2 stages done |
|---|---|---|---|---|---|
| Training attempts with random noise in the run's format (warm-up, 100 attempts) | 0–100 | 57% | **0%** | 82% | **8%** |
| Imitation policy alone, its usual random noise (420 independent numbers) | 0 | 52.5% | 45% | 71% | 70% |
| Imitation policy alone, zero noise | 0 | 55% | 55% | 77% | 74% |
| Actor's chosen noise | 500 | 2.5% | 0% | 12% | 26% |
| Actor's chosen noise | 1,000 | 32.5% | 0% | 66% | 38% |
| Actor's chosen noise | 1,500 | 25% | 0% | 57% | 41% |
| Actor's chosen noise | 2,000 | 0% | 0% | 20% | 49% |
| Actor's chosen noise | 2,500 | 0% | 0% | 31% | 52% |
| Actor's chosen noise | 3,000 | 5% | 0% | 30% | 55% |
| Imitation policy alone, its usual random noise (re-run) | 3,000 | 60% | 60% | 80% | 83% |

**Result.** 0% success in all six test rounds (each interval [0, 9%]), and 2 successes in the 2,900 training attempts after warm-up. The rule written before the run was to keep DSRL only if the critic stayed within 3× of the returns actually earned *and* the last test round reached 52.5%. It met neither: the critic ended ~5× high, and the last round scored 0%. Our prediction (critic within 3×, last round 45–75%) was wrong on both counts.

**Why: the 14-number format put the policy outside what it was trained on.**
- Look at the first 100 attempts, before any learning. With random noise in v2's format (one random 14-number vector, repeated 30 times), the policy succeeded 0 times and completed 8% of stages. With random noise in v1's format (420 independent numbers, the policy's usual noise), it succeeded 57% of the time and completed 82%.
- In supervised terms: the flow was trained to turn independent Gaussian noise over all 420 numbers into chunks. A vector that repeats one 14-number row 30 times has the right spread (each number is still standard normal), but its 30 rows are identical, a pattern independent draws essentially never produce. It is like feeding an image diffusion model a noise image whose rows are all copies of one row: an input far from anything seen in training, so the output is not a plausible sample.
- Zero noise still works (55%) because zero is the centre of the training noise distribution. That is the same reason a lower noise temperature can help (previous sections).
- RL then did learn, from that broken start. Stage progress in the test rounds rose from 26% to 55% over 3,000 attempts. The critic stayed far closer to reality than v1's: it predicted 0.4 where the transitions earned 0.08, ~5× too high against v1's ~125×. But the actor never got back to the policy alone (70–83% of stages, 45–60% success).
- Why the format works for π0 in the paper and not here, we did not test. π0 is a far larger, robot-pretrained model.

**What two runs teach.** RL on top of imitation is not free, and the two attempts failed differently. v1's actor exploited a critic that overestimated. v2's smaller action space tamed the critic but cut the frozen policy off from the inputs it knows. Steering a generator through its input works only inside the input distribution it was trained on. As the rule says, DSRL stops here. The next RL candidate is the 1st place's: advantage-weighted imitation, which regresses toward the good actions in its own data and never maximises a critic over actions it has not tried (decision 2).

## Next

| Track | Step | Cost | Status |
|---|---|---|---|
| Run-time settings | Re-score noise temperature 0.3 on 320 new scenes, on the 12M run | ~$1.4 expected, ≤$4.2 | needs your OK (decision 1) |
| RL | Advantage-weighted imitation: build and test the code locally first | no cloud cost until a pilot is proposed | needs your OK (decision 2) |
| Recipe | The next lever family | ~$5 for two 1M runs | needs your OK (decision 3) |
| Training length | Past 12M: cooldown branches of the 12M run, or a 24M run | ~$3–4 per branch; 24M ~$35, over the $25 per-job cap | needs your OK (decision 4) |

Finished: peak lr 3e-4 (no gain), E(c) second run (data mix not adopted), DSRL v2 (failed), seven run-time settings (one candidate), all on 2026-11-28; the 12M run (53.4%) on 2026-11-29.

**Decisions for you.**
1. **Re-score noise temperature 0.3 on new scenes, now on the 12M run?** Two scorings of the 12M run on 320 scenes that no checkpoint and no DSRL run has played (the next 40 seeds per task): one at temperature 0.3 and one at the default. Rule, written before the run: adopt 0.3 if, on the new scenes alone, the change is positive with a one-sided 90% interval above zero (about +4.5 points or more). A smaller positive change is reported as unresolved, with both scene sets pooled as the best estimate. Pooling alone would not be a test: it reuses the scenes on which 0.3 was picked. Cost ~$1.4 expected, ≤$4.2.
   - Why the 12M run and not E(b): it is the checkpoint we would use, and its default scoring doubles as the first held-out score of our best checkpoint.
   - What it cannot separate: on E(b), 0.3 cost CubeHandover 10 of 40 scenes, and half of the 12M run's gain is CubeHandover. If 0.3 fails on the 12M run, we cannot tell a fluke on E(b) from an effect that fades with training. Either way 0.3 is not adopted. The same pair of scorings on E(b) costs the same and is in next_jobs.md.
   - [Recommended: yes, on the 12M run.]
2. **Move RL to advantage-weighted imitation?** This is what the rule written before DSRL v2 says to do. The first step is code only: build it on the nano VLA and test it on CPU and at most a quarter of the local GPU, with no cloud cost. I would then propose a pilot with its cost before running anything. [Recommended: yes. The alternative, a DSRL v3 with the full 420-number noise and a tighter bound on the actor, returns to the space where v1's critic ran away.]
3. **Which recipe lever next?** (a) Loss: uniform flow time, and plain regression to one chunk (both in the glossary); two 1M-sample runs, ~$5. (b) Architecture: a 12-layer expert (instead of 30), no head camera, no wrist cameras; three 1M-sample runs, ~$7.5. (c) Nothing for now. A single 1M run resolves only changes of ~7 points or more. [Recommended: (a). The noise-temperature result suggests that how chunks are sampled matters, and (a) tests whether the generative objective earns its place.]
4. **Train past 12M?**
   - (a) Cooldown branches from the 12M run's 8M and 10M checkpoints, ~$3.2 and ~$3.8. On a cosine schedule those checkpoints already sit at 27% and 9% of peak learning rate. So the 10M branch would nearly repeat the 12M run's own last 2M samples. The refit line puts a 9.6M point at 49.4%, 2.6 points under its own 51.9% at 12M (4.0 under the measured 53.4%), inside the ~±7 of a paired change.
   - (b) A 24M-sample run from scratch: ~35 h (33.5 h of training at ~199 samples/s, plus ~1.5 h of start-up and the test, as for the 12M run), ~$35 expected and ≤$38.6, over the $25 per-job cap, so it needs your explicit exception. It asks whether the curve keeps ~8 points per doubling; the refit line says ~60% at 24M. It would take about half of the ~$76 left under the $200 cap.
   - (c) Neither for now.
   - [Recommended: (c). (a) cannot resolve anything the 12M run has not. (b) is the real question, but it is the most expensive step on the list; revisit it after the cheaper levers.]

## Predictions against results

| Run | What changes | Prediction, written before | Result |
|---|---|---|---|
| Pilot-3M re-scored | Nothing: the same checkpoint on 320 scenes | 35–43%; 15–25% of scenes flip | 33.1% on 320; 36% of the 160 scenes scored both times flip. Evaluation noise is larger than predicted |
| E(a) | Schedule ends at 1M | 25–32% | 24.4%, just below |
| E(c) | 1st-place data mix | +3 to +8 vs E(a) | +3.1 [−3.1, +9.4], carried by one task |
| DSRL v1 | RL chooses the policy's noise, LiftTray | 65% → 75–85% | 0–32.5%, below the 52.5–60% of the policy alone |
| E(b) | 6M samples | 42–50% | **44.7%, within** |
| 2.4M (cooldown) | E(b) at 2M, then a cooldown | 28–36% | **35.3%, within** |
| 4.8M (cooldown) | E(b) at 4M, then a cooldown | 36–46%; the line through the finished points says 41% (a weak check, see Result) | **39.1%, within** |
| E(a), new seed | Only the seed | Within ±7 of E(a) (written 03:50 UTC) | **−5.0, within** |
| Peak learning rate 3e-5 | 3.3× lower peak and floor | Within ±5 of E(a) | **−10.0: wrong.** A lower rate costs more than expected |
| Weight averaging (EMA 0.999) | Score the running average of the weights | 0 to +3 over the same run's last weights | −1.6 [−6.9, +3.8]: just below the range, within noise of it |
| Weight decay 0.5 | Shrinks the weights toward zero each step | Within ±5 of E(a); held-out loss at 1M no higher than E(a)'s 0.299 | −3.8 and 0.297: **within**, but the loss is not resolved (a run without weight decay also reached 0.297) |
| Peak learning rate 3e-4 | 3× higher peak and floor | 20–32%; stable training (written 11:25 UTC, like the rows below) | **21.6%, stable: within.** No gain over 1e-4 |
| E(c), new seed | Only the seed | 20–30%; two-run mean +2 to +7 over the baseline's three-run mean of 21.8% | **23.1%; two-run mean +3.5: within**, but under the +4.5 bar for adopting the data mix |
| DSRL v2 | The actor chooses 14 noise numbers, not 420 | Critic within 3× of real returns; last test round 45–75% | **Wrong on both:** critic ~5× high; 0% in every test round |
| Run-time settings on E(b) | One setting each, seven scorings | Per setting, in the run-time settings table; most within noise | 3 of 7 inside their range, and every interval overlaps its range. Noise temperature 0.3 (+7.5 against 0 to +5) is the only change whose interval excludes zero (p = 0.053), not yet confirmed |
| 12M samples | Schedule set for 12M | 50–52% on the line; 45–57% allowing for noise; 47% on the seven tasks other than CubeHandover | **53.4%, within the 45–57% range**: +3.4 [−4.0, +10.8] above the line's 50.0%, and 1.9 above its higher estimate of 51.5%. Seven tasks: 50.4%, +3.0 [−5.0, +11.1] above 47.4%, within noise |

## Levers still to test

| Lever family | Question | Runs | Cost |
|---|---|---|---|
| **Run-time settings** | Does noise temperature 0.3 hold on new scenes, on the 12M run? If it does, is lower (0.1) better? | Re-score at 0.3 and the default on new scenes; then 0.1 | ~$0.7 each |
| **Training length** | Does the curve keep ~8 points per doubling past 12M? | 24M samples from scratch | ~$35 (over the $25 per-job cap) |
| **Loss** | Does a generative loss matter? | Uniform flow time; plain regression to one chunk | ~$5 |
| **Regularisation** | Memorising has not stopped success rising up to 31 passes (the 12M run), so this is lower priority. Does regularising let longer training pay more? | Hiding joint speeds 30% of the time; dropout on image features | ~$5 |
| **Architecture** | Which part limits precision? | 12-layer expert instead of 30; drop the head camera; drop both wrist cameras | ~$7.5 |
| **Scale** | Data and model scaling curves | 25% and 50% of the demos; ~25M and ~200M experts | ~$12 |
| **RL** | Can RL on our own attempts add what imitation cannot? | Advantage-weighted imitation with a value head, on all tasks (the 1st place's method, small) | ~$20–30 |

Spend so far: $123.59 of the $200 budget committed, counting each job's cost ceiling (the actual bill is lower: jobs stop billing when they finish; the 12M run took ~18.3 h, about $18.5 of its $21.2 ceiling). Nothing is running. The exact commands are in roborl/reports/levers/next_jobs.md.

## Checked and ruled out

- **Does the model train on joint states it never sees at test time?** Not before the grasp; after the grasp in two-handed lifts, partly.
  - The demos' joint angles come from replaying recorded joint motions. At test time, inverse kinematics turns the policy's hand motions into joint angles.
  - We replayed 12 demos through the test-time path. Before the grasp, the hands match the training states within 1 mm, except LiftPot (1–8 mm). So this does not explain the grasp misses seen in an earlier review of the pilot's failed attempts, where the gripper closed 1–3 cm from the grasp point.
  - After the grasp in the two-handed lifts, inverse kinematics picks a different elbow posture and the hands drift by centimetres. That could affect lifting, not grasping.
- **Did DSRL's values leak across attempts?** No. Every attempt's end is stored as terminal, time-outs included (the time left is part of the state). Treating a time-out as terminal can only bias values down, so it cannot explain v1's overestimation.
- **Are E(b)'s time-outs slow successes?** Not measurably. Playing actions 1.3× faster made successes faster but no more frequent (0.0 [−7.2, +6.9]).
- **A peak learning rate above 1e-4, at 1M samples?** 3e-4 matched 1e-4. 1e-4 stays.
- **The 1st-place data mix at 1M?** Two runs average +3.5 over the baseline recipe, under the +4.5 bar. Uniform sampling stays.
- **DSRL in two configurations** on LiftTray: both below the policy alone.

## Caveats

- **Training noise rests on five runs of two recipes, at 1M.** It may be larger for longer runs or other recipes. Every other checkpoint is one run.
- **The baseline is the best of its recipe's three runs** (24.4% against a mean of 21.8%), so changes against it read ~2.6 points low.
- **The training-length points are not independent.** The 2.4M and 4.8M checkpoints branch off E(b), so they share its first 2M or 4M samples with it.
- **The per-doubling slope is a fit to six points from four runs**, the lowest of them at 1M where the recipe almost never solves CubeHandover. Its interval covers scoring noise only. Without CubeHandover the gains are smaller (12M +22.9, E(b) +17.5, 4.8M +9.3, 2.4M +9.3) and the slope is 6.3 points per doubling.
- **Evaluation noise is checkpoint-dependent.** Scoring the same checkpoint twice flipped 36% of scenes at 3M and 26% at 1M; E(b) re-scored with settings that changed nothing measurable flipped 37–43%. The ~±7-point interval for 320 paired scenes uses 36%.
- **The 320 scenes are a validation set, not a test.** Every choice here was made on them, so the best-looking result on them (noise temperature 0.3 above all) is biased upward until it repeats on new scenes.
- **The seven run-time settings share one E(b) scoring**, so their errors are correlated. With seven tries, one interval excluding zero by luck is ~16% likely. That is why noise temperature 0.3 waits for new scenes.
- **The run-time settings were tested on one checkpoint**, E(b). Their effect on the 12M run is untested; decision 1 would test noise temperature 0.3 on it.
- **The selection figure has fifteen points**, eight of them within 19.4–27.5% of each other, mostly within noise. The cleaner count is the 64 pairs separated by more than 7 points; 14 of those 64 involve the 12M run, so the long-training end weighs heavily in it.
- **DSRL is one task, two configurations, one run each**, tested on the 40 LiftTray scenes of the 320-scene test through its own loop. It compares only with its own rounds of the policy alone.
- **The 12M run's gain over E(b) is one comparison of two single runs**, just beyond scoring noise (p = 0.027), and half of it is one task.
- **Per-task differences** have intervals of ~±20 points.

## Glossary

- **Imitation learning / behaviour cloning (BC)**: supervised learning of actions from demonstrations: input an observation, regress the action the human took.
- **Action expert**: the trained 99M-parameter network that turns the frozen vision-language model's features into an action chunk.
- **VLA (vision-language-action model)**: a vision-language model with an action output head. Ours is "nano": 99M trained parameters, against π0.5's ~2.8B.
- **π0.5 / the 1st-place solution**: the RoboEval challenge winner. A robot-pretrained VLA, fine-tuned with RL; ~100% on these tasks.
- **Action chunk**: the 30 future actions (1.5 s) predicted per call; 8 are executed before the policy looks again.
- **Flow matching**: a generative training objective. The model learns a velocity field that carries noise to data; at test time 10 integration steps turn noise into a chunk.
- **Sample**: one training example, a frame and the 30 actions after it.
- **Pass (epoch)**: samples ÷ 388,443 training frames. Sampling is with replacement, so a pass is an amount of data, not a sweep.
- **Learning-rate schedule**: warm-up over 1,000 steps to 1e-4, then a cosine decay to 2.5e-6 at the run's last sample. "Finishing the schedule" (annealing) means reaching that floor.
- **Checkpoint**: the model's weights saved at a given number of samples.
- **Points per doubling**: the slope of a straight line through success against log₂(training samples), i.e. the success gained each time training doubles. 8.0 through the six finished checkpoints from 1M to 12M.
- **12M run**: the nano VLA trained from scratch for 12M samples (30.9 passes) with E(b)'s recipe and seed, schedule set for 12M; 53.4%.
- **E(a), E(b), E(c)**: runs of this study. E(a): 1M samples, the baseline. E(b): 6M samples, schedule set for 6M. E(c): E(a) with the 1st-place data mix.
- **Cooldown (branch)**: a short continuation from a saved checkpoint in which the learning rate decays to the floor, here over 20% more samples. It turns a mid-schedule checkpoint into a finished one. "2.4M (cooldown)" is E(b) at 2M plus 0.4M of cooldown.
- **Weight averaging (EMA)**: keep a running average of the weights over training (each step, 0.1% new weights) and use the average instead of the last weights.
- **Weight decay**: each step, shrink every weight toward zero by a fixed fraction of the learning rate (AdamW's decoupled form). Ours is 0.
- **Seed**: the number that fixes a run's random choices: initial weights, the order samples are drawn in, the flow's training noise.
- **GPU nondeterminism**: the GPU adds numbers in a varying order, so two runs with the same seed round slightly differently and drift apart.
- **Peak learning rate**: the highest step size, reached after warm-up. Ours is 1e-4; the π0 family's is ~2–3.5e-5 at our batch size of 64.
- **π0 family**: Physical Intelligence's robot foundation models, π0 and π0.5, and their fine-tuning code (openpi).
- **Inverse kinematics**: computing the joint angles that put a hand at a requested position and orientation.
- **Pilot**: our first training run of this model, 3M samples on one schedule. Scored at 1M and 3M.
- **Layout types**: the demos come in 4: objects at fixed spots, random position, random rotation, and both. The test uses both. The 1st place draws that type 2× as often.
- **Scene**: one task with one random seed. The seed fixes object positions and rotations, so every checkpoint faces the same 320 scenes.
- **Success**: the task's official success flag within its time limit.
- **Ran out of time (time-out)**: the attempt reached the task's time limit without success. Most of E(b)'s failures end this way.
- **Stage progress**: the fraction of a task's sub-goals reached. CubeHandover has 3: first gripper holds the object; second gripper takes it; the transfer happens off the table.
- **Paired change**: success of a checkpoint minus the reference's (E(a), or E(b) at its defaults for run-time settings), on the scenes both played. Pairing removes scene difficulty from the comparison.
- **95% interval**: for absolute success, a Wilson interval (the standard interval for a proportion, well behaved near 0% and 100%). For a paired change, a bootstrap that resamples scenes within each task.
- **p (McNemar)**: an exact test on the scenes where exactly one of the two scorings succeeded.
- **Scoring noise (evaluation noise)**: how far two scorings of one checkpoint on the same scenes differ, because the policy draws fresh random noise each time it acts. On 320 paired scenes a change needs ~7 points to clear it.
- **Noise floor**: how far two scorings of the same policy differ (evaluation noise), or two training runs of one recipe (training noise).
- **Held-out frames**: 19,655 frames from 153 demos (every 20th) that training never sees.
- **Flow-matching loss**: the training objective on held-out frames: squared error of the predicted velocity at a random point between noise and data.
- **Position error at action 8**: distance between the hand position in a fully generated chunk's 8th action and the demo's, on held-out frames.
- **Run-time setting**: a choice made when the policy runs, not when it trains; changing one needs no retraining.
- **Noise temperature**: a scale on the flow's starting noise; below 1, the policy picks more typical chunks.
- **Truncation trick**: sampling a GAN from a shrunken latent distribution, trading variety for typical, higher-quality samples.
- **Flow steps**: the number of integration steps that turn noise into a chunk (10 by default).
- **Replanning interval**: how many of a chunk's 30 actions run before the policy looks again (8 by default).
- **Execution speed**: replaying a chunk's motion in fewer control steps; 1.3× uses 1/1.3 ≈ 77% of the steps.
- **Gripper threshold**: the gripper command is a number between 0 and 1; the gripper closes above the threshold.
- **Attempt (episode)**: one try at a task from one scene's starting state, until success or the time limit.
- **Actor**: in actor-critic RL, the network that chooses the action; in DSRL, the noise.
- **Critic**: the network that predicts the future reward of an action in a state, Q(state, action). The actor is trained to pick what the critic rates highest.
- **Off-policy**: learning from stored transitions collected by earlier versions of the actor, rather than only from the current one.
- **DSRL**: diffusion steering via RL. RL chooses the generator's input noise; the generator stays frozen.
- **SAC (soft actor-critic)**: off-policy RL. A critic learns Q by regression on targets built from its own predictions; an actor maximises Q plus an entropy bonus that keeps it exploring.
- **Q / discounted return**: the expected sum of future rewards, each weighted by γ^k, k decisions ahead.
- **Critic overestimation**: the critic's predictions exceed the real returns, because the actor seeks out the critic's upward errors and the targets reuse them.
- **Transition**: one policy decision in RL: observation, chosen action (here the noise), reward, next observation.
- **Terminal**: the last transition of an attempt; the critic adds no future value beyond it.
- **Exploration**: random perturbation of the actor's choice during training, so it tries new options.
- **Warm-up (DSRL)**: the first 100 training attempts, with random noise in the actor's format, collected before the actor and critic start learning.
- **γ (discount)**: 0.99 per decision here; a reward k decisions ahead counts 0.99^k.
- **Replay buffer**: every past transition, from which the critic and actor train.
- **Advantage**: how much better an action's outcome was than the average outcome from that state.
- **Advantage-weighted imitation**: behaviour cloning where each example is weighted by its advantage. It is the 1st place's RL method.
- **Uniform flow time**: drawing each training example's noise level uniformly, instead of π0's skewed Beta(1.5, 1) distribution, which ours uses now.
- **Plain regression to one chunk**: dropping the generative model and regressing the 30 actions directly with a squared error, one deterministic chunk per observation.

*Code: roborl/reports/levers/ledger.py (comparisons and figures), length_curve.py (training-length line and the 12M run), testtime.py (run-time settings), dsrl_diag.py and dsrl_compare.py (DSRL). Every choice in the pipeline, with its reason: tab "Nano VLA choices".*