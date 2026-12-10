<!-- Exported from the lab notebook tab "Nano experiment lessons" (last edited 2026-12-06). Figures are in fig/; the training and eval records behind them are in ../training, ../eval, ../dsrl, ../levers and ../logs. -->

# Nano experiment lessons

**What this page is.** From 2026-11-27 to 11-29 we trained and scored our small robot policy, the **nano VLA**, many times: fifteen trained checkpoints and seven run-time settings, all on the same 320 simulated test scenes, plus two RL runs. This page turns those results into eight lessons meant to carry over to the next project, each read in supervised-learning terms. The evidence, with every table, is in tab "Nano lever study" (and "Learning-rate schedules"). The lessons before 2026-11-27 are in tab "What we've learnt".

**The policy, in one paragraph.** A frozen vision-language model (SmolVLM2-256M) reads three camera images and the task instruction. A 99M-parameter action expert, the only part trained, turns that into the next 30 actions (14 numbers each: per hand a move, a turn and a gripper command). It generates them by **flow matching**: starting from random noise, it refines a 30 × 14 noise array into an action chunk in 10 steps. It is trained by **behaviour cloning**, supervised learning on human demos of 8 two-arm tasks from the RoboEval challenge (2,907 demos and 388,443 frames train; 153 demos are held out). 1M training samples = 2.6 passes over the training frames. It is scored by **success**, the task's official success flag, on 320 scenes (8 tasks × 40 random object layouts), the same for every checkpoint.

**First: most of this was not RL.**

| What we ran | What it learned from | In supervised terms |
|---|---|---|
| 15 trained checkpoints: training length, learning-rate schedule and peak, weight decay, data mix, retrained seeds | The demonstrated action chunks | Conditional generative regression on a fixed dataset |
| 7 run-time settings on one checkpoint | Nothing: the same weights, run differently | Decoding settings, like sampling temperature or the number of sampling steps |
| DSRL, twice, on one task | The simulator's reward, through a learned critic | Optimising a frozen generator's input noise against a learned value model |

So lessons 1–6 are about training and evaluating a generative policy by imitation, and lessons 7–8 are about RL. Both RL runs failed, and how they failed is the most RL-specific thing we learnt.

## Eight questions to try first

1. By the end of the 12M-sample run, each training frame had been seen 30.9 times on average, and the held-out loss had risen to 2.4× its lowest point. Had task success peaked earlier?
2. Two runs see the same 1M samples in the same order. At the end, one has its learning rate decayed to 2.5% of peak; the other is still at 78% of peak. How big a difference in success would you bet on?
3. Across fifteen checkpoints, do the ones with lower held-out flow-matching loss succeed more often, less often, or about the same?
4. Retrain the baseline recipe with only the random seed changed, and score it on the same 320 scenes. How far would you expect success to move?
5. Our peak learning rate is 1e-4; the π0 family of robot models uses ~3e-5 at our batch size, and our cosine already decays to 2.5% of peak. Would switching to 3e-5, switching to 3e-4, or averaging the weights over the last steps help?
6. 164 of 177 failures end by running out of time. If the policy's actions are played 1.3× faster, what happens to success?
7. A critic is trained on ~72k stored transitions to predict the future reward of choosing a 420-number noise in a given state, and an actor picks the noise the critic rates highest. The most any attempt can earn is 3.33. What will the critic's predictions do?
8. The policy was trained on independent standard-normal noise over all 420 numbers. Instead, draw one 14-number standard-normal vector and repeat it over the 30 steps: every number still has the right distribution. Does the policy still work?

## The answers in eight lessons

1. **Training longer was the lever: about +8 points of success per doubling of training, from 24.4% at 1M samples to 53.4% at 12M.** The 12M point landed within noise of a line drawn before it ran, and success kept rising while the held-out loss rose.
2. **Finish the learning-rate decay before judging a checkpoint.** The same 1M samples with the learning rate left at 78% of peak scored 7.5 points less (perhaps nearer 5).
3. **The training loss is the wrong yardstick for picking a generative policy.** Lower held-out flow-matching loss went with *lower* success more often than not. The position error of a fully generated chunk tracked success, but only coarsely.
4. **Measure the noise before reading any difference.** Retraining with nothing changed moved success by 5 points; scoring one checkpoint twice can move a paired change by ±6.6.
5. **No optimiser change we tried beat the 1M recipe.** A 3.3× lower peak learning rate cost 10 points. A 3× higher one, weight averaging and weight decay showed no measurable change.
6. **How the policy samples may matter; how often it replans does not.** A lower noise temperature gave +7.5, unconfirmed. Speed, replanning and flow steps changed nothing measurable, and the time-outs are not slow successes.
7. **RL lesson 1: an actor that maximises a learned critic finds the critic's errors.** DSRL v1's critic ended ~125× too optimistic, and success fell from 52.5–60% to 0–32.5%.
8. **RL lesson 2: change a generator's input only in ways it tolerates.** Shrinking the noise toward zero was tolerated; repeating one noise vector across the chunk (DSRL v2) dropped the frozen policy to 0% before any learning.

![The paired change in task success from each lever we tested, with its 95% interval, against the band that scoring noise alone can produce](fig/_v/fig_lessons_scoreboard.63ea588080.png)

**How to read it.** Each row is one change: success with the change minus success without it, on the same 320 scenes. There are three references, each named in its group's heading:
- **Training changes** against E(a), the 1M-sample baseline.
- **Weight averaging** against the same run's last weights.
- **Run-time settings** against E(b), the 6M-sample checkpoint, run at its defaults.

A row whose dot falls outside the grey band moved more than scoring noise alone. Training length appears at 6M and 12M only (every length is in lesson 1). DSRL is not drawn: it was scored on its own 40 LiftTray scenes (lessons 7–8).

## 1 · Training longer was the lever

![Task success against training samples on a log scale, with the line fitted to the checkpoints up to 6M and extended to 12M before the 12M run](fig/_v/fig_length_curve.59a43c4b69.png)

**What we saw.**
- **Every finished checkpoint, by length** (learning rate decayed to its end): 24.4% at 1M samples, 35.3% at 2.4M, 33.1% at 3M, 39.1% at 4.8M, 44.7% at 6M (E(b)) and 53.4% at 12M.
- **The 12M point was predicted before the run.** A straight line in log(samples), fitted to the five points up to 6M (+7.2 points per doubling), put 12M at 50.0%. Using the baseline recipe's three-run mean as the 1M point, it gave 51.5%, shown as 52% in the figure. The run scored 53.4%: +3.4 points [−4.0, +10.8] above the line, within noise.
- **The slope through all six points is 8.0 points per doubling** [6.3, 9.6]. That interval covers scoring noise only. The six points come from four training runs, so the true uncertainty is wider.
- **One task carries about half of the last doubling.** Against E(b), the 12M run gains +8.8 points [+1.2, +15.9], p = 0.027, and about half of that is CubeHandover (passing an object between grippers), up from 17 to 30 of 40 scenes. On the other seven tasks the gain is +5.4 [−2.5, +13.2]: in the same direction, but not resolved on its own.

**The supervised reading.** On a fixed dataset, 30 epochs with a rising validation loss sounds like overfitting that should hurt. Here the measure that matters kept improving. Two observations make that less strange:
- **The loss and the goal have parted ways** (lesson 3), so the rising loss is not evidence that the policy got worse.
- **Success looks like a threshold on precision.** From E(a) to the 12M run, the held-out hand-position error improved by only 14% (44.4 → 38.3 mm), while success rose 2.2× (24.4% → 53.4%). In the pilot run, most failures were grasps missed by 1–3 cm (tab "What we've learnt"), and small gains in precision near that threshold buy large gains in success. Language models show the same effect: a smooth gain looks sudden under a pass/fail metric (Schaeffer et al. 2023).

One more possible reason, untested: each training sample pairs a frame with a fresh random noise draw and noise level, so later passes are not exact repeats, a little like data augmentation.

**What it changed.** The 12M run is our best checkpoint. Whether the curve keeps ~8 points per doubling is the main open question; the line says ~60% at 24M.

## 2 · Finish the learning-rate decay before judging a checkpoint

**What we saw.**
- **Decayed: 24.4%. Not decayed: 16.9%.** The change is −7.5 points [−12.8, −2.2]; the exact test on the 86 scenes where the two disagree gives p = 0.013. The not-decayed checkpoint is our first (pilot) run at 1M samples; its schedule was set for 3M.
- **The true cost may be nearer 5 points.** The decayed run, E(a), is the best of three runs of its recipe (mean 21.8%).
- **Held-out numbers agree.** At 1M samples, the decayed run's hand-position error is 44.4 mm. The pilot run (78% of peak) and E(b) at its 1M checkpoint (94% of peak) are at 46.5 and 46.3 mm.
- **A short cooldown branch gives a finished checkpoint partway through a run.** E(b)'s 2M checkpoint, decayed over 0.4M more samples, scored 35.3%. The pilot run, decayed at its natural end of 3M, scored 33.1%: a different run and schedule, within noise.

**The supervised reading.** This is ordinary optimisation.
- **A high learning rate does not settle.** The optimiser wanders in a cloud around a minimum. For SGD the cloud's size scales with learning rate ÷ batch size; Adam follows a similar rule with roughly the square root of the batch. Decay shrinks the cloud and cashes in the progress made so far (tab "Learning-rate schedules" has the "river valley" picture).
- **A checkpoint taken mid-cosine is not a finished model.**
- **The shape of the decay matters far less.** Schedules that all end near zero (cosine, linear, warmup-stable-decay) land close together in the literature.

**What it changed.** Every comparison uses checkpoints whose learning rate decayed to its end. To score a run partway, we branch a short cooldown rather than score the raw checkpoint.

## 3 · The training loss is the wrong yardstick for a generative policy

![Task success against two numbers measured on held-out demos during training](fig/_v/fig_selection.0e3c74dc83.png)

**What we saw.**
- **Lower loss went with lower success more often than not.** Fifteen checkpoints make 105 pairs; two checkpoints tie at 21.6%, which leaves 104 pairs to order. The held-out **flow-matching loss** orders only 29 of them as success does, and only 10 of the 64 pairs whose success differs by more than 7 points. The 12M run has by far the worst loss (0.719) and the best success.
- **In every long run the loss bottoms out early, then climbs for the rest of training.** In the 12M run it is lowest at 0.304 (2.25M samples) and ends at 0.719.
- **Position error tracks success.** The **hand-position error of a fully generated chunk** is measured at its 8th action, the last one played before the policy looks again. It orders 89 of the 104 pairs as success does, and 63 of the 64 clearly separated pairs.
- **But position error cannot rank close checkpoints.** E(b) and the 4.8M checkpoint differ by 0.1 mm and by 5.6 points of success, and one run's consecutive measurements move by up to 1.4 mm.

![Held-out flow-matching loss and held-out position error over training, for the 6M run (E(b)) and the 12M run](fig/_v/fig_heldout_12M.1708c03a48.png)

**The supervised reading.** The two numbers measure different things:
- **The flow-matching loss is a squared error on the predicted denoising direction.** It is averaged over random noise levels and taken against whatever the held-out demonstrator happened to do in that frame.
- **Success depends on one chunk:** the one the policy actually produces after all 10 steps. Position error measures exactly that chunk, which is why it tracks success.

The nearest supervised analogy is validation cross-entropy rising while validation accuracy keeps improving: an averaged loss on held-out examples and the decision that matters part ways once the model starts memorising. Our guess at the mechanism is that the model commits more firmly to the specific training demos and pays for it wherever a held-out demo did something different. We have not tested it. Robot-learning practice reports the same split (robomimic, 2021: the checkpoint with the lowest validation loss is not the most successful).

**What it changed.** We pick checkpoints by position error, and only to separate short training from long. Close checkpoints can only be ranked in the simulator.

## 4 · Measure the noise before reading any difference

**What we saw.**
- **Scoring noise.** The policy draws fresh random noise every time it acts. Two checkpoints were each scored twice on the same 160 scenes, and the outcome flipped on 36% and on 26% of them. With a 36% flip rate, a paired change on 320 scenes has a 95% interval of about ±6.6 points. Scoring E(b) with settings that changed nothing measurable flipped 37–43% of scenes, so the band holds at 6M too.
- **Training noise.** Three runs of one recipe scored 24.4%, 21.6% and 19.4% (standard deviation 2.5 points), about the 2.0–2.4 points that scoring alone gives. Changing only the seed moved success by −5.0 points.
- **Fixing the seed does not help.** The GPU's arithmetic makes two same-seed runs drift apart within 0.25M samples, and the same-seed rerun landed 2.8 points lower.
- **Small subsets.** With 40 scenes per task, only per-task differences of about 20 points count.
- **Many tries.** Each 95% interval has a 2.5% chance of showing a false gain. With seven run-time settings tried, one false gain by luck alone is ~16% likely (1 − 0.975⁷), and an interval excluding zero in either direction ~30%. All seven are compared with one shared scoring of E(b), so they are not independent.
- **The 320 scenes are our validation set.** Every choice was made on them, so the planned re-score on new scenes would be the first held-out test.

**The supervised reading.** Two things differ from a supervised test set:
- **The model's output is sampled,** so even with fixed weights its test score is a random variable. Think of scoring a language model sampled at temperature 1 on a 320-question benchmark.
- **Each scene is a long closed loop,** where one slightly different early action can lead to a different outcome. For many scenes, success is close to a coin flip.

Pairing on scenes removes the easy-versus-hard variation between scenes. The exact McNemar test then looks only at the scenes where the two runs disagree.

**What it changed.** One run per setting is enough only for effects of about 7 points or more. Predictions and adoption rules are written before each run, and a gain counts only if it repeats on new scenes.

## 5 · No optimiser change we tried beat the 1M recipe

**What we saw.** Each is one 1M-sample run against E(a), except the weight average.
- **Peak learning rate 3e-5:** 14.4%. That is −10.0 points [−15.3, −4.7] against E(a), −7.4 against the baseline recipe's three-run mean, and below all three of its runs.
- **Peak learning rate 3e-4:** 21.6%, almost exactly the three-run mean (21.8%). Its held-out loss and position error were nominally the best of the 1M runs (the position error by 0.2 mm, far inside measurement noise); success did not follow.
- **Running average of the weights** (EMA, 0.999): −1.6 [−6.9, +3.8] against the same run's last weights. By 1M samples the two have about the same held-out position error (44.4 and 44.6 mm).
- **Weight decay 0.5:** −3.8 [−9.4, +1.9], inside the baseline recipe's spread. Under the cosine the dose was weak: summed over the run it came to 0.4 of the decay's time constant.

**The supervised reading.**
- **The learning-rate result looks like any step-size sweep:** a plateau from 1e-4 to 3e-4 with a steep fall below it. The π0 rate was already rescaled to our batch size, but it was tuned for fine-tuning pretrained ~3B-parameter models. Our 99M expert trains from scratch. Which difference matters, we did not test.
- **Averaging stands in for decay.** An EMA of 0.999 averages the last ~1,000 of 15,625 steps. By then the cosine has brought the learning rate under 4% of peak, so the weights barely move and the average equals the last weights.

**What it changed.** The 12M run kept 1e-4. Weight averaging and weight decay are not pursued at this scale. Untested: a stronger weight decay later in training, where memorising sets in.

## 6 · How the policy samples may matter; how often it replans does not

![Change in E(b)'s task success with each of seven run-time settings, against its default settings, with the predicted range behind each](fig/_v/fig_testtime.3cda7b7b5c.png)

**What we saw.**
- **At 1.3× speed, successes come sooner but no more often.** They take 89 steps instead of 112, but 68 scenes are gained and 68 lost, and 165 of 177 failures still time out. So the time-outs are not slow successes; the likeliest reading is that the policy is stuck.
- **Replanning, flow steps and gripper threshold.** Replanning every 4 or every 16 actions instead of 8, and 5 or 20 flow steps instead of 10, are all within noise. So is a higher gripper-close threshold.
- **Noise temperature 0.3 instead of 1.0: +7.5 points [+0.6, +14.7], p = 0.053.**
  - It is the only one of the seven whose interval excludes zero, and only just.
  - It was +15 to +25 on five tasks but −25 on CubeHandover.
  - Stage progress (the share of a task's sub-goals reached) barely moved (+1.2). More scenes finish, but scenes that fail get no further.

**The supervised reading.** Scaling the starting noise by 0.3 pulls it toward the centre of its distribution. That trades variety for typical chunks, like sampling a language model at low temperature, or the truncation trick in GANs (sampling the latent only from near its centre). The RoboEval 1st-place solution runs at 0.1–0.4. The frozen policy also ran with zero noise in the DSRL runs (55% on 40 LiftTray scenes, against 45–60% with random noise): consistent with this, though not evidence for it.

**What it changed.** Nothing yet. With seven settings tried, the gain must repeat on 320 new scenes before we adopt it; that re-score, on the 12M run, waits for approval.

## 7 · RL lesson 1: an actor that maximises a learned critic finds the critic's errors

**What DSRL is.**
- **The idea.** DSRL ("diffusion steering via RL") keeps the imitation policy frozen and trains a small **actor** network to choose its input noise, so that the generated chunk succeeds. Think of optimising a GAN's input latent rather than its weights.
- **Why it needs a critic.** The simulator's reward is not differentiable, so the actor learns through a **critic**, Q(state, noise): a regressor trained to predict the future reward of choosing that noise. The algorithm is soft actor-critic (SAC).
- **Transitions.** It learns from stored **transitions**: one policy decision each, with the observation, the chosen noise, the reward earned while its 8 actions run, and the next observation.
- **The run.** LiftTray (lifting a tray with both grippers), starting from the pilot run's 3M checkpoint, 3,000 training attempts, tested every 500 on 40 fixed scenes.
- **The reward ceiling.** One attempt can earn at most 3.33: stage progress 1, plus a success bonus of 2.33.

![The critic's predicted return against the return actually earned, on a log scale](fig/_v/fig_dsrl_dsrl_lifttray1_critic.ab37b2c54d.png)

**What we saw.**
- **Success fell as soon as the actor chose the noise.** It was 57% over the first 100 training attempts (the warm-up, with random noise), and fell to ~9% once the actor took over.
- **The actor never beat the policy alone.** In test rounds it scored 0–32.5% (5% at the end); the policy alone scored 52.5–60%.
- **The critic ran away from reality.** Its predictions rose to 57.5 and ended at 45.6, while the stored transitions had earned 0.36 on average: ~125× too high. That happened despite the standard guard of taking the minimum of two critics. We checked that the last transition of each attempt is stored as terminal, so no value leaks between attempts.

**The supervised reading.** Two supervised failure modes stack up:
- **Searching a learned model's inputs for its maximum finds its errors.** The closest supervised case is reward-model over-optimisation in RLHF: push a policy hard against a learned reward model and the proxy score rises while the true quality falls (Gao et al. 2022). The underlying statistics is the optimiser's curse: the argmax of noisy estimates is biased upward. With 420 input dimensions and ~72k training points, the actor has many directions in which to extrapolate away from the data and find an error.
- **The critic's training targets are built from its own predictions** (the bootstrapped target of Q-learning), so its errors feed back into it. Self-training on your own pseudo-labels has the same confirmation bias.

That 420 dimensions caused the failure is our suspicion; v2 tested it.

**What it changed.** v2 cut the actor's choice from 420 numbers to 14.

## 8 · RL lesson 2: change a generator's input only in ways it tolerates

![LiftTray stage progress in DSRL's test rounds for v1 and v2, with each run's random-noise warm-up and the imitation policy alone](fig/_v/fig_dsrl_v1v2.d2cf962326.png)

**What changed.** v2 changed one setting: the actor picks one 14-number vector, repeated over the chunk's 30 steps. This is the format the DSRL paper (Wagenmaker et al. 2025) used to steer π0, where it worked.

**What we saw.**
- **The format alone broke the policy.** Over the first 100 attempts, before any learning, random noise in v2's format gave 0% success and 8% of stages done. Random noise in v1's format, the policy's usual noise, gave 57% and 82%. Zero noise still gave 55% success.
- **RL then learned, from a broken start.** Stage progress in the test rounds rose from 26% to 55%, and the critic was ~5× too high instead of ~125×. But success stayed at 0% in every test round, and progress never reached the policy alone (70–83% of stages).

**The supervised reading.** Neither zero nor repeated noise is a typical draw. A 420-number standard-normal draw almost always has a length near √420 ≈ 20.5; zero has length 0, and temperature 0.3 gives about 6. Yet the policy tolerated shrinking the noise toward the centre and broke when the noise was correlated across the 30 steps:
- **The marginals of the repeated noise are right; its joint is not.** Thirty identical rows is a pattern that independent draws essentially never produce. It is like feeding an image diffusion model a noise image whose rows are all copies of one row.
- **Why shrinking is safe and correlating is not, we did not test.** One plausible reason is that the flow's trajectories from near the centre are well trained, while correlated noise points in directions it never saw.

Why the same format works for π0, a far larger robot-pretrained model, was not tested either.

**What it changed.** DSRL stops here, as the rule written before v2 said. The next RL candidate is the 1st-place solution's own method, **advantage-weighted imitation**:
- **It regresses toward the actions already in its data,** weighted by how much better than expected each one did.
- **It never searches a critic for actions it has not tried,** so it has no counterpart to v1's runaway.

Its first step is code only, with no cloud cost.

## What we still do not know

| Question | What would answer it | Cost |
|---|---|---|
| Does success keep rising ~8 points per doubling past 12M? | A 24M-sample run | ~$35, over the $25 per-job cap |
| Is noise temperature 0.3 a real gain? | Re-score the 12M run at 0.3 and at the default on 320 new scenes | ≤$4.2 |
| Does the generative loss earn its place? | Plain regression to one chunk, and uniform flow time, at 1M | ~$5 |
| Can RL improve this policy at all? | Advantage-weighted imitation, built and tested locally first | none until a pilot is proposed |
| How large is training noise exactly? | More reruns of one recipe | ~$2.5 per run |

## Caveats

- **Single runs.** The intervals resample scenes, so they cover scoring noise, not training noise (lesson 4).
- **One task carries part of the length gains.** Without CubeHandover, the 1M → 12M gain is +22.9 points instead of +29.1, and the slope is 6.3 points per doubling instead of 8.0.
- **Several readings on this page are untested:**
  - that success is a threshold on precision;
  - that fresh noise acts like augmentation;
  - that the rising loss comes from committing to the training demos;
  - that zero noise works because it sits at the centre;
  - that 420 dimensions caused v1's runaway.
- **DSRL ran on one task, twice.**
- **Simulation only.** Every success rate is in RoboEval's MuJoCo scenes.

## Glossary

- **Nano VLA**: our policy: a frozen SmolVLM2-256M vision-language model plus a trained 99M-parameter flow-matching action expert.
- **VLA**: vision-language-action model: reads images and an instruction, outputs robot actions.
- **RoboEval, 1st-place solution**: a CoRL 2026 challenge of 8 simulated two-arm tasks; its winning entry fine-tunes π0.5 with off-policy RL and scores ~100% on these tasks.
- **π0 family**: Physical Intelligence's robot foundation models (π0, π0.5, ~3B parameters) and their fine-tuning code.
- **Behaviour cloning (imitation)**: supervised learning of the demonstrators' actions from observations.
- **RL (reinforcement learning)**: learning from a reward for the policy's own actions, rather than from demonstrated targets.
- **Lever**: one choice in the recipe, changed on its own to measure what it is worth.
- **Flow matching**: training a network to turn random noise into data by small steps; here 10 steps (**flow steps**) turn a 30 × 14 noise array into an action chunk.
- **Flow-matching loss**: the training objective: the squared error of the predicted denoising direction at a random noise level. Held-out = on 19,655 frames from 153 demos never trained on.
- **Position error (at action 8)**: distance between the hand position at the 8th action of a fully generated chunk and the demo's, on held-out demos, averaged over both hands.
- **Action chunk, replanning**: the 30 future actions predicted at once; 8 are played before the policy looks again.
- **Training sample, pass**: one frame with its next 30 actions, drawn at random with replacement; 1M samples = 2.6 passes over the 388,443 training frames, 12M = 30.9.
- **Success, stage progress**: the task's official success flag within its time limit; the share of the task's sub-goals reached.
- **Scene**: one random object layout for one task, set by a seed; the test is 8 tasks × 40 scenes.
- **E(a), E(b)**: the 1M-sample baseline (24.4%) and the 6M-sample run (44.7%), each with its learning rate decayed to its end.
- **12M run**: E(b)'s recipe trained for 12M samples (30.9 passes), schedule set for 12M; 53.4%.
- **Pilot run**: our first run, set for 3M samples; scored at 1M (learning rate still 78% of peak) and at 3M.
- **Cosine schedule, decay, floor**: the learning rate warms up over 1,000 steps to its peak (1e-4), then falls along a cosine to a floor of 2.5% of peak at the run's last sample.
- **Cooldown branch**: a short extra run from a mid-schedule checkpoint that decays the learning rate to the floor (here as 1 − √(fraction done), over ~20% more samples), giving a finished model at that length.
- **Points per doubling**: the slope of success (in percentage points) against log₂ of training samples.
- **EMA (weight averaging)**: a running average of the weights; at 0.999 each step adds 0.1% of the new weights.
- **Weight decay**: AdamW's per-step shrinking of the weights toward zero (0 by default here).
- **1st-place data mix**: the winning solution's way of sampling the demos: the test's layout type weighted 2×, tasks balanced, frames after success dropped.
- **Noise temperature**: a factor on the flow's starting noise; 1.0 is what training used, 0.3 pulls the noise toward its centre.
- **Truncation trick**: in GANs, sampling the input latent only from near its centre, trading variety for typical, higher-quality outputs.
- **Gripper threshold**: the gripper command level above which the gripper closes (0.5 by default).
- **Uniform flow time**: drawing each training example's noise level uniformly, instead of π0's skewed distribution, which ours uses now.
- **Plain regression to one chunk**: dropping the generative model and regressing the 30 actions directly with a squared error.
- **Paired change, 95% interval**: success with a change minus without, on the same scenes; the interval resamples scenes within each task.
- **McNemar test**: an exact test that uses only the scenes where two runs disagree.
- **Scoring noise, training noise**: how far one checkpoint's score moves when it is scored again; how far two training runs of one recipe land apart.
- **Validation set vs held-out test**: scenes used to make choices vs scenes kept back to check them; the 320 scenes are the former.
- **DSRL**: diffusion steering via RL: a small actor chooses a frozen generative policy's input noise.
- **Actor, critic, SAC**: the network that chooses the noise; the network Q(state, noise) that predicts its future reward (a value model); soft actor-critic, the algorithm that trains both.
- **Transition, terminal, warm-up**: one policy decision (observation, chosen noise, reward over its 8 actions, next observation); the last transition of an attempt, after which no future reward is added; DSRL's first 100 attempts, played with random noise before any learning.
- **LiftTray**: the task of lifting a tray with both grippers; DSRL's test task.
- **CubeHandover**: the task of passing an object from one gripper to the other; the 1M recipe solves 1–4 of its 40 scenes.
- **Overestimation**: a critic predicting more reward than is earned, because the actor seeks out its upward errors.
- **Reward-model over-optimisation**: in RLHF, a policy optimised hard against a learned reward model raises the proxy score while true quality falls.
- **Optimiser's curse**: picking the maximum of noisy estimates selects the ones whose noise is high, so the chosen value is biased upward.
- **Advantage-weighted imitation**: regression toward the actions in the data, each weighted by how much better than expected it did; the 1st-place solution's RL.

*Code: roborl/reports/lessons/lessons.py (the overview figure); the other figures come from roborl/reports/levers/ (ledger.py, length_curve.py, testtime.py, dsrl_diag.py, dsrl_compare.py).*