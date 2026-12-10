<!-- Exported from the lab notebook tab "Learning-rate schedules" (last edited 2026-11-29). Figures are in fig/; the training and eval records behind them are in ../training, ../eval, ../dsrl, ../levers and ../logs. -->

# Learning-rate schedules

**The question.** Our small robot policy gained 7.5 points of task success just from letting its learning rate decay all the way down (perhaps nearer 5: see Setup). Could a better-designed schedule add more?

**Short answer.**
- **Probably not much from the shape of the curve.** In ten years of papers, schedules that end near zero come out close in loss: ties, or differences called "small but consistent". That covers cosine, linear decay to zero, and "warmup-stable-decay" (constant, then a short cooldown; all drawn below). The 0.8–3% loss gaps in the literature are against schedules that stop at 10% of the peak. Our 7.5 points compare decayed against not decayed, which every good schedule gets.
- **For our task and model design specifically, the literature is thin.** No paper compares schedules in our setting: small-data, multi-epoch imitation where the model generates its actions from noise (flow matching, defined in Setup). In robot learning, the only schedule comparison with task success is one single-seed table, where constant beat cosine by 1.1 points. Our guess that shape is worth at most 1–2 points of success is therefore an extrapolation from language models and image classifiers, where it moves loss by 0.8–3% and ImageNet accuracy by 0.3–0.75 points; there is no direct conversion to task success.
- **We tested three levers in four training runs of 1M samples (a sample is one training example; section "Experiments"): the peak learning rate twice (3e-5 and 3e-4), weight decay 0.5, and a rerun of the baseline scored with both its last and its averaged weights (EMA):**
  - **A lower peak learning rate hurts; a higher one gains nothing, so ours (1e-4) is at or near the best.** Ours is 2.4–5× higher than that of the π0 family (Physical Intelligence's robot models, on which the RoboEval 1st-place solution is built), at our batch size. Using their rate, 3e-5, cost 10.0 points of success [−15.3, −4.7] against our baseline run, and 7.4 against the average of three baseline runs. A 3× higher peak, 3e-4, scored 21.6%, the three-run average of 1e-4 (21.8%) almost exactly. The 12M-sample run therefore kept 1e-4 (submitted 2026-11-28, 15:33 UTC). It scored 53.4% on the same 320 scenes, 3.4 points above the 50.0% that the training-length line predicted, within noise (tab "Nano lever study"). That says nothing about 3e-4 at 12M samples, which was not run.
  - **Weight averaging (EMA): no measurable gain on top of a full decay:** −1.6 points [−6.9, +3.8] against the same run's last weights. The literature expects a minor gain, which this interval cannot rule out.
  - **Weight decay 0.5: no measurable effect** at 1M (−3.8 [−9.4, +1.9]). Under the cosine the dose was weak (see "Experiments").
- **The useful structural change is practical: cooldown branches.** Warmup-stable-decay's trick is that a short cooldown, branched off at any point, gives a fully decayed checkpoint at that length. The 1st-place solution cut its cosine short the same way. We applied the trick to a cosine run (E(b), branching at 77% and 27% of peak) to measure success against training length; WSD itself was not run.
- **Training length is the bigger lever (results of 2026-11-28 and 2026-11-29).** With every schedule decayed to its end, success rose from 24.4% at 1M samples to 39.1% at 4.8M, 44.7% at 6M (run E(b), defined below) and 53.4% at 12M. A line fitted through the six finished checkpoints (1M, 2.4M, 3M, 4.8M, 6M, 12M) gives about 8.0 points per doubling of training (8.6 if the 1M point is the three-run average), with points within 2.9 points of it. One task carries part of this: without CubeHandover, a two-arm handover the 1M runs almost never solve, the slope is 6.3 and the 2.4M and 4.8M checkpoints tie. That is more than any schedule change is expected to give.
- **Our test resolves ~5–7 points.** Scoring one checkpoint twice flips the outcome on 26–36% of scenes, because the policy samples fresh noise each time. With that flip rate, a paired difference on 320 scenes has a 95% interval of about ±5.5 to ±7 points. Three training runs of the baseline recipe (24.4%, 21.6%, 19.4%) differ by about what scoring alone produces; three runs cannot rule out a training spread of a few points on top. Shape effects of 1–2 points are below what our test can see.

## Setup

| | |
|---|---|
| **Policy** | A frozen pretrained vision-language model (SmolVLM2-256M) reads 3 camera images. A 99M-parameter "action expert", trained from scratch, predicts the next 30 actions by flow matching: it learns to turn random noise into an action sequence in 10 refinement steps, a continuous cousin of diffusion. |
| **Data** | Imitation of 3,060 human demos of 8 two-arm simulated tasks. 388,443 training frames; 1M training samples = 2.6 passes. |
| **Optimiser** | AdamW, betas (0.9, 0.95), weight decay 0, batch 64. The learning rate warms up over 1,000 steps to 1e-4, then follows a cosine to 2.5e-6 at the run's last sample. No weight averaging. |
| **Test** | 320 simulated scenes from RoboEval, a CoRL 2026 two-arm manipulation challenge: 8 tasks × 40 random layouts, the same for every checkpoint. **Success** = the task's official success flag. |
| **Runs named on this page** | **E(a)**, the baseline: 1M samples, cosine set for 1M; 24.4% success. **The pilot run**: one run with a cosine set for 3M, scored at 1M (learning rate still 78% of peak; 16.9%) and at 3M (33.1%). **E(b)**: 6M samples, cosine set for 6M; 44.7% (our prediction, written before the run: 42–50%). **2.4M (cooldown)**: E(b)'s checkpoint at 2M, trained 0.4M more while the learning rate decays to the floor; 35.3%. **4.8M (cooldown)**: the same from E(b)'s 4M checkpoint; 39.1%. |
| **The measured effect** | E(a) and the pilot run at 1M saw the same 1M samples in the same order; by design only the schedule differs (GPU nondeterminism still makes any two runs differ; see "Experiments"). Success: 24.4% vs 16.9%, a paired change of +7.5 points [+2.2, +12.8] (bootstrap over scenes); p = 0.013 from the exact McNemar test on the 86 scenes where they disagree, which is more conservative. E(a) is the best of three runs of its recipe (mean 21.8%), so the effect may be nearer 5 points. |

## What decay did in our runs

![Held-out hand-position error at equal training for three runs whose schedules end at 1M, 3M and 6M samples](fig/_v/fig_lr_ours.69022f562b.png)

- **At 1M samples the decayed run is clearly better.** A learning rate still at 94% or 78% of peak gives about the same held-out error (46.3 and 46.5 mm); decaying to the floor gives 44.4 mm. One run per point, so the claim that the gain comes only at the very end of the decay is suggestive, not shown.
- **At 3M the gap is 0.8 mm** (41.1 vs 41.9), not resolved: one run's consecutive measurements, 250k samples apart, move by up to 1.4 mm (E(b) from 1.5M to 2.5M samples: 43.6, 42.9, 43.1, 43.4, 42.0 mm).
- **It is not the training loss.** The held-out flow-matching loss (the training objective: error of the predicted denoising direction at a random noise level) rises after 1.5M samples: in E(b) from 0.301 at 1.5M samples to 0.437 at 6M. That pattern is what memorising the training demos would produce. Over the same stretch the position error of generated chunks falls from 43.6 to 40.1 mm, and the finished checkpoints' success rises from 35.3% (2.4M) to 44.7% (6M).
- **This metric** is the distance between the hand position at the 8th action of a fully generated action chunk (the last action executed before the policy looks again) and the demo's, on held-out demos. Across our fourteen scored checkpoints (the runs on this page plus E(c)'s two runs, a data-sampling change), it orders 49 of the 50 pairs whose success differs by more than 7 points as task success does. The held-out flow loss orders 40 of those 50 pairs the opposite way.
- **A cooldown branch gives a finished checkpoint partway through a run.** E(b) at 2M plus a 0.4M-sample cooldown scored 35.3%. The pilot run, decayed to its end at the nearby 3M, scored 33.1%: a different run and schedule, at a similar length, within noise.
- **Past 1M, no held-out-error gap between decayed and not decayed is resolved:** 0.8 mm at 3M; at 2.4M the cooldown's 42.0 mm equals what E(b) logged mid-schedule at 2.5M (42.0 mm). How much decay is worth in success past 1M is not measured: E(b)'s mid-schedule checkpoints were not scored.

## Why decay helps, in supervised terms

- **Noise floor.** At a constant learning rate, SGD does not converge. It wanders in a cloud around the minimum, and the cloud's size scales with learning rate ÷ batch size (Smith & Le 2018). Decay shrinks the cloud; so does a larger batch.
- **River valley** (Wen et al. 2024). Picture a loss surface with steep walls around a slowly descending riverbed. A high learning rate bounces between the walls while still travelling downstream. Decay stops the bouncing and cashes in the progress at once. This is why loss drops sharply in a cooldown.
- **Sharpness limit.** Training settles where the curvature is about what the step size allows: ~2/η for plain gradient descent (Cohen et al. 2021), a similar bound for Adam. A smaller η lets the model enter sharper, lower regions.

## The schedule shapes, compared

![Schedule shapes the literature compares, for one run](fig/_v/fig_lr_shapes.b544f0ec6c.png)

| Schedule | What it is | Against a well-tuned cosine | Source |
|---|---|---|---|
| **Cosine to ~0** (ours) | Smooth decay to ~2.5% of peak | The reference | Loshchilov 2017 |
| **Linear to zero** | Straight line to 0 | 0.8–3% lower loss than cosine to 10% of peak; "small but consistent" against cosine to ~0 | Bergsma 2025 |
| **Warmup-stable-decay (WSD)** | Constant, then a cooldown over the last ~20% | Ties cosine: mean downstream benchmark accuracy 46.20–46.26% against 46.26% for a 1B-parameter language model. A "1−sqrt" cooldown (the rate falls as 1 − √(fraction of the cooldown done)) beats a linear one. Its best peak is ~half of cosine's. Any run length can be cooled down afterwards | Hägele 2024; Hu 2024 (MiniCPM) |
| **Decay to a floor of 10%** | Decays only to 10% of peak | Loses to decay to ~0; our 2.5% floor counts as ~0 | Bergsma 2025; Hägele 2024 |
| **Step decay** | Drops by 10× at fixed epochs | 0.3–0.75 points worse top-1 on ImageNet and CIFAR | He 2019; Loshchilov 2017 |
| **Warm restarts** | Repeated cosines | Reaches a good model faster; mixed for a single final model | Loshchilov 2017 |
| **One-cycle** | Up, then down | Its big wins were against untuned baselines: they measure "large learning rate plus decay", not shape | Smith & Topin 2017 |
| **Schedule-free** | No schedule; built-in averaging | Ties or beats cosine on several tasks, but a cooldown schedule matched or beat it | Defazio 2024; Hägele 2024 |

**What sets the gain.** "The schedule is mostly irrelevant" provided there is warm-up, a large enough total learning rate (the sum of the rate over all steps), and decay to near zero (Kaplan 2020). The peak learning rate interacts with the shape: changing the shape moves the best peak. So a fair test of a new shape re-tunes the peak.

## Weight averaging: a partial substitute for decay

- **Without decay, averaging closes part of the gap, not all of it.** Averaging weights (SWA, EMA) over a constant learning rate does not reach the loss of a cooldown (Hägele 2024). On 6 of 8 benchmark tasks, replacing decay with averaging was "consistently inferior" (Ajroldi 2025).
- **On top of decay, averaging adds a little; mid-run it adds a lot.** Checkpoint averaging cut mid-run validation loss substantially, and the gain became "minor" once the cosine had finished (Sanyal 2023).
- **The averaging window matters.** Image diffusion models often skip decay and rely on EMA. In EDM2 (Karras et al. 2024), with the EMA length fixed at 13% of training, the worst choice of when to start decaying the learning rate made FID (an image-quality score, lower is better) 72% worse; choosing the EMA length after training kept every choice within 10% of the best FID.

## What robot policies and the 1st place actually use

![Peak learning rates of robot policies, rescaled to batch 64](fig/_v/fig_lr_peaks.cbf03cf7fe.png)

| System | Raw peak | Batch | Rescaled to batch 64 (× √(64 / batch)) |
|---|---|---|---|
| 1st-place solution (π0.5), base rate | 1.36e-4 | 2,816 | 2.1e-5 |
| 1st-place solution, its action expert (2× base) | 2.72e-4 | 2,816 | 4.1e-5 |
| openpi π0 / π0.5 fine-tune default | 2.5e-5 | 32 | 3.5e-5 |
| openpi π0.5 fine-tune on LIBERO (a simulated single-arm benchmark) | 5e-5 | 256 | 2.5e-5 |
| ACT, on ALOHA (a low-cost two-arm robot), trained from scratch | 1e-5 | 8 | 2.8e-5 |
| GR00T N1 post-training | 1e-4 | 128 | 7.1e-5 |
| Diffusion Policy, from scratch | 1e-4 | 64 | 1e-4 |
| SmolVLA simulation fine-tune | 1e-4 | 64 | 1e-4 |
| **Ours** (copied from SmolVLA), action expert from scratch | 1e-4 | 64 | 1e-4 |
| Octo fine-tune | 3e-4 | 256 | 1.5e-4 |

"Our rate is 2.4–5× the π0 family's" compares our 1e-4 with 2.1–4.1e-5: 2.4× against the 1st place's action expert (the like-for-like part), 4.8× against its base rate.

| System | Schedule | Weight averaging |
|---|---|---|
| **1st-place RoboEval solution** (π0.5) | Cosine planned for 100k steps, **cut at 56k** by a 2.5k-step cooldown to 3e-6. Its action-expert weights train at 2× the base rate. Batch 2,816 | EMA 0.995, plus a "soup" of two checkpoints (0.65 / 0.35) |
| openpi π0 / π0.5 fine-tuning | Cosine 2.5e-5 → 2.5e-6, or constant 5e-5 for long runs | EMA 0.99–0.999 |
| SmolVLA | Cosine 1e-4 → 2.5e-6 (ours copies it) | none |
| Diffusion Policy | Cosine 1e-4 → 0 | EMA up to 0.9999. LeRobot (Hugging Face's robot-learning library) dropped it from its re-implementation after a test found no clear gain: 64.4% success with EMA vs 63.8% without |
| ACT, OpenVLA, RDT-1B | Constant | none |
| Octo, GR00T N1 | Cosine (Octo pretrains with inverse square root) | none |

- **Nobody in robot learning has tested schedule shape across seeds.** One single-seed table (SimVLA 2026) found constant beating cosine by 1.1 points.
- **The size of the learning rate matters far more than its shape.** In robomimic (a 2021 benchmark study of robot imitation learning), a learning rate of 1e-3 instead of 1e-4 cut the success of image-based policies by 35–63 (as summarised from the paper's §4.4; points or percent not re-checked).
- **Held-out loss and success part ways in robot learning too.** In robomimic, the checkpoint with the lowest validation loss succeeded 2.7% of the time; the best checkpoint, 80.7%. We see the same: our held-out flow loss rises after 1.5M samples while success keeps improving.
- **There is no clean consensus on the peak.** Rescaled to batch 64, the π0 family runs at 2–3.5e-5, and the 1st place's action expert (2× its base rate) at ~4.1e-5, against our 1e-4. But SmolVLA and Diffusion Policy use our value, and Octo fine-tunes higher. Our expert also trains from scratch, which usually tolerates a higher rate than fine-tuning. So a lower peak was worth one test, with no strong expectation either way. (Tested: 3e-5 cost 10 points; section "Experiments".)

## What this predicts for us

| Lever | Expected effect, from the literature | Can 320 scenes see it? | Measured (2026-11-28, 1M samples) |
|---|---|---|---|
| A different shape (linear, WSD) at the same peak | ≤1–2 points | No | Not run |
| Peak learning rate 3× lower or higher | Possibly several points: the size of the rate matters more than the shape | Maybe | 3.3× lower: **−10.0 [−15.3, −4.7]**. 3× higher: 21.6%, −2.8 [−8.4, +3.1] against E(a), level with the three-run average of 1e-4 (21.8%) |
| EMA on top of a full decay | Small | No | −1.6 [−6.9, +3.8] against the same run's last weights: no measurable change (the predicted small gain is still inside the interval) |
| EMA on a checkpoint without decay | Recovers part of the 7.5 points | Maybe | Not scored. On held-out frames the average beats the last weights early in training (48.9 against 51.3 mm at 0.25M samples) |
| Weight decay (ours is 0) | Unknown here; "critical" in data-limited multi-epoch language-model training (Kim 2025) | Maybe; it may also slow the rise in held-out loss after 1.5M samples | −3.8 [−9.4, +1.9]: nothing measurable at 1M; the rise past 1.5M is untested |
| Cooldown branches (the WSD trick) | A tie with cosine, but a decayed checkpoint at any length for ~20% extra compute | – (it is a measurement tool) | Both branches (2.4M, 4.8M), cut from a cosine run, sit on the training-length line |

## Experiments (run 2026-11-28)

Each 1M-sample training run costs ~$2.5 including its test; a test alone ~$0.7. Runs 1–5 (six jobs: run 1 has two branches) were submitted at 01:52 UTC and finished by 05:30 UTC. Run 6 was submitted at 11:22 UTC; its prediction and decision rule were written at 11:25 UTC, before training began at 11:35, and it reported by 15:30 UTC. Every result is on the same 320 test scenes; changes are against E(a) (24.4%) unless said otherwise, with a 95% interval from resampling scenes.

| # | Run | Why | Prediction, written before | Result |
|---|---|---|---|---|
| 1 | **Cooldown branches** from E(b)'s checkpoints at 2M and 4M: train 20% more (0.4M and 0.8M samples) with the learning rate decaying from its current value (77% and 27% of peak) to the floor as 1 − √(fraction done), then score | E(b)'s saved checkpoints sit partway down its cosine (77% and 27% of peak). Scored as they are, they would mix training length with an unfinished schedule, the problem that cost the pilot's 1M checkpoint 7.5 points. The branches give fully decayed points at 2.4M and 4.8M | 2.4M at 28–36%; 4.8M at 36–46% | **2.4M: 35.3%, within. 4.8M: 39.1%, within** |
| 2 | **Peak learning rate 3e-5** (the π0 family's value at our batch), floor scaled to match, 1M samples | Is our 1e-4 too high for this model? | Within ±5 points of E(a) | **14.4%: −10.0 [−15.3, −4.7]. Wrong.** −7.4 against the average of three baseline runs. Held-out loss 0.319 and position error 45.6 mm, worse than the baseline recipe's runs, EMA and weight decay (0.297–0.300 and 43.8–44.7 mm) |
| 3 | **EMA of weights (decay 0.999)** on the baseline recipe; the raw and the averaged weights of the same run are both scored | Does averaging add anything on top of a full decay? | Averaged within 0 to +3 points of raw | **Averaged 20.0% against raw 21.6%: −1.6 [−6.9, +3.8]**, just below the range, within noise of it |
| 4 | **Weight decay 0.5** on the baseline recipe | Ours is 0; in longer runs it may slow the rise in held-out loss | Within ±5 points; held-out loss at 1M no higher than E(a)'s 0.299 | **20.6%: −3.8 [−9.4, +1.9]; held-out loss 0.297. Within**, but the new-seed run without weight decay also reached 0.297, so the loss is not resolved |
| 5 | **E(a)'s recipe with a new random seed** | How far two training runs of one recipe differ. Every lever here is likely under 10 points, and one run per arm cannot separate that from run-to-run variance until it is measured | Within ±7 points of E(a) | **19.4%: −5.0 [−10.6, +0.6], within.** The same-seed rerun (run 3's raw weights): 21.6%, −2.8 [−8.1, +2.5] |
| 6 | **Peak learning rate 3e-4**, floor scaled to match (7.5e-6, 2.5% of peak), 1M samples | 3.3× lower cost 10 points. Is 1e-4 too low instead, i.e. does each step move the action expert too little? | 20–32% success; training stable | **21.6%: −2.8 [−8.4, +3.1], within**; the three-run average of 1e-4 is 21.8%. Held-out loss 0.290, the lowest of the 1M checkpoints; position error 43.66 mm, best by 0.2 mm (within one run's ~1 mm wobble) |

- **Why weight decay is 0.5, not the 0.1 first proposed.** AdamW shrinks each weight by a factor (1 − η·λ) per step, so its effect builds over about 1/(η·λ) steps (Wang & Aitchison 2024). At η = 1e-4 that is 100,000 steps for λ = 0.1, against a run of 15,625 steps, so 0.1 would barely act. λ = 0.5 gives 20,000 steps at the peak rate. The cosine, though, averages 51% of peak: summed over the run, η·λ comes to 0.40, so the weights felt 0.4 of a time constant (shrinkage to 67% if gradients did not push back). The dose was weaker than intended.
- **The EMA run doubles as a second noise measurement.** Keeping an average draws no random numbers, so its raw weights had E(a)'s seed and random-number stream; only the GPU's order of floating-point additions differed. Comparing it with E(a) shows how far that alone moves a run.

**What the results say.**

![Task success of the baseline recipe, its two reruns, and each change to it, on the same 320 test scenes](fig/_v/fig_recipe.89581264ef.png)

The figure measures every column against E(a). The EMA column is the same-seed run (third column) scored with its average weights, so averaging itself changed success by 20.0 − 21.6 = −1.6 points. The last two columns, E(c) and its rerun with a new seed, are a data-sampling change (the 1st-place solution's weighting of tasks and layouts), not a learning-rate experiment.

- **A lower peak learning rate hurts; a higher one gains nothing.**
  - 3e-5 lost 10 points and had worse held-out numbers than the other 1M runs of the recipe.
  - The simplest reading: with a fixed budget of 15,625 steps, a 3.3× smaller step covers less ground. Training longer, the other way to cover more ground, gains ~8 points per doubling. The same reading predicts a gain at 3e-4, and there was none (next bullets), so above 1e-4 something other than distance covered limits a 1M run.
  - Fine-tuning versus training from scratch does not explain it on its own: in the peak-rate figure, ACT trains from scratch at a low rate, and SmolVLA, Octo and GR00T N1 fine-tune at our rate or higher.
  - 3× higher, 3e-4, scored 21.6%: −2.8 [−8.4, +3.1] against E(a), almost exactly the three-run average of 1e-4 (21.8%). Training was stable. The prediction, written before, was 20–32%: within.
  - Its held-out loss was the lowest of the nine finished 1M checkpoints (0.290 against 0.297–0.302 for the baseline recipe's runs, EMA, weight decay and E(c)), a lead of 0.006, twice the 0.003 spread of the baseline recipe's three runs. Its position error was best by 0.2 mm (43.66 against 43.84 mm), far inside the ~1 mm that consecutive measurements of one run move. Success followed neither.
  - So success is flat in the peak from 1e-4 to 3e-4 and falls off steeply below 1e-4. In supervised terms, 1e-4 sits on the plateau of a step-size sweep, near its low edge.
  - The 12M-sample run kept 1e-4 and scored 53.4%. The rule, written before the result, was to switch to 3e-4 only on a clear win: at least 27.6% success and a held-out position error below 43.8 mm. 3e-4 met the position error only nominally (43.66 against 43.8 mm, within the ~1 mm that consecutive measurements move) and missed on success. In language models the best peak falls as training lengthens (Bjorck et al. 2024, arXiv 2409.19913), so a peak that only ties at 1M is less likely to win at 12M; that is untested here.

![One run's last weights against their running average, on held-out frames, through a 1M-sample cosine](fig/_v/fig_lr_ema.56152fc729.png)

- **EMA shows no measurable gain on top of a full decay, as the literature leads one to expect.**
  - A 0.999 average spans the last ~1,000 steps. There the cosine has already brought the learning rate below 4% of peak, so the weights barely move and the average nearly equals the last weights (held-out position error 44.6 and 44.4 mm at 1M).
  - Early in training, while the rate is high, the average is clearly better (2.4 mm at 0.25M samples). EMA would matter for a schedule that does not decay, such as the stable phase of WSD.
- **Weight decay did nothing measurable in a 1M run.** Two reasons it may not have had a chance: the cosine made the dose weak (0.4 of a time constant), and its proposed job, slowing memorisation, applies past 1.5M samples, which a 1M run never reaches.
- **Same seed does not give the same weights.** The same-seed rerun starts from E(a)'s exact weights (identical held-out numbers at step 0) and differs from 0.25M samples on, through GPU nondeterminism alone. In success it scored 2.8 points lower and the new seed 5.0 lower; both are within the test's noise, so neither source of training noise is visible at this test size.

**Not worth running:** swapping cosine for linear at the same peak, warm restarts, one-cycle, schedule-free.

## Caveats

- **Most literature numbers are language-model loss, not task success.** Turning "0.8–3% loss" into success points is an extrapolation.
- **No paper compares schedules in our regime:** multi-epoch, small-data imitation with a generative action head.
- **The rescaled peak rates use a heuristic** (lr ∝ √batch for Adam), stretched over batch sizes from 8 to 2,816, and they compare fine-tuning with training from scratch.
- **Our held-out-error figure** has two sample counts and one run per point.
- **The 2.4M and 4.8M cooldowns share their first 2M or 4M samples with E(b)**, so they are not independent points.
- **Each experiment is one training run.** Three runs of the baseline recipe span 19.4–24.4%, so single-run differences under ~5 points are noise. E(a), the baseline, is the best of the three; changes against it read ~2.6 points low.
- **Several numbers come from figures or summaries, not tables:** schedule-free's margins, the size of the 1−sqrt-over-linear advantage, and Wen 2024's results.

## Glossary

- **Learning rate (η)**: the step size of each weight update. **Peak**: its highest value, after warm-up.
- **Schedule**: how the learning rate changes over training. **Warm-up**: a short linear ramp from ~0 to the peak.
- **Decay / annealing / cooldown**: lowering the learning rate toward ~0, usually at the end.
- **Cooldown branch**: a short continuation from a saved checkpoint in which the learning rate decays to the floor; it turns a mid-schedule checkpoint into a finished one.
- **Cosine schedule**: a half cosine from the peak down to a floor at the run's last step.
- **WSD (warmup-stable-decay)**: warm-up, a long constant phase, then a short cooldown. Cooldowns can branch off the constant phase at any point.
- **Linear to zero**: the learning rate falls in a straight line to 0.
- **EMA (exponential moving average) of weights**: a running average of the weights, used for evaluation; decay 0.999 averages over ~1,000 steps.
- **SWA / LAWA / weight soup**: other ways of averaging weights from one run, or a weighted mix of two checkpoints.
- **Weight decay**: shrinks weights toward zero each step (a form of regularisation); AdamW applies it separately from the gradient step.
- **AdamW**: the optimiser. It scales each step by running estimates of the gradient's mean and variance (its "moments").
- **Sample / pass**: one training example (a frame and the 30 actions after it); a pass = samples ÷ 388,443 training frames.
- **Held-out hand-position error**: distance between the hand position in a generated chunk's 8th action and the demo's, on 19,655 frames from demos never trained on.
- **Task success**: the simulator's official success flag within the task's time limit.
- **Paired change**: success minus the baseline's, scene by scene on the same scenes; 95% interval from resampling scenes.
- **π0 / π0.5, openpi**: Physical Intelligence's robot foundation models and their training code. The 1st-place solution is built on π0.5.
- **E(a), E(b), the pilot run**: our runs. E(a) is the baseline, 1M samples. The pilot run had a cosine set for 3M samples and was scored at 1M and 3M. E(b) is 6M samples, cosine set for 6M. "2.4M (cooldown)" is E(b) at 2M plus a 0.4M-sample cooldown; "4.8M (cooldown)" is E(b) at 4M plus 0.8M.
- **Seed / GPU nondeterminism**: the seed fixes a run's random choices (initial weights, sample order); the GPU still adds numbers in a varying order, so two same-seed runs drift apart.
- **RoboEval**: a CoRL 2026 challenge of two-arm manipulation tasks in simulation. Its winner, the "1st-place solution", is built on π0.5.
- **Flow-matching loss**: the training objective, the error in the predicted direction from noise to the demo's actions at a random noise level.
- **Fine-tuning vs from scratch**: starting from pretrained weights vs from random ones.

## References

Ajroldi 2025 (arXiv 2502.06761) · Bergsma 2025, "Straight to Zero" (2502.15938) · Cohen 2021 (2103.00065) · Defazio 2024, schedule-free (2405.15682) · Hägele 2024, scaling beyond fixed durations (2405.18392) · He 2019, bag of tricks (1812.01187) · Hu 2024, MiniCPM (2404.06395) · Kaplan 2020 (2001.08361) · Karras 2024, EDM2 (2312.02696) · Kim 2025 (2509.14786) · Loshchilov 2017, SGDR (1608.03983) · Sanyal 2023, LAWA (2306.03241) · Smith & Le 2018 (1710.06451) · Smith & Topin 2017 (1708.07120) · Wang & Aitchison 2024, AdamW weight decay as an EMA (2405.13698) · Wen 2024, river valley (2410.05192). Robot practice: openpi (github.com/Physical-Intelligence/openpi, optimizer.py and config.py); the 1st-place repo (training/config.py, configs/trainer.yaml); SmolVLA (2506.01844); Diffusion Policy (2303.04137) and LeRobot PR #134; ACT (2304.13705); Octo (2405.12213); OpenVLA (2406.09246); GR00T N1 (2503.14734); RDT-1B (2410.07864); SimVLA (2602.18224); robomimic (2108.03298).

*Figures: roborl/reports/lrsched/make_lr_figs.py.*