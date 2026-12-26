<!-- Exported from the lab notebook tab "Winning recipe vs ours: missing steps" (2026-12-26). The winning solution is RoboEvalSolution at commit 05b530d; the follow-up is roadmap-winner-small.md. -->

# Winning recipe vs ours: which of its steps are we missing?

*25 Dec 2026.* Sources: the winning solution's repo (`RoboEvalSolution`, commit 05b530d) and our study of it (tabs "RoboEval 0–12"), against our own code (`roborl`) and run records (`roborl/results/`).

## The question

Our project started from the 1st-place solution of the CoRL 2026 RoboEval challenge. That solution is a π0.5 vision-language-action model (VLA), fine-tuned with RL, that scored 0.988 on the challenge score (RDS). Since then we have built our own small VLAs and run our own RL on them. Which steps of the winning recipe have we not done?

## The answer

**We have its starting point and almost none of what made it win.**

- **What we share with it:**
  - the same 5.7 hours of human demonstrations;
  - its action format, copied unchanged;
  - its evaluation code and the official scorer;
  - imitation of the demonstrations (behaviour cloning, **BC**), on much smaller models.
- **What we are missing:** everything it did after BC. There are four groups:
  1. **RL that changes the policy's own weights.** The winner labels every frame of its own rollouts as better or worse than expected, retrains on those labels, and at test time asks for the "better" version. This needs value heads on the policy, a reward equal to the challenge score, and guidance at inference.
  2. **Extra clean training data:**
     - scripted demonstrations from controllers that read the simulator's true object positions;
     - scripted runs with a deliberate mistake followed by a recovery;
     - recovery episodes branched off the policy's own failures.
  3. **Choosing and tuning at inference:**
     - several sampled action chunks per step, the best picked by a value head;
     - guidance strength, a low noise level, and about 19 settings per task, tuned while it collected data.
  4. **A final weight average of two checkpoints,** with the settings tuned again on it.
- **What the author credits each with.** The paper has no ablations, so this is the author's account of the score over time (table below):
  - the RL loop alone reached about 0.85 in 2 days on 1 GPU;
  - the extra clean data took it to about 0.97–0.98, the largest single step;
  - the final average and re-tuning added about 0.01.
- **Our only RL, DSRL, is not part of the winning recipe.** DSRL leaves the model's weights frozen and learns to steer the random noise its action generator starts from. It took a different road from the winner's, and the comparison below treats it that way.
- **Two of our own unconfirmed findings point the same way as the winner's tuned settings:**
  - lowering the noise temperature to 0.3 gave us +7.5 points, not yet confirmed. The winner's settings use 0.10–0.40 on all 8 tasks;
  - a gripper threshold of 0.7 gave us +2.5. The winner's thresholds are 0.57–0.90 on every task; ours is 0.5.

**My recommendation, in order:**
1. A $2.50 check on fresh test scenes. It also answers option B's open question.
2. The winner's RL method, small, on our best model. That is the "RL that updates the weights" we had already named as next.
3. Alongside it, scripted demonstrations added to BC, the step the author credits most.

Details and costs are below.

**The winner's score at each stage, as the author reports it.** The rows come from different sets of test scenes, so compare them with care.

| Stage of the winning run | Challenge score (RDS) | Measured on |
|---|---|---|
| Human demonstrations, replayed under the rules | 0.875 | the demo set |
| RL loop only, about 2 days on 1 GPU | about 0.85 | its own collection episodes |
| + scripted data, injected mistakes and recovery | about 0.97 (0.98 on held-out scenes) | collection episodes |
| Best single checkpoint, settings tuned | 0.981 | 500 held-out episodes per task |
| Average of two checkpoints, settings re-tuned | **0.990** | 500 held-out episodes per task |
| Organisers' final evaluation | **0.988** | 1,000 hidden episodes per task |

**Where we stand on the same scale.** Our best BC model scores RDS 0.590 (63.4% success). RDS also rewards safety, speed and two-arm coordination, which is why it sits below the success rate. We have not measured RDS after DSRL. Our models are 7–9 times smaller than π0.5 in total, train only 99–148M parameters against its 2.83B, and keep their pretrained vision and language parts frozen, so the levels are not comparable. Only the steps are.

## Words used here

| Term | Meaning, from the supervised-learning side |
|---|---|
| Value head | An extra output trained to predict how the episode will end, such as the chance of success or the progress made, from the current camera images. Regression or classification on future outcomes. |
| Advantage | How much better a stretch of an episode went than the value head expected. It is computed from the rewards and the value predictions with GAE, a standard smoothing of those differences. |
| Advantage-conditioned training | Like a class-conditional generator whose class label is "this went better than expected". Each training frame gets that label as an extra input token, and at test time the label is set to "better". |
| CFG (classifier-free guidance) | As in diffusion image models: run the model with and without the label, and push the output past the labelled version by a factor (2.5–9.4 here). |
| Thompson sampling | A bandit method. Keep a probability model of how each setting affects the score, draw one setting per episode from it, and update the model on the result. |
| Scripted controller | A hand-written program that reads the simulator's exact object positions, which a camera policy never sees, and does the task near-perfectly. |
| DSRL | Our RL so far: a small network picks the starting noise of the frozen BC model's action generator, trained with SAC (a standard off-policy RL method). |

## Step by step

✅ have · 🟡 partly · ❌ missing · ⛔ out of reach on our budget

### Data

| Winner's step | Ours | |
|---|---|---|
| The 3,060 human demos, 30 task variants | The same demos | ✅ |
| Actions as 30-step chunks of end-effector moves relative to the chunk start | Copied unchanged (`vla/action_repr.py`) | ✅ |
| Sampling weights: the scored layout ×2, tasks balanced, frames where nothing moves down-weighted, frames after success dropped | Built as `--sampler winner`, minus the static-frame weighting. Tested at 1M samples: +3.5 points over two runs, under the bar we set, so not adopted | 🟡 |
| All 5 cameras at 256 px | 3 cameras (head and both wrists). The winner's tuned settings hide the front camera on 5 tasks and the external one on 6, so the 2 we leave out matter little | 🟡 |
| Image augmentation (colour, crop, cutout), and dropping whole cameras, the state or the velocities during training | None. Our image features are computed once and cached, so every pass sees identical inputs | ❌ |
| Scripted demonstrations: about 200k generated over the run, with full score in over 99.5% of episodes | None. The controllers ship ready-made in the winner's repo (`sim/scripted_*.py`); only its simulator tests have been run here | ❌ |
| Injected mistakes followed by a scripted retry (LiftPot, StackTwoBlocks) | None | ❌ |
| Recovery: replay a failed episode to the point where the value head lost hope, then continue with the policy or a controller; keep only full-score endings | None. It needs value heads to find the branch point | ❌ |

### Model

| Winner's step | Ours | |
|---|---|---|
| π0.5, about 2.83B parameters, all of it fine-tuned | Frozen SmolVLM2 backbones with a trained action expert of 99–148M parameters (nano, micro16, SmolVLA's expert). Fine-tuning a model of π0.5's size needs an 80–141 GB GPU | ⛔ by design |
| A learned token per task | Each task's instruction sentence, read by the frozen language model | 🟡 equivalent |
| Value heads: success, progress, stages reached, and 11 cost-to-go terms (time, path length, collisions…) | None. Our only critics are DSRL's separate networks | ❌ |
| A Q head that scores each sampled action chunk | None | ❌ |
| Advantage token, so one network is both the plain policy and the "better" policy | None | ❌ |
| Smaller extras: 30 per-dimension state tokens, a learned mix of the backbone's layers, an auxiliary next-token loss on compressed actions | None. Their effect was never measured, even by the winner | ❌ minor |

### Training

| Winner's step | Ours | |
|---|---|---|
| Flow matching with π0's time distribution, cosine learning rate, AdamW | The same | ✅ |
| Weight averaging during training (EMA 0.995), with the averaged weights served | Tested at 1M samples: no measurable gain, not used | 🟡 tested |
| Flow-matching details: noise correlated across the chunk, loss weighted per step, 10 noise draws per image | None. Their effect was never measured | ❌ minor |

### RL

| Winner's step | Ours | |
|---|---|---|
| Reward equal to the challenge score: success, progress, safety, speed and coordination, split into per-step pieces | The winner's code is used only in a teaching exercise (`exercises/A_reward_gae`). DSRL's reward uses only success and progress | 🟡 |
| Advantages from the value heads and GAE, then labelled better or worse | Exercise only | ❌ |
| Retraining the whole policy on its own rollouts with the advantage token (the winner's RL) | Never run. Our RL, DSRL, keeps the weights frozen | ❌ |
| A collector and trainer running together, with new data swapped in and old data fading out | DSRL has its own collector and learner, but for the noise-steering network. Our evaluation job already runs the winner's collection script and records every step's score inputs; it uploads the camera frames only if switched on (`UPLOAD_STORE_IMAGES=1`) | 🟡 |

### Inference

| Winner's step | Ours | |
|---|---|---|
| 2–6 sampled chunks per step, the best picked by the Q head | One chunk | ❌ |
| CFG strength 2.5–9.4 per task | None (no advantage token) | ❌ |
| Noise temperature 0.10–0.40 | 1.0. Temperature 0.3 gave +7.5 points on one model (interval +0.6 to +14.7, p 0.053); the fresh-scene confirmation was never run | 🟡 |
| Per-task gripper threshold (0.57–0.90), replan interval, speed, denoising steps | One global setting. A one-at-a-time sweep on one model: gripper 0.7 +2.5, 5 denoising steps +1.2, 20 denoising steps −4.1, the rest within ±1 | 🟡 |
| About 19 settings tuned per task by Thompson sampling during collection | None (planned as exercise C) | ❌ |
| Blending each new chunk into the unexecuted part of the last one (inpainting) | Off | ❌ |
| Stall detection: when progress stalls, raise the noise and take the best of all candidates for 3 steps | None | ❌ |

### Final step and evaluation

| Winner's step | Ours | |
|---|---|---|
| Average of two checkpoints, settings re-tuned: 0.981 → 0.990 | None | ❌ |
| Official scorer; target is the challenge score (RDS) | Same scorer. We lead with success and report RDS alongside | 🟡 |
| Held-out test scenes: 500 per task, never used for decisions | All 54 of our BC evaluations used the same 320 scenes (the pilot used the first 160 of them), and every decision so far was made on them. A fresh set exists (`SEED_START=100040`) and has never been used | 🟡 |
| L0 in our reproduction plan: the released checkpoint evaluated | Done on 25 Nov: 375 of 377 successes | ✅ |

## What we did that the winner did not

- **DSRL,** noise-steering RL on a frozen model: 4 versions and over 90 runs, 80 of them across 8 tasks, 5 BC models and 2 sizes. It lifts the 8-task average to about 59–71% success (each run's best test).
- **The BC lever study:** training length is the main lever, about 8 points per doubling.
- **The size test:** one size step is worth about 5 points, before and after RL.
- **The pretrained-expert test (option B):** no head start from robot pretraining, and a late lead of 5.9 points that is not yet confirmed.

These taught us how far a frozen model can be pushed without changing its weights. The winning recipe goes the other way: it changes the weights, and it adds cleaner data.

## What I recommend, in order

**1. Check on fresh scenes, now. About $2.50 expected, $4 at worst case, within the current cap.** Two evaluation jobs on the 320 never-used scenes:
- the pretrained and scratch 6M models of option B at the default noise. This settles option B's open +5.9;
- the pretrained 6M model at noise temperature 0.3. This settles our +7.5 finding, which the winner's settings support.

If both hold, the pretrained model at low noise becomes the base for step 2. This replaces B+: more DSRL is not on the winner's road.

**2. The winner's RL, small, on that model.** About $10–15 per round; 3 rounds is about $30–45, plus a few days of building (my estimates). This is the step we had already named as next, "RL that updates the model's weights":
- Add value heads (success, progress, stages) and an advantage token to our action expert.
- Collect about 2,000 episodes with our evaluation job, keeping the camera frames.
- Compute advantages with the winner's own scripts. They read the per-step score inputs our collection already records, plus the value heads' predictions, which our server would return once the heads exist.
- Retrain on demos plus collection with the token, then evaluate with and without CFG.
- Repeat 2–3 times.

It teaches the core of the winning method. Our tab "RoboEval 10" judged that every part of it transfers to a small model.

**3. Scripted demonstrations added to BC, alongside step 2. About $20–30 (my estimate).**
- Run the winner's controllers for about 250 full-score episodes per task. That is 2,000 in all, two thirds as many as the human demos.
- Cache their image features, train one 6M BC run on demos plus scripted, and evaluate on fresh scenes.

It tests the lever the author credits most, and it needs no RL. How fast the simulator records every frame on our cloud nodes is untested, so the cost could be off by 2×.

**Later, once value heads exist:**
- best-of-k chunks ranked by the value head (evaluation only, about $1 a test);
- a search over per-task settings;
- recovery episodes;
- averaging two checkpoints (a few lines of code and one evaluation).

**Out of reach, or not worth it here:**
- fine-tuning a model of π0.5's size: an 80–141 GB GPU and thousands of dollars (tab "RoboEval 8");
- image augmentation: it would mean recomputing image features at every step instead of caching them, several times the cost of training. Dropping cameras, the state or the velocities during training is the cheap part of it and can come with step 2;
- the winner's unmeasured model and loss extras.

## Notes

- **The winner's credit per step is the author's own account.** The paper has no ablation table. The score milestones come from different scene sets and cannot be compared exactly.
- **One error fixed along the way.** [Next size: micro16 five-checkpoint RL test](roadmap-next-size.md) listed the wrong step limits for LiftPot and BookShelf. The runs used 200 and 800 steps; the tab said 400 for both. Corrected there; it changes no result.
