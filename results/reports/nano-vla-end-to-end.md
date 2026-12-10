<!-- Exported from the lab notebook tab "Nano VLA end to end" (last edited 2026-11-27). Figures are in fig/; the training and eval records behind them are in ../training, ../eval, ../dsrl, ../levers and ../logs. -->

# Nano VLA end to end

Every number on this page was recounted from the training cache's own arrays or traced to the code that produced it.

**The short answers.**

- **Which dataset?** One. Every training sample comes from RoboEval's public demos: 3,060 episodes that people recorded by teleoperating the simulated robot in VR. They hold 411,158 frames at 20 Hz, 5.7 hours in total, across 30 variations of the 8 tasks. There is no other robot data: no DROID, no pretraining on other robots, no simulated rollouts. The only outside knowledge sits in the frozen SmolVLM2, which was pretrained on images, video and text, not on robots.
- **Are we repeating passes over one small dataset?** Yes. "3M" means 3.0 million frames drawn at random, which is **7.7 passes** over the same 388,443 training frames. "1M" is 2.6 passes.
- **What are 1M and 3M?** Two checkpoints of **one** training run, taken a third of the way through and at the end. They are not two datasets or two runs.
- **What the audit found.** Nine pipeline choices were never written down (§6). The biggest: the eval only uses one of the four object layouts, and that layout is only 29.6% of what we trained on.

## Units used on this page

| Word | Meaning here | Count |
|---|---|---|
| Episode (demo) | One recorded attempt at a task, start to finish | 3,060 |
| Frame | One moment of an episode at 20 Hz: camera images + robot state + the action taken | 411,158 |
| Variation | One task with one object-layout rule: fixed, random position, random rotation, or both | 30 = 8 tasks × 3–4 |
| Sample | One frame drawn for training, paired with its next 30 actions as the target | 3.0M drawn by the end |
| Pass (epoch) | Samples drawn ÷ training frames | 2.6 at 1M, 7.7 at 3M |
| Optimizer step | One gradient update on 64 samples | 46,875 |
| Chunk | The 30 actions (1.5 s) the policy predicts at once; 8 are executed | – |
| Sim step | One 0.05 s control step in the simulator | 200–800 per eval episode |

## 1 · The pipeline, stage by stage

![From human demos to the sim score, with the count at every stage](fig/e2e/fig_e2e_pipeline.png)

| Stage | What happens | Count out | Where it is defined |
|---|---|---|---|
| 1 · Demos | People drive the simulated robot by VR teleoperation; recorded at 500 Hz | 3,812 demos | RoboEval README, `helen9975/RoboEval_data` |
| 2 · Public dataset | RoboEval's authors re-ran every demo at 20 Hz and kept those whose replay still scored | 3,060 episodes · 411,158 frames · 30 variations | HF `helen9975/roboeval_ee_delta_20hz_scaled` |
| 3 · Feature cache (once, ~$3) | For every frame: 3 of the 5 cameras through the frozen SigLIP encoder + connector → 3 × 64 tokens. Also stored: the robot state and the next 30 actions | 411,158 rows · 91.7 GB | `vla/cache_features.py` |
| 4 · Split | Drop each episode's last row (no next action). Hold out every 20th episode | 388,443 training frames (2,907 episodes); 19,655 held out (153 episodes) | `vla/train.py` `Demos` |
| 5 · Training (~$4.6) | 46,875 steps × 64 frames, drawn uniformly at random with replacement; only the 99.3M action expert updates | 3.0M samples; checkpoints at 1M and 3M | `vla/train.py` |
| 6 · Policy | Frozen SmolVLM2 reads 3 images + instruction; the expert denoises 30 actions; execute 8, re-plan | One decision per 0.4 s | `vla/policy.py`, `vla/serve.py` |
| 7 · Sim eval (~$0.5) | 8 tasks × 20 new scenes, random position + rotation layout only | 160 episodes → success, progress | `anyscale/jobs/eval_vla.sh`, RoboEvalSolution `scripts/rollout.py` |

## 2 · Where the samples came from

![Training frames per task, split by object layout; blue is the layout the eval uses](fig/e2e/fig_e2e_data.png)

The sampler draws frames uniformly, so each task's share of the 3M samples equals its share of training frames. Long tasks and tasks with more demos get more samples. Nothing balances them.

| Task | Demos (all layouts) | Training frames | Share of the 3M samples | Eval-layout demos | Eval-layout share of the task | Samples drawn at 3M (all / eval layout) | 3M success on the shared scenes |
|---|---|---|---|---|---|---|---|
| PackBox | 423 | 74,240 | 19.1% | 99 | 21% | 573k / 121k | 58% |
| StackTwoBlocks | 492 | 56,238 | 14.5% | 141 | 24% | 434k / 103k | 20% |
| RotateValve | 337 | 49,012 | 12.6% | 115 | 39% | 379k / 148k | 39% |
| PickSingleBookFromTable | 371 | 45,885 | 11.8% | 92 | 22% | 354k / 79k | 24% |
| LiftTray | 400 | 44,329 | 11.4% | 154 | 46% | 342k / 158k | 65% |
| StackSingleBookShelf | 210 | 43,156 | 11.1% | 73 | 30% | 333k / 100k | 15% |
| CubeHandover | 406 | 38,724 | 10.0% | 101 | 37% | 299k / 111k | 41% |
| LiftPot | 421 | 36,859 | 9.5% | 77 | 24% | 285k / 68k | 58% |
| **All** | **3,060** | **388,443** | 100% | **852** | **29.6%** | **3.0M / 888k** | **40%** |

- **The four layouts per task.**
  - Fixed: the same object pose every time.
  - Random position: a random grid cell with jitter.
  - Random rotation.
  - Random position + rotation: the challenge's scored layout, and the only one our eval runs.
  RotateValve and StackSingleBookShelf have no rotation-only variation, so they have three layouts.
- **Data volume does not predict success.** LiftPot gets the fewest samples (9.5%) and is among the best tasks (58%). StackTwoBlocks gets the second most (14.5%) and scores 20%. Its demos mostly never grasp the second block (tab "RoboEval 1"), so more of them never show the step our policy misses.
- The full per-variation table is in `~/data/learnrl/reports/e2e/data_by_variation.csv`.
## 3 · One training sample, exactly

A sample is one demo frame paired with what the demonstrator did next. The frozen parts turn the frame into tokens. The trained expert learns to turn noise into the next 30 actions, conditioned on those tokens.

| Part | What it is | Shape | Trained? |
|---|---|---|---|
| Images | Head, left-wrist and right-wrist cameras at that frame. Stored at 256 px, upsampled to 512 px, then SigLIP + connector | 3 × 64 tokens × 576, fp16, cached | No (computed once) |
| Instruction | One fixed sentence per task, e.g. "Use both grippers to pick up the breakfast tray and raise it." | ~20 tokens | No |
| Language model | SmolLM2-135M reads images + instruction (the "prefix") and hands its per-layer keys/values to the expert | 221 tokens | No, forward only |
| Robot state | 14 arm joint angles, 2 gripper openings, 14 arm joint speeds, normalised | 30 numbers | (input) |
| Target | The demonstrator's next 30 actions (1.5 s): each hand's position and rotation relative to now, plus 2 gripper commands. Steps past the episode end are masked | 30 × 14 | (target) |
| Loss | Flow matching: draw a noise level t ~ Beta(1.5, 1) and Gaussian noise, mix them with the target, and regress the velocity (noise − target), MSE | scalar | **Only the 99.3M expert** |

- **The timing convention.** Each stored frame shows the scene after the previous action, so a frame's chunk starts at the next action.
- **Repeated draws are not identical copies.** Each time a frame is drawn, it gets a fresh noise level and fresh noise, as in diffusion training. The input pair, however, is exactly the same each time: with cached features there is no image augmentation.
- **One optimizer step = 64 samples.** Learning rate: 1,000 warm-up steps to 1e-4, then cosine decay to 2.5e-6 at step 46,875.

## 4 · What 1M and 3M mean

"1M" and "3M" count **samples drawn during training**, not data. Both come from **one training run** (`nano_bc1`) over the same 388,443 frames: 1M is that run's checkpoint a third of the way through.

| Checkpoint | Optimizer steps | Samples drawn | Passes over the 388,443 frames | Learning rate at that point | Cost so far |
|---|---|---|---|---|---|
| nano 1M | 15,625 | 1.0M | **2.6** | 7.8e-5 (78% of peak, mid-schedule) | ~$1.5 of training |
| nano 3M | 46,875 | 3.0M | **7.7** | 2.5e-6 (end of the decay) | ~$4.6 of training |

- **So yes, we repeat passes over one small dataset.** 7.7 passes over 5.7 hours of demos. Consecutive frames at 20 Hz are nearly identical, so the effective dataset is closer to 2,907 trajectories than to 388k independent examples.
- **Draws are random, so per-frame counts vary.** With replacement, a frame's count is roughly Poisson. By 1M samples about 7.6% of training frames had never been drawn; by 3M, 0.04%.
- **That is normal for behaviour cloning on demos this size.** Our first plan was 20M samples (~49 passes), cut to fit the $25 per-job cap. Held-out flow loss started rising after ~1.5M samples (3.9 passes): the model begins to memorise the training frames. Sim success still improved up to 3M (§1 of tab "Small-VLA pilot").
- **The confound.** The 1M checkpoint was taken mid-schedule, while the 3M one had its learning rate fully decayed. "1M vs 3M" therefore mixes more passes with annealing. Run E(a) (a separate 1M run with its own full schedule) separates the two.

## 5 · The evaluation, exactly

| Item | Value |
|---|---|
| Scenes | 8 tasks × 20 = 160 episodes. Seed = 100000 × (task number) + k, k = 0–19; the seed sets the object poses, while the robot always starts in the same pose. These are new random draws, not demo scenes |
| Layout | Random position + rotation only, the challenge's scored layout: objects on a random grid position with jitter, rotated by up to ±30° or by any angle, depending on the task |
| Time limit | LiftPot, LiftTray 200 steps (10 s) · PickSingleBook 300 (15 s) · StackTwoBlocks, CubeHandover, PackBox, RotateValve 400 (20 s) · StackSingleBookShelf 800 (40 s). 20 steps per second |
| Policy loop | Send 3 camera images (256 px) + state → get 30 actions → execute the first 8 (0.4 s) → repeat. The simulator pauses while the policy thinks, so speed does not matter |
| Actions → robot | Hand pose changes go through inverse kinematics to joint targets, capped at 2.175 rad/s per joint. Grippers: 0 open / 1 closed, thresholded at 0.5 |
| Success | The task's own geometric check, every step (e.g. LiftTray: both grippers holding, tray off the table, raised ≥ 5 cm). Fail early if an object hits the floor |
| Stage progress | Share of the task's sub-goals ever reached (2–5 per task) |
| Policy noise | Not seeded, so a rerun gives different episodes. Exact replays use the recorded actions instead |

**The π0.5 reference** is the released 1st-place policy, run earlier (L0) with the same rollout code, seeds and evaluator. It stopped at 377 of 400 episodes, so 150 of our 160 scenes have a π0.5 episode; it succeeded on all 150. It ran with its own tuned settings (per-task re-planning 7–25 steps, several candidates ranked by its critic, guidance) and its own camera set.
## 6 · Gaps this audit found

Tracing the pipeline end to end turned up choices we never stated. Some of them differ from what the 1st-place solution does.

| Gap | What we do | What the 1st-place solution does | Likely effect |
|---|---|---|---|
| **The eval's layout is a minority of training** | Draw frames uniformly across all 30 variations. Only 29.6% of training frames have the eval's random position + rotation layout | Samples the eval layout 2× | Most training goes to layouts the eval never shows. They still teach shared skills, so the net effect is unknown |
| **Long tasks get more training** | Uniform over frames, so PackBox (19% of frames) gets twice LiftPot's share (9.5%) | Balances tasks: weight ∝ frames^−0.5 | Short tasks see fewer samples per episode |
| **Frames after success are kept** | Every frame is trained on, including the demonstrator moving on after the task is already done | Trims frames after success | Some training goes to motion that does not matter for the task |
| **Language is a task label** | One fixed sentence per task; the demos' other 9 paraphrases are unused | The same idea, taken further: a learned task token, with the 527M vocabulary table removed | Fine for 8 tasks. Nothing is learnt about language, by either model |
| **Still frames count fully** | A frame where the demonstrator barely moves for the next 1.5 s weighs as much as a reach or a grasp | Down-weights those frames (next-30-step hand motion under 1–4 mm) | Small: by that rule only 2.3% of our training frames are still (6.6% in CubeHandover, 4.4% in PackBox). It cannot explain the hovering |
| **Two cameras and the finger joints are dropped** | Head + 2 wrist cameras; 30 of the 38 state numbers | 5 cameras, some hidden per task | Possibly fewer depth cues; untested |
| **No image augmentation** | Features are cached, so every pass sees identical inputs | Unknown | May speed up memorising: held-out loss rises after ~4 passes |
| **Imperfect demos are copied as-is** | All 3,060 kept demos weighted equally | Human demos get a fixed low advantage (−1); scripted demos (+1) replace them where they are flawed | We copy their shortcuts: StackTwoBlocks, PackBox, and a third of the LiftTray demos, which fail the task's own check when replayed |
| **Eval noise is not seeded** | The policy's starting noise is random per run | The official evaluator seeds it per episode | Reruns of one scene differ. Paired comparisons stay valid, since the scenes are fixed |

## 7 · What this changes for the next runs

The schedule runs E(a) and E(b) keep the recipe unchanged, so they test only training length and annealing.

**Proposed addition: E(c), about $2.** A 1M-sample run with the same full schedule as E(a), sampling the eval layout 2×, balancing tasks and trimming post-success frames, as the 1st-place solution does. Still-frame weighting can be left out (2.3% of frames). These are index changes in the sampler, so the cache does not need rebuilding. Comparing E(c) with E(a) answers whether the data mix matters at our scale.

## Caveats

- **Exact vs sourced counts.** The training counts (frames, episodes, split, shares) are recomputed from the cache arrays with the trainer's own split rule, and match the training log exactly (388,443 / 19,655 / 153). The demo provenance (3,812 recorded, the replay filter, VR teleoperation) comes from RoboEval's documentation. Who the operators were, and how many, is not published.
- **Draws are expected values.** "Samples drawn at 3M" per task is the share × 3M. The real counts differ by sampling noise (well under 1%).
- **Frames are not independent examples.** Neighbouring frames at 20 Hz are nearly identical, so the effective data is closer to 2,907 trajectories than to 388k examples. Held-out episodes are whole episodes, so the held-out metrics are not inflated by near-duplicates.
- **Success column.** These are the 150 scenes shared with π0.5, 17–20 per task, so per-task rates carry intervals of about ±20 points. Data volume vs success across 8 tasks is an anecdote, not a correlation.
- **Still-frame share** uses the 1st-place solution's rule on our cached chunks. Rotations are composed rather than summed, a negligible difference at these sizes.
- **Post-success frames.** We did not measure how many there are: the cache does not keep the reward column that marks success.

## Glossary

- **VLA**: vision-language-action model: images and an instruction in, robot actions out.
- **SmolVLM2-256M**: a small open vision-language model (Hugging Face). Its parts here: SigLIP (the image encoder, 86M), the connector (7M, compresses each image to 64 tokens), and SmolLM2-135M (the language model). Frozen: never updated.
- **Action expert**: our new 99.3M-parameter transformer that outputs the action chunk while attending to the language model's internal states. The only trained part.
- **Prefix**: what the frozen language model reads: 3 × 64 image tokens + markers + the instruction, ~221 tokens.
- **Feature cache**: the frozen encoder's output for every frame, computed once and stored (fp16, 91.7 GB). It makes training ~6× faster but rules out image augmentation.
- **Behaviour cloning (BC)**: supervised learning of the demonstrator's actions from observations.
- **Flow matching**: train a network to predict the velocity that carries noise to the target. To act, start from noise and integrate it (10 steps here). The noise level t is drawn from Beta(1.5, 1), as in π0.
- **Teleoperation**: a person controls the robot live; here with a VR headset and controllers, in simulation.
- **ee_delta, 20 Hz, scaled**: actions are changes of each hand's pose (end effector), sampled 20 times per second. "Scaled" means the joint-speed limit is enforced by slowing the whole motion rather than clipping joints.
- **Layout / variation**: how the scene randomises the object: fixed, random position, random rotation, or both ("PositionAndOrientation", the scored one).
- **Held-out episodes**: every 20th episode (153), never trained on; used for the validation loss and sampled-action error.
- **Cosine schedule**: the learning rate rises linearly for 1,000 steps, then decays along a half cosine from 1e-4 to 2.5e-6.
- **Seed / scene**: the number that sets an episode's random object poses. Eval seed = 100000 × task number + k.
- **Stage progress**: share of a task's sub-goals (2–5) ever reached in an episode.
- **Inverse kinematics**: turning a desired hand pose into joint angles.
- **L0**: our evaluation of the released 1st-place π0.5 policy on the same seeds; the reference on every success number.
- **E(a), E(b), E(c)**: proposed runs: a 1M run with its own full schedule; a 6M run; a 1M run with the 1st-place solution's data weighting.