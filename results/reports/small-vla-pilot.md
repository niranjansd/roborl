<!-- Exported from the lab notebook tab "Small-VLA pilot" (last edited 2026-11-28). Figures are in fig/; the training and eval records behind them are in ../training, ../eval, ../dsrl, ../levers and ../logs. -->

# Small-VLA pilot

**Final checkpoint (3M samples): the nano VLA succeeds in 39% of episodes (62 of 160; 95% interval 31–46%). The released π0.5 solution succeeds in 100% of the same scenes. Training 3× longer more than doubled success, from 17% at 1M samples (+22 points, 95% interval +13 to +31, same 160 scenes), even though the held-out loss rose over that stretch.** It goes to the right object; it fails on precise grasps and on the second hand of two-handed tasks.

| Job | What it does | Cost (one L4) | Result |
|---|---|---|---|
| ① Cache | Encode every demo frame once with the frozen vision encoder | 2.9 h, ~$3 | 411,158 frames × 3 cameras → 91.7 GB |
| ② Train | Behaviour cloning: the action expert imitates the demos | 4.4 h, ~$4.6 | 3.00M samples, checkpoints at 0.5/1/2/3M |
| ③ Evaluate 1M | 20 episodes per task in the simulator, recorded | 29 min, ~$0.5 | **17%** (27/160) |
| ③ Evaluate 3M | The same 160 scenes, final checkpoint | 28 min, ~$0.5 | **39%** (62/160) |

The whole pilot cost about $9 of the $200 budget.

**What "1M" and "3M" mean.** Training samples drawn by **one** training run, read at two checkpoints: 2.6 and 7.7 passes over the same 388,443 frames. All of them come from one dataset, RoboEval's 3,060 human demos (5.7 h, 30 variations of the 8 tasks), sampled uniformly. Only 29.6% of those frames have the object layout the eval uses. Full breakdown: tab "Nano VLA end to end".

## 0 · Per task, against the released solution

![Success and stage progress per task: released π0.5, nano at 1M and 3M samples, on the same 150 scenes](fig/_v/fig_pilot_tasks.c72ae545ef.png)

The figure uses the 150 scenes where all three runs have an episode; our earlier π0.5 run is missing 10 of our 160 seeds. On those 150 scenes, π0.5 succeeded in all of them. The table counts all 160 of the nano episodes.

| Task | π0.5 (n) | Nano 1M | **Nano 3M** | 3M failures stopped at (sub-goals: episodes) | Gripper flips, 1M → 3M (median) |
|---|---|---|---|---|---|
| LiftTray | 20/20 | 6/20 | **13/20** | 1/4: 2 · 2/4: 3 · 3/4: 2 | 2 → 2 |
| LiftPot | 19/19 | 7/20 | **12/20** | 0/4: 1 · 1/4: 5 · 2/4: 2 | 2 → 2 |
| PackBox | 19/19 | 3/20 | **11/20** | 1/5: 3 · 2/5: 5 · 3/5: 1 | 0 → 0 |
| RotateValve | 18/18 | 2/20 | **8/20** | 0/4: 5 · 1/4: 2 · 2/4: 3 · 3/4: 2 | **9 → 2** |
| CubeHandover | 17/17 | 5/20 | **7/20** | 0/3: 4 · 1/3: 8 · 2/3: 1 | 8 → 7 |
| StackTwoBlocks | 20/20 | 3/20 | **4/20** | 0/3: 3 · **1/3: 12** · 2/3: 1 | 10 → 11 |
| PickSingleBookFromTable | 17/17 | 1/20 | **4/20** | 0/2: 12 · 1/2: 3 · 2/2: 1 | 2 → 2 |
| StackSingleBookShelf | 20/20 | 0/20 | **3/20** | 0/4: 9 · 1/4: 5 · 2/4: 3 | 5 → 4 |
| **All** | 150/150 | 27/160 (17%) | **62/160 (39%)** | 88 ran out of time, 10 dropped a book on the floor | |

Sub-goals are the evaluator's stages. For LiftPot they are: left hand grasps, right hand grasps, pot lifted, pot lifted level with both hands. For StackTwoBlocks they are: one block grasped, the other block grasped, blocks stacked. So "1/3" there means one block in hand and the second never grasped.

## 1 · Training longer more than doubled success

![Seed-paired change from 1M to 3M samples, per task: success and stage progress](fig/_v/fig_pilot_paired.9c982db531.png)

Both checkpoints played the same 160 scenes, so each scene is its own control. What counts is the scenes where they disagree:

- **49 scenes only 3M solved and 14 only 1M solved.** If the two checkpoints were equally good, each disagreement would be a coin flip; 49 against 14 has p < 0.001 (exact McNemar test).
- **Success rose by 22 points** (95% interval +13 to +31, scenes resampled within each task). Stage progress rose from 31% to 50% of sub-goals.
- **Every task improved, but not equally.** LiftTray, PackBox, RotateValve and LiftPot moved the most. StackTwoBlocks (+1) and CubeHandover (+2) barely moved. Per task, n = 20, so only PackBox and LiftTray separate from zero on their own.
- **14 scenes went from success to failure.** The policy is near a decision boundary on many scenes, so one episode per scene is a noisy reading. Read rates, not single episodes.

| Task | Only 1M solved | Only 3M solved | Change in success (95% interval) | Change in stage progress |
|---|---|---|---|---|
| PackBox | 1 | 9 | +40 points (+15, +65) | +21 points |
| LiftTray | 2 | 9 | +35 (+5, +60) | +24 |
| RotateValve | 2 | 8 | +30 (0, +55) | +24 |
| LiftPot | 2 | 7 | +25 (0, +50) | +16 |
| PickSingleBookFromTable | 1 | 4 | +15 (−5, +35) | +18 |
| StackSingleBookShelf | 0 | 3 | +15 (0, +30) | +23 |
| CubeHandover | 3 | 5 | +10 (−15, +35) | +15 |
| StackTwoBlocks | 3 | 4 | +5 (−20, +30) | +12 |
| **All tasks** | **14** | **49** | **+22 (+13, +31)** | **+19 (+12, +26)** |

**Why a small offline gain gave a large success gain.** The held-out hand error improved only 11%, from 46 to 41 mm at 0.4 s ahead, yet success went up 2.3×. A grasp is a threshold: the fingers close around the handle or they don't. If the miss distances sit just above the tolerance, a small shift moves many attempts below it. Offline errors compress differences that success rates amplify.

**What this changes in my earlier reading.** After the 1M eval I suspected that the frozen 64-token image features were the bottleneck. I proposed 3M as a partial test: if more training barely helped, the input would be the limit. Training helped a lot, so at 1M the expert was a large part of the limit. Whether the features cap it lower than π0.5 is still open, because 40% is far from 100%.

## 2 · Training curves: the loss and the sampled error disagree

![Training: held-out loss bottoms at 1.5M samples and rises, while the sampled hand error keeps falling](fig/_v/fig_pilot_curves.f5f38ee456.png)

| Samples | Learning rate | Held-out flow loss | Hand error at 0.4 s | Hand error at 1.5 s | Gripper right |
|---|---|---|---|---|---|
| 0 | – | 2.31 | 105 mm | 191 mm | 57% |
| 0.25M | 9.9e-5 | 0.357 | 51 mm | 101 mm | 93% |
| 0.5M | 9.5e-5 | 0.330 | 48 mm | 92 mm | 93% |
| **1M (simulated: 17%)** | 7.8e-5 | 0.307 | 46 mm | 90 mm | 93% |
| 1.5M | 5.3e-5 | **0.298** (minimum) | 44.5 mm | 86 mm | 93% |
| 2M | 2.8e-5 | 0.305 | 42 mm | 81 mm | 94% |
| 2.5M | 9e-6 | 0.308 | 41 mm | 79 mm | 94% |
| **3M (simulated: 39%)** | 2.5e-6 | 0.316 | **41 mm** | **78 mm** | 94% |
| *Predict no motion* | – | – | *55 mm* | *119 mm* | – |

Training saw 3.00M samples, about 7.7 passes over the 388,443 training frames.

- **By the loss, it overfits after 1.5M samples.** The held-out loss rises from 0.298 to 0.316 while the training loss keeps falling, to 0.204.
- **By the sampled actions, it keeps improving.** The hand error falls from 44.5 to 41 mm at 0.4 s and from 86 to 78 mm at 1.5 s over the same stretch. Success in the simulator more than doubled.
- **Supervised analogy: validation cross-entropy rising while validation accuracy still improves.** The model grows more confident on what it memorised. The held-out loss charges for confident mistakes at every noise level of the flow. The sampled error only scores where the final samples land, and the robot only feels the latter.
- **So don't early-stop a flow-matching policy on its flow loss.** Select checkpoints on the sampled-action error, or better, on success in the simulator. Stopping at the loss minimum would have ended training at 1.5M samples, between the 17% and 39% checkpoints (that checkpoint was not simulated).
- **How to read the flow loss.** Predicting zero velocity scores 2.0, because the target `noise − a` has variance 2 per dimension. A perfect model still scores above 0, because the noisy input does not determine which (noise, action) pair produced it.

## 3 · How the 3M policy fails

- **One-handed lifts and missed second grasps.** On LiftPot, one hand lifts its handle while the other misses, so the pot tilts (seed 100001 below) or slides. StackTwoBlocks is the clearest case: 12 of its 16 failures hold one block and never grasp the second, with about 11 open/close cycles per episode. Coordinating the second hand is what more training did not fix.
- **Retries became decisive on some tasks.** On RotateValve the median gripper flips fell from 9 to 2, and success went from 2 to 8.
- **Books: a precise grasp on a flat object.** On PickSingleBookFromTable, 12 of 16 failures never grasp the book. 10 episodes across the two book tasks end early because the book is pushed onto the floor (seed 700001 below).
- **It still goes to the right object.** In every contact sheet (3 episodes per task) the hands head for the right object. The failures there are grasps that miss or slip, not wrong targets.

### How far the misses are, measured

I replayed every recorded episode on the CPU and measured, at each grasp attempt, the surface gap between the fingers and the object. The replay is bit-exact (0 mm deviation on 320 of 320 episodes).

![Gap between the nearest finger and the object at every grasp attempt, per task, 1M (hollow, upper) and 3M (filled, lower); green became a hold, orange missed; right: how far the worse finger still was once the gripper had closed](fig/_v/fig_pilot_miss.b91de0cb56.png)

| | Nano 1M | Nano 3M |
|---|---|---|
| Grasp attempts (close held ≥ 0.25 s, target not already in hand) | 361 | 343 |
| **Share that became a hold** | **24%** | **44%** |
| Misses: median gap when the close was commanded | 23 mm | 19 mm |
| Misses: median gap of the worse finger once closed | 33 mm | 24 mm |
| Misses that closed 2 cm or more from the object | 52% | 48% |
| Misses that started within 1 cm | 37% | 42% |

- **There are two kinds of miss, not one.**
  - On LiftTray, RotateValve and (at 3M) LiftPot, a missed grasp usually starts with a finger already touching. The gripper closes about 1 cm off. This is the "misses by a centimetre" case.
  - On the book tasks, CubeHandover and StackTwoBlocks, most misses close 2–10 cm away from the object. That is a close commanded before the hand has arrived, so it is a timing error, not a placement error.
- **The 3M gain is mostly better centring, not closing nearer.** The hold rate per attempt nearly doubled (24% → 44%), while the typical miss shrank only from 23 to 19 mm.
  - **Counterfactual check:** apply 1M's hold rate at each distance band to 3M's distances. That predicts 27% holds, so closing nearer explains only about a sixth of the gain.
  - **The rest is conversion at the same distance.** For closes 10–50 mm from the object, holds went from 6% to 35%; for 1–10 mm, from 44% to 65%.
  - **What changed is where the object sits between the fingers.** The far finger's median gap fell from 42 to 31 mm. Misses typically have the far finger 46–51 mm away (the object is not between the fingers); holds 20–35 mm.
  - **Exceptions:** closing nearer did matter on LiftPot, StackTwoBlocks and PickSingleBookFromTable. Per task the split is noisy (25–90 attempts over four distance bands); the all-task row is the solid result.
- **The left hand holds more often than the right** at 3M: 56% of attempts against 36%.
- **This changes what to fix.** Better features (options A/B in §5) target the 1 cm misses. The early closes are a decision about *when* to close, which more training and RL (option D) can address directly.
- **Caveats on the measurement.** "Hold" is the evaluator's own check (both finger pads on the object). PackBox is left out: the policy pushes the flaps shut rather than grasping them. On StackTwoBlocks and RotateValve, the target is whichever of the two objects is nearer the hand. To replay exactly, the CPU must use the same linear-algebra kernels as the cloud node (`OPENBLAS_CORETYPE=Zen`); otherwise the inverse kinematics rounds differently and a replay drifts by up to 5 cm.

![LiftPot, 3M: a clean two-handed lift in 2.5 s (the scene the 1M checkpoint pushed off the table), a one-handed tilt, and a missed second grasp](fig/_v/contact_LiftPot.6383ab64a3.png)

![StackTwoBlocks, 3M: one success; two failures where the hands hover and re-grasp over the blocks for 20 s](fig/_v/contact_StackTwoBlocks.1f4bd52415.png)

![PickSingleBookFromTable, 3M: a failure poking the book, an early failure pushing it off the table, and a success](fig/_v/contact_PickSingleBookFromTable.b04f60078a.png)

## 4 · Predictions, written before any result, against results

| Prediction | 1M result | 3M result |
|---|---|---|
| Overall success 20–40% | 17%: just below | **39%: inside**, at the top |
| Single-object lifts 20–60% | LiftPot 35%, LiftTray 30%: inside. Book 5%: below | LiftPot 60%, LiftTray 65%: **above**. Book 20%: inside |
| Multi-stage tasks 0–20% | Inside, except CubeHandover 25% | PackBox 55%, RotateValve 40%, CubeHandover 35%: **above**. StackTwoBlocks 20%, StackSingleBookShelf 15%: inside |
| Typical BC failure: near-miss grasp, then hovering | Confirmed: 124 of 133 failures ran out of time next to the object | Still the main mode: 88 of 98 failures |
| "If 3M barely beats 1M, the input is the bottleneck" | – | **Refuted for 1M**: +22 points |

I underestimated how much longer training would help. I expected the plateau in the offline error after 0.25M samples to mean the expert had learned what it could.

## 5 · What to do next, and what each option costs

The data points to training (length and schedule) first, then to coordination and grasp precision. Costs are on one L4 at $1.01/h. Throughputs are measured (tab "Small-VLA benchmark" and this run) except where marked as estimates.

| Option | Question it answers | Cost |
|---|---|---|
| **E. Training schedule** | (a) A 1M-sample run with its own full learning-rate decay: was the 1M → 3M gain more passes, or annealing (the 1M checkpoint was at 78% of peak learning rate)? (b) A 6M-sample run: does success keep rising? | (a) ~$2 with its eval. (b) ~$9 train + $0.5 eval |
| **A. More image tokens, same frozen encoder** | Does the 64-token compression lose grasp detail? Wrist cameras as 2×2 tiles plus the whole view (SmolVLM's own image splitting), 64 → 320 tokens per wrist camera. The sim frames are 256 px already upsampled to 512, so tiling adds detail per token, not pixels | Recache ≈ 10.6 h ≈ **$11** (~300 GB; needs a node with a bigger disk). Train 1M samples at an estimated 70–100 samples/s ≈ **$3–4** |
| **B. Train the vision encoder** | Do features trained for control fix precision? π0.5's encoder was trained on robot data and sees 256 tokens per camera | Train everything: measured 9 samples/s, so 1M samples ≈ 31 h ≈ **$31**, over the $25 per-job cap. LoRA on the encoder: an estimated 12–18 samples/s → **$15–23**. A 10-minute benchmark (~$0.5) measures it first |
| **C. Recovery data (DAgger, π0.5 as teacher)** | Does it fail because it never saw its own mistakes? The nano policy drives, π0.5 labels the states it visits, and the expert retrains on both | ~500 episodes per round (~$2) + encode and retrain (~$2); 3 rounds ≈ **$10–15** |
| **D. RL on the flow's starting noise (DSRL)** | Are the right grasps already among the policy's samples? The BC model stays frozen; a small RL actor learns which starting noise to feed each chunk, rewarded by sub-goal progress | The eval node runs ~500 episodes/h; ~3,000 episodes for one task ≈ 6.5 h ≈ **$7 per task** |

**Recommendation.**

- **First, E(a) and E(b) together, ~$12.** Training length moved success the most of anything so far, and it is the cheapest lever. It also tells us whether the later options are worth their cost.
- **Then D on one task, LiftPot or StackTwoBlocks, ~$7.** At 40% success the policy already earns reward often enough for RL to learn from, and this is the RL loop the project is building toward (RoboEval 8, stage L3). DSRL leaves the trained policy untouched, so any gain is from RL alone.
- **A and B only if E plateaus well below π0.5.** Those are the expensive representation fixes.
- **C is lower priority.** On the demonstrator's own states the offline error (41 mm) is still not far below "predict no motion" (55 mm). So imprecision, not distribution shift, looks first-order.

## 6 · The model, in supervised-learning terms

![The pilot: the frozen backbone is computed once and cached, only the action expert trains, and the same frozen backbone runs live in the simulator](fig/_v/fig_pilot_pipeline.d24451a6e9.png)

| Part | Size | Trained? |
|---|---|---|
| SigLIP-B/16 vision encoder (512 px) + pixel-shuffle connector → 64 tokens per camera | 86M + 7M | frozen, features cached |
| SmolLM2-135M language model over the prefix (3 cameras + instruction, ~221 tokens) | 135M | frozen, runs forward-only each step |
| Action expert: 30 layers, width 432, attends to the LM's keys/values at every layer | 99.3M | **trained** |
| One decision (30-step chunk, 10 flow steps) | | 0.55 s on the L4 (bf16), 2.9 s on your CPU (fp32) |

- **Behaviour cloning is supervised regression from observations to the demonstrator's actions.** The inputs are three camera images, the instruction, and the robot state (14 joint angles, 2 grippers, 14 joint speeds). The target is the next 30 actions (1.5 s at 20 Hz), each moving both hands and setting both grippers (14 numbers).
- **Frozen backbone, deep trainable head.** The expert is like a linear probe with two changes: it cross-attends to every layer instead of reading one, and it outputs a trajectory.
- **Why freeze and cache.** With 3,060 demos (5.7 h), freezing keeps web-pretrained features and regularises; it is the linear-probe versus fine-tune trade-off. A frozen encoder gives the same output for the same frame every epoch, so job ① computed it once. Training ran at 193 samples/s instead of 26.
- **Why chunks.** Predict 30 steps, execute 8 (0.4 s), look again. Motion is smooth, there are fewer decisions, and each plan is corrected before errors pile up (receding-horizon control).
- **Why flow matching.** The demos are multimodal: one demonstrator leads with the left hand, another with the right. MSE regression predicts the conditional mean, a hand halfway between grasping nothing. Flow matching learns the whole conditional distribution. Training mixes the true chunk with noise, `x_t = t·noise + (1−t)·actions`, and regresses the velocity `noise − actions`. That is still an MSE loss, but on a denoising task. At run time, 10 Euler steps carry fresh noise to one sharp sample.
- **adaLN-Zero.** Each expert layer's residual branch is gated by the flow time, with the gates initialised to zero. The untrained head therefore starts as the identity.

## 7 · Seeing what the model does (local tools, CPU only)

Run these from `~/code/learnrl/roborl`.

| Tool | Question it answers | Start it |
|---|---|---|
| **Episode browser** | What happened in each cloud eval episode, and where did it stall? | `python3 vla/viewer/browse.py sync nano_bc1_3M`, then `python3 vla/viewer/browse.py serve`, then open http://localhost:8790 |
| **Replay in the simulator** | What exactly happened in one cloud episode, seen in 3D from any angle, step by step? | `vla/play.sh replay nano_bc1_3M LiftPot 0` (eval run, task, eval episode). Add `--headless` for PNGs plus a determinism summary |
| **Live playground** | What does the model do if I change something? | `vla/play.sh nano_bc1/ckpt_003000k LiftPot 0` (checkpoint, task, eval episode). Use `ckpt_001000k` for the 1M model, or `random` for an untrained one |

- **Browser.** A grid of task × scene, green or red with "k/J sub-goals", and a strip showing π0.5 on the same scene. The episode page syncs the video with charts of sub-goals, gripper command against gripper state, hand xyz, commanded motion, collisions, and policy calls. The compare view shows 1M and 3M side by side on one scene. The paired table above lists which scenes to compare.
- **Replay.** Plays the recorded actions of a cloud episode in the MuJoCo window, with no model running. Every step is checked against the recording, and the overlay shows the running hand deviation (0.000 mm when exact); it warns "DIVERGED" if the replay leaves the recording. The overlay also shows the recorded outcome, sub-goals (replay against recording), the gripper commands, and the finger-to-object gap at each grasp attempt. F10 shows the eval's own camera images of the same frame. Maximise the window: it opens small under WSLg.
- **Playground.** The MuJoCo window shows the task, the 3 policy cameras, and the planned 1.5 s path at each fingertip. Each decision takes ~3 s on the CPU; between decisions the robot moves at real time. The playground re-runs the policy on your CPU (fp32, its own noise), so the scene matches the cloud episode but the episode itself does not.

| Playground key | Does |
|---|---|
| Space | run / pause |
| N | run one chunk, then pause |
| Backspace | reset to the same scene |
| ← / → | previous / next eval episode |
| ↑ / ↓ | next / previous task |
| Enter | swap the instruction |
| + / − | replan interval (8 = eval setting, 30 = whole chunk blind) |
| F9 | alternative flow samples on / off |
| F10 | policy cameras on / off |
| F12 | save the episode to ~/data/learnrl/vla_play/ |
| double-click, then Ctrl + right-drag | pull an object |

| Replay key | Does |
|---|---|
| Space | play / pause |
| N | play to the end of the current policy call (8 actions), then pause |
| Enter | one action, then pause |
| PgDn / PgUp | next / previous grasp attempt |
| End / Backspace | jump to the end / restart |
| ← / → and ↑ / ↓ | previous / next recorded episode; next / previous task |
| + / − | playback speed |
| F9 / F10 / F12 | commanded path; recorded camera images; save |

**Experiments to try, each one a concept.**

1. **Step one chunk at a time (N).** The path is a 1.5 s plan; only the first 0.4 s is executed before the model looks again (receding-horizon control).
2. **Alternative samples (F9).** Five paths for the same input from different starting noise. A tight bundle means the model is sure. Two bundles mean it sees two ways to do the task; an MSE model would draw one path between them. Option D in §5 trains an RL actor to pick among exactly these.
3. **Replan every 30 instead of 8 (+).** That is 1.5 s open loop. A near-miss stays a miss.
4. **Pull the object mid-grasp.** The model sees a state no demo showed. Watch whether it re-aims or keeps going: this is covariate shift.
5. **Swap the instruction (Enter).** If the model ignores the words and acts on the scene, its language input is decorative.
6. **Same scene, both checkpoints.** For example, `vla/play.sh nano_bc1/ckpt_001000k LiftPot 1` against `vla/play.sh nano_bc1/ckpt_003000k LiftPot 1`.
7. **Replay a miss, then re-run it live.** `vla/play.sh replay nano_bc1_1M LiftPot 0` shows the pot dragged and tipped off the table (PgDn jumps to each grasp attempt and shows the gap). `vla/play.sh replay nano_bc1_3M LiftPot 0` shows the same scene lifted cleanly in 2.5 s. Then run `vla/play.sh nano_bc1/ckpt_001000k LiftPot 0` live and press F9 at the grasp: if the alternative samples include good grasps, picking among them (option D) could fix this kind of miss.

**How faithful the drawing is.** The path matches the commanded fingertip to within 0.04 mm. The real fingertip lags the command by ~1 cm on average and up to ~3 cm, more when pressing against an object. A path that grazes an object means a borderline grasp.

## Caveats

- **20 episodes per task.** Per-task intervals are ±20 points wide. Only the all-task difference (n = 160, paired) is resolved, plus PackBox and LiftTray on their own.
- **One episode per scene, and the policy is near a boundary on many scenes.** 14 scenes flipped from success to failure between checkpoints. A rerun with different flow noise would move per-task numbers by several episodes.
- **The 1M → 3M gain mixes two things:** 2M more samples, and the end of the learning-rate decay. The 1M checkpoint was taken at 78% of peak learning rate and the 3M one at 2.5%. Option E(a) separates them.
- **The π0.5 comparison uses 150 of our 160 scenes.** Our earlier π0.5 run is missing 10 seeds. π0.5 succeeded on all 150, so missing scenes cannot hide π0.5 failures among the ones compared.
- **The offline hand error compares one sample with one demo.** Even a perfect sampler would score about √2 × the demonstrator's own spread, so its floor is unknown. It ranks checkpoints, but it is not an accuracy.
- **Cloud and CPU differ in the policy, not the physics.** The simulator's inverse kinematics uses a linear-algebra library (OpenBLAS) whose kernels depend on the CPU. Both local tools now force the cloud node's kernels (`OPENBLAS_CORETYPE=Zen`), so the physics matches exactly: 320 of 320 replays are bit-exact. The live playground still runs the policy in fp32 on the CPU with its own noise, while the eval used a GPU in bf16, so a live episode does not reproduce the cloud one. Replay does.
- **The cost estimates for options A, B, D are estimates.** A and B assume throughputs not measured on this setup; D assumes 3,000 episodes is enough for one task.

## Check yourself

1. The held-out flow loss rose from 1.5M to 3M samples while success doubled. Give the supervised-learning analogy, and say which number you would use to pick a checkpoint and why.
2. The offline hand error improved 11% and success 130%. Sketch the distribution argument with a grasp tolerance.
3. How would you tell whether the 1M → 3M gain came from more passes over the data or from annealing the learning rate, for under $3?
4. Why is a paired comparison on the same 160 scenes stronger than comparing two success rates, and which scenes carry the information?
5. Two demonstrators lift the pot, one leading with each hand. What does an MSE policy do, what does a flow-matching policy do, and what would an RL actor over the starting noise (option D) learn?
6. Why does the offline error on the demonstrator's own states argue against DAgger as the first fix?

## Glossary

- **BC (behaviour cloning)**: supervised learning of the demonstrator's actions from observations.
- **VLA / VLM**: vision-language-action model / vision-language model. Here the VLM is SmolVLM2-256M: SigLIP-B/16 vision encoder (86M) + connector (7M) + SmolLM2-135M language model.
- **Action expert**: the new 99.3M transformer (30 layers, width 432) that outputs actions while attending to the language model's per-layer keys/values. The only trained part.
- **nano 1M / nano 3M**: the same training run's checkpoints after 1M and 3M training samples (samples = frames × passes).
- **π0.5 / released solution**: the 1st-place RoboEval solution's 3.35B π0.5 policy, evaluated earlier on the same seeds (run L0). The one baseline on this page.
- **Prefix**: the language model's input: 3 cameras × (64 image tokens + 3 markers) + instruction ≈ 221 tokens.
- **Chunk**: 30 future actions predicted at once; 8 are executed per policy call.
- **Flow matching**: training a velocity field that carries noise to data; sampling integrates it (10 Euler steps here).
- **Flow loss**: the MSE between predicted and true velocity; 2.0 for predicting zero, and above 0 even for a perfect model.
- **Hand error (sampled-action error)**: distance between the hand position reached by one sampled chunk and by the demonstrator, on held-out episodes, at step 8 (0.4 s) and step 30 (1.5 s).
- **adaLN-Zero**: adaptive layer norm whose residual gates start at zero, so new layers begin as the identity (DiT).
- **Cached features**: the frozen encoder's output, stored once (fp16, 221 KB per frame).
- **Held-out episodes**: 1 in 20 demo episodes (153 of 3,060), never trained on.
- **Learning-rate annealing**: decaying the learning rate to near zero at the end of training (cosine here, 1e-4 → 2.5e-6); it usually sharpens the final model.
- **Seed / scene**: the number that sets an episode's object positions; the same seed gives the same starting scene. Eval seed = 100000 × (1 + task index) + episode.
- **Sub-goal (stage)**: one of the evaluator's checkpoints inside a task. Stage progress = the share of sub-goals ever reached.
- **Budget / ran out of time**: the step limit of a task (200–800 steps at 20 Hz), reached without success.
- **Early failure ("dropped a book")**: the evaluator ends the episode when a book touches the floor.
- **Grasp attempt**: a gripper close command held for at least 0.25 s (the fingers need ~5 steps to close), on an object not already in hand.
- **Hold**: the evaluator's own grasp check: both finger pads touch the object in the same frame.
- **Gap**: the closest surface distance between a finger and the object (MuJoCo collision shapes); negative means touching.
- **Bit-exact replay**: re-running the recorded actions from the same seed reproduces every recorded state exactly (0 mm deviation).
- **Gripper flip**: one change of the gripper command between open and closed; a grasp-and-release is 2, about 10 means repeated attempts.
- **Paired comparison**: two policies on the same scenes; only the scenes where they disagree carry information about which is better.
- **McNemar test**: the exact test on those disagreeing scenes; under "no difference" each is a fair coin.
- **Bootstrap interval**: the spread of the difference when scenes are resampled with replacement (within each task), 10,000 times.
- **Wilson interval**: a 95% interval for a success rate that stays sensible for small n and rates near 0% or 100%.
- **RDS**: RoboEval Diagnostic Score, combining success, stage progress and behaviour metrics; 1.0 is perfect. Over all 160 episodes: nano 1M 0.18, nano 3M 0.37; π0.5 0.995.
- **Covariate shift**: at test time the policy visits states the demos never show, so its training error understates its test error.
- **DAgger**: collect states the learner visits, have an expert label them, retrain on the union (Ross et al. 2011).
- **DSRL**: diffusion steering with RL: a small RL policy chooses the starting noise of a frozen diffusion/flow policy (Wagenmaker et al. 2025).
- **LoRA**: low-rank adapters, a cheap way to fine-tune a large frozen network by training small added matrices.
- **Receding-horizon control**: plan a stretch ahead, execute only the start, re-plan from where you are.
- **Contact sheet**: a grid of frames over time from a few episodes of one task.