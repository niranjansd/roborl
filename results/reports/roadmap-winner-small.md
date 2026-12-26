<!-- Exported from the lab notebook tab "Winner's recipe at small scale" (2026-12-26). Figures are in fig/roadmap/winner_small/; the scorers and job scripts in ../../roadmap/winner_small/, the tables in ../../roadmap/results/winner_small/. -->

# Winner's recipe at small scale: do scripted demos and advantage-conditioned RL lift our model?

*26 Dec 2026. All runs finished. Every model is tested on the same 320 scenes (8 tasks × 40) and compared with PT 6M scene by scene.*

## The question

[Winning recipe vs ours: missing steps](roboeval-gap.md) found that we had the winning solution's starting point (behaviour cloning on the human demos) and almost nothing it did after. It recommended three steps:
1. a check on fresh scenes;
2. the winner's RL method, small, on our best model;
3. the winner's scripted demonstrations added to BC.

Step 1 is reported in [Pretrained action expert (option B)](roadmap-option-b.md). This tab reports steps 3 and 2, in that order, both on the same starting point: PT 6M, micro16 with SmolVLA's pretrained action expert, trained by BC for 6M samples. It scores 63.4% on our 320 standard test scenes.

## The answer

**Neither step gave our model the winner's gains. The scripted demos made it worse; the RL helped a little, and not in the way the recipe intends.**

![Success on the same 320 test scenes: PT 6M 63.4%; with the scripted demos 48.4% (−15.0); RL round 1 63.4% at both settings; round 2 68.1% at both; round 3 65.6% at CFG 1 and 68.1% at guidance 2.5; each bar has its 95% interval and its paired gap to PT 6M](fig/roadmap/winner_small/fig_winner.png)

*Bars: success on the 320 test scenes, with 95% intervals. Above each bar: its gap to PT 6M, paired scene by scene, with its 95% interval. Dashed line: PT 6M.*

- **Scripted demos in BC lost 15 points** (63.4% to 48.4%, interval −22 to −8, p 0.0001). The whole loss is in the two book tasks: −50 points there, against −3.3 on the other six (within noise). In those tasks the winner's controller first pushes the book within reach with a closed hand, using the book's true position from the simulator. Our model copied the move without that information and failed.
- **Advantage-conditioned RL reached +4.7 points after round 2** (68.1%, interval −1.5 to +10.9, p 0.16), and round 3 ended at the same level (68.1% at guidance 2.5, 65.6% with the label on, no different from round 2). No round beats PT 6M significantly in success. The challenge score rose from 0.590 to 0.644 after round 2. Efficiency and coordination between the two arms improved significantly; those are parts of the score the reward measures.
- **The advantage label never worked, and guidance made no measurable difference** in any round (0 points in rounds 1 and 2, +2.5 in round 3, p 0.48). A model that used the label would have a lower loss on better-than-expected frames with it switched on; ours had a higher loss on every kind of frame. So the gain comes from the other half of the method, retraining on the robot's own attempts with better-than-expected frames drawn more often, or from the extra fine-tuning itself. Two control runs would tell which.
- **For the plan:** at our scale (a 400M-parameter model, of which only the 100M action expert trains, on frozen image features; 640 attempts per round, three rounds) the winner's two biggest steps do not carry over as they are. The section "Open questions, for discussion" lists the cheap follow-ups. The most direct is scripted demos for the five tasks whose controllers start like the human demos.

## Scripted demonstrations added to BC

**The idea, in supervised-learning terms.** More labelled data, of a cleaner kind. The winner wrote one controller per task that reads the simulator's true object positions (privileged information the policy never sees) and follows a planned route to a successful grasp. Its episodes succeed almost every time and move smoothly. Adding them to the training set is data augmentation with a perfect but differently-behaved labeller. The author credits this step with the largest single gain in the score, from about 0.85 to 0.97.

**What we ran.**
- The winner's own controllers, unchanged, 205 episodes per task on training scenes that none of our tests use, keeping only full-score episodes. That gave 1,638 episodes and about 150k frames: all 8 tasks, every episode a success with no collisions.
- Their image features cached with the same frozen encoder as the demos.
- One BC run with exactly PT 6M's recipe (same initialisation, 6M samples, learning-rate schedule, seed), with the scripted frames added to the training draws only. A scripted frame is drawn twice as often as a demo frame, as in the winner's data mix, so about 43% of draws are scripted. The held-out demo frames and the normalisation are PT 6M's, so its validation loss is directly comparable.
- Evaluated on the same 320 scenes as PT 6M, so the comparison is paired scene by scene.

**Checked before spending money** (details under Files): the scripted actions use the same units and scale as the demos; the one-frame offset between an observation and its action differs between the two sources and is handled as in the winner's code; adding the flag changes nothing else in training.

**Result: it lost 15 points, and the loss is in the two book tasks.**

| 320 test scenes, paired by scene | PT 6M | + scripted demos | gap (95% interval) |
|---|---|---|---|
| all eight tasks | 63.4% | 48.4% | **−15.0** (−22.0 to −8.0), p 0.0001 |
| the two book tasks (80 scenes) | 66.2% | 16.2% | **−50.0** (−62.5 to −37.5) |
| the other six tasks (240 scenes) | 62.5% | 59.2% | −3.3 (−11.2 to +4.6), p 0.46 |
| challenge score | 0.590 | 0.452 | |

**The model still predicts the human demos as well as before.** On held-out demo frames, its position error 8 steps ahead is 38.6 mm, against PT 6M's 37.6 mm. Its validation loss is lower (0.57 against 0.76), because fewer demo draws left it less overfit. So it did not forget the demos. What changed is which behaviour it chooses when it controls the robot.

**In the book tasks it copied the controller's opening move.** In both book tasks the scripted controller usually starts by pushing. It reaches over the book with a closed hand, goes down behind the far edge and pulls the book toward the counter edge until enough of it overhangs to pinch. That move needs the book's exact position, which the controller reads from the simulator. The human demos never push: they pinch the overhang directly. The first 40 steps show which strategy each one used:

| task | success: PT 6M | success: + scripted | gripper closed early: human demos | scripted demos | PT 6M at test | + scripted at test |
|---|---|---|---|---|---|---|
| PickSingleBookFromTable | 77.5% | **32.5%** | 0.00 | 0.93 | 0.00 | 0.52 |
| StackSingleBookShelf | 55.0% | **0.0%** | 0.00 | 1.00 | 0.00 | 0.81 |
| PackBox | 37.5% | 25.0% | 0.00 | 0.94 | 0.00 | 0.94 |
| StackTwoBlocks | 55.0% | 55.0% | 0.15 | 0.56 | 0.15 | 0.18 |
| LiftTray | 82.5% | 67.5% | 0.01 | 0.30 | 0.00 | 0.00 |
| LiftPot | 65.0% | 42.5% | 0.01 | 0.10 | 0.11 | 0.00 |
| CubeHandover | 77.5% | 87.5% | 0.05 | 0.11 | 0.06 | 0.04 |
| RotateValve | 57.5% | 77.5% | 0.09 | 0.00 | 0.06 | 0.06 |

*"Gripper closed early": the share of an episode's first 40 steps in which at least one gripper is commanded closed. Success on 40 scenes per task; in bold, the drops a paired test confirms (p 0.001 and below 0.0001). The other per-task changes are within what 40 scenes can show (p 0.06 to 1).*

- **Both book tasks:** at test time the model keeps a gripper closed for half to four-fifths of its first 40 steps; PT 6M never does. It tries the push without knowing exactly where the book is. On the shelf task it never succeeded: 39 of 40 episodes ran out of time, and in 10 of the 40 the robot collided with itself (PT 6M: 1 of 40).
- **PackBox:** the scripted controller also starts with a closed hand (94% of early steps), and the model copied it fully. Success fell from 37.5% to 25%, which 40 scenes cannot confirm.
- **Where the controller's start looks like the demos'** (CubeHandover, RotateValve), success rose by 10 and 20 points, again not confirmed on 40 scenes (p 0.22 and 0.06).
- **Why the model picks the scripted strategy at test time** is not tested. One plausible cue: the first frame at test time is the simulator's reset frame, with the grippers fully closed (opening 0.0). That frame appears only in the scripted data, because the demo recordings start one step later, at opening 0.4. The test images are also compressed the same way as the scripted ones. So the start of a test episode looks more like a scripted episode than a human one.

**Why the same data helped the winner** is not something this run can answer. Three differences could matter:
- the winner fine-tunes a larger model on pixels, which may locate the book's edge well enough to push;
- it uses about 10 times as many scripted episodes per round;
- its scripted frames enter the labelled RL training, not plain BC.

## Advantage-conditioned RL

**The idea, in supervised-learning terms.** BC copies every demonstrated action equally. This RL method still trains by supervised regression on actions, but on the policy's own attempts, each frame tagged with a label: did things go better or worse than expected from here? The label is an input to the model (an "advantage token"). At test time we set the label to "better" and ask the model for that kind of behaviour. It is conditional generation, like class-conditioning an image generator, with the class being "this went well".

One round has four steps:
1. **Collect.** Run the current model on 640 training scenes (80 per task, none of them test scenes), recording every frame with its camera images.
2. **Value.** Train a small network to predict, from each frame, whether the episode will succeed and how much challenge score remains. It is the "expected" in "better than expected". Each frame's prediction comes from a network that did not see that episode (4-fold cross-fitting).
3. **Advantage.** For each frame, the score actually earned from there on minus the value's prediction, smoothed over time (GAE, λ 0.95). This is the winner's code, with the reward equal to the challenge score's own terms. About 28% of frames come out positive.
4. **Retrain** the policy for 1M samples on the demos (always labelled "neutral") plus the collected frames (labelled "better" when their advantage is positive, drawn more often the higher it is).

Then evaluate on the 320 standard scenes twice: with the label set to "better" (CFG 1), and with classifier-free guidance at strength 2.5, which pushes the output further away from the unlabelled model's (v_u + 2.5·(v_c − v_u)).

**Where ours differs from the winner's.** The winner's model takes the label in two places: as an extra token the vision-language model reads, and as a vector that adjusts the normalisation (scale, shift and gate) of every layer of the action expert. Our vision-language model is frozen and its outputs cached, and SmolVLA's expert has no per-layer conditioning. So our label is one learned vector, starting at zero, added once to the action expert's input tokens.

**Three rounds.** Round 1 started from PT 6M and collected with it. Round 2 started from round 1's model, collected with it at guidance 2.5 (the better of the two settings on the challenge score; success was tied), and retrained on both rounds' collections, the older one down-weighted, as in the winner's code. Round 3 did the same one step on: it collected with round 2's model at guidance 2.5 and retrained on all three collections.

| | round 1 | round 2 | round 3 |
|---|---|---|---|
| collected episodes (success on those training scenes) | 640 (63.7%) | 640 (66.2%) | 640 (68.4%) |
| frames the policy retrained on (every 3rd) | 43k | 84k | 123k |
| share of frames labelled "better" | 28% | 30% | 31% |
| share of training draws from rollouts (rest: demos) | 40% | 54% | 61% |
| value model: success AUC (out of fold) | 0.79–0.84 | 0.83–0.87 | 0.85–0.86 |
| value model: R² on the remaining score | 0.03–0.10 | 0.18–0.30 | 0.26–0.37 |

**Results on the 320 standard scenes** (noise temperature 1.0; each compared scene by scene with PT 6M on the same scenes):

| model | success | gap to PT 6M (95% interval, p) | challenge score |
|---|---|---|---|
| PT 6M (start) | 63.4% | | 0.590 |
| round 1, label on (CFG 1) | 63.4% | 0 (−6.2 to +6.2, p 1) | 0.597 |
| round 1, guidance 2.5 | 63.4% | 0 (−6.2 to +6.2, p 1) | 0.603 |
| round 2, label on (CFG 1) | 68.1% | +4.7 (−1.5 to +10.9, p 0.17) | 0.641 |
| round 2, guidance 2.5 | 68.1% | +4.7 (−1.4 to +10.8, p 0.16) | 0.644 |
| round 3, label on (CFG 1) | 65.6% | +2.2 (−4.1 to +8.5, p 0.56) | 0.620 |
| round 3, guidance 2.5 | 68.1% | +4.7 (−1.4 to +10.8, p 0.16) | 0.643 |

- **Rounds 2 and 3 are ahead by 2 to 5 points,** none significant on 320 scenes. Round 3 added nothing over round 2: with the label on it is 2.5 points lower (p 0.50), at guidance 2.5 it is level.
- **Guidance makes no measurable difference** in any round: 0 points in rounds 1 and 2, +2.5 in round 3 (−3.6 to +8.6, p 0.48). The equal success counts in rounds 1 and 2 are chance. The runs are distinct (they agree on 69–70% of scenes; different episode files, the right checkpoint and setting in each), and an exact tie between two such runs has about an 8% chance.
- **The challenge score moved more than success did,** because the reward is the challenge score itself. The score has four parts: outcome (success and progress), safety (collisions, joint limits), efficiency (path lengths and time, against the human demos) and coordination (how the two arms move together). Scene by scene against PT 6M, per part, and the length of the episodes both models solved:

| model | outcome | safety | efficiency | coordination | steps on scenes both solved |
|---|---|---|---|---|---|
| round 1, label on (CFG 1) | 0 (−0.056 to +0.054) | −0.005 (−0.014 to +0.004) | +0.025 (−0.003 to +0.053) | **+0.013 (+0.001 to +0.026)** | **117 vs 123 (n 151, p 0.016)** |
| round 1, guidance 2.5 | +0.001 (−0.052 to +0.055) | +0.005 (−0.005 to +0.014) | **+0.030 (+0.001 to +0.058)** | **+0.014 (+0.002 to +0.026)** | **111 vs 120 (n 151, p 0.0002)** |
| round 2, label on (CFG 1) | +0.043 (−0.011 to +0.097) | +0.001 (−0.008 to +0.010) | **+0.038 (+0.010 to +0.066)** | **+0.020 (+0.007 to +0.033)** | 123 vs 124 (n 159, p 0.44) |
| round 2, guidance 2.5 | +0.042 (−0.011 to +0.095) | **+0.011 (+0.001 to +0.020)** | **+0.043 (+0.016 to +0.071)** | **+0.018 (+0.006 to +0.031)** | 120 vs 124 (n 161, p 0.61) |
| round 3, label on (CFG 1) | +0.021 (−0.034 to +0.074) | +0.006 (−0.003 to +0.015) | +0.029 (−0.002 to +0.059) | **+0.016 (+0.003 to +0.029)** | **113 vs 120 (n 154, p 0.0004)** |
| round 3, guidance 2.5 | +0.044 (−0.010 to +0.096) | +0.010 (0 to +0.019) | **+0.045 (+0.018 to +0.073)** | **+0.018 (+0.005 to +0.031)** | **120 vs 124 (n 161, p 0.0091)** |

*Mean per-episode difference from PT 6M, with 95% bootstrap intervals over the 320 scenes. Steps: median episode length (model vs PT 6M) on the scenes both solved, with a Wilcoxon test. Bold: the interval excludes zero, or p below 0.05.*

**So RL changed the policy, but not through the label.** Round 1 already made the robot move more economically and the two arms more coordinated, without changing how often it succeeds. Round 2 kept that and added a possible gain in success. Round 3 at guidance 2.5 matches round 2 in every part (efficiency +0.045 and coordination +0.018, both significant, and shorter episodes); with the label on, its efficiency and outcome gains are smaller. Three rounds of 640 attempts did not keep adding. Since the label does nothing measurable (below), the change has to come from the other half of the method: retraining on the policy's own attempts, with frames that went better than expected drawn more often (in proportion to exp(advantage)). That is advantage-weighted regression, a classic RL method, and it needs no label. Two other explanations remain open: the extra 1M samples of fine-tuning per round at a low learning rate might help by themselves, and so might the policy's own successful attempts without any weighting. The gains landing on the parts of the score the reward measures (efficiency, coordination) point to the weighting. One more run, with the same data and weights but no label, and another fine-tuned on the demos alone, would separate the three.

### Why the label did nothing

![Left: token-on minus token-off loss on held-out rollout frames during the three RL rounds; both lines rise above zero in every round, the worse-than-expected frames slightly more. Right: the learned token vector's length, 1.5, 2.2 and 2.5 after rounds 1 to 3, next to a typical action token's 51.4](fig/roadmap/winner_small/fig_token.png)

*Left: on frames from held-out episodes, how much switching the label on changes the model's loss, ×1000 (the loss itself is 0.21–0.28). Each round holds out frames from its own pool, so each round is a separate line. Right: the learned label vector's length against a typical action token's (CPU probes of the checkpoints).*

- **A working label would lower the loss on better-than-expected frames** (the blue line below zero) and raise it on worse ones. For the first 250k samples it did, by a hair (−0.0009 and +0.0006). After that, switching it on made the model worse on both kinds of held-out frames, by 6–7% of the loss at the end of round 3.
- **The vector stayed tiny:** 3% of a typical action token's length after round 1, 4% after round 2 and 5% after round 3, each round growing the same direction (cosine 0.95 and 0.98 with the round before). Its learning rate was already 10× the rest of the model's.
- **My reading:** the single added vector has no consistent direction that means "do better" for all states and tasks at once, so it mostly learns something specific to the training frames it was switched on for. That fits the rise in held-out loss with token on, for both kinds of frames. The winner's per-layer conditioning can interact with the state; ours cannot. This is a reading of the diagnostics, not a tested cause.

## Open questions, for discussion

None of these were run; each is one or two cheap jobs.

1. **Scripted demos without the push tasks.** The same BC run with scripted data only where the controller starts like the demos (CubeHandover, RotateValve, LiftPot, LiftTray, StackTwoBlocks), leaving out the two book tasks and PackBox. This tests whether scripted data helps once the copied strategy is one the model can carry out. One BC run, about $12.
2. **Scripted frames with a source label.** Tell the model which frames are scripted, and switch the label off at test time. This tests whether the model can learn from the scripted data without taking up its strategy. About $12.
3. **What made RL work.** Two control runs on round 2's data: the same weighting with no label, and a fine-tune on the demos alone for the same number of samples. Together they separate the weighting from the label and from extra fine-tuning. About $5 each, plus their evaluations.
4. **A label the model can use.** Per-layer conditioning of the action expert, as in the winner's model, in place of one added vector. This needs code, then one RL round.
5. **Lower noise for the RL models.** On fresh scenes, PT 6M gained 9.7 points at noise temperature 0.3 ([Pretrained action expert (option B)](roadmap-option-b.md)). The same setting on the best RL round would cost about $0.60 per evaluation.

## How the predictions came out

*Written at 22:03 UTC on 25 Dec, after the scripted BC run and RL round 1 were submitted and before any result. The predictions file itself is kept private; the table gives each prediction in full. Gaps are success points against PT 6M on the same 320 scenes, with my 80% range in brackets.*

| | Prediction | Result | Verdict |
|---|---|---|---|
| W1 | BC with the scripted demos beats PT 6M: +4 (−2 to +10) | −15.0 (−22.0 to −8.0) | **missed badly:** a significant loss, far outside my range; I did not foresee the model copying a strategy it cannot carry out |
| W1b | Its gain is largest on the three weakest tasks (PackBox, RotateValve, StackSingleBookShelf) | weakest three −15.8 on average, other five −14.5 | **missed:** what decided the change was the controller's strategy, not how weak the task was |
| W2 | RL round 1 with the label on (CFG 1) beats PT 6M: +2 (−3 to +6) | 0 (−6.2 to +6.2) | **missed:** no change in success, though round 1 did improve efficiency and coordination |
| W3 | Round 1 at guidance 2.5 beats the same model at CFG 1: +2 (−4 to +7) | 0 (−6.2 to +6.2) | **missed:** guidance changed nothing in success, in any round |
| W4 | The best round, at its better guidance, beats PT 6M: +5 (0 to +12) | +4.7 (−1.5 to +10.9), rounds 2 and 3 | **size right, not shown:** the gap is the size I predicted, but its interval includes zero, and the best of six arms flatters it |
| W5 | No round loses more than 5 points to PT 6M at CFG 1 (the fine-tune does not damage the BC policy) | 0, +4.7, +2.2 | **held** |

## Costs

All on one g6.xlarge GPU node per job (Anyscale), measured from the jobs' run times.

| | measured | predicted |
|---|---|---|
| scripted demos: 1,638 episodes generated, their features cached | $1.62 | |
| BC with the scripted demos, with its 320-scene evaluation | $12.14 | $9–11 |
| RL round 1: collect $0.96, retrain $3.29 (+ $0.09 for a start that failed on a missing package), 2 evaluations $1.23 | $5.57 | round $3.5–4.5, evaluation $0.6–1.1 each |
| RL round 2: collect $1.03, retrain $3.31, 2 evaluations $1.17 | $5.51 | |
| RL round 3: collect $0.97, retrain $3.28, 2 evaluations $1.49 | $5.74 | |
| **total for this tab** | **$30.58** | |

The scripted BC run cost more than predicted: PT 6M's own run had cost $12.04, and I should have started from that. Each round's collect and retrain together cost $4.25–4.34 in all three rounds, inside the predicted range. Each evaluation cost $0.55–0.89, against a predicted $0.6–1.1. With guidance on, the model runs twice per step, so those evaluations cost a little more. The fresh-scene check ($1.71) is reported in [Pretrained action expert (option B)](roadmap-option-b.md).

## Files

All in github.com/niranjansd/roborl.

- **The method** (one commit, before any result): `vla/cache_stores.py` turns scripted demos and rollouts into the feature cache; `anyscale/jobs/scripted_gen.sh` runs the winner's controllers and keeps the strict successes; `vla/train.py --extra-cache/--extra-weight` adds train-only data; `vla/smolvla.py` holds the advantage label and guidance; `vla/rl_prep.py`, `vla/value.py`, `vla/advantages.py` (the winner's score-exact advantages), `vla/train_rl.py` and `anyscale/jobs/rl_round.sh` make one RL round.
- **Analysis**, in `roadmap/winner_small/`: `score_winner.py` scores every run and draws the success figure; `tables_md.py` writes the results tables of this tab from its output; `fig_token.py` draws the label figure; `sync_winner.sh` pulls the results; `jobs/` holds the submit scripts, each printing its worst-case cost; `checks/check_conventions.py` checks the scripted actions against the demos; `checks/gripper_start.py` makes the early-gripper table and the book-task split.
- **Numbers**, in `roadmap/results/winner_small/`: `score_winner.json` (every number above); `checks/conventions_local.txt` (the scripted actions' units, scale and frame offset); `checks/train_extra_identity.txt` (the flag changes nothing else in training); `checks/token_size_r1.txt` (the label-vector probes); `checks/gripper_start.txt` (the early-gripper table and the book-task split).
- **Per-episode records** of every evaluation and collection: `results/eval/smolvla_pt_6M_cos_scripted_eval40/`, `results/eval/smolvla_pt_6M_rl_r<k>_cfg<1|25>_eval40/` and `results/eval/smolvla_pt_6M_rl_r<k>_collect80/`; training records in `results/training/`; job logs in `results/logs/`.
