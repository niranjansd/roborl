<!-- Exported from the lab notebook tab "Pretrained action expert (option B)" (2026-12-26). Figures are in fig/roadmap/option_b/; the code in ../../vla/smolvla.py and ../../roadmap/next_size/pretrained/. -->

# Pretrained action expert (option B): does robot pretraining help?

*24 Dec 2026, 22:00 UTC; fresh-scene check added 25 Dec, 21:00 UTC.* **Done.** Both training runs and all six evaluations have finished. They are scored below against predictions frozen before the jobs ran. On 25 Dec both 6M models were re-scored on 320 fresh scenes (section "Fresh-scene check").

## The question

Our robot policy is a vision-language-action model (VLA): a frozen pretrained vision-language model reads three camera images and the task instruction, and a trained **action expert** turns those features into the next 30 actions of both arms.
- Until now our action experts started from random weights and learned only from our 5.7 hours of simulated two-arm demonstrations. That supervised step is called behaviour cloning, **BC**.
- SmolVLA, a published 450M-parameter open VLA from Hugging Face, ships an action expert already pretrained on robot data. The data are community recordings of a low-cost single robot arm, the SO100.

The question: **does starting the action expert from SmolVLA's pretrained weights make our BC model better than the same expert started from random weights?**

**Where "option B" comes from.** On 22 Dec I offered you four ways to test SmolVLA's pretrained expert, and you chose B:
- A: load the roughly 10% of its weights that fit micro16's own expert;
- **B: port SmolVLA's expert and compare pretrained with scratch, BC only;**
- B+: the same at 12M samples, plus RL;
- C: drop it.

This is a pretraining test, not a size test. The size test ([Next size: micro16 five-checkpoint RL test](roadmap-next-size.md)) found that one size step buys about 5 points.

## The answer

**No head start, and a late lead of about 6 points that sits at the edge of the noise. On 320 fresh scenes the lead shrank to +1.9 points; pooled over all 640 scenes it is +3.9 (95% interval −0.6 to +8.5). Pretraining helps a little at most.**

![Left: success on the 320 test scenes at 1M, 2M and 6M training samples for SmolVLA's expert started from its pretrained weights (green) and from random weights (purple), with the gap and its 95% interval above each pair, and micro16 with its own expert at 6M as a dashed orange line at 52.5%. Right: validation loss on held-out demonstrations against training samples for the same three runs](fig/roadmap/option_b/fig_B.png)

*Left: success on the same 320 test scenes (40 per task × 8 tasks) after 1M, 2M and 6M training samples. Above each pair: pretrained minus scratch in points (bold) and its 95% interval (grey). Dashed orange: micro16 with its own expert after the same 6M-sample recipe. Right: validation loss on held-out demonstrations during training.*

- **Early in training the two experts are level.** At 1M samples scratch is ahead by 3.8 points (pretrained 27.2%, scratch 30.9%). At 2M pretrained is ahead by 2.5 (35.0% against 32.5%). Both gaps are well inside the noise. The pretrained weights give no visible head start.
- **At the end of training (6M samples) pretrained is ahead by 5.9 points: 63.4% against 57.5%.** The 95% interval runs from −0.1 to +11.9 points (p 0.07), so it is only just short of being told apart from zero.
- **Both runs with SmolVLA's expert beat micro16 with its own expert** after the same recipe (52.5%): scratch by 5.0 points, pretrained by 10.9 (interval +4.3 to +17.6).
  - At 63.4%, the pretrained run is the best of all our BC models on these 320 scenes. The previous best was micro16's 12M-sample run, at 57.8%.
- **Two of the three predictions missed and one held** (scorecard below). I predicted a head start that would wash out by the end. The data show the opposite shape: no head start, then a possible lead at the end.
- **The pre-set decision rule triggers, but weakly.**
  - The 6M gap (+5.9) is above the 5-point threshold, so I owe you a proposal for RL on both models (B+); see "Decision for you" below.
  - If pretraining did nothing, a gap like this would still show up at one of the three checks about 1 time in 5.
  - On the four tasks B+ would run RL on, the 6M gap is only +1.3 points.

## Fresh-scene check (25 Dec)

Before spending on RL for both models (B+), I re-scored the two 6M models on 320 scenes no model had seen: the same 8 tasks × 40, with the next 40 scene seeds of each task. In the same job I also ran the pretrained model with a smaller starting noise (noise temperature 0.3 instead of 1.0), the best single setting from [Nano lever study](nano-lever-study.md) and the range the 1st-place solution uses (0.10–0.40 on every task). Predictions were written before any result.

![Success on 320 scenes, with 95% intervals: pretrained expert (PT) 63.4% on the original scenes, 55.9% on the fresh scenes, 65.6% on the fresh scenes at noise temperature 0.3; scratch expert (SC) 57.5% on the original scenes, 54.1% on the fresh scenes](fig/roadmap/option_b/fig_fresh.png)

*Success on 320 scenes (40 per task). Light bars: the original scenes; dark bars: the fresh scenes. Error bars: 95% intervals.*

- **The pretrained expert's lead shrinks on new scenes.** Fresh scenes: pretrained 55.9%, scratch 54.1%, a gap of +1.9 points (95% interval −4.9 to +8.7, p 0.65). Pooled over all 640 scenes: +3.9 (−0.6 to +8.5, p 0.11).
  - Part of the original +5.9 was luck in that scene set, as expected for the largest of several comparisons.
  - Pretraining may still be worth a few points. It is not worth 6.
- **Both models score lower on the fresh scenes** (pretrained −7.5, scratch −3.4). The fresh set looks somewhat harder, and the pretrained model's 63.4% was partly a good draw. No other model has been scored on the fresh scenes, so I cannot separate the two.
- **Noise temperature 0.3 is a large, real gain on this model: +9.7 points** (55.9% → 65.6% on the same fresh scenes; interval +3.1 to +16.3, p 0.006).
  - The lever study measured +7.5 for nano (p 0.05). This is a second model and a new scene set, and the effect is larger and clearly above the noise.
  - It is the highest success of any of our models on a 320-scene set, and costs nothing at training time.

**How the predictions came out:**

| Prediction (written before the results) | Result | Verdict |
|---|---|---|
| F1: the gap shrinks below +5.9 on fresh scenes, its interval includes 0, and the pooled gap stays positive (about +4) | fresh +1.9 (−4.9 to +8.7); pooled +3.9 | held |
| F2: each model's fresh-scene success is within 6 points of its original | pretrained −7.5, scratch −3.4 | missed (pretrained) |
| F3: temperature 0.3 beats 1.0 by +3 to +8 on the same scenes | +9.7 (+3.1 to +16.3) | missed: the gain is larger than predicted |

## Why it can be tested cheaply

micro16, the larger of our two models, already uses exactly SmolVLA's frozen backbone, and the same weights. Only the action expert differs: micro16's is our own design, scaled up.
- **I ported SmolVLA's action expert** into our training code, along with the way SmolVLA feeds it: its prompt layout, its attention pattern and the robot-state input. It is in the public repo as commit a9ca187.
- **Checked against SmolVLA's own code.** With the pretrained weights loaded, our port and Hugging Face's reference implementation (lerobot 0.7.1) agree to within 5 parts per million: every layer, the predicted output, the loss and a sampled action chunk.
- **99.9% of the expert's weights load from the pretrained model.** The rest start fresh in both runs, because one arm's joint angles mean nothing for our 14-number, two-arm actions. They are three small layers: the robot-state input and the action input and output.

## What runs

Two BC training runs, identical except for where the action expert starts:

| Run | Action expert's starting weights |
|---|---|
| **pretrained** | SmolVLA's pretrained expert (`lerobot/smolvla_base`, pinned revision) |
| **scratch** | the same expert, randomly initialised |

- **The recipe is micro16's own 6M-sample run, unchanged:** the same demonstrations, cached image features, learning-rate schedule (peak 1e-4, cosine decay), batch and seed.
- **Measured:**
  - success on the same 320 test scenes (40 per task × 8 tasks) at 1M, 2M and 6M training samples;
  - validation loss on held-out demonstrations from 0.5M samples on.
- **A caveat on the early points.** The 1M and 2M points are snapshots taken partway through the run, while the learning rate is still high. That is the same for both runs, so pretrained against scratch is a fair comparison. They are not comparable with fully trained models elsewhere.
- **The reference** is micro16 with its own expert, from the same 6M-sample recipe: 52.5% at the end.

## What I predicted (written and frozen at 09:24 UTC, before the jobs)

The predictions file itself is kept private; the table below gives each prediction in full.

| | Prediction | Counted as wrong if |
|---|---|---|
| Q1 | Pretraining gives a head start: pretrained beats scratch by 3 to 10 points at 1M and at 2M, and its validation loss is lower at 0.5M and 1M | scratch is 5 or more points ahead at 1M or 2M. A gap from −5 to +3, or above +10, counts as missed, not wrong. The validation-loss half is reported as held or not |
| Q2 | The head start washes out: by 6M the two are within ±5 points. 5.7 h of in-domain demonstrations should outweigh pretraining on a different, single-arm robot | the gap is 7 points or more, either way |
| Q3 | SmolVLA's design is no better or worse than ours at this data size: scratch at 6M is within ±5 points of micro16 with its own expert (52.5%) | the gap is 7 points or more. This compares two different runs, one seed each, so it is only indicative |

**How much noise.**
- A gap between two models on the 320 scenes is only good to about ±7 points (95% interval). So Q1's predicted 3–10-point head start can be told from zero only near its top.
- If pretraining did nothing, a gap above 5 points would still appear at one of the three checks (1M, 2M, 6M) up to about 20% of the time: about 8% at each.

**Decision rule, fixed now:**
- **If pretrained beats scratch by more than 5 points at 1M, 2M or 6M,** I will propose RL on both models. That is option B+, about $130, and it needs a larger budget cap.
- **Otherwise, drop it:** no benefit large enough to justify RL here. The next step is then RL that updates the model's weights.
- **The rule only triggers a proposal to you.** A proposal would come with the gap, its interval, and the false-trigger chance above.

## What it can and cannot say

- **A null result is narrow.** It would say that pretraining on a single real arm does not carry over to two simulated arms. It would not say that robot pretraining never helps.
- **Pretrained against scratch is the clean comparison,** with the same everything except the starting weights.
- **Scratch against micro16's own expert (Q3) is only indicative.** It changes the whole design at once: the expert, the prompt layout and attention, and one quirk copied from SmolVLA, whose frozen language model runs with a different position-encoding setting (RoPE base 10,000; it was pretrained with 100,000).

## Cost

- **Spent: $27.60 measured,** against $28 expected:
  - training runs: $12.04 for pretrained and $12.45 for scratch, each including the evaluation of its 6M end;
  - evaluations of the 1M and 2M snapshots: $1.57 and $1.54.
- **The budget ledger (spend counted against the cap) stands at $563.72 of the $580 cap.** All 193 jobs to date have now ended and are counted at their measured cost.
- **Fresh-scene check (25 Dec): $1.71 measured** ($1.14 for the job scoring both models, $0.57 for temperature 0.3), against $2.50 expected.

## Result in detail

### How the predictions came out

| | Prediction | What happened | Verdict |
|---|---|---|---|
| Q1 | Pretrained beats scratch by 3 to 10 points at 1M and at 2M; its validation loss is lower at 0.5M and 1M | −3.8 points at 1M (interval −10.3 to +2.8); +2.5 at 2M (−4.1 to +9.1). Validation loss lower at both points, but only by about 0.01: 0.447 against 0.456 at 0.5M, 0.434 against 0.442 at 1M | **Missed.** Not wrong, because scratch was never 5 or more points ahead. The validation-loss half held, by a margin too small to matter |
| Q2 | Within ±5 points of each other at 6M | +5.9 (−0.1 to +11.9) | **Missed.** Not wrong, because the gap is under 7 |
| Q3 | Scratch within ±5 points of micro16 with its own expert (52.5%) at 6M | 57.5%: +5.0 (−1.6 to +11.6, p 0.16) | **Held,** right at its edge |

Each interval is paired scene by scene: both models face the same 320 scenes, and the test counts the scenes that one solved and the other did not (McNemar).

### Task by task, at 6M

| Task | Pretrained | Scratch | Pretrained − scratch | micro16, own expert |
|---|---|---|---|---|
| LiftTray | 82.5% | 70.0% | +12.5 | 65.0% |
| PickBook | 77.5% | 77.5% | 0 | 60.0% |
| PackBox | 37.5% | 32.5% | +5.0 | 45.0% |
| StackTwoBlocks | 55.0% | 67.5% | −12.5 | 57.5% |
| *Mean of these four, B+'s RL tasks* | *63.1%* | *61.9%* | *+1.3* | *56.9%* |
| CubeHandover | 77.5% | 75.0% | +2.5 | 60.0% |
| LiftPot | 65.0% | 42.5% | +22.5 | 40.0% |
| BookShelf | 55.0% | 40.0% | +15.0 | 32.5% |
| RotateValve | 57.5% | 55.0% | +2.5 | 60.0% |
| **Mean of all 8** | **63.4%** | **57.5%** | **+5.9** | **52.5%** |

- **One task's gap means little alone.** Each task is 40 scenes, so a single task's gap is only good to about ±20 points.
- **Pretrained is ahead or level on 7 of the 8 tasks.** Most of its lead comes from LiftPot, BookShelf and LiftTray. StackTwoBlocks goes the other way.

### Validation loss does not track success here

- **In all three runs, validation loss is lowest at about 1.2–1.5M samples and then rises,** while success keeps climbing from 2M to 6M.
  - This is the usual pattern when a model makes many passes over a small dataset: it keeps fitting the training demonstrations more closely, and its error on unseen demonstrations grows.
  - Here that does not hurt success in the simulator.
- **SmolVLA's expert has a higher validation loss than micro16's own expert all the way through, yet succeeds more often.**
  - Both use the same flow-matching loss and the same distribution of noise levels, so the levels should be comparable. I have not traced why they differ.
  - Either way, the loss level does not rank the two designs.
- **Pretrained and scratch have the same validation loss from about 1.2M samples on.**

## Decision (25 Dec): no B+

You approved the re-score together with the next steps from tab "Winning recipe vs ours: missing steps". My rule was to run B+ only if the pooled gap stayed above 5 points. It is +3.9, so **B+ is dropped.** The pretrained 6M model remains the starting point for the next step: RL that updates the model's weights, in tab "Winner's recipe at small scale". Every later evaluation that compares with it uses the original 320 scenes, where it scores 63.4%.

<details><summary>The decision as it was put to you on 24 Dec</summary>

**Decision for you: RL on both models (B+), or not**

The rule I fixed before the runs says to propose B+ if pretrained beat scratch by more than 5 points at any of the three checks. It did at 6M, by 5.9. What to weigh:

- **The gap is at the edge of the noise.**
  - Its 95% interval runs from −0.1 to +11.9 points.
  - If pretraining did nothing, a gap above 5 at one of the three checks would happen about 20% of the time.
- **B+ on the two 6M models** means DSRL on the size test's four RL tasks (LiftTray, PickBook, PackBox, StackTwoBlocks) for each model: 8 runs.
  - The cost is about $29 expected and about $43 counted at worst case.
  - It needs the cap raised from $580 to about $610.
  - B+ as offered on 22 Dec also included 12M-sample BC runs, about $130 in all. The 6M models already exist, so the RL half alone answers the question.
- **B+ is unlikely to settle anything on these four tasks.**
  - In the size test, RL added the same amount to both models, so the gap after RL was the gap before RL.
  - On B+'s four tasks the gap before RL is +1.3 points.
- **A cheaper, more direct check:** re-score both 6M models on 320 fresh scenes. The evaluation has a fixed second set of scenes for this kind of confirmation.
  - It is one job: about $1.60, $2.62 at worst case.
  - It fits under the current cap.
  - Pooled with today's scenes, the interval narrows from about ±6 to about ±4 points.

**My recommendation: re-score first. Run B+ only if the pooled gap stays above 5 points.** Either way, the pretrained 6M model is our best BC model, and a natural starting point for the next step: RL that updates the model's weights.

</details>

## Files

- **Code:** the SmolVLA expert port is `vla/smolvla.py` (`--expert smolvla --expert-init smolvla_base|scratch`);
  the scorer and figure, `roadmap/next_size/pretrained/score_B.py`; the jobs, `roadmap/next_size/jobs/submit_B.sh`
  and `submit_B_eval.sh`.
- **Records:** BC training in `results/training/smolvla_{pt,sc}_6M_cos/`, evaluations in
  `results/eval/smolvla_*_eval40/`; the scored result in `roadmap/results/next_size/pretrained/score_B.json`.
