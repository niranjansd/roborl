<!-- Exported from the lab notebook tab "Pretrained action expert (option B)" (2026-12-24). Figures are in fig/roadmap/option_b/; the code in ../../vla/smolvla.py and ../../roadmap/next_size/pretrained/. -->

# Pretrained action expert (option B): does robot pretraining help?

*24 Dec 2026, 09:45 UTC.* **Running.** Both training runs started at 09:29 UTC.

| Expected | What lands |
|---|---|
| ~13:30 UTC | Each run's 2M-sample snapshot. The 1M and 2M evaluations are then submitted automatically and take about 2 hours. |
| ~21:00–22:00 UTC | The 6M-sample ends and their evaluations. This tab is then scored against the predictions below. |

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

- **Expected spend:** about $28.
  - The SmolVLA expert costs about 1.11× micro16's GPU time per training step, so each 6M run costs about $12.
  - Each evaluation job costs about $2.
- **The budget guard counts every job at its worst case when it is submitted:** $15.19 per training run and $2.62 per evaluation job, $35.62 in all. You raised the cap from $565 to $580 for it.
- **The budget ledger (spend counted against the cap) stands at $566.50,** with the two running jobs at their worst case.

## Result

*Not yet: the first evaluations land at about 15:30 UTC, the full result at about 22:00 UTC.*

## Files

- **Code:** the SmolVLA expert port is `vla/smolvla.py` (`--expert smolvla --expert-init smolvla_base|scratch`);
  the scorer and figure, `roadmap/next_size/pretrained/score_B.py`; the jobs, `roadmap/next_size/jobs/submit_B.sh`
  and `submit_B_eval.sh`.
- **Records:** BC training in `results/training/smolvla_{pt,sc}_6M_cos/`, evaluations in
  `results/eval/smolvla_*_eval40/` once they land; the scored tables in `roadmap/results/next_size/pretrained/`.
