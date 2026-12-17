<!-- Exported from the lab notebook tab "E1.1/E1.2: noise share and reach of moves" (2026-12-17). Figures are in fig/roadmap/vocab/; the code in ../../roadmap/vocab/, the tables in ../../roadmap/results/vocab/. -->

# E1.1 / E1.2: does BC training give most of the noise to a few moves and lose the rare ones? (2026-12-17)

**The question:** "has training put some actions occupying most of the representation and lost access to the rare possible states?"

"The representation" here is the action expert's input noise: 420 numbers, and every action chunk the model can produce comes from one noise. The brainstorm splits the question into two measurements:

- **E1.1, occupancy.** Of all the noise, how much turns into each possible move? If a few moves take most of it, training has concentrated the representation.
- **E1.2, reach.** For every possible move the model rarely or never samples, does some noise still produce it? Searching the noise tells "absent" apart from "improbable".

Models are the nano VLA trained by imitation (BC) on the RoboEval demos. "2M" means 2 million training samples (frames seen); one pass over the demos is about 0.39M samples, so 2M, 6M and 12M are about 5, 15 and 31 passes.

## Results in short

- **A few moves take more and more of the noise.** Each state's first move (0.05 s) is sorted into one of 53 possible moves. Along the 12M run, per state, at 2M → 6M → 12M:
  - effective number of moves: 12.1 → 9.0 → 6.0;
  - the most likely move's share of the noise: 37% → 44% → 52%, and the top 3 moves' share: 60% → 69% → 78%;
  - moves never produced by 1,024 random noises: 21 → 29 → 36 of 53.
  - Over 0.4 s (one RL decision), the top 3 moves take 66% → 83% → 95% of the noise.
- **Inside the noise region RL can use, the rare moves are lost.** DSRL's actor picks noise within RMS 0.5. The share of the 53 moves still reachable there falls 97% → 64% → 34%. Of the moves random noise never shows, 95% → 37% → 10% stay reachable there.
- **With noise of ordinary size (RMS ≤ 1.1, what random draws have), 93% → 77% → 58% stay reachable.**
- **With noise of any size, almost every move stays reachable (99% → 99.5% → 94%), but that test is weak.**
  - The same search also produces 150 mm moves in their own direction in 18–45% of cases. These control moves are 2.5× larger than any demo move.
  - 17% → 43% → 60% of the search hits needed noise larger than random draws ever have.
- **The model's repertoire as a whole is not narrower than the demos'.** Pooled over all 48 states, the moves it samples have an effective number of 36–41 at every checkpoint, against 35 for the 4,096 demo first moves. The narrowing is per state: in each situation the model commits to fewer moves.
- **What is lost first is fast moves in other directions, not jitter.** Within RMS 0.5, fast moves (8–60 mm in 0.05 s) still reachable: 97% → 45% → 17%. Slow moves (1–8 mm): 97% → 82% → 50%.
- **States the model trained on narrow more.** These are demo frames from training episodes; the rest come from held-out episodes. At 12M:
  - effective number: 5.0 on training-episode states vs 6.9 on held-out ones;
  - reach within RMS 0.5: 26% vs 42%.
- **The brainstorm's four-way table** (the rows are listed under "Section 4"):
  - **2M → 6M:** both diversity and reach within RMS 0.5 fall, which the table calls "possible practical capability collapse". With unlimited noise, reach is unchanged, so on that budget it reads as "probability concentration".
  - **6M → 12M:** both diversity and reach fall on both budgets.
- **Finishing the schedule (cooling the learning rate down) leaves diversity flat but trims reach a little.** Within RMS 0.5:
  - 2M snapshot → 2.4M cool-down: 97% → 87%;
  - 6M snapshot → 6M finished: 64% → 58%.
- **Against outcomes:**
  - **BC.** Across 16 models, BC success rises as occupancy narrows (ρ = −0.92). But the effective number moves almost exactly with E1's sample spread (ρ = +0.97) and adds nothing beyond it (partial ρ = −0.05). Across these checkpoints, the noise-share measure and the distance spread rank the models the same way, even though they measure different things.
  - **RL.** The five RL-tested models reach 97 / 87 / 64 / 58 / 34% within RMS 0.5. Their RL success is 92.5 / 93.8 / 92.5 / 93.8 / 73.8%. Only the narrowest, 12M, does worse. Five models, so this is descriptive only.

## Method

**The 53 possible moves (fixed in advance, from the demo data only, never from model outputs).** One arm's end-effector move over the chunk's first action (0.05 s):

- 26 directions: the faces, edges and corners of a cube around the hand;
- each direction at two speeds: slow is 1–8 mm and fast is 8–60 mm in 0.05 s;
- plus "hold", under 1 mm.

The thresholds come from the demos' first-move sizes. Half of the 4,096 demo first moves are under 3.5–5.2 mm, 90% are under 22–24 mm, and the largest is 84 mm. Moves of 60 mm or more go into "over", outside the grid. Rotations and grippers are not in the grid; a per-joint entropy covers them (below). The 0.4 s version uses the same directions: hold is under 8 mm, slow is 8–50 mm and fast is 50–350 mm.

**States.** I1's 48 demo frames: 8 tasks × (3 from held-out episodes + 3 from training episodes). E1.2 uses 16 of them: per task, one held-out frame and one training frame.

**E1.1 (occupancy), 16 BC models.**
- **Sampling.** 1,024 noises per state, the same noises for every model, decoded through the frozen model. Each arm's first move is binned, and both arms are averaged.
- **Noise scales.** Sigma 1 is the model's own noise distribution. Sigma 0.5 is noise of the size DSRL's actor uses.
- **Measures:**
  - the effective number of moves, exp(entropy): how many equally likely moves would share the noise as evenly, out of 53;
  - the share of the top 1 and top 3 moves;
  - the moves never produced: a probability below about 0.3%.

**E1.2 (reach), the five RL-tested models.**
- **Targets.** For every state, arm and each of the 53 moves, the target is the bin's centre: 2.8 mm for slow moves, 22 mm for fast moves, 0 for hold.
- **Draws first.** If one of the state's own random draws already lands in that bin, the move counts as reached without search.
- **Search otherwise.** Adam (40 steps, learning rate 0.05) moves the noise from the nearest draw to make the first move land in the bin.
- **Budgets.** The search runs twice:
  - with the noise held inside RMS 0.5, what RL can use;
  - with no limit.
- **Ordinary size.** The middle panel of the second figure keeps only the unconstrained hits whose noise has RMS ≤ 1.1. A random draw exceeds that with probability 0.002.
- **Checks.**
  - Every hit is re-checked in full fp32.
  - The draws counted by the search match E1.1's counts on 99–100% of cells.
  - Every move that random draws produce at least 5% of the time is reached: 111–142 cases per model, all of them.
  - **Negative controls.** Six 150 mm moves along the cube faces, counted only when the move goes in the control's own direction.

**Compute.** Anyscale L4 GPUs, 14 jobs, $11.74 measured in all (failed and lost runs included). Two E1.2 results were lost to a job-script bug, which made one job overwrite another job's files; those two runs were redone with the same settings.

## 1. Training gives most of each state's noise to fewer moves (E1.1)

![Effective number of moves per state and the top move's share, for all 16 BC models](fig/roadmap/vocab/fig_vocab_occupancy.png)

The solid lines show one state at a time. The dashed lines pool all 48 states, which is the model's whole repertoire.

- **Per state, the noise concentrates steadily with training.** The two runs, the cool-downs and the separate 1M and 3M runs all lie on one curve, so the number of samples seen, not the run, sets the level.
- **Pooled, the repertoire stays at 36–41 effective moves,** level with the demos' 35. The model has not forgotten how to move in any direction overall. In each situation it reserves less of the noise for the alternatives.

Every BC model, first move (0.05 s, sigma 1), and the 0.4 s move. Per state, averaged over 48 states × 2 arms.

| Model | Samples (passes) | Effective moves (of 53) | Top move | Top 3 | Never produced (of 53) | 0.4 s: effective moves | 0.4 s: top 3 |
|---|---|---|---|---|---|---|---|
| 12M run at 2M | 2M (5) | 12.1 | 37% | 60% | 21 | 9.5 | 66% |
| 12M run at 4M | 4M (10) | 10.3 | 41% | 65% | 26 | 6.3 | 76% |
| 12M run at 6M | 6M (15) | 9.0 | 44% | 69% | 29 | 4.5 | 83% |
| 12M run at 8M | 8M (21) | 7.4 | 47% | 72% | 32 | 3.2 | 91% |
| 12M run at 10M | 10M (26) | 6.4 | 51% | 76% | 35 | 2.7 | 93% |
| 12M run, finished | 12M (31) | 6.0 | 52% | 78% | 36 | 2.5 | 95% |
| 6M run at 1M | 1M (3) | 15.7 | 31% | 52% | 15 | 11.5 | 60% |
| 6M run at 2M | 2M (5) | 11.6 | 37% | 61% | 23 | 8.9 | 68% |
| 6M run at 3M | 3M (8) | 12.1 | 38% | 61% | 23 | 7.8 | 71% |
| 6M run at 4M | 4M (10) | 10.5 | 41% | 65% | 26 | 6.2 | 77% |
| 6M run at 5M | 5M (13) | 9.8 | 42% | 66% | 27 | 5.0 | 82% |
| 6M run, finished | 6M (15) | 9.3 | 42% | 68% | 29 | 4.5 | 84% |
| 2.4M cool-down (6M run) | 2.4M (6) | 10.9 | 40% | 64% | 24 | 7.7 | 72% |
| 4.8M cool-down (6M run) | 4.8M (12) | 9.7 | 42% | 67% | 27 | 5.2 | 81% |
| 1M run, finished | 1M (3) | 13.6 | 35% | 57% | 20 | 11.5 | 62% |
| 3M run, finished | 3M (8) | 11.7 | 39% | 62% | 24 | 7.3 | 73% |

**At sigma 0.5 (the size of noise DSRL's actor uses), there are few moves to begin with.** Per state, the effective number is 3.6 → 3.2 → 2.6 at 2M → 6M → 12M. Small noise mostly decodes to the model's preferred move at every stage. The left panel below shows the 0.4 s move, where the narrowing is strongest.

![Effective moves over 0.4 s and at sigma 0.5](fig/roadmap/vocab/fig_vocab_occupancy_more.png)

**Per joint (normalised entropy of each of the 12 position and rotation dimensions, over 8 bins of equal demo mass), training narrows every joint by about the same amount.** Position falls 0.64 → 0.57 → 0.47 and rotation 0.63 → 0.55 → 0.45 at 2M → 6M → 12M. No single joint collapses first. The gripper command is almost constant within a state at every checkpoint (0.035 → 0.020 → 0.005).

## 2. Within RL's noise region, rare moves become unreachable; with any noise they mostly stay (E1.2)

![Share of the 53 moves reached within RMS 0.5, with noise of ordinary size, and with noise of any size, for the five RL-tested models](fig/roadmap/vocab/fig_vocab_reach.png)

| Model | Random draws within RMS 0.5 land on | Reachable within RMS 0.5 | Never-produced moves reachable within RMS 0.5 | Reachable with ordinary-size noise | Reachable with any noise | Any-noise hits needing RMS > 1.1 |
|---|---|---|---|---|---|---|
| 12M run at 2M | 20% | 97% | 95% | 93% | 99% | 17% |
| 2.4M cool-down | 18% | 87% | 71% | 87% | 99% | 30% |
| 12M run at 6M | 16% | 64% | 37% | 77% | 99.5% | 43% |
| 6M run, finished | 16% | 58% | 26% | 77% | 99.5% | 43% |
| 12M run, finished | 11% | 34% | 10% | 58% | 94% | 60% |
| 150 mm controls, own direction | — | ≤ 5% | — | ≤ 10% | 18–45% | — |

"Never-produced" means none of the 1,024 sigma-1 draws landed there. Shares are over 16 states × 2 arms × 53 moves.

- **Reach within RMS 0.5 falls along training: 97% → 64% → 34%.** The 95% intervals (bootstrap over states) of the drop are −46 to −22 points for 2M → 6M and −39 to −21 points for 6M → 12M. Search adds most of the reach at every stage: random draws inside the ball land on only 11–20% of the moves.
- **The lost moves are mostly fast.** Within RMS 0.5:
  - fast moves reachable: 97% → 45% → 17%;
  - slow moves: 97% → 82% → 50%;
  - hold: 100% → 88% → 72%.
  
  A late model can still nudge the hand a little in most directions within RL's budget. It can no longer commit to a fast move in a direction other than its preferred one.
- **The unconstrained search reaches nearly everything, but only by leaving the normal range of the noise.** At 12M, 60% of its hits need noise that a random draw has with probability 0.002. The same search moves the hand 150 mm (2.5× any demo move) in the asked direction in 18–45% of cases. So "reachable with some noise" is close to "reachable by pushing the network outside its training distribution". It is not evidence that the move is still in the model's working vocabulary.
- **The finished schedule trims reach a little:** 97% → 87% for 2M → 2.4M cool-down, and 64% → 58% for 6M snapshot → finished. The intervals exclude zero; diversity does not change significantly.
- **States from training episodes narrow more.** Reach within RMS 0.5, held-out vs training-episode states:

  | Model | Held-out | Training-episode |
  |---|---|---|
  | 2M | 99% | 95% |
  | 6M | 77% | 50% |
  | 12M | 42% | 26% |

  This matches I1's earlier finding that training states keep getting closer to their demos.

## 3. One state in full

![One StackSingleBookShelf state, arm 1, at 2M and at 12M: share of the noise per move, and which moves the search reaches](fig/roadmap/vocab/fig_vocab_example.png)

This is the median state for the 2M → 12M change.

- **At 2M:** the noise splits between two fast moves (35% each), with a long tail across 43 moves. Ten moves are never produced, and every one of them is reachable within RMS 0.5.
- **At 12M:** one move takes 75% of the noise and only 9 moves are ever produced. Of the 44 never produced, all are reachable with unlimited noise, but only 1 within RMS 0.5.

## 4. The brainstorm's four-way table

Diversity is the per-state effective number at sigma 1. Coverage is reach. A change counts when its 95% bootstrap interval excludes zero and it is large enough to matter; otherwise it is "flat".

| Change | Diversity | Coverage within RMS 0.5 | Reading (RMS 0.5) | Coverage with any noise | Reading (any noise) |
|---|---|---|---|---|---|
| 12M run, 2M → 6M | 12.1 → 9.0, down | 97% → 64%, down | possible practical capability collapse | 99.4% → 99.5%, flat | probability concentration |
| 12M run, 6M → 12M | 9.0 → 6.0, down | 64% → 34%, down | possible practical capability collapse | 99.5% → 94.4%, down | possible practical capability collapse |
| 2M snapshot → 2.4M cool-down | 12.1 → 10.9, flat | 97% → 87%, down | outside the table | 99.4% → 99.5%, flat | outside the table |
| 6M snapshot → 6M finished | 9.0 → 9.3, flat | 64% → 58%, down | outside the table | 99.5% → 99.5%, flat | outside the table |

**How to read it.** In the region RL can steer, training does more than concentrate probability: moves the model could produce at 2M can no longer be produced there at all. In the whole noise space, 2M → 6M is pure concentration, and 6M → 12M starts to lose moves even there.

**One more thing to weigh.** The brainstorm notes that an even spread is a reference for capability, not the policy we want. A competent policy should concentrate. What matters for RL is whether the alternatives stay reachable inside its budget, and that is what drops here.

## 5. Against BC and RL success

![Effective number and reach against BC success, RL success and sample spread](fig/roadmap/vocab/fig_vocab_vs_outcomes.png)

- **BC success rises as the noise concentrates.** Across 16 models, ρ = −0.92.
- **This adds nothing beyond spread.** The effective number tracks E1's sample spread (the distance between samples' hand positions after 0.4 s) at ρ = +0.97. Controlling for spread leaves a partial ρ of −0.05; detecting an effect at n = 16 would need |ρ| ≥ 0.51.
- **So across these checkpoints, spread was an accurate proxy for occupancy.** That is an empirical result, not a definition: the two measure different things and could have come apart. What E1.2 adds is the type of loss. The moves are not gone from the network; they leave the region RL can reach.
- **RL success (DSRL on LiftTray, 80 tries each, one seed):**

  | Model | Reach within RMS 0.5 | RL success |
  |---|---|---|
  | 2M snapshot | 97% | 92.5% |
  | 2.4M cool-down | 87% | 93.8% |
  | 6M snapshot | 64% | 92.5% |
  | 6M finished | 58% | 93.8% |
  | 12M | 34% | 73.8% |

  - The four models above 50% reach do equally well. The one model at 34% is the one RL could not lift.
  - It fits a threshold, but five models cannot separate that from any other monotone story.
  - Within RMS 0.5, reach ranks the five models exactly opposite to BC success (ρ = −1.00), and exactly with spread (ρ = +1.00). All three move together along training here.

## Caveats

- **The reach numbers are lower bounds, loose for the late models.**
  - Each search had one start and 40 Adam steps. The brainstorm asked for several starts.
  - A 150-step rerun on two states (9 and 24), at 2M and 12M, matched the 40-step results to within 0.01 at step 40 and then showed:

  | Model, state | Budget | 10 steps | 20 | 40 | 80 | 150 |
  |---|---|---|---|---|---|---|
  | 2M, state 9 | RMS ≤ 0.5 | 16% | 43% | 98% | 99% | 99% |
  | 2M, state 9 | any | 54% | 79% | 93% | 100% | 100% |
  | 2M, state 24 | RMS ≤ 0.5 | 94% | 99% | 100% | 100% | 100% |
  | 12M, state 9 | RMS ≤ 0.5 | 3% | 3% | 3% | 3% | 3% |
  | 12M, state 9 | any (ordinary size) | 5% | 13% | 30% (5%) | 96% | 99% (5%) |
  | 12M, state 24 | RMS ≤ 0.5 | 17% | 31% | 49% | 64% | 72% |
  | 12M, state 24 | any (ordinary size) | 75% | 92% | 97% (84%) | 98% | 98% (84%) |

  - The 2M model is saturated by 40 steps. The 12M model's reach within RMS 0.5 can rise by up to about 20 points with more steps on some states, and not at all on others.
  - The 2M → 12M gap (97% vs 34%) would shrink with more search, but it would not close: the more-searched 12M state still stays below 75%.
  - Reach with ordinary-size noise did not change with more steps.
- **"Ordinary size" is a cut of the unconstrained search, not a search of its own.** The planned RMS-1 budget was not run. A search held to RMS ≤ 1.1 from the start might find more.
- **Only the first action.** E1.1 covers the 0.05 s and 0.4 s moves; E1.2 covers only 0.05 s. The 53-move grid is a choice: other direction or speed splits would shift the numbers, though probably not their order.
- **Sample sizes.**
  - E1.2 used 16 states; E1.1 used 48.
  - "Never produced" means a probability below about 0.3%, given 1,024 draws.
  - Five RL models with one RL seed each: the RL comparison is descriptive.
- **Unconstrained controls.** That budget reaches 150 mm moves in 18–45% of cases, so its near-100% reach for the 53 moves says little on its own.

## Files

- **Code:** `roadmap/vocab/` in this repo:
  - `grid.py`: the 53 moves;
  - `bundle.py`: the 48 states;
  - `probe.py`: sampling and noise search;
  - `job.sh`: the cloud job;
  - `analyze.py`: tables and figures.
- **Tables:** `roadmap/results/vocab/`:
  - `vocab_e11.csv`, `vocab_e12.csv`, `vocab_joint.csv`;
  - `vocab_change.csv`, the four-way table with intervals;
  - `vocab_vs_outcomes.csv`;
  - `conv_steps.csv`, the 150-step check.
- **Raw probe outputs** (sampled moves and searched noises, .npz) stay local.
