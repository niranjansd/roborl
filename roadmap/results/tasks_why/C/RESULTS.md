# Why do tasks differ under RL? Part C: a per-task metric table (2026-12-20)

**The questions this part feeds.**
- **Q1.** Why is LiftTray's RL best so much higher than every other task's?
- **Q2a.** Can a metric taken from the task and its demos alone predict whether a task's RL best falls, stays flat or rises as the BC model is trained longer?

**Units.** "2M" is a BC checkpoint after 2 million training samples (frames drawn, about 5 passes over the 388k training frames); the five RL-tested checkpoints are 2M, the 2.4M cool-down, the 6M snapshot, the finished 6M run and the finished 12M run. "RL best" (rl_max) is the best single test (40 tries, fixed scenes) of a DSRL run within its budget. A "doubling" is a doubling of BC training samples. All demo numbers come from the public human demos (3,060 episodes); the "eval layout" is the scored random position + rotation layout.

## Answer in short

- **Q1: LiftTray's lead comes mostly from where RL starts, plus a longer RL run.** Four things single it out:
  - **It had twice the RL budget.** LiftTray's runs went to 3,000 attempts with 6 tests; every other task stopped at 1,500 with 3. Cut to its first 1,500 attempts, its mean RL best falls from 92.0% to 85.0%. Its lead over the next task (PickBook, 74.5%) shrinks from 17.5 to 10.5 points. At the single test after 1,000 attempts it leads by 9 points (77.5% vs 68.5%).
  - **BC starts highest and fails closest to success.** In the RL harness, the BC models start at 56% on LiftTray, the highest of the 8 tasks (RotateValve 54%, the rest 22–43%). Their stage progress is also the highest (0.75). And 47% of their failures miss only the last stage flag: both grippers on the tray and the tray clear of the table, but not lifted far enough. PickBook has 42%, RotateValve 25%, the other five 0–11%.
  - **The demos fail the same way.** 54 of the 154 eval-layout demos fail the current success check on replay (35%, the worst of the 8 tasks; the next is 10%). 53 of those 54 reach every stage but the lift height.
  - **The success bar is low (task code, one task, untestable at n = 8).** The check needs both grippers holding the tray, the tray off the table, and about 2.3 cm of lift. It is checked at every step, so the episode ends the moment that holds. LiftPot needs 10 cm of lift with the pot within 20° of level. PickBook needs about 5 cm, with the book held and off the counter.
  - **Given the same budget, RL's gain on LiftTray is ordinary.** Within 1,500 attempts it adds 29 points over its BC start, 4th of 8. So the lead is the start plus the extra budget, not faster RL.
  - **Not the reason:**
    - The horizon: 25 decisions, the same as LiftPot, which ends at 64.5%.
    - The number of sub-goal flags: 4, typical.
    - The object's position spread (12.3 cm, middle of the 8) and yaw range (±30°, shared by 5 tasks).
    - Data volume: 400 demos, middle.
  - **One data metric does single LiftTray out:** the scored layout's share of its demos. It has 154 eval-layout demos, 46% of its frames, the most on both counts. But its BC success on the benchmark (48%) is still below LiftPot's (52.5%).
- **Q2a: no metric predicts the groups reliably. Some candidates look promising.**
  - **The strongest is demo move variety at 0.4 s** (eval-layout demos, effective number of E1's 53 move bins).
    - It correlates with the slope at ρ = −0.81 (exact p = 0.022). Leaving out any one task, ρ stays between −0.86 and −0.71.
    - It does not split the groups cleanly: AUC for the falling group against the other 4 is 0.875 (p = 0.11).
  - **Two close relatives point the same way:**
    - the share of frames in which both arms move: ρ = −0.62, AUC 0.94;
    - the share of still first moves: ρ = +0.62, AUC 0.06.
  - **One reading:** tasks whose demos keep both hands busy lose RL performance as BC trains longer. The two tasks where one hand is often still do not: RotateValve, where the arms take turns, stays flat; StackTwoBlocks, done one-armed, rises.
  - **None of this beats chance.** 52 predictors were tested on 8 tasks. When the slope is shuffled over the tasks (all 40,320 orders), on average 3.1 predictors reach |ρ| ≥ 0.7, and in 5% of shuffles 7 or more do. We observe 3. No predictor splits the falling group from the rest perfectly; about 1.5 would by chance.
  - **These do not line up with the slope:**
    - every task-code metric: |ρ| ≤ 0.48;
    - demo counts: |ρ| ≤ 0.10;
    - demo replay failures and stage skipping: |ρ| ≤ 0.19;
    - BC learning speed: +0.10 along the 12M run;
    - reach loss per doubling: +0.14;
    - I1 mode count: +0.10;
    - demo ambiguity given the robot state: +0.21.
- **The RL level, unlike its trend, follows BC.**
  - BC stage progress has ρ = +0.905 (p = 0.005), BC at 12M +0.81, and the BC start in the RL harness +0.79.
  - Among data-only metrics, the demos' own stage progress has ρ = +0.73 (p = 0.07). The two tasks whose demos skip reward stages, StackTwoBlocks and PackBox, have the two lowest RL levels.

![Per-task metrics, tasks ordered by the slope of RL's best with BC training](../../../../results/reports/fig/roadmap/tasks_why/fig_task_metrics.png)

## 1. The outcome being explained

RL best (%) per BC checkpoint; mean over the 5; OLS slope against log2(BC samples) with samples 2, 2.4, 6, 6, 12 M (points per doubling); and the mean with LiftTray cut to its first 1,500 attempts (the other tasks unchanged). Group labels are the ones given for this study.

| Task | Group | RL best per model (2M / 2.4M / 6M / 6M fin / 12M) | Mean | Slope, pts per doubling | Mean, ≤ 1,500 attempts |
|---|---|---|---|---|---|
| PackBox | falling | 80.0 / 60.0 / 45.0 / 50.0 / 42.5 | 55.5 | −12.8 | 55.5 |
| PickBook | falling | 80.0 / 87.5 / 65.0 / 77.5 / 62.5 | 74.5 | −8.4 | 74.5 |
| LiftPot | falling | 75.0 / 60.0 / 70.0 / 65.0 / 52.5 | 64.5 | −5.0 | 64.5 |
| BookShelf | flat | 62.5 / 70.0 / 50.0 / 72.5 / 52.5 | 61.5 | −4.8 | 61.5 |
| LiftTray | falling | 92.5 / 95.0 / 97.5 / 95.0 / 80.0 | 92.0 | −3.7 | 85.0 |
| RotateValve | flat | 62.5 / 72.5 / 67.5 / 60.0 / 70.0 | 66.5 | +0.4 | 66.5 |
| CubeHandover | flat | 62.5 / 65.0 / 62.5 / 75.0 / 70.0 | 67.0 | +2.8 | 67.0 |
| StackTwoBlocks | rising | 15.0 / 10.0 / 47.5 / 47.5 / 42.5 | 32.5 | +14.9 | 32.5 |

- **The slope and the labels disagree on one pair.** BookShelf ("flat", −4.8) falls slightly faster than LiftTray ("falling", −3.7). LiftTray's fall is the 12M point alone (the first four are 92.5–97.5%). BookShelf zig-zags. Every test below uses the slope, so it does not depend on the labels. The AUC tests use the labels.
- **Matching LiftTray's budget changes its slope only from −3.7 to −4.0** and leaves every ranking unchanged. All slope correlations are identical with the budget-matched outcome (column `rho_slope1500` in `task_metric_tests.csv`).
- **Noise.** One test is 40 tries, so a single cell carries about ±15 points (95%). The best of 3 tests reads about 4–7 points above a flat run's true level, the best of 6 about 6–10.

## 2. Q1: why LiftTray is highest

| What | LiftTray | Rank of 8 | Next task | Reading |
|---|---|---|---|---|
| RL best, mean of 5 | 92.0% | 1 | PickBook 74.5% | the gap to explain: +17.5 |
| RL best within 1,500 attempts (3 tests, as the others) | 85.0% | 1 | PickBook 74.5% | the extra budget accounts for 7 of the 17.5 points |
| RL test after 1,000 attempts | 77.5% | 1 | PickBook 68.5% | +9 at an identical point |
| BC start in the RL harness (71 tries per model) | 56% | 1 | RotateValve 54% | the highest start; RotateValve shows a high start alone is not enough (it ends at 66.5%) |
| BC stage progress (40-scene benchmark) | 0.75 | 1 | RotateValve 0.65 | its BC gets furthest through the stages |
| BC failures one stage short | 47% | 1 | PickBook 42% | both grippers on, tray clear of the table, lift too low |
| RL gain within 1,500 attempts | +29 pts | 4 | top: BookShelf +37 | ordinary: the lead is not faster RL |
| Eval-layout demos | 154 (46% of its frames) | 1 | StackTwoBlocks 141; RotateValve 39% | the most scored-layout data |
| Demos failing the current check | 35% | 1 (worst) | PickBook 10% | 53 of 54 miss only the lift height |
| Demo time to success / budget | 0.60 | 1 (tightest) | LiftPot 0.45 | its demos use the most of their budget |

**From the task code** (`envs/lift_tray.py`):
- **Success:** both grippers hold the tray (lines 133–135), the tray is off the table (137), and `body z − (rest z − 2.694 cm) ≥ 5 cm` (19, 142–145). That is about 2.3 cm of real lift, checked every step.
- **The four stage flags** (156–159): left grasp, right grasp, held and clear of the table, lifted. Reaching the last one while still holding is success.
- **Failure:** dropping the tray does not end the episode (no `_fail` override; PackBox is the only other such task).
- **Randomisation:** 3 cells 0.15 m apart along y with ±5 mm jitter, and yaw ±30° (79–83, 220–236). The jitter is the smallest of any cell-based task, but the RMS position spread (12.3 cm) is middling.

**Candidate explanations, by how much of the gap each covers:**
1. **Twice the RL budget and twice the tests:** about 7 of 17.5 points. This is a measurement difference, not a task property.
2. **A higher, closer start.** BC is highest on LiftTray in the RL harness, and nearly half its failures are one scalar short of success (lift height). Steering the noise only has to add a little more lift, a small and consistent correction inside the box RL can reach. The demos show the same near miss, so BC copies it, and RL then repairs it. The rest of the gap, about 10 points, is in line with this, but n = 1 cannot prove it.
3. **A lenient final condition** (2.3 cm, checked every step, no drop failure). It makes candidate 2 possible: the "last stage" is a short, easy move. This rests on the code alone; no other task has a comparable check to compare against.
4. **More scored-layout data** (154 demos, 46%). It singles LiftTray out, but it does not show up as higher BC success on the benchmark, so its contribution is unclear.

**Metrics on which LiftTray is alone at one end and ≥ 2 SD from the other 7** (`singles_out_lifttray`):
- eval-layout demos (z = 2.3) and the eval-layout share (2.4);
- demo time used (3.1);
- demos failing replay (7.7);
- the progress of BC failures relative to the demos (2.2) and BC failures one stage short (2.2).

With ~52 metrics, LiftTray will sit at one end of about 13 of them by chance (2 in 8). It does on 14.

## 3. Q2a: does any metric line up with the trend?

**The strongest candidates.** Columns:
- **ρ with slope:** Spearman over the 8 tasks; p is exact over all 8! orderings.
- **Leave-one-out range:** ρ recomputed with each task left out.
- **ρ without LiftTray:** the same with LiftTray dropped.
- **AUC:** falling (4) against the other 4; p is exact over the 70 splits.

| Metric | Side | ρ with slope (p) | Leave-one-out range | ρ without LiftTray | AUC falling (p) |
|---|---|---|---|---|---|
| Demo move variety at 0.4 s, eval layout | data | −0.81 (0.022) | −0.86 to −0.71 | −0.71 | 0.88 (0.11) |
| Reach within RMS 0.5 at 2M | model | −0.81 (0.021) | −0.87 to −0.71 | −0.83 | 0.81 (0.17) |
| Demo move variety at 0.05 s, eval layout | data | −0.71 (0.058) | −0.79 to −0.57 | −0.57 | 0.81 (0.20) |
| Both arms moving | data | −0.62 (0.12) | −0.79 to −0.43 | −0.64 | 0.94 (0.057) |
| Still first moves | data | +0.62 (0.12) | +0.50 to +0.71 | +0.71 | 0.06 (0.057) |
| Eval-layout demos | data | +0.60 (0.13) | +0.50 to +0.61 | +0.61 | 0.44 (0.89) |
| Demo time / budget | data | −0.48 (0.24) | −0.68 to −0.21 | −0.68 | 0.94 (0.057) |
| BC gain per doubling, 5 RL models | model | +0.43 (0.30) | +0.14 to +0.71 | +0.43 | 0.19 (0.20) |

**How to read these:**
- **Demo move variety and both arms moving are one property counted three times.** The variety is low where one hand is often idle: RotateValve (still 51% of the time, both arms moving in 19% of active frames) and StackTwoBlocks (one-armed, 52%). Those are the flat and the rising task.
- **The falling tasks keep both hands moving:** PackBox 91%, LiftPot 91%, LiftTray 89%, PickBook 75%.
- **The flat group is mixed:** BookShelf 71% and CubeHandover 85% stay flat anyway. So "both hands busy" is at best a tendency.
- **A possible mechanism, not tested here:** E1.2 found that the moves lost first with training are fast moves in other directions. A task that needs both hands moving might need more of them, so it could lose more as BC narrows. But reach lost per doubling does not track the slope (ρ = +0.14), so the data do not support this link.
- **Reach at 2M is not interpretable.** Its values span only 94–100% (every model is near the ceiling at 2M), so its ρ = −0.81 ranks differences of a few searched moves.
- **BC learning speed fits three of the four falling tasks.** BC barely improves with training on PackBox (+1.0 points per doubling), LiftPot (+2.0) and LiftTray (+6.1): further training narrows the noise without a better start. But PickBook (falling) has one of the fastest BC gains (+16.4), and the AUC is 0.19 (p = 0.20).

**The multiple-testing check** (`null_calibration.csv`). The 52 predictors exclude the outcomes, the constant scripted share, and budget_steps, which duplicates decisions per episode.

| Outcome | Threshold | Predictors observed | Expected by chance (mean, 95th percentile) | P(at least as many) |
|---|---|---|---|---|
| slope | \|ρ\| ≥ 0.7 | 3 | 3.1, 7 | 0.54 |
| slope | \|ρ\| ≥ 0.8 | 2 | 1.1, 4 | 0.30 |
| mean level | \|ρ\| ≥ 0.7 | 5 | 3.1, 7 | 0.24 |
| mean level | \|ρ\| ≥ 0.8 | 3 | 1.1, 4 | 0.14 |

- **Chance per metric.** For one metric and n = 8 (no ties), P(|ρ| ≥ 0.7) = 0.058 and P(|ρ| ≥ 0.8) = 0.022.
- **The null keeps the metrics' correlations.** It shuffles the outcome, not the metrics, so metrics that move together (variety, still share, both arms moving) stay correlated, as they are here.
- **A perfect split** of the 4 falling tasks from the other 4 has probability 2/70 per metric. None of the 52 reaches it; about 1.5 would by chance.

**The level (secondary).** The mean RL best follows BC:
- BC stage progress ρ = +0.905 (p = 0.005);
- BC at 12M +0.81;
- BC failures one stage short +0.81;
- BC start in the harness +0.79.

Each keeps its sign when any one task is left out. This is expected, since DSRL only steers the BC model's noise. Among data-only metrics, the demos' stage progress has ρ = +0.73 (p = 0.07): the demos of StackTwoBlocks (0.67) and PackBox (0.60) skip reward stages, and those are the two lowest RL levels. Five predictors reach |ρ| ≥ 0.7 with the level against 3.1 expected (p = 0.24).

## 4. The table

Full table with all columns, including the task-code texts: `task_metrics.csv` (one row per task, sorted by slope). Per task × model detail: `task_model_detail.csv`.

**BC model, per checkpoint** (BC success on the 40-scene benchmark, %; reach = share of the 53 first moves reachable within RMS 0.5, %):

| Task | BC success (2M / 2.4M / 6M / 6M fin / 12M) | BC gain per doubling: 5 RL models / 12M run (6 snapshots) | BC start in RL harness | Reach (2M / 2.4M / 6M / 6M fin / 12M) | Reach change per doubling |
|---|---|---|---|---|---|
| PackBox | 38 / 45 / 35 / 25 / 50 | +1.0 / +5.3 | 32 | 100 / 97 / 76 / 70 / 24 | −27.2 |
| PickBook | 12 / 32 / 52 / 62 / 55 | +16.4 / +21.3 | 42 | 97 / 83 / 53 / 46 / 26 | −26.8 |
| LiftPot | 42 / 57 / 52 / 57 / 52 | +2.0 / +3.5 | 43 | 97 / 93 / 79 / 70 / 49 | −17.7 |
| BookShelf | 5 / 18 / 18 / 40 / 52 | +15.9 / +19.6 | 25 | 100 / 86 / 49 / 48 / 26 | −28.1 |
| LiftTray | 38 / 45 / 50 / 52 / 55 | +6.1 / +4.5 | 56 | 97 / 91 / 67 / 60 / 34 | −23.6 |
| RotateValve | 20 / 48 / 57 / 52 / 50 | +9.3 / +10.3 | 54 | 94 / 81 / 51 / 50 / 17 | −28.1 |
| CubeHandover | 15 / 25 / 40 / 42 / 75 | +20.6 / +18.6 | 37 | 96 / 92 / 79 / 75 / 42 | −18.6 |
| StackTwoBlocks | 5 / 12 / 25 / 25 / 38 | +11.7 / +12.2 | 22 | 94 / 72 / 41 / 35 / 27 | −25.6 |

**Task code** (decisions = budget steps / 8 executed steps per DSRL decision; yaw "/ symmetry" divides by the object's own symmetry, approximate):

| Task | Budget, steps (decisions) | Sub-goal flags | Both hands on one object at once | Drop ends episode | Objects/parts | Yaw range, deg (/ symmetry) | Position spread, cm RMS | Success check |
|---|---|---|---|---|---|---|---|---|
| PackBox | 400 (50) | 5 | no | no | 2 flaps | 60 (60) | 9.9 | both flaps within ~8–10° of closed |
| PickBook | 300 (37.5) | 2 | no | yes | 1 | 360 (180) | 12.3 | book ≥ 0.77 m (~5 cm up), off counter, held by ≥ 1 gripper |
| LiftPot | 200 (25) | 4 | yes (stage 4) | yes | 1 | 60 (60) | 8.7 | pot +10 cm, tilt ≤ 20°, off cabinets |
| BookShelf | 800 (100) | 4 | no | yes | 1 | 60 (60) | 12.4 | book touching a shelf, released |
| LiftTray | 200 (25) | 4 | yes (success) | no | 1 | 60 (60) | 12.3 | both grippers holding, off table, ~2.3 cm lift |
| RotateValve | 400 (50) | 4 | no | yes | 2 valves | 60 (60) | 8.5 | each valve turned ≥ 27° |
| CubeHandover | 400 (50) | 3 | yes (transfer) | yes | 1 | 360 (180) | 12.6 | first gripper released, other holding, off table |
| StackTwoBlocks | 400 (50) | 3 | no | yes | 2 cubes | 360 (90) | 12.9 | cube on cube, upper off table, neither held |

**Demo data** (eval layout unless "all"):

| Task | Demos, all (frames) | Demos per layout | Eval-layout demos (share of frames) | Median length, s | Steps to success / budget | Kept of recorded, all / eval | Failing replay | Reaching all stages | Demo stage progress |
|---|---|---|---|---|---|---|---|---|---|
| PackBox | 423 (77.7k) | 106 | 99 (0.21) | 7.9 | 150 / 400 = 0.37 | 0.72 / 0.86 | 0.01 | 0.02 | 0.60 |
| PickBook | 371 (48.8k) | 93 | 92 (0.22) | 5.5 | 97 / 300 = 0.32 | 0.85 / 0.89 | 0.10 | 0.90 | 1.00 |
| LiftPot | 421 (39.2k) | 105 | 77 (0.24) | 5.8 | 89 / 200 = 0.45 | 0.78 / 0.75 | 0.06 | 0.88 | 1.00 |
| BookShelf | 210 (45.5k) | 70 | 73 (0.30) | 9.2 | 166 / 800 = 0.21 | 0.69 / 0.73 | 0.10 | 0.90 | 1.00 |
| LiftTray | 400 (46.9k) | 100 | 154 (0.46) | 6.8 | 120 / 200 = 0.60 | 0.72 / 0.75 | 0.35 | 0.65 | 1.00 |
| RotateValve | 337 (52.2k) | 112 | 115 (0.39) | 8.3 | 149 / 400 = 0.37 | 0.94 / 0.92 | 0.00 | 1.00 | 1.00 |
| CubeHandover | 406 (41.3k) | 102 | 101 (0.37) | 6.3 | 111 / 400 = 0.28 | 0.96 / 0.96 | 0.03 | 0.97 | 1.00 |
| StackTwoBlocks | 492 (59.5k) | 123 | 141 (0.24) | 4.7 | 80 / 400 = 0.20 | 0.82 / 0.72 | 0.04 | 0.01 | 0.67 |

| Task | Move variety 0.05 s / 0.4 s (all layouts) | Still first moves | Both arms moving | Arm balance | Gripper closes per demo | Modal grasp order (share) | Demos closing both grippers | Length CV | Frames after success | Ambiguity given state |
|---|---|---|---|---|---|---|---|---|---|---|
| PackBox | 36.8 / 39.5 (34.6 / 36.4) | 0.14 | 0.91 | 0.86 | 0 | none (1.00) | 0.00 | 0.26 | 0.04 | 0.76 |
| PickBook | 37.6 / 36.9 (34.0 / 32.9) | 0.16 | 0.75 | 0.20 | 1 | B (0.70) | 0.00 | 0.24 | 0.11 | 0.65 |
| LiftPot | 41.8 / 39.9 (39.2 / 36.2) | 0.11 | 0.91 | 0.81 | 2 | AB (0.87) | 1.00 | 0.27 | 0.20 | 0.69 |
| BookShelf | 39.7 / 37.9 (37.7 / 35.1) | 0.15 | 0.71 | 0.19 | 1 | B (0.77) | 0.00 | 0.22 | 0.09 | 0.79 |
| LiftTray | 35.7 / 33.9 (40.5 / 37.1) | 0.14 | 0.89 | 0.91 | 2 | AB (0.50) | 1.00 | 0.19 | 0.16 | 0.69 |
| RotateValve | 10.7 / 10.9 (12.6 / 12.2) | 0.51 | 0.19 | 0.79 | 2 | BA (1.00) | 1.00 | 0.26 | 0.10 | 0.89 |
| CubeHandover | 31.4 / 32.5 (37.5 / 36.9) | 0.24 | 0.85 | 0.69 | 2 | BA (0.61) | 1.00 | 0.56 | 0.12 | 0.87 |
| StackTwoBlocks | 25.8 / 24.9 (33.2 / 30.4) | 0.30 | 0.53 | 0.24 | 1 | B (0.66) | 0.16 | 0.39 | 0.10 | 0.67 |

Arms are A (action dims 0–5, gripper 12) and B (6–11, gripper 13). PackBox demos never close a gripper: they press the flaps shut.

**BC model, failure shape and probes** (mean over the 5 RL models):

| Task | BC success | BC stage progress | BC episodes ended by a drop | BC failure progress / demo progress | BC failures one stage short | Reach in RMS 0.5 | Model move variety (E1.1) | Model modes per state (I1) | Model sample spread, mm (I1) |
|---|---|---|---|---|---|---|---|---|---|
| PackBox | 0.39 | 0.41 | 0.00 | 0.42 | 0.00 | 0.73 | 10.0 | 1.27 | 28 |
| PickBook | 0.43 | 0.62 | 0.16 | 0.32 | 0.42 | 0.61 | 8.8 | 1.30 | 17 |
| LiftPot | 0.53 | 0.57 | 0.01 | 0.26 | 0.03 | 0.77 | 14.3 | 1.43 | 23 |
| BookShelf | 0.27 | 0.39 | 0.23 | 0.17 | 0.03 | 0.62 | 8.1 | 1.23 | 21 |
| LiftTray | 0.48 | 0.75 | 0.00 | 0.52 | 0.47 | 0.70 | 10.1 | 1.20 | 29 |
| RotateValve | 0.46 | 0.65 | 0.00 | 0.38 | 0.25 | 0.59 | 5.4 | 1.47 | 7.5 |
| CubeHandover | 0.40 | 0.58 | 0.00 | 0.32 | 0.11 | 0.77 | 11.6 | 1.17 | 28 |
| StackTwoBlocks | 0.21 | 0.36 | 0.00 | 0.42 | 0.04 | 0.54 | 7.3 | 1.47 | 28 |

## 5. Metric definitions and sources

**Sources.** Paths are relative to `~/code/learnrl/RoboEvalSolution/RoboEval/` (RE), `~/code/learnrl/roborl/` (RR) or `~/data/learnrl/` (D).

| Key | Source |
|---|---|
| S1 | RE `roboeval/envs/{lift_pot,lift_tray,manipulation,pack_objects,stack_books,rotate_utility_objects}.py`, `envs/presets/*.yaml`, `envs/xmls/props/...` (joint ranges), `utils/env_utils.py` (grid spawner), `utils/physics_utils.py:58-64` (joint normalisation). Line numbers per task are in `task_metrics.csv` (`success_check`, `randomisation`) |
| S2 | RE `roboeval/challenge/spec.py` (budget seconds × 20 Hz) |
| S3 | D `reports/e2e/data_by_family.csv`, `data_by_variation.csv`. The `pr_*` columns are the eval layout (random position + rotation): `pr_train_frames` are its training frames, `pr_share_within_family` its share of the task's frames, `draws_pr_*` the expected samples drawn from it |
| S4 | RE `docs/scaled_dataset.md`, episode-count table (VR demos recorded vs episodes kept by the 20 Hz replay filter) |
| S5 | RE `roboeval/challenge/human_reference_episodes.json`: every kept eval-layout demo replayed under the challenge rules. Its counts match the paper's Table 1 as transcribed in D `reports/roboeval/make_figs.py` (e.g. LiftTray 100 of 154) |
| S6 | D `reports/e2e/cache_actions/<variation>/actions.npy` (the next 30 actions of every demo frame), `cache_small/<variation>/{episode,pad}.npy`, `reward/<variation>.npz` (the dataset's reward column) |
| S7 | D `reports/followups/e1/frames/frames.npz`: E1's 4,096 demo frames with robot state |
| S8 | D `reports/roadmap/vocab/tasks_rl/tasks_rl.csv` (bc_bench, base, reach05, eff, rl_max, rl1000, rl_max_tests) |
| S9 | RR `results/eval/<run>/episodes.jsonl`: the 40-scene BC benchmark per episode (success, stage progress, termination) |
| S10 | D `reports/roadmap/i1/modes/<generator>.json`, per-frame rows (6 demo frames per task) |
| S11 | D `dsrl/dsrl4_<model>/evals.jsonl`: LiftTray's test history, for the budget-matched value |
| S12 | RR `roadmap/vocab/grid.py`: E1's 53-move grid (26 directions × slow/fast + hold) |

| Metric (column) | Side | Definition | Source |
|---|---|---|---|
| `budget_steps` | task | episode budget in 20 Hz steps (not tested: same ranks as decisions) | S2 |
| `budget_decisions` | task | budget / 8 executed steps per DSRL decision | S2 |
| `n_stages` | task | stage flags the env latches. Each pays 1/n of the stage reward in DSRL | S1 |
| `two_hands_at_once` | task | 1 if success or the last stage needs both grippers on the object at the same moment: LiftTray (success check), LiftPot (stage 4), CubeHandover (the transfer) | S1 |
| `n_parts` | task | objects or articulated parts the check depends on | S1 |
| `drop_fail` | task | 1 if an object touching the floor ends the episode (`_fail`) | S1 |
| `rot_range_deg` / `rot_range_eff_deg` | task | full width of the yaw randomisation; the same after the object's symmetry (cube 4-fold; rod and book 2-fold assumed) | S1 |
| `pos_rms_cm` | task | RMS distance of the spawn point from its mean: grid cells + uniform jitter; LiftPot: uniform box minus the pot's footprint (its `boundary` site, 0.38 × 0.50 m) | S1 |
| `success_check`, `failure_termination`, `randomisation` | task | text, with file:line | S1 |
| `demo_episodes`, `demo_frames`, `demos_per_variation`, `training_share` | data | kept demos and frames, all layouts; episodes per layout; share of all training frames | S3 |
| `eval_layout_episodes`, `eval_layout_frame_share` | data | kept eval-layout episodes; their share of the task's frames | S3 |
| `demo_len_median_s` | data | median eval-layout episode length | S3 |
| `retention_all`, `retention_eval` | data | episodes kept / VR demos recorded | S4 |
| `replay_fail_share` | data | share of kept eval-layout demos that fail the current check on replay | S5 |
| `replay_full_stage_share` | data | share that succeed and reach every stage flag | S5 |
| `demo_tp_median` | data | median stage progress of the successful demos (< 1 = the demos skip stages the reward counts) | S5 |
| `demo_steps_to_success`, `demo_time_used` | data | median steps to success of the successful demos; that / budget | S5 |
| `scripted_share` | data | 0 for every task: all 3,060 demos are human VR teleoperation. Scripted demos exist only in the 1st-place solution's own training data. Not tested | S3 (e2e.md) |
| `vocab_eff_005_po`, `vocab_eff_04_po` | data | exp(entropy) over the 53 E1 move bins of every eval-layout demo frame's next 0.05 s / 0.4 s hand move, both arms pooled; frames past an episode's end left out at 0.4 s | S6, S12 |
| `vocab_eff_005_all`, `vocab_eff_04_all` | data | the same over all layouts | S6, S12 |
| `still_share` | data | share of arm first moves under 1 mm (E1's hold bin) | S6, S12 |
| `both_arms_active` | data | of frames where a hand moves ≥ 8 mm in the next 0.4 s, the share where both do | S6 |
| `arm_balance` | data | median over episodes of min / max of the two hands' path lengths | S6 |
| `grip_closes_median` | data | median number of open-to-closed gripper commands per demo, both arms | S6 |
| `grip_strategy_modal`, `grip_strategy_key` | data | share of demos with the most common order of first closes (A, B, AB, BA, none); that order | S6 |
| `both_grippers_close` | data | share of demos in which both grippers close at least once | S6 |
| `demo_len_cv` | data | std / mean of eval-layout episode length | S6 |
| `post_success_share` | data | median share of a demo's frames after the reward column first marks success. The column uses the dataset's older check | S6 |
| `demo_ambiguity` | data | for each of E1's demo frames of the task (364–696 frames, all layouts), the mean distance between its next-0.4 s two-hand move and those of its 5 nearest frames by robot state (z-scored, other episodes only), divided by the mean distance to all other-episode frames; median over frames. 1 = the state says nothing about the next move. The object pose is not in the state, so this mixes multimodality with object-driven variation | S7 |
| `bc_<model>`, `bc_mean` | model | BC success on the 40-scene benchmark | S8 |
| `bc_slope_rl5` | model | OLS slope of BC success vs log2(samples), the 5 RL models | S8 |
| `bc_slope_12Mrun` | model | the same along the 12M run's 6 snapshots (2, 4, 6, 8, 10, 12 M) | S9 |
| `bc_harness_mean` | model | BC with random noise on the RL test scenes (71 tries per model) | S8 |
| `bc_tp_mean`, `bc_fail_term_mean` | model | mean stage progress; share of episodes ended by a drop | S9 |
| `bc_fail_tp_rel_mean` | model | mean stage progress of failed BC episodes / `demo_tp_median` | S9, S5 |
| `bc_near_miss_mean` | model | share of failed BC episodes that reached all stage flags but at most one. Low by construction where the demos skip stages (PackBox, StackTwoBlocks) | S9 |
| `reach05_<model>`, `reach05_mean`, `reach05_slope` | model | E1.2 reach within RMS 0.5 (6 demo states per task × 2 arms × 53 moves); mean; slope vs log2(samples) | S8 |
| `e11_eff_mean` | model | E1.1 per-state effective number of moves at sigma 1 | S8 |
| `i1_modes_mean`, `i1_spread_mean` | model | I1 GMM/BIC mode count and mean pairwise hand distance after 0.4 s (32 samples), over the task's 6 frames | S10 |
| `rl_max_<model>`, `rl_max_mean`, `rl_slope` | outcome | RL best per model; mean; OLS slope vs log2(samples), with samples 2, 2.4, 6, 6, 12 M | S8 |
| `rl_max_1500_mean`, `rl_1500_slope` | outcome | the same with LiftTray's best taken over its tests at 500, 1,000 and 1,500 attempts only | S8, S11 |
| `rl1000_mean`, `rl_gain_mean`, `rl_max_tests`, `rl_attempts_max` | outcome | test after 1,000 attempts; rl_max − BC start in the harness; tests per run; longest run | S8 |

**Tests** (`task_metric_tests.csv`, one row per predictor):
- `rho_*` and `p_*`: Spearman ρ and its exact permutation p over all 40,320 orderings, for the slope, the level and their budget-matched versions;
- `loo_*`: the leave-one-task-out minimum, maximum and number of sign flips;
- `rho_*_noLiftTray`: ρ with LiftTray dropped;
- `auc_falling`, `p_auc_falling`: falling vs the other 4, with the exact p over 70 splits;
- `lifttray_rank`, `lifttray_z`, `singles_out_lifttray`: LiftTray's rank, its z-score against the other 7, and whether it is alone at one end with |z| ≥ 2.

## Caveats

- **n = 8 tasks, one RL run per task × model, 40 tries per test.** Every correlation here is exploratory. The null calibration says the slope correlations as a set are what chance gives.
- **Some metrics are judgement calls from the code:**
  - **"Both hands on one object at once":** LiftPot's success check does not require a grasp; its stage 4 does.
  - **"Yaw / symmetry":** the symmetry factors are assumptions.
  - **LiftPot's position spread** uses the pot's boundary site, not a simulated spawn.
  - **PickBook's ~5 cm lift** assumes the book rests near its 0.72 m spawn height.
  - No simulator was run to check any of them.
- **"Demos failing replay"** uses the current check (S5). The dataset's own filter and reward column used an older LiftTray check, which kept 150 of 154 demos as successful. The current check fails 54 of them.
- **E1/I1 per-task values rest on 6 demo frames per task** (I1 coverage on 3, so it is not used). Reach at 2M sits at its ceiling.
- **PackBox 2M and 6M** were being rerun to 3,000 attempts when this was built. If those runs replace the current values, PackBox's slope will change; rerun the script.
- **The group labels were given.** By slope, BookShelf (flat) falls slightly faster than LiftTray (falling).

## Files

Code in `roadmap/tasks_why/C/`, tables in `roadmap/results/tasks_why/C/`, figures in `results/reports/fig/roadmap/tasks_why/` (paths from the repo root):
- `build_task_metrics.py`: the whole analysis. CPU only, about 4 s, reads only. Run with `python3 -I build_task_metrics.py`;
- `task_metrics.csv`: 8 rows × all metrics, the outcomes and the per-model values;
- `task_model_detail.csv`: task × model;
- `task_metric_tests.csv`;
- `null_calibration.csv`;
- `metric_definitions.csv`;
- `fig_task_metrics.png`;
- `run_log.txt`: the script's printout.
