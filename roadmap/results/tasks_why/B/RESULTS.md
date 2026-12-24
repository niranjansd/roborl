# B. Where along each task's sub-goals do attempts stop, under BC and after RL?

**What this page is.** A read-only analysis of the logs of the 40 DSRL v4 runs (8 RoboEval tasks x 5 BC models). It splits every attempt into the task's sub-goal stages. For each stage it asks how often the robot gets past it, under the BC model alone and after RL. It answers three questions:

1. At which stage does each task and model fail?
2. Which stage's pass rate moves with BC training?
3. Does RL fail where random exploration never reaches, so there is nothing to learn from (a reward-signal problem)?

**Setup in one paragraph.** The policy is a small vision-language-action model: a frozen vision-language backbone plus a flow-matching action expert. The expert turns Gaussian noise into a chunk of 30 steps x 14 joint values. It was trained by behaviour cloning (BC) on the task demos. There are five BC checkpoints, in order of training:

- **2M**: a snapshot after 2M training samples.
- **2.4M cooled**: 2.4M samples, with the learning rate cooled down at the end.
- **6M snapshot**: taken partway through a run.
- **6M finished**: a run that finished at 6M.
- **12M**: a finished 12M run.

RL (DSRL v4) keeps the BC model frozen. A SAC controller picks the input noise at every decision, where one decision is 8 environment steps (0.4 s at 20 Hz). The noise is limited to an RMS of at most 0.5. Reward per decision = the increase in the task's sub-goal progress, plus a bonus of 7/3 on the decision where the task succeeds. **RL best** is the best 40-attempt test within the run (tasks_rl.csv, column rl_max).

Trend groups (RL best against BC training):

- **Falling**: LiftTray, PackBox, LiftPot, PickSingleBookFromTable.
- **Flat**: RotateValve, CubeHandover, StackSingleBookShelf.
- **Rising**: StackTwoBlocks.

## Glossary

- **Flag**: a sub-goal check in the task code, for example "left hand grasps the tray". Once a flag turns on it stays on (it latches). Progress is the share of flags that are on.
- **Stage k**: at least k flags on, or the task already succeeded. The logs record how many flags latched at each decision, but not which ones, so stages count flags. The names below give the flag that the task code and the increment patterns make most likely.
- **Pass rate of a stage**: of the attempts that reached the previous stage, the share that also reach this one.
- **Bottleneck**: the stage with the lowest pass rate.
- **BC**: the BC model with random noise. This pools two sets of attempts. The first is 71 attempts on the 40 test scenes: rounds 0 and final, minus the first attempt in each fresh env slot, as in tasks_rl.py. The second is about 100 warm-up attempts. Total: about 170 per model.
- **Warm-up**: the training attempts with index < 100 and no controller decisions. That is the pure BC model with random noise on about 100 distinct training scenes, before RL starts.
- **After RL**: the trained controller's tests after at least 1,000 training attempts. That is 80 attempts (2 tests x 40 scenes); on LiftTray, whose runs were 3,000 attempts long, it is 200 attempts (5 tests). The controller is deterministic at test time.
  - Also computed: **RL best**, the single test at rl_max_at (40 attempts).
  - Also computed: **RL training**, the last 300 training attempts, run with exploration noise.
- **Early / late models**: early = 2M and 2.4M cooled, pooled; late = 6M finished and 12M, pooled.

## Method

Each attempt's per-decision rewards are converted into a flag count per decision: subtract 7/3 on the success decision, then multiply by the number of flags. The count matched the logged progress in all 77,056 episodes. The stage ladder treats a success as having passed every stage. This is needed because four tasks can succeed without every flag; see Q1.

Some flags are never needed for success and failures almost never reach them. These are folded into the previous stage:

- PackBox: 5 flags become 3 stages.
- StackTwoBlocks: 3 flags become 2 stages.
- StackSingleBookShelf: its 4th flag is the success test itself, so 4 flags become 3 stages.

Pass rates come with 95% Wilson intervals in stages_per_cell.csv. The early-versus-late change uses a two-proportion z-test. Success probability is the product of the stage pass rates. So the change in log success between early and late models splits exactly into one term per stage (stage_trends.csv, column share_of_dlog).

## Q1. The flags of each task, their order, and whether they are sequential

The flags come from RoboEval/roboeval/envs. Numbers are pooled over the 5 models.

- **LiftTray** (4 flags): left hand grasps, right hand grasps, both hold it with the tray off the table and floor, lifted 5 cm. Success means all four at the same moment. Successes always have all 4 flags. The most common flag counts per decision in BC attempts are [2,1,1] (16% of attempts), [1,2,1] (15%), [1,1,1,1] (14%) and [3,1] (12%). The last flag latches on the success decision in 99% of successes: the lift comes last and alone. 24% of increments carry 2 or more flags.
- **LiftPot** (4 flags): left grasp, right grasp, pot above the success height, and lifted + upright + both hands. Success needs only height + upright + no contact with the cabinets. 36% of BC successes (22% after RL) have only 1 to 3 flags, mostly "one hand + lifted".
- **PickSingleBookFromTable** (2 flags): book grasped; grasped with the book off the counter and floor. Success also needs the book raised to 0.77 m. With both flags on, BC succeeds 82% of the time and RL 94%.
- **CubeHandover** (3 flags): cube grasped, the other hand holds it, the other hand holds it off the table. Success means the first hand lets go with the cube in the air. The usual pattern is grasp, then flags 2 and 3 together on the success decision.
- **PackBox** (5 flags): left flap gripped, right flap gripped, right flap shut, left flap shut, both shut. Success = both shut, which is flag 5. Only 3% of successes have the two grip flags. The usual success is "one flap shut, then the second flap shuts and both are shut on the same decision". So the ladder is mostly 1 flap → 2 flaps → both shut together.
- **RotateValve** (4 flags): grasp valve A, turn A by at least 0.1, grasp valve B, turn B. Success = both turned. The flags come strictly one at a time (4% multi-flag increments). 95% of successes have all 4 flags.
- **StackTwoBlocks** (3 flags): a cube grasped; both cubes held at once; cube stacked with the top cube off the table. Success = stacked and released. The "both cubes held" flag is almost never on: 1% of BC successes, 0% after RL. So the real ladder is grasp → stacked → released.
- **StackSingleBookShelf** (4 flags): book grasped, lifted, touching the shelf, on the shelf and released. Flag 4 is the success condition. Flags mostly come one per decision; "on the shelf" and "released" often come together (8-12% multi-flag increments).

So the flags are sequential on LiftTray, RotateValve, StackSingleBookShelf and CubeHandover. They are not sequential on LiftPot, PackBox and StackTwoBlocks, where success can skip the grip or "both held" flags.

## Q2. Where attempts stop: stage pass rates per model, BC against after RL

Each cell in the tables below is the pass rate in percent, for the 5 models in order: 2M / 2.4M cooled / 6M snapshot / 6M finished / 12M. "RL early→late" is the after-RL pass rate of the early models against the late models, with its p-value. The full figure is fig_B_stage_rates.png.

#### LiftTray (falling)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| one hand on tray | 91 / 99 / 99 / 100 / 98 | 99 / 100 / 98 / 98 / 98 | 100→98 (0.094) |
| both hands on tray | 76 / 80 / 88 / 91 / 91 | 96 / 96 / 98 / 98 / 92 | 96→95 (0.46) |
| held clear of the table | 88 / 92 / 90 / 92 / 95 | 97 / 98 / 98 / 95 / 94 | 97→95 (0.077) |
| lifted 5 cm | 69 / 76 / 80 / 73 / 78 | 98 / 96 / 94 / 94 / 84 | 97→89 (<0.001) |
| success | 99 / 98 / 100 / 99 / 96 | 100 / 99 / 100 / 99 / 99 | 100→99 (0.49) |

#### PackBox (falling)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| 1 flag (mostly the first flap shut) | 89 / 93 / 94 / 94 / 95 | 88 / 88 / 84 / 92 / 94 | 88→93 (0.089) |
| 2 flags (second flap shut, not with the first; or a grip) | 68 / 73 / 70 / 75 / 78 | 81 / 74 / 81 / 77 / 76 | 78→77 (0.79) |
| 3+ flags (mostly both shut together) | 62 / 68 / 56 / 66 / 69 | 91 / 88 / 69 / 74 / 70 | 90→72 (0.001) |
| success | 82 / 86 / 86 / 81 / 93 | 100 / 91 / 92 / 90 / 85 | 96→88 (0.043) |

#### LiftPot (falling)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| one hand on pot | 78 / 87 / 90 / 89 / 87 | 85 / 82 / 91 / 95 / 88 | 84→91 (0.043) |
| 2 flags (both hands, or one hand + lifted) | 59 / 68 / 71 / 69 / 70 | 88 / 70 / 81 / 79 / 69 | 79→74 (0.31) |
| pot lifted | 76 / 84 / 90 / 84 / 89 | 95 / 87 / 95 / 87 / 85 | 92→86 (0.21) |
| lifted upright in both hands | 98 / 95 / 100 / 99 / 100 | 100 / 98 / 100 / 96 / 98 | 99→97 (0.29) |
| success | 100 / 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 / 100 | - |

#### PickSingleBookFromTable (falling)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| book grasped | 45 / 62 / 68 / 77 / 76 | 81 / 92 / 74 / 84 / 78 | 87→81 (0.13) |
| held off the counter | 81 / 84 / 96 / 95 / 90 | 98 / 99 / 88 / 94 / 82 | 99→88 (0.001) |
| success (raised to 0.77 m) | 76 / 85 / 81 / 81 / 85 | 92 / 95 / 94 / 98 / 88 | 93→94 (0.89) |

#### RotateValve (flat)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| one valve grasped | 93 / 89 / 94 / 92 / 88 | 89 / 88 / 92 / 90 / 94 | 88→92 (0.26) |
| one valve turned | 63 / 91 / 90 / 85 / 85 | 82 / 91 / 89 / 81 / 81 | 87→81 (0.20) |
| other valve grasped | 73 / 91 / 90 / 89 / 91 | 79 / 92 / 95 / 93 / 93 | 86→93 (0.066) |
| other valve turned | 71 / 81 / 78 / 83 / 86 | 93 / 95 / 86 / 87 / 89 | 94→88 (0.12) |
| success | 100 / 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 / 100 | - |

#### CubeHandover (flat)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| cube grasped | 75 / 78 / 92 / 87 / 92 | 86 / 89 / 82 / 96 / 94 | 88→95 (0.018) |
| other hand holds it | 28 / 45 / 60 / 65 / 69 | 74 / 72 / 74 / 77 / 77 | 73→77 (0.42) |
| other hand holds it in the air | 100 / 98 / 99 / 100 / 99 | 100 / 98 / 100 / 100 / 100 | 99→100 (0.28) |
| success (first hand let go) | 89 / 97 / 94 / 94 / 97 | 96 / 98 / 98 / 97 / 93 | 97→95 (0.43) |

#### StackSingleBookShelf (flat)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| book grasped | 38 / 62 / 63 / 62 / 64 | 59 / 76 / 70 / 90 / 82 | 68→86 (<0.001) |
| book lifted | 46 / 56 / 62 / 75 / 64 | 85 / 87 / 68 / 79 / 74 | 86→77 (0.066) |
| book on the shelf (still held) | 70 / 78 / 78 / 87 / 75 | 92 / 94 / 82 / 91 / 84 | 94→88 (0.16) |
| success (released) | 100 / 89 / 88 / 94 / 94 | 100 / 96 / 94 / 98 / 93 | 98→96 (0.46) |

#### StackTwoBlocks (rising)

| stage reached | BC | after RL | RL early→late (p) |
|---|---|---|---|
| a cube grasped | 65 / 82 / 89 / 88 / 90 | 69 / 60 / 89 / 92 / 90 | 64→91 (<0.001) |
| stacked (2 flags) | 10 / 35 / 46 / 42 / 53 | 15 / 21 / 49 / 39 / 54 | 17→47 (<0.001) |
| success (released) | 64 / 90 / 76 / 89 / 89 | 62 / 60 / 77 / 90 / 85 | 61→87 (0.013) |

### Bottlenecks per task, and how they move with BC training

| task | BC bottleneck (pass rate, 2M → 2.4M → 6M snap → 6M fin → 12M) | stage BC training raises most | after-RL bottleneck | stage whose after-RL rate falls for later models |
|---|---|---|---|---|
| LiftTray | lifted 5 cm (69 → 76 → 80 → 73 → 78) | both hands (76 → 91) | lifted 5 cm for 2.4M to 12M (96 → 94 → 94 → 84); both hands for 2M (96) | **lifted 5 cm**: 97 → 89 (12M: 84); 62% of the drop in log success. Also seen in RL best (100 → 92) and in RL training (98 → 90) |
| PackBox | 2 → 3+ flags, i.e. both flaps shut together (62 → 68 → 56 → 66 → 69) | small everywhere (+2 to +6 points) | both shut together for 6M snap to 12M (69-74); 1 → 2 flags for 2M and 2.4M (81, 74) | **both flaps shut together**: 90 → 72, p = 0.001, 84% of the drop. Also seen in RL best (94 → 75) and RL training (88 → 76) |
| LiftPot | second hand (59 → 68 → 71 → 69 → 70) | spread over the first 3 stages (+5 each) | second hand for 2.4M to 12M (69-81); first grasp for 2M (85) | second hand (2M 88 vs 12M 69) and lift (95 vs 85). Same direction in RL best and RL training, not significant pooled, because 2.4M cooled is low too |
| PickBook | grasp (45 → 62 → 68 → 77 → 76) | grasp (+23 points, 72% of BC's gain) | grasp (74-92) | **book held off the counter**: 99 → 88, p = 0.001; grasp too in RL best (93 → 78, p = 0.008) |
| RotateValve | 2M: turning the first valve (63); others: turning a valve (78-86) | first turn, 2M → 2.4M only | no single stage: all 79-91 | none (changes within ±8 points, all p > 0.06) |
| CubeHandover | hand-over to the other hand (28 → 45 → 60 → 65 → 69) | hand-over (+30 points, 77% of BC's gain) | hand-over (72-77, the same for all 5 models) | none: RL lifts every model's hand-over to about 75% |
| BookShelf | grasp (38-64) and lift (46-75) | grasp and lift (83% of BC's gain) | grasp for 2M and 2.4M (59, 76); lift for the later models (68-79) | lift: 86 → 77 (p = 0.07), while grasp rises 68 → 86 |
| StackTwoBlocks | stacking (10 → 35 → 46 → 42 → 53) | stacking (+24 points, 74% of BC's gain) | stacking (15 → 21 → 49 → 39 → 54) | rising, not falling: RL leaves the stacking rate where BC had it for every model |

**Answer to "which stage moves with BC training".** Under BC, more training mostly raises the early, acquisition stages: the second hand on the tray, grasping the book, handing over the cube, stacking, grasping and lifting the book onto the shelf. The final physical step barely moves: lifting the tray 5 cm, shutting both flaps together, raising the book or pot.

**Answer to the falling-task test.** In 3 of the 4 falling tasks, the after-RL rate that drops for later models sits at the last physical step:

- LiftTray: the 5 cm lift.
- PackBox: shutting both flaps together.
- PickSingleBookFromTable: holding the book clear of the counter.

That is the same stage that BC training did not improve. For the early models, RL takes that stage to 90-99%; for the late models, to 72-89%. LiftPot is the exception: its drop is smaller and spread over the second hand and the lift.

**Where attempts end.** Pooled over models, the most common failure is the same for BC and after RL:

- LiftTray: held but not lifted (BC 19% of attempts, after RL 6%).
- CubeHandover: grasped but never handed over (39% → 22%).
- StackTwoBlocks: grasped but never stacked (51% → 50%).
- StackSingleBookShelf: never grasped (42% → 24%).
- PickSingleBookFromTable: never grasped (34% → 18%).
- PackBox: one or two flags but never both shut (49% → 35%).

## Q3. StackTwoBlocks: do 2M and 2.4M cooled fail at a stage their warm-up almost never passes?

**Only 2M does.**

- **2M.** In its 100 warm-up attempts, 64 grasped a cube, 8 stacked and 5 succeeded. After RL it still fails at stacking: 15% of grasps get stacked. RL did learn something during training. Success with exploration rose from 5% in the first 100 attempts to 20% over the last 300 (61 of 300). But the deterministic test controller scored only 15%, 2.5% and 10% in its three tests.
- **2.4M cooled.** Its warm-up passes stacking: 79 grasped, 30 stacked, 27 succeeded. That is a stronger signal than BookShelf 2M had (14 successes) or CubeHandover 2M (20), and both of those gained about 50 points. Yet RL made 2.4M cooled worse than BC on every stage:
  - grasp: 82 → 60%
  - stack: 35 → 21%
  - release: 90 → 60%
  - tests: 10%, 5%, 10%, against BC's 24%.

  After the warm-up, its training success stayed at 12-33% per 100 attempts, mostly below the warm-up's 27%.
- **The other models.** RL barely changes StackTwoBlocks at all. Success over the tests pooled after 1,000+ attempts, for 2M / 2.4M / 6M snap / 6M fin / 12M:
  - after RL: 6 / 8 / 34 / 32 / 41%
  - BC: 4 / 26 / 31 / 33 / 43%

  The "rising" pattern of RL best is BC's own rise, plus the max-of-3-tests effect.

## Q4. Is there a reward-signal problem? Warm-up signal density against RL's gain

The reward is dense: every flag pays. In every one of the 40 cells, the warm-up reached the first flag in 37-100% of attempts. Warm-up success ranges from 5% to 69%. Only one cell is below 10%: StackTwoBlocks 2M, with 5 successes in 100. See fig_B_signal.png.

Rank correlations over the 40 cells:

| what is compared with warm-up success | rank correlation | p-value |
|---|---|---|
| RL gain (RL best minus BC) | −0.34 | 0.03 |
| share of BC's failures that RL fixed, gain / (1 − BC) | +0.02 | 0.92 |
| RL best | +0.42 | 0.007 |

The negative correlation with gain is headroom: a cell whose warm-up already succeeds often has less left to gain. The cells with the sparsest warm-up signal gained the most:

- BookShelf 2M: 14 successes in 100, +53 points.
- CubeHandover 2M: 20 successes in 100, +47 points, with the hand-over passed in only 21% of warm-up attempts.

Each cell's warm-up rate of passing its own after-RL bottleneck does not predict the share fixed either (+0.15).

**Conclusion.** Apart from the one starved cell, StackTwoBlocks 2M, RL's results do not track how often random exploration reached the goal. The falling tasks lose at stages that the warm-up of the late models passes as often as the early models' warm-up, or more often. For example, the 12M warm-up succeeds in PackBox (both flaps shut together) in 49 of 98 attempts, yet RL ends at 42%.

## Q5. Timing: decisions per attempt, and the decision at which each flag latches

A decision is 8 environment steps. The budget column is the task's step budget divided by 8. The flag columns give the median decision at which the attempt reached 1, 2, ... flags, among the attempts that got there. BC = 5 models pooled; RL = tests after 1,000+ attempts, pooled.

| task | budget (decisions) | BC: decisions per attempt | RL: decisions per attempt | BC: median decision each flag count is reached | RL: same | median decision of success, BC / RL |
|---|---|---|---|---|---|---|
| LiftTray | 25 | 20.0 | 15.0 | 9, 11, 11, 16 | 8, 9, 9, 13 | 16 / 13 |
| PackBox | 50 | 38.9 | 34.6 | 14, 20, 19, 22, 26 | 12, 17, 16, 20, 24 | 17 / 15 |
| LiftPot | 25 | 19.0 | 17.4 | 9, 10, 11, 11 | 9, 9, 11, 11 | 12 / 11 |
| PickBook | 38 | 21.6 | 15.5 | 11, 12 | 10, 11 | 13 / 12 |
| RotateValve | 50 | 36.5 | 34.5 | 8, 18, 20, 21 | 8, 18, 20, 22 | 22 / 22 |
| CubeHandover | 50 | 34.7 | 27.3 | 6, 13, 13 | 6, 12, 12 | 13 / 12 |
| BookShelf | 100 | 55.1 | 49.0 | 11, 14, 19, 20 | 11, 13, 17, 19 | 20 / 19 |
| StackTwoBlocks | 50 | 40.5 | 41.5 | 7, 10, 18 | 6, 11 | 12 / 11 |

**What the timing shows.**

- Successes finish well inside the budget. Only 0-11% of successes come in the last fifth of the budget, so the budget rarely decides success. Failed attempts run the full budget, except PickBook and BookShelf, where some failures end early because the book is dropped.
- RL makes successful attempts faster, but mainly for the early models. Median decision of success, BC → after RL:
  - LiftTray: 2M 16 → 11, 2.4M 16 → 12, 6M snap 16 → 14, 6M fin 15 → 14, 12M 15 → 15.
  - CubeHandover 2M: 18 → 12.
  - PackBox 2M: 18 → 12.5.
  - BookShelf 2M: 19 → 15.
- For 12M, RL leaves the timing unchanged.

## Caveats

- **Which flag is unknown.** The logs give only how many flags latched at each decision, not which. Stage names follow the task code and the increment patterns. For PackBox and LiftPot, a "2 flags" stage mixes several flag combinations.
- **Several flags at once.** 24-55% of flag increments carry 2 or more flags on LiftTray, LiftPot, PickBook, CubeHandover and PackBox. A stage passed on the same decision as the next one cannot be told apart from it.
- **Warm-up scenes are easier than test scenes.** The warm-up succeeds 7 points more often than the 40 test scenes on average (10-12 points on CubeHandover, LiftPot, PickBook, PackBox and StackTwoBlocks). Every model uses the same 40 test scenes, so this offset is per task and does not change comparisons between models.
- **Small samples.** "After RL" is 80 attempts per model (200 on LiftTray). The conditional rates of late stages rest on fewer attempts, down to 8-10 for the release stage of StackTwoBlocks 2M and 2.4M cooled. Use the early-versus-late pooled tests, not single-model differences.
- **RL best reads high.** It is the best of 3-6 tests, so it overstates the gain by about 4-10 points. The share-fixed relation uses it.
- **Test controller against training controller.** The test controller is deterministic: the noise is b·tanh(mean), with no exploration. On StackTwoBlocks it scores 6-14 points below the exploring training controller for every model; elsewhere the gap is mixed in sign.
- **Runs cut short.** Four runs stopped before 1,500 attempts at the wall-clock cap: StackTwoBlocks 2M at 1,268, StackTwoBlocks 2.4M at 1,312, RotateValve 2M at 1,303 and RotateValve 6M finished at 1,473. Their pooled tests use whatever ran after 1,000 attempts.
- **Folders not used.** The dsrl3_* and *_3k folders were ignored, as instructed. The rl_max of every cell comes from the standard run.

## Files

Code in `roadmap/tasks_why/B/`, tables in `roadmap/results/tasks_why/B/`, figures in `results/reports/fig/roadmap/tasks_why/` (paths from the repo root).

**Scripts**

- stages.py: all numbers.
- figures.py: both figures.

**Tables**

- stages_per_cell.csv: task x model x group x stage. Columns: reached, ended there, pass rate with 95% interval. Groups: bc_test, bc_warm, bc, rl_best, rl_pool, rl_last.
- cells.csv: one row per task x model. Bottlenecks, warm-up signal density, success per group, timing, and the RL-table columns.
- stage_trends.csv: per task x group x stage. Pass rate per model, late minus early, p-value, and the stage's share of the change in log success.
- timing.csv: per cell. timing_pooled.csv: per task.
- flag_order.csv: whether successes need every flag, and multi-flag increments.
- patterns.csv: sequences of flag increments, for successes and failures.
- summary.json: the correlations quoted above.

**Figures**

- fig_B_stage_rates.png: stage pass rates, BC (hollow) against after RL (filled), per model and task.
- fig_B_signal.png: warm-up success against RL gain and against the share of failures fixed, 40 cells, coloured by trend group.
