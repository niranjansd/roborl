<!-- Exported from the lab notebook tab "Reach vs RL per task" (2026-12-20). Figures are in fig/roadmap/tasks_rl/; the code in ../../roadmap/vocab/tasks_rl.py, the tables in ../../roadmap/results/tasks_rl/, the RL runs in ../dsrl/dsrl4t_*/. -->

# Does losing reach hurt RL on other tasks? DSRL from 5 BC models on 8 tasks (2026-12-18 → 19)

**The question:** "97% → 64% → 34% is telling a story. The confound is that 2M to 6M doesn't decrease much [after RL] … maybe this task is not using the full range. Why don't we test these same checkpoints on all the tasks and see if the story gets clearer." Then: "LiftTray has all the success rate points (BC and RL) for all 5 models in the per task plots, get all the tasks to have all those points."

**Background.** "Reach" is the share of the 53 possible first moves that a BC model can still produce when its input noise stays inside the box RL is allowed to use (RMS ≤ 0.5). DSRL, our RL method, does not change the BC model. It learns which noise to feed it. So a move the model cannot reach inside that box is a move RL cannot pick.

Reach shrinks with training. Along the 12M-sample run it is 97% → 64% → 34% at the 2M, 6M and 12M snapshots (E1.2, averaged over all tasks). Here "2M" means the snapshot after 2 million training samples, about 5 passes over the demos. On LiftTray, though, RL ended about equally well from 2M and 6M, and only 12M fell behind. Either the lost reach does not matter, or LiftTray does not need the lost moves. Running the same RL from the same models on the other tasks tells the two apart.

**Status: complete.** All 5 models now have BC and after-RL points on all 8 tasks: 40 RL runs, 35 of them new.

**Status, 20 Dec 14:45 UTC:** the figures plot RL's best result within each run's budget (next section). The PackBox 2M and 6M repeat runs to 3,000 attempts finished at 12:30 UTC. Given 3,000 attempts, 6M is not capped below 2M on PackBox (section "PackBox to 3,000 attempts" below).

## Update 20 Dec: the figures now plot RL's best result within each run's budget

**Why.** You asked that each model be judged by its accuracy after RL. Until now the figures plotted the test after 1,000 attempts pooled with the next test, and that is not a maximum. LiftTray's runs went on to 3,000 attempts, and there the finished 6M run climbed from 72% at 1,000 attempts to 95% at 3,000.

**What the figures show now.** For each run, the best single test (40 tries) among all its tests within its budget:
- **7 tasks:** 3 tests, after 500 and 1,000 attempts and where training stopped (1,268–1,500).
- **LiftTray, and PackBox 2M and 6M:** 6 tests, one every 500 attempts up to 3,000. For PackBox 2M and 6M these come from the repeat runs of 20 Dec.
- The learning curves show these runs to 3,000 and ring each run's best test.
- The tables and text in sections 1–8 still use the earlier measure.

**The best test reads high.** Taking the best of several noisy tests is like picking a checkpoint on the test set. If a run were flat, the best of 3 tests would read about 4–7 points above its true level, and the best of 6 about 6–10. Within a task every model has the same number of tests, so comparisons inside a task stay fair. LiftTray's levels are inflated a little more than the other tasks'.

**What changes:**
- **Averaged over the 8 tasks,** RL's best is 66, 65, 66, 68 and 59% (2M, cooldown, 6M, finished 6M, 12M), with PackBox 2M and 6M taken from the repeat runs to 3,000 attempts. The earlier measure gave 58, 59, 57, 61 and 54%. The first four are level, and 12M is 4–9 points lower.
- **LiftTray at 3,000 attempts:** the first four models reach 92.5–97.5% and 12M reaches 80%. LiftTray's fall with BC training at 1,000–1,500 attempts was mostly speed: only 12M stays lower.
- **Tasks where the best falls with BC training:** PackBox at the shared 1,500-attempt budget (2M 80%, cooldown 60%, the other three 42.5–50%), but at 3,000 attempts 2M and 6M end level (next section). Also, at 12M, LiftPot (2M 75%, 12M 52.5%) and PickBook (2M 80%, 6M 65%, 12M 62.5%).
- **A task where it rises:** StackTwoBlocks (2M 15%, cooldown 10%, the other three 42.5–47.5%).
- **Reach still does not predict the end level.** Within a task, the mean Spearman ρ between reach and RL's best is +0.18 (it was +0.09). Across tasks, ρ is −0.24 from 2M to 6M and −0.02 from 2M to 12M.
- **12M against 2M:** −7 points on average (Wilcoxon p = 0.30 over 8 tasks).

## PackBox to 3,000 attempts: 6M is slower than 2M, not capped below it (20 Dec)

**The question.** PackBox was the one task where a mid-trained model looked capped below 2M: at 1,500 attempts 6M's best was 45% against 2M's 80%. Both were run again, from scratch with the same settings, to 3,000 attempts (two jobs, about $9 each, started 04:50 UTC, finished 12:30 UTC).

**Tests every 500 attempts (40 tries each):**

| Run | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | best |
|---|---|---|---|---|---|---|---|
| 2M, repeat | 42.5 | 55 | 60 | **75** | 60 | 70 | 75 |
| 6M, repeat | 42.5 | 35 | 62.5 | 45 | 65 | **70** | 70 |
| 2M, original (to 1,500) | 47.5 | 50 | **80** | | | | 80 |
| 6M, original (to 1,500) | 27.5 | 40 | **45** | | | | 45 |

- **6M catches up.** Over the last three tests (2,000–3,000 attempts), 2M scores 68% and 6M 60% (82 against 72 of 120 tries, p = 0.23). Their best tests, 75% and 70%, now replace the PackBox 2M and 6M points in the figures.
- **At the shared budget the fall is still there.** Counting both runs of 2M and 6M at 1,000–1,500 attempts, the five models score 61, 52, 46, 48 and 42% (trend with BC training p = 0.002). So, as on LiftTray, the PackBox fall at 1,500 attempts is mostly speed. Whether the finished 6M run (50%) and 12M (42.5%) would also catch up is not tested; on LiftTray 12M did not (80% against 92.5–97.5%).
- **The first measurement of run-to-run variance.** At 1,500 attempts the same model run twice ended at 80% and 60% (2M), and 45% and 62.5% (6M). Neither difference is significant alone (p = 0.09 and 0.18), but each is as large as the 2M–6M gap that prompted the repeat. Every other cell in this tab is a single run, so a difference of 15–20 points between two models on one task can be luck of the run.

## Answer in short

- **Averaged over the 8 tasks, RL brings every model to about the same success: 54–61%.**
  - **Reach:** the five models keep 97, 87, 62, 57 and 31% reach (2M, 2.4M cooldown, 6M, finished 6M, 12M).
  - **BC start:** they start at 21, 37, 45, 43 and 48% under BC.
  - **After RL:** they end at 58, 59, 57, 61 and 54%.
  - **Gain:** RL's gain shrinks as the BC start rises, from +37 points (2M) to +6 (12M).
- **Reach does not predict where a model ends on a task.** Within a task, the mean Spearman ρ between a model's reach and its success after RL is +0.09 over 8 tasks.
  - **2M → 6M:** both pre-registered tests failed. Across tasks, the reach lost does not track the RL success lost (ρ = −0.25 over 8 tasks; I predicted ρ > 0).
  - **12M:** it does not fall further behind where its reach is lower (ρ = +0.02).
- **The cleanest control, the 2.4M cooldown, ended level with 2M.** It has about 2M's reach (87% vs 97%) and starts 16 points higher under BC. After RL it averages +1 point over 2M: 4 tasks up, 4 level or down (Wilcoxon p = 0.84). On average, neither 2M's extra reach nor the cooldown's better start moved the end level.
- **Single tasks still differ a lot, but not along reach.** The finished 6M run and the 6M snapshot have the same reach (48 vs 49%) and nearly the same start (34 vs 30%) on BookShelf. Yet after RL they are 28 points apart (64 vs 36%, p = 0.001). With one run per cell, I cannot tell whether such gaps come from run-to-run RL variation or from other model differences. Either way, they are as large as anything reach could explain.
- **12M is the only model that ends lower on average (54%).** It ends 18–24 points below the better of 2M and 6M on 4 of 8 tasks (LiftPot, PickBook, PackBox, LiftTray), and level or above on the other 4.
  - Without 12M, there is no trace of a reach effect at all.
  - So the 97 → 64 → 34 story shows up only as 12M ending lower on some tasks. That cannot be separated from 12M's other differences: the best BC start and the most concentrated noise (E1.1).
- **On StackTwoBlocks the high-reach models fail to learn, whatever their start.** 2M (3% BC) and the cooldown (24% BC, the same as 6M) both end below 10%. 6M, the finished 6M run and 12M all train at 42–51% from their first 500 attempts.
- **The fresh-simulator artefact I reported did not replicate.** On the 23 new runs, the first episode in a fresh simulator slot scored 35% against 36% on the same scenes later (p = 0.81). It was found after the fact in the first 17 runs (25% vs 39%), so it was most likely chance.

![Model level: BC and after-RL success per task and averaged](fig/roadmap/tasks_rl/fig_tasks_models.png)

![Reach per task (bars) and success before and after RL (dots), all 5 models on all 8 tasks](fig/roadmap/tasks_rl/fig_tasks_rl.png)

## 1. Reach differs by task, and so does what each model lost

Reach per task comes from E1.2's noise search on all 6 demo states of each task (3 from held-out episodes, 3 from training episodes), × 2 arms × 53 target moves. The E1.2 report used 2 states per task.

| Task | 2M | 2.4M cooldown | 6M | 6M finished | 12M | lost 2M → 6M |
|---|---|---|---|---|---|---|
| StackTwoBlocks | 94 | 72 | 41 | 35 | 27 | −54 |
| BookShelf | 100 | 86 | 49 | 48 | 26 | −51 |
| PickBook | 97 | 83 | 53 | 46 | 26 | −45 |
| RotateValve | 94 | 81 | 51 | 50 | 17 | −43 |
| LiftTray | 97 | 91 | 67 | 60 | 34 | −31 |
| PackBox | 100 | 97 | 76 | 70 | 24 | −24 |
| LiftPot | 97 | 93 | 79 | 70 | 49 | −18 |
| CubeHandover | 96 | 92 | 79 | 75 | 42 | −17 |

LiftTray sits in the middle. So "LiftTray does not use the full range" was possible: on four tasks 6M lost 43–54 points, much more than LiftTray's 31.

## 2. The pre-registered test: does 6M fall behind 2M where it lost more reach?

**Setup.** Each task gets DSRL v4, exactly as on LiftTray (MC critic target, 10 critics, noise box RMS 0.5, 5 updates per step), with the task's own time limit (200–800 steps).
- **Length:** training runs up to 1,500 attempts or the job's time limit (4.6 h; 9.5 h for BookShelf), whichever comes first. 31 of the 35 new runs reached 1,500.
- **Tests:** every test uses the same 40 scenes per task, after 500 and 1,000 attempts and at the end.
- **"After RL":** the test after 1,000 attempts pooled with the next one (80 tries).
- **"BC":** the same model with random noise, tested before and after training (71 tries, after dropping the first episode of each simulator slot; see section 8).

The prediction, written before the results: 6M ends below 2M on StackTwoBlocks, PickBook and RotateValve, by more than on LiftPot and CubeHandover.

| Task | reach lost | BC: 2M / 6M | after RL: 2M / 6M | 6M − 2M after RL |
|---|---|---|---|---|
| StackTwoBlocks | −54 | 3 / 23 | 6 / 34 (2M stopped at 1,268) | **+28** |
| BookShelf | −51 | 10 / 30 | 46 / 36 | −10 |
| PickBook | −45 | 20 / 52 | 74 / 61 | −13 |
| RotateValve | −43 | 28 / 69 | 54 / 68 (2M stopped at 1,303) | +14 |
| LiftTray | −31 | 42 / 66 | 88 / 86 | −1 |
| PackBox | −24 | 24 / 24 | 65 / 43 | **−23** |
| LiftPot | −18 | 28 / 52 | 71 / 70 | −1 |
| CubeHandover | −17 | 15 / 42 | 61 / 60 | −1 |

All values are %. Two rates of 80 tries each differ by up to about ±15 points by chance (95%). Two tasks are beyond that:
- **StackTwoBlocks (+28, p < 0.001)** goes the wrong way for the reach story.
- **PackBox (−23, p = 0.007)** goes the right way, but it lost less reach than five other tasks.

BookShelf, run last, lost the second-most reach (−51) and ended 10 points lower for 6M, within noise. Across the 8 tasks, Spearman ρ between reach lost and RL success lost is −0.25 (p = 0.55). The prediction was ρ > 0.

![Reach lost vs RL success lost, per task](fig/roadmap/tasks_rl/fig_tasks_pairs.png)

## 3. The learning curves: where each model starts, and where it learns

These are the learning curves. x = 0 is the BC model with random noise; then come the tests after 500 and 1,000 attempts and the last test.

![Per-task learning curves, all 5 models](fig/roadmap/tasks_rl/fig_tasks_curves.png)

- **Where the 2M model starts with some competence, it catches up fast.** On LiftPot, PickBook, CubeHandover and LiftTray it starts 24–32 points below 6M under BC and is level or ahead by 1,000 attempts.
  - BookShelf goes further: 2M starts at 10% and reaches 63% at 1,000 attempts. Its last test then fell to 30%, so its pooled "after RL" is 46%.
- **On StackTwoBlocks the 2M family does not learn, and a weak start is not the reason.**
  - **2M:** it starts at 3% under BC, and its attempts usually end after the first of three stages. Its training attempts improved slowly (9% → 14% → 21% per block of 500), while its tests stayed at 15% → 3% → 10%.
  - **The cooldown:** it starts at 24%, the same as 6M. Its training attempts stayed flat (18% → 22% → 19%), and its tests fell to 10% → 5% → 10%.
  - **6M, finished 6M and 12M:** they trained at 42–51% success from their first 500 attempts and tested at 28–48%.
  - So on this task the models with the most reach (94% and 72%) are the ones RL could not improve. That is the opposite of the reach story, and nothing in these runs explains it yet.
- **RotateValve:** 2M was no better than BC (28%) at its first test after 500 attempts (15%). It then climbed to 45% at 1,000 and 63% at 1,303, when the time limit cut it off. The cooldown started at 55% and ended at 70%.
- **PackBox, where 2M and 6M started level (24%):** 2M was ahead at every test, ending 80% vs 45% at 1,500. But the cooldown (34% start, 97% reach) ended at 53%, between 2M (65%) and the other three (42–48%). So the one clean 2M win only partly carried over to its closest twin.

## 4. 12M: does the model with the least reach fall behind, and where?

On LiftTray, 12M (34% reach) gained 3 points from RL and ended 22–24 points below 2M and 6M. Before any 12M result on the other tasks I wrote three predictions. If reach limits RL below some level:
4. 12M ends below the better of 2M and 6M on most of the 6 tasks run then (all but BookShelf).
5. The shortfall is larger on the four tasks where 12M keeps ≤ 27% reach (RotateValve, PackBox, PickBook, StackTwoBlocks) than on LiftPot and CubeHandover (42–49%).
6. 12M's RL gain over its own BC start is ≤ 10 points on those four tasks.

| Task (by 12M's reach) | 12M reach | 12M: BC → after RL | best of 2M / 6M after RL | 12M − best (p) | 12M − 6M |
|---|---|---|---|---|---|
| RotateValve | 17 | 61 → 64 (+3) | 68 (6M) | −4 (0.74) | −4 |
| PackBox | 24 | 45 → 42 (−3) | 65 (2M) | **−23 (0.007)** | 0 |
| PickBook | 26 | 51 → 56 (+6) | 74 (2M) | **−18 (0.03)** | −5 |
| BookShelf (not in the predictions) | 26 | 28 → 48 (+19) | 46 (2M) | +1 (1.0) | +11 |
| StackTwoBlocks | 27 | 35 → 41 (+6) | 34 (6M) | +7 (0.41) | +7 |
| LiftTray (earlier) | 34 | 61 → 64 (+3) | 88 (2M) | **−24 (0.001)** | **−22** |
| CubeHandover | 42 | 51 → 68 (+17) | 61 (2M) | +6 (0.51) | +7 |
| LiftPot | 49 | 49 → 50 (+1) | 71 (2M) | **−21 (0.009)** | **−20** |

All values are %; p is Fisher's exact test on 80 vs 80 tries.

- **Prediction 4 held.** 12M ended below the better of 2M and 6M on 4 of the 6 tasks, 3 of them beyond noise, and above it on none beyond noise.
- **Prediction 5 failed.** On the four low-reach tasks the shortfall averages −9 points (−4, −23, −18, +7); on LiftPot and CubeHandover −7.5 (−21, +6). Over all 8 tasks, Spearman ρ between 12M's reach and its shortfall is +0.02.
- **Prediction 6 held, but it is not about low reach.** The gain was −3 to +6 on the four low-reach tasks. It was also +1 on LiftPot, where 12M keeps the most reach (49%), and +3 on LiftTray. CubeHandover (+17) and BookShelf (+19) gained more. Over 8 tasks, ρ between 12M's reach and its gain is +0.12 (p = 0.78).
- **The competing view (12M ≥ 6M, most on StackTwoBlocks) is mixed.** 12M was 7–11 points above 6M on StackTwoBlocks, CubeHandover and BookShelf (within noise), level on PackBox, RotateValve and PickBook, and 20–22 points below on LiftPot and LiftTray.

**Reading.** RL moves 12M little on most tasks, whatever its reach on that task. That fits "reach matters below a threshold" (every 12M task is at or below 49%). It fits 12M's other differences just as well: the best BC start, so the least room to gain, and the most concentrated noise (E1.1).

## 5. The two in-between models: same reach, different start

The 2.4M cooldown has nearly 2M's reach but a better BC start. The finished 6M run has 6M's reach and a similar start. These are the pairs where one of the two explanations is held fixed.

**2.4M cooldown vs 2M** (reach 87 vs 97 on average, BC start 37 vs 21):

| Task | reach: 2M / cool | BC: 2M / cool | after RL: 2M / cool | cool − 2M (p) |
|---|---|---|---|---|
| StackTwoBlocks | 94 / 72 | 3 / 24 | 6 / 8 | +1 (1.0) |
| BookShelf | 100 / 86 | 10 / 21 | 46 / 60 | +14 (0.11) |
| PickBook | 97 / 83 | 20 / 41 | 74 / 86 | +12 (0.07) |
| RotateValve | 94 / 81 | 28 / 55 | 54 / 70 | +16 (0.05) |
| LiftTray | 97 / 91 | 42 / 52 | 88 / 85 | −2 (0.82) |
| PackBox | 100 / 97 | 24 / 34 | 65 / 52 | −12 (0.15) |
| LiftPot | 97 / 93 | 28 / 39 | 71 / 49 | **−22 (0.006)** |
| CubeHandover | 96 / 92 | 15 / 31 | 61 / 61 | 0 (1.0) |

On average the cooldown ends +1 point above 2M (median +1; Wilcoxon over 8 tasks p = 0.84). Its better start bought nothing on average. It ended higher where the cooldown kept less reach (PickBook, RotateValve, BookShelf) and lower where it kept nearly all of it (LiftPot, PackBox). Across tasks that runs against the reach story: ρ = −0.64 (p = 0.09).

**Finished 6M vs 6M snapshot** (reach 57 vs 62, BC start 43 vs 45):

| Task | reach: 6M / fin | BC: 6M / fin | after RL: 6M / fin | fin − 6M (p) |
|---|---|---|---|---|
| StackTwoBlocks | 41 / 35 | 23 / 24 | 34 / 32 | −1 (1.0) |
| BookShelf | 49 / 48 | 30 / 34 | 36 / 64 | **+28 (0.001)** |
| PickBook | 53 / 46 | 52 / 46 | 61 / 78 | **+16 (0.04)** |
| RotateValve | 51 / 50 | 69 / 59 | 68 / 59 (fin stopped at 1,473) | −9 (0.33) |
| LiftTray | 67 / 60 | 66 / 61 | 86 / 76 | −10 (0.16) |
| PackBox | 76 / 70 | 24 / 34 | 42 / 48 | +5 (0.63) |
| LiftPot | 79 / 70 | 52 / 44 | 70 / 62 | −8 (0.40) |
| CubeHandover | 79 / 75 | 42 / 44 | 60 / 71 | +11 (0.18) |

On average the finished 6M run ends +4 points above the snapshot (Wilcoxon p = 0.55). On BookShelf and PickBook the pair starts within 6 points and has nearly the same reach, yet ends 28 and 16 points apart. That is the size of difference that reach and BC start leave unexplained. With one run per cell, it could be run-to-run RL variation or other differences between the two models. A repeat of BookShelf 6M would tell which.

## 6. All 40 runs together

Of the 8 tasks, 2M ends best on 3, the cooldown on 2, the finished 6M on 2, 12M on 1, and the 6M snapshot on none.

**A regression across the 40 runs.** This is exploratory, not pre-registered. Each task's mean is removed (task fixed effects), so it asks: within a task, do models with more reach, or a better start, end higher?
- Reach: +1.7 points per 10 points of reach (± 1.1, p = 0.12).
- BC start: +4.0 points per 10 points of BC (± 2.5, p = 0.12).
- Each predictor alone: r = +0.10, p ≈ 0.5.
- Reach and BC start are strongly anti-correlated within tasks (r = −0.77), so the model cannot split the effect between them well.
- Leaving out any one model changes little, except 12M. Without 12M, reach drops to +0.2 points per 10 points and BC start to +1.7.

At the interim update (33 runs) both were at p ≈ 0.05; the last 7 runs (5 of them BookShelf) pulled them back.

**RL beats simply using zero noise.** The BC model with fixed zero noise (the most likely action) scores 38% on average, about the same as with random noise (39%). RL ends at 58%, above zero noise in 34 of 40 runs. So RL's gain is not just "use the mode".

## 7. What this says about the 97 → 64 → 34 story

- **From 97% down to about 30% reach, reach does not set where RL ends, at least within 1,500 attempts.** The five models end within 7 points of each other on average, and within a task more reach does not mean a higher end.
- **What a model can already do sets how much RL adds, not where it ends.** Gains run from +37 (2M) to +6 (12M), the reverse order of the BC start.
- **The one place reach might matter is the lowest level.** 12M (17–49% reach) ends clearly below on 4 of 8 tasks, and the LiftTray shortfall (about −20 points) repeats on LiftPot, PickBook and PackBox. But within 12M the low-reach tasks are not the bad ones, and 12M also has the best start and the most concentrated noise. These runs cannot separate the three.
- **Single-task differences are large and mostly unexplained.** They reach 28 points between two models with the same reach and start. Any per-task claim here needs a repeat run first.
- **For the RL track:** within 1,500 attempts, the choice of BC model matters less for DSRL than expected. A 2M-sample model (the cheapest) or the 2.4M cooldown is as good a start as a 6M one. The 12M model is a worse start on half the tasks.

## 8. The fresh-simulator-slot artefact did not replicate

Each RL job runs 9 simulator slots, so the first 9 BC test episodes of round 0 are each the first episode their slot ever runs. In the first 17 runs those episodes succeeded far less often than the same scenes in the final round. I found this after the fact, and it did not hold up on the 23 runs since:

| episodes | first 17 runs | next 23 runs | all 40 runs |
|---|---|---|---|
| first in a fresh slot: round 0 vs same scenes, final round | 24.8% vs 39.2% (p = 0.008) | 34.8% vs 36.2% (p = 0.81) | 30.6% vs 37.5% (p = 0.04) |
| other round-0 episodes vs final round | 37.4% vs 40.4% (p = 0.27) | 37.3% vs 40.7% (p = 0.14) | 37.3% vs 40.6% (p = 0.06) |

p is McNemar's test on the discordant scenes. The likely reading is that the first 17 runs drew a low sample by chance. A small round-0 vs final-round gap of about 3 points remains for all episodes (p = 0.06), and its cause is unknown.

BC here still drops those 9 episodes per run, so every run's BC is computed the same way. It changes BC by +0.9 points on average (−4 to +5 per run) and does not affect "after RL". The BC benchmark runs (results/eval) no longer need checking for this.

## Caveats

- **One RL run per model and task.** RL varies from run to run, and we have no repeat. A single 40-scene test moves by ±15 points (LiftTray 6M went 88 → 78 → 95; BookShelf 2M 63 → 30). Section 5 shows pairs 28 points apart with the same reach and start.
- **The time limit cut 4 runs short:** StackTwoBlocks 2M at 1,268 attempts and cooldown at 1,312, RotateValve 2M at 1,303 and finished 6M at 1,473. Their "after RL" pools the 1,000 test with that final test. All BookShelf runs reached 1,500, in 5.2–6.6 h.
- **Discounting:** γ = 0.99 per decision discounts more on long tasks (0.61 over a 400-step episode vs 0.78 over 200). It is the same for every model on a task.
- **Reach is a property of 6 states per task**, the first move only (0.05 s), and of 53 generic moves, not the moves each task actually needs.
- **The regression in section 6 and the twin comparisons in section 5 were not pre-registered.**

## Method

- **Models.** The five BC models already RL-tested on LiftTray:
  - the 12M-sample run's snapshots at 2M and 6M samples;
  - its 2M checkpoint plus 0.4M samples with the learning rate cooled down ("2.4M cooldown");
  - the finished 6M run;
  - the finished 12M run.
- **RL.** DSRL v4 (vla/dsrl.py) with each task's own budget: 200 steps for LiftPot and LiftTray, 300 for PickBook, 400 for CubeHandover, PackBox, RotateValve and StackTwoBlocks, 800 for BookShelf. The other flags match LiftTray's runs.
  - The 400-step tasks take 34–47 decisions per attempt at about 3.5–4 decisions per second, so a 4.6 h job ends near 1,300–1,500 attempts.
  - LiftTray's runs had 3,000 attempts; they are read at the same tests (1,000 and 1,500).
- **Cost.** 35 new RL runs, $129.94 measured, plus $6.53 for the reach search on 32 more states.
  - 2M and 6M on 6 tasks: $41.69.
  - 12M on 6 tasks: $19.26.
  - The cooldown and finished 6M on 6 tasks: $40.34.
  - All 5 on BookShelf: $28.65.
- **Code.** Analysis in roadmap/vocab/tasks_rl.py. Per-run logs are in results/dsrl/dsrl4t_*.

## Files

- **Code:** `roadmap/vocab/tasks_rl.py` in this repo (tables and figures). The RL runs used `vla/dsrl.py` through
  `anyscale/jobs/dsrl.sh`; the reach numbers come from `roadmap/vocab/probe.py` on all 6 demo states per task.
- **Tables:** `roadmap/results/tasks_rl/`:
  - `tasks_rl.csv`: one row per task x model (reach, BC and RL success with counts, tests after 1,000 attempts and at
    the end, attempts done, and `rl_max*`: the run's best test within its budget, which the figures plot);
  - `tasks_rl_summary.json`: the across-task fits.
- **RL runs:** `results/dsrl/dsrl4t_<task>_<model>/` (config, eval rounds, every episode, learner log, job logs); the
  LiftTray runs are `results/dsrl/dsrl4_*`, and the PackBox 2M and 6M repeats to 3,000 attempts are
  `results/dsrl/dsrl4t_pack_{2M,6M}_3k/`.
