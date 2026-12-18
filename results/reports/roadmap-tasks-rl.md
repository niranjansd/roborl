<!-- Exported from the lab notebook tab "Reach vs RL per task" (2026-12-18). Figures are in fig/roadmap/tasks_rl/; the code in ../../roadmap/vocab/tasks_rl.py, the tables in ../../roadmap/results/tasks_rl/, the RL runs in ../dsrl/dsrl4t_*/. -->

# Does losing reach hurt RL on other tasks? DSRL from the same BC models on 8 tasks (2026-12-18)

**The question:** "97% → 64% → 34% is telling a story. The confound is that 2M to 6M doesn't decrease much [after RL] … maybe this task is not using the full range. Why don't we test these same checkpoints on all the tasks and see if the story gets clearer."

**Background.** "Reach" is the share of the 53 possible first moves that a BC model can still produce when its input noise stays inside the box RL is allowed to use (RMS ≤ 0.5). DSRL, our RL method, does not change the BC model. It learns which noise to feed it. So a move the model cannot reach inside that box is a move RL cannot pick.

Reach shrinks with training. Along the 12M-sample run it is 97% → 64% → 34% at the 2M, 6M and 12M snapshots (E1.2, averaged over all tasks). Here "2M" means the snapshot after 2 million training samples, about 5 passes over the demos. On LiftTray, though, RL ended about equally well from 2M and 6M, and only 12M fell behind. Either the lost reach does not matter, or LiftTray does not need the lost moves. Running the same RL from the same models on the other tasks tells the two apart.

## Answer in short

- **Each task now has its own reach number.** 2M reaches 94–100% of the moves on every task. 6M lost 17–54 points depending on the task, and 12M keeps 17–49%.
- **How much reach a task lost from 2M to 6M did not predict how far 6M fell behind after RL.** I predicted, before seeing results, that 6M would fall behind 2M most where it lost the most reach. It did not.
  - **Big reach loss:** of the three tasks where 6M lost the most reach (43–54 points), 6M ended below 2M on one (PickBook, −13 points, within noise) and above it on two (RotateValve +14, StackTwoBlocks +28).
  - **Smaller reach loss:** on LiftTray, LiftPot and CubeHandover the two ended equal (within 2 points).
  - **PackBox is the exception:** 6M ended 23 points below 2M (43% vs 65%, p = 0.007), on a task where it lost a middling 24 points of reach. It is also the only task where both models started equal under BC (24%).
  - **Correlation:** across the 7 tasks, Spearman ρ between reach lost and RL success lost is −0.45 (p = 0.31), the opposite sign of the prediction.
- **Where 2M ended lower, it started too weak, not too narrow.** DSRL only reweights what the BC model already does, so it needs the model to succeed sometimes.
  - **StackTwoBlocks:** the 2M model succeeds 3% of the time under BC and usually finishes only the first of three stages. RL learned slowly: its tests stayed at 3–15%.
  - **RotateValve:** 2M was no better than BC after 500 attempts, then still climbing (45% → 63%) when the 4.6 h job limit stopped training at 1,303 attempts.
- **Where 2M and 6M started level (PackBox), 2M learned faster and ended higher.** That is one task and one run each, so it is a lead, not a result.
- **The one clear cost of lost reach is still 12M on LiftTray** (reach 34%, RL 64% vs 86–88% for 2M and 6M). If reach matters, it may matter only below some level. 12M on the other tasks (reach 17–49%) is the test, and it is not run yet.
- **A measurement artefact turned up on the way:** the first episode in a fresh simulator slot succeeds far less often. On the same scenes it scored 25% in that slot against 39% later (p = 0.008). It read the BC baseline 2.8 points low at round 0 (1.6 on the pooled before/after number), and it is removed here. Details are below.

![Reach per task (bars) and success before and after RL (dots)](fig/roadmap/tasks_rl/fig_tasks_rl.png)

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

LiftTray sits in the middle. So "LiftTray does not use the full range" is possible: on four tasks 6M lost 43–54 points, much more than LiftTray's 31.

## 2. The pre-registered test: does 6M fall behind 2M where it lost more reach?

**Setup.** Each task gets DSRL v4, exactly as on LiftTray (MC critic target, 10 critics, noise box RMS 0.5, 5 updates per step), with the task's own time limit (200–800 steps).
- **Length:** training runs up to 1,500 attempts or the job's 4.6 h limit, whichever comes first.
- **Tests:** every test uses the same 40 scenes per task, after 500 and 1,000 attempts and at the end.
- **"After RL":** the test after 1,000 attempts pooled with the next one (80 tries).
- **"BC":** the same model with random noise, tested before and after training (71 tries, after dropping the fresh-slot episodes).

The prediction, written before the results: 6M ends below 2M on StackTwoBlocks, PickBook and RotateValve, by more than on LiftPot and CubeHandover.

| Task | reach lost | BC: 2M / 6M | after RL: 2M / 6M | 6M − 2M after RL |
|---|---|---|---|---|
| StackTwoBlocks | −54 | 3 / 23 | 6 / 34 (2M stopped at 1,268) | **+28** |
| PickBook | −45 | 20 / 52 | 74 / 61 | **−13** |
| RotateValve | −43 | 28 / 69 | 54 / 68 (2M stopped at 1,303) | **+14** |
| LiftTray | −31 | 42 / 66 | 88 / 86 | −1 |
| PackBox | −24 | 24 / 24 | 65 / 43 | **−23** |
| LiftPot | −18 | 28 / 52 | 71 / 70 | −1 |
| CubeHandover | −17 | 15 / 42 | 61 / 60 | −1 |

All values are %. Two rates of 80 tries each differ by up to about ±15 points by chance (95%). Two tasks are beyond that:
- **StackTwoBlocks (+28, p < 0.001)** goes the wrong way for the reach story.
- **PackBox (−23, p = 0.007)** goes the right way, but it lost less reach than four other tasks. With 7 tasks tested, p = 0.007 is just at the Bonferroni line (0.05 / 7).

Across the 7 tasks, Spearman ρ between reach lost and RL success lost is −0.45 (p = 0.31). The prediction was ρ > 0. With the test after 1,000 attempts alone (40 tries) it is −0.29.

![Reach lost vs RL success lost, per task](fig/roadmap/tasks_rl/fig_tasks_pairs.png)

## 3. Why 2M lost where it did: it starts too low, and RL needs some successes

These are the learning curves. x = 0 is the BC model with random noise; then come the tests after 500 and 1,000 attempts and the last test.

![Per-task learning curves](fig/roadmap/tasks_rl/fig_tasks_curves.png)

- **Where the 2M model starts with some competence, it catches up fast.** On LiftPot, PickBook, CubeHandover and LiftTray it starts 24–32 points below 6M under BC and is level or ahead by 1,000 attempts.
  - A supervised analogy: a broader model is easier to fine-tune, if the fine-tuning signal reaches it.
- **Where it starts with almost none, there is no signal to learn from.** The reward is progress through the task's stages plus a bonus for success.
  - **StackTwoBlocks:** at 3% BC success, the 2M model's attempts usually end after the first of three stages. In the first 500 attempts, 12% of 2M's attempts got through two stages, against 55% of 6M's.
    - RL learned, but slowly: success in its own (exploring) training attempts went 9% → 13% → 22% across the three blocks of 500.
    - Its tests, which use the controller's single best noise, stayed at 15% → 3% → 10%.
    - 6M was at 48% success by its first test.
  - **RotateValve:** 2M was no better than BC (28%) at its first test after 500 attempts (15%), then climbed to 45% at 1,000 and 63% at 1,303, when the time limit cut it off.
- **Where both start equal, 2M pulls ahead.** On PackBox both models succeed 24% of the time under BC. 2M is ahead at every test: 48% vs 28% after 500 attempts, 50% vs 40% after 1,000, and 80% vs 45% at 1,500.
  - This is the one task where starting competence does not confound the comparison, and it favours the model with more reach.
  - But PackBox lost only 24 points of reach, less than four other tasks, so the per-task reach number does not explain why the gap is here and not there.
- **So the end level mixes two things:** how much the BC model can already do, and how much of the move space RL can still reach. 2M has the most reach and the least competence; 12M the reverse.

## 4. What this says about the 97 → 64 → 34 story

- **Down to about 40–50% reach, how much reach a task lost did not predict where RL ends**, at least within 1,500 attempts. 6M keeps 41–79% depending on the task. After RL it ended level with or above 2M on 5 of 7 tasks, below within noise on PickBook (−13), and clearly below only on PackBox (−23).
- **The cleanest comparison still leans toward reach.** On PackBox, where both models started equal, 2M ended 23 points higher. One task, one run per model; it needs a repeat before it counts.
- **The one clear loss is the model with the least reach.** 12M on LiftTray, at 34% reach, ended 22–24 points below 2M and 6M.
- **The story might hold only below a threshold, or only for 12M's other changes.** 12M also has the best BC success and the most concentrated noise (E1.1). RL from 12M on the other tasks separates these: reach there ranges from 17% (RotateValve) to 49% (LiftPot).
- **The intermediate models add less.** The 2.4M cooldown and the finished 6M run have reach close to 2M and 6M respectively, so they would mostly repeat the pairs above.

## 5. A measurement artefact: the first episode in a fresh simulator slot

Each RL job runs 9 simulator slots. The first 9 test episodes of round 0 are each the first episode their slot ever runs. Comparing the same scenes later:

| episodes | round 0 | same scenes, final round | p (McNemar, pooled over 17 runs) |
|---|---|---|---|
| first in a fresh slot (153) | 24.8% | 39.2% | 0.008 |
| all other round-0 episodes (527) | 37.4% | 40.4% | 0.27 |

The BC model itself cannot change during RL: its weights are frozen and its noise is plain N(0, 1). The first episodes don't crash; they run out of time with less progress (0.49 vs 0.56). The cause is likely in the simulator's first reset or first rendered frames, and it is not found yet.

Effect here: round-0 "BC" read 2.8 points low on average (1.6 points on the pooled before/after number). Dropping those 9 episodes per run removes the bias. RL tests never run first in a slot, so "after RL" is unaffected.

The same pattern may affect the BC benchmark runs (results/eval) if their workers reuse simulators the same way. That is not checked yet.

## Caveats

- **One RL run per model and task.** RL varies from run to run, and we have no repeat. A single test of 40 scenes moves by ±15 points: see LiftTray 6M going 88 → 78 → 95.
- **The time limit cut two runs short:** StackTwoBlocks 2M at 1,268 attempts and RotateValve 2M at 1,303. Both were the 2M runs, which take the longest episodes. Their "after RL" pools the 1,000 test with that final test.
- **Discounting:** γ = 0.99 per decision discounts more on long tasks (0.61 over a 400-step episode vs 0.78 over 200). It is the same for every model on a task.
- **Reach is a property of 6 states per task**, the first move only (0.05 s), and of 53 generic moves, not the moves each task actually needs.

## Method

- **Models.** The five BC models already RL-tested on LiftTray:
  - the 12M-sample run's snapshots at 2M and 6M samples;
  - its 2M checkpoint plus 0.4M samples with the learning rate cooled down ("2.4M cooldown");
  - the finished 6M run;
  - the finished 12M run.
- **RL.** DSRL v4 (vla/dsrl.py) with each task's own budget: 200 steps for LiftPot and LiftTray, 300 for PickBook, 400 for CubeHandover, PackBox, RotateValve and StackTwoBlocks, 800 for BookShelf. The other flags match LiftTray's runs.
  - The 400-step tasks take 34–47 decisions per attempt at about 3.5–4 decisions per second, so a 4.6 h job ends near 1,100–1,500 attempts.
  - LiftTray's runs had 3,000 attempts; they are read at the same tests (1,000 and 1,500).
- **Cost.** 12 new RL runs, $41.69 measured ($2.0–2.5 each for the 200–300-step tasks, $3.5–4.5 for the 400-step ones), plus $6.53 for the reach search on 32 more states.
- **Code.** Analysis in roadmap/vocab/tasks_rl.py. Per-run logs are in results/dsrl/dsrl4t_*.

## Files

- **Code:** `roadmap/vocab/tasks_rl.py` in this repo (tables and figures). The RL runs used `vla/dsrl.py` through
  `anyscale/jobs/dsrl.sh`; the reach numbers come from `roadmap/vocab/probe.py` on all 6 demo states per task.
- **Tables:** `roadmap/results/tasks_rl/`:
  - `tasks_rl.csv`: one row per task x model (reach, BC and RL success with counts, tests after 1,000 attempts and at
    the end, attempts done);
  - `tasks_rl_summary.json`: the across-task fits.
- **RL runs:** `results/dsrl/dsrl4t_<task>_<model>/` (config, eval rounds, every episode, learner log, job logs); the
  LiftTray runs are `results/dsrl/dsrl4_*`.
