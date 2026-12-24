<!-- Exported from the lab notebook tab "Why RL differs by task" (2026-12-24). Figures are in fig/roadmap/tasks_why/; the code in ../../roadmap/tasks_why/, the tables in ../../roadmap/results/tasks_why/, the RL runs in ../dsrl/dsrl4t_*/ and ../dsrl/dsrl4_*/. -->

# Why does RL reach different heights on different tasks? What the 40 runs say (2026-12-20)

**The questions:**
1. Why is LiftTray so much higher than the other tasks?
2. Why do PackBox, LiftPot, LiftTray and PickBook fall with more BC training, RotateValve, CubeHandover and BookShelf stay flat, and StackTwoBlocks alone rise?
   - 2a. Can a metric taken from the task and its data predict which way a task goes?
3. From the trained BC models plus a task metric, can we predict each model's RL ceiling on each task?

You asked me to think blue sky, towards a paper.

**What I did.** I re-analysed the 40 DSRL runs (8 tasks × 5 BC models) in four parallel, CPU-only passes:
- per-scene coverage and pass@k;
- where in the task each run fails;
- 52 task, demo and model metrics against the trends;
- a literature review of about 60 papers.

I also built a small analytic toy of "RL that steers a frozen generator's noise" and checked how reliable the per-run results are. Nothing was submitted to the cloud for this. The PackBox 2M/6M runs to 3,000 attempts finished afterwards; the update below gives their result.

## 20 Dec, evening: are we beating a dead horse? Partly. What is real, what is noise, and what to do next

**The question:** are these trends just random, and should we just try a bigger model?

**Short answer.**
- The trends are not random, but they are mostly about how fast RL learns.
- The one lesson worth having is already in hand: with this RL, the result is set by the frozen BC model and the number of RL attempts, not by how long BC trained.
- I would close the "predict each task's trend" line and move on. The data points less to a bigger model than to two other levers: more RL attempts, and RL that changes the weights.

![Left: what the spread between BC models after RL is made of, per task. Right: what doubling RL attempts did](fig/roadmap/tasks_why/fig_deadhorse.png)

**What is real.**
- **The models differ by more than test noise.** At the same budget of 1,000–1,500 attempts, the 5 BC models end further apart than test noise allows: SD 10.6 points within a task, against 5.2 from the 40-try tests (all 8 tasks together, p < 10⁻¹⁴). Of that spread:
  - 49% is a smooth trend with BC training;
  - 24% is test noise;
  - 27% is model-to-model zigzag that no trend explains (most of LiftPot's and BookShelf's).
- **Run-to-run luck looks small, on very little evidence.** The only two repeats so far, PackBox 2M and 6M, agree within test noise at the same budget: 7.5 and 6 points apart, where the tests alone give about ±8. Two pairs cannot rule out larger run-to-run noise, but nothing so far shows it.
- **Most of the trend is speed.** All 7 runs taken to 3,000 attempts improved, by 10 points on average (4 to 16). With the doubled budget:
  - the first four models end level on LiftTray (92–94%);
  - PackBox 2M and 6M end within noise of each other (68% against 60%).
- **12M is the exception, and the one firm case of "more BC training hurts RL".**
  - On LiftTray it ends at 76% against 92–94%, even at 3,000 attempts.
  - It is the lowest of the 5 models on 4 of 8 tasks, and 7 points below the other four on average. On its own, that average is not significant over 8 tasks (p = 0.14).
  - At 12M samples BC had made 31 passes over the demos.
- **StackTwoBlocks' rise is real but simple:** RL cannot improve a policy that almost never succeeds.

**The lesson worth keeping.** RL that only steers the noise of a frozen BC model ends at about what BC gets in 2 tries.
- More BC training doubled BC success, from 21% (2M) to 48% (12M). It did not raise the result after RL, which went from 66% to 59%.
- So the end level comes from the frozen model plus how long RL runs. How far BC was trained matters only once it is overtrained.
- This matches Sun et al. 2026 and PostBC. It is a solid result for us, but not a new one.

**What is not worth chasing.**
- Which of 2M, 2.4M, 6M and the finished 6M run is best on a given task.
- A task metric that predicts the direction of the trend.
- Per-checkpoint RL ceilings.

With 8 tasks and one run per cell, each of these needs replicate runs and more tasks (well over $100), and none of the answers would change what we do next. On this evidence, the paper is a dead horse.

**A bigger model?** Moving on is right, but size is the least tested lever in this project.
- **Size has never been varied here.** The lever study's scale item, ~25M and ~200M action experts at 1M samples (~$12), was never run. It is the cheapest way to see whether size moves BC at all on 5.7 h of demos.
- **A BC gain need not survive RL.** More BC training raised BC by 27 points and the after-RL result by 0, so a bigger model has to be judged after RL, not by its BC score.
- **The data does support two other levers:**
  - **RL attempts:** +10 points per doubling. Giving 2M, 6M and 12M 3,000 attempts on every task costs about $120.
  - **RL that updates the weights instead of only the noise.** This is the 1st-place solution's advantage-conditioned recipe, already the notebook's next RL candidate. DSRL is capped at roughly the frozen model's best of a few tries; a method that changes the weights is not.

*Numbers: `roadmap/tasks_why/deadhorse/` (signal_noise.py, budget.py, fig_deadhorse.py); tables in `roadmap/results/tasks_why/deadhorse/`.*

## Update 20 Dec, 14:45 UTC: at twice the RL budget, PackBox's 6M catches up with 2M

The PackBox 2M and 6M runs to 3,000 attempts finished (details in the report "Reach vs RL per task", [roadmap-tasks-rl.md](roadmap-tasks-rl.md)).

- **6M is slower, not capped.** Over 2,000–3,000 attempts, 2M scores 68% and 6M 60% (p = 0.23); their best tests are 75% and 70%. At 1,500 attempts 6M had been 35 points behind.
- **The same thing happened on LiftTray:** given 3,000 attempts, the first four models end within 5 points of each other. Only 12M stays lower (80% against 92.5–97.5%).
- **So "falling with BC training" is at least partly "slower with BC training".** At the shared budget the PackBox fall holds even with both runs counted (61, 52, 46, 48, 42%, p = 0.002). In the toy, a slower climb would come from a smaller steerable margin: RL has to find a narrower set of good noises.
- **The first measure of run-to-run variance.** The same model and settings run twice ended 20 points apart for 2M (80% and 60% at 1,500 attempts) and 17.5 points apart for 6M (45% and 62.5%). That is about the size of the differences sections 1–5 try to explain.
- The analyses below were run before these results; they use the original PackBox runs at 1,500 attempts.

## Answer in short

- **Q1, LiftTray: plain reasons, not a mystery about RL.**
  - Its bar is low. Success needs both hands on the tray and about **2.3 cm of real lift**, checked at every step. Dropping the tray does not end the episode. The code's "5 cm" is measured from the tray's centre, which starts 2.7 cm up. Our earlier notes said 5 cm.
  - BC already gets closest. It starts at 56% in the RL harness, the highest of the 8 tasks, and 47% of its failures miss only the last stage.
  - It also had twice the RL budget (3,000 attempts). At 1,500 it stood at 85%, and its gain over BC at that budget ranks 4th of 8.
  - Across tasks, RL's level tracks how far BC already gets: ρ = +0.91 with BC's stage progress. Which task it is explains **72%** of the variance in RL's best across the 40 runs.
- **Q2, the trends: real for 4 tasks, and RL sharpens rather than discovers.**
  - Only four trends are beyond test noise: falling on LiftTray, PickBook and PackBox (trend p ≤ 0.004), rising on StackTwoBlocks. LiftPot and BookShelf differ between models without a trend. CubeHandover and RotateValve are flat. With one run per cell, the three-group picture is partly noise.
  - **RL here sharpens; it does not discover.** RL's best is worth a median of **2 BC tries**. Only 2.4% of its successes come on scenes that no BC try of any model ever solved.
  - **BC training buys coverage, but RL captures less of it.** BC's fitted best-of-10 rises from 73% (2M) to 89–94% for the later models. RL's best minus that best-of-10 goes from **−7 points for 2M to −21 to −32** for every later model, in 7 of 8 tasks.
  - **The loss sits at the last physical step.** In 3 of the 4 falling tasks, the later models lose after RL at the step BC training did not improve: the tray lift, the second flap, the book off the counter. BC training improved the early steps (grasp, hand-over).
  - **StackTwoBlocks rises because BC rises.** After RL it is about equal to BC for every model. 2M has almost no reward signal: 5 successes in 100 warm-up attempts. The cooldown had signal (27 in 100), yet RL made it worse.
- **Q2a, a metric from task + data: not with 8 tasks.**
  - Of 52 task and data metrics, 3 reach |ρ| ≥ 0.7 with the trend, and chance alone gives 3.1.
  - The best candidate is "demo move variety" (ρ = −0.81). The two tasks where one hand is often idle, RotateValve and StackTwoBlocks, do not fall.
  - Settling this takes interventions or more tasks, not more correlations.
- **Q3, predicting each model's ceiling within a task: not with anything we have measured yet.**
  - BC success, BC best-of-10, zero-noise success and reach all rank the 5 models within a task at ρ between −0.08 and +0.18.
  - The target itself is noisy. Two tests of the same run, 500 attempts apart, rank the models alike at only ρ = 0.6. The model-by-task part of RL's best is 25% of its variance (SD 11 points), and test noise is about 40% of that.
- **The toy's account: a steerable margin.**
  - The toy says RL's ceiling is set by a **steerable margin**: (task tolerance + the spread the actor can reach inside its noise box) ÷ the model's held-out error.
  - BC training shrinks the error (helps) and shrinks the spread (hurts), and which wins sets the sign of the trend. This is bias against variance, with the variance as RL's steering handle.
  - The toy reproduces the capture gap: the best noise anywhere keeps succeeding while the best noise *inside the box* fails. In the data, the actor sat exactly at the RMS 0.5 bound in all 40 runs.

![BC training buys coverage, but RL that steers the noise captures less of it](fig/roadmap/tasks_why/fig_capture.png)

## 1. What we are explaining, and how much of it is real

RL's best result per task and model, from the earlier report "Reach vs RL per task" ([roadmap-tasks-rl.md](roadmap-tasks-rl.md)) (best 40-try test in the run). The trend test uses each run's pooled after-RL tries (80 per cell). It is a Cochran–Armitage test on log BC samples, and it counts test noise only. Run-to-run RL variance is not measured.

| Task | after RL, pooled (2M / 2.4M cool / 6M / 6M fin / 12M) | any difference (χ² p) | trend with BC training (p) | verdict |
|---|---|---|---|---|
| StackTwoBlocks | 6 / 8 / 34 / 32 / 41 | < 0.0001 | rising, < 0.0001 | **rising** |
| LiftTray | 88 / 85 / 86 / 76 / 64 | 0.0006 | falling, 0.0002 | **falling** (the finished 6M and 12M) |
| PickBook | 74 / 86 / 61 / 78 / 56 | 0.0001 | falling, 0.0003 | **falling**, zigzag |
| PackBox | 65 / 52 / 42 / 48 / 42 | 0.024 | falling, 0.004 | **falling** (2M stands out) |
| LiftPot | 71 / 49 / 70 / 62 / 50 | 0.004 | 0.30 | differs, no trend |
| BookShelf | 46 / 60 / 36 / 64 / 48 | 0.003 | 0.48 | differs, no trend |
| CubeHandover | 61 / 61 / 60 / 71 / 68 | 0.50 | 0.29 | flat |
| RotateValve | 54 / 70 / 68 / 59 / 64 | 0.20 | 0.62 | flat |

- **Task explains most of the variance.** Across the 40 runs, RL's best splits into task 72%, model 3% (mostly 12M's dip) and task × model 25% (SD 11 points).
- **Within a task, the ranking barely repeats.** Two tests of the same run 500 attempts apart rank the 5 models alike at a mean within-task ρ of only 0.6.
- So a metric that predicts the within-task ordering cannot show more than about ρ ≈ 0.6–0.75 against single runs. LiftPot's and BookShelf's zigzags may well be run-to-run variance: BookShelf's 6M snapshot and finished 6M run ended 28 points apart with the same reach and start.

## 2. Q1: why LiftTray is highest

- **The bar is low** (task code, `lift_tray.py`). Both grippers must hold the tray and the tray must be off the table. The lift is measured as `body z − (rest z − 2.694 cm) ≥ 5 cm`, which is **about 2.3 cm of real lift**. It is checked every step, so the episode ends the moment that holds, and a drop does not end it. LiftPot needs 10 cm with the pot within 20° of level; PickBook about 5 cm.
- **BC already gets closest.** It starts at 56% in the RL harness, the highest of the 8 tasks; the next are RotateValve at 54% and LiftPot and PickBook at 42–43%.
  - 47% of LiftTray's BC failures miss only the last stage: both hands on, tray clear of the table, not lifted far enough. PickBook is next at 42%; the other tasks are at 0–25%.
  - The demos fail the same way: 53 of the 54 failing LiftTray demos miss only the lift height.
- **It ran longer.** LiftTray had 3,000 attempts and 6 tests; every other task had at most 1,500 and 3. Within 1,500 attempts it reached 85%, and its gain over BC (+29) ranks 4th of 8. **So RL is not faster on LiftTray; it starts nearer the finish and ran longer.**
- **What does not explain it:** the horizon (25 decisions, the same as LiftPot, which ends at 64.5%), the number of sub-goals, the object's position spread or yaw range, and data volume.
- **The pattern across tasks:** RL's level follows BC's stage progress (ρ = +0.91 over 8 tasks). Among demo-only metrics, the demos' own stage progress follows it at ρ = +0.73. The two tasks whose demos skip reward stages, StackTwoBlocks and PackBox, are the two lowest.

## 3. Q2: why the trends go the way they do

**Hypothesis 1: RL finds solutions BC never produces.** This one fails. RL mostly makes reliable what BC already does sometimes.
- Per scene, with 2 BC tries each, RL solves 51% of 0-of-2 scenes, 69% of 1-of-2 and 85% of 2-of-2.
- The 0-of-2 label is mostly luck. BC's own next 10 tries would solve an estimated 74% of those scenes, and on LiftTray (b1, 10 BC tries) they solved 24 of 33.
- Pooling all 15 BC tries per scene over the 5 models, 23 of 320 scenes were never solved: StackTwoBlocks 8, PackBox 4, CubeHandover 3, LiftTray 0.
- RL solved 18 of those 23 scenes, but only on 15% of its tries. They are 2.4% of RL's best-test successes, the only residue that looks like discovery.
- RL's best sits below BC's fitted best-of-10 in **34 of 40 runs**. This is the robot version of the LLM result that RL with verifiable rewards stays inside what the base model can sample.

![BC pass@k per model and task (fitted), with RL's best at the right](fig/roadmap/tasks_why/fig_passk.png)

**Hypothesis 2: more BC training shrinks coverage, and RL falls with it.** This fails too. Coverage does not fall.
- BC's best-of-10 is 73% at 2M and 89–94% for every later model (figure at the top).
- What falls is **capture**: RL's best minus BC's best-of-10 is −7 points for 2M and −21 to −32 for the later models, in 7 of 8 tasks (p = 0.02).
- The ordering of BC pass@k across models does not match the ordering of RL's best within a task, at any k from 1 to 100 (mean ρ −0.08 to +0.19).
- So the success is in the later models' distribution, and the RL controller cannot reach it reliably.

**Hypothesis 3: the later models lose at the step BC training did not improve.** In 3 of 4 falling tasks this holds.

The figure gives each stage's pass rate given the one before, for BC (hollow) and after RL (filled), per model:
- **LiftTray:** BC training raises "both hands on" (76 → 91%). After RL, the lift is the bottleneck, and it drops from 97% (2M, 2.4M) to 89% (6M fin, 12M); 12M is at 84% (p < 0.001).
- **PackBox:** after RL, "both flaps shut together" drops from 90% to 72% (p = 0.001). That is 84% of the loss, at a stage BC barely moves (56–69%).
- **PickBook:** BC training raises the grasp (45 → 76%). After RL, holding the book off the counter drops from 99% to 88% (p = 0.001).
- **LiftPot:** same direction (second hand 88 → 69%, lift 95 → 85%), but not significant.
- **Flat tasks:** RL brings every model to the same rate at the hard stage. For example, CubeHandover's hand-over is at 72–77% after RL for every model, against 28–69% under BC.

![Per-stage pass rates, BC vs after RL, per model](fig/roadmap/tasks_why/fig_B_stage_rates.png)

**StackTwoBlocks, the rising task.** After RL it is about equal to BC for every model (pooled tests after 1,000+ attempts), so the rise with BC training is BC's own rise.
- **2M lacks a reward signal.** It had 8 stacks and 5 successes in 100 warm-up attempts. It is the only one of the 40 runs under 10% warm-up success.
- **The 2.4M cooldown had signal but RL made it worse.** Its warm-up had 27 successes in 100, yet its test went from 24% to 8%. That is an RL failure, not a coverage limit. BookShelf 2M (14 successes) and CubeHandover 2M (20) both gained about 50 points.
- Apart from StackTwoBlocks 2M, reward signal is not the problem anywhere: the share of BC's failures RL fixed does not track warm-up success (ρ = +0.02).

## 4. Q2a: can task or demo properties predict the direction?

Not reliably with 8 tasks. The table below has 52 metrics from the task code, the demo data and the BC models; tasks are ordered by the slope of RL's best per doubling of BC samples.
- **The count is what chance gives.** 3 metrics reach |ρ| ≥ 0.7 with the slope; with the slope shuffled across tasks, 3.1 do on average.
- **Best candidate:** "demo move variety at 0.4 s", ρ = −0.81 (exact p = 0.022). It stays between −0.86 and −0.71 when any one task is left out, but it does not split the groups cleanly. "Both arms moving" points the same way. RotateValve and StackTwoBlocks, where one hand is often idle, are the tasks that do not fall.
- **No relation to the trend:** task code (sub-goals, horizon, tolerances, objects), demo counts, replay failures, BC learning speed, reach loss and the I1 mode count.

![Task, demo and model metrics against the trend](fig/roadmap/tasks_why/fig_task_metrics.png)

## 5. Q3: predicting each model's ceiling

Nothing measured so far ranks the 5 models within a task. The table gives the mean within-task Spearman ρ with RL's best, over 8 tasks:

| Candidate (measured before RL) | ρ |
|---|---|
| reach within RMS 0.5 (E1.2) | +0.18 |
| BC best-of-10 (fitted) | +0.06 |
| BC one try | +0.05 |
| zero-noise success | +0.03 |
| *(ceiling set by test noise alone, same-run retest)* | *+0.6* |

Two lessons:
- Every candidate above measures what the generator does with **unconstrained** noise, or **one first move**. None measures what it can be steered to do **inside the box, over a whole episode**.
- The target needs replicate RL runs before a within-task ρ of 0.5 can even be distinguished from luck.

## 6. Theory: the steerable margin (a toy)

**The supervised-learning bridge.** Think of the BC model as a conditional generator with a bias (its mean action is off from the right one) and a variance (its spread over noise). DSRL cannot change the weights; it can only pick the noise inside a box. So RL can correct an error only up to the generator's remaining spread times the box size. BC training lowers the bias, which helps, and shrinks the spread, which removes RL's steering handle.

**The toy.** One decision, one action dimension, all in units of D: the scene-specific part of the right action that the demos show but a model cannot predict for a new scene (irreducible held-out error).
- The model's error on a scene is e ~ N(0, b² + D²), where b is the learnable bias.
- The generator outputs a = mean + s·z.
- Success needs |a − target| ≤ ε.
- **BC:** z ~ N(0, 1), so p_BC = 2Φ(ε / √(b² + D² + s²)) − 1. This always rises with training.
- **RL ceiling:** the best z in the box [−k, k], so p_ceil = 2Φ((ε + k·s) / √(b² + D²)) − 1.
- **Episode:** H critical decisions, so p^H.
- **Training schedule:** spread falls as samples^−0.6 (our measured 35 → 12 mm from 2M to 12M) and bias as samples^−0.5.
- **The sign of the ceiling's trend** is

  d ln(margin) / d ln(samples) = 0.5 · b²/(b² + D²) − 0.6 · k·s/(ε + k·s)

  The first term is the share of the error that is still learnable; the second is the share of the margin that comes from steerable spread.

What it explains:
- **Falling (PackBox-like):** the error is mostly irreducible scene-specific correction and the tolerance is moderate. Shrinking spread costs more than shrinking bias gains.
- **Rising (StackTwoBlocks-like):** the early model is strongly biased. The bias term wins, and the early model's ceiling is low however much spread it has.
- **High and flat (LiftTray-like):** the tolerance is large relative to the error, so the margin stays large for every model.
- **The capture gap of §3:** with the best noise *anywhere* (dotted lines), the ceiling stays near 100% while the in-box ceiling falls. Coverage holds, capture falls, exactly as measured.
- **A prediction for free:** a larger box (bigger k) pushes every task toward the flat regime. The DSRL paper used noise bounds of 1.0–2.5 and saw no BC-length effect on Robomimic Can; we use RMS 0.5 and see a strong one.

![Toy: falling, flat-high and rising ceilings from one mechanism](fig/roadmap/tasks_why/fig_toy_archetypes.png)

![Toy phase diagram: tolerance and learnable bias decide the sign](fig/roadmap/tasks_why/fig_toy_phase.png)

**Supporting evidence in the logs.** In all 40 runs the actor's noise sat at RMS 0.50, and the multiplier enforcing the bound stayed active (0.3–2.0, never at its 0.01 floor): the box binds everywhere. LiftTray's multiplier is the lowest of the 8 tasks (0.31–0.51), which fits a task whose margin is large. It does not rise with BC training on average, so on its own it is not the metric.

## Caveats

- **One RL run per cell.** Run-to-run variance is unmeasured; a single 40-try test has an SD of about 7 points, and the best of 3 tests reads 4–7 points high.
- **Eight tasks** cannot establish a task-level predictor; at that size the 52-metric screen is a hypothesis generator.
- **BC pass@k beyond about 10 tries is a model assumption.** On LiftTray, predicting best-of-10 from 2 tries was off by +2 to +7 points, and 3–10% of scenes form a hard core that 2 tries cannot reveal.
- **The toy is qualitative.** Its parameters were chosen to show the three regimes, not fitted to our runs. Its one-dimensional box stands in for a 420-dimensional noise with an RMS bound.
- **Warm-up scenes succeed about 8 points more often than the 40 test scenes;** conclusions hold on test scenes alone.
- **LiftTray's 3,000-attempt budget inflates its level** against the other tasks. On PackBox, 6M's gap to 2M closed at 3,000 attempts (update at the top).

## Files

- **Code:** `roadmap/tasks_why/` in this repo, one folder per analysis. The scripts read the RL runs, the per-task
  table and (C) the demo caches from `~/data/learnrl/`, and write their tables and figures to
  `~/data/learnrl/reports/roadmap/tasks_why/<folder>/`:
  - `A/`: per-scene coverage, BC pass@k against RL's best (`coverage.py`, `posthoc.py`, `figures.py`);
  - `B/`: where along each task's stages the attempts stop, under BC and after RL (`stages.py`, `figures.py`);
  - `C/`: the 52 task, demo and model metrics against the trends (`build_task_metrics.py`);
  - `deadhorse/`: signal against noise, and what doubling the RL attempts did (`signal_noise.py`, `budget.py`,
    `fig_deadhorse.py`);
  - `synth/`: the trend tests, test-retest reliability (printed only), the noise-budget multiplier and the headline
    figure (`trend_tests.py`, `reliability.py`, `budget_pressure.py`, `fig_capture.py`);
  - `toy/`: the steerable-margin toy (`toy.py`);
  - `export.py`: this export.
- **Tables:** `roadmap/results/tasks_why/<folder>/`: each analysis's CSV and JSON tables and its notes (`RESULTS.md`;
  `C/run_log.txt` is the metric screen's printout).
- **RL runs analysed:** the 40 runs of the report "Reach vs RL per task" ([roadmap-tasks-rl.md](roadmap-tasks-rl.md),
  table `roadmap/results/tasks_rl/tasks_rl.csv`): `results/dsrl/dsrl4t_<task>_<model>/` for 7 tasks and
  `results/dsrl/dsrl4_*/` for LiftTray. The PackBox 2M and 6M repeats to 3,000 attempts are
  `results/dsrl/dsrl4t_pack_{2M,6M}_3k/`.
