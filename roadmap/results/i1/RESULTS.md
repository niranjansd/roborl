# I1 probe kit, first pass: mode count, coverage at RMS ≤ 0.5, and the spread baseline (2026-12-13)

Scope: the "What I'd do first" items only:
- the chunk-level mode count;
- demo-anchored coverage at the noise budget DSRL can reach (RMS ≤ 0.5), plus a sanity check on the model's own outputs;
- sample spread as the baseline, and the test of whether the first two add anything beyond it.

The 27-bin entropy, flow inversion (#19), the #8 figure and the RMS-1 and unconstrained coverage arms were dropped by the scope change. None of them was started.

## Results in short

- **Neither new metric adds anything beyond spread in ranking BC success.** On the 16 checkpoints with a 1.5 s chunk:
  - spread ranks success at ρ = −0.95;
  - the mode count at ρ = −0.76, with a partial correlation beyond spread of −0.00 (p = 1.0);
  - coverage at RMS 0.5 at ρ = −0.11, partial +0.05 (p = 0.87).
  - At n = 16, only a partial |ρ| ≥ 0.51 would be detectable at p < 0.05.
- **Training mostly removes jitter, not distinct behaviours.** Along the 12M run, spread falls 3× (34.6 → 11.6 mm). Modes per frame fall only from 1.50 to 1.19, and the share of frames with two or more modes from 31% to 15%.
- **Coverage at RMS 0.5 is flat overall (50–67% of demo segments), but held-out and training frames diverge.** Along the 12M run:
  - held-out demos reachable: 50% → 56% (6M) → 25% (12M);
  - training demos: 75% → 88% → 100%.
  - From 6M to 12M, 5 held-out frames were lost and none gained (McNemar p = 0.06; 16 held-out frames, so this is suggestive only).
  - The 6M run shows the same shape on a smaller scale: held-out 50% → 38%, training 75% → 88%.
  - This is the E1 pattern (held-out loss up, training loss down) restated as reachability inside DSRL's budget.
- **For E2's three snapshots (2M / 6M / 12M):**
  - held-out coverage is 50 / 56 / 25%, the same ordering as their RL endpoints (92.5 / 92.5 / 74%);
  - spread (35 / 21 / 12 mm) and modes (1.50 / 1.29 / 1.19) fall monotonically, so neither can produce a 2M = 6M tie.
  - Three points and 16 frames: a hypothesis for Stage B, not a finding.
- **The sanity check passes.** The model's own chunks from RMS-0.4 noises were reached on 8 of 8 frames for each of the three generators tested (2M, 12M, E(a) 1M), so the search itself works. Demo segments that stay unreached end 6–10 mm away (median best error), against the 5 mm tolerance. Covered frames needed a median RMS of 0.13–0.36, inside the 0.5 budget.

## Method

**What the probe is.** A generator-only test: no simulator and no RL. It runs each checkpoint's action expert on demo frames, using E1's cached prefix (the vision-language model is frozen, so its keys and values over the images and instruction are the same for every checkpoint). In supervised terms: we freeze the conditional generator p(chunk | observation) and ask two questions about its output distribution at demo states. (1) How many distinct behaviours does it propose? (2) Can a noise of the size DSRL can use make it produce the demonstrated behaviour?

**Generators.** 21:
- the 6 snapshots of the 12M-sample cosine run (2–12M);
- the 6 snapshots of the 6M-sample run E(b) (1–6M);
- the two cool-downs (2.4M, 4.8M), the 3M pilot (bc1) and the 1M run E(a);
- the five E5 chunk-length models (1 s, 0.5 s, 0.25 s, 0.1 s, one action; 1M samples each).

**Frames.** A fixed, seeded (20261213), task-stratified subset of E1's 4,096 demo frames: 3 held-out + 3 training frames per task, 48 in all (`frames_modes.npy`). Coverage uses 24 of them: the first 2 held-out and the first training frame of each task.

**Executed segment.** The first k = min(8, H) steps of a chunk: 0.4 s at H = 30, the part one RL decision commits. Positions are cumulative from the chunk start and un-normalised with each checkpoint's act_mean/act_std, in mm. Rotations are in degrees.

**(1) Chunk-level mode count.** For each frame, 32 seeded samples are drawn. The noise is the same for every generator of the same H (common random numbers). Each sample's executed segment becomes a path: both arms' positions over k steps. The paths are reduced with PCA to 3 dimensions, in mm and not whitened. Gaussian mixtures with 1–4 full-covariance components are fitted, and BIC picks the number. Modes are the components holding at least 5% of the samples.
- **Why a mixture and BIC, not a distance threshold:** a broad single cloud counts as one mode however wide it is. So the count measures distinct behaviours, not jitter, which is what spread measures.
- **Synthetic check:**
  - a single cloud with SD 30 mm gives 1 mode;
  - SD 5 mm gives 1;
  - two clouds 80 mm apart give 2;
  - three give 3.
- **Cross-check:** average-linkage clustering with a 20 mm cut, the RMS distance between paths. It counts a wide single cloud as about 10 "modes", which is exactly why it is not the headline.

**(2) Sample spread (the baseline).** E1's definition: the mean pairwise distance between the samples' hand positions at step 8 (step H if H < 8), in mm, averaged over the two arms, on held-out frames.
- The ranking test uses E1's own values (1,024 held-out frames, K = 4 samples).
- This run's 32-sample value is reported alongside as a cross-check.

**(3) Demo-anchored coverage at RMS ≤ 0.5.**
- **The question:** for each frame, is there a noise z with RMS(z) ≤ 0.5 that makes the generator reproduce the demo's executed segment? RMS 0.5 is the budget DSRL's actor reaches and binds at.
- **The search:** Adam on z, through the differentiable 10-step Euler sampler.
  - learning rate 0.05, 30 steps;
  - one start, at the zero noise;
  - after each step, z is projected back onto the RMS-0.5 ball.
- **The loss:** mean squared error in the normalised action space, over k steps × the 12 continuous dimensions. The grippers are thresholded, so they are left out.
- **Covered** means position error ≤ 5 mm and rotation error ≤ 3° at some step of the search. The position error is the end-effector distance averaged over the k steps and both arms.
- One start and 30 steps make this a **lower bound**. In a convergence test on 8 frames, most of the gain came in the first 20–30 steps.
- **Also reported:**
  - the zero noise's own error (how far the model's "typical" chunk is from the demo);
  - the best error reached;
  - coverage of the non-trivial frames (those the zero noise does not already cover).
- **Sanity check (`--self`):** targets are the model's own chunks from noises of RMS 0.4 (inside the ball), on one held-out frame per task. They must be reached about 100% of the time.

**Test.** Do (1) and (3) add anything beyond spread in ranking BC success?
- **BC success:** 320 scenes, from E1's `success_join.csv`, or E5's summary for the chunk-length models.
- **Statistic:** the partial Spearman correlation of success with the metric, controlling for spread (ranks, then the Pearson partial correlation; p from t with n − 3 degrees of freedom).
- **Main set:** the 16 checkpoints with H = 30.
- **Secondary set:** all 21.
- **Power:** at n = 16 only a partial |r| ≥ 0.51 reaches p < 0.05, and the 16 are far from independent (snapshots of two runs).

**Cost.** Local CPU, 2 workers × 4 threads, about 16 sampled chunks/s and 3 chunk-gradients/s in all.

## Numbers

**The 16 checkpoints with a 1.5 s chunk, and the 5 chunk-length models.**
- Success: 320-scene BC success.
- Spread (E1): E1's value at 0.4 s, in mm. Spread (here): this run's held-out value.
- Coverage: the share of frames reached at RMS ≤ 0.5. All 24 frames, 16 held-out, 8 training.
- Zero-noise error: the median distance of the zero-noise chunk from the demo, in mm.

| Generator | Success | Spread (E1) | Spread (here) | Modes | ≥ 2 modes | Coverage, all | Coverage, held-out | Coverage, training | Zero-noise error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12M run @ 2M | 21.9% | 34.9 | 34.6 | 1.50 | 31% | 58% | 50% | 75% | 16.6 |
| 12M run @ 4M | 41.2% | 28.4 | 27.1 | 1.27 | 19% | 58% | 50% | 75% | 14.6 |
| 12M run @ 6M | 41.2% | 22.6 | 20.8 | 1.29 | 19% | 67% | 56% | 88% | 13.3 |
| 12M run @ 8M | 52.5% | 17.2 | 15.8 | 1.17 | 17% | 62% | 50% | 88% | 12.4 |
| 12M run @ 10M | 50.3% | 14.0 | 12.7 | 1.12 | 10% | 50% | 31% | 88% | 12.8 |
| 12M run @ 12M | 53.4% | 13.0 | 11.6 | 1.19 | 15% | 50% | 25% | 100% | 11.5 |
| 6M run @ 1M | 14.1% | 39.3 | 38.1 | 1.44 | 27% | 58% | 50% | 75% | 18.5 |
| 6M run @ 2M | 25.3% | 33.1 | 32.8 | 1.40 | 31% | 54% | 50% | 62% | 16.9 |
| 6M run @ 3M | 33.8% | 31.5 | 29.0 | 1.31 | 23% | 62% | 50% | 88% | 15.4 |
| 6M run @ 4M | 42.8% | 26.1 | 23.6 | 1.50 | 27% | 67% | 56% | 88% | 14.3 |
| 6M run @ 5M | 46.9% | 23.2 | 20.7 | 1.19 | 17% | 58% | 44% | 88% | 13.0 |
| 6M run @ 6M | 44.7% | 21.9 | 19.7 | 1.23 | 21% | 54% | 38% | 88% | 12.5 |
| cool-down 2.4M | 35.3% | 32.1 | 30.5 | 1.38 | 29% | 67% | 56% | 88% | 15.5 |
| cool-down 4.8M | 39.1% | 23.9 | 21.9 | 1.31 | 19% | 67% | 56% | 88% | 13.7 |
| bc1 3M (finished) | 33.1% | 30.8 | 29.6 | 1.23 | 19% | 58% | 50% | 75% | 14.2 |
| E(a) 1M (finished) | 24.4% | 37.6 | 36.8 | 1.35 | 25% | 54% | 50% | 62% | 17.2 |
| E5 H = 20 (1M) | 18.1% | — | 37.6 | 1.58 | 38% | 58% | 56% | 62% | 15.0 |
| E5 H = 10 (1M) | 15.6% | — | 36.7 | 1.62 | 38% | 58% | 50% | 75% | 14.1 |
| E5 H = 5 (1M) | 12.8% | — | 28.0 | 1.58 | 44% | 54% | 44% | 75% | 11.1 |
| E5 H = 2 (1M) | 6.2% | — | 13.7 | 2.00 | 56% | 67% | 62% | 75% | 5.4 |
| E5 H = 1 (1M) | 6.2% | — | 7.5 | 1.90 | 58% | 83% | 88% | 75% | 3.4 |

**Ranking test** (`i1_beyond_spread.csv`): Spearman correlation with BC success, and the partial correlation controlling for spread.

| Metric | 16 checkpoints, 1.5 s chunk: ρ with success | Partial beyond E1 spread (p) | Partial beyond this run's spread (p) |
|---|---:|---:|---:|
| modes per frame | -0.76 | -0.00 (1.00) | +0.07 (0.79) |
| share of frames with ≥ 2 modes | -0.78 | +0.04 (0.88) | +0.11 (0.68) |
| cluster count, 20 mm cut (scale-dependent) | -0.88 | +0.24 (0.39) | +0.43 (0.11) |
| coverage at RMS 0.5, all frames | -0.11 | +0.05 (0.87) | +0.09 (0.74) |
| coverage, held-out frames | -0.39 | -0.07 (0.81) | +0.07 (0.79) |
| coverage, training frames | +0.79 | +0.21 (0.46) | +0.06 (0.84) |
| coverage, frames the zero noise misses | -0.28 | -0.04 (0.88) | -0.01 (0.98) |
| zero-noise chunk's error | -0.92 | +0.11 (0.71) | +0.22 (0.42) |
| *spread (the baseline)* | -0.95 | — | — |

- **Adding the 5 E5 chunk-length models (n = 21):**
  - spread's correlation drops to −0.45, and modes appear to add a lot (partial −0.86).
  - This is a time-scale artefact. The short models are measured on their 1–2-step segments, where spread is tiny (7–14 mm) and the shape is more often bimodal (56–58% of frames).
  - Do not use the n = 21 numbers.
- **Coverage for the short models (H = 2, 1)** is inflated for the same reason: their zero noise already covers about half the 1–2-step segments.

**Paired coverage tests** (`i1_paired_coverage.csv`): exact McNemar tests on the same frames.

| Pair | Frames | Coverage before → after | Lost | Gained | p |
|---|---|---|---:|---:|---:|
| 12M run, 2M → 6M | held-out (16) | 50% → 56% | 0 | 1 | 1.00 |
| 12M run, 6M → 12M | held-out (16) | 56% → 25% | 5 | 0 | 0.06 |
| 12M run, 2M → 12M | held-out (16) | 50% → 25% | 4 | 0 | 0.13 |
| 12M run, 2M → 12M | training (8) | 75% → 100% | 0 | 2 | 0.50 |
| 6M run, 1M → 6M | held-out (16) | 50% → 38% | 3 | 1 | 0.63 |
| E(a) 1M → 12M run's 12M | held-out (16) | 50% → 25% | 4 | 0 | 0.13 |

## Figures

![Training longer shrinks the spread 3x but distinct modes only from 1.50 to 1.19 per frame](/api/file?path=~/data/learnrl/reports/roadmap/i1/fig_i1_vs_training.png)

![Along the 12M run, held-out demos get harder to reach at RMS 0.5 while training demos get easier](/api/file?path=~/data/learnrl/reports/roadmap/i1/fig_i1_coverage.png)

![Mode count and coverage add no ranking signal beyond spread](/api/file?path=~/data/learnrl/reports/roadmap/i1/fig_i1_beyond_spread.png)

## Caveats

- **Small samples.** Modes use 48 frames × 32 samples. Coverage uses 24 frames, of which 16 are held out, so each held-out frame is 6.25 points. Mode counts zig-zag between neighbouring snapshots by ±0.2 (e.g. the 6M run at 4M), which is about the size of the whole trend.
- **Coverage is a lower bound.** One start, 30 Adam steps, and the 5 mm / 3° tolerance applied to the mean over the 0.4 s segment. More starts would raise every number; whether it changes the held-out vs training split is untested.
- **BC success is the wrong target for coverage.** Coverage is meant to predict what RL can reach, not BC success, so "adds nothing beyond spread for BC" was the expected null. The informative test is against RL outcomes, and we have only three (E2's 2M / 6M / 12M), plus the E5 chunk lengths, which are not comparable at a fixed segment length.
- **Not all frames are LiftTray.** Frames come from all 8 tasks (3 LiftTray frames in coverage), while every RL result so far is LiftTray.
- **Generators are correlated.** The 16 checkpoints are snapshots of two runs plus four others, so the effective n is below 16.
- **The mode definition is a choice.** A mixture + BIC on PCA-3 paths, with the 5% weight floor. With 32 samples, BIC is conservative: it needs well-separated groups to split.

## What to carry into Stage B

1. **Keep spread as the null model.** The mode count adds nothing beyond it at this scale. Keep it only as a descriptive number.
2. **Test held-out coverage at RMS ≤ 0.5 against RL outcomes, not BC success.**
   - It is cheap: about 4 minutes of local CPU per generator per 24 frames.
   - Next run: 64 held-out frames (half LiftTray), 3 starts, on 2M / 6M / 12M and the two cool-downs (about 1.5 h locally).
   - If held-out coverage at 2M ≈ 6M > 12M holds up with more frames, it is the first probe metric that reproduces E2's RL pattern where spread cannot. That is exactly the E4.3 claim to pre-register.
3. **Measure each E5 model at its own executed length** (k = 8, 10, 5, 2) before comparing chunk lengths. The fixed min(8, H) segment makes short chunks look covered and multimodal.
4. **Pre-registration (E4.3).** The null is "BC success + spread". The outcome is RL (attempts to 80%, final success), and the frames are held out.

## Files

- **Code:** `~/code/learnrl/roborl/roadmap/i1/`
  - `i1lib.py`: frames, prefix K/V, a differentiable sampler, loading of H ≠ 30 checkpoints;
  - `modes.py`;
  - `coverage.py`;
  - `analyze.py`, run with system `python3 -I`.
- **Data:** `~/data/learnrl/reports/roadmap/i1/`
  - `frames_modes.npy`: the 48 frame indices into E1's 4,096; coverage uses rows t·6, t·6+1 and t·6+3 per task;
  - `modes/*.json`, `coverage/*.json`, `coverage_self/*.json`: per generator and per frame;
  - `samples/*.npz`: the sampled 0.4 s hand paths;
  - `i1_metrics.csv`, `i1_beyond_spread.csv`, `i1_paired_coverage.csv`;
  - `logs/`.
- **Runtime:** local CPU, 2 workers × 4 threads, about 70 min wall in all.
  - Modes: about 250 s per 1.5 s-chunk generator.
  - Coverage: about 240 s per generator.
