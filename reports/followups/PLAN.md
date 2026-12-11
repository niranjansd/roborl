# Follow-up experiments E1, E2, E3, E5 on the nano VLA (plan, 2026-12-11)

Requested by the project owner on 2026-12-11 ("run these"). This file is the shared spec. Each experiment's own
notes and results go in `reports/followups/<e1|e2|e3|e5>/`; figures and bulky data go in
`~/data/learnrl/reports/followups/<e1|e2|e3|e5>/`.

Standing rules that apply to every step:
- All GPU work runs on Anyscale through `anyscale/submit.py`. The local GPU is only for tiny smoke tests (≤ 0.25 of VRAM).
  The local CPU is free to use (24 threads, 31 GB RAM): run local analysis with `CUDA_VISIBLE_DEVICES=`.
- Caps: $25 per job, $200 in total counting job ceilings (the ledger). $123.59 is already committed before this plan.
- Nothing company-specific goes into committed files: bucket, cloud and employer names live only in the gitignored `.env`
  (`ROBORL_S3`, `ROBORL_ANYSCALE_CLOUD`, `ROBORL_PRIVATE_WORDS`). In committed text write `$ROBORL_S3/...`.
- Every comparison of task success uses the usual 320 scenes (8 tasks × 40, `SEED_START=100000`), the default inference
  settings (noise temperature 1, 10 flow steps, gripper threshold 0.5, replan 8) unless the experiment varies one of
  them, so results pair scene by scene with the earlier lever study. Scoring noise on a paired change is about ±6.6 points.

## Checkpoints we already have (S3 `vla/runs/`)
- 12M run `nano_12M_cos`: checkpoints at 2, 4, 6, 8, 10, 12M samples (cosine 1e-4 → 2.5e-6 over 12M, so the
  intermediate ones sit at a learning rate that has not finished decaying). Held-out flow loss is lowest at 2.25M
  (0.304); the 2M checkpoint is at 0.306, so **the 2M checkpoint is the minimum-validation-loss checkpoint** for practical
  purposes. Final: 0.719 loss, 53.4% success.
- E(b) `nano_eb_6M_cos`: checkpoints at 1–6M (lowest loss 0.301 at 1.5M; 2M at 0.304). Final 44.7%.
- E(a) `nano_ea_1M_cos` (1M, 24.4%) and two retrains (21.6%, 19.4%): the noise band of the 1M recipe.
- LiftTray success of the finished runs: 1M ~32%, 3M 45%, 6M 52.5%, 12M 55% (40 scenes each).

## E1 · Behavioural-cloning loss vs task success
Question: why does the 12M model succeed more while its held-out flow-matching loss gets worse?
1. **Evals (Anyscale).** Score the 12M run's 2, 4, 6, 8, 10M checkpoints and E(b)'s 1, 2, 3, 4, 5M checkpoints on the
   320 scenes, default settings. Two jobs (`anyscale/jobs/eval_many.sh`), each running five evals back to back on one
   node to save start-up (ceiling ~4.5 h ≈ $4.6 each).
2. **Offline mechanism analysis (CPU).** For every checkpoint (both runs' intermediates and the finished runs), on a
   fixed subset of held-out frames and of training frames, with the same noise and noise-level draws for every
   checkpoint: flow loss by noise level t; train vs held-out loss; loss quantiles and per-demo losses (is the rise a
   tail?); the fully generated chunk: hand position error per executed step 1–8 and at 30, gripper accuracy, best-of-K
   error, spread across K noises (how firmly the model commits).
3. Plot success against training samples and against held-out loss (and against position error), within-run
   intermediates next to the finished-schedule runs.
What we learn: whether flow loss is a usable proxy for closed-loop success, or the two objectives genuinely part ways,
and which part of the loss carries the divergence.

## E2 · BC quality vs RL adaptability
Question: can more imitation training make the frozen flow a worse base for RL?
- Base checkpoints from one training run, the 12M run: **2M** (early; the held-out-loss minimum), **6M** (intermediate),
  **12M** (late; best BC). Freeze each and train DSRL on LiftTray, as before (same 40 test scenes, 3,000 training
  attempts or a 6.5 h cap, tested every 500 attempts, the random-noise base policy and zero noise scored in round 0).
- **DSRL v3**, because v1 failed by exploiting its own critic (critic ~125× too optimistic; success 52–60% → 0–32%):
  1. critic targets clipped to the achievable return range [0, 1 + success bonus];
  2. an ensemble of 10 critics: targets from the minimum of a random pair (REDQ), and the actor maximises the ensemble
     mean minus one standard deviation, so it is pushed away from noise where the critics disagree;
  3. a budget on how far the actor may move the noise: the deterministic noise b·tanh(μ) must keep a root-mean-square
     size ≤ 0.5 per coordinate, enforced by a learned Lagrange multiplier (as SAC's temperature). Lesson 8: the frozen
     generator tolerates noise shrunk toward zero but not structured noise of full size.
  4. 5 gradient steps per transition (the DSRL code's simulation setting) instead of 10, to pay for the ensemble.
  Everything else as v1 (whole-chunk 420-dim noise, bound 1.5, rewards, discount, SAC temperature, warm-up).
  The v1 settings stay the defaults of `vla/dsrl.py`; v3 is selected by flags, so v1 still reproduces.
- Compare: success in round 0 (BC alone), learning speed (success by round), final success, all paired seed by seed
  against each run's own base policy.
- Cost: 3 jobs × 6.5 h ceiling ≈ $19.8.
What we learn: whether the best standalone BC model is also the best foundation for RL. If v3 fails on all three, the
answer is "unresolved: DSRL itself does not work here", and E3 says why.

## E3 · The noise-to-action map
Question: is DSRL limited by exploration, or by what the frozen flow can express and how controllable it is?
- Local, CPU only (the policy in `.venv-vla`, the simulator in RoboEvalSolution's `.venv-sim`; no GPU), $0.
- States: LiftTray scenes from the 12M run's recorded evaluation, replayed exactly (`vla/play.py`'s replay), at critical
  stages: the start, just before the grippers close (pre-grasp), and just before the lift. The same states for every
  checkpoint.
- At each state and checkpoint (12M run at 2M, 6M, 12M; the E5 models later): hundreds of noise vectors (the same
  seeded set for every checkpoint) → chunks. Measure: spread of the generated trajectories (hand positions at steps 8
  and 30, gripper timing; effective number of modes); what each chunk achieves when executed from that exact state
  (sub-goals reached within the chunk; for a subset, the episode continued with the base policy to the end); sensitivity
  to small noise perturbations (chunk change and outcome flips per perturbation size); whether success is predictable
  from the noise (cross-validated classifier) and the best-of-N headroom.
What we learn: whether useful behaviours exist inside the frozen generator but are hard for RL to find (exploration), or
are effectively not reachable (expressivity).

## E5 · Chunk length as motor tokenisation
Question: is there a temporal resolution at which BC learns reusable motor primitives and RL learns to compose them?
- Control rate fixed at 20 Hz. Predicted chunk H = 20 (1 s), 10 (0.5 s), 5 (0.25 s), 2 (0.1 s), 1 (one action,
  0.05 s: no chunking; our reading of "0 seconds"). The existing H = 30 (1.5 s) runs are the reference.
- BC: E(a)'s recipe exactly (1M samples, cosine 1e-4 → 2.5e-6, batch 64, seed 0), only the chunk length changed.
  Targets are the first H steps of the cached 30-step chunks, so no re-caching.
- Predicted vs executed length: every model is scored with **half its chunk executed** before replanning (Diffusion
  Policy's convention; k = 10, 5, 2, 1, 1), and with **k = 2 (0.1 s) for every H that allows it** (H = 30, 20, 10, 5, 2),
  which holds the executed length fixed while the predicted length varies. H = 30 at k = 2 is one extra eval of E(a).
  Replanning every 1–2 steps makes an eval 4–8× slower (one policy call per 1–2 actions).
- Cost: 5 train-and-score jobs + 1 eval ≈ $34 in ceilings.
- "Repeat E4 for each": E4 was not in the request. We read it as the RL test, i.e. E2's DSRL protocol (and E3's probe)
  on each chunk length. That phase costs ~$33 more and would pass the $200 total, so it waits for the owner's OK and
  for E2 to show that DSRL v3 learns at all.
Hypothesis under test: shorter chunks give more compositional flexibility but a heavier exploration and
credit-assignment burden for RL; an intermediate timescale may be best.

## Budget (job ceilings)
| Item | Jobs | Ceiling |
|---|---|---|
| E1 evals | 2 | ~$9.1 |
| E2 DSRL v3 | 3 | ~$19.8 |
| E5 BC train + score | 5 + 1 | ~$34 |
| **This plan** | | **~$63 → ~$186 of $200** |
| E5 RL phase (later, needs OK) | 5 | ~$33 → ~$219 |

## Who edits what (the steps run in parallel)
- E1 evals: `anyscale/jobs/eval_many.sh` (new).
- E1 offline: `reports/followups/e1/` (new scripts only; reads `vla/model.py` and `vla/policy.py`, does not edit them).
- E2: `vla/dsrl.py`, `vla/dsrl_client.py`, `anyscale/jobs/dsrl.sh`.
- E3: new files only (`vla/noise_probe*.py`, `reports/followups/e3/`); reads `vla/policy.py`, `vla/play.py`.
- E5: `vla/model.py`, `vla/train.py`, `vla/policy.py`, `vla/serve.py`, `vla/common.py`, `vla/play.py`,
  `anyscale/jobs/train_eval.sh`, `anyscale/jobs/eval_vla.sh`. The chunk length lives in the checkpoint's config
  (`config["expert"]["horizon"]`, default 30 when absent), so old checkpoints load unchanged and `vla/dsrl.py` reads the
  length from the checkpoint it steers.
