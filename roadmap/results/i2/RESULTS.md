# I2 matched-scene evaluator: built, smoke-tested, ready to submit (2026-12-13)

Plan step 2 of "Roadmap do-first". Nothing has been submitted or committed.

## What was built

| File | What it is |
|---|---|
| `roborl/roadmap/i2_eval.py` | The eval-only server. It holds one frozen generator plus any frozen DSRL actors (`actor_rNN.pt` from any run) and runs an explicit episode list: (seed, arm, actor, repeat, eps). It speaks DSRL's protocol, so the env side is `vla/dsrl_client.py` and the episodes are exactly a DSRL test round's. Subcommands: `plan` (builds a plan JSON), `serve`, `summary`. |
| `roborl/roadmap/jobs/i2_eval.sh` | The Anyscale job, modelled on `anyscale/jobs/dsrl.sh`. Stages: node, S3 check or resume, GL, clone, patches, `.venv-sim` (copied from dsrl.sh), then the generator and actor downloads, the server, the env workers, the summary and the upload. Results go to `$ROBORL_S3/vla/roadmap/<run>/` every 5 min and at exit. The workers stop `RESERVE_MIN` (10) before the timeout, so the summary and the upload always run. `RESUME=1` continues a cut-short run. |
| `roborl/roadmap/plans/b12_{2M,6M,12M}.json` | B#1 + B#2, one plan per generator. |
| `roborl/roadmap/plans/b7_*.json` | Optional B#7 noise robustness: eps 0.1 / 0.25 / 0.5 / 1, 40 seeds × 2. |
| `roborl/roadmap/plans/smoke_2M.json`, `smoke_flags_2M.json` | The smoke tests. |
| `roborl/vla/dsrl_client.py` (public file, **edited, uncommitted**) | +14 lines. `DsrlSlot` records the env step at which each sub-goal flag first latched and adds it to the end message as `flag_steps`. The DSRL server ignores the field, so existing DSRL runs behave identically. `vla/dsrl.py` is untouched. |

## Arms and records

- **base:** w ~ N(0, I), unclipped, seeded by (7, rep, seed, k). This is DSRL's key with repeat r in place of test round r. On E2's 40 seeds, repeat 0 re-draws DSRL's round-0 base noise exactly (checked: same noise RMS), and repeat 6 re-draws its final base test. Those two repeats therefore measure simulator rerun noise directly against E2's records.
- **zero:** w = 0.
- **actor:** w = 1.5·tanh(mu(s)), the DSRL test arm. Its repeats differ only by simulator noise.
- **actor_eps:** the actor's w plus eps·xi, with xi seeded by (13, rep, seed, k, eps) and not clipped.
- **Per-episode record:** block, arm, generator, actor, actor_run, actor_round, rep, eps, seed, success, termination, steps, decisions, progress, tp, `flag_steps` and w_rms (the mean noise RMS fed to the flow), plus the official metrics and wall_s.
  - For LiftTray: flag1 = left grasp, flag2 = right grasp, flag3 = holding with no collision, flag4 = lifted ≥ 5 cm.
  - A `flag_steps` value is the number of env steps executed when the flag was first seen; 0 means it was set at reset.
- **Failures:** failed episodes are retried twice, and every attempt is logged to `errors.jsonl`.
- **Job order is repeat-major.** A cut-short run therefore has whole repeats of every block, with the actor and swap cells first.

## Normalisation check

- The 2M, 6M and 12M snapshots of `nano_12M_cos` have bit-identical `state_mean` and `state_std` (max |diff| = 0; fingerprint `4f23e7644bf84e3a`). `act_mean` and `act_std` are identical too.
- The image tokens come from the shared frozen VLM. `encode` uses no expert weights.
- So a swapped actor sees exactly the inputs it was trained on.
- `serve` enforces this. It compares the fingerprint of each actor's training generator, recorded in the plan from the local checkpoints, against the generator it serves. It refuses a mismatch unless the plan gives that actor its own stats.

## Seeds

- E2's 40 (200000–200039), plus 80 new ones (200200–200279).
- In our records, LiftTray uses only 200000–200049: E2 and the benchmark use 200000–039, and L0's π0.5 eval reaches 200049. DSRL training uses 2,000,000–2,002,999.
- The new range also avoids 200040–079, which a `SEED_START 100040` re-score would use, and the official 1000–1049.
- The BC demos come from RoboEval's dataset, not from our seed numbering, so they cannot collide.

## Job layout and cost

Each job serves one generator and runs 1,840 episodes. The own cell of the B#2 3×3 is `b1_actor` repeats 0–1 on the 40 E2 seeds: same job, same conditions, not run twice.

| Block | Episodes |
|---|---:|
| b1_base: 120 seeds × 10 | 1,200 |
| b1_zero: 120 × 1 | 120 |
| b1_actor (own final r06): 120 × 3 | 360 |
| b2_actor (each of the 2 other final actors): 40 × 2 | 80 + 80 |

**Throughput.** E2's DSRL v4 test rounds ran on the same 9 slots without learning, and there g6.xlarge served 6.5–7.2 decisions/s. Mean decisions per episode in those runs: base 19–22, zero 21–22, final actor 11–18.

| Job | Decisions | Expected | Worst case at --hours 3.5 |
|---|---:|---|---:|
| b12_2M | ~35k | 1.4 h eval + ~0.25 h setup ≈ 1.7 h, **$1.70** | $3.62 |
| b12_6M | ~34k | ≈ 1.7 h, **$1.72** | $3.62 |
| b12_12M | ~35k | ≈ 1.7 h, **$1.68** | $3.62 |
| **Total** | | **≈ $5.1** | $10.86 |

At a pessimistic 5 decisions/s each job takes 2.2 h, still well inside 3.5 h. The optional b7 plans are 320 episodes per generator, about $0.4 each.

## Smoke tests (local CPU, never the GPU)

All three ran the job script end to end with `DEVICE=cpu`, `RES_DIR` and a `file://` stand-in for S3. Each used 1 worker × 2 envs and 4 server threads.

1. **`smoke_2M`.** 2M generator, 6M actor, seeds 200000–001, a 40-step budget, every arm once.
   - 8/8 episodes, status complete, in 116 s.
   - w_rms: base 0.99 / 1.02; zero 0; actor 0.54 / 0.51; actor + 0.25 xi 0.58 / 0.58.
   - The base noise matches DSRL's round-0 draws exactly.
2. **`smoke_flags_2M`.** The 6M actor on the 2M generator, full 200-step budget, seeds 200009 and 200002.
   - Both succeeded, in 110 and 193 steps.
   - `flag_steps`: {flag1: 74, flag2: 75, flag3: 79, flag4: 110} and {177, 178, 178, 193}. The flags latch, and flag4 lands at the success step.
3. **Resume.** The destination was pre-seeded with 5 of the 8 episodes and run with `RESUME=1`.
   - The job downloaded them, skipped 5, ran 3, and ended with 8 unique records, status complete, in 72 s.

Outputs are in `/tmp/claude-1000/s/291740333872/scratchpad/i2smoke/s3/vla/roadmap/{smoke_i2,smoke_flags,smoke_resume}/`.

## Dry-run commands

Run from `~/code/learnrl/roborl`; add `--submit` to submit.

```
.venv/bin/python anyscale/submit.py roadmap-b12-2M --instance g6.xlarge --hours 3.5 --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,uv --env JOB_HOURS=3.5 -- bash roadmap/jobs/i2_eval.sh roadmap/plans/b12_2M.json b12_2M
.venv/bin/python anyscale/submit.py roadmap-b12-6M  ... -- bash roadmap/jobs/i2_eval.sh roadmap/plans/b12_6M.json b12_6M
.venv/bin/python anyscale/submit.py roadmap-b12-12M ... -- bash roadmap/jobs/i2_eval.sh roadmap/plans/b12_12M.json b12_12M
```

All three printed the same price line:

```
instance   g6.xlarge ($1.01/h incl. Anyscale)
timeout    3.5 h
worst case $3.62   (per-job cap $25; ledger so far $172.17 of $250)
DRY RUN: nothing submitted (add --submit)
```

## Notes

- `roadmap/` is excluded from git but not from `submit.py`'s upload, so the job gets the plans and the code. The job name carries the public HEAD (`4a207c5`) because the roadmap code isn't committed.
- On a resumed run, the logs in `logs/` are those of the latest attempt.
- The `dsrl_client.py` edit is generic and useful to Stage C (flag timing in DSRL runs). Committing it is the parent's call.
- Actor files used locally are in `~/data/learnrl/reports/roadmap/i2/actors/`.
