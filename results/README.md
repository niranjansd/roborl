# Results: training, evaluation and RL records of the small VLAs

Text records of every training run, eval sweep and RL run of our small VLAs, trained by behaviour cloning (BC) on the RoboEval demos: **nano** (frozen SmolVLM2-256M + a 99.3M flow-matching action expert; runs `nano_*`), **micro16** (SmolVLM2-500M cut to its first 16 layers + a 148M expert of nano's design; runs `micro16_*`) and micro16 with **SmolVLA's action expert**, pretrained or from scratch (runs `smolvla_pt_*` / `smolvla_sc_*`). Checkpoints, rollout videos and stores are not here.
Regenerate with `reports/results/export.py`; infra names are replaced by placeholders such as `<bucket>`.

## Write-ups

Exported from the lab notebook, with their figures in `reports/fig/`:

- [Small-VLA pilot](reports/small-vla-pilot.md), [nano VLA end to end](reports/nano-vla-end-to-end.md), [nano lever study](reports/nano-lever-study.md), [learning-rate schedules](reports/learning-rate-schedules.md), [nano experiment lessons](reports/nano-experiment-lessons.md), [follow-ups E1–E5](reports/nano-followups-e1-e5.md);
- the research roadmap: [do-first round](reports/roadmap-do-first.md), [E1.1/E1.2 noise share and reach of moves](reports/roadmap-vocab.md), [reach vs RL per task](reports/roadmap-tasks-rl.md), [why RL differs by task](reports/roadmap-tasks-why.md), [next size: micro16 vs nano, before and after RL](reports/roadmap-next-size.md), [pretrained action expert (option B)](reports/roadmap-option-b.md), [winning recipe vs ours: missing steps](reports/roboeval-gap.md), [the winner's recipe at small scale: scripted demos and advantage-conditioned RL](reports/roadmap-winner-small.md).

## What is here

- `training/<run>/`: final-checkpoint `config.json` (training args, model shape, data split) and `metrics.jsonl` (held-out flow loss, position/rotation error, gripper accuracy, logged during training). `smolvla_pt_6M_cos_scripted` adds the winner's scripted demos to BC; `smolvla_pt_6M_rl_r<k>` are advantage-conditioned RL rounds, with `rl_info.json` (data mix, label share) and `advantages_round_<k>.json` (value-model folds, per-task advantage settings) (`reports/roadmap-winner-small.md`).
- `eval/<eval>/`: `summary.json` (per-task success and challenge score), `episodes.jsonl` (one line per episode), `status.json`. `*_eval40` sweeps are the 320 test scenes (8 tasks x 40 seeds) used since the lever study; `nano_bc1_1M` / `nano_bc1_3M` are the pilot's 160 scenes. `*_fresh_eval40` are 320 fresh scenes (the next 40 seeds of each task; `_t03`: noise temperature 0.3); `smolvla_pt_6M_rl_r<k>_cfg<w>_eval40` evaluate RL round k at guidance w (25 = 2.5); `smolvla_pt_6M_rl_r<k>_collect80` are the RL rounds' own rollouts on 640 training scenes.
- `eval/roadmap_b12_<model>/`: the roadmap's do-first round (BC, zero noise and RL controllers, including swapped ones, on 120 LiftTray scenes per model; `plan.json` lists every episode). Write-up: `reports/roadmap-do-first.md`; analysis code and tables: `../roadmap/`.
- `dsrl/<run>/`: the RL training runs. DSRL = RL over the flow's starting noise (SAC-style actor/critic on the frozen BC policy). `learner.jsonl` (every 500 updates: critic/actor loss, entropy temperature, Q vs target, transitions), `evals.jsonl` (evaluation rounds per arm with 95% intervals), `episodes.jsonl`, `curve.png`, `config.json`, and `logs/`: `server.log` (the learner's log), `client.log[.gz]` (env workers), `dsrl_job.log`. The first runs (`dsrl_lifttray*`) failed to beat the base policy (`reports/nano-lever-study.md`); `dsrl4_*` and `dsrl4t_<task>_<BC model>` are the per-task runs of the fourth configuration, on nano, and on micro16 when the name has `_m16_` (`reports/roadmap-tasks-rl.md`, `reports/roadmap-next-size.md`).
- `levers/`: the lever study's computed tables (paired changes with intervals, length curve, test-time settings).
- `reports/`: the write-ups above.
- `logs/jobs/`: stdout of each training / eval / RL job, `<date>_<job name>.log` (training steps with loss, lr, throughput; eval progress and per-task tables). Jobs that never got a machine have no log. `logs/l0/`: evaluating the released 1st-place checkpoint (L0).

## Eval sweeps

Success = mean over tasks of the episode success rate; score = the challenge's combined score (outcome, safety, efficiency, coordination).

| eval | tasks | episodes | success | score |
|---|---:|---:|---:|---:|
| `micro16_12M_cos_ckpt2M_eval40` | 8 | 320 | 20.3% | 0.218 |
| `micro16_12M_cos_ckpt6M_eval40` | 8 | 320 | 48.8% | 0.470 |
| `micro16_12M_cos_eval40` | 8 | 320 | 57.8% | 0.561 |
| `micro16_6M_cos_eval40` | 8 | 320 | 52.5% | 0.504 |
| `micro16_cool2M_eval40` | 8 | 320 | 37.5% | 0.373 |
| `nano_12M_cos_ckpt10M_eval40` | 8 | 320 | 50.3% | 0.492 |
| `nano_12M_cos_ckpt2M_eval40` | 8 | 320 | 21.9% | 0.235 |
| `nano_12M_cos_ckpt4M_eval40` | 8 | 320 | 41.2% | 0.404 |
| `nano_12M_cos_ckpt6M_eval40` | 8 | 320 | 41.2% | 0.406 |
| `nano_12M_cos_ckpt8M_eval40` | 8 | 320 | 52.5% | 0.508 |
| `nano_12M_cos_eval40` | 8 | 320 | 53.4% | 0.522 |
| `nano_bc1_1M` | 8 | 160 | 16.9% | 0.178 |
| `nano_bc1_1M_eval40` | 8 | 320 | 16.9% | 0.182 |
| `nano_bc1_3M` | 8 | 160 | 38.8% | 0.374 |
| `nano_bc1_3M_eval40` | 8 | 320 | 33.1% | 0.332 |
| `nano_ea_1M_cos_eval40` | 8 | 320 | 24.4% | 0.246 |
| `nano_ea_1M_cos_eval40_k2` | 8 | 320 | 18.4% | 0.201 |
| `nano_ea_1M_cos_s1_eval40` | 8 | 320 | 19.4% | 0.207 |
| `nano_eb_6M_cos_ckpt1M_eval40` | 8 | 320 | 14.1% | 0.164 |
| `nano_eb_6M_cos_ckpt2M_eval40` | 8 | 320 | 25.3% | 0.269 |
| `nano_eb_6M_cos_ckpt3M_eval40` | 8 | 320 | 33.8% | 0.333 |
| `nano_eb_6M_cos_ckpt4M_eval40` | 8 | 320 | 42.8% | 0.418 |
| `nano_eb_6M_cos_ckpt5M_eval40` | 8 | 320 | 46.9% | 0.461 |
| `nano_eb_6M_cos_eval40` | 8 | 320 | 44.7% | 0.440 |
| `nano_eb_6M_grip07_eval40` | 8 | 320 | 47.2% | 0.462 |
| `nano_eb_6M_replan16_eval40` | 8 | 320 | 44.7% | 0.443 |
| `nano_eb_6M_replan4_eval40` | 8 | 320 | 45.6% | 0.446 |
| `nano_eb_6M_speed13_eval40` | 8 | 320 | 44.7% | 0.429 |
| `nano_eb_6M_steps20_eval40` | 8 | 320 | 40.6% | 0.397 |
| `nano_eb_6M_steps5_eval40` | 8 | 320 | 45.9% | 0.447 |
| `nano_eb_6M_temp03_eval40` | 8 | 320 | 52.2% | 0.526 |
| `nano_eb_cool2M_eval40` | 8 | 320 | 35.3% | 0.353 |
| `nano_eb_cool4M_eval40` | 8 | 320 | 39.1% | 0.398 |
| `nano_ec_1M_winner_eval40` | 8 | 320 | 27.5% | 0.275 |
| `nano_ec_1M_winner_s1_eval40` | 8 | 320 | 23.1% | 0.237 |
| `nano_ema_1M_ema_eval40` | 8 | 320 | 20.0% | 0.209 |
| `nano_ema_1M_eval40` | 8 | 320 | 21.6% | 0.219 |
| `nano_h10_1M_eval40_k2` | 8 | 320 | 16.6% | 0.175 |
| `nano_h10_1M_eval40_k5` | 8 | 320 | 15.6% | 0.168 |
| `nano_h1_1M_eval40_k1` | 8 | 320 | 6.2% | 0.077 |
| `nano_h20_1M_eval40_k10` | 8 | 320 | 18.1% | 0.192 |
| `nano_h20_1M_eval40_k2` | 8 | 320 | 20.6% | 0.215 |
| `nano_h2_1M_eval40_k1` | 8 | 320 | 10.3% | 0.116 |
| `nano_h2_1M_eval40_k2` | 8 | 320 | 6.2% | 0.085 |
| `nano_h5_1M_eval40_k2` | 8 | 320 | 12.8% | 0.137 |
| `nano_lr3e4_1M_eval40` | 8 | 320 | 21.6% | 0.232 |
| `nano_lr3e5_1M_eval40` | 8 | 320 | 14.4% | 0.160 |
| `nano_wd05_1M_eval40` | 8 | 320 | 20.6% | 0.221 |
| `smolvla_pt_6M_cos_ckpt1M_eval40` | 8 | 320 | 27.2% | 0.255 |
| `smolvla_pt_6M_cos_ckpt2M_eval40` | 8 | 320 | 35.0% | 0.326 |
| `smolvla_pt_6M_cos_eval40` | 8 | 320 | 63.4% | 0.590 |
| `smolvla_pt_6M_cos_fresh_eval40` | 8 | 320 | 55.9% | 0.525 |
| `smolvla_pt_6M_cos_fresh_t03_eval40` | 8 | 320 | 65.6% | 0.642 |
| `smolvla_pt_6M_cos_scripted_eval40` | 8 | 320 | 48.4% | 0.452 |
| `smolvla_pt_6M_rl_r1_cfg1_eval40` | 8 | 320 | 63.4% | 0.597 |
| `smolvla_pt_6M_rl_r1_cfg25_eval40` | 8 | 320 | 63.4% | 0.603 |
| `smolvla_pt_6M_rl_r1_collect80` | 8 | 640 | 63.7% | 0.594 |
| `smolvla_pt_6M_rl_r2_cfg1_eval40` | 8 | 320 | 68.1% | 0.641 |
| `smolvla_pt_6M_rl_r2_cfg25_eval40` | 8 | 320 | 68.1% | 0.644 |
| `smolvla_pt_6M_rl_r2_collect80` | 8 | 640 | 66.2% | 0.618 |
| `smolvla_pt_6M_rl_r3_cfg1_eval40` | 8 | 320 | 65.6% | 0.620 |
| `smolvla_pt_6M_rl_r3_cfg25_eval40` | 8 | 320 | 68.1% | 0.643 |
| `smolvla_pt_6M_rl_r3_collect80` | 8 | 640 | 68.4% | 0.645 |
| `smolvla_sc_6M_cos_ckpt1M_eval40` | 8 | 320 | 30.9% | 0.284 |
| `smolvla_sc_6M_cos_ckpt2M_eval40` | 8 | 320 | 32.5% | 0.300 |
| `smolvla_sc_6M_cos_eval40` | 8 | 320 | 57.5% | 0.540 |
| `smolvla_sc_6M_cos_fresh_eval40` | 8 | 320 | 54.1% | 0.508 |

## Training runs

| run | samples | checkpoints | batch | lr | min held-out loss | final held-out loss |
|---|---:|---:|---:|---:|---:|---:|
| `micro16_12M_cos` | 12M | 6 | 64 | 0.000100 | 0.300 | 0.779 |
| `micro16_6M_cos` | 6M | 6 | 64 | 0.000100 | 0.300 | 0.476 |
| `micro16_cool2M` | 0.4M | 1 | 64 | 0.000077 | 0.303 | 0.310 |
| `nano_12M_cos` | 12M | 6 | 64 | 0.000100 | 0.304 | 0.719 |
| `nano_bc1` | 3M | 4 | 64 | 0.000100 | 0.298 | 0.316 |
| `nano_ea_1M_cos` | 1M | 2 | 64 | 0.000100 | 0.299 | 0.299 |
| `nano_ea_1M_cos_s1` | 1M | 2 | 64 | 0.000100 | 0.297 | 0.297 |
| `nano_eb_6M_cos` | 6M | 6 | 64 | 0.000100 | 0.301 | 0.437 |
| `nano_eb_cool2M` | 0.4M | 1 | 64 | 0.000077 | 0.303 | 0.303 |
| `nano_eb_cool4M` | 0.8M | 2 | 64 | 0.000027 | 0.360 | 0.394 |
| `nano_ec_1M_winner` | 1M | 2 | 64 | 0.000100 | 0.302 | 0.302 |
| `nano_ec_1M_winner_s1` | 1M | 2 | 64 | 0.000100 | 0.301 | 0.301 |
| `nano_ema_1M` | 1M | 4 | 64 | 0.000100 | 0.300 | 0.300 |
| `nano_h10_1M` | 1M | 2 | 64 | 0.000100 | 0.367 | 0.367 |
| `nano_h1_1M` | 1M | 2 | 64 | 0.000100 | 0.580 | 0.580 |
| `nano_h20_1M` | 1M | 2 | 64 | 0.000100 | 0.321 | 0.321 |
| `nano_h2_1M` | 1M | 2 | 64 | 0.000100 | 0.501 | 0.501 |
| `nano_h5_1M` | 1M | 2 | 64 | 0.000100 | 0.426 | 0.426 |
| `nano_lr3e4_1M` | 1M | 2 | 64 | 0.000300 | 0.290 | 0.290 |
| `nano_lr3e5_1M` | 1M | 2 | 64 | 0.000030 | 0.319 | 0.319 |
| `nano_wd05_1M` | 1M | 2 | 64 | 0.000100 | 0.297 | 0.297 |
| `smolvla_pt_6M_cos` | 6M | 4 | 64 | 0.000100 | 0.432 | 0.758 |
| `smolvla_pt_6M_cos_scripted` | 6M | 4 | 64 | 0.000100 | 0.425 | 0.567 |
| `smolvla_pt_6M_rl_r1` | 1M | 1 | 64 | 0.000100 | 0.680 | 0.772 |
| `smolvla_pt_6M_rl_r2` | 1M | 1 | 64 | 0.000100 | 0.708 | 0.779 |
| `smolvla_pt_6M_rl_r3` | 1M | 1 | 64 | 0.000100 | 0.720 | 0.787 |
| `smolvla_sc_6M_cos` | 6M | 4 | 64 | 0.000100 | 0.434 | 0.752 |
