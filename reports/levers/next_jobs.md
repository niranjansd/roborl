# Proposed jobs, ready to submit on approval (2026-11-28)

None of these has been submitted. Each command runs from the roborl root. Without `--submit`, `anyscale/submit.py` is a
dry run that prints the job and its cost ceiling; add `--submit` once the user has approved that job. A cost ceiling is
the hours × the g6.xlarge rate (~$1.015/h), i.e. the most the job can bill.

`PIP=torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv`

## 1. Peak learning rate 3e-4 at 1M (ceiling ~$3.6)

The floor is scaled with the peak, as in the 3e-5 arm (2.5% of peak).

    .venv/bin/python anyscale/submit.py vla-arm-lr3e4 --instance g6.xlarge --hours 3.5 --pip $PIP \
        --env ROLLOUT_MAX_MIN=95 -- bash anyscale/jobs/train_eval.sh nano_lr3e4_1M 1e6 40 --lr 3e-4 --lr-min 7.5e-6

## 2. 12M samples from scratch (ceiling ~$21.3)

E(b) (6M samples) had an 11.5 h ceiling and finished in ~9 h, so 12M needs ~17–18 h. Checkpoints every 2M allow
cooldown branches later, as for E(b). Add `--lr <peak> --lr-min <peak/40>` if job 1 beats 1e-4.

    .venv/bin/python anyscale/submit.py vla-arm-12M --instance g6.xlarge --hours 21 --pip $PIP \
        --env ROLLOUT_MAX_MIN=95 -- bash anyscale/jobs/train_eval.sh nano_12M_cos 12e6 40 --ckpt-at 2e6,4e6,6e6,8e6,10e6

## 3. DSRL v2: one 14-number noise repeated over the chunk (ceiling ~$6.6)

The only change from v1 (`dsrl_lifttray1`) is `--latent repeat` (vla/dsrl.py). The starting policy is v1's (pilot at
3M), so the comparison isolates the latent size.

    .venv/bin/python anyscale/submit.py vla-dsrl2 --instance g6.xlarge --hours 6.5 --pip $PIP --env JOB_HOURS=6.5 \
        -- bash anyscale/jobs/dsrl.sh vla/runs/nano_bc1/ckpt_003000k dsrl_lifttray2 --latent repeat

## 4. Test-time settings on E(b), no retraining (7 jobs, ceiling ~$2.1 each, ~$14.7 in all; ~$0.7 each expected)

Each job scores E(b)'s final checkpoint on the same 320 scenes with one setting changed, so it pairs scene by scene with
`nano_eb_6M_cos_eval40` (44.7%). `CK=$ROBORL_S3/vla/runs/nano_eb_6M_cos/ckpt_006000k/` (expand from roborl/.env; do
not paste the bucket into notes).

| Job | Setting | Env / argument |
|---|---|---|
| vla-eval-eb-temp03 | noise temperature 0.3 | `--env NOISE_TEMP=0.3` |
| vla-eval-eb-speed13 | actions played 1.3× faster | `--env EXEC_SPEED=1.3` |
| vla-eval-eb-replan4 | replan every 4 actions | 4th positional argument `4` |
| vla-eval-eb-replan16 | replan every 16 actions | 4th positional argument `16` |
| vla-eval-eb-steps5 | 5 flow steps | `--env FLOW_STEPS=5` |
| vla-eval-eb-steps20 | 20 flow steps | `--env FLOW_STEPS=20` |
| vla-eval-eb-grip07 | gripper closes above 0.7 | `--env GRIPPER_THRESHOLD=0.7` |

    .venv/bin/python anyscale/submit.py vla-eval-eb-temp03 --instance g6.xlarge --hours 2 --pip $PIP \
        --env NOISE_TEMP=0.3 -- bash anyscale/jobs/eval_vla.sh "$CK" nano_eb_6M_temp03_eval40 40
    # replan: ... -- bash anyscale/jobs/eval_vla.sh "$CK" nano_eb_6M_replan4_eval40 40 4

NOISE_TEMP and FLOW_STEPS are new (vla/serve.py --noise-temp / --flow-steps). They were smoke-tested on the CPU: at
temperature 0 two noise seeds give identical chunks, and 5 steps give a different chunk from 10.

## 5. E(c) again with a new seed (ceiling ~$3.6)

    .venv/bin/python anyscale/submit.py vla-arm-ec-s1 --instance g6.xlarge --hours 3.5 --pip $PIP \
        --env ROLLOUT_MAX_MIN=95 -- bash anyscale/jobs/train_eval.sh nano_ec_1M_winner_s1 1e6 40 --sampler winner --seed 1

All five together: ~$50 counting ceilings (~$39 expected), on top of ~$74 of ceilings already used of the $200 budget.
