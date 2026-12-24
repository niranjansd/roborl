#!/usr/bin/env bash
# Stage 1: 320-scene BC evaluation of the micro16 2M and 6M snapshots, as nano's (vla-e1-eval-12M: eval_many, 40 per task,
# ROLLOUT_MAX_MIN=70, same pip). usage: submit_eval.sh [--submit]
set -euo pipefail
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
B="${ROBORL_S3%/}/vla/runs/micro16_12M_cos"
python3 anyscale/submit.py vla-m16-eval-2M6M --instance g6.xlarge --hours 2.5 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
  --env ROLLOUT_MAX_MIN=70 ${1:-} -- bash anyscale/jobs/eval_many.sh 40 \
  "$B/ckpt_002000k/=micro16_12M_cos_ckpt2M_eval40" "$B/ckpt_006000k/=micro16_12M_cos_ckpt6M_eval40" 2>&1 \
  | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)"
