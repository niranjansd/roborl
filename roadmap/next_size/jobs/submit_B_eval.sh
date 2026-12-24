#!/usr/bin/env bash
# Option B: 320-scene BC evaluation of one arm's 1M and 2M snapshots (as submit_eval.sh did for micro16's 2M/6M).
# usage: submit_B_eval.sh <pt|sc> [--submit]
set -euo pipefail
ARM=${1:?arm pt|sc}
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
B="${ROBORL_S3%/}/vla/runs/smolvla_${ARM}_6M_cos"
python3 anyscale/submit.py "vla-smolvla-$ARM-eval-1M2M" --instance g6.xlarge --hours 2.5 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
  --env ROLLOUT_MAX_MIN=70 ${2:-} -- bash anyscale/jobs/eval_many.sh 40 \
  "$B/ckpt_001000k/=smolvla_${ARM}_6M_cos_ckpt1M_eval40" "$B/ckpt_002000k/=smolvla_${ARM}_6M_cos_ckpt2M_eval40" 2>&1 \
  | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error" || true
