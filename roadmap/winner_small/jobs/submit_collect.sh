#!/usr/bin/env bash
# RL collect (advantage-conditioned RL, round K): roll out a checkpoint on TRAINING scenes (seeds 2,000,000 + K*10,000
# + task*100,000 + 0..N-1; never the 320 eval scenes at 100,000+ or the fresh ones at 100,040+), store every frame with
# its camera images (head, left_wrist, right_wrist) for feature caching. Same job as an eval otherwise.
# usage: submit_collect.sh <round K> <s3 ckpt uri> <run name> [episodes per task=80] [--submit]  (extra env via ENVX)
set -euo pipefail
K=${1:?round}; CK=${2:?ckpt}; NAME=${3:?run name}; EP=${4:-80}
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
PIP=torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv
python3 anyscale/submit.py "vla-rl-r$K-collect" --instance g6.xlarge --hours 3.5 --pip $PIP \
  --env ROLLOUT_MAX_MIN=150 --env SEED_START=$((2000000 + K * 10000)) --env UPLOAD_STORE_IMAGES=1 \
  --env "RECORD_CAMERAS=head left_wrist right_wrist" ${ENVX:-} ${5:-} -- bash anyscale/jobs/eval_vla.sh "$CK" "$NAME" "$EP" \
  2>&1 | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error|error" || true
