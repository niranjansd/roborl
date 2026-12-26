#!/usr/bin/env bash
# Fresh-scene check (user approved 25 Dec): option B's 6M models on 320 never-used scenes (SEED_START=100040).
#   job A: PT 6M and SC 6M at the default noise temperature (1.0)
#   job B: PT 6M at noise temperature 0.3 (the lever study's best single lever; the winner uses 0.10-0.40)
# usage: submit_fresh.sh <A|B> [--submit]
set -euo pipefail
WHICH=${1:?A or B}
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
R="${ROBORL_S3%/}/vla/runs"
PIP=torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv
if [ "$WHICH" = A ]; then
  python3 anyscale/submit.py "vla-smolvla-fresh-ptsc" --instance g6.xlarge --hours 2.5 --pip $PIP \
    --env ROLLOUT_MAX_MIN=70 --env SEED_START=100040 ${2:-} -- bash anyscale/jobs/eval_many.sh 40 \
    "$R/smolvla_pt_6M_cos/ckpt_006000k/=smolvla_pt_6M_cos_fresh_eval40" \
    "$R/smolvla_sc_6M_cos/ckpt_006000k/=smolvla_sc_6M_cos_fresh_eval40"
else
  python3 anyscale/submit.py "vla-smolvla-fresh-pt-t03" --instance g6.xlarge --hours 1.5 --pip $PIP \
    --env ROLLOUT_MAX_MIN=70 --env SEED_START=100040 --env NOISE_TEMP=0.3 ${2:-} -- bash anyscale/jobs/eval_many.sh 40 \
    "$R/smolvla_pt_6M_cos/ckpt_006000k/=smolvla_pt_6M_cos_fresh_t03_eval40"
fi 2>&1 | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error|error" || true
