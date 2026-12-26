#!/usr/bin/env bash
# Scripted demos (plan step 3): the 1st-place solution's privileged controllers, ~200 full-reward episodes per task
# (205 requested; >99.5% pass rollout.py's strict filter), encoded with the frozen micro16 VLM into
# $ROBORL_S3/vla/cache/v1_micro16_scripted/<Family>PositionAndOrientation/ (anyscale/jobs/scripted_gen.sh).
# 205 and not ~250 per task: the BC run must fit the demo cache (152 GB) + this one on g6.xlarge's 227 GB local disk
# (~92 frames per scripted episode x 369 KB per frame: ~200 per task = ~55 GB, ~250 = ~68 GB, too close to the 71 GB left).
# usage: submit_scripted_gen.sh [--submit]
set -euo pipefail
cd ~/code/learnrl/roborl
python3 anyscale/submit.py vla-scripted-gen --instance g6.xlarge --hours 4 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv,pillow \
  ${1:-} -- bash anyscale/jobs/scripted_gen.sh scripted_g1 205 2>&1 \
  | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error|error" || true
