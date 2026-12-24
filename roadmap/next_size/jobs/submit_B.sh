#!/usr/bin/env bash
# Option B (pretrained/preregistration_B.md, frozen 24 Dec 09:24 UTC): micro16 backbone + SmolVLA's action expert,
# started from lerobot/smolvla_base ("pt") or from scratch ("sc"). Recipe = micro16_6M_cos's (6M samples, cosine,
# peak lr 1e-4, batch 64, same seed and sampler) with snapshots at 0.5M/1M/2M; 320-scene eval of the 6M end on the
# same node (train_eval.sh). The 1M and 2M snapshots are scored by submit_B_eval.sh once they land.
# usage: submit_B.sh <pt|sc> [--submit]
set -euo pipefail
ARM=${1:?arm pt|sc}; SUBMIT=${2:-}
case $ARM in pt) INIT=smolvla_base;; sc) INIT=scratch;; *) exit 2;; esac
cd ~/code/learnrl/roborl
python3 anyscale/submit.py "vla-smolvla-$ARM" --instance g6.xlarge --hours 15 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
  --env ROLLOUT_MAX_MIN=95 $SUBMIT -- bash anyscale/jobs/train_eval.sh "smolvla_${ARM}_6M_cos" 6e6 40 \
  --ckpt-at 0.5e6,1e6,2e6 --variant micro16 --expert smolvla --expert-init "$INIT" 2>&1 \
  | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error" || true
