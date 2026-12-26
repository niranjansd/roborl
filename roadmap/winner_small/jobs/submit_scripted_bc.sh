#!/usr/bin/env bash
# Plan step 6: BC 6M with the scripted demos added. Recipe = smolvla_pt_6M_cos's exactly (submit_B.sh pt arm: micro16 +
# SmolVLA's expert from lerobot/smolvla_base, 6M samples, cosine, peak lr 1e-4, batch 64, seed 0, uniform sampler,
# snapshots at 0.5M/1M/2M, the 320-scene evaluation of the 6M end on the same node) + --extra-cache
# vla/cache/v1_micro16_scripted (train-only: the held-out demo frames and the normalisation stay the reference's).
# --extra-weight 2: a scripted frame is drawn twice as often as a demo frame, as in the winner's mix (flywheel.py:
# demo frames at sample_share 0.5, a fresh scripted generation's frames at 1.0); ~43% of draws for ~150k scripted
# frames next to ~390k demo training frames (frame pooling, weight 1, would give ~28%).
# Compare with smolvla_pt_6M_cos_eval40 (63.4%, same 320 scenes).
# usage: submit_scripted_bc.sh [--submit]   (--submit refuses unless all 8 scripted cache dirs are complete on S3)
set -euo pipefail
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
N=$(aws --profile "$ROBORL_AWS_PROFILE" s3 ls "${ROBORL_S3%/}/vla/cache/v1_micro16_scripted/" --recursive 2>/dev/null | grep -c '/meta.json$' || true)
echo "scripted cache dirs complete on S3: $N of 8"
if [ "${1:-}" = --submit ] && [ "$N" != 8 ]; then echo "REFUSED: the scripted cache is not complete"; exit 1; fi
python3 anyscale/submit.py "vla-smolvla-pt-scripted" --instance g6.xlarge --hours 15 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
  --env ROLLOUT_MAX_MIN=95 ${1:-} -- bash anyscale/jobs/train_eval.sh "smolvla_pt_6M_cos_scripted" 6e6 40 \
  --ckpt-at 0.5e6,1e6,2e6 --variant micro16 --expert smolvla --expert-init smolvla_base \
  --extra-cache vla/cache/v1_micro16_scripted --extra-weight 2 2>&1 \
  | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error|error" || true
