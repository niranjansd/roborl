#!/usr/bin/env bash
# Stage 3: the 2.4M cooldown, nano_eb_cool2M's settings: 0.4M samples from the separate 6M run's 2M snapshot,
# cooldown schedule from lr 7.66e-5 (that run's cosine lr at 2M) with 200 warm-up steps; 320-scene eval at the end.
# usage: submit_cool.sh [--submit]
set -euo pipefail
cd ~/code/learnrl/roborl; set -a; . ./.env; set +a
python3 anyscale/submit.py vla-m16-cool2M --instance g6.xlarge --hours 3.0 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
  --env ROLLOUT_MAX_MIN=95 ${1:-} -- bash anyscale/jobs/train_eval.sh micro16_cool2M 0.4e6 40 \
  --init-from "${ROBORL_S3%/}/vla/runs/micro16_6M_cos/ckpt_002000k/" --schedule cooldown --lr 7.66e-5 --warmup 200 \
  --variant micro16 2>&1 | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error" || true
