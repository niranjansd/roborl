#!/usr/bin/env bash
# Evaluate RL round K's checkpoint (vla/runs/smolvla_pt_6M_rl_r<K>/ckpt_001000k/) on the 320 standard scenes (seeds
# 100000 + task*100000 + 0..39, the same as smolvla_pt_6M_cos_eval40) at one guidance strength: CFG_SCALE 1 = token on,
# no guidance; >1 = v_u + w(v_c - v_u). One job per strength (CFG_SCALE is a job-wide env). Extra env via ENVX
# (e.g. ENVX="--env NOISE_TEMP=0.3", which also adds _t03 to the run name).
# usage: submit_rl_eval.sh <round K> <cfg> [--submit]   -> run smolvla_pt_6M_rl_r<K>_cfg<w without dot>[_t03]_eval40
set -euo pipefail
K=${1:?round}; W=${2:?cfg}
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
TAG=cfg${W//./}; case "${ENVX:-}" in *NOISE_TEMP=0.3*) TAG+=_t03;; esac
NAME=smolvla_pt_6M_rl_r${K}_${TAG}_eval40
CK="${ROBORL_S3%/}/vla/runs/smolvla_pt_6M_rl_r$K/ckpt_001000k/"
PIP=torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv
echo "run $NAME"
python3 anyscale/submit.py "vla-rl-r$K-eval-$TAG" --instance g6.xlarge --hours 2 --pip $PIP \
  --env ROLLOUT_MAX_MIN=95 --env CFG_SCALE=$W ${ENVX:-} ${3:-} -- bash anyscale/jobs/eval_many.sh 40 "$CK=$NAME" \
  2>&1 | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY)|Error|error" || true
