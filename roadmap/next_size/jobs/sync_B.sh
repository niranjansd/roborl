#!/usr/bin/env bash
# Pull option B's results from S3 to ~/data/learnrl (no checkpoints, videos or stores); safe to rerun.
#   BC     vla/eval/smolvla_<arm>_6M_cos{_ckpt1M,_ckpt2M,}_eval40/ -> ~/data/learnrl/vla_eval/<same>/
#   train  vla/runs/smolvla_<arm>_6M_cos/{metrics.jsonl,run_info.json} -> ~/data/learnrl/vla_eval/<run>_{metrics.jsonl,run_info.json}
set -euo pipefail
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
S=${ROBORL_S3%/}; D=${ROBORL_DATA:-$HOME/data/learnrl}
AWS=(aws --profile "$ROBORL_AWS_PROFILE")
for arm in pt sc; do
  r=smolvla_${arm}_6M_cos
  for ev in ${r}_ckpt1M_eval40 ${r}_ckpt2M_eval40 ${r}_eval40; do
    "${AWS[@]}" s3 sync --only-show-errors "$S/vla/eval/$ev/" "$D/vla_eval/$ev/" --exclude 'videos/*' --exclude 'stores/*'
    [ -f "$D/vla_eval/$ev/summary.json" ] && echo "$ev: summary present" || echo "$ev: no summary yet"
  done
  "${AWS[@]}" s3 cp --only-show-errors "$S/vla/runs/$r/metrics.jsonl" "$D/vla_eval/${r}_metrics.jsonl" 2>/dev/null \
    || echo "$r metrics: none yet"
  "${AWS[@]}" s3 cp --only-show-errors "$S/vla/runs/$r/run_info.json" "$D/vla_eval/${r}_run_info.json" 2>/dev/null \
    || echo "$r run_info: none yet"
done
