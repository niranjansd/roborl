#!/usr/bin/env bash
# Pull the winner-recipe evals (no videos or stores) to ~/data/learnrl/vla_eval/<run>/, and the RL/BC run records
# (metrics, info; no checkpoints) to ~/data/learnrl/vla_runs/<run>/. Safe to rerun.
set -euo pipefail
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
S=${ROBORL_S3%/}; D=${ROBORL_DATA:-$HOME/data/learnrl}
EVALS=$(aws --profile "$ROBORL_AWS_PROFILE" s3 ls "$S/vla/eval/" | awk '{print $2}' | tr -d / \
  | grep -E '^smolvla_pt_6M_(cos_scripted_eval40|rl_r[0-9]+_cfg[0-9]+(_t03)?_eval40|rl_r[0-9]+_collect80)$' || true)
for ev in $EVALS; do
  aws --profile "$ROBORL_AWS_PROFILE" s3 sync --only-show-errors "$S/vla/eval/$ev/" "$D/vla_eval/$ev/" --exclude 'videos/*' --exclude 'stores/*'
  [ -f "$D/vla_eval/$ev/summary.json" ] && echo "$ev: summary present" || echo "$ev: no summary yet"
done
RUNS=$(aws --profile "$ROBORL_AWS_PROFILE" s3 ls "$S/vla/runs/" | awk '{print $2}' | tr -d / \
  | grep -E '^smolvla_pt_6M_(cos_scripted|rl_r[0-9]+)$' || true)
for r in $RUNS; do
  aws --profile "$ROBORL_AWS_PROFILE" s3 sync --only-show-errors "$S/vla/runs/$r/" "$D/vla_runs/$r/" --exclude '*.pt' --exclude '*.safetensors' \
    --exclude 'ckpt_*/*' --exclude '*.npy' --exclude '*.bin'
  echo "$r: $(ls "$D/vla_runs/$r" 2>/dev/null | tr '\n' ' ')"
done
