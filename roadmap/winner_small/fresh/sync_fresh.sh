#!/usr/bin/env bash
# Pull the fresh-scene evals (no videos or stores) to ~/data/learnrl/vla_eval/<run>/; safe to rerun.
set -euo pipefail
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
S=${ROBORL_S3%/}; D=${ROBORL_DATA:-$HOME/data/learnrl}
for ev in smolvla_pt_6M_cos_fresh_eval40 smolvla_sc_6M_cos_fresh_eval40 smolvla_pt_6M_cos_fresh_t03_eval40; do
  aws --profile "$ROBORL_AWS_PROFILE" s3 sync --only-show-errors "$S/vla/eval/$ev/" "$D/vla_eval/$ev/" --exclude 'videos/*' --exclude 'stores/*'
  [ -f "$D/vla_eval/$ev/summary.json" ] && echo "$ev: summary present" || echo "$ev: no summary yet"
done
