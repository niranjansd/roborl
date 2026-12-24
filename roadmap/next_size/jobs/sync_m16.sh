#!/usr/bin/env bash
# Pull the micro16 test's results from S3 to ~/data/learnrl (no checkpoints, videos or stores); safe to rerun.
#   DSRL   vla/dsrl/dsrl4t_<task>_m16_<ckpt>/  (8 tasks x 2M, cool2M, 6M, fin6M, 12M) -> ~/data/learnrl/dsrl/<run>/
#   BC     vla/eval/<run>_eval40/  (12M run's 2M/6M snapshots and end, the 6M run's end, the cooldown's end)
#   train  vla/runs/<run>/metrics.jsonl -> ~/data/learnrl/vla_eval/<run>_metrics.jsonl
set -euo pipefail
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
S=${ROBORL_S3%/}; D=${ROBORL_DATA:-$HOME/data/learnrl}
AWS=(aws --profile "$ROBORL_AWS_PROFILE")
for m in 2M cool2M 6M fin6M 12M; do for t in lifttray pick pack stack2 cube lpot shelf valve; do
  run=dsrl4t_${t}_m16_${m}
  "${AWS[@]}" s3 sync --only-show-errors "$S/vla/dsrl/$run/" "$D/dsrl/$run/" --exclude 'ckpt/*'
  f=$D/dsrl/$run/status.json
  [ -f "$f" ] && python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(sys.argv[2], s.get('phase'), s.get('train_done'), 'attempts')" "$f" "$run" || echo "$run: nothing yet"
done; done
for ev in micro16_12M_cos_ckpt2M_eval40 micro16_12M_cos_ckpt6M_eval40 micro16_12M_cos_eval40 micro16_6M_cos_eval40 micro16_cool2M_eval40; do
  "${AWS[@]}" s3 sync --only-show-errors "$S/vla/eval/$ev/" "$D/vla_eval/$ev/" --exclude 'videos/*' --exclude 'stores/*'
  [ -f "$D/vla_eval/$ev/summary.json" ] && echo "$ev: summary present" || echo "$ev: no summary yet"
done
for r in micro16_12M_cos micro16_6M_cos micro16_cool2M; do
  "${AWS[@]}" s3 cp --only-show-errors "$S/vla/runs/$r/metrics.jsonl" "$D/vla_eval/${r}_metrics.jsonl" 2>/dev/null || echo "$r metrics: none yet"
done
