#!/usr/bin/env bash
# Pull the E5 RL phase and control results from S3 to ~/data/learnrl (no checkpoints, no videos), then redraw.
#
#   bash reports/followups/e5/sync_e5.sh        # from the roborl folder; safe to rerun while jobs are in progress
#
# DSRL runs  $ROBORL_S3/vla/dsrl/dsrl5_h{30,20,10,5}/  -> ~/data/learnrl/dsrl/<run>/      (without ckpt/)
# Controls   $ROBORL_S3/vla/eval/<run>_eval40_k<k>/    -> ~/data/learnrl/vla_eval/<run>/  (without videos/, stores/)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
set -a; . ./.env; set +a
S=${ROBORL_S3%/}
D=${ROBORL_DATA:-$HOME/data/learnrl}
AWS=(aws); [ -n "${ROBORL_AWS_PROFILE:-}" ] && AWS+=(--profile "$ROBORL_AWS_PROFILE")
for run in dsrl5_h30 dsrl5_h20 dsrl5_h10 dsrl5_h5; do
  "${AWS[@]}" s3 sync --only-show-errors "$S/vla/dsrl/$run/" "$D/dsrl/$run/" --exclude 'ckpt/*'
done
for ev in nano_ea_1M_cos_eval40_k2 nano_h20_1M_eval40_k2 nano_h10_1M_eval40_k2 nano_h2_1M_eval40_k1; do
  "${AWS[@]}" s3 sync --only-show-errors "$S/vla/eval/$ev/" "$D/vla_eval/$ev/" --exclude 'videos/*' --exclude 'stores/*'
done
for run in dsrl5_h30 dsrl5_h20 dsrl5_h10 dsrl5_h5; do
  f=$D/dsrl/$run/status.json
  [ -f "$f" ] && python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(sys.argv[2], s.get('phase'), s.get('train_done'), 'attempts,', round(s.get('decisions_per_s') or 0, 2), 'decisions/s, last-100 train success', s.get('train_success_last100'))" "$f" "$run" \
    || echo "$run: nothing yet"
done
for ev in nano_ea_1M_cos_eval40_k2 nano_h20_1M_eval40_k2 nano_h10_1M_eval40_k2 nano_h2_1M_eval40_k1; do
  f=$D/vla_eval/$ev/status.json
  [ -f "$f" ] && echo "$ev: $(tr -d '\n ' < "$f")" || echo "$ev: nothing yet"
done
python3 -I reports/followups/e5/plots_e5_rl.py
