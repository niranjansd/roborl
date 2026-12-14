#!/usr/bin/env bash
# Pull the roadmap-b12 job records (B#1 matched states, B#2 swap) from S3 to ~/data/learnrl/roadmap_eval, then analyse.
#   bash roadmap/b12/sync_b12.sh            # from the roborl folder; safe to rerun while the jobs are running
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
set -a; . ./.env; set +a
S=${ROBORL_S3%/}
D=${ROBORL_DATA:-$HOME/data/learnrl}/roadmap_eval
AWS=(aws); [ -n "${ROBORL_AWS_PROFILE:-}" ] && AWS+=(--profile "$ROBORL_AWS_PROFILE")
for g in 2M 6M 12M; do
  "${AWS[@]}" s3 sync --only-show-errors "$S/vla/roadmap/b12_$g/" "$D/b12_$g/"
  f=$D/b12_$g/status.json
  [ -f "$f" ] && echo "b12_$g: $(tr -d '\n ' < "$f" | cut -c1-200)" || echo "b12_$g: nothing yet"
done
python3 -I roadmap/b12/analyze_b12.py --data "$D"
