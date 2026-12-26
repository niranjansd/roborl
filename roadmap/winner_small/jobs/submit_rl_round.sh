#!/usr/bin/env bash
# RL round K: value model + score-exact advantages over the collects so far + advantage-conditioned fine-tuning
# (anyscale/jobs/rl_round.sh; design in ../build_rl.md). Experiment "pt6M_adv": starts from option B's PT 6M.
#   round 1: init = PT 6M (ckpt_006000k), pool = r1 collect
#   round K: init = round K-1's checkpoint (vla/runs/smolvla_pt_6M_rl_r<K-1>/ckpt_001000k), pool = r1..rK collects
# usage: submit_rl_round.sh <round K> <init ckpt s3 uri> <collects, oldest first, comma-separated> [--submit]
# Extra env for the job via ENVX (e.g. ENVX="--env SAMPLES=1e6").
# Worst case at --hours 5: $5.13 (g6.xlarge). Expected ~3.5-4 h: prep ~1 h, value + advantages ~15 min,
# demo cache ~13 min, 1M samples ~1.85 h.
set -euo pipefail
K=${1:?round}; INIT=${2:?init ckpt}; POOL=${3:?collects}
cd ~/code/learnrl/roborl
set -a; . ./.env; set +a
python3 anyscale/submit.py "vla-rl-r$K-train" --instance g6.xlarge --hours 5 \
  --pip torch==2.9.0,transformers==4.57.1,scipy,boto3,pillow ${ENVX:-} ${4:-} \
  -- bash anyscale/jobs/rl_round.sh "$K" pt6M_adv "$INIT" "smolvla_pt_6M_rl_r$K" "$POOL" \
  2>&1 | sed -E 's#s3://[^ ]*#<s3>#g' | grep -E "^(job|worst|submitted|REFUSED|DRY|entrypoint)|Error|error" || true
