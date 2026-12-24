#!/usr/bin/env bash
# Stage 2a: DSRL v4 on one micro16 checkpoint x LiftTray, PickBook, PackBox, StackTwoBlocks, with nano's flags.
# usage: submit_2a.sh <2M|6M|12M> [--submit]
# Hours: nano's settings, with more room on PackBox / StackTwoBlocks (nano used up to 4.02 / 4.47 of 4.6 h) so every
# run reaches its attempt budget (3,000 LiftTray, 1,500 elsewhere) instead of the wall clock.
set -euo pipefail
M=${1:?model 2M|6M|12M}; SUBMIT=${2:-}
case $M in 2M) C=ckpt_002000k;; 6M) C=ckpt_006000k;; 12M) C=ckpt_012000k;; *) exit 2;; esac
cd ~/code/learnrl/roborl
PIP=torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,uv  # nano DSRL jobs' list
FLAGS="--critic-target mc --n-critics 10 --target-subset 2 --actor-pessimism 1.0 --shift-rms 0.5 --utd 5"
# short task name | task | max steps | attempts | job hours
while read -r short task steps eps hours; do
  run=dsrl4t_${short}_m16_${M}
  python3 anyscale/submit.py "vla-$run" --instance g6.xlarge --hours "$hours" --pip "$PIP" \
    --env JOB_HOURS="$hours" $SUBMIT -- \
    bash anyscale/jobs/dsrl.sh "vla/runs/micro16_12M_cos/$C" "$run" $FLAGS \
    --task "$task" --max-steps "$steps" --train-episodes "$eps" 2>&1 | grep -E "^(job|worst|submitted|REFUSED|DRY)"
done <<'EOF'
lifttray LiftTray 200 3000 5.0
pick PickSingleBookFromTable 300 1500 3.6
pack PackBox 400 1500 5.0
stack2 StackTwoBlocks 400 1500 5.5
EOF
