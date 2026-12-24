#!/usr/bin/env bash
# DSRL v4 on one micro16 BC checkpoint x a list of tasks, with nano's flags, step limits and attempt budgets.
# usage: submit_rl.sh <label> <ckpt dir under $ROBORL_S3> <tasks: comma list of short names, or a4|b4|all8> [--submit]
#   label     run names are dsrl4t_<short>_<label>, e.g. m16_2M, m16_fin6M, m16pt_6M
#   e.g.      submit_rl.sh m16_2M vla/runs/micro16_12M_cos/ckpt_002000k b4
# Hours: nano's limits, with more room where nano came close to or hit its clock (valve 2M stopped at 1,303
# attempts, cube 4.13 of 4.6 h, PackBox 4.02 and StackTwoBlocks 4.47 of 4.6 h), so each run reaches its attempt
# budget (3,000 LiftTray, 1,500 elsewhere); a run that ends early is billed only for the time used.
set -euo pipefail
LABEL=${1:?label}; CKPT=${2:?ckpt dir}; SEL=${3:?tasks}; SUBMIT=${4:-}
case $SEL in a4) SEL=lifttray,pick,pack,stack2;; b4) SEL=cube,lpot,shelf,valve;; all8) SEL=lifttray,pick,pack,stack2,cube,lpot,shelf,valve;; esac
cd ~/code/learnrl/roborl
PIP=torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,uv  # nano DSRL jobs' list
FLAGS="--critic-target mc --n-critics 10 --target-subset 2 --actor-pessimism 1.0 --shift-rms 0.5 --utd 5"
# short | task | max steps | attempts | job hours (nano's: 5.0, 3.6, 4.6, 4.6, 4.6, 2.6, 9.5, 4.6)
TABLE='lifttray LiftTray 200 3000 5.0
pick PickSingleBookFromTable 300 1500 3.6
pack PackBox 400 1500 5.0
stack2 StackTwoBlocks 400 1500 5.5
cube CubeHandover 400 1500 5.0
lpot LiftPot 200 1500 3.0
shelf StackSingleBookShelf 800 1500 9.5
valve RotateValve 400 1500 5.5'
for short in ${SEL//,/ }; do
  row=$(echo "$TABLE" | awk -v s="$short" '$1==s'); [ -n "$row" ] || { echo "unknown task $short" >&2; exit 2; }
  read -r _ task steps eps hours <<<"$row"
  run=dsrl4t_${short}_${LABEL}
  python3 anyscale/submit.py "vla-$run" --instance g6.xlarge --hours "$hours" --pip "$PIP" \
    --env JOB_HOURS="$hours" $SUBMIT -- \
    bash anyscale/jobs/dsrl.sh "$CKPT" "$run" $FLAGS \
    --task "$task" --max-steps "$steps" --train-episodes "$eps" 2>&1 | grep -E "^(job|worst|submitted|REFUSED|DRY|ERROR|error)" || true
done
