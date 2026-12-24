#!/usr/bin/env bash
export PATH=~/miniconda3/envs/research-training/bin:/usr/local/bin:$PATH  # the wait runner has no conda env: without this every anyscale call returned nothing (23 Dec)
# Prints every micro16-test action that is due (its trigger holds and its key is not in done.txt); exit 0 if any.
# Triggers: a checkpoint (expert.pt + config.json) on S3, or a BC job that ended without its checkpoint.
J=$(cd "$(dirname "$0")" && pwd); DONE=$J/done.txt; touch "$DONE"
cd ~/code/learnrl/roborl || exit 2; set -a; . ./.env; set +a
R=${ROBORL_S3%/}/vla/runs
have() { local L; L=$(timeout 60 aws --profile "$ROBORL_AWS_PROFILE" s3 ls "$R/$1/" 2>/dev/null); echo "$L" | grep -q expert.pt && echo "$L" | grep -q config.json; }
ended() { timeout 90 anyscale job status --id "$1" 2>/dev/null | grep -m1 '^state:' | grep -qE "SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES"; }
isdone() { grep -qx "$1" "$DONE"; }
n=0; due() { echo "DUE $1: $2"; n=$((n+1)); }
J12=<prodjob id>; J6=<prodjob id>;  # 3rd try, 23 Dec 13:13 UTC (22 Dec 11:14 and 23 Dec 05:00 tries: AWS VcpuLimitExceeded, no node)
 JC=$(grep -m1 '^cooljob ' "$DONE" | cut -d' ' -f2)
isdone rl_6M   || { have micro16_12M_cos/ckpt_006000k && due rl_6M "submit_rl.sh m16_6M vla/runs/micro16_12M_cos/ckpt_006000k all8 --submit; submit_eval.sh --submit"; }
isdone rl_12M  || { have micro16_12M_cos/ckpt_012000k && due rl_12M "submit_rl.sh m16_12M vla/runs/micro16_12M_cos/ckpt_012000k all8 --submit"; }
isdone cool    || { have micro16_6M_cos/ckpt_002000k && due cool "submit_cool.sh --submit; record 'cooljob <id>' in done.txt"; }
isdone rl_fin6M || { have micro16_6M_cos/ckpt_006000k && due rl_fin6M "submit_rl.sh m16_fin6M vla/runs/micro16_6M_cos/ckpt_006000k all8 --submit"; }
isdone rl_cool2M || { have micro16_cool2M/ckpt_000400k && due rl_cool2M "submit_rl.sh m16_cool2M vla/runs/micro16_cool2M/ckpt_000400k all8 --submit"; }
isdone rl_12M  || { ended $J12 && ! have micro16_12M_cos/ckpt_012000k && due fail12M "12M BC job ended without ckpt_012000k: read its logs"; }
isdone rl_fin6M || { ended $J6 && ! have micro16_6M_cos/ckpt_006000k && due fail6M "6M BC job ended without ckpt_006000k: read its logs"; }
[ -n "$JC" ] && ! isdone rl_cool2M && ended "$JC" && ! have micro16_cool2M/ckpt_000400k && due failcool "cooldown job ended without its ckpt: read its logs"
isdone started_b || { "$J/check_started.sh" <prodjob id> <prodjob id> <prodjob id> <prodjob id> <prodjob id> >/dev/null && due started_b "2b-on-2M jobs (cube/lpot/shelf/valve) + 6M BC job left STARTING: check they train (status.json / logs)"; }
# Option B (24 Dec): score each arm's 1M and 2M snapshots once its 2M snapshot is on S3
isdone evalB_pt || { have smolvla_pt_6M_cos/ckpt_002000k && due evalB_pt "submit_B_eval.sh pt --submit; add its job to submitted.txt"; }
isdone evalB_sc || { have smolvla_sc_6M_cos/ckpt_002000k && due evalB_sc "submit_B_eval.sh sc --submit; add its job to submitted.txt"; }
# Every job in submitted.txt ("<name> <id>"): flag one that ended without succeeding (e.g. never got a node, as the
# first 6M BC and shelf-2M tries did on 22 Dec); done.txt records "end <id>" once a job has ended, so each is read once.
while read -r name id; do
  [ -n "$id" ] || continue; grep -qx "end $id" "$DONE" && continue
  s=$(timeout 90 anyscale job status --id "$id" 2>/dev/null | grep -m1 '^state:' | cut -d' ' -f2)
  case $s in SUCCEEDED) echo "end $id" >> "$DONE";;
    FAILED|ERRORED|OUT_OF_RETRIES|TERMINATED) due "jobfail $id" "$name ended $s: read its logs (anyscale job logs / SDK state), fix, resubmit, then add 'end $id' to done.txt";; esac
done < "$J/submitted.txt"
[ $n -gt 0 ]
