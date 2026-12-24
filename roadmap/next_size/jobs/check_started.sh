#!/usr/bin/env bash
export PATH=~/miniconda3/envs/research-training/bin:/usr/local/bin:$PATH  # the wait runner has no conda env: without this every anyscale call returned nothing (23 Dec)
# exit 0 when none of the given Anyscale jobs is still PENDING/STARTING (each RUNNING or ended); prints their states
cd ~/code/learnrl/roborl || exit 1
rc=0
for j in "$@"; do
  s=$(timeout 90 anyscale job status --id "$j" 2>/dev/null | grep -m1 '^state:' | cut -d' ' -f2)
  echo "$j ${s:-unknown}"
  case $s in RUNNING|SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES) ;; *) rc=1;; esac
done
exit $rc
