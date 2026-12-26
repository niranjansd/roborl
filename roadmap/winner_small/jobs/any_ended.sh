#!/usr/bin/env bash
# exit 0 when ANY given Anyscale job id is in a terminal state (prints which); 1 while all are still pending/running.
export PATH=~/miniconda3/envs/research-training/bin:$PATH
for j in "$@"; do
  s=$(timeout 60 anyscale job status --id "$j" 2>/dev/null | grep -m1 -iE "^ *state:" | awk '{print $2}')
  case "$s" in SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES|BROKEN) echo "$j $s"; exit 0 ;; esac
done
exit 1
