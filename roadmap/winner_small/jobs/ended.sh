#!/usr/bin/env bash
# exit 0 when every given Anyscale job id is in a terminal state (SUCCEEDED, FAILED, TERMINATED, ...); 1 otherwise.
export PATH=~/miniconda3/envs/research-training/bin:$PATH
for j in "$@"; do
  s=$(timeout 60 anyscale job status --id "$j" 2>/dev/null | grep -m1 -iE "^ *state:" | awk '{print $2}')
  case "$s" in SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES|BROKEN) ;; *) exit 1 ;; esac
done
exit 0
