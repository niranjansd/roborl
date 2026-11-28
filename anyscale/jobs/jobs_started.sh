#!/bin/bash
# Exit 0 when every given Anyscale job has either logged a training step (train_loss=) or reached a terminal state,
# else 1. Prints one line per job. Usage: jobs_started.sh <job id> [...]
cd "$(dirname "$0")/../.." || exit 1
ok=0
for j in "$@"; do
  st=$(timeout 90 .venv/bin/anyscale job status --id "$j" 2>/dev/null | grep -m1 -E "^state:" | awk '{print $2}')
  case "$st" in SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES) echo "$j: $st"; continue;; esac
  n=$(timeout 120 .venv/bin/anyscale job logs --id "$j" 2>/dev/null | grep -c "train_loss=")
  echo "$j: ${st:-unknown}, ${n:-0} training log lines"
  [ "${n:-0}" -gt 0 ] || ok=1
done
exit $ok
