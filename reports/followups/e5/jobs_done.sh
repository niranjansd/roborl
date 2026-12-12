#!/usr/bin/env bash
# Exit 0 when every named Anyscale job has ended (SUCCEEDED) or any one has failed; 1 while any is still going.
#   bash reports/followups/e5/jobs_done.sh <prodjob id> [...]
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
n=0
for j in "$@"; do
  s=$(timeout 60 .venv/bin/anyscale job status --id "$j" 2>/dev/null | awk '/^state:/{print $2}')
  case "$s" in FAILED|ERRORED|TERMINATED|BROKEN) echo "$j $s"; exit 0;; SUCCEEDED) n=$((n + 1));; esac
done
[ "$n" = "$#" ]
