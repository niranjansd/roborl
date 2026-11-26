#!/bin/bash
# Exit 0 when an Anyscale job has reached a terminal state (any of them), else 1. Usage: job_done.sh <job id>
cd "$(dirname "$0")/../.." || exit 1
st=$(timeout 90 .venv/bin/anyscale job status --id "$1" 2>/dev/null | grep -m1 -E "^state:" | awk '{print $2}')
echo "$1: ${st:-unknown}"
case "$st" in SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES) exit 0;; *) exit 1;; esac
