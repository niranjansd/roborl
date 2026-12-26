#!/usr/bin/env bash
# Exits 0 when the scripted generation is over: all 8 cache dirs complete on S3 (meta.json written last), or the job
# ended without them (then prints its state: inspect, rerun resumes per family). Exits 1 while it is still running.
# usage: check_scripted_gen.sh [job id = <prodjob id>]
JOB=${1:-<prodjob id>}
export PATH=~/miniconda3/envs/research-training/bin:$PATH
cd ~/code/learnrl/roborl || exit 1
set -a; . ./.env; set +a
N=$(aws --profile "$ROBORL_AWS_PROFILE" s3 ls "${ROBORL_S3%/}/vla/cache/v1_micro16_scripted/" --recursive 2>/dev/null | grep -c '/meta.json$')
if [ "$N" -ge 8 ]; then echo "scripted cache complete: $N of 8 dirs"; exit 0; fi
ST=$(timeout 90 anyscale job status --id "$JOB" 2>/dev/null | grep -m1 '^state:' | awk '{print $2}')
case $ST in SUCCEEDED|FAILED|TERMINATED|ERRORED|OUT_OF_RETRIES) echo "job $ST with $N of 8 cache dirs"; exit 0;; esac
echo "running ($ST): $N of 8 cache dirs"; exit 1
