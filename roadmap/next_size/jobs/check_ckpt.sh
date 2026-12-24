#!/usr/bin/env bash
# exit 0 when micro16_12M_cos/<ckpt> has expert.pt and config.json on S3, or when the training job has ended (any state)
cd ~/code/learnrl/roborl || exit 1
set -a; . ./.env; set +a
L=$(timeout 60 aws --profile "$ROBORL_AWS_PROFILE" s3 ls "${ROBORL_S3%/}/vla/runs/micro16_12M_cos/$1/" 2>/dev/null)
echo "$L" | grep -q "expert.pt" && echo "$L" | grep -q "config.json" && exit 0
timeout 60 anyscale job status --id <prodjob id> 2>/dev/null | grep -qE "^state: (SUCCEEDED|FAILED|TERMINATED|ERRORED)" && exit 0
exit 1
