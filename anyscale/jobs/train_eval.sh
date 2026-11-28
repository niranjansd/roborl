#!/usr/bin/env bash
# Train a nano VLA run, then evaluate its final checkpoint in the simulator, on the same Anyscale node.
# One node instead of two saves a node start-up and keeps a lever-study arm to a single submission.
#
#   .venv/bin/python anyscale/submit.py vla-arm --instance g6.xlarge --hours 3 \
#       --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
#       --env ROLLOUT_MAX_MIN=95 \
#       -- bash anyscale/jobs/train_eval.sh <run name> <samples> <episodes per task> [train.py flags...]
#
# Arguments: <run name>  the training run; checkpoints go to $ROBORL_S3/vla/runs/<run name>/, the evaluation of the
#                        final checkpoint to $ROBORL_S3/vla/eval/<run name>_eval<episodes>/
#            <samples>   training samples drawn in total (e.g. 1e6); the learning-rate schedule spans exactly this
#            <episodes>  per task for the sim evaluation (40 -> 320 episodes; the first 20 seeds per task are the
#                        pilot's 160 scenes, so arms pair with nano_bc1 seed by seed)
#            [flags]     passed to vla/train.py unchanged (e.g. --sampler winner, --ckpt-at 1e6,2e6). With --ema, the
#                        EMA checkpoint is scored too, as <run name>_ema_eval<episodes> (~45 min more: add 1 h to --hours)
set -Eeuo pipefail
USAGE="usage: train_eval.sh <run name> <samples> <episodes per task> [train.py flags...]"
NAME=${1:?$USAGE}
SAMPLES=${2:?$USAGE}
EPISODES=${3:?$USAGE}
shift 3
cd "$(dirname "$0")/../.."
echo "$(date -u +%FT%TZ) train $NAME: $SAMPLES samples, flags: $*"
python vla/train.py --name "$NAME" --samples "$SAMPLES" "$@"
CKPT=$(python -c "import math,sys; s=float(sys.argv[1]); b=64
for i,x in enumerate(sys.argv[2:]):
    if x=='--batch': b=int(sys.argv[2:][i+1])
print(f'ckpt_{math.ceil(s/b)*b//1000:06d}k')" "$SAMPLES" "$@")
echo "$(date -u +%FT%TZ) evaluate $CKPT on $EPISODES episodes per task"
# the training cache (~92 GB on the local disk) is no longer needed by the evaluation
rm -rf /mnt/local_storage/vla_cache_* 2>/dev/null || true
bash anyscale/jobs/eval_vla.sh "$ROBORL_S3/vla/runs/$NAME/$CKPT/" "${NAME}_eval${EPISODES}" "$EPISODES"
# with train.py --ema, the EMA weights were saved as ${CKPT}_ema/: score them on the same scenes, reusing the simulator
# checkout and venv the first evaluation built (RES_DIR skips the apt/clone/venv stages)
if [[ " $* " == *" --ema "* ]]; then
  RES=""
  for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
    if [ -x "$d/roborl_eval/RoboEvalSolution/.venv-sim/bin/python" ]; then RES=$d/roborl_eval/RoboEvalSolution; break; fi
  done
  echo "$(date -u +%FT%TZ) evaluate ${CKPT}_ema (EMA weights) on $EPISODES episodes per task${RES:+, reusing $RES}"
  RES_DIR=$RES bash anyscale/jobs/eval_vla.sh "$ROBORL_S3/vla/runs/$NAME/${CKPT}_ema/" "${NAME}_ema_eval${EPISODES}" \
    "$EPISODES"
fi
