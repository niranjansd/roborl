#!/usr/bin/env bash
# Train a small VLA run (nano by default; --variant micro16 passes through to train.py), then evaluate its final
# checkpoint in the simulator, on the same Anyscale node.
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
#            [flags]     passed to vla/train.py unchanged (e.g. --sampler winner, --ckpt-at 1e6,2e6, --horizon 10). With
#                        --ema, the EMA checkpoint is scored too, as <run name>_ema_eval<episodes> (~45 min more: add 1 h
#                        to --hours)
# Optional env (submit.py --env KEY=VALUE):
#   EVAL_REPLANS  "8" (default): one evaluation at replan 8, named <run name>_eval<episodes> as always. A list, e.g.
#                 "10 2", scores the final checkpoint once per value, one after the other on this node, named
#                 <run name>_eval<episodes>_k<replan> (_k10, _k2); the later ones reuse the simulator checkout and
#                 venv the first one built (RES_DIR). Every value must be <= the chunk length (train.py --horizon, 30
#                 by default): checked before training starts. An item "k:M" caps that evaluation's rollouts at M
#                 minutes (eval_vla.sh ROLLOUT_MAX_MIN); without ":M" the cap is ROLLOUT_MAX_MIN x max(1, 8 / k)
#                 when ROLLOUT_MAX_MIN is set (it is then the replan-8 cap), else eval_vla.sh's default for that
#                 replan. Below replan 8 an evaluation takes ~8/k times as long as at 8 (one policy call per k actions,
#                 and the server answers ~5-6 calls/s): ~2.5-3 h at k = 2, ~5-6 h at k = 1 for 320 episodes of a 1M
#                 model, against ~45 min at 8.
#   TRAIN         1 (default); 0 skips training and only scores the run's final checkpoint (same arguments), e.g. to
#                 redo the evaluations of a run whose job ran out of time after training.
#   Everything else (ROLLOUT_MAX_MIN, RECORD, NOISE_TEMP, ...) is eval_vla.sh's and applies to every evaluation.
# An evaluation that fails does not stop the next one; the job then exits non-zero.
set -Eeuo pipefail
USAGE="usage: train_eval.sh <run name> <samples> <episodes per task> [train.py flags...]"
NAME=${1:?$USAGE}
SAMPLES=${2:?$USAGE}
EPISODES=${3:?$USAGE}
shift 3
cd "$(dirname "$0")/../.."
EVAL_REPLANS=${EVAL_REPLANS:-8}
TRAIN=${TRAIN:-1}
# the chunk length train.py will use (its --horizon, default 30): a replan it cannot serve is refused before training
H=$(python -c "import sys
a, h = sys.argv[1:], 30
for i, x in enumerate(a):
    if x == '--horizon': h = int(a[i + 1])
    elif x.startswith('--horizon='): h = int(x.split('=', 1)[1])
print(h)" "$@")
REPLANS=() CAPS=() PLAN=""
for item in $EVAL_REPLANS; do
  [[ $item =~ ^([0-9]+)(:([0-9]+))?$ ]] || { echo "EVAL_REPLANS item '$item' is not k or k:minutes" >&2; exit 2; }
  k=$(( 10#${BASH_REMATCH[1]} )) cap=${BASH_REMATCH[3]}
  if [ "$k" -lt 1 ] || [ "$k" -gt "$H" ]; then echo "EVAL_REPLANS: replan $k is not in 1..$H (the chunk length)" >&2; exit 2; fi
  if [ -z "$cap" ] && [ -n "${ROLLOUT_MAX_MIN:-}" ]; then cap=$(( k >= 8 ? ROLLOUT_MAX_MIN : (ROLLOUT_MAX_MIN * 8 + k - 1) / k )); fi
  REPLANS+=("$k") CAPS+=("$cap") PLAN+=" k=$k (rollout cap: ${cap:+$cap min}${cap:-eval_vla.sh default})"
done
[ "${#REPLANS[@]}" -ge 1 ] || { echo "EVAL_REPLANS is empty" >&2; exit 2; }
SINGLE8=0; [ "$(echo $EVAL_REPLANS)" = 8 ] && SINGLE8=1  # the default: one evaluation at replan 8, the old name
echo "$(date -u +%FT%TZ) $NAME: chunk length H = $H; evaluations:$PLAN"
if [ "$TRAIN" = 1 ]; then
  echo "$(date -u +%FT%TZ) train $NAME: $SAMPLES samples, flags: $*"
  python vla/train.py --name "$NAME" --samples "$SAMPLES" "$@"
else
  echo "$(date -u +%FT%TZ) TRAIN=$TRAIN: no training, scoring the existing run $NAME"
fi
CKPT=$(python -c "import math,sys; s=float(sys.argv[1]); b=64
for i,x in enumerate(sys.argv[2:]):
    if x=='--batch': b=int(sys.argv[2:][i+1])
print(f'ckpt_{math.ceil(s/b)*b//1000:06d}k')" "$SAMPLES" "$@")
# the training cache (~92 GB for nano, ~152 GB for micro16, on the local disk) is no longer needed by the evaluation
rm -rf /mnt/local_storage/vla_cache_* 2>/dev/null || true

find_res() {  # the RoboEvalSolution checkout + .venv-sim that an earlier evaluation of this job built (eval_vla.sh WORK)
  for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
    if [ -x "$d/roborl_eval/RoboEvalSolution/.venv-sim/bin/python" ]; then echo "$d/roborl_eval/RoboEvalSolution"; return; fi
  done
}
FAILED=()
N_EVAL=0
run_eval() {  # <checkpoint dir name> <evaluation run name> <replan> <rollout cap in minutes, or "">
  local res="" envs=() args=("$ROBORL_S3/vla/runs/$NAME/$1/" "$2" "$EPISODES")
  # the later evaluations reuse the checkout + venv (RES_DIR skips eval_vla.sh's apt/clone/venv stages)
  if [ "$N_EVAL" -gt 0 ]; then res=$(find_res); fi
  N_EVAL=$(( N_EVAL + 1 ))
  if [ -n "$res" ]; then envs+=("RES_DIR=$res"); fi
  if [ -n "$4" ]; then envs+=("ROLLOUT_MAX_MIN=$4"); fi
  if [ "$SINGLE8" = 0 ]; then args+=("$3"); fi
  echo "$(date -u +%FT%TZ) evaluate $1 as $2: replan $3, $EPISODES episodes per task${4:+, rollout cap $4 min}${res:+, reusing $res}"
  if ! env "${envs[@]}" bash anyscale/jobs/eval_vla.sh "${args[@]}"; then
    echo "$(date -u +%FT%TZ) evaluation $2 FAILED (going on with the next one)"
    FAILED+=("$2")
  fi
}
# with train.py --ema the EMA weights were saved as ${CKPT}_ema/: scored too, on the same scenes
SUFFIXES=("")
if [[ " $* " == *" --ema "* ]]; then SUFFIXES+=("_ema"); fi
for sfx in "${SUFFIXES[@]}"; do
  for i in "${!REPLANS[@]}"; do
    if [ "$SINGLE8" = 1 ]; then ev=${NAME}${sfx}_eval${EPISODES}; else ev=${NAME}${sfx}_eval${EPISODES}_k${REPLANS[$i]}; fi
    run_eval "${CKPT}${sfx}" "$ev" "${REPLANS[$i]}" "${CAPS[$i]}"
  done
done
if [ "${#FAILED[@]}" -gt 0 ]; then echo "$(date -u +%FT%TZ) FAILED: ${FAILED[*]}"; exit 1; fi
echo "$(date -u +%FT%TZ) $N_EVAL evaluation(s) of $NAME done"
