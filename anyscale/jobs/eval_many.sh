#!/usr/bin/env bash
# Score several checkpoints back to back on one Anyscale node: one start-up instead of one per checkpoint. Each eval is
# exactly eval_vla.sh's (same scenes, settings and uploads); the first one sets up the simulator, the later ones reuse it
# (RES_DIR, as train_eval.sh's EMA eval does). A failed eval does not stop the others; the job fails if any failed.
#
#   .venv/bin/python anyscale/submit.py vla-eval-many --instance g6.xlarge --hours 5 --pip $PIP \
#       -- bash anyscale/jobs/eval_many.sh <episodes per task> <s3 ckpt uri>=<run name> [<s3 ckpt uri>=<run name> ...]
#
# Optional env: everything eval_vla.sh reads (it applies to every eval here), and REPLAN (actions executed per policy
# call, default 8). Budget the job's --hours as the sum of the evals (~40-50 min each at replan 8 for 320 episodes).
set -uo pipefail

USAGE="usage: eval_many.sh <episodes per task> <s3 ckpt uri>=<run name> [...]"
EPISODES=${1:?$USAGE}
shift
[ $# -ge 1 ] || { echo "$USAGE"; exit 2; }
REPLAN=${REPLAN:-8}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

n=$#
fails=0
i=0
for pair in "$@"; do
  i=$((i + 1))
  CK=${pair%%=*}
  NAME=${pair#*=}
  if [[ $CK != s3://* || -z $NAME || $NAME == "$pair" ]]; then
    echo "bad argument '$pair' (want <s3 ckpt uri>=<run name>)"
    fails=$((fails + 1))
    continue
  fi
  RES=""
  if [ "$i" -gt 1 ]; then
    for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
      if [ -x "$d/roborl_eval/RoboEvalSolution/.venv-sim/bin/python" ]; then RES=$d/roborl_eval/RoboEvalSolution; break; fi
    done
  fi
  echo "$(date -u +%FT%TZ) eval $i/$n: $NAME, replan $REPLAN${RES:+, reusing $RES}"
  if RES_DIR=$RES bash anyscale/jobs/eval_vla.sh "$CK" "$NAME" "$EPISODES" "$REPLAN"; then
    echo "$(date -u +%FT%TZ) eval $i/$n: $NAME done"
  else
    fails=$((fails + 1))
    echo "$(date -u +%FT%TZ) eval $i/$n: $NAME FAILED"
  fi
done
echo "$(date -u +%FT%TZ) $((n - fails))/$n evals succeeded"
[ "$fails" -eq 0 ]
