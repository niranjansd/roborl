#!/usr/bin/env bash
# One round of advantage-conditioned RL (RoboEvalSolution's recipe, small) on one Anyscale L4 node: prepare the newest
# collect's frames, fit the value model and the score-exact advantages over the pool, fine-tune the policy with the
# advantage token. The collects themselves are eval_vla.sh runs with UPLOAD_STORE_IMAGES=1 (see
# ~/data/learnrl/reports/roadmap/winner_small/jobs/submit_collect.sh); the evaluations of the result are eval_vla.sh
# runs with CFG_SCALE set.
#
#   .venv/bin/python anyscale/submit.py vla-rl-r1 --instance g6.xlarge --hours 5 \
#       --pip torch==2.9.0,transformers==4.57.1,scipy,boto3,pillow \
#       -- bash anyscale/jobs/rl_round.sh <round K> <experiment> <init ckpt s3 uri> <run name> <collect>[,<collect>...]
#
# Arguments: <round K>      1, 2, 3 ... (seeds the value folds and the score-weight bootstrap; a label in the records)
#            <experiment>   name of the RL experiment: its score weights carry over between rounds in
#                           $ROBORL_S3/vla/rl/<experiment>/state/, its advantages go to .../round_<K>/
#            <init ckpt>    s3:// checkpoint dir to start from (round 1: the BC model; later: the previous round's)
#            <run name>     checkpoints go to $ROBORL_S3/vla/runs/<run name>/ckpt_<samples>k/ (vla/train_rl.py)
#            <collects>     eval run names under $ROBORL_S3/vla/eval/, oldest first; the last is the newest (this
#                           round's): its frames are encoded here unless $ROBORL_S3/vla/rl/cache/<collect>/ exists
# Optional env: SAMPLES (1e6), LR (3e-5), STRIDE (3; every 3rd frame of each episode trains the policy, all frames
#   train the value), FOLDS (4), VALUE_STEPS (3000), DEMO_WEIGHT (0.5), EXTRA_TRAIN_ARGS (more vla/train_rl.py flags).
#   Home-PC test of the whole script on real S3 and tiny data: SMOKE=1 DEMO_CACHE=<local micro16 cache> (every python
#   step gets --smoke: <1/4 of the GPU, a few training steps; nothing is downloaded for the demos).
#
# Stages: node -> scorer (RoboEvalSolution @ 05b530d + its RoboEval submodule: score_reward.py and the human reference;
# no simulator) -> prep (vla/rl_prep.py for each collect not yet prepared) -> fetch (stores' scorer arrays, pooled
# tokens, policy caches; checks the disk first) -> advantages (vla/advantages.py) -> train (vla/train_rl.py, which also
# fetches the 152 GB demo cache) -> upload. Disk (g6.xlarge: ~227 GB free): demo cache 152 GB + ~16-17 GB per collect at
# stride 3, so a 3-collect pool fits with ~25 GB to spare; STRIDE 2 would not.
# Time at 640 episodes per collect: prep ~1 h (all ~135k frames through the vision encoder), value + advantages
# ~10-15 min, demo cache ~13 min, training ~1.8 h per 1M samples (~150 samples/s) -> ~3.5 h, ~$3.5; later rounds
# re-encode only the newest collect.
set -Eeuo pipefail
USAGE="usage: rl_round.sh <round K> <experiment> <init ckpt s3 uri> <run name> <collect>[,<collect>...]"
K=${1:?$USAGE}; EXP=${2:?$USAGE}; INIT=${3:?$USAGE}; NAME=${4:?$USAGE}; POOL=${5:?$USAGE}
SAMPLES=${SAMPLES:-1e6}; LR=${LR:-3e-5}; STRIDE=${STRIDE:-3}; FOLDS=${FOLDS:-4}; VALUE_STEPS=${VALUE_STEPS:-3000}
DEMO_WEIGHT=${DEMO_WEIGHT:-0.5}; EXTRA_TRAIN_ARGS=${EXTRA_TRAIN_ARGS:-}; DEMO_CACHE=${DEMO_CACHE:-s3}
SMOKE=${SMOKE:-0}; SM=(); if [ "$SMOKE" = 1 ]; then SM=(--smoke); fi
RES_URL=https://github.com/IliaLarchenko/RoboEvalSolution.git
RES_COMMIT=05b530d
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
[[ $K =~ ^[0-9]+$ ]] || { echo "round must be an integer"; exit 2; }
[[ $INIT == s3://* ]] || { echo "init checkpoint must be an s3:// URI"; exit 2; }
[[ $NAME =~ ^[A-Za-z0-9._-]+$ && $EXP =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad run or experiment name"; exit 2; }
[[ ${ROBORL_S3:-} == s3://* ]] || { echo "ROBORL_S3 is not set (submit.py sets it)"; exit 2; }
IFS=, read -r -a COLLECTS <<< "$POOL"
S3=${ROBORL_S3%/}
RL=$S3/vla/rl/$EXP
WORK=""
for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
  if mkdir -p "$d/rl_round" 2>/dev/null && [ -w "$d/rl_round" ]; then WORK=$d/rl_round/$NAME; break; fi
done
rm -rf "$WORK"; mkdir -p "$WORK/logs"
exec > >(tee -a "$WORK/logs/rl_round.log") 2>&1
T0=$(date +%s); STAGE=args
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [$STAGE] $*"; }
stage() { STAGE=$1; log "==== $1 (t+$(( $(date +%s) - T0 ))s)"; }
S3U=(python "$ROOT/anyscale/jobs/s3util.py")
s3_file() {  # exit 0 if the object exists (s3util.py exists tests a prefix, i.e. a "directory")
  python -c "import sys, boto3; b, _, k = sys.argv[1][5:].partition('/'); \
r = boto3.client('s3').list_objects_v2(Bucket=b, Prefix=k, MaxKeys=5); \
sys.exit(0 if any(o['Key'] == k for o in r.get('Contents', [])) else 1)" "$1"
}
on_exit() {
  local rc=$?
  set +e
  log "exit $rc after $(( $(date +%s) - T0 )) s"
  "${S3U[@]}" upload "$WORK/logs" "$S3/vla/runs/$NAME/logs" >/dev/null 2>&1
}
trap on_exit EXIT
trap 'log "FAILED: line $LINENO: $BASH_COMMAND"' ERR

stage node
log "round $K | experiment $EXP | init $INIT | run $NAME | pool ${COLLECTS[*]} | samples $SAMPLES lr $LR stride $STRIDE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
df -h "$WORK" | tail -1
if s3_file "$S3/vla/runs/$NAME/rl_info.json"; then log "ERROR: run $NAME already finished"; exit 1; fi

stage scorer
RES=$WORK/RoboEvalSolution
for attempt in 1 2 3; do
  if git clone -q "$RES_URL" "$RES" && git -C "$RES" checkout -q "$RES_COMMIT" \
      && git -C "$RES" submodule update -q --init RoboEval; then break; fi
  [ "$attempt" = 3 ] && { log "ERROR: clone failed"; exit 1; }
  rm -rf "$RES"; sleep 20
done
test -f "$RES/RoboEval/roboeval/challenge/human_reference.json"
test -f "$RES/src/roboeval_solution/data/score_reward.py"

stage prep
for c in "${COLLECTS[@]}"; do
  "${S3U[@]}" exists "$S3/vla/eval/$c/stores" || { log "ERROR: no stores for collect $c"; exit 1; }
  python vla/rl_prep.py --collect "$c" --stride "$STRIDE" "${SM[@]}"
done

stage fetch
python - "$S3" "$DEMO_CACHE" "$WORK" "${COLLECTS[@]}" <<'EOF'
import shutil, sys
import boto3
s3_root, demo, work, *collects = sys.argv[1:]
b, root = s3_root[5:].split("/", 1)
s3 = boto3.client("s3")
def size(prefix):
    n = 0
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=b, Prefix=prefix):
        n += sum(o["Size"] for o in page.get("Contents", []))
    return n
need = sum(size(f"{root}/vla/rl/cache/{c}/") for c in collects) + (size(f"{root}/vla/cache/v1_micro16/")
                                                                    if demo == "s3" else 0)
free = shutil.disk_usage(work).free
print(f"disk: need {need / 1e9:.0f} GB (pooled + policy caches of {len(collects)} collects + demo cache), "
      f"free {free / 1e9:.0f} GB", flush=True)
if need > 0.95 * free:
    sys.exit("not enough local disk for this pool: drop the oldest collect or raise STRIDE")
EOF
for c in "${COLLECTS[@]}"; do
  python - "$S3/vla/eval/$c/stores" "$WORK/stores/$c" <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, ".")
from vla.rl_prep import download
download(sys.argv[1], Path(sys.argv[2]), exclude_images=True)
EOF
  "${S3U[@]}" download "$S3/vla/rl/cache/$c/pooled" "$WORK/pooled/$c"
  "${S3U[@]}" download "$S3/vla/rl/cache/$c/policy" "$WORK/policy/$c"
done
mkdir -p "$WORK/state"
if s3_file "$RL/state/score_weights.jsonl"; then
  "${S3U[@]}" download "$RL/state" "$WORK/state"
  log "score weights from earlier rounds: $(wc -l < "$WORK/state/score_weights.jsonl") line(s)"
fi
df -h "$WORK" | tail -1

stage advantages
SPEC=()
for c in "${COLLECTS[@]}"; do SPEC+=(--collect "$c=$WORK/stores/$c,$WORK/pooled/$c,$WORK/policy/$c"); done
python vla/advantages.py --res "$RES" --state "$WORK/state" --out "$WORK/adv" --round "$K" --folds "$FOLDS" \
  --value-steps "$VALUE_STEPS" "${SPEC[@]}" "${SM[@]}"
"${S3U[@]}" upload "$WORK/adv" "$RL/round_$K"
"${S3U[@]}" upload "$WORK/state" "$RL/state"
"${S3U[@]}" upload "$WORK/adv/advantages_round_$K.json" "$S3/vla/runs/$NAME/advantages_round_$K.json"
rm -rf "$WORK/pooled"

stage train
# shellcheck disable=SC2086  # EXTRA_TRAIN_ARGS is a flag list
python vla/train_rl.py --name "$NAME" --init-from "$INIT" --rollout-root "$WORK/policy" --rollouts "$POOL" \
  --samples "$SAMPLES" --lr "$LR" --demo-weight "$DEMO_WEIGHT" --round "$K" --demo-cache "$DEMO_CACHE" \
  "${SM[@]}" $EXTRA_TRAIN_ARGS
log "done: $S3/vla/runs/$NAME/"
