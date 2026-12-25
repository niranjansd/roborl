#!/usr/bin/env bash
# Scripted demos for behaviour cloning: the 1st-place solution's privileged controllers (RoboEvalSolution @ 05b530d,
# src/roboeval_solution/sim/scripted_*.py; they read the simulator's true object poses), run by its own
# scripts/rollout.py --scripted ... --store-success-only (only full-progress episodes with no self-collision and no slip
# are kept), recorded with the three cameras our policy reads, encoded with the frozen micro16 VLM into feature-cache
# dirs (vla/cache_stores.py) that train.py --extra-cache reads next to the demos.
#
#   .venv/bin/python anyscale/submit.py vla-scripted-gen --instance g6.xlarge --hours 4 \
#       --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv,pillow \
#       -- bash anyscale/jobs/scripted_gen.sh <run name> [episodes per task=205]
#
# Output:
#   $ROBORL_S3/vla/cache/v1_micro16_scripted/<Family>PositionAndOrientation/   cache dir per family (meta.json last =
#                                                    complete; meta source "scripted", shift 0, the stores it came from)
#   $ROBORL_S3/vla/scripted/<run>/<Family>/          rollout.py's run dir: stores/ (arrays + JPEG images), episodes.jsonl,
#                                                    summary.json, args.json
#   $ROBORL_S3/vla/scripted/<run>/{summary.json,logs/}
#   $ROBORL_S3/vla/eval/<run>_harness/               the 1-episode stub evaluation that set up the simulator (below)
#
# Stages: setup = eval_vla.sh's own, unchanged: a stub-policy evaluation of one LiftTray episode, RECORD=0 (apt GL
# libraries, RoboEvalSolution @ 05b530d + patches, .venv-sim, the EGL check); its checkout is then reused, as
# eval_many.sh does. Then per family, in TASK_FAMILIES order (family id 0..7): rollout.py --scripted with seeds
# 3,000,000 + family id x 100,000 + 0..N-1 (never our evaluation scenes, 100,000 + task x 100,000 + 0..79, or the RL
# collects, 2,000,000+); the family's encoding and upload run in the background while the next family's rollouts run.
# A family whose cache meta.json is already on S3 is skipped, so a re-run resumes. A failed family does not stop the
# others; the job exits non-zero if any failed.
#
# Env: WORKERS (3: rollout.py processes, one env each), GPUS (0: EGL device; "" = no device id, e.g. local CPU EGL),
#   FAMILIES (all 8, space-separated, for tests), CACHE (vla/cache/v1_micro16_scripted, under $ROBORL_S3), VARIANT
#   (micro16), ENC_BATCH (48 frames x 3 cameras per encoder batch), RES_DIR (an existing RoboEvalSolution checkout at
#   05b530d with .venv-sim: skips the setup; local tests, with ROBORL_S3=file:///abs/dir and SMOKE=1, which passes
#   --smoke to cache_stores.py: GPU capped at 1/4).
set -uo pipefail
USAGE="usage: scripted_gen.sh <run name> [episodes per task=205]"
RUN=${1:?$USAGE}
EPISODES=${2:-205}
WORKERS=${WORKERS:-3}
GPUS=${GPUS-0}
FAMILIES=${FAMILIES:-"LiftPot LiftTray StackTwoBlocks StackSingleBookShelf CubeHandover PackBox PickSingleBookFromTable RotateValve"}
CACHE=${CACHE:-vla/cache/v1_micro16_scripted}
VARIANT=${VARIANT:-micro16}
ENC_BATCH=${ENC_BATCH:-48}
SMOKE=${SMOKE:-0}
SEED0=3000000
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
S3U=(python "$ROOT/anyscale/jobs/s3util.py")
[[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || { echo "run name must match [A-Za-z0-9._-]+"; exit 2; }
[[ $EPISODES =~ ^[0-9]+$ && $EPISODES -ge 1 ]] || { echo "episodes must be a positive integer"; exit 2; }
[[ ${ROBORL_S3:-} == s3://* || ( -n ${RES_DIR:-} && ${ROBORL_S3:-} == file://* ) ]] || { echo "ROBORL_S3 unset"; exit 2; }
S3=${ROBORL_S3%/}
DEST=$S3/vla/scripted/$RUN
T_START=$(date +%s)
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [scripted_gen] $*"; }

# family -> scripted policy (RoboEvalSolution sim/scripted.py POLICIES) and family id (action_repr.TASK_TO_ID)
policy_of() { case $1 in LiftPot) echo liftpot;; LiftTray) echo lifttray;; StackTwoBlocks) echo stack;;
  StackSingleBookShelf) echo shelfbook;; CubeHandover) echo cubehandover;; PackBox) echo packbox;;
  PickSingleBookFromTable) echo pickbook;; RotateValve) echo rotatevalve;; *) return 1;; esac; }
id_of() { python -c "import sys; sys.path.insert(0, '$ROOT'); from vla.action_repr import TASK_TO_ID; print(TASK_TO_ID['$1'])"; }

WORK=""
for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
  if mkdir -p "$d/roborl_eval" 2>/dev/null && [ -w "$d/roborl_eval" ]; then WORK=$d/roborl_eval; break; fi
done
[ -n "$WORK" ] || { echo "no writable scratch dir"; exit 1; }
OUT=$WORK/scripted/$RUN
mkdir -p "$OUT/logs"
exec > >(tee -a "$OUT/logs/scripted_gen.log") 2>&1
export HF_HOME=$WORK/hf HF_HUB_DISABLE_PROGRESS_BARS=1
log "run $RUN | $EPISODES episodes per task | families: $FAMILIES | workers $WORKERS | gpus '${GPUS}' | cache $S3/$CACHE"
log "roborl $ROOT (commit ${GIT_COMMIT:-?}) | scratch $OUT | $(nproc) vCPU (nproc) | $(python -V 2>&1)"
df -h "$WORK" 2>/dev/null | tail -n 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || log "no nvidia-smi"
on_exit() {
  local rc=$?
  set +e
  log "exit $rc after $(( $(date +%s) - T_START )) s"
  "${S3U[@]}" upload "$OUT/logs" "$DEST/logs" >/dev/null
}
trap on_exit EXIT
"${S3U[@]}" exists "$DEST/summary.json" && { log "$DEST/summary.json exists: pick another run name"; exit 2; }

PYI=-I  # our scripts run isolated unless the job's packages only import without it (as eval_vla.sh decides)
if ! python -I -c "import torch, transformers, boto3, PIL, numpy" 2>/dev/null; then
  python -c "import torch, transformers, boto3, PIL, numpy" || { log "the job's pip list is missing packages"; exit 1; }
  PYI=""
fi

# ── setup: eval_vla.sh's stages, unchanged (a 1-episode stub evaluation), then reuse its checkout ─────────────────
if [ -n "${RES_DIR:-}" ]; then
  RES=$RES_DIR
  log "RES_DIR=$RES: setup skipped"
else
  log "setup: eval_vla.sh stub ${RUN}_harness (1 LiftTray episode, RECORD=0)"
  if ! RECORD=0 TASKS=LiftTray ROLLOUT_MAX_MIN=20 bash "$ROOT/anyscale/jobs/eval_vla.sh" stub "${RUN}_harness" 1 \
      > "$OUT/logs/harness.log" 2>&1; then
    tail -n 40 "$OUT/logs/harness.log"; log "setup failed"; exit 1
  fi
  grep -h "EGL renderer\|sim env ok" "$OUT/logs/harness.log" || true
  RES=""
  for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
    if [ -x "$d/roborl_eval/RoboEvalSolution/.venv-sim/bin/python" ]; then RES=$d/roborl_eval/RoboEvalSolution; break; fi
  done
  [ -n "$RES" ] || { log "no RoboEvalSolution checkout after the setup"; exit 1; }
fi
[[ $(git -C "$RES" rev-parse HEAD) == 05b530d* ]] || { log "$RES is not at 05b530d"; exit 1; }
SIMPY=$RES/.venv-sim/bin/python
log "simulator: $RES"

# ── per family: scripted rollouts, then (in the background) encode + upload ─────────────────────────────────────
ENC_PIDS=() ENC_FAM=() FAILED=()
encode_family() {  # $1 family; the run dir $OUT/$1 holds stores/w*/
  local fam=$1 var=${1}PositionAndOrientation stores=()
  for s in "$OUT/$fam"/stores/w*/; do stores+=(--store "${s%/}"); done
  [ "${#stores[@]}" -gt 0 ] || { log "$fam: no stores"; return 1; }
  # shellcheck disable=SC2046
  python $PYI "$ROOT/vla/cache_stores.py" --variant "$VARIANT" --batch "$ENC_BATCH" "${stores[@]}" \
    --out "$S3/$CACHE/$var" $([ "$SMOKE" = 1 ] && echo --smoke) > "$OUT/logs/encode_$fam.log" 2>&1 \
    || { tail -n 30 "$OUT/logs/encode_$fam.log"; return 1; }
  tail -n 2 "$OUT/logs/encode_$fam.log"
  # the raw run (stores with their JPEG images, episodes.jsonl): kept for re-encoding (e.g. another backbone)
  "${S3U[@]}" upload "$OUT/$fam" "$DEST/$fam" >/dev/null && rm -rf "$OUT/$fam/stores"
}
SUMMARY=$OUT/families.jsonl
: > "$SUMMARY"
for fam in $FAMILIES; do
  pol=$(policy_of "$fam") || { log "unknown family $fam"; FAILED+=("$fam"); continue; }
  fid=$(id_of "$fam")
  if "${S3U[@]}" exists "$S3/$CACHE/${fam}PositionAndOrientation/meta.json"; then
    log "$fam: cache already on S3, skipped"; continue
  fi
  seed=$(( SEED0 + fid * 100000 ))
  log "$fam ($pol, id $fid): $EPISODES episodes from seed $seed"
  rm -rf "${OUT:?}/$fam"
  t0=$(date +%s)
  (cd "$RES" && MUJOCO_GL=egl "$SIMPY" scripts/rollout.py --scripted "$pol" --tasks "$fam" \
      --episodes-per-task "$EPISODES" --seed-start "$seed" --workers "$WORKERS" --envs-per-worker 1 --env-cache 1 \
      --gpus "$GPUS" --record --store-success-only --record-cameras head left_wrist right_wrist \
      --out "$OUT/$fam") > "$OUT/logs/rollout_$fam.log" 2>&1
  rc=$?
  tail -n 4 "$OUT/logs/rollout_$fam.log"
  python - "$OUT/$fam/episodes.jsonl" "$fam" "$rc" "$(( $(date +%s) - t0 ))" "$EPISODES" >> "$SUMMARY" <<'EOF' || true
import json, sys
f, fam, rc, sec, req = sys.argv[1:]
E = [json.loads(l) for l in open(f)] if __import__("os").path.exists(f) else []
kept = [e for e in E if "store" in e]
print(json.dumps({"family": fam, "rollout_exit": int(rc), "seconds": int(sec), "requested": int(req), "episodes": len(E),
                  "success": sum(e.get("success", False) for e in E), "stored": len(kept),
                  "stored_steps": sum(e["steps"] for e in kept)}))
EOF
  tail -n 1 "$SUMMARY"
  if [ "$rc" != 0 ]; then log "$fam: rollout.py exit $rc"; FAILED+=("$fam"); continue; fi
  # one encoder at a time: wait for the previous family's before starting this one's
  if [ "${#ENC_PIDS[@]}" -gt 0 ]; then
    wait "${ENC_PIDS[-1]}" || FAILED+=("${ENC_FAM[-1]} (encode)")
  fi
  encode_family "$fam" &
  ENC_PIDS+=($!) ENC_FAM+=("$fam")
  log "$fam: rollouts done in $(( $(date +%s) - t0 )) s; encoding in the background (pid $!)"
done
if [ "${#ENC_PIDS[@]}" -gt 0 ]; then wait "${ENC_PIDS[-1]}" || FAILED+=("${ENC_FAM[-1]} (encode)"); fi

python - "$SUMMARY" "$OUT/summary.json" "$RUN" "$EPISODES" "$SEED0" "${FAILED[*]:-}" <<'EOF'
import json, sys
fam, out, run, eps, seed0, failed = sys.argv[1:]
F = [json.loads(l) for l in open(fam) if l.strip()]
json.dump({"run": run, "episodes_requested_per_task": int(eps), "seed_start": int(seed0),
           "seeds": "seed_start + family id x 100000 + 0..N-1", "families": F,
           "stored": sum(f["stored"] for f in F), "stored_steps": sum(f["stored_steps"] for f in F),
           "failed": failed.split() if failed else []}, open(out, "w"), indent=1)
print(open(out).read())
EOF
"${S3U[@]}" upload "$OUT/summary.json" "$DEST/summary.json" >/dev/null
if [ "${#FAILED[@]}" -gt 0 ]; then log "FAILED: ${FAILED[*]}"; exit 1; fi
log "all families done in $(( $(date +%s) - T_START )) s"
