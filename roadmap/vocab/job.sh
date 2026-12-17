#!/usr/bin/env bash
# E1.1 / E1.2 probe on one Anyscale GPU node (roadmap/vocab/probe.py): the frozen action expert only, no simulator.
# Results go to $ROBORL_S3/vla/roadmap/vocab/<run name>/ every UPLOAD_EVERY_MIN minutes and at the end.
#
# Submit from the roborl root (dry run without --submit; cost guards in anyscale/submit.py). JOB_HOURS must equal
# --hours: the probe stops starting new frames RESERVE_MIN before the timeout, so the last upload always runs.
#
#   .venv/bin/python anyscale/submit.py vocab-e11 --instance g6.xlarge --hours 1 --pip torch==2.9.0,boto3 \
#       --env JOB_HOURS=1 -- bash roadmap/vocab/job.sh bench,sample vocab_e11 nano_12M_cos/ckpt_002000k,...
#
# Arguments: <modes>     comma list of probe modes run in order: bench, sample (E1.1), invert (E1.2)
#            <run name>  [A-Za-z0-9._-]+
#            <gens>      comma list of run/ckpt names under $ROBORL_S3/vla/runs/
#            [probe args...] passed to every probe call (e.g. --frames 0,3,6 --iters 40 --batch 256)
# Inputs: $ROBORL_S3/vla/roadmap/vocab/frames48.npz (roadmap/vocab/bundle.py --upload) and the checkpoints.
# Resume: this job's own outputs already under the destination are downloaded first; finished frames are skipped.
# Other jobs' files in the same run folder are never kept or re-uploaded.
# Local glue test: ROBORL_S3=file:///abs/dir DEVICE=cpu ROBORL_WORK=<dir> with tiny probe args.
set -Eeuo pipefail
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

USAGE="usage: job.sh <modes> <run name> <gens> [probe args...]"
MODES=${1:?$USAGE}
RUN=${2:?$USAGE}
GENS=${3:?$USAGE}
shift 3
JOB_HOURS=${JOB_HOURS:-1}
RESERVE_MIN=${RESERVE_MIN:-8}
UPLOAD_EVERY_MIN=${UPLOAD_EVERY_MIN:-5}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
S3U=(python "$ROOT/anyscale/jobs/s3util.py")
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
die() { log "ERROR: $*"; exit 1; }
T_START=$(date +%s)

[[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || die "run name must match [A-Za-z0-9._-]+, got '$RUN'"
[[ ${ROBORL_S3:-} == s3://* || ${ROBORL_S3:-} == file://* ]] || die "ROBORL_S3 is not set (submit.py sets it)"
S3=${ROBORL_S3%/}
DEST=$S3/vla/roadmap/vocab/$RUN
WORK=${ROBORL_WORK:-/tmp/vocab}
OUT=$WORK/out
mkdir -p "$WORK/ckpts" "$OUT"
TAG=$(echo "${MODES}_${GENS%%,*}" | tr '/,' '__')  # per-job log names, so parallel jobs sharing a run don't collide

upload_all() { "${S3U[@]}" upload "$OUT" "$DEST" --exclude '*.part.npz' > /dev/null || log "WARNING: upload failed"; }
on_exit() {
  local rc=$?
  if [[ -n ${UPL_PID:-} ]]; then  # never "kill 0": that signals the whole process group, this handler included
    pkill -P "$UPL_PID" 2> /dev/null || true  # the uploader's sleep, so no orphan holds the job's output open
    kill "$UPL_PID" 2> /dev/null || true
  fi
  echo "{\"exit\": $rc, \"wall_s\": $(( $(date +%s) - T_START )), \"utc\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\"}" \
    > "$OUT/job_status_$TAG.json"
  upload_all
  log "exit $rc; results: $DEST/"
}
trap on_exit EXIT

log "node: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2> /dev/null || echo 'no GPU')"
IFS=, read -ra G <<< "$GENS"
OWN=("probe_$TAG.log" "job_status_$TAG.json")  # this job's files; [[ $MODES == *bench* ]] adds bench.json
for g in "${G[@]}"; do OWN+=("e11_${g/\//__}.npz" "e12_${g/\//__}.npz"); done
[[ $MODES == *bench* ]] && OWN+=(bench.json)
if "${S3U[@]}" exists "$DEST"; then
  # Resume from this job's own files only. Jobs share a run folder, and the uploader sends everything in $OUT: a copy
  # of another job's unfinished file kept here would overwrite that job's newer upload (lost two E1.2 runs, 12-17).
  "${S3U[@]}" download "$DEST" "$OUT" > /dev/null
  for f in "$OUT"/*; do
    [[ -e $f ]] || continue
    keep=0; for o in "${OWN[@]}"; do [[ $(basename "$f") == "$o" ]] && keep=1; done
    (( keep )) || rm -f -- "$f"
  done
  log "resume: $(ls "$OUT" | tr '\n' ' ')"
fi
"${S3U[@]}" download "$S3/vla/roadmap/vocab/frames48.npz" "$WORK" > /dev/null
for g in "${G[@]}"; do
  [[ $g =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || die "bad generator name '$g'"
  "${S3U[@]}" download "$S3/vla/runs/$g" "$WORK/ckpts/$g" > /dev/null
done
log "inputs ready (t+$(( $(date +%s) - T_START ))s)"

( while sleep $(( UPLOAD_EVERY_MIN * 60 )); do upload_all; done ) >> "$WORK/upload.log" 2>&1 &
UPL_PID=$!
JOB_MIN=$(python -c "print(int(float('$JOB_HOURS') * 60))")
IFS=, read -ra M <<< "$MODES"
for mode in "${M[@]}"; do
  LEFT=$(( JOB_MIN - RESERVE_MIN - ($(date +%s) - T_START) / 60 ))
  (( LEFT > 0 )) || { log "no time left for $mode"; break; }
  log "==== $mode ($LEFT min left before the reserve)"
  python -I "$ROOT/roadmap/vocab/probe.py" --mode "$mode" --bundle "$WORK/frames48.npz" --ckpts "$WORK/ckpts" \
    --gens "$GENS" --out "$OUT" --device "${DEVICE:-cuda}" --max-min "$LEFT" "$@" 2>&1 | tee -a "$OUT/probe_$TAG.log"
done
