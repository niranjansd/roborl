#!/usr/bin/env bash
# DSRL (RL over the frozen nano VLA's flow starting noise; vla/dsrl.py) on ONE task, on one Anyscale GPU node.
# Everything is uploaded to $ROBORL_S3/vla/dsrl/<run name>/ every UPLOAD_EVERY_MIN minutes and at the end, so a
# timeout loses at most those minutes.
#
# Submit from the roborl root (dry run without --submit; cost guards in anyscale/submit.py). JOB_HOURS must equal
# --hours: the training stops RESERVE_MIN before the job's timeout to leave time for the final evaluation and upload.
#
#   .venv/bin/python anyscale/submit.py vla-dsrl --instance g6.xlarge --hours 6.5 \
#       --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,uv \
#       --env JOB_HOURS=6.5 \
#       -- bash anyscale/jobs/dsrl.sh vla/runs/nano_bc1/ckpt_003000k <run name> [dsrl.py flags]
#
# DSRL v3 (experiment E2: clipped targets, 10-critic REDQ ensemble with a pessimistic actor, a noise budget, utd 5; the
# reasons are in vla/dsrl.py's docstring) is v1 plus these flags after the run name:
#       --q-clip --n-critics 10 --target-subset 2 --actor-pessimism 1.0 --shift-rms 0.5 --utd 5
# DSRL v4 replaces the bootstrapped critic target by the episode's observed discounted return-to-go (Monte Carlo; the
# clip is then a no-op and dropped):
#       --critic-target mc --n-critics 10 --target-subset 2 --actor-pessimism 1.0 --shift-rms 0.5 --utd 5
# The chunk length comes from the checkpoint; --replan k (<= it, default 8) sets the actions run per decision, and the
# env workers take it from the server.
#
# Arguments: <ckpt>      the BC checkpoint dir (config.json, expert.pt): a path under $ROBORL_S3 (as above: the bucket
#                        stays out of the command line), or a full s3:// URI (file:// only with RES_DIR)
#            <run name>  [A-Za-z0-9._-]+; results go to $ROBORL_S3/vla/dsrl/<run name>/ (refused if it exists)
#            [flags]     passed to vla/dsrl.py after the defaults (e.g. --train-episodes 2000 --latent repeat); every
#                        hyperparameter and its reason is in vla/dsrl.py's docstring
# Optional env (submit.py --env KEY=VALUE): JOB_HOURS (6.5; = --hours), RESERVE_MIN (20), WORKERS (3),
#   ENVS_PER_WORKER (3), UPLOAD_EVERY_MIN (5), OVERWRITE (0), ROBORL_WORK (scratch dir), GPUS (EGL device, 0), PORT.
#   Local glue test: RES_DIR=<RoboEvalSolution checkout with .venv-sim at 05b530d> skips apt / clone / venv,
#   ROBORL_S3 may be a file:// dir, DEVICE=cpu runs the policy and the learner on the CPU and renders with Mesa's
#   llvmpipe (no GPU touched); `python` must then be the torch venv's (PATH=<.venv-vla>/bin:$PATH).
#
# Throughput and cost (g6.xlarge: 1 L4, 4 vCPUs, 16 GB; $1.01/h with Anyscale's fee). The policy server is the
# bottleneck: our BC evaluation on this node type (nano_bc1_3M) served 5.4 policy calls/s at a mean batch of 3
# (~550 ms per batch, nearly all of it fixed per-call cost: ~15k small kernel launches from one Python thread), while
# the simulator took ~35 ms per env step with 4 cameras recorded every step (~20 ms without recording: cameras render
# only for the policy's observation). Here 9 env slots (3 processes x 3) give batches of ~6-9 at ~0.6-0.7 s, plus
# 10 SAC gradient steps per new transition (~4 ms each: ~0.3 s per batch): ~1 s per ~7 decisions, i.e. ~7
# decisions/s, ~1,200 LiftTray training episodes/h (~20 decisions per episode at the BC policy's success rate);
# plan for 700-1,300/h. 3,000 training episodes + 7 evaluation rounds (360 episodes) then take ~2.7-5 h; the
# wall-clock cap (JOB_HOURS x 60 - setup - RESERVE_MIN) ends training earlier if it is slower. Worst case at
# --hours 6.5: $1.006 x 6.6 h = $6.64; expected ~$3-5.5. status.json reports the measured rates every minute.
# Measured in v1 (dsrl_lifttray1): 9.0 ms per gradient step on the L4, 5.9 decisions/s, 3,000 episodes + 7 rounds in
# 3.8 h. v3's ensemble costs ~3.4x v1's FLOPs per step (3.1x the time on 3 CPU threads), estimated ~15-30 ms per step
# on the L4, at half the steps per transition: ~75-155 ms of updates per transition against v1's ~90 ms, so v3 should
# take ~4-5.5 h for the same episodes; the wall-clock cap ends training earlier if not. Measured in v3 (dsrl3_*, first
# 40 min): 26.4-27.0 ms per step, 5.1-5.3 decisions/s, 683-774 training episodes/h (3,000 + rounds: ~4.4-4.9 h). v4's
# MC target skips the target critics and the actor pass on s' (~5% of a step's FLOPs).
#
# Stages (each logged with a UTC timestamp): node info -> S3 check -> GL libs -> clone RoboEvalSolution @ 05b530d ->
# patches -> .venv-sim (= eval_vla.sh's stages, unchanged) -> checkpoint -> DSRL server (vla/dsrl.py on the GPU; waits
# for ping) -> env workers (vla/dsrl_client.py in .venv-sim; until the server says stop) -> final upload.
# Uploaded: config.json, episodes.jsonl, evals.jsonl, learner.jsonl, status.json, curve.png, ckpt/ (actor_r<k>.pt,
# learner.pt), run_info.json, job_status.json, logs/ (job, server, client).
set -Eeuo pipefail

USAGE="usage: dsrl.sh <ckpt: path under \$ROBORL_S3 | s3:// uri> <run name> [dsrl.py flags...]"
CKPT_URI=${1:?$USAGE}
RUN=${2:?$USAGE}
shift 2
EXTRA=("$@")
JOB_HOURS=${JOB_HOURS:-6.5}
RESERVE_MIN=${RESERVE_MIN:-20}
WORKERS=${WORKERS:-3}
ENVS_PER_WORKER=${ENVS_PER_WORKER:-3}
UPLOAD_EVERY_MIN=${UPLOAD_EVERY_MIN:-5}
OVERWRITE=${OVERWRITE:-0}
GPUS=${GPUS:-0}
DEVICE=${DEVICE:-cuda}
RES_URL=https://github.com/IliaLarchenko/RoboEvalSolution.git
RES_COMMIT=05b530d
PORT=${PORT:-8765}
SERVER_WAIT_S=1500  # the first start downloads the SmolVLM weights from the HF hub

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
S3U=(python "$ROOT/anyscale/jobs/s3util.py")
STAGE=args
T_START=$(date +%s)
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [$STAGE] $*"; }
die() { log "ERROR: $*"; exit 1; }
stage() { STAGE=$1; log "==== $1 (t+$(( $(date +%s) - T_START ))s)"; echo "$1 $(date +%s)" >> "$OUT/stages.txt"; }

[[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || die "run name must match [A-Za-z0-9._-]+, got '$RUN'"
[[ ${ROBORL_S3:-} == s3://* || ( -n ${RES_DIR:-} && ${ROBORL_S3:-} == file://* ) ]] \
  || die "ROBORL_S3 is not an s3:// prefix (submit.py sets it)"
[[ $CKPT_URI == *://* ]] || CKPT_URI="${ROBORL_S3%/}/${CKPT_URI#/}"  # a path under $ROBORL_S3
[[ $CKPT_URI == s3://* || ( -n ${RES_DIR:-} && $CKPT_URI == file://* ) ]] \
  || die "checkpoint must be under s3:// (file:// only with RES_DIR), got '$CKPT_URI'"
[[ $DEVICE == cuda || $DEVICE == cpu ]] || die "DEVICE must be cuda or cpu"
python - "$JOB_HOURS" "$RESERVE_MIN" <<'EOF' || die "JOB_HOURS / RESERVE_MIN must be numbers with JOB_HOURS x 60 > RESERVE_MIN + 30"
import sys; h, r = map(float, sys.argv[1:]); assert h * 60 > r + 30
EOF
DEST="${ROBORL_S3%/}/vla/dsrl/$RUN"

WORK=""
for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
  if mkdir -p "$d/roborl_dsrl" 2>/dev/null && [ -w "$d/roborl_dsrl" ]; then WORK=$d/roborl_dsrl; break; fi
done
[ -n "$WORK" ] || die "no writable scratch dir"
OUT=$WORK/out/$RUN
RES=${RES_DIR:-$WORK/RoboEvalSolution}
CKPT_DIR=$WORK/ckpt/$RUN
rm -rf "$OUT" "$WORK/ckpt_uploaded_$RUN"*
mkdir -p "$OUT/logs"
: > "$OUT/stages.txt"
exec > >(tee -a "$OUT/logs/dsrl_job.log") 2>&1

SERVER_PID=""
UPLOADER_PID=""
DEST_OK=0
CLIENT_STATUS=-1
STATUS=failed
write_status() {  # job_status.json: how far the job got; uploaded at the end whatever happened
  python - "$OUT/job_status.json" "$STATUS" "$STAGE" "$CLIENT_STATUS" "$T_START" <<'EOF' || true
import json, sys, time
out, status, stage, client, t0 = sys.argv[1:]
json.dump({"status": status, "last_stage": stage, "client_exit": int(client), "wall_s": round(time.time() - float(t0)),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(out, "w"), indent=1)
EOF
}
upload_all() {  # everything but half-written files; checkpoints only when one changed since the last upload
  "${S3U[@]}" upload "$OUT" "$DEST" --exclude 'ckpt/*' --exclude '*.part' > /dev/null || log "WARNING: upload failed"
  local mark=$WORK/ckpt_uploaded_$RUN  # outside $OUT: not uploaded itself
  if [ -d "$OUT/ckpt" ] && { [ ! -e "$mark" ] \
      || [ -n "$(find "$OUT/ckpt" -type f -newer "$mark" ! -name '*.part' -print -quit)" ]; }; then
    touch "$mark.next"
    if "${S3U[@]}" upload "$OUT/ckpt" "$DEST/ckpt" --exclude '*.part' > /dev/null; then mv "$mark.next" "$mark"
    else log "WARNING: checkpoint upload failed"; fi
  fi
}
uploader() {
  while sleep $(( UPLOAD_EVERY_MIN * 60 )); do upload_all; done
}
stop_pid() {  # $1 pid, $2 grace seconds after SIGTERM
  if [ -n "$1" ] && kill -0 "$1" 2>/dev/null; then
    kill "$1" 2>/dev/null || true
    for _ in $(seq 1 "$2"); do kill -0 "$1" 2>/dev/null || break; sleep 1; done
    kill -9 "$1" 2>/dev/null || true
  fi
}
on_exit() {
  local rc=$?
  set +e
  if [ -n "$UPLOADER_PID" ]; then  # its pending sleep too, which would hold the log tee (and the job) open
    pkill -P "$UPLOADER_PID" 2>/dev/null || true; kill "$UPLOADER_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    log "stopping the DSRL server (pid $SERVER_PID; SIGTERM saves ckpt/learner.pt)"
    stop_pid "$SERVER_PID" 90
  fi
  [ "$rc" != 0 ] && [ "$STATUS" = running ] && STATUS=failed
  write_status
  if [ "$DEST_OK" = 1 ]; then  # never write into another run's prefix
    STAGE=final-upload
    upload_all
    log "uploaded to $DEST/"
  fi
  log "exit $rc, status $STATUS, $(( $(date +%s) - T_START )) s total; results: $DEST/"
}
trap on_exit EXIT
trap '[[ $- == *e* ]] && log "FAILED: line $LINENO: $BASH_COMMAND"' ERR

# ── node ──────────────────────────────────────────────────────────────────────
stage node
log "run $RUN | ckpt $CKPT_URI | device $DEVICE | workers $WORKERS x $ENVS_PER_WORKER | job hours $JOB_HOURS | flags: ${EXTRA[*]:-none}"
log "roborl $ROOT (commit ${GIT_COMMIT:-?}) | scratch $WORK | dest $DEST/"
log "host $(hostname) | $(nproc) vCPU | $(python -V 2>&1) at $(command -v python)"
free -g || true
df -h "$WORK" / 2>/dev/null || df -h
if [ "$DEVICE" = cuda ]; then nvidia-smi || die "no GPU (nvidia-smi failed)"; fi
python -m pip list 2>/dev/null | grep -iE '^(torch|transformers|numpy|scipy|msgpack|websockets|boto3|matplotlib|uv) ' || true
NEED="torch, transformers, scipy, msgpack, websockets, numpy, PIL"
[[ $DEST == s3://* ]] && NEED="boto3, $NEED"
PYI=-I
if ! python -I -c "import $NEED" 2>/dev/null; then
  python -c "import $NEED" || die "the job's pip list is missing packages (see the import error above)"
  log "WARNING: packages import only without -I (user site-packages?): running our scripts without -I"
  PYI=""
fi
python $PYI -c "import matplotlib" 2>/dev/null || log "WARNING: no matplotlib: no curve.png"
if [ "$DEVICE" = cuda ]; then
  python $PYI -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
else
  export CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe  # no GPU at all (local smoke)
  GPUS=""
fi

# ── S3: the run name is free, and we can write ───────────────────────────────
stage s3-check
if "${S3U[@]}" exists "$DEST"; then
  [ "$OVERWRITE" = 1 ] || die "$DEST/ already has objects: pick another run name (or OVERWRITE=1)"
  log "WARNING: $DEST/ exists, OVERWRITE=1: files will be replaced"
fi
STATUS=running
write_status
"${S3U[@]}" upload "$OUT/job_status.json" "$DEST/job_status.json"
DEST_OK=1

if [ -n "${RES_DIR:-}" ]; then
  stage reuse-checkout  # local glue tests: an existing checkout with its .venv-sim
  [ -x "$RES/.venv-sim/bin/python" ] || die "RES_DIR=$RES has no .venv-sim"
  [[ $(git -C "$RES" rev-parse HEAD) == "$RES_COMMIT"* ]] || die "RES_DIR is not at $RES_COMMIT"
else
  # ── system GL libraries for MuJoCo (the slim Ray image has none), git ──────
  stage apt
  SUDO=$(command -v sudo || true); [ "$(id -u)" = 0 ] && SUDO=""
  $SUDO apt-get update -qq
  $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libosmesa6 git curl ca-certificates \
    build-essential linux-libc-dev > /dev/null  # gcc + linux/input.h: pynput's evdev builds from source
  log "$(git --version)"

  # ── RoboEvalSolution @ 05b530d with its submodules and patches ────────────
  stage clone
  for attempt in 1 2 3; do
    rm -rf "$RES"
    if git clone -q --recurse-submodules "$RES_URL" "$RES" && git -C "$RES" checkout -q "$RES_COMMIT" \
        && git -C "$RES" submodule update -q --init --recursive; then break; fi
    [ "$attempt" = 3 ] && die "clone failed 3 times"
    log "clone attempt $attempt failed; retrying in 20 s"; sleep 20
  done
  [[ $(git -C "$RES" rev-parse HEAD) == "$RES_COMMIT"* ]] || die "RoboEvalSolution is not at $RES_COMMIT"
  git -C "$RES" submodule status --recursive

  stage patches  # = setup.sh: patches/<submodule>/*.patch, idempotent
  for lib in openpi RoboEval; do
    for p in "$RES"/patches/"$lib"/*.patch; do
      [ -e "$p" ] || continue
      if git -C "$RES/$lib" apply --reverse --check "$p" 2>/dev/null; then log "already applied: ${p#"$RES"/}"
      else git -C "$RES/$lib" apply "$p" && log "applied: ${p#"$RES"/}"; fi
    done
  done

  # ── simulator venv: setup.sh's .venv-sim block @ 05b530d (as eval_vla.sh) ─
  stage sim-venv
  if command -v uv >/dev/null; then UV=(uv); else
    python -m uv --version >/dev/null 2>&1 || python -m pip install -q uv
    UV=(python -m uv)
  fi
  log "$("${UV[@]}" --version)"
  cd "$RES"
  "${UV[@]}" venv .venv-sim --python 3.10 -q
  SIMPY=$RES/.venv-sim/bin/python
  install_sim() {  # see eval_vla.sh: the target interpreter named explicitly; uv 0.6.17 for the Gymnasium fork
    UV_HTTP_TIMEOUT=300 VIRTUAL_ENV=.venv-sim "${UV[@]}" tool run uv@0.6.17 pip install --no-config -q --python "$SIMPY" \
      "mujoco==3.3.3" "dm_control==1.0.31" "safetensors==0.4.3" imageio pyquaternion mujoco_utils wget pyyaml \
      "hydra-core==1.3.*" psutil scipy "opencv-python-headless<4.12" pyarrow pandas pillow \
      "gymnasium @ git+https://github.com/stepjam/Gymnasium.git@0.29.2" \
      "mojo @ git+https://github.com/helen9975/mojo.git" \
      "roboeval-metrics @ git+https://github.com/Robo-Eval/roboeval-metrics.git" \
      dearpygui pyopenxr click-prompt rich-click "pynput==1.7.7" pytest \
      -e openpi/packages/openpi-client
    VIRTUAL_ENV=.venv-sim "${UV[@]}" pip install -q --python "$SIMPY" --no-deps -e ./RoboEval
    VIRTUAL_ENV=.venv-sim "${UV[@]}" pip install --no-config -q --python "$SIMPY" "numpy==1.26.*"
  }
  SIM_IMPORTS="import mujoco, dm_control, gymnasium, mojo, openpi_client, roboeval, cv2, scipy, numpy"
  install_sim
  if ! MUJOCO_GL=egl "$SIMPY" -c "$SIM_IMPORTS" 2>/dev/null; then
    log "WARNING: .venv-sim incomplete after the install ($("$SIMPY" -c "$SIM_IMPORTS" 2>&1 | tail -n 1)); once more"
    install_sim
  fi
  cd "$ROOT"
fi
MUJOCO_GL=egl "$RES/.venv-sim/bin/python" -c "import roboeval, mujoco, numpy; print('sim env ok: mujoco', mujoco.__version__, 'numpy', numpy.__version__)"
EGL_DEV=(); [ -n "$GPUS" ] && EGL_DEV=(MUJOCO_EGL_DEVICE_ID="${GPUS%%,*}")
env MUJOCO_GL=egl "${EGL_DEV[@]}" "$RES/.venv-sim/bin/python" - <<'EOF' || log "WARNING: EGL check failed (see above)"
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="box" size=".1 .1 .1"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); r.render()
from OpenGL import GL
print("sim venv EGL renderer:", GL.glGetString(GL.GL_RENDERER).decode())
r.close()
EOF

# ── checkpoint ────────────────────────────────────────────────────────────────
stage checkpoint
rm -rf "$CKPT_DIR"
"${S3U[@]}" download "$CKPT_URI" "$CKPT_DIR"
ls -la "$CKPT_DIR"
[ -f "$CKPT_DIR/expert.pt" ] && [ -f "$CKPT_DIR/config.json" ] || die "no expert.pt + config.json under $CKPT_URI"

# ── DSRL server: frozen policy + actor / critics + replay + learner ──────────
stage server
ELAPSED_MIN=$(( ($(date +%s) - T_START) / 60 ))
TRAIN_MIN=$(python -c "print(round($JOB_HOURS * 60 - $ELAPSED_MIN - $RESERVE_MIN - 3, 1))")  # 3: server start-up
log "training wall-clock cap: $TRAIN_MIN min (job $JOB_HOURS h, setup so far $ELAPSED_MIN min, reserve $RESERVE_MIN min)"
export HF_HOME=$WORK/hf HF_HUB_DISABLE_PROGRESS_BARS=1
THREADS=2; [ "$DEVICE" = cpu ] && THREADS=${SERVER_THREADS:-8}  # on the GPU node the sim workers need the cores
OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS ROBOEVAL_SOLUTION=$RES python $PYI "$ROOT/vla/dsrl.py" \
  --ckpt "$CKPT_DIR" --out "$OUT" --device "$DEVICE" --port "$PORT" --host 127.0.0.1 \
  --train-minutes "$TRAIN_MIN" "${EXTRA[@]}" > "$OUT/logs/server.log" 2>&1 &
SERVER_PID=$!
log "server pid $SERVER_PID; waiting up to $SERVER_WAIT_S s for ping"
t0=$(date +%s)
until ROBOEVAL_SOLUTION=$RES python $PYI "$ROOT/vla/serve.py" --ping "ws://127.0.0.1:$PORT" --timeout 5 \
      > "$OUT/server_metadata.json" 2> "$OUT/logs/ping.err"; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then tail -n 60 "$OUT/logs/server.log"; die "server exited during start-up"; fi
  if [ $(( $(date +%s) - t0 )) -ge $SERVER_WAIT_S ]; then
    tail -n 60 "$OUT/logs/server.log"; cat "$OUT/logs/ping.err"; die "server not up after $SERVER_WAIT_S s"
  fi
  sleep 5
done
log "server up after $(( $(date +%s) - t0 )) s"
# the server that answered must be ours (another process on the port would otherwise be trained against)
kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 30 "$OUT/logs/server.log"; die "the DSRL server exited (port $PORT taken?)"; }
python - "$OUT/server_metadata.json" "$CKPT_DIR" <<'EOF' || die "the server on port $PORT is not this job's DSRL server"
import json, os, sys
m = json.load(open(sys.argv[1]))
m = m.get("metadata", m)
assert m.get("server") == "roborl/vla/dsrl.py", m.get("server")
assert os.path.realpath(m.get("checkpoint", "")) == os.path.realpath(sys.argv[2]), m.get("checkpoint")
print(f"server: chunk length {m.get('action_horizon')}, {m.get('replan', 8)} actions executed per decision")
EOF
grep -v '^\s*$' "$OUT/logs/server.log" | tail -n 5 || true
uploader &
UPLOADER_PID=$!

# ── env workers (simulator venv), until the server says stop ─────────────────
stage train
LEFT_S=$(python -c "print(int($JOB_HOURS * 3600 - ($(date +%s) - $T_START) - 300))")  # 5 min before the job timeout
log "client timeout ${LEFT_S} s"
cd "$RES"
set +e
MUJOCO_GL=egl timeout --signal=TERM --kill-after=60 "$LEFT_S" .venv-sim/bin/python "$ROOT/vla/dsrl_client.py" \
  --server "ws://127.0.0.1:$PORT" --workers "$WORKERS" --envs-per-worker "$ENVS_PER_WORKER" --gpus "$GPUS" \
  --roboeval-solution "$RES" > "$OUT/logs/client.log" 2>&1
CLIENT_STATUS=$?
set -e
cd "$ROOT"
log "client exit $CLIENT_STATUS (0: the server said stop; 124: timeout)"
tail -n 5 "$OUT/logs/client.log"
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$SERVER_PID" 2>/dev/null; then log "server still running 120 s after the client: SIGTERM"; stop_pid "$SERVER_PID" 90; fi
SERVER_PID=""
grep -E "EVAL|final|ERROR|Traceback" "$OUT/logs/server.log" | tail -n 30 || true

# ── summary ──────────────────────────────────────────────────────────────────
stage summary
python - "$OUT" "$RUN" "$CKPT_URI" "$CLIENT_STATUS" <<'EOF'
import json, sys, time
from pathlib import Path
out, run, ckpt, client = Path(sys.argv[1]), *sys.argv[2:]
st = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
evals = [json.loads(l) for l in open(out / "evals.jsonl")] if (out / "evals.jsonl").exists() else []
stages = [l.split() for l in open(out / "stages.txt")]
json.dump({"run": run, "checkpoint_uri": ckpt, "client_exit": int(client), "status": st, "evals": [
    {k: e.get(k) for k in ("round", "arm", "train_done", "n", "success", "progress", "vs_base_r0", "vs_base_same_round")}
    for e in evals], "stage_s": {a[0]: int(b[1]) - int(a[1]) for a, b in zip(stages, stages[1:])},
    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(out / "run_info.json", "w"), indent=1)
for e in evals:
    v = e.get("vs_base_r0") or {}
    print(f"round {e['round']:2d} {e['arm']:5s} after {e['train_done']:5d} eps: success {e['success']:.3f} "
          f"(n {e['n']}) progress {e['progress']:.3f} | vs base r0 +{v.get('arm_only', '-')} -{v.get('ref_only', '-')} "
          f"p {v.get('mcnemar_p', float('nan')):.3g}")
print("phase", st.get("phase"), "| train episodes", st.get("train_done"), "| updates", st.get("updates"))
EOF
PHASE=$(python -c "import json; print(json.load(open('$OUT/status.json')).get('phase', '?'))" 2>/dev/null || echo "?")
if [ "$CLIENT_STATUS" = 0 ] && [ "$PHASE" = done ]; then STATUS=complete; else STATUS=partial; fi
STAGE=done
[ "$STATUS" = complete ] || die "finished with status $STATUS (client exit $CLIENT_STATUS, server phase $PHASE)"
