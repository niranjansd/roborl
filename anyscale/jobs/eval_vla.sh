#!/usr/bin/env bash
# Evaluate a VLA checkpoint (roborl/vla/policy.py) on all 8 RoboEval tasks on one Anyscale GPU node, with the official
# scorer (RoboEvalSolution's scripts/rollout.py), and upload results + videos to $ROBORL_S3/vla/eval/<run name>/.
#
# Submit from the roborl root (dry run without --submit; cost guards in anyscale/submit.py; worst case ~$2.1):
#
#   .venv/bin/python anyscale/submit.py vla-eval --instance g6.xlarge --hours 2 \
#       --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,imageio-ffmpeg,uv \
#       -- bash anyscale/jobs/eval_vla.sh <s3 ckpt uri> <run name> <episodes per task>
#
#   e.g. ... -- bash anyscale/jobs/eval_vla.sh s3://<bucket>/<prefix>/vla/runs/<name>/ckpt_01000k/ bc1k_eval20 20
#   A $1 harness check without a model: ... --hours 1 ... -- bash anyscale/jobs/eval_vla.sh stub harness_check 1
#
# Arguments: <ckpt>         s3:// prefix of the checkpoint dir (config.json, expert.pt) for VLAPolicy.load, or "stub"
#                           (vla/serve.py --stub: zero motion, grippers open; tests the harness, needs no model); with
#                           RES_DIR also a file:///abs/dir (local glue tests)
#            <run name>     [A-Za-z0-9._-]+; results go to $ROBORL_S3/vla/eval/<run name>/ (refused if it exists)
#            [episodes]     per task, default 20. Seeds 100000 + task_index * 100000 + 0..N-1, the seeds of our earlier
#                           evaluation of the released checkpoint (runs/l0_eval), so episodes compare one to one.
#            [replan]       model actions executed per policy call, default 8 (0.4 s; rollout.py's default). At most the
#                           checkpoint's chunk length H (config.json "expert"."horizon", 30 when absent; checked after
#                           the download, and again against the server's action_horizon)
# Optional env (submit.py --env KEY=VALUE): WORKERS (3), ENVS_PER_WORKER (2), ENV_CACHE (2), ROLLOUT_MAX_MIN (70 at replan
#   >= 8, ceil(560 / replan) below: the policy server serves ~5-6 calls/s whatever the replan, so 320 episodes take
#   ~30-45 min at replan 8, ~57 min at 4, ~2.5-3 h at 2, ~5-6 h at 1; keep it <= 60 x --hours - 35: setup ~15 min,
#   videos + upload ~10 min), RECORD (1), RECORD_CAMERAS ("head front left_wrist
#   right_wrist"), UPLOAD_STORE_IMAGES (0), OVERWRITE (0), ROBORL_WORK (scratch dir), GPUS (EGL device, 0),
#   SEED_START (100000; a confirmation re-score on fresh scenes uses 100040, for the setting AND its reference),
#   EXEC_SPEED (1.0), GRIPPER_THRESHOLD (0.5), NOISE_TEMP (1.0) and FLOW_STEPS (10): eval-only levers of the lever
#   study; defaults = the pilot's settings. CFG_SCALE (unset): required for, and only for, a checkpoint trained with
#   the advantage token (vla/train_rl.py): 0 unconditional, 1 conditional, > 1 classifier-free guidance
#   (vla/serve.py --cfg-scale); recorded in run_info.json ("cfg_scale", null when unset).
#   TASKS defaults to all 8; a subset changes the seeds (rollout.py numbers tasks within the subset): keep "all" for
#   comparisons. RES_DIR=<RoboEvalSolution checkout with .venv-sim at 05b530d> skips the apt/clone/venv stages (local
#   tests of the glue; ROBORL_S3 and the checkpoint may then be file:// dirs). SERVER_DEVICE (cuda; "cpu" = local glue
#   tests on a machine without a usable GPU: the GPU checks are skipped and the policy runs on the CPU).
#
# Stages (each logged with a UTC timestamp): node info -> S3 check -> GL libs -> clone RoboEvalSolution @ 05b530d ->
# patches -> .venv-sim (python 3.10, as its setup.sh; its JAX training env is skipped) -> checkpoint -> server
# (vla/serve.py on the GPU; waits for ping + probe) -> rollout.py (MUJOCO_GL=egl, --record) -> videos
# (vla/export_rollouts.py) -> upload. Logs and status.json are uploaded whatever happens; a rollout that hits
# ROLLOUT_MAX_MIN is finalised (rollout.py --finalize) and its finished episodes uploaded, marked partial.
#
# Rollout flags and why: --keep 0 (the server ignores "inpaint": plain action chunking; the client would otherwise
# send the previous chunk to be continued); --replan R <= the chunk length H; --exec-speed 1.0 (the model's actions exactly,
# no spline resampling); --gripper-threshold 0.5; no --best (the released pi0.5 policy's tuned client params and
# server overrides; it would also switch on stall_boost); --gpus 0 (EGL renders on the L4).
#
# Uploaded: summary.json, episodes.jsonl, args.json (rollout.py's), server_metadata.json, run_info.json,
# status.json, logs/ (job, server, rollout, export), videos/<Task>/*.mp4 + videos/contact_<Task>.png +
# videos/index.csv, stores/ (per-frame arrays + episode info; camera images only with UPLOAD_STORE_IMAGES=1).
set -Eeuo pipefail

USAGE="usage: eval_vla.sh <s3 ckpt uri | stub> <run name> [episodes per task=20] [replan=8]"
CKPT_URI=${1:?$USAGE}
RUN=${2:?$USAGE}
EPISODES=${3:-20}
REPLAN=${4:-8}
TASKS=${TASKS:-all}
WORKERS=${WORKERS:-3}
ENVS_PER_WORKER=${ENVS_PER_WORKER:-2}
ENV_CACHE=${ENV_CACHE:-2}
RECORD=${RECORD:-1}
RECORD_CAMERAS=${RECORD_CAMERAS:-"head front left_wrist right_wrist"}
UPLOAD_STORE_IMAGES=${UPLOAD_STORE_IMAGES:-0}
OVERWRITE=${OVERWRITE:-0}
GPUS=${GPUS:-0}
EXEC_SPEED=${EXEC_SPEED:-1.0}                 # lever-study knob: >1 plays each executed chunk faster (spline resampled)
GRIPPER_THRESHOLD=${GRIPPER_THRESHOLD:-0.5}  # lever-study knob: 0.5 is a no-op (the env rounds at 0.5)
NOISE_TEMP=${NOISE_TEMP:-1.0}                 # lever-study knob: <1 starts the flow nearer its mean (vla/serve.py --noise-temp)
FLOW_STEPS=${FLOW_STEPS:-10}                  # lever-study knob: Euler steps from noise to chunk (vla/serve.py --flow-steps)
CFG_SCALE=${CFG_SCALE:-}                      # advantage-token checkpoints only (vla/serve.py --cfg-scale); unset = none
SEED_START=${SEED_START:-100000}  # SEED_START=100040 gives 40 fresh scenes per task (a confirmation re-score); keep 100000 to pair with earlier runs
SERVER_DEVICE=${SERVER_DEVICE:-cuda}  # cpu: local glue tests only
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

STUB=0; [ "$CKPT_URI" = stub ] && STUB=1
[[ $STUB = 1 || $CKPT_URI == s3://* || ( -n ${RES_DIR:-} && $CKPT_URI == file://* ) ]] \
  || die "checkpoint must be an s3:// URI or 'stub', got '$CKPT_URI'"
[[ $RUN =~ ^[A-Za-z0-9._-]+$ ]] || die "run name must match [A-Za-z0-9._-]+, got '$RUN'"
[[ $EPISODES =~ ^[0-9]+$ && $EPISODES -ge 1 ]] || die "episodes per task must be a positive integer, got '$EPISODES'"
# 30 = the longest chunk any checkpoint has; the checkpoint's own length H is checked once it is downloaded
[[ $REPLAN =~ ^[0-9]+$ && $REPLAN -ge 1 && $REPLAN -le 30 ]] || die "replan must be 1..30, got '$REPLAN'"
# the server answers ~5-6 policy calls/s at any replan: below replan 8 the rollout takes ~8/replan times as long
ROLLOUT_MAX_MIN=${ROLLOUT_MAX_MIN:-$(( REPLAN >= 8 ? 70 : (560 + REPLAN - 1) / REPLAN ))}
[[ $ROLLOUT_MAX_MIN =~ ^[0-9]+$ && $ROLLOUT_MAX_MIN -ge 1 ]] || die "ROLLOUT_MAX_MIN must be a positive integer of minutes"
[[ -z $CFG_SCALE || $CFG_SCALE =~ ^[0-9]+([.][0-9]+)?$ ]] || die "CFG_SCALE must be a non-negative number, got '$CFG_SCALE'"
[[ $SERVER_DEVICE == cuda* || ( -n ${RES_DIR:-} && $SERVER_DEVICE == cpu ) ]] \
  || die "SERVER_DEVICE must be cuda[:N], or cpu with RES_DIR (local tests), got '$SERVER_DEVICE'"
[[ ${ROBORL_S3:-} == s3://* || ( -n ${RES_DIR:-} && ${ROBORL_S3:-} == file://* ) ]] \
  || die "ROBORL_S3 is not an s3:// prefix (submit.py sets it)"
DEST="${ROBORL_S3%/}/vla/eval/$RUN"

WORK=""
for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
  if mkdir -p "$d/roborl_eval" 2>/dev/null && [ -w "$d/roborl_eval" ]; then WORK=$d/roborl_eval; break; fi
done
[ -n "$WORK" ] || die "no writable scratch dir"
OUT=$WORK/out/$RUN
ROLL=$OUT/rollout
RES=${RES_DIR:-$WORK/RoboEvalSolution}
CKPT_DIR=$WORK/ckpt/$RUN
rm -rf "$OUT"
mkdir -p "$OUT/logs"
: > "$OUT/stages.txt"
exec > >(tee -a "$OUT/logs/eval_vla.log") 2>&1

SERVER_PID=""
DEST_OK=0
ROLL_STATUS=-1
EXPORT_STATUS=-1
STATUS=failed
write_status() {  # status.json: how far the job got; uploaded at the end whatever happened
  python - "$OUT/status.json" "$STATUS" "$STAGE" "$ROLL_STATUS" "$EXPORT_STATUS" "$T_START" <<'EOF' || true
import json, sys, time
out, status, stage, roll, export, t0 = sys.argv[1:]
json.dump({"status": status, "last_stage": stage, "rollout_exit": int(roll), "export_exit": int(export),
           "wall_s": round(time.time() - float(t0)), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
          open(out, "w"), indent=1)
EOF
}
stop_server() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    log "stopping server (pid $SERVER_PID)"
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
}
on_exit() {
  local rc=$?
  set +e
  stop_server
  [ "$rc" != 0 ] && [ "$STATUS" = running ] && STATUS=failed
  write_status
  if [ "$DEST_OK" = 1 ]; then  # never write into another run's prefix
    STAGE=final-upload
    "${S3U[@]}" upload "$OUT/status.json" "$DEST/status.json"
    "${S3U[@]}" upload "$OUT/logs" "$DEST/logs"
  fi
  log "exit $rc, status $STATUS, $(( $(date +%s) - T_START )) s total; results: $DEST/"
}
trap on_exit EXIT
trap '[[ $- == *e* ]] && log "FAILED: line $LINENO: $BASH_COMMAND"' ERR  # not inside deliberate set +e blocks

# ── node ──────────────────────────────────────────────────────────────────────
stage node
log "run $RUN | ckpt $CKPT_URI | $EPISODES episodes/task | replan $REPLAN | tasks $TASKS | workers $WORKERS x $ENVS_PER_WORKER | rollout cap $ROLLOUT_MAX_MIN min${CFG_SCALE:+ | cfg $CFG_SCALE}"
log "roborl $ROOT (commit ${GIT_COMMIT:-?}) | scratch $WORK | dest $DEST/"
log "host $(hostname) | $(nproc) vCPU | $(python -V 2>&1) at $(command -v python)"
free -g || true
df -h "$WORK" / 2>/dev/null || df -h
GPU_POLICY=1; [[ $STUB = 1 || $SERVER_DEVICE == cpu ]] && GPU_POLICY=0
if ! nvidia-smi; then [ "$GPU_POLICY" = 0 ] && log "WARNING: no nvidia-smi (fine for the stub / a CPU server)" || die "no GPU (nvidia-smi failed)"; fi
python -m pip list 2>/dev/null | grep -iE '^(torch|transformers|numpy|scipy|msgpack|websockets|boto3|matplotlib|imageio-ffmpeg|uv) ' || true

# python flags for our own scripts: -I (isolated) unless the job's packages are only importable without it
NEED="scipy, msgpack, websockets, numpy, matplotlib, PIL"
[ "$STUB" = 1 ] || NEED="torch, transformers, boto3, $NEED"
[[ $DEST == s3://* ]] && NEED="boto3, $NEED"
PYI=-I
if ! python -I -c "import $NEED" 2>/dev/null; then
  python -c "import $NEED" || die "the job's pip list is missing packages (see the import error above)"
  log "WARNING: packages import only without -I (user site-packages?): running our scripts without -I"
  PYI=""
fi
[ "$GPU_POLICY" = 0 ] || python $PYI -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

# ── S3: the run name is free, and we can write ───────────────────────────────
stage s3-check
if "${S3U[@]}" exists "$DEST"; then
  [ "$OVERWRITE" = 1 ] || die "$DEST/ already has objects: pick another run name (or OVERWRITE=1)"
  log "WARNING: $DEST/ exists, OVERWRITE=1: files will be replaced"
fi
STATUS=running
write_status
"${S3U[@]}" upload "$OUT/status.json" "$DEST/status.json"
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

  # ── simulator venv: setup.sh's .venv-sim block @ 05b530d ───────────────────
  stage sim-venv
  if command -v uv >/dev/null; then UV=(uv); else
    python -m uv --version >/dev/null 2>&1 || python -m pip install -q uv
    UV=(python -m uv)
  fi
  log "$("${UV[@]}" --version)"
  cd "$RES"
  "${UV[@]}" venv .venv-sim --python 3.10 -q
  SIMPY=$RES/.venv-sim/bin/python
  install_sim() {  # the target interpreter is named explicitly (--python): in a local test of this stage, one
    # `uv tool run` install with only VIRTUAL_ENV set exited 0 yet left .venv-sim empty (not reproducible)
    # (uvx = uv tool run) an older uv: uv >= 0.7 rejects the stepjam Gymnasium fork's duplicate extras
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
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPUS "$RES/.venv-sim/bin/python" - <<'EOF' || log "WARNING: EGL check failed (see above)"
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 3"/><geom type="box" size=".1 .1 .1"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); r.update_scene(mujoco.MjData(m)); r.render()
from OpenGL import GL
gl = GL.glGetString(GL.GL_RENDERER).decode()
print("sim venv EGL renderer:", gl, "  <-- WARNING: CPU rendering, recording will be slow" if "llvmpipe" in gl.lower() else "")
r.close()
EOF

# ── checkpoint ────────────────────────────────────────────────────────────────
stage checkpoint
if [ "$STUB" = 1 ]; then
  SERVER_ARGS=(--stub)
  HORIZON=30  # vla/serve.py --stub-horizon's default
  log "stub policy: no checkpoint"
else
  rm -rf "$CKPT_DIR"
  "${S3U[@]}" download "$CKPT_URI" "$CKPT_DIR"
  ls -la "$CKPT_DIR"
  SERVER_ARGS=(--ckpt "$CKPT_DIR" --flow-steps "$FLOW_STEPS" --noise-temp "$NOISE_TEMP" --device "$SERVER_DEVICE")
  if [ -n "$CFG_SCALE" ]; then SERVER_ARGS+=(--cfg-scale "$CFG_SCALE"); fi
  # the chunk length, as vla/common.py config_horizon reads it (checkpoints from before it was configurable: 30)
  HORIZON=$(python - "$CKPT_DIR/config.json" <<'EOF'
import json, sys
print(int((json.load(open(sys.argv[1])).get("expert") or {}).get("horizon", 30)))
EOF
)
fi
log "chunk length H = $HORIZON; replan $REPLAN"
[ "$REPLAN" -le "$HORIZON" ] || die "replan $REPLAN > the checkpoint's chunk length H = $HORIZON (rollout.py executes the first replan actions of each chunk)"

# ── policy server on the GPU ─────────────────────────────────────────────────
stage server
export HF_HOME=$WORK/hf HF_HUB_DISABLE_PROGRESS_BARS=1
# 2 CPU threads: the sim workers need the other cores (the model runs on the GPU)
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ROBOEVAL_SOLUTION=$RES python $PYI "$ROOT/vla/serve.py" "${SERVER_ARGS[@]}" \
  --port "$PORT" --max-batch 32 > "$OUT/logs/server.log" 2>&1 &
SERVER_PID=$!
log "server pid $SERVER_PID; waiting up to $SERVER_WAIT_S s for ping + probe"
t0=$(date +%s)
until ROBOEVAL_SOLUTION=$RES python $PYI "$ROOT/vla/serve.py" --ping "ws://127.0.0.1:$PORT" --timeout 5 --probe \
      > "$OUT/server_metadata.json" 2> "$OUT/logs/ping.err"; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then tail -n 60 "$OUT/logs/server.log"; die "server exited during start-up"; fi
  if [ $(( $(date +%s) - t0 )) -ge $SERVER_WAIT_S ]; then
    tail -n 60 "$OUT/logs/server.log"; cat "$OUT/logs/ping.err"; die "server not up after $SERVER_WAIT_S s"
  fi
  sleep 10
done
log "server up after $(( $(date +%s) - t0 )) s"
tail -n 8 "$OUT/logs/server.log"
python - "$OUT/server_metadata.json" "$REPLAN" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1])); r = int(sys.argv[2])
print("server metadata:", json.dumps(m)[:800])
assert r <= int(m["action_horizon"]), f"--replan {r} > the policy's horizon {m['action_horizon']}"
EOF

# ── rollouts (official scorer), recorded ─────────────────────────────────────
stage rollout
REC_ARGS=()
# shellcheck disable=SC2206  # RECORD_CAMERAS is a space-separated list
[ "$RECORD" = 1 ] && REC_ARGS=(--record --record-cameras $RECORD_CAMERAS)
cd "$RES"
set +e
# shellcheck disable=SC2086  # TASKS may list several tasks
MUJOCO_GL=egl timeout --signal=TERM --kill-after=60 $(( ROLLOUT_MAX_MIN * 60 )) \
  .venv-sim/bin/python scripts/rollout.py --server "ws://127.0.0.1:$PORT" --out "$ROLL" \
    --tasks $TASKS --episodes-per-task "$EPISODES" --seed-start "$SEED_START" \
    --workers "$WORKERS" --envs-per-worker "$ENVS_PER_WORKER" --env-cache "$ENV_CACHE" --gpus "$GPUS" \
    --resolution 256 --replan "$REPLAN" --keep 0 --exec-speed "$EXEC_SPEED" --gripper-threshold "$GRIPPER_THRESHOLD" "${REC_ARGS[@]}" \
    2>&1 | tee "$OUT/logs/rollout.log"
ROLL_STATUS=${PIPESTATUS[0]}
set -e
log "rollout.py exit $ROLL_STATUS (0 complete, 2 cut short, 124 hit ROLLOUT_MAX_MIN=$ROLLOUT_MAX_MIN)"
if [ ! -f "$ROLL/summary.json" ] && [ -s "$ROLL/episodes.jsonl" ]; then
  log "finalising the finished episodes into a partial summary.json"
  .venv-sim/bin/python scripts/rollout.py --finalize "$ROLL" || log "WARNING: rollout.py --finalize failed"
fi
cd "$ROOT"
[ -f "$ROLL/summary.json" ] || die "no summary.json from rollout.py"
stop_server

# ── videos and contact sheets ────────────────────────────────────────────────
stage export
if [ "$RECORD" = 1 ] && [ -d "$ROLL/stores" ]; then
  set +e
  python $PYI "$ROOT/vla/export_rollouts.py" "$ROLL" --out "$OUT/videos" --workers "$(nproc)" \
    > "$OUT/logs/export.log" 2>&1
  EXPORT_STATUS=$?
  set -e
  grep -v '^\[' "$OUT/logs/export.log" || true
  log "export exit $EXPORT_STATUS; $(find "$OUT/videos" -type f 2>/dev/null | wc -l) files, $(du -sh "$OUT/videos" 2>/dev/null | cut -f1)"
else
  log "no stores (RECORD=$RECORD): no videos"; EXPORT_STATUS=0
fi

# ── upload ────────────────────────────────────────────────────────────────────
stage upload
python - "$OUT/run_info.json" "$ROLL/summary.json" "$OUT/server_metadata.json" "$OUT/stages.txt" <<EOF
import json, sys, time
out, summ, meta, stages = sys.argv[1:]
s = json.load(open(summ))
st = [l.split() for l in open(stages)]
json.dump({
    "run": "$RUN", "checkpoint_uri": "$CKPT_URI", "episodes_per_task": $EPISODES, "replan": $REPLAN, "horizon": $HORIZON,
    "rollout_max_min": $ROLLOUT_MAX_MIN,
    "exec_speed": $EXEC_SPEED, "gripper_threshold": $GRIPPER_THRESHOLD, "noise_temp": $NOISE_TEMP, "flow_steps": $FLOW_STEPS,
    "cfg_scale": ${CFG_SCALE:-None},
    "tasks": "$TASKS", "seed_start": $SEED_START, "workers": $WORKERS, "envs_per_worker": $ENVS_PER_WORKER,
    "record_cameras": "$RECORD_CAMERAS".split() if "$RECORD" == "1" else [],
    "roboeval_solution": "$RES_URL@$RES_COMMIT", "roborl_commit": "${GIT_COMMIT:-}",
    "rollout_exit": $ROLL_STATUS, "export_exit": $EXPORT_STATUS, "partial": s.get("partial"),
    "overall": (s.get("score") or {}).get("overall"), "counts": s.get("counts"), "rollout_wall_s": s.get("wall_s"),
    "env_steps": s.get("env_steps"),
    "stage_s": {a[0]: int(b[1]) - int(a[1]) for a, b in zip(st, st[1:])},
    "server": json.load(open(meta)), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}, open(out, "w"), indent=1)
EOF
for f in summary.json episodes.jsonl args.json; do "${S3U[@]}" upload "$ROLL/$f" "$DEST/$f"; done
"${S3U[@]}" upload "$OUT/server_metadata.json" "$DEST/server_metadata.json"
"${S3U[@]}" upload "$OUT/run_info.json" "$DEST/run_info.json"
if [ -d "$OUT/videos" ]; then "${S3U[@]}" upload "$OUT/videos" "$DEST/videos"; fi
if [ -d "$ROLL/stores" ]; then
  if [ "$UPLOAD_STORE_IMAGES" = 1 ]; then "${S3U[@]}" upload "$ROLL/stores" "$DEST/stores"
  else "${S3U[@]}" upload "$ROLL/stores" "$DEST/stores" --exclude '*/images/*'; fi
fi

STAGE=done
if [ "$ROLL_STATUS" = 0 ] && [ "$EXPORT_STATUS" = 0 ]; then STATUS=complete; else STATUS=partial; fi
python - "$ROLL/summary.json" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
for fam, t in (s.get("score") or {}).get("tasks", {}).items():
    m, c = s["per_family"][fam], s["counts"][fam]
    print(f"{fam:24s} n {c['episodes']:3d} err {c['errors']:2d}  success {m['success']:.3f}  tp {m['tp']:.3f}  score {t['score']:.3f}")
print("OVERALL", (s.get("score") or {}).get("overall"), "| partial:", s.get("partial"))
EOF
log "uploaded to $DEST/"
[ "$STATUS" = complete ] || die "finished with status $STATUS (rollout exit $ROLL_STATUS, export exit $EXPORT_STATUS)"
