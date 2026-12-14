#!/usr/bin/env bash
# I2, the matched-scene evaluator (roadmap/i2_eval.py): one frozen generator + frozen DSRL actors, an explicit list of
# LiftTray episodes (seed, arm, actor, repeat, eps), on one Anyscale GPU node. Nothing learns. Results go to
# $ROBORL_S3/vla/roadmap/<run name>/ every UPLOAD_EVERY_MIN minutes and at the end (a timeout loses at most that).
#
# Submit from the roborl root (dry run without --submit; cost guards in anyscale/submit.py). JOB_HOURS must equal
# --hours: the env workers stop RESERVE_MIN before the job's timeout, so the summary and the upload always run.
#
#   .venv/bin/python anyscale/submit.py roadmap-b12-2M --instance g6.xlarge --hours 3.5 \
#       --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets==15.0.1,boto3,matplotlib,uv \
#       --env JOB_HOURS=3.5 -- bash roadmap/jobs/i2_eval.sh roadmap/plans/b12_2M.json b12_2M
#
# Arguments: <plan>      a plan JSON under the roborl root (roadmap/i2_eval.py plan ...): the generator and actor
#                        checkpoints (paths under $ROBORL_S3), the seed sets and the blocks of episodes
#            <run name>  [A-Za-z0-9._-]+; results under $ROBORL_S3/vla/roadmap/<run name>/
# Optional env (submit.py --env KEY=VALUE): JOB_HOURS (3.5; = --hours), RESERVE_MIN (10), WORKERS (3),
#   ENVS_PER_WORKER (3), UPLOAD_EVERY_MIN (5), RESUME (0: refuse an existing run name; 1: continue it, skipping the
#   episodes already in its episodes.jsonl), OVERWRITE (0), ROBORL_WORK, GPUS (EGL device, 0), PORT, DEVICE (cuda).
#   Local glue test: RES_DIR=<RoboEvalSolution checkout with .venv-sim at 05b530d> skips apt / clone / venv,
#   ROBORL_S3 may be a file:// dir, DEVICE=cpu runs the policy on the CPU and renders with llvmpipe (no GPU touched);
#   `python` must then be the torch venv's (PATH=<.venv-vla>/bin:$PATH); SERVER_THREADS (4), HF_HOME (reuse a cache).
#
# Throughput (measured in E2's DSRL v4 runs on g6.xlarge, the same 9 env slots, no learning during the final test
# rounds): 80 LiftTray test episodes in 188-262 s, ~6.8 policy decisions/s, ~1,250-1,450 episodes/h. Eval only, the
# server does no gradient steps, so this is the expected rate. The b12 plan (1,840 episodes, ~36k decisions) then
# takes ~1.5 h + ~10 min of setup: ~$1.8 at $1.006/h; worst case at --hours 3.5: $3.62.
#
# Stages: node -> S3 check (or resume) -> GL libs -> clone RoboEvalSolution @ 05b530d -> patches -> .venv-sim (=
# dsrl.sh) -> checkpoints (generator + actors) -> server (roadmap/i2_eval.py; waits for ping) -> env workers
# (vla/dsrl_client.py, until the server says stop or the timeout) -> summary -> final upload.
set -Eeuo pipefail

USAGE="usage: i2_eval.sh <plan json> <run name>"
PLAN_ARG=${1:?$USAGE}
RUN=${2:?$USAGE}
JOB_HOURS=${JOB_HOURS:-3.5}
RESERVE_MIN=${RESERVE_MIN:-10}
WORKERS=${WORKERS:-3}
ENVS_PER_WORKER=${ENVS_PER_WORKER:-3}
UPLOAD_EVERY_MIN=${UPLOAD_EVERY_MIN:-5}
RESUME=${RESUME:-0}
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
PLAN=$ROOT/${PLAN_ARG#"$ROOT"/}
[ -f "$PLAN" ] || die "no plan at $PLAN"
[[ ${ROBORL_S3:-} == s3://* || ( -n ${RES_DIR:-} && ${ROBORL_S3:-} == file://* ) ]] \
  || die "ROBORL_S3 is not an s3:// prefix (submit.py sets it)"
[[ $DEVICE == cuda || $DEVICE == cpu ]] || die "DEVICE must be cuda or cpu"
python - "$JOB_HOURS" "$RESERVE_MIN" <<'EOF' || die "JOB_HOURS / RESERVE_MIN must be numbers with JOB_HOURS x 60 > RESERVE_MIN + 30"
import sys; h, r = map(float, sys.argv[1:]); assert h * 60 > r + 30
EOF
S3=${ROBORL_S3%/}
DEST="$S3/vla/roadmap/$RUN"

WORK=""
for d in ${ROBORL_WORK:-} /mnt/local_storage "$HOME" /tmp; do
  if mkdir -p "$d/roborl_i2" 2>/dev/null && [ -w "$d/roborl_i2" ]; then WORK=$d/roborl_i2; break; fi
done
[ -n "$WORK" ] || die "no writable scratch dir"
OUT=$WORK/out/$RUN
RES=${RES_DIR:-$WORK/RoboEvalSolution}
CKPT_DIR=$WORK/ckpt/$RUN
ACTOR_DIR=$WORK/actors/$RUN
rm -rf "$OUT"
mkdir -p "$OUT/logs"
: > "$OUT/stages.txt"
exec > >(tee -a "$OUT/logs/i2_job.log") 2>&1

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
upload_all() { "${S3U[@]}" upload "$OUT" "$DEST" --exclude '*.part' > /dev/null || log "WARNING: upload failed"; }
uploader() { while sleep $(( UPLOAD_EVERY_MIN * 60 )); do upload_all; done; }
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
  [ -n "$UPLOADER_PID" ] && kill "$UPLOADER_PID" 2>/dev/null
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    log "stopping the server (pid $SERVER_PID; SIGTERM writes status and summary)"
    stop_pid "$SERVER_PID" 60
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
log "run $RUN | plan ${PLAN#"$ROOT"/} | device $DEVICE | workers $WORKERS x $ENVS_PER_WORKER | job hours $JOB_HOURS | resume $RESUME"
log "roborl $ROOT (commit ${GIT_COMMIT:-?}) | scratch $WORK | dest $DEST/"
log "host $(hostname) | $(nproc) vCPU | $(python -V 2>&1) at $(command -v python)"
free -g || true
if [ "$DEVICE" = cuda ]; then nvidia-smi || die "no GPU (nvidia-smi failed)"; fi
NEED="torch, transformers, scipy, msgpack, websockets, numpy, PIL"
[[ $DEST == s3://* ]] && NEED="boto3, $NEED"
PYI=-I
if ! python -I -c "import $NEED" 2>/dev/null; then
  python -c "import $NEED" || die "the job's pip list is missing packages (see the import error above)"
  log "WARNING: packages import only without -I (user site-packages?): running our scripts without -I"
  PYI=""
fi
if [ "$DEVICE" = cuda ]; then
  python $PYI -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
else
  export CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe  # no GPU at all (local smoke)
  GPUS=""
fi
read -r GEN_S3 N_EPISODES < <(python - "$PLAN" <<'EOF'
import json, sys
p = json.load(open(sys.argv[1]))
n = sum(len(p["seed_sets"][s]) * b["reps"] for b in p["blocks"] for s in b["seeds"])
print(p["generator"]["s3"], n)
EOF
)
log "generator $GEN_S3 | $N_EPISODES episodes in the plan"

# ── S3: the run name is free (or resumed), and we can write ─────────────────
stage s3-check
if "${S3U[@]}" exists "$DEST"; then
  if [ "$RESUME" = 1 ]; then
    for f in episodes.jsonl errors.jsonl; do
      "${S3U[@]}" download "$DEST/$f" "$OUT" > /dev/null 2>&1 && log "resume: $f $(wc -l < "$OUT/$f") lines" || true
    done
  elif [ "$OVERWRITE" = 1 ]; then
    log "WARNING: $DEST/ exists, OVERWRITE=1: files will be replaced"
  else
    die "$DEST/ already has objects: RESUME=1 to continue it, or pick another run name"
  fi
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

# ── checkpoints: the generator and every actor of the plan ───────────────────
stage checkpoint
rm -rf "$CKPT_DIR" "$ACTOR_DIR"
"${S3U[@]}" download "$S3/$GEN_S3" "$CKPT_DIR"
[ -f "$CKPT_DIR/expert.pt" ] && [ -f "$CKPT_DIR/config.json" ] || die "no expert.pt + config.json under $S3/$GEN_S3"
python - "$PLAN" <<'EOF' > "$WORK/actors_$RUN.txt"
import json, sys
for a in json.load(open(sys.argv[1]))["actors"].values():
    print(a["s3"], a["file"])
EOF
while read -r key file; do
  tmp=$WORK/actor_dl_$RUN
  rm -rf "$tmp"
  "${S3U[@]}" download "$S3/$key" "$tmp" > /dev/null
  mkdir -p "$ACTOR_DIR"
  mv "$tmp/$(basename "$key")" "$ACTOR_DIR/$file"
done < "$WORK/actors_$RUN.txt"
ls -la "$CKPT_DIR" "$ACTOR_DIR"

# ── server: frozen generator + frozen actors, the plan's episodes ────────────
stage server
export HF_HOME=${HF_HOME:-$WORK/hf} HF_HUB_DISABLE_PROGRESS_BARS=1
THREADS=2; [ "$DEVICE" = cpu ] && THREADS=${SERVER_THREADS:-4}  # on the GPU node the sim workers need the cores
RES_FLAG=(); [ "$RESUME" = 1 ] && RES_FLAG=(--resume)
OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS ROBOEVAL_SOLUTION=$RES python $PYI "$ROOT/roadmap/i2_eval.py" serve \
  --plan "$PLAN" --ckpt "$CKPT_DIR" --actor-dir "$ACTOR_DIR" --out "$OUT" --device "$DEVICE" --port "$PORT" \
  --host 127.0.0.1 "${RES_FLAG[@]}" > "$OUT/logs/server.log" 2>&1 &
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
kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 30 "$OUT/logs/server.log"; die "the server exited (port $PORT taken?)"; }
python - "$OUT/server_metadata.json" "$CKPT_DIR" <<'EOF' || die "the server on port $PORT is not this job's I2 server"
import json, os, sys
m = json.load(open(sys.argv[1]))
m = m.get("metadata", m)
assert m.get("server") == "roborl/roadmap/i2_eval.py", m.get("server")
assert os.path.realpath(m.get("checkpoint", "")) == os.path.realpath(sys.argv[2]), m.get("checkpoint")
print(f"server: chunk length {m.get('action_horizon')}, {m.get('replan', 8)} actions executed per decision")
EOF
grep -v '^\s*$' "$OUT/logs/server.log" | tail -n 5 || true
uploader &
UPLOADER_PID=$!

# ── env workers (simulator venv), until the server says stop or the reserve ──
stage eval
LEFT_S=$(python -c "print(int($JOB_HOURS * 3600 - ($(date +%s) - $T_START) - $RESERVE_MIN * 60))")
log "client timeout ${LEFT_S} s (reserve $RESERVE_MIN min for the summary and the upload)"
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
for _ in $(seq 1 90); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$SERVER_PID" 2>/dev/null; then log "server still running 90 s after the client: SIGTERM"; stop_pid "$SERVER_PID" 60; fi
SERVER_PID=""
grep -E "b1_|b2_|b7_|s_|final|ERROR|Traceback" "$OUT/logs/server.log" | tail -n 20 || true

# ── summary ──────────────────────────────────────────────────────────────────
stage summary
python $PYI "$ROOT/roadmap/i2_eval.py" summary "$OUT" > /dev/null || log "WARNING: summary failed"
python - "$OUT" "$N_EPISODES" <<'EOF'
import json, sys
from pathlib import Path
out, n = Path(sys.argv[1]), int(sys.argv[2])
s = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {"episodes": 0, "blocks": {}}
for b, v in s["blocks"].items():
    print(f"{b:16s} {v['arm']:9s} actor {v['actor'] or '-':4s} eps {v['eps']:<4g}: {v['successes']:4d} / {v['n']:4d} = "
          f"{v['rate']:.3f}  [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  errors {v['errors']}")
print(f"{s['episodes']} of {n} episodes")
EOF
PHASE=$(python -c "import json; print(json.load(open('$OUT/status.json')).get('phase', '?'))" 2>/dev/null || echo "?")
if [ "$CLIENT_STATUS" = 0 ] && [ "$PHASE" = done ]; then STATUS=complete; else STATUS=partial; fi
STAGE=done
[ "$STATUS" = complete ] || die "finished with status $STATUS (client exit $CLIENT_STATUS, server phase $PHASE); RESUME=1 continues it"
