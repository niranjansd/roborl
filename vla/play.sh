#!/usr/bin/env bash
# Watch the VLA play a RoboEval task live in a MuJoCo viewer on this machine (CPU only; see vla/play.py for the keys),
# or replay a recorded cloud eval episode's own actions in it.
#
#   vla/play.sh <ckpt dir | s3://.../<run>/<ckpt>/ | <run>/<ckpt> | stub | random> [task] [seed] [play.py flags...]
#   vla/play.sh replay <eval run | eval run dir> [task] [eval episode] [play.py flags...]
#
#   vla/play.sh random LiftPot 3                    # untrained random-init expert: meaningless actions, arms move
#   vla/play.sh stub CubeHandover                   # zero motion, grippers open (no model; tests the plumbing)
#   vla/play.sh nano_bc1/ckpt_001000k PackBox 7      # = $ROBORL_S3/vla/runs/nano_bc1/ckpt_001000k/ (downloaded once)
#   vla/play.sh s3://bucket/prefix/vla/runs/nano_bc1/ckpt_003000k/ LiftTray 0 --replan 30 --samples 8
#   vla/play.sh ~/data/learnrl/vla_ckpt/nano_bc1/ckpt_003000k RotateValve 0 --headless --steps 64
#   vla/play.sh replay nano_bc1_1M LiftPot 0          # ~/data/learnrl/vla_eval/nano_bc1_1M/: its LiftPot episode 0
#   vla/play.sh replay nano_bc1_1M LiftPot 1 --headless --png-steps 0,40,end
#
# seed < 100000 = evaluation episode index (seed 100000 * (1 + task index) + i, as anyscale/jobs/eval_vla.sh), else a
# raw seed. s3 checkpoints land in ~/data/learnrl/vla_ckpt/<run>/<ckpt>/ (config.json + expert.pt only; aws profile
# from roborl/.env ROBORL_AWS_PROFILE, default "ml"). The policy server (vla/serve.py, ../.venv-vla) runs in the
# background on a free port with CUDA hidden and is stopped when the viewer exits; its log is in
# ~/data/learnrl/vla_play/logs/. Env: PLAY_TORCH_THREADS caps the server's CPU threads (default: torch's choice).
# replay: no policy server; the episode's recorded env actions are applied step by step and every step is checked
# against the recording (play.py --replay). The run is a dir with episodes.jsonl + stores/, or its name under
# ~/data/learnrl/vla_eval/.
# Both modes run the simulator with OPENBLAS_CORETYPE=Zen (override by setting it): the OpenBLAS kernels of the eval
# node (AMD EPYC). The IK inside env.step uses np.linalg.svd and kernels round differently; this CPU's own pick
# (Prescott) makes replays drift by centimetres. With Zen a replay is bit-exact, and live the sim matches the cloud's:
# what still differs from the eval is the policy (CPU fp32 here vs GPU bf16 there, and the flow noise).
set -Eeuo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROBORL=$(dirname "$HERE")
LEARNRL=$(dirname "$ROBORL")
RES=${ROBOEVAL_SOLUTION:-$LEARNRL/RoboEvalSolution}
VLA_PY=${VLA_PY:-$LEARNRL/.venv-vla/bin/python}
SIM_PY=$RES/.venv-sim/bin/python
CKPT_ROOT=${VLA_CKPT_ROOT:-$HOME/data/learnrl/vla_ckpt}
LOGDIR=$HOME/data/learnrl/vla_play/logs
SIM_ENV=(CUDA_VISIBLE_DEVICES= DISPLAY="${DISPLAY:-:0}" OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-Zen}")
USAGE="usage: vla/play.sh <ckpt dir | s3://.../<run>/<ckpt>/ | <run>/<ckpt> | stub | random> [task] [seed] [play.py flags]
       vla/play.sh replay <eval run | eval run dir> [task] [eval episode] [play.py flags]"

die() { echo "play.sh: $*" >&2; exit 1; }
[ $# -ge 1 ] || die "$USAGE"
case $1 in -h|--help) sed -n '2,27p' "${BASH_SOURCE[0]}"; exit 0;; esac
if [ "$1" = replay ]; then  # a recorded eval episode: no policy server, only the simulator venv
  shift
  [ $# -ge 1 ] && [[ $1 != -* ]] || die "usage: vla/play.sh replay <eval run | eval run dir> [task] [eval episode] [flags]"
  RUN=$1; shift
  [ -d "$RUN" ] && RUN=$(cd "$RUN" && pwd)  # a relative dir, before the cd below
  TASK=LiftPot; SEED=0
  if [ $# -ge 1 ] && [[ $1 != -* ]]; then TASK=$1; shift; fi
  if [ $# -ge 1 ] && [[ $1 != -* ]]; then SEED=$1; shift; fi
  [ -x "$SIM_PY" ] || die "no simulator venv at $SIM_PY (set ROBOEVAL_SOLUTION)"
  cd "$RES"
  exec env "${SIM_ENV[@]}" "$SIM_PY" "$ROBORL/vla/play.py" --replay "$RUN" --task "$TASK" --seed "$SEED" \
    --roboeval-solution "$RES" "$@"
fi
CKPT=$1; shift
TASK=LiftPot; SEED=0
if [ $# -ge 1 ] && [[ $1 != -* ]]; then TASK=$1; shift; fi
if [ $# -ge 1 ] && [[ $1 != -* ]]; then SEED=$1; shift; fi
EXTRA=("$@")
[ -x "$VLA_PY" ] || die "no torch venv python at $VLA_PY (set VLA_PY)"
[ -x "$SIM_PY" ] || die "no simulator venv at $SIM_PY (set ROBOEVAL_SOLUTION)"
mkdir -p "$LOGDIR"

env_value() { [ -f "$ROBORL/.env" ] && sed -n "s/^$1=//p" "$ROBORL/.env" | tail -n 1 | tr -d '"' || true; }

fetch_s3() {  # $1 = s3 uri of a checkpoint dir -> prints the local dir
  local uri=${1%/} profile run ck dir
  ck=$(basename "$uri"); run=$(basename "$(dirname "$uri")")
  dir=$CKPT_ROOT/$run/$ck
  if [ -f "$dir/expert.pt" ] && [ -f "$dir/config.json" ]; then echo "$dir"; return; fi
  profile=${AWS_PROFILE:-$(env_value ROBORL_AWS_PROFILE)}; profile=${profile:-ml}
  echo "downloading $uri/ -> $dir/ (aws profile $profile)" >&2
  mkdir -p "$dir"
  if ! aws --profile "$profile" s3 cp --only-show-errors "$uri/config.json" "$dir/config.json.part" >&2 \
      || ! aws --profile "$profile" s3 cp --only-show-errors "$uri/expert.pt" "$dir/expert.pt.part" >&2; then
    rm -f "$dir"/*.part; rmdir "$dir" "$(dirname "$dir")" 2>/dev/null || true
    die "could not download $uri/{config.json,expert.pt}"
  fi
  mv "$dir/config.json.part" "$dir/config.json"
  mv "$dir/expert.pt.part" "$dir/expert.pt"
  echo "$dir"
}

make_random() {  # $1 = dir: an untrained expert (seed 0) with the nano architecture; the frozen VLM loads as usual
  mkdir -p "$1"
  cat > "$1/config.json" <<'EOF'
{"name": "random_init", "cameras": ["head", "left_wrist", "right_wrist"], "expert": {"depth": 30, "width": 432, "mlp": 1152, "heads": 9, "kv": 3, "hd": 64, "rope_theta": 100000.0}, "vlm_revision": "main"}
EOF
  (cd "$ROBORL" && CUDA_VISIBLE_DEVICES= "$VLA_PY" - "$1" <<'EOF'
import json, sys, torch
sys.path.insert(0, ".")
from vla.model import Expert, ExpertCfg
d = sys.argv[1]
torch.manual_seed(0)
cfg = json.load(open(f"{d}/config.json"))
torch.save(Expert(ExpertCfg(**cfg["expert"])).state_dict(), f"{d}/expert.pt")
print(f"wrote a random-init expert to {d}/expert.pt")
EOF
  )
}

case $CKPT in
  stub) SERVER_ARGS=(--stub) ;;
  random)
    DIR=$CKPT_ROOT/random_init
    [ -f "$DIR/expert.pt" ] || make_random "$DIR"
    SERVER_ARGS=(--ckpt "$DIR" --device cpu) ;;
  s3://*) SERVER_ARGS=(--ckpt "$(fetch_s3 "$CKPT")" --device cpu) ;;
  *)
    if [ -f "$CKPT/expert.pt" ]; then
      SERVER_ARGS=(--ckpt "$(cd "$CKPT" && pwd)" --device cpu)
    elif [[ $CKPT =~ ^[A-Za-z0-9._-]+/ckpt_[0-9]+k/?$ ]]; then  # <run>/<ckpt> under $ROBORL_S3/vla/runs/
      if [ -f "$CKPT_ROOT/${CKPT%/}/expert.pt" ]; then SERVER_ARGS=(--ckpt "$CKPT_ROOT/${CKPT%/}" --device cpu)
      else
        S3=$(env_value ROBORL_S3); [ -n "$S3" ] || die "ROBORL_S3 not set in $ROBORL/.env"
        SERVER_ARGS=(--ckpt "$(fetch_s3 "${S3%/}/vla/runs/${CKPT%/}")" --device cpu)
      fi
    else
      die "not a checkpoint dir (config.json + expert.pt), s3:// uri, <run>/<ckpt>, stub or random: $CKPT"
    fi ;;
esac

PORT=$("$SIM_PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
LOG=$LOGDIR/server_$(date +%Y%m%d-%H%M%S)_$PORT.log
THREADS=()
[ -n "${PLAY_TORCH_THREADS:-}" ] && THREADS=(env OMP_NUM_THREADS="$PLAY_TORCH_THREADS" MKL_NUM_THREADS="$PLAY_TORCH_THREADS")
SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "policy server: ${SERVER_ARGS[*]} on 127.0.0.1:$PORT (log $LOG)"
(cd "$ROBORL" && exec "${THREADS[@]}" env CUDA_VISIBLE_DEVICES= ROBOEVAL_SOLUTION="$RES" HF_HUB_DISABLE_PROGRESS_BARS=1 \
   "$VLA_PY" -I vla/serve.py "${SERVER_ARGS[@]}" --host 127.0.0.1 --port "$PORT" --stats-interval 600) > "$LOG" 2>&1 &
SERVER_PID=$!
t0=$(date +%s)
until CUDA_VISIBLE_DEVICES= ROBOEVAL_SOLUTION="$RES" "$VLA_PY" -I "$ROBORL/vla/serve.py" --ping "ws://127.0.0.1:$PORT" \
      --timeout 3 > /dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 30 "$LOG"; die "the policy server exited during start-up"; }
  [ $(( $(date +%s) - t0 )) -lt 900 ] || { tail -n 30 "$LOG"; die "the policy server is not up after 900 s"; }
  sleep 1
done
echo "policy server up after $(( $(date +%s) - t0 )) s; starting the viewer ($TASK, seed $SEED)"

cd "$RES"
set +e
env "${SIM_ENV[@]}" "$SIM_PY" "$ROBORL/vla/play.py" \
  --server "ws://127.0.0.1:$PORT" --task "$TASK" --seed "$SEED" --roboeval-solution "$RES" "${EXTRA[@]}"
STATUS=$?
set -e
exit $STATUS
