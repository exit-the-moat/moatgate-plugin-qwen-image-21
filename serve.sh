#!/bin/bash
set -euo pipefail

# Unified launcher for Qwen-Image 2.1 (& Edit / Turbo).
# Works both natively inside the Moatgate TT container (skips nested podman & host locks)
# and on bare-metal host systemd (launches a sibling TT podman container).

IN_CONTAINER=0
if [[ -f /run/.containerenv || -f /.dockerenv ]]; then
  IN_CONTAINER=1
fi

CARDS="${MOATGATE_CARDS:-${TT_VISIBLE_DEVICES:-0}}"
PORT="${MOATGATE_BACKEND_PORT:-8091}"
TOPO="${MOATGATE_TOPOLOGY:-1card}"
MODE="${QI21_MODE:-gen}"
FID="${QI21_MATMUL_FID:-LoFi}"
IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"
CNAME="moatgate-qi21-${PORT}"
PLUGIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Pick first card (single-card model)
IFS=',' read -r -a CARD_ARR <<< "$CARDS"
CARD="${CARD_ARR[0]// /}"
if [[ -z "$CARD" ]]; then
  echo "No card specified in MOATGATE_CARDS / TT_VISIBLE_DEVICES" >&2
  exit 2
fi

MODEL_DIR=""
if [[ -n "${MOATGATE_MODEL_PATHS:-}" ]]; then
  IFS=':' read -r -a MPATHS <<< "$MOATGATE_MODEL_PATHS"
  for p in "${MPATHS[@]}"; do
    [[ -d "$p" ]] || continue
    low="${p,,}"
    if [[ "$TOPO" == *"turbo"* || "$MODE" == "turbo" ]]; then
      [[ "$low" == *"turbo"* ]] && { MODEL_DIR="$p"; break; }
    else
      [[ "$low" != *"turbo"* ]] && { MODEL_DIR="$p"; break; }
    fi
  done
fi

if [[ -z "$MODEL_DIR" ]]; then
  if [[ "$TOPO" == *"turbo"* || "$MODE" == "turbo" ]]; then
    for cand in \
      "${MOATGATE_WEIGHTS_DIR:-}" \
      "${QI21_MODEL_DIR:-}" \
      "${MOATGATE_MODELS_DIR:-/data/models/hf}/Qwen/Qwen-Image-2.1-Turbo@main"; do
      [[ -n "$cand" && -d "$cand" ]] && { MODEL_DIR="$cand"; break; }
    done
  else
    for cand in \
      "${MOATGATE_WEIGHTS_DIR:-}" \
      "${QI21_MODEL_DIR:-}" \
      "${MOATGATE_MODELS_DIR:-/data/models/hf}/Qwen/Qwen-Image-2.1@d26bb61231c3"; do
      [[ -n "$cand" && -d "$cand" ]] && { MODEL_DIR="$cand"; break; }
    done
  fi
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Qwen-Image 2.1 model directory not found: ${MODEL_DIR:-unset}" >&2
  exit 3
fi

# Cache separation between Base/Edit and Turbo
BASE_CACHE="${MOATGATE_CACHE_DIR:-/data/cache/qwen-image-21}"
if [[ "$TOPO" == *"turbo"* || "$MODE" == "turbo" ]]; then
  QI21_CACHE_DIR="${QI21_CACHE_DIR:-${BASE_CACHE}/cache_turbo}"
else
  QI21_CACHE_DIR="${QI21_CACHE_DIR:-${BASE_CACHE}/cache}"
fi

WORK_ROOT="${QI21_WORK_DIR:-${BASE_CACHE}/edit}"
mkdir -p "$WORK_ROOT/jit" "$WORK_ROOT/logs" "$WORK_ROOT/tmp" "$WORK_ROOT/hf_home" "$WORK_ROOT/refcache"
if [[ ! -d "$QI21_CACHE_DIR" ]]; then
  mkdir -p "$QI21_CACHE_DIR"
fi

BASE_IMG_DIR=""
for cand in \
  "${QI21_BASE_MODEL_DIR:-}" \
  "${MOATGATE_MODELS_DIR:-/data/models/hf}/Qwen/Qwen-Image-2.1@d26bb61231c3"; do
  [[ -n "$cand" && -d "$cand" ]] && { BASE_IMG_DIR="$cand"; break; }
done

H="${TT_METAL_HOME:-/home/container_app_user/tt-metal}"
QI21_CODE_DIR="${QI21_CODE_DIR:-${PLUGIN_DIR}/engine/edit}"

# ------------------------------------------------------------------ In-container native path
if [[ "$IN_CONTAINER" -eq 1 ]]; then
  CHILD_PID=""
  CHILD_RC=1
  STOP_SIGNALLED=0
  CLEANED=0
  on_signal_container() {
    STOP_SIGNALLED=1
    cleanup_container 0
    exit "$CHILD_RC"
  }
  cleanup_container() {
    local exit_rc="${1:-$?}"
    if [[ "$CLEANED" -eq 1 ]]; then
      return
    fi
    CLEANED=1
    trap - TERM INT EXIT
    local clean=0
    if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
      if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        CHILD_RC=0
        wait "$CHILD_PID" 2>/dev/null || CHILD_RC=$?
        if [[ "$CHILD_RC" -eq 0 ]]; then
          clean=1
        fi
      elif [[ "$CHILD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$exit_rc" -eq 0 && "$CHILD_RC" -eq 0 ]]; then
      clean=1
    fi
    if [[ "$clean" -eq 1 ]]; then
      echo "MOATGATE_CLOSED"
    fi
  }
  trap on_signal_container TERM INT
  trap 'cleanup_container $?' EXIT

  if [[ -f "${PYTHON_ENV_DIR:-$H/python_env}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${PYTHON_ENV_DIR:-$H/python_env}/bin/activate"
  elif [[ -f /opt/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /opt/venv/bin/activate
  fi

  export TT_METAL_HOME="$H"
  export ARCH_NAME=blackhole
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export TT_VISIBLE_DEVICES="${CARD}"
  export TT_LOGGER_LEVEL="${TT_LOGGER_LEVEL:-Error}"
  export HF_HOME="$WORK_ROOT/hf_home/hf"
  export TT_METAL_INSPECTOR=0
  export TT_METAL_LOGS_PATH="$WORK_ROOT/logs"
  export TT_METAL_CACHE="$WORK_ROOT/jit"
  export QI21_MODEL_DIR="${MODEL_DIR}"
  export QI21_CACHE="${QI21_CACHE_DIR}"
  export QI21_CACHE_DIR="${QI21_CACHE_DIR}"
  export QI21_WORK_DIR="${WORK_ROOT}"
  export QI21_REFCACHE="${QI21_REFCACHE:-${WORK_ROOT}/refcache}"
  export QI21_MODE="${MODE}"
  export QI21_MATMUL_FID="${FID}"
  export SERVE_HOST="127.0.0.1"
  export SERVE_PORT="${PORT}"
  export PYTHONDONTWRITEBYTECODE=1
  export PYTHONPATH="$H:$H/ttnn:${QI21_CODE_DIR}:${PLUGIN_DIR}/engine"

  if [[ -d "$QI21_CODE_DIR" ]]; then
    cd "$QI21_CODE_DIR"
  fi
  python3 -u "$PLUGIN_DIR/adapter/serve_qi21.py" &
  CHILD_PID=$!
  CHILD_RC=0
  wait "$CHILD_PID" || CHILD_RC=$?
  CHILD_PID=""
  exit "$CHILD_RC"
fi

# ------------------------------------------------------------------ Host bare-metal sibling podman path
ACQUIRED_LOCK=""
POD_PID=""
POD_RC=1
STOP_SIGNALLED=0
CLEANED=0

on_signal() {
  STOP_SIGNALLED=1
  cleanup 0
  exit "$POD_RC"
}

cleanup() {
  local exit_rc="${1:-$?}"
  if [[ "$CLEANED" -eq 1 ]]; then
    return
  fi
  CLEANED=1
  trap - TERM INT EXIT
  local clean=0
  if [[ "$STOP_SIGNALLED" -eq 1 ]]; then
    echo "Closing qwen-image-21 container ${CNAME}..."
    podman stop -t 20 "$CNAME" >/dev/null 2>&1 || true
    if [[ -n "$POD_PID" ]]; then
      POD_RC=0
      wait "$POD_PID" 2>/dev/null || POD_RC=$?
      if [[ "$POD_RC" -eq 0 ]]; then
        clean=1
      fi
    elif [[ "$POD_RC" -eq 0 ]]; then
      clean=1
    fi
  elif [[ "$exit_rc" -eq 0 && "$POD_RC" -eq 0 ]]; then
    clean=1
  fi
  podman rm -f "$CNAME" >/dev/null 2>&1 || true
  if [[ -n "$ACQUIRED_LOCK" ]]; then
    rm -rf "$ACQUIRED_LOCK" || true
  fi
  if [[ "$clean" -eq 1 ]]; then
    echo "MOATGATE_CLOSED"
  fi
}
trap on_signal TERM INT
trap 'cleanup $?' EXIT

LOCK_DIR="${MOATGATE_LOCK_DIR:-/var/run/moatgate}"
mkdir -p "$LOCK_DIR"
lk="${LOCK_DIR}/card${CARD}.lock"
if ! mkdir "$lk" 2>/dev/null; then
  echo "LOCK_BUSY $lk: $(cat "$lk/owner" 2>/dev/null || echo unknown)" >&2
  exit 98
fi
printf 'moatgate-qi21 cards=%s port=%s topo=%s %s\n' "$CARD" "$PORT" "$TOPO" "$(date -Iseconds)" > "$lk/owner"
ACQUIRED_LOCK="$lk"

podman rm -f "$CNAME" >/dev/null 2>&1 || true

EXTRA_MOUNTS=()
if [[ "$TOPO" == *"turbo"* || "$MODE" == "turbo" ]]; then
  EXTRA_MOUNTS+=(-v "${MODEL_DIR}:/models/qwen-image-2.1:ro")
  if [[ -n "$BASE_IMG_DIR" ]]; then
    EXTRA_MOUNTS+=(-v "${BASE_IMG_DIR}:/models/qwen-image-2.1-base:ro")
    for sub in processor text_encoder vae; do
      [[ -d "${BASE_IMG_DIR}/${sub}" ]] && EXTRA_MOUNTS+=(-v "${BASE_IMG_DIR}/${sub}:/models/qwen-image-2.1/${sub}:ro")
    done
  fi
else
  EXTRA_MOUNTS+=(-v "${MODEL_DIR}:/models/qwen-image-2.1:ro")
fi

N="$WORK_ROOT"
podman run --rm --name "$CNAME" --network=host \
  --device /dev/tenstorrent --security-opt=label=disable --ipc=host \
  --memory=44g --memory-swap=48g \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v "${QI21_CODE_DIR}:${QI21_CODE_DIR}:ro" \
  -v "$PLUGIN_DIR:/plugin:ro" \
  -v "$N:$N" \
  -v "${QI21_CACHE_DIR}:${QI21_CACHE_DIR}" \
  -v "$N/tmp:/tmp" \
  -v "$N/hf_home:/root/.cache" \
  "${EXTRA_MOUNTS[@]}" \
  -e "TT_METAL_HOME=$H" \
  -e "ARCH_NAME=blackhole" \
  -e "HF_HUB_OFFLINE=1" \
  -e "TRANSFORMERS_OFFLINE=1" \
  -e "TT_VISIBLE_DEVICES=${CARD}" \
  -e "TT_LOGGER_LEVEL=Error" \
  -e "HF_HOME=/root/.cache/hf" \
  -e "TT_METAL_INSPECTOR=0" \
  -e "TT_METAL_LOGS_PATH=$N/logs" \
  -e "TT_METAL_CACHE=$N/jit" \
  -e "QI21_MODEL_DIR=/models/qwen-image-2.1" \
  -e "QI21_CACHE=${QI21_CACHE_DIR}" \
  -e "QI21_CACHE_DIR=${QI21_CACHE_DIR}" \
  -e "QI21_WORK_DIR=$N" \
  -e "QI21_REFCACHE=$N/refcache" \
  -e "QI21_MODE=${MODE}" \
  -e "QI21_MATMUL_FID=${FID}" \
  -e "SERVE_HOST=127.0.0.1" \
  -e "SERVE_PORT=${PORT}" \
  -e "PYTHONDONTWRITEBYTECODE=1" \
  -w "${QI21_CODE_DIR}" --user root --entrypoint /bin/bash "$IMG" -c \
  "source \$PYTHON_ENV_DIR/bin/activate; export PYTHONPATH=$H:$H/ttnn:${QI21_CODE_DIR}:/plugin/engine; exec python3 -u /plugin/adapter/serve_qi21.py" &

POD_PID=$!
POD_RC=0
wait "$POD_PID" || POD_RC=$?
POD_PID=""
exit "$POD_RC"
