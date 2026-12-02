#!/usr/bin/env bash
# Terminal 1: Start vLLM server only (decoupled from benchmark client).
#
# Usage:
#   bash start_server.sh [--profile] [--profile-dir DIR] [--port 9031] [--env KEY=VAL ...]
set -euo pipefail

MODEL=${MODEL:-/workspace/MiniCPM5-2B}
PORT=${PORT:-9031}
LOG_DIR=${LOG_DIR:-/workspace/benchmark_results/serving_opt/logs}
SERVER_LOG="${LOG_DIR}/vllm-server.log"
OPLIST_LOG="${LOG_DIR}/flaggems_ops.log"
ENABLE_PROFILE=0
PROFILE_DIR="${LOG_DIR}/traces"
PROFILE_ITERS=100
EXTRA_ENVS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      ENABLE_PROFILE=1
      shift
      ;;
    --profile-dir)
      PROFILE_DIR="$2"
      shift 2
      ;;
    --profile-iters)
      PROFILE_ITERS="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --env)
      EXTRA_ENVS+=("$2")
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$LOG_DIR"

export PYTHONPATH="/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}"
export VLLM_PLUGINS=fl
export FLAGGEMS_ENABLE_OPLIST_PATH="$OPLIST_LOG"
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1}
export PYTHONUNBUFFERED=1

for kv in "${EXTRA_ENVS[@]}"; do
  export "$kv"
done

CMD=(
  vllm serve "$MODEL"
  --port "$PORT"
  --served-model-name minicpm
  --gpu-memory-utilization 0.85
  --max-model-len 131072
  --enable-logging-iteration-details
)

if [[ "$ENABLE_PROFILE" == "1" ]]; then
  mkdir -p "$PROFILE_DIR"
  PROF_CFG=$(printf '{"profiler":"torch","torch_profiler_dir":"%s","torch_profiler_with_stack":false,"ignore_frontend":true,"max_iterations":%s}' "$PROFILE_DIR" "$PROFILE_ITERS")
  CMD+=(--profiler-config "$PROF_CFG")
  echo "Profiler enabled -> ${PROFILE_DIR} (max_iterations=${PROFILE_ITERS})"
fi

echo "Starting vLLM server on port ${PORT}..."
echo "Log: ${SERVER_LOG}"
exec "${CMD[@]}" > "$SERVER_LOG" 2>&1
