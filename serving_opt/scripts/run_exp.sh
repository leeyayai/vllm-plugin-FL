#!/usr/bin/env bash
# Terminal 2: Run benchmark + metrics collection against an already-running vLLM server.
#
# Usage:
#   bash run_exp.sh <tag> [--4k | --full | --cases JSON] [--port 9031] [--trace-dir DIR]
#
# Examples:
#   bash run_exp.sh phase1_4k --4k
#   bash run_exp.sh phase1_full --full
#   bash run_exp.sh phase1_4k_prof --4k --trace-dir /workspace/benchmark_results/serving_opt/logs/traces
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

TAG=${1:?Usage: bash run_exp.sh <tag> [--4k | --full | --cases JSON] [--port 9031] [--trace-dir DIR]}
shift

MODEL=${MODEL:-/workspace/MiniCPM5-2B}
PORT=${PORT:-9031}
CASES='[[4096,1024,64,256],[16384,1024,64,128]]'
SERVER_LOG=${SERVER_LOG:-/workspace/benchmark_results/serving_opt/logs/vllm-server.log}
OUT_BASE=${OUT_BASE:-/workspace/benchmark_results/serving_opt/runs}
TRACE_DIR=""
ENABLE_PROFILE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --4k)
      CASES='[[4096,1024,64,256]]'
      shift
      ;;
    --full)
      CASES='[[4096,1024,64,256],[16384,1024,64,128]]'
      shift
      ;;
    --cases)
      CASES="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --server-log)
      SERVER_LOG="$2"
      shift 2
      ;;
    --profile)
      ENABLE_PROFILE=1
      shift
      ;;
    --trace-dir)
      TRACE_DIR="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

# Verify server is already up
if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: vLLM server is not healthy on http://127.0.0.1:${PORT}/health. Start start_server.sh first." >&2
  exit 1
fi

TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="${OUT_BASE}/${TAG}_${TS}"
mkdir -p "$OUT_DIR"

COLLECT_ARGS=(
  --base-url "http://127.0.0.1:${PORT}"
  --server-log "$SERVER_LOG"
  --output-dir "$OUT_DIR"
  --client-cwd "$OUT_DIR"
  --interval 1
)

if [[ "$ENABLE_PROFILE" == "1" ]]; then
  TRACE_DIR="${TRACE_DIR:-/workspace/benchmark_results/serving_opt/logs/traces}"
  COLLECT_ARGS+=(--profile-operators --trace-dir "$TRACE_DIR")
elif [[ -n "$TRACE_DIR" ]]; then
  COLLECT_ARGS+=(--trace-dir "$TRACE_DIR")
fi

echo "============================================================"
echo "TAG        : ${TAG}"
echo "CASES      : ${CASES}"
echo "RESULT_DIR : ${OUT_DIR}"
echo "============================================================"

cd /workspace
python3 "${HERE}/collect_run_metrics.py" \
  "${COLLECT_ARGS[@]}" \
  -- \
  python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
    --model "$MODEL" \
    --served-model-name minicpm \
    --port "$PORT" \
    --test-cases "$CASES"

echo "============================================================"
echo "DONE       : ${OUT_DIR}"
echo "PLOTS      : ${OUT_DIR}/plots/"
echo "CSV        : ${OUT_DIR}/benchmark_results/"
if [[ -f "${OUT_DIR}/kernel_summary.json" ]]; then
  echo "--- kernel_summary.json ---"
  python3 - "${OUT_DIR}/kernel_summary.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
print(json.dumps({
    "target_kernel_counts": data.get("target_kernel_counts", {}),
    "regression_watch": data.get("regression_watch", {}),
}, indent=2))
PY
fi
echo "============================================================"
