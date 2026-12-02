#!/usr/bin/env bash
# Unified MiniCPM5-2B MetaX C500 serving benchmark + metrics + profiler entrypoint.
#
# Default test cases (official competition suite):
#   [[4096,1024,64,256],[16384,1024,64,128]]
#
# Usage:
#   bash run_bench.sh <tag> [--no-profile] [--keep-traces] [--profile-iters 100] \
#                     [--port 9031] [--model /workspace/MiniCPM5-2B] \
#                     [--env KEY=VAL ...]
#
# Examples:
#   # 1) Standard run (metrics + GPU util + warmup-window profiler + plots)
#   bash run_bench.sh phase1_baseline
#
#   # 2) Pure benchmark run without profiler overhead
#   bash run_bench.sh phase1_clean --no-profile
#
#   # 3) A/B run with extra environment overrides
#   bash run_bench.sh ab_vendor_smallops \
#     --env "VLLM_FL_PER_OP=rms_norm=vendor:metax|flagos;silu_and_mul=vendor:metax|flagos;rotary_embedding=vendor:metax|flagos"
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

TAG=${1:?Usage: bash run_bench.sh <tag> [--no-profile] [--keep-traces] [--port 9031] [--env KEY=VAL ...]}
shift

MODEL=${MODEL:-/workspace/MiniCPM5-2B}
PORT=${PORT:-9031}
CASES=${CASES:-'[[4096,1024,64,256],[16384,1024,64,128]]'}
OUT_BASE=${OUT_BASE:-/workspace/benchmark_results/serving_opt}
PROFILE=1
KEEP_TRACES=0
PROFILE_ITERS=100
EXTRA_ENVS=()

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
    --no-profile)
      PROFILE=0
      shift
      ;;
    --keep-traces)
      KEEP_TRACES=1
      shift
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
    --out-base)
      OUT_BASE="$2"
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

TS=$(date +%Y%m%d_%H%M%S)
OUT_DIR="${OUT_BASE}/${TAG}_${TS}"
mkdir -p "$OUT_DIR"

# Clean stale vLLM processes on this host
pkill -f "vllm serve $MODEL" 2>/dev/null || true
pkill -f "EngineCor" 2>/dev/null || true
sleep 5

# Clean conflicting env vars before applying explicit overrides
unset FL_TRACE_DIR VLLM_FL_PER_OP VLLM_FL_USE_FLAGGEMS_ATTN VLLM_FL_FLAGOS_BLACKLIST_APPEND
export PYTHONPATH="/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}"
export VLLM_PLUGINS=fl
export FLAGGEMS_ENABLE_OPLIST_PATH="${OUT_DIR}/flaggems_ops.log"
export PYTHONUNBUFFERED=1

for kv in "${EXTRA_ENVS[@]}"; do
  export "$kv"
done

# Record git / package / env manifest for reproducibility
{
  echo "timestamp=$(date -Is)"
  echo "tag=${TAG}"
  echo "model=${MODEL}"
  echo "port=${PORT}"
  echo "cases=${CASES}"
  echo "profile=${PROFILE} (iters=${PROFILE_ITERS}, keep_traces=${KEEP_TRACES})"
  echo "extra_envs=${EXTRA_ENVS[*]:-none}"
  echo "--- vllm-plugin-FL ---"
  git -C /workspace/vllm-plugin-FL rev-parse HEAD 2>/dev/null || true
  git -C /workspace/vllm-plugin-FL status --short 2>/dev/null || true
  echo "--- FlagGems ---"
  git -C /workspace/FlagGems rev-parse HEAD 2>/dev/null || true
  git -C /workspace/FlagGems status --short 2>/dev/null || true
  echo "--- pip ---"
  python3 -m pip show vllm-plugin-fl flag-gems vllm 2>/dev/null || true
} > "${OUT_DIR}/env_manifest.txt" 2>&1

# Wrap the server command in a launcher script so that --launch-server (nargs="+")
# receives a single token and argparse never sees vllm's own --port/--model flags.
# It also leaves the exact server command in the result dir for reproducibility.
LAUNCH_SCRIPT="${OUT_DIR}/launch_server.sh"
cat > "$LAUNCH_SCRIPT" <<EOF
#!/usr/bin/env bash
exec vllm serve "${MODEL}" \\
  --port "${PORT}" \\
  --served-model-name minicpm \\
  --gpu-memory-utilization 0.85 \\
  --max-model-len 131072 "\$@"
EOF
chmod +x "$LAUNCH_SCRIPT"

# collect_run_metrics.py's own options first ...
COLLECT_ARGS=(
  --base-url "http://127.0.0.1:${PORT}"
  --output-dir "$OUT_DIR"
  --interval 1
  --client-cwd "$OUT_DIR"
)

if [[ "$PROFILE" == "1" ]]; then
  COLLECT_ARGS+=(--profile-operators --profile-iterations "$PROFILE_ITERS")
  if [[ "$KEEP_TRACES" == "1" ]]; then
    COLLECT_ARGS+=(--keep-traces)
  fi
fi

# ... --launch-server last among them
COLLECT_ARGS+=(--launch-server "$LAUNCH_SCRIPT")

echo "============================================================"
echo "TAG        : ${TAG}"
echo "CASES      : ${CASES}"
echo "PROFILE    : ${PROFILE} (warmup window max_iterations=${PROFILE_ITERS})"
echo "RESULT_DIR : ${OUT_DIR}"
echo "============================================================"

set +e
python3 "${HERE}/collect_run_metrics.py" \
  "${COLLECT_ARGS[@]}" \
  -- \
  python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
    --model "$MODEL" \
    --served-model-name minicpm \
    --port "$PORT" \
    --test-cases "$CASES"
EXIT_CODE=$?
set -e

echo "============================================================"
echo "EXIT_CODE  : ${EXIT_CODE}"
echo "RESULT_DIR : ${OUT_DIR}"
if [[ -f "${OUT_DIR}/server.log" ]]; then
  echo "PREEMPTS   : $(grep -c 'Preempt' "${OUT_DIR}/server.log" || true)"
fi
if [[ -f "${OUT_DIR}/kernel_summary.json" ]]; then
  echo "--- kernel_summary.json (regression watch & target kernels) ---"
  python3 - "${OUT_DIR}/kernel_summary.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
print(json.dumps({
    "target_kernel_counts": data.get("target_kernel_counts", {}),
    "regression_watch": data.get("regression_watch", {}),
}, indent=2))
PY
fi
echo "PLOTS      : ${OUT_DIR}/plots/"
echo "CSV        : ${OUT_DIR}/benchmark_results/"
echo "============================================================"
exit "$EXIT_CODE"