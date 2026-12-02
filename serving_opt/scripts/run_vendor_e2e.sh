#!/usr/bin/env bash
set -euo pipefail

MODEL=/workspace/MiniCPM5-2B
PORT=9031
CASES='[[4096,1024,64,256],[16384,1024,64,128]]'
OUT_ROOT=${1:-"/workspace/benchmark_results/serving_opt/vendor_e2e_$(date +%Y%m%d_%H%M%S)"}
SERVER_PID=""
GPU_PID=""

mkdir -p "$OUT_ROOT"
unset VLLM_FL_CONFIG VLLM_FL_OP_CONFIG VLLM_FL_PER_OP
unset VLLM_FL_FLAGOS_BLACKLIST_APPEND VLLM_FL_USE_FLAGGEMS_ATTN FL_TRACE_DIR

{
  date -Is
  printf 'model=%s\nport=%s\ncases=%s\n' "$MODEL" "$PORT" "$CASES"
  printf 'vllm-plugin-FL commit: '
  git -C /workspace/vllm-plugin-FL rev-parse HEAD
  git -C /workspace/vllm-plugin-FL status --short
  printf 'FlagGems commit: '
  git -C /workspace/FlagGems rev-parse HEAD
  git -C /workspace/FlagGems status --short
  python3 -m pip show vllm-plugin-fl flag-gems vllm
} > "$OUT_ROOT/manifest.txt" 2>&1

stop_server() {
  if [[ -n "$GPU_PID" ]]; then
    kill "$GPU_PID" 2>/dev/null || true
    wait "$GPU_PID" 2>/dev/null || true
    GPU_PID=""
  fi
  if [[ -n "$SERVER_PID" ]]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap stop_server EXIT INT TERM

assert_port_free() {
  python3 - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket()
try:
    sock.bind(("127.0.0.1", port))
except OSError as exc:
    print(f"Port {port} is busy; refusing to touch the existing process: {exc}", file=sys.stderr)
    raise SystemExit(1)
finally:
    sock.close()
PY
}

for round in 1 2 3; do
  run_dir="$OUT_ROOT/vendor_round_$round"
  bench_dir="$run_dir/benchmark"
  mkdir -p "$bench_dir"
  assert_port_free

  setsid env \
    PYTHONPATH="/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}" \
    VLLM_PLUGINS=fl \
    VLLM_FL_STRICT=1 \
    vllm serve "$MODEL" \
      --port "$PORT" \
      --served-model-name minicpm \
      --gpu-memory-utilization 0.85 \
      --max-model-len 131072 \
      > "$run_dir/server.log" 2>&1 &
  SERVER_PID=$!

  ready=0
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
      ready=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      break
    fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then
    echo "Server did not become healthy; see $run_dir/server.log" >&2
    exit 1
  fi

  graphs_ready=0
  for _ in $(seq 1 120); do
    if grep -Fq 'Capturing CUDA graphs (decode, FULL): 100%' "$run_dir/server.log"; then
      graphs_ready=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      break
    fi
    sleep 2
  done
  if [[ "$graphs_ready" != 1 ]]; then
    echo "FULL decode CUDA Graph capture did not complete; see $run_dir/server.log" >&2
    exit 1
  fi

  curl -sf -X POST "http://127.0.0.1:$PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"minicpm","prompt":"Hello","max_tokens":4,"temperature":0}' \
    -o "$run_dir/smoke.json"

  for op in rms_norm silu_and_mul rotary_embedding; do
    if ! grep -Fq "Op '$op' using 'vendor.metax'" "$run_dir/server.log"; then
      echo "Expected vendor.metax route for $op not found; see $run_dir/server.log" >&2
      exit 1
    fi
  done
  if grep -Eq "Op '(rms_norm|silu_and_mul|rotary_embedding)' fallback to" "$run_dir/server.log"; then
    echo "Unexpected backend fallback detected; see $run_dir/server.log" >&2
    exit 1
  fi

  (
    while kill -0 "$SERVER_PID" 2>/dev/null; do
      printf '%s\n' "$(date -Is)"
      mx-smi 2>&1
      sleep 5
    done
  ) > "$run_dir/gpu_util.log" 2>&1 &
  GPU_PID=$!

  start_time=$(date +%s)
  (
    cd "$bench_dir"
    python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
      --model "$MODEL" \
      --served-model-name minicpm \
      --port "$PORT" \
      --test-cases "$CASES"
  ) > "$run_dir/benchmark.log" 2>&1
  printf '%s\n' "$(( $(date +%s) - start_time ))" > "$run_dir/benchmark_elapsed_sec.txt"
  grep -c 'Preempt' "$run_dir/server.log" > "$run_dir/preempt_count.txt" || true

  stop_server
  echo "Completed round $round: $run_dir"
done

echo "All vendor rounds completed: $OUT_ROOT"