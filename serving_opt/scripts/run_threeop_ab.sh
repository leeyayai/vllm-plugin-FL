#!/usr/bin/env bash
set -euo pipefail

MODEL=/workspace/MiniCPM5-2B
PORT=9031
ALL_CASES='[[4096,1024,64,256],[16384,1024,64,128]]'
VENDOR_CASES='[[4096,1024,64,256]]'
OUT_ROOT=${1:-"/workspace/benchmark_results/serving_opt/threeop_ab_$(date +%Y%m%d_%H%M%S)"}
SERVER_PID=""
GPU_PID=""

mkdir -p "$OUT_ROOT"

cleanup() {
  if [[ -n "$GPU_PID" ]]; then
    kill "$GPU_PID" 2>/dev/null || true
    GPU_PID=""
  fi
  if [[ -n "$SERVER_PID" ]]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap cleanup EXIT INT TERM

assert_port_free() {
  python3 - "$PORT" <<'PY'
import socket
import sys
sock = socket.socket()
try:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
except OSError as exc:
    print(f"Port {sys.argv[1]} is busy; refusing to touch it: {exc}", file=sys.stderr)
    raise SystemExit(1)
finally:
    sock.close()
PY
}

{
  date -Is
  printf 'model=%s\nport=%s\n' "$MODEL" "$PORT"
  printf 'candidate_cases=%s\nvendor_cases=%s\n' "$ALL_CASES" "$VENDOR_CASES"
  printf 'vllm-plugin-FL commit: '
  git -C /workspace/vllm-plugin-FL rev-parse HEAD
  git -C /workspace/vllm-plugin-FL status --short
  printf 'FlagGems commit: '
  git -C /workspace/FlagGems rev-parse HEAD
  git -C /workspace/FlagGems status --short
  python3 -m pip show vllm-plugin-fl flag-gems vllm
} > "$OUT_ROOT/manifest.txt" 2>&1

run_arm() {
  local arm=$1
  local cases=$2
  local per_op
  local expected_impl

  if [[ "$arm" == "flagos_candidate" ]]; then
    per_op='attention_backend=vendor:metax;rms_norm=flagos|reference;silu_and_mul=flagos|reference;rotary_embedding=flagos|reference'
    expected_impl='default.flagos'
  else
    per_op='attention_backend=vendor:metax;rms_norm=vendor:metax|reference;silu_and_mul=vendor:metax|reference;rotary_embedding=vendor:metax|reference'
    expected_impl='vendor.metax'
  fi

  local arm_dir="$OUT_ROOT/$arm"
  mkdir -p "$arm_dir/benchmark" "$arm_dir/traces"
  assert_port_free

  setsid env \
    PYTHONPATH="/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}" \
    VLLM_PLUGINS=fl \
    VLLM_FL_STRICT=1 \
    VLLM_FL_DISPATCH_DEBUG=1 \
    VLLM_FL_PER_OP="$per_op" \
    FL_TRACE_DIR="$arm_dir/traces" \
    vllm serve "$MODEL" \
      --port "$PORT" \
      --served-model-name minicpm \
      --gpu-memory-utilization 0.85 \
      --max-model-len 131072 \
      > "$arm_dir/server.log" 2>&1 &
  SERVER_PID=$!

  local ready=0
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
    echo "Server did not become healthy for $arm; see $arm_dir/server.log" >&2
    exit 1
  fi

  local graphs_ready=0
  for _ in $(seq 1 120); do
    if grep -Fq 'Capturing CUDA graphs (decode, FULL): 100%' "$arm_dir/server.log"; then
      graphs_ready=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      break
    fi
    sleep 2
  done
  if [[ "$graphs_ready" != 1 ]]; then
    echo "FULL decode CUDA Graph capture did not complete for $arm; see $arm_dir/server.log" >&2
    exit 1
  fi

  curl -sf -X POST "http://127.0.0.1:$PORT/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"minicpm","prompt":"Hello","max_tokens":4,"temperature":0}' \
    -o "$arm_dir/smoke.json"

  (
    while kill -0 "$SERVER_PID" 2>/dev/null; do
      printf '%s\n' "$(date -Is)"
      mx-smi 2>&1
      sleep 5
    done
  ) > "$arm_dir/gpu_util.log" 2>&1 &
  GPU_PID=$!

  local start_time
  start_time=$(date +%s)
  (
    cd "$arm_dir/benchmark"
    python3 /workspace/vllm-plugin-FL/benchmarks/benchmark_throughput_serve.py \
      --model "$MODEL" \
      --served-model-name minicpm \
      --port "$PORT" \
      --test-cases "$cases"
  ) > "$arm_dir/benchmark.log" 2>&1
  printf '%s\n' "$(( $(date +%s) - start_time ))" > "$arm_dir/benchmark_elapsed_sec.txt"
  grep -c 'Preempt' "$arm_dir/server.log" > "$arm_dir/preempt_count.txt" || true

  for op in rms_norm silu_and_mul rotary_embedding; do
    if ! grep -Fq "Op '$op' using '$expected_impl'" "$arm_dir/server.log"; then
      echo "Expected $expected_impl route for $op not found after benchmark in $arm_dir/server.log" >&2
      exit 1
    fi
  done

  if grep -Eq "Op '(rms_norm|silu_and_mul|rotary_embedding)' fallback to" "$arm_dir/server.log"; then
    echo "Unexpected backend fallback detected for $arm" >&2
    exit 1
  fi

  cleanup
  sleep 8
}

run_arm flagos_candidate "$ALL_CASES"
run_arm vendor_baseline "$VENDOR_CASES"

echo "Completed two-arm experiment: $OUT_ROOT"
