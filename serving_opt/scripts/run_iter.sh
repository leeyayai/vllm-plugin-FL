#!/bin/bash
# E19/E20: official-config run with vLLM per-iteration logging enabled.
# Emits, per engine iteration: ctx requests/tokens, generation requests/tokens,
# and iteration wall time inside the server process.
# Usage: run_iter.sh <tag> [extra_env...]
set -u

MODEL=/workspace/MiniCPM5-2B
PORT=9031
CASES=${CASES:-'[[4096,1024,64,256]]'}
TAG=${1:?tag required}
shift

export PYTHONPATH=/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}
export VLLM_PLUGINS=fl
unset FL_TRACE_DIR VLLM_FL_PER_OP VLLM_FL_USE_FLAGGEMS_ATTN VLLM_FL_FLAGOS_BLACKLIST_APPEND

for kv in "$@"; do export "$kv"; done

pkill -f "vllm serve $MODEL" 2>/dev/null
pkill -f "EngineCor" 2>/dev/null
sleep 8

echo "=========== $TAG  $(date +%H:%M:%S) ==========="
echo "cases  = $CASES"
echo "env    = $*"

rm -f /tmp/flaggems_enable_oplist.txt

nohup vllm serve "$MODEL" \
  --port $PORT --served-model-name minicpm \
  --gpu-memory-utilization 0.85 --max-model-len 131072 \
  --enable-logging-iteration-details \
  > /tmp/srv_${TAG}.log 2>&1 &

for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
    echo "server ready $(date +%H:%M:%S)"; break
  fi
  sleep 5
done

grep -E "GPU KV cache size|Maximum concurrency" /tmp/srv_${TAG}.log

cd /workspace/vllm-plugin-FL
python3 benchmarks/benchmark_throughput_serve.py \
  --model "$MODEL" --served-model-name minicpm --port $PORT \
  --test-cases "$CASES" > /tmp/bench_${TAG}.log 2>&1
echo "bench exit=$?  $(date +%H:%M:%S)"

echo "preempt_events=$(grep -c 'Preempt' /tmp/srv_${TAG}.log)"

pkill -f "vllm serve $MODEL" 2>/dev/null
pkill -f "EngineCor" 2>/dev/null
echo "ALL_DONE $(date +%H:%M:%S)"
