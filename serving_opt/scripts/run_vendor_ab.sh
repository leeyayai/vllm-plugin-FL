#!/bin/bash
# A/B: route the three small ops to the vendor MetaX kernels instead of FlagGems.
# Config-only change (VLLM_FL_PER_OP), no source edits.
set -u

MODEL=/workspace/MiniCPM5-2B
PORT=9031
CASES='[[4096,1024,64,256],[16384,1024,64,128]]'
TAG=${1:-vendor}
PER_OP=${2:-"rms_norm=vendor|flagos;silu_and_mul=vendor|flagos;rotary_embedding=vendor|flagos"}

export PYTHONPATH=/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}
export VLLM_PLUGINS=fl
export VLLM_FL_PER_OP="$PER_OP"
unset FL_TRACE_DIR VLLM_FL_USE_FLAGGEMS_ATTN

pkill -f "vllm serve $MODEL" 2>/dev/null
pkill -f "EngineCor" 2>/dev/null
sleep 8

echo "=========== $TAG  $(date +%H:%M:%S) ==========="
echo "cases   = $CASES"
echo "PER_OP  = $VLLM_FL_PER_OP"

nohup vllm serve "$MODEL" \
  --port $PORT --served-model-name minicpm \
  --gpu-memory-utilization 0.85 --max-model-len 131072 \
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
