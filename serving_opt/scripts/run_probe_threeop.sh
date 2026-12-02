#!/usr/bin/env bash
# Verify which FlagGems operator paths are actually executed. No benchmarking.
set -euo pipefail

MODEL=/workspace/MiniCPM5-2B
PORT=${PORT:-9031}
OUT_ROOT=${1:-"/workspace/benchmark_results/serving_opt/probe_threeop_$(date +%Y%m%d_%H%M%S)"}
SERVER_PID=""

mkdir -p "$OUT_ROOT"

cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
  fi
}
trap cleanup EXIT INT TERM

python3 - "$PORT" <<'PY'
import socket, sys
sock = socket.socket()
try:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
except OSError as exc:
    print(f"Port {sys.argv[1]} is busy: {exc}", file=sys.stderr)
    raise SystemExit(1)
finally:
    sock.close()
PY

python3 - "$OUT_ROOT" <<'PY'
import json, sys, os
root = sys.argv[1]
json.dump(
    {"model": "minicpm", "prompt": "Hello", "max_tokens": 8, "temperature": 0},
    open(os.path.join(root, "req_short.json"), "w"),
)
# ~9k tokens of prefill to exercise the chunked-prefill path.
prompt = "The quick brown fox jumps over the lazy dog. " * 900
json.dump(
    {"model": "minicpm", "prompt": prompt, "max_tokens": 32, "temperature": 0},
    open(os.path.join(root, "req_long.json"), "w"),
)
PY

setsid env \
  PYTHONPATH="/workspace/vllm-plugin-FL:/workspace/FlagGems/src:${PYTHONPATH:-}" \
  VLLM_PLUGINS=fl \
  VLLM_FL_STRICT=1 \
  VLLM_FL_DISPATCH_DEBUG=1 \
  VLLM_FL_PER_OP='attention_backend=vendor:metax;rms_norm=flagos;silu_and_mul=flagos;rotary_embedding=flagos' \
  FLAGOS_PROBE=1 \
  FLAGOS_PROBE_LIMIT=4 \
  vllm serve "$MODEL" \
    --port "$PORT" \
    --served-model-name minicpm \
    --gpu-memory-utilization 0.85 \
    --max-model-len 131072 \
    > "$OUT_ROOT/server.log" 2>&1 &
SERVER_PID=$!

ready=0
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then ready=1; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
  sleep 5
done
if [[ "$ready" != 1 ]]; then
  echo "server not healthy; see $OUT_ROOT/server.log" >&2
  exit 1
fi

for _ in $(seq 1 120); do
  if grep -Fq 'Capturing CUDA graphs (decode, FULL): 100%' "$OUT_ROOT/server.log"; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then break; fi
  sleep 2
done
grep -a '\[PROBE\]' "$OUT_ROOT/server.log" > "$OUT_ROOT/probe_at_capture.log" || true

curl -sf -X POST "http://127.0.0.1:$PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d @"$OUT_ROOT/req_short.json" -o "$OUT_ROOT/resp_short.json"

curl -sf -X POST "http://127.0.0.1:$PORT/v1/completions" \
  -H 'Content-Type: application/json' \
  -d @"$OUT_ROOT/req_long.json" -o "$OUT_ROOT/resp_long.json" \
  --max-time 300

sleep 2
curl -sf "http://127.0.0.1:$PORT/metrics" -o "$OUT_ROOT/metrics.txt" || true

grep -a '\[PROBE\]' "$OUT_ROOT/server.log" > "$OUT_ROOT/probe_lines.log" || true
grep -aE "Op '(rms_norm|silu_and_mul|rotary_embedding)' (using|switched|fallback)" \
  "$OUT_ROOT/server.log" > "$OUT_ROOT/route_lines.log" || true

echo "==== PROBE ===="
cat "$OUT_ROOT/probe_lines.log"
echo "==== ROUTE ===="
cat "$OUT_ROOT/route_lines.log"
echo "==== MISSING ===="
for op in rms_norm silu_and_mul rope; do
  if grep -qF "[PROBE][$op]" "$OUT_ROOT/probe_lines.log"; then
    echo "HIT   $op"
  else
    echo "MISS  $op"
  fi
done
echo "logs: $OUT_ROOT"
