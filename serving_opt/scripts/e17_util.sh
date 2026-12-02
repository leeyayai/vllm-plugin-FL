#!/bin/bash
# E17: sample GPU-Util at 1 Hz while an official-config run executes.
# Usage: e17_util.sh <tag> [run_ab extra_env...]
set -u
TAG=${1:?tag required}
shift
HERE=$(cd "$(dirname "$0")" && pwd)
LOG="$HERE/../logs/gpuutil_${TAG}.log"
rm -f "$LOG"

sample() {
  while true; do
    printf '%s %s\n' "$(date +%H:%M:%S)" \
      "$(mx-smi 2>/dev/null | grep 'MetaX C500' | grep -oE '[0-9]+%' | head -1)"
    sleep 1
  done
}
sample > "$LOG" 2>&1 &
SPID=$!
echo "sampler pid=$SPID log=$LOG"

CASES=${CASES:-'[[4096,1024,64,256]]'} bash "$HERE/run_ab.sh" "$TAG" "$@" 2>&1 | tail -12
kill "$SPID" 2>/dev/null

echo "--- util stats (whole run incl. startup) ---"
awk '{gsub("%","",$2); v[NR]=$2+0; s+=$2}
     END{n=asort(v); printf "n=%d mean=%.1f%% p50=%d%% p90=%d%% max=%d%%\n",
         NR, s/NR, v[int(NR*0.5)], v[int(NR*0.9)], v[n]}' "$LOG"
echo "--- util stats (excluding first 180 samples = server startup) ---"
awk 'NR>180{gsub("%","",$2); v[++m]=$2+0; s+=$2}
     END{n=asort(v); printf "n=%d mean=%.1f%% p50=%d%% p90=%d%% max=%d%%\n",
         m, s/m, v[int(m*0.5)], v[int(m*0.9)], v[n]}' "$LOG"
echo "--- util histogram ---"
awk 'NR>180{gsub("%","",$2); b=int($2/10)*10; c[b]++} END{for(k in c) printf "%3d-%3d%%: %d\n", k, k+9, c[k]}' "$LOG" | sort -n
