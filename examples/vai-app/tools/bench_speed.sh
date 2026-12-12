#!/usr/bin/env bash
#==============================================================================
#  Written by   (contributor)
#  Bench        Prefill / decode speed per model on an IDLE GPU.
#
#    tools/bench_speed.sh OUT.jsonl [--wait-minutes N]
#
#  Waits (up to N minutes, default 30) until the GPU has been under 10 % busy for
#  20 s in a row (ioreg "Device Utilization %"), then runs vai-app-cli per model
#  3 times (FP16; Gemma also FP32): 64 greedy tokens. Each JSON line carries the
#  GPU utilization seen just before the run, so contention shows in the data.
#  Never waits forever: when the GPU does not go idle it says so and measures
#  anyway, marking every line "idle": false.
#==============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$1"; shift
WAIT=30
[ "${1:-}" = "--wait-minutes" ] && WAIT="$2"
CLI="$HERE/build/native/vai-app-cli"
M="${VAI_APP_HOME:-$HOME/Library/Application Support/vai-app}/models"
IMG="$HERE/../../data/images/dog.jpg"

util() { ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2; }

idle=false
quiet=0
deadline=$((SECONDS + WAIT * 60))
while [ $SECONDS -lt $deadline ]; do
    u=$(util); u=${u:-100}
    if [ "$u" -lt 10 ]; then quiet=$((quiet + 1)); else quiet=0; fi
    if [ $quiet -ge 20 ]; then idle=true; break; fi
    sleep 1
done
$idle || echo "bench_speed.sh: GPU not idle after $WAIT min (last ${u}%): measuring anyway, marked idle=false" >&2

: > "$OUT"
run() {   # run LABEL KIND DIR [args...]
    local label="$1" kind="$2" dir="$3"; shift 3
    for rep in 1 2 3; do
        local before; before=$(util)
        local line
        line=$("$CLI" "$kind" "$dir" "$@" --tokens 64 --temperature 0 2>/dev/null | tail -1)
        echo "{\"model\":\"$label\",\"rep\":$rep,\"idle\":$idle,\"gpuUtilBefore\":${before:-null},\"stats\":${line:-null}}" >> "$OUT"
    done
}
run "Gemma 3 1B FP16"      gemma3-1b   "$M/gemma3-1b"   "Write a short paragraph about the sea."
run "Gemma 3 1B FP32"      gemma3-1b   "$M/gemma3-1b"   "Write a short paragraph about the sea." --fp32
run "Llama 3.2 1B FP16"    llama3-1b   "$M/llama3-1b"   "Write a short paragraph about the sea."
run "Qwen3-VL 2B FP16"     qwen3vl-2b  "$M/qwen3vl-2b"  "Describe this image in detail." --image "$IMG"
run "LFM2.5-VL 450M FP16"  lfm2vl-450m "$M/lfm2vl-450m" "Describe this image in detail." --image "$IMG"
echo "bench_speed.sh: $(wc -l < "$OUT") runs -> $OUT (idle=$idle)"
