#!/usr/bin/env bash
#==============================================================================
#  Written by   (contributor)
#  Runner       Everything the app's tests need, in order, failing loudly:
#                 1. native build (Release) + freshness (tools/build_native.sh);
#                    a failed or stale build stops here, no test runs
#                 2. red-light self-test of that guard (tools/selftest_fresh.py)
#                    engine memory (CTest) and 10 load/unload cycles in one process
#                 3. Gradle: unit tests (view-models, post-processing, RLE,
#                    catalog, strings), downloader on a local server, desktop UI
#                    tests with screenshots, JNI smoke tests on the real models
#                 4. the HTML report (tools/make_report.py)
#
#    tools/run_all.sh [--no-smoke] [--download] [--out DIR]
#      --no-smoke   skip the GPU smoke tests (they need the weights)
#      --download   first fetch the smallest model (LFM2.5-VL 450M) with the app's
#                   own downloader from Hugging Face, SHA-256 checked
#      --out DIR    results (default $HOME/vai/result/vai-app, git-ignored)
#
#    Exit status: 0 only when every step passed.
#==============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json}"
OUT="$HOME/vai/result/vai-app"
smoke=true
download=false
while [ $# -gt 0 ]; do
    case "$1" in
        --no-smoke) smoke=false ;;
        --download) download=true ;;
        --out) OUT="$2"; shift ;;
        *) echo "run_all.sh: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

mkdir -p "$OUT"
rm -rf "$OUT/screenshots" "$OUT/smoke" "$OUT/exports" "$OUT/batch-input"
LOG="$OUT/logs"; mkdir -p "$LOG"
status=0
steps=()
step() {   # step NAME COMMAND...
    local name="$1"; shift
    local t0=$SECONDS
    echo "run_all.sh: [$name] $*"
    if "$@" >"$LOG/$name.log" 2>&1; then
        steps+=("$name|pass|$((SECONDS - t0))")
        echo "run_all.sh: [$name] pass ($((SECONDS - t0)) s)"
        return 0
    fi
    steps+=("$name|fail|$((SECONDS - t0))")
    echo "run_all.sh: [$name] FAILED ($((SECONDS - t0)) s), log $LOG/$name.log" >&2
    tail -20 "$LOG/$name.log" >&2
    status=1
    return 1
}

finish() {
    printf '%s\n' "${steps[@]}" > "$OUT/steps.txt"
    python3 "$HERE/tools/make_report.py" --app "$HERE" --out "$OUT" || status=1
    echo "run_all.sh: report $OUT/report.html"
    [ $status -eq 0 ] && echo "run_all.sh: ALL PASSED" || echo "run_all.sh: FAILURES (see the report)" >&2
    exit $status
}

# 1. No test on a stale or failed native build.
if ! step native-build "$HERE/tools/build_native.sh"; then
    echo "run_all.sh: native build failed: no tests run" >&2
    finish
fi
step guard-selftest python3 "$HERE/tools/selftest_fresh.py" "$HERE/build/native" --json "$OUT/guard-selftest.json"

# What a model unload gives back: the engine's BufferPool / DescriptorSetPool on the device.
mkdir -p "$OUT/leak"
step engine-memory ctest --test-dir "$HERE/build/native" --output-on-failure -V

# Twelve load/unload cycles in one process (all five text configurations and SAM 3.1, twice):
# greedy token ids (SAM: its kept instances on dog.jpg "dog") per load and the footprint
# curve. Needs the weights; skipped with --no-smoke. SAM joins only once it is prepared.
if $smoke; then
    M="${VAI_APP_HOME:-$HOME/Library/Application Support/vai-app}/models"
    cycles=()
    for round in 1 2; do
        cycles+=("gemma3-1b=$M/gemma3-1b" "gemma3-1b=$M/gemma3-1b:fp32" "llama3-1b=$M/llama3-1b"
                 "qwen3vl-2b=$M/qwen3vl-2b" "lfm2vl-450m=$M/lfm2vl-450m")
        [ -f "$M/sam3/model.safetensors" ] && cycles+=("sam3=$M/sam3")
    done
    step load-cycles sh -c '"$@" > "'"$OUT/leak/cycles.jsonl"'"' _ "$HERE/build/native/vai-app-load-cycles" \
        "$HERE/../../data/images/dog.jpg" "${cycles[@]}"
    step load-cycles-check python3 "$HERE/tools/check_cycles.py" "$OUT/leak/cycles.jsonl"
fi

GRADLE=("$HERE/gradlew" -p "$HERE" --console=plain "-Pvai.resultDir=$OUT")
rm -rf "$HERE/shared/build/test-results/desktopTest"

if $download; then
    step real-download "${GRADLE[@]}" :shared:desktopTest --tests 'ai.vai.app.RealDownloadTest' -Pvai.download=true
    mkdir -p "$OUT/junit"; cp "$HERE"/shared/build/test-results/desktopTest/*.xml "$OUT/junit/" 2>/dev/null
    # A skipped download is not a pass.
    if [ ! -f "$OUT/smoke/download-lfm2vl-450m.json" ]; then
        steps+=("real-download-result|fail|0"); status=1
        echo "run_all.sh: real download produced no result (skipped?)" >&2
    fi
fi

step unit-and-ui "${GRADLE[@]}" :desktopApp:compileKotlin :shared:desktopTest \
    --tests 'ai.vai.app.*' -Pvai.smoke=false
mkdir -p "$OUT/junit"
for x in "$HERE"/shared/build/test-results/desktopTest/*.xml; do
    case "$x" in *JniSmokeTest*|*RealDownloadTest*) ;; *) cp "$x" "$OUT/junit/" ;; esac   # opt-in: own steps
done

if $smoke; then
    # Kept apart so its GPU work runs alone; its XML lands next to the others. A sampler
    # records the test JVM's resident memory and CPU once a second for the report's graph.
    # One JVM for all of it: every model, the UI with real models, then 8 more load/unload
    # cycles (the sixth load used to abort before BufferPool::trim / DescriptorSetPool).
    python3 "$HERE/tools/sample_resources.py" "$OUT/resources.csv" & sampler=$!
    step jni-smoke "${GRADLE[@]}" :shared:desktopTest --tests 'ai.vai.app.JniSmokeTest' -Pvai.smoke=true
    kill $sampler 2>/dev/null; wait $sampler 2>/dev/null
    cp "$HERE/shared/build/test-results/desktopTest/TEST-ai.vai.app.JniSmokeTest.xml" "$OUT/junit/" 2>/dev/null
fi

finish
