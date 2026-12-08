#!/usr/bin/env bash
#==============================================================================
#  Written by   (contributor)
#  Build        The app's native side on the Mac: libvai_app.dylib (JNI) and
#               vai-app-cli, Release only, with vAi's shaders. Fails loudly, and
#               a test must never run on stale binaries, so afterwards it checks
#               that a second build has nothing to do and that every output is
#               newer than every input ninja recorded for it (tools/check_fresh.py:
#               sources, headers, GLSL and its includes for each .spv).
#
#    tools/build_native.sh            -> build/native/
#    Environment: JAVA_HOME (JDK 17, for the JNI headers), GLSLC (default glslc on PATH)
#==============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$HERE/build/native"
TARGETS=(vai_app vai-app-cli vai-app-load-cycles vai-engine-memory-test vai-app-meminfo-test)

fail() { echo "build_native.sh: FAILED: $*" >&2; exit 1; }

export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home}"
[ -f "$JAVA_HOME/include/jni.h" ] || fail "no jni.h under JAVA_HOME=$JAVA_HOME"
GLSLC="${GLSLC:-$(command -v glslc || true)}"
[ -x "$GLSLC" ] || fail "glslc not found (set GLSLC)"
command -v cmake >/dev/null || fail "cmake not found"
command -v ninja >/dev/null || fail "ninja not found"

mkdir -p "$BUILD"
cmake -S "$HERE/native" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DVulkan_GLSLC_EXECUTABLE="$GLSLC" >"$BUILD/configure.log" 2>&1 \
    || { tail -30 "$BUILD/configure.log" >&2; fail "configure, log $BUILD/configure.log"; }
cmake --build "$BUILD" --target "${TARGETS[@]}" >"$BUILD/build.log" 2>&1 \
    || { grep -E "error|FAILED" "$BUILD/build.log" | head -30 >&2; fail "build, log $BUILD/build.log"; }

again=$(cmake --build "$BUILD" --target "${TARGETS[@]}" 2>&1) || fail "rebuild check"
grep -q "no work to do" <<<"$again" || fail "stale: a second build still had work"
python3 "$HERE/tools/check_fresh.py" "$BUILD" libvai_app.dylib vai-app-cli vai-app-load-cycles vai-engine-memory-test || fail "stale outputs"
count=0
for comp in "$HERE"/../../vai/shaders/*.comp; do
    [ -f "$BUILD/vai/shaders/$(basename "$comp").spv" ] || fail "missing shader $(basename "$comp").spv"
    count=$((count + 1))
done
echo "build_native.sh: OK ($BUILD, $count vAi shaders, fresh)"
