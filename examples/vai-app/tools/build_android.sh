#!/usr/bin/env bash
#==============================================================================
#  Written by   (contributor)
#  Build        The Android app: the native side with the NDK (arm64-v8a,
#               API 33, Release; the same sources and vAi as the desktop), staged
#               under androidApp/build/vai/ (jniLibs, assets/shaders), then the
#               APK. Fails loudly. A test must never run on stale binaries: a
#               second native build must have nothing to do, every output must be
#               newer than every input ninja recorded (tools/check_fresh.py), and
#               the APK must hold exactly the staged libraries (ELF build-id) and
#               shaders (bytes). Adapted from examples/android-vla/build.sh.
#
#    tools/build_android.sh [--no-apk]
#    Environment: ANDROID_HOME (default ~/Library/Android/sdk), JAVA_HOME (JDK 17),
#                 GLSLC (default glslc on PATH: the NDK's is too old for vAi's shaders)
#    Outputs (git-ignored): build/android-native/, androidApp/build/vai/,
#                 androidApp/build/outputs/apk/debug/
#==============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
APP_ID="ai.vai.app"
NDK_VERSION="29.0.14206865"
BUILD="$HERE/build/android-native"
STAGE="$HERE/androidApp/build/vai"
TARGETS=(vai_app vai-app-load-cycles vai-app-vkinfo)
apk=1
[ "${1:-}" = "--no-apk" ] && apk=0

fail() { echo "build_android.sh: FAILED: $*" >&2; exit 1; }

export ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
export JAVA_HOME="${JAVA_HOME:-/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home}"
NDK="$ANDROID_HOME/ndk/$NDK_VERSION"
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || fail "NDK $NDK_VERSION not found under $ANDROID_HOME"
GLSLC="${GLSLC:-$(command -v glslc || true)}"
[ -x "$GLSLC" ] || fail "glslc not found (set GLSLC)"
command -v cmake >/dev/null || fail "cmake not found"
command -v ninja >/dev/null || fail "ninja not found"

mkdir -p "$BUILD"
cmake -S "$HERE/native" -B "$BUILD" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 -DCMAKE_BUILD_TYPE=Release \
    -DVulkan_GLSLC_EXECUTABLE="$GLSLC" -DVAI_SHADER_DIR="/data/data/$APP_ID/files/shaders" \
    >"$BUILD/configure.log" 2>&1 \
    || { tail -30 "$BUILD/configure.log" >&2; fail "configure, log $BUILD/configure.log"; }
cmake --build "$BUILD" --target "${TARGETS[@]}" >"$BUILD/build.log" 2>&1 \
    || { grep -E "error|FAILED" "$BUILD/build.log" | head -30 >&2; fail "native build, log $BUILD/build.log"; }
again=$(cmake --build "$BUILD" --target "${TARGETS[@]}" 2>&1) || fail "rebuild check"
grep -q "no work to do" <<<"$again" || fail "stale: a second build still had work"
python3 "$HERE/tools/check_fresh.py" "$BUILD" libvai_app.so vai-app-load-cycles vai-app-vkinfo || fail "stale outputs"
count=0
for comp in "$ROOT"/vai/shaders/*.comp; do
    [ -f "$BUILD/vai/shaders/$(basename "$comp").spv" ] || fail "missing shader $(basename "$comp").spv"
    count=$((count + 1))
done
echo "build_android.sh: native fresh ($BUILD, $count vAi shaders)"

# Stage: the JNI library, the adb programs packed as lib*.so (the installer extracts them,
# executable, to nativeLibraryDir), vAi's .spv and each model's own under models/<impl>/<model>.
rm -rf "$STAGE"
mkdir -p "$STAGE/jniLibs/arm64-v8a" "$STAGE/assets/shaders/models"
cp -p "$BUILD/libvai_app.so" "$STAGE/jniLibs/arm64-v8a/"
cp -p "$BUILD/vai-app-load-cycles" "$STAGE/jniLibs/arm64-v8a/libvai_app_load_cycles.so"
cp -p "$BUILD/vai-app-vkinfo" "$STAGE/jniLibs/arm64-v8a/libvai_app_vkinfo.so"
cp -p "$BUILD"/vai/shaders/*.spv "$STAGE/assets/shaders/"
for dir in "$BUILD"/vai/models/*/*/shaders; do
    [ -d "$dir" ] || continue
    model=$(basename "$(dirname "$dir")"); impl=$(basename "$(dirname "$(dirname "$dir")")")
    mkdir -p "$STAGE/assets/shaders/models/$impl/$model"
    cp -p "$dir"/*.spv "$STAGE/assets/shaders/models/$impl/$model/"
done
(cd "$STAGE/assets/shaders" && find . -name '*.spv' | sed 's#^\./##' | sort > ../shaders.txt)
# SAM 3D Objects (optional): its two programs and their shaders from the SAM 3D port's Android
# build, configured with -DVAI_SHADER_DIR=/data/data/$APP_ID/files/shaders-sam3d. Weights stay out.
if [ -n "${SAM3D_ANDROID_BUILD:-}" ]; then
    for prog in sam3d-preprocess-run sam3d-objects-run; do
        [ -x "$SAM3D_ANDROID_BUILD/bin/$prog" ] || fail "missing $SAM3D_ANDROID_BUILD/bin/$prog"
    done
    grep -q "VAI_SHADER_DIR:PATH=/data/data/$APP_ID/files/shaders-sam3d" "$SAM3D_ANDROID_BUILD/CMakeCache.txt" \
        || fail "$SAM3D_ANDROID_BUILD was not configured with VAI_SHADER_DIR=/data/data/$APP_ID/files/shaders-sam3d"
    strip="$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip | head -1)"
    "$strip" -o "$STAGE/jniLibs/arm64-v8a/libsam3d_preprocess_run.so" "$SAM3D_ANDROID_BUILD/bin/sam3d-preprocess-run"
    "$strip" -o "$STAGE/jniLibs/arm64-v8a/libsam3d_objects_run.so" "$SAM3D_ANDROID_BUILD/bin/sam3d-objects-run"
    mkdir -p "$STAGE/assets/shaders-sam3d"
    cp -p "$SAM3D_ANDROID_BUILD"/shaders/*.spv "$STAGE/assets/shaders-sam3d/"
    (cd "$STAGE/assets/shaders-sam3d" && find . -name '*.spv' | sed 's#^\./##' | sort > ../shaders-sam3d.txt)
    echo "build_android.sh: staged SAM 3D ($(wc -l < "$STAGE/assets/shaders-sam3d.txt" | tr -d ' ') shaders)"
fi
# The sample photos the app puts into the gallery once (the repo's own data/images).
mkdir -p "$STAGE/assets/samples"
for img in dog.jpg cam_high.jpg cam_left_wrist.jpg cam_right_wrist.jpg; do cp -p "$ROOT/data/images/$img" "$STAGE/assets/samples/"; done
echo "build_android.sh: staged $(wc -l < "$STAGE/assets/shaders.txt" | tr -d ' ') shaders"

[ "$apk" = 1 ] || { echo "build_android.sh: OK (no APK)"; exit 0; }

(cd "$HERE" && ./gradlew --console=plain -q :androidApp:assembleDebug) || fail "gradle :androidApp:assembleDebug"
out=$(ls -t "$HERE"/androidApp/build/outputs/apk/debug/*.apk 2>/dev/null | head -1)
[ -n "$out" ] || fail "no APK"
unpacked="$HERE/androidApp/build/vai-apk-check"
readelf="$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-readelf | head -1)"
rm -rf "$unpacked" && mkdir -p "$unpacked"
unzip -q "$out" 'lib/arm64-v8a/*' 'assets/shaders/*' -d "$unpacked" || fail "cannot unpack $out"
build_id() { "$readelf" -n "$1" | awk '/Build ID/ {print $3}'; }
for lib in libvai_app.so libvai_app_load_cycles.so libvai_app_vkinfo.so; do
    [ -f "$unpacked/lib/arm64-v8a/$lib" ] || fail "APK lacks lib/arm64-v8a/$lib"
    want=$(build_id "$STAGE/jniLibs/arm64-v8a/$lib"); got=$(build_id "$unpacked/lib/arm64-v8a/$lib")
    [ -n "$want" ] && [ "$want" = "$got" ] || fail "APK's $lib is not the fresh build ($got, want $want)"
done
diff -rq "$STAGE/assets/shaders" "$unpacked/assets/shaders" >/dev/null || fail "APK's shaders differ from the staged ones"
# Weights never go into the APK.
if unzip -l "$out" | grep -Eiq '\.(safetensors|gguf|pt|bin)$'; then fail "the APK holds weights"; fi
rm -rf "$unpacked"
echo "build_android.sh: OK ($out)"
