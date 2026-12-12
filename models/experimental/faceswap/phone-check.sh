#!/usr/bin/env bash
#==============================================================================
#  Written by   (contributor)
#  Test         The face swap port on an Android phone, in FP32 like everywhere
#               (the official weights as they are; FP16 drifts visibly on camera
#               photos): demo-faceswap from an NDK build configured with
#               -DVAI_SHADER_DIR=/data/local/tmp/faceswap/shaders, its shaders,
#               convert-checkpoint.py's weights (pushed once, checked by SHA-256
#               on the phone), the samples and the e2e-team golden; then
#               --photo --verify (src.png's face into team.jpg's nine faces
#               against faceswap-reference.py), --profile (GPU time per node
#               kind) and --bench. Logs go to OUT (git-ignored: device details
#               stay local).
#
#    models/experimental/faceswap/phone-check.sh [BUILD] [OUT]
#      BUILD  the NDK build (default build-android), configured as above:
#             cmake -S . -B build-android -G Ninja -DANDROID_ABI=arm64-v8a
#               -DANDROID_PLATFORM=android-33 -DCMAKE_BUILD_TYPE=Release
#               -DCMAKE_TOOLCHAIN_FILE=$NDK/build/cmake/android.toolchain.cmake
#               -DVAI_SHADER_DIR=/data/local/tmp/faceswap/shaders
#               -DVulkan_GLSLC_EXECUTABLE=$(which glslc)
#      OUT    default result/faceswap-phone
#    Environment: ANDROID_SERIAL (one of several phones), ADB, RUNS (bench, 5),
#                 PROFILE (forwards, 5; 0 skips)
#==============================================================================
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
BUILD="${1:-$REPO/build-android}"
OUT="${2:-$REPO/result/faceswap-phone}"
ADB="${ADB:-$HOME/Library/Android/sdk/platform-tools/adb}"
RUNS="${RUNS:-5}"
PROFILE="${PROFILE:-5}"
D=/data/local/tmp/faceswap
CK="$REPO/data/ckpts/faceswap"
GOLDEN="$REPO/data/verify/conformance/faceswap/e2e-team"
fail() { echo "phone-check.sh: $*" >&2; exit 1; }

cmake --build "$BUILD" --target demo-faceswap >/dev/null || fail "build $BUILD"
grep -q "VAI_SHADER_DIR.*=$D/shaders" "$BUILD/CMakeCache.txt" || fail "$BUILD needs -DVAI_SHADER_DIR=$D/shaders"
[ -f "$GOLDEN/swapped.png" ] || fail "no golden: python3 models/experimental/faceswap/conformance.py reference"
"$ADB" get-state >/dev/null 2>&1 || fail "no phone (adb devices)"
mkdir -p "$OUT"

FILES="insightface/scrfd/model.safetensors simswap/netarc/model.safetensors simswap/generator/model.safetensors"
"$ADB" shell "mkdir -p $D/shaders $D/e2e-team" >/dev/null
for f in $FILES; do
    want=$(shasum -a 256 "$CK/$f" | cut -d' ' -f1)
    have=$("$ADB" shell "sha256sum $D/ckpts/$f 2>/dev/null" | cut -d' ' -f1)
    if [ "$want" != "$have" ]; then
        "$ADB" shell "mkdir -p $D/ckpts/$(dirname "$f")"
        "$ADB" push "$CK/$f" "$D/ckpts/$f" >/dev/null || "$ADB" push "$CK/$f" "$D/ckpts/$f" >/dev/null || fail "push $f"
        have=$("$ADB" shell "sha256sum $D/ckpts/$f" | cut -d' ' -f1)
        [ "$want" = "$have" ] || fail "$f on the phone: SHA-256 $have, want $want"
    fi
done
"$ADB" shell "rm -f $D/shaders/*.spv"
"$ADB" push "$BUILD"/shaders/*.spv "$D/shaders/" >/dev/null
"$ADB" push "$BUILD/bin/demo-faceswap" "$D/" >/dev/null
"$ADB" push "$CK/samples/src.png" "$CK/samples/team.jpg" "$D/" >/dev/null
"$ADB" push "$GOLDEN/swapped.png" "$D/e2e-team/" >/dev/null
"$ADB" shell chmod 755 "$D/demo-faceswap"

run() { "$ADB" shell "cd $D && ./demo-faceswap --photo --source src.png --target team.jpg --ckpts $D/ckpts --fp32 $*" 2>&1; }
"$ADB" shell "getprop ro.product.model; dumpsys thermalservice | grep 'Thermal Status'" > "$OUT/device.txt"
status=0
run --verify e2e-team > "$OUT/verify.log" || status=1
grep -E "PSNR|rest of photo|Verification" "$OUT/verify.log"
if [ "$PROFILE" -gt 0 ]; then
    run --profile "$PROFILE" > "$OUT/profile.log"
    grep -E "profile|TOTAL" "$OUT/profile.log"
fi
run --bench "$RUNS" > "$OUT/bench.log"
grep -E "^run " "$OUT/bench.log"
echo "phone-check.sh: $([ $status = 0 ] && echo PASSED || echo FAILED), logs in $OUT"
exit $status
