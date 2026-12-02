#!/bin/bash
# Builds the zygisk library, the settings app and the flashable module zip.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
VER=$(grep '^version=' "$ROOT/module/module.prop" | cut -d= -f2)
OUT="$ROOT/dist"
STAGE="$ROOT/build/stage"

[ -f "$ROOT/third_party/qairt/include/QNN/QnnInterface.h" ] || python3 -I "$ROOT/tools/fetch-qairt.py"
python3 -I "$ROOT/build-native.py"
(cd "$ROOT/app" && ./gradlew --offline -q assembleRelease -Pkotlin.compiler.execution.strategy=in-process)

rm -rf "$STAGE" && mkdir -p "$STAGE/zygisk" "$STAGE/qnn" "$STAGE/models" "$OUT"
cp -r "$ROOT/module/." "$STAGE/"
cp "$ROOT/build/libkamifg.so" "$STAGE/zygisk/arm64-v8a.so"
cp "$ROOT/app/app/build/outputs/apk/release/app-release.apk" "$STAGE/KamiFG.apk"
Q="$ROOT/third_party/qairt/lib"
cp "$Q"/aarch64-android/libQnnHtp.so "$Q"/aarch64-android/libQnnHtpPrepare.so "$Q"/aarch64-android/libQnnSystem.so \
   "$Q"/aarch64-android/libQnnHtpV7[359]Stub.so "$Q"/aarch64-android/libQnnHtpV81Stub.so "$STAGE/qnn/"
for v in 73 75 79 81; do cp "$Q/hexagon-v$v/unsigned/libQnnHtpV${v}Skel.so" "$STAGE/qnn/"; done
cp "$ROOT"/models/*.kfm "$STAGE/models/"
mkdir -p "$STAGE/licenses" && cp "$ROOT/third_party/qairt/LICENSE.pdf" "$STAGE/licenses/QAIRT-LICENSE.pdf"
cp "$ROOT/THIRD_PARTY.md" "$STAGE/licenses/"

ZIP="$OUT/KamiFG-$VER.zip"
rm -f "$ZIP"
(cd "$STAGE" && zip -qr -9 "$ZIP" . -x '*.tmp')
# lite: without the bundled QAIRT runtime (the device's own QNN is used; without one the NPU stays off)
LITE="$OUT/KamiFG-$VER-lite.zip"
rm -f "$LITE"
(cd "$STAGE" && zip -qr -9 "$LITE" . -x '*.tmp' -x 'qnn/*' -x 'licenses/QAIRT-LICENSE.pdf')
cp "$ROOT/app/app/build/outputs/apk/release/app-release.apk" "$OUT/KamiFG-$VER.apk"
ls -la "$ZIP" "$LITE" "$OUT/KamiFG-$VER.apk"
