#!/bin/bash
# Build the app (with the self-test lib), install it on this phone and run the self test.
# Usage: devtest.sh [--nobuild] src target secs engine quality mode speed
set -e
K=$(cd "$(dirname "$0")/.." && pwd); H=$K/tools/h
if [ "$1" != "--nobuild" ]; then
  (cd "$K/app" && ./gradlew --offline -q assembleRelease -Pkotlin.compiler.execution.strategy=in-process 2>&1 | grep -v 'SDK processing' || true)
  cp "$K/app/app/build/outputs/apk/release/app-release.apk" /sdcard/kfgdeploy/KamiFG.apk
  $H 'cp /sdcard/kfgdeploy/KamiFG.apk /data/local/tmp/KamiFG.apk && pm install -r -d /data/local/tmp/KamiFG.apk >/dev/null'
else shift; fi
$H "input keyevent KEYCODE_WAKEUP; logcat -c -b main; am start -S -W -n io.kamifg.app/.SelfTestActivity --ei src ${1:-30} --ei target ${2:-120} --ei secs ${3:-10} --ei engine ${4:-0} --ei quality ${5:-2} --ei mode ${6:-0} --ef speed ${7:-1.0} --ez gl ${GL:-false} >/dev/null; sleep 2; n=0; sb=0; sw=0; for i in \$(seq 1 120); do sleep 0.5; b=\$(cut -d% -f1 /sys/class/kgsl/kgsl-3d0/gpu_busy_percentage | tr -d ' '); c=\$(cat /sys/class/kgsl/kgsl-3d0/clock_mhz); n=\$((n+1)); sb=\$((sb+b)); sw=\$((sw+b*c)); logcat -d -s kamifg | grep -q SELFTEST-DONE && break; done; echo \"GPU avg busy=\$((sb/n))% work=\$((sw/n/100)) MHz-equiv (samples \$n)\"; logcat -d -s kamifg:* AndroidRuntime:E DEBUG:F libc:F | grep -E 'SELFTEST|presents|display|jitter|cpu=|src_fps|gpu_|npu|starved|fg:|FATAL|Abort|signal|ERROR|swapchain' | grep -v 'SELFTEST-DONE' | sed 's/^.*kamifg  : //'"
