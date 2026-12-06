#!/system/bin/sh
MODDIR=${0%/*}
DST=/data/local/tmp/kamifg

# NPU node permissions: only add what is missing (HTP uses the CDSP session only)
i=0
while [ $i -lt 30 ] && [ ! -e /dev/fastrpc-cdsp ]; do i=$((i + 1)); sleep 1; done
ensure_other() {  # $1 node, $2 r|rw
  [ -e "$1" ] || return
  m=$(stat -c %a "$1" 2>/dev/null) || return
  o=$(( ${m#${m%?}} ))
  case "$2" in
    rw) [ $((o & 6)) -eq 6 ] || chmod o+rw "$1" ;;
    r)  [ $((o & 4)) -eq 4 ] || chmod o+r "$1" ;;
  esac
}
ensure_other /dev/fastrpc-cdsp rw
ensure_other "/dev/dma_heap/qcom,system" r
ensure_other /dev/dma_heap/system r

# runtime (QAIRT HTP libs + flow models) in a location every app process can map
[ -L "$DST" ] && rm -f "$DST"
mkdir -p "$DST/lib" "$DST/models"
cp -f "$MODDIR"/qnn/*.so "$DST/lib/" 2>/dev/null
rm -f "$DST"/models/*.dlc; cp -f "$MODDIR"/models/*.kfm "$DST/models/" 2>/dev/null
for v in /vendor/lib64/libcdsprpc.so /odm/lib64/libcdsprpc.so; do
  [ -f "$v" ] && { cp -f "$v" "$DST/lib/libcdsprpc.so"; break; }
done
chown -R 0:0 "$DST"
chmod 0755 "$DST" "$DST/lib" "$DST/models"
chmod 0644 "$DST"/lib/* "$DST"/models/* 2>/dev/null
chcon -R u:object_r:apk_data_file:s0 "$DST" 2>/dev/null

# per-app refresh-rate lock daemon
chmod 0755 "$MODDIR/kamifg-watch.sh"
pkill -f kamifg-watch.sh 2>/dev/null
# own session: survives a root manager that kills the boot script's process group
setsid sh "$MODDIR/kamifg-watch.sh" </dev/null >/dev/null 2>&1 &

# settings app
(
  while [ "$(getprop sys.boot_completed)" != "1" ]; do sleep 3; done
  APK="$MODDIR/KamiFG.apk"
  APK_VC=30
  if [ -f "$APK" ]; then
    VC=$(dumpsys package io.kamifg.app 2>/dev/null | grep -m1 'versionCode=' | sed 's/.*versionCode=\([0-9]*\).*/\1/')
    if [ -z "$VC" ] || [ "$VC" -lt "$APK_VC" ] 2>/dev/null; then
      pm install -r -d "$APK" >/dev/null 2>&1 || {
        pm uninstall io.kamifg.app >/dev/null 2>&1
        pm install "$APK" >/dev/null 2>&1
      }
    fi
  fi
  appops set io.kamifg.app SYSTEM_ALERT_WINDOW allow 2>/dev/null
) &

# 再実行時の多重起動を防ぎつつ、debug_log=1 が有効な場合のみ常駐 logcat を起動する
pkill -f 'logcat .*kamifg/log/kamifg[.]log' 2>/dev/null
if grep -q '^debug_log=1' /data/adb/kamifg/global.conf /data/adb/kamifg/apps/*.conf 2>/dev/null; then
  (
    L=/data/adb/kamifg/log
    mkdir -p "$L"
    exec logcat -v threadtime -s kamifg:V -f "$L/kamifg.log" -r 1024 -n 2 >/dev/null 2>&1
  ) </dev/null >/dev/null 2>&1 &
fi
