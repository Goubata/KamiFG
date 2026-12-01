SKIPUNZIP=0

ui_print "- KamiFG: GPU + NPU cooperative frame generation"
if [ "$ARCH" != "arm64" ]; then
  abort "! arm64 only (ARCH=$ARCH)"
fi
if [ "$API" -lt 31 ]; then
  abort "! Android 12 or newer required"
fi

# Zygisk check (Magisk Zygisk, Zygisk Next, ReZygisk)
if [ ! -d /data/adb/modules/zygisksu ] && [ ! -d /data/adb/modules/rezygisk ] && [ "$ZYGISK_ENABLED" != "1" ]; then
  ui_print "! Zygisk was not detected. KamiFG needs Zygisk (Zygisk Next / ReZygisk / Magisk Zygisk)."
fi

# persistent config (kept across module updates)
mkdir -p /data/adb/kamifg/apps
if [ ! -f /data/adb/kamifg/global.conf ]; then
  cp -f "$MODPATH/global.conf.default" /data/adb/kamifg/global.conf
fi
chown -R 0:0 /data/adb/kamifg
chmod 0755 /data/adb/kamifg /data/adb/kamifg/apps
chmod 0644 /data/adb/kamifg/global.conf

set_perm_recursive "$MODPATH" 0 0 0755 0644
ui_print "- configure games in the KamiFG app, then (re)launch the game"
ui_print "- log: logcat -s kamifg"
