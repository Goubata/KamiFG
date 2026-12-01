#!/system/bin/sh
pkill -f kamifg-watch.sh 2>/dev/null
if [ -f /data/adb/kamifg/.refresh_saved ]; then
  settings delete system min_refresh_rate
  settings put system peak_refresh_rate "$(grep '^peak=' /data/adb/kamifg/.refresh_saved | cut -d= -f2)"
  rm -f /data/adb/kamifg/.refresh_saved
fi
rm -rf /data/local/tmp/kamifg
pm uninstall io.kamifg.app >/dev/null 2>&1
# keep /data/adb/kamifg (your per-game settings); delete it manually for a clean wipe
