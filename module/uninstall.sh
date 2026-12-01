#!/system/bin/sh
pkill -f kamifg-watch.sh 2>/dev/null
service call SurfaceFlinger 1035 i32 -1 >/dev/null 2>&1   # release a forced display mode
if [ -f /data/adb/kamifg/.refresh_saved ]; then
  S=/data/adb/kamifg/.refresh_saved
  min=$(grep '^min=' $S | cut -d= -f2); peak=$(grep '^peak=' $S | cut -d= -f2)
  if [ -n "$min" ] && [ "$min" != "null" ]; then settings put system min_refresh_rate "$min"; else settings delete system min_refresh_rate; fi
  if [ -n "$peak" ] && [ "$peak" != "null" ]; then
    settings put system peak_refresh_rate 60; settings put system peak_refresh_rate "$peak"
  else
    settings delete system peak_refresh_rate
  fi
  rm -f $S
fi
rm -rf /data/local/tmp/kamifg
pm uninstall io.kamifg.app >/dev/null 2>&1
# keep /data/adb/kamifg (your per-game settings); delete it manually for a clean wipe
