#!/system/bin/sh
# KamiFG per-app refresh-rate lock (root daemon, started by service.sh).
#
# apps/<pkg>.conf: refresh_hz=-1  lock to the frame-generation output rate (default)
#                  refresh_hz=0   leave the display to the system
#                  refresh_hz=N   lock the panel to N Hz while the app is in front
# While locked, variable refresh is off (min = peak = N and the display mode is forced
# through SurfaceFlinger); the previous state is restored when the app leaves.
D=/data/adb/kamifg
SAVE=$D/.refresh_saved
applied=""

# one watcher only: two would undo each other's lock/restore
PIDF=$D/.watch.pid
if [ -f "$PIDF" ]; then
    old_pid=$(cat "$PIDF" 2>/dev/null)
    if [ -n "$old_pid" ] && [ "$old_pid" != "$$" ] && grep -q "${0##*/}" "/proc/$old_pid/cmdline" 2>/dev/null; then
        exit 0
    fi
fi
echo $$ > "$PIDF"

mode_for() {  # $1 = Hz -> display mode id at the current resolution
    cur_w=$(dumpsys SurfaceFlinger 2>/dev/null | grep -m1 -o 'activeMode={id=[0-9]*, hwcId=[0-9]*, resolution=[0-9]*' | sed 's/.*resolution=//')
    dumpsys display 2>/dev/null | grep -o 'DisplayMode{id=[0-9]*, width=[0-9]*, height=[0-9]*[^}]*peakRefreshRate=[0-9.]*' |
        while read -r line; do
            id=$(echo "$line" | sed 's/.*id=\([0-9]*\),.*/\1/')
            w=$(echo "$line" | sed 's/.*width=\([0-9]*\),.*/\1/')
            hz=$(echo "$line" | sed 's/.*peakRefreshRate=\([0-9]*\).*/\1/')
            [ -n "$cur_w" ] && [ "$w" != "$cur_w" ] && continue
            [ "$hz" = "$1" ] && { echo "$id"; break; }
        done | head -n1
}

save_state() {
    [ -f "$SAVE" ] && return
    {
        echo "min=$(settings get system min_refresh_rate)"
        echo "peak=$(settings get system peak_refresh_rate)"
    } > "$SAVE"
}

restore_state() {
    [ -f "$SAVE" ] || return
    min=$(grep '^min=' "$SAVE" | cut -d= -f2)
    peak=$(grep '^peak=' "$SAVE" | cut -d= -f2)
    r_min="$min"; r_peak="$peak"; verify=6   # checked again over the next seconds
    # release the forced display mode (an invalid id clears SurfaceFlinger's override):
    # forcing the old mode again would keep variable refresh disabled
    service call SurfaceFlinger 1035 i32 -1 >/dev/null 2>&1
    if [ -n "$min" ] && [ "$min" != "null" ]; then settings put system min_refresh_rate "$min"; else settings delete system min_refresh_rate; fi
    if [ -n "$peak" ] && [ "$peak" != "null" ]; then
        settings put system peak_refresh_rate 60     # nudge: makes the policy re-evaluate
        settings put system peak_refresh_rate "$peak"
    else
        settings delete system peak_refresh_rate
    fi
    rm -f "$SAVE"
}

apply() {  # $1 = Hz
    save_state
    locked_hz="$1"
    settings put system min_refresh_rate "$1.0"
    settings put system peak_refresh_rate "$1.0"
    id=$(mode_for "$1")
    [ -n "$id" ] && service call SurfaceFlinger 1035 i32 "$id" >/dev/null 2>&1
}

# global.conf または apps/*.conf のいずれかで debug_log が有効かを判定する
# native/config.cpp と同様に前後空白・#コメント・大文字小文字（1/true/on/yes）を許容し、各ファイル最終行を採用する
debug_log_enabled() {
    for f in "$D/global.conf" "$D"/apps/*.conf; do
        [ -f "$f" ] || continue
        val=$(awk -F= '
            {
                sub(/#.*/, "")
                if (NF < 2) next
                k = $1
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", k)
                if (k != "debug_log") next
                v = substr($0, index($0, "=") + 1)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
                last = tolower(v)
            }
            END { print last }
        ' "$f" 2>/dev/null)
        case "$val" in
            1|true|on|yes) return 0 ;;
        esac
    done
    return 1
}

# 設定ファイルの更新に合わせて常駐 logcat の起動・停止を動的に追従させる
logcat_pid=""
logcat_want=0
last_conf_sig="__init__"
trap '[ -n "$logcat_pid" ] && kill "$logcat_pid" 2>/dev/null' EXIT TERM INT
logcat_alive() {
    [ -n "$logcat_pid" ] && grep -q 'kamifg/log/kamifg\.log' "/proc/$logcat_pid/cmdline" 2>/dev/null
}
sync_logcat() {
    conf_sig=$(stat -c '%Y:%n' "$D/global.conf" "$D/apps" "$D"/apps/*.conf 2>/dev/null)
    if [ "$conf_sig" = "$last_conf_sig" ]; then
        if [ "$logcat_want" = 0 ]; then return; fi
        if logcat_alive; then return; fi
    else
        last_conf_sig="$conf_sig"
        if debug_log_enabled; then logcat_want=1; else logcat_want=0; fi
    fi
    if [ "$logcat_want" = 1 ]; then
        if ! logcat_alive; then
            [ -n "$logcat_pid" ] && { wait "$logcat_pid" 2>/dev/null; logcat_pid=""; }
            pkill -f 'logcat .*kamifg/log/kamifg[.]log' 2>/dev/null
            mkdir -p "$D/log"
            logcat -v threadtime -s kamifg:V -f "$D/log/kamifg.log" -r 1024 -n 2 </dev/null >/dev/null 2>&1 &
            logcat_pid=$!
        fi
    else
        if [ -n "$logcat_pid" ]; then
            kill "$logcat_pid" 2>/dev/null
            wait "$logcat_pid" 2>/dev/null
            logcat_pid=""
        fi
        pkill -f 'logcat .*kamifg/log/kamifg[.]log' 2>/dev/null
    fi
}

# 全バックライトの輝度が 0 なら画面消灯とみなす（読み取れない端末では安全側＝点灯扱い）
screen_is_off() {
    found=0
    for bl in /sys/class/backlight/*/brightness /sys/class/leds/lcd-backlight/brightness; do
        [ -r "$bl" ] || continue
        found=1
        val=$(cat "$bl" 2>/dev/null)
        [ "$val" != "0" ] && return 1
    done
    [ "$found" = 1 ]
}

# 設定済みゲームのいずれかが起動中かを pidof 1 回で判定する
any_configured_running() {
    pkgs=""
    for f in $D/apps/*.conf; do
        [ -f "$f" ] || continue
        p=${f##*/}; p=${p%.conf}
        pkgs="$pkgs $p"
    done
    [ -n "$pkgs" ] && pidof $pkgs >/dev/null 2>&1
}

# ログディレクトリを無条件に確保し、起動直後の debug_log 設定に合わせて logcat を同期する
mkdir -p "$D/log"
sync_logcat

# a lock left over by a crash/reboot is undone first
restore_state

hud_pkg=""
hud_tick=0
while true; do
    # 画面消灯中かつロック・HUD・復帰確認がいずれも非アクティブならポーリングを休止する
    if [ -z "$applied" ] && [ -z "$hud_pkg" ] && [ "${verify:-0}" -le 0 ] && screen_is_off; then
        hud_seen=""; hud_stable=0
        sleep 10
        continue
    fi
    sync_logcat
    want=""
    fg=""
    if any_configured_running; then
        if grep -q '^enabled=0' $D/global.conf 2>/dev/null; then master=0; else master=1; fi
        # the focused app as the window manager sees it (a backgrounded game can keep
        # oom_score_adj 0 on some ROMs / with game modes, which left the refresh lock on)
        top=$(dumpsys window displays 2>/dev/null | grep -m1 'mFocusedApp=' | sed -n 's/.* u[0-9]* \([^/ ]*\)\/.*/\1/p')
        for f in $D/apps/*.conf; do
            [ -f "$f" ] || continue
            pkg=${f##*/}; pkg=${pkg%.conf}
            on=0
            [ "$master" = 1 ] && grep -q '^enabled=1' "$f" && on=1
            front=0
            if [ -n "$top" ]; then
                [ "$pkg" = "$top" ] && pidof "$pkg" >/dev/null 2>&1 && front=1
            else  # window manager not readable from here: fall back to the process priority
                # of the app process itself (a zygote child): games fork helper processes with the
                # same name that keep oom_score_adj 0 after the game went to the background
                zy=" $(pidof zygote64 zygote 2>/dev/null) "
                for pid in $(pidof "$pkg" 2>/dev/null); do
                    pp=$(cut -d' ' -f4 /proc/$pid/stat 2>/dev/null)
                    case "$zy" in *" $pp "*) ;; *) continue ;; esac
                    [ "$(cat /proc/$pid/oom_score_adj 2>/dev/null)" = "0" ] && { front=1; break; }
                done
            fi
            [ "$front" = 1 ] || continue
            [ "$on" = 1 ] && fg="$pkg"
            hz=$(grep -m1 '^refresh_hz=' "$f" | cut -d= -f2); [ -z "$hz" ] && hz=-1
            if [ "$hz" = "-1" ]; then
                hz=""
                if [ "$on" = 1 ] && grep -q '^mode=target' "$f"; then   # auto/multiplier: the panel max is used anyway
                    hz=$(grep -m1 '^target_fps=' "$f" | cut -d= -f2)
                fi
            elif [ "$hz" = "0" ]; then
                hz=""
            fi
            [ -n "$hz" ] && want="$pkg:$hz"
            break
        done
    elif [ -z "$applied" ] && [ -z "$hud_pkg" ] && [ "${verify:-0}" -le 0 ]; then
        # 設定済みゲームが 1 つも起動していない間は dumpsys を呼ばず低頻度で待機する
        hud_seen=""; hud_stable=0
        sleep 3
        continue
    fi
    # leaving needs 2 s in a row (app-switch transitions can briefly focus something else)
    if [ -z "$want" ] && [ -n "$applied" ]; then
        miss=$((${miss:-0} + 1))
        [ "$miss" -lt 2 ] && want="$applied"
    else
        miss=0
    fi
    if [ "$want" != "$applied" ]; then
        if [ -n "$want" ]; then apply "${want##*:}"; else restore_state; fi
        applied="$want"
    fi
    # the settings app's HUD runs only while a game with KamiFG is in front
    # HUD start/stop only after 2 s in the same state: a stop that reaches the service
    # before it called startForeground() crashes the app (games flip focus while starting)
    if [ "$fg" = "${hud_seen:-}" ]; then hud_stable=$((${hud_stable:-0} + 1)); else hud_stable=0; hud_seen="$fg"; fi
    if [ "$hud_stable" -lt 2 ]; then
        :
    elif [ -n "$fg" ] && [ ! -f $D/hud_off ]; then
        hud_tick=$((hud_tick + 1))
        # (re)start on entering the game, and every 30 s while it stays in front (harmless if running)
        if [ "$fg" != "$hud_pkg" ] || [ "$hud_tick" -ge 30 ]; then
            # granted from here (root daemon): some ROMs refuse appops from an app's su shell
            if [ "$fg" != "$hud_pkg" ]; then
                g=$(appops set io.kamifg.app SYSTEM_ALERT_WINDOW allow 2>&1)
                st=$(am start-foreground-service -n io.kamifg.app/.OverlayService 2>&1 | tail -1)
                # one line per game start, for the diagnostic log
                mkdir -p "$D/log"
                hl=$D/log/hud.txt
                [ -f $hl ] && [ "$(wc -c < $hl)" -gt 16384 ] && mv -f $hl $hl.old
                echo "$(date '+%m-%d %T') $fg grant=${g:-ok} now=$(appops get io.kamifg.app SYSTEM_ALERT_WINDOW 2>&1 | head -1) start=$st" >> $hl
            else
                am start-foreground-service -n io.kamifg.app/.OverlayService >/dev/null 2>&1
            fi
            hud_pkg="$fg"
            hud_tick=0
        fi
    elif [ -n "$hud_pkg" ]; then
        am stopservice -n io.kamifg.app/.OverlayService >/dev/null 2>&1
        hud_pkg=""
    fi
    # after a restore: make sure the display policy really left the locked rate
    if [ -z "$want" ] && [ "${verify:-0}" -gt 0 ]; then
        verify=$((verify - 1))
        lo=$(dumpsys SurfaceFlinger 2>/dev/null | grep -m1 -o 'primaryRanges={physical=\[[0-9.]*' | sed 's/.*\[//')
        lo=${lo%%.*}
        if [ -n "$lo" ] && [ -n "$locked_hz" ] && [ "$lo" = "$locked_hz" ] && [ "${r_min%%.*}" != "$locked_hz" ]; then
            service call SurfaceFlinger 1035 i32 -1 >/dev/null 2>&1
            if [ -n "$r_min" ] && [ "$r_min" != "null" ]; then settings put system min_refresh_rate "$r_min"; else settings delete system min_refresh_rate; fi
            settings put system peak_refresh_rate 60
            if [ -n "$r_peak" ] && [ "$r_peak" != "null" ]; then settings put system peak_refresh_rate "$r_peak"; else settings delete system peak_refresh_rate; fi
        fi
    fi
    sleep 1
done
