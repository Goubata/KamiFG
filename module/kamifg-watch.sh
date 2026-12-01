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
        echo "mode=$(dumpsys SurfaceFlinger 2>/dev/null | grep -m1 -o 'activeMode={id=[0-9]*' | sed 's/.*id=//')"
    } > "$SAVE"
}

restore_state() {
    [ -f "$SAVE" ] || return
    min=$(grep '^min=' "$SAVE" | cut -d= -f2)
    peak=$(grep '^peak=' "$SAVE" | cut -d= -f2)
    mode=$(grep '^mode=' "$SAVE" | cut -d= -f2)
    [ -n "$mode" ] && service call SurfaceFlinger 1035 i32 "$mode" >/dev/null 2>&1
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
    settings put system min_refresh_rate "$1.0"
    settings put system peak_refresh_rate "$1.0"
    id=$(mode_for "$1")
    [ -n "$id" ] && service call SurfaceFlinger 1035 i32 "$id" >/dev/null 2>&1
}

# a lock left over by a crash/reboot is undone first
restore_state

while true; do
    want=""
    if grep -q '^enabled=0' $D/global.conf 2>/dev/null; then master=0; else master=1; fi
    for f in $D/apps/*.conf; do
        [ -f "$f" ] || continue
        pkg=${f##*/}; pkg=${pkg%.conf}
        hz=$(grep -m1 '^refresh_hz=' "$f" | cut -d= -f2); [ -z "$hz" ] && hz=-1
        [ "$hz" = "0" ] && continue
        if [ "$hz" = "-1" ]; then
            [ "$master" = 1 ] && grep -q '^enabled=1' "$f" || continue
            grep -q '^mode=target' "$f" || continue        # auto/multiplier: the panel max is used anyway
            hz=$(grep -m1 '^target_fps=' "$f" | cut -d= -f2)
            [ -z "$hz" ] && continue
        fi
        for pid in $(pidof "$pkg" 2>/dev/null); do
            [ "$(cat /proc/$pid/oom_score_adj 2>/dev/null)" = "0" ] && { want="$pkg:$hz"; break; }
        done
        [ -n "$want" ] && break
    done
    if [ "$want" != "$applied" ]; then
        if [ -n "$want" ]; then apply "${want##*:}"; else restore_state; fi
        applied="$want"
    fi
    sleep 1
done
