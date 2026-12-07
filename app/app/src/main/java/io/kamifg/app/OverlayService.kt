package io.kamifg.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.BatteryManager
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.provider.Settings
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.style.StyleSpan
import android.view.Gravity
import android.view.MotionEvent
import android.view.WindowManager
import android.widget.TextView
import kotlin.concurrent.thread
import kotlin.math.abs

/** HUD settings (per device, set in the app's Global tab). */
object Hud {
    private fun p(c: Context) = c.getSharedPreferences("kfg", Context.MODE_PRIVATE)
    fun power(c: Context) = p(c).getBoolean("hud_power", true)
    fun setPower(c: Context, v: Boolean) = p(c).edit().putBoolean("hud_power", v).apply()
    fun size(c: Context) = p(c).getInt("hud_size", 1)          // 0 small, 1 normal, 2 large
    fun setSize(c: Context, v: Int) = p(c).edit().putInt("hud_size", v).apply()
    fun pos(c: Context) = p(c).getInt("hud_pos", 0)            // 0 TL, 1 TR, 2 BL, 3 BR
    fun setPos(c: Context, v: Int) = p(c).edit().putInt("hud_pos", v).apply()
    fun detail(c: Context) = p(c).getBoolean("hud_detail", true)
    fun setDetail(c: Context, v: Boolean) = p(c).edit().putBoolean("hud_detail", v).apply()
}

/** Always-on-top frame-generation HUD for the game in front. */
class OverlayService : Service() {
    private var view: TextView? = null
    private val ui = Handler(Looper.getMainLooper())
    @Volatile private var running = false
    private val sh = RootShell()

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (intent?.action == ACTION_RELOAD) {
            view?.let { v -> ui.post { applyStyle(v); placeAgain(v) } }
            return START_NOT_STICKY
        }
        I18n.update(this)
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel("overlay", "KamiFG HUD", NotificationManager.IMPORTANCE_MIN))
        val n = Notification.Builder(this, "overlay").setSmallIcon(R.drawable.ic_launcher)
            .setContentTitle("KamiFG").setContentText(tr("HUD表示中", "HUD on")).build()
        startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        if (view == null && Settings.canDrawOverlays(this)) show()
        else if (view == null) {
            android.util.Log.w("kamifg", "HUD: no permission to display over other apps - not shown")
            stopSelf()
        }
        isRunning = true
        // started by the module while a game with KamiFG is in front; never restarted by the system
        return START_NOT_STICKY
    }

    private lateinit var lp: WindowManager.LayoutParams

    private fun applyStyle(tv: TextView) {
        val sz = Hud.size(this)
        tv.textSize = when (sz) { 0 -> 9.5f; 2 -> 14f; else -> 11.5f }
        val pad = when (sz) { 0 -> 12; 2 -> 26; else -> 18 }
        tv.setPadding(pad + 6, pad, pad + 6, pad)
    }

    private fun placeAgain(tv: TextView) {
        lp.gravity = when (Hud.pos(this)) {
            1 -> Gravity.TOP or Gravity.END
            2 -> Gravity.BOTTOM or Gravity.START
            3 -> Gravity.BOTTOM or Gravity.END
            else -> Gravity.TOP or Gravity.START
        }
        lp.x = 24; lp.y = 96
        getSystemService(WindowManager::class.java).updateViewLayout(tv, lp)
    }

    private fun show() {
        val wm = getSystemService(WindowManager::class.java)
        val tv = TextView(this).apply {
            setTextColor(Color.WHITE)
            typeface = Typeface.MONOSPACE
            background = GradientDrawable().apply { cornerRadius = 28f; setColor(0xB0101418.toInt()) }
            text = "KamiFG"
        }
        applyStyle(tv)
        lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT, WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        )
        var dx = 0f; var dy = 0f
        var downX = 0f; var downY = 0f
        tv.setOnTouchListener { v, e ->
            when (e.action) {
                MotionEvent.ACTION_DOWN -> { dx = lp.x - e.rawX; dy = lp.y - e.rawY; downX = e.rawX; downY = e.rawY }
                MotionEvent.ACTION_UP -> {
                    // a tap (not a drag) opens / closes the live HDR panel
                    if (abs(e.rawX - downX) < 24 && abs(e.rawY - downY) < 24) togglePanel()
                }
                MotionEvent.ACTION_MOVE -> {
                    val sx = if ((lp.gravity and Gravity.END) == Gravity.END) -1 else 1
                    val sy = if ((lp.gravity and Gravity.BOTTOM) == Gravity.BOTTOM) -1 else 1
                    lp.x = (e.rawX * sx + dx * sx).toInt().coerceAtLeast(0)
                    lp.y = (e.rawY * sy + dy * sy).toInt().coerceAtLeast(0)
                    wm.updateViewLayout(v, lp)
                }
            }
            true
        }
        lp.gravity = Gravity.TOP or Gravity.START
        lp.x = 24; lp.y = 96
        tv.visibility = android.view.View.GONE
        wm.addView(tv, lp)
        view = tv
        placeAgain(tv)
        running = true
        thread(name = "kfg-hud", isDaemon = true) { poll() }
    }

    // ---------------------------------------------------------------- live HDR panel
    @Volatile private var curPkg: String? = null
    private var panel: android.view.View? = null
    private val liveSh = RootShell()
    private val liveLock = Object()
    @Volatile private var livePending: String? = null
    private var liveThread: Thread? = null

    /** Sends the values to the running game (setprop, read by the hook in the game). */
    private fun pushLive(pkg: String, c: Conf) {
        val v = "${if (c.hdr) 1 else 0} ${c.hdrPeak} ${c.hdrWhite} ${c.hdrBoost} ${c.hdrGamma} ${c.hdrContrast} ${c.hdrSat}"
        synchronized(liveLock) {
            val l = listOf(c.light, c.lightAo, c.lightRefl, c.lightBloom, c.lightRays).joinToString(" ") { if (it) "1" else "0" } +
                " ${c.lightAoS} ${c.lightReflS} ${c.lightBloomS} ${c.lightRaysS} ${c.lightBounceS}"
            livePending = "setprop debug.kamifg.hdr_pkg $pkg; setprop debug.kamifg.hdr '$v'; setprop debug.kamifg.light '$pkg $l'"
            liveLock.notifyAll()
        }
        if (liveThread == null) liveThread = thread(name = "kfg-hdr-live", isDaemon = true) {
            while (true) {
                val cmd = synchronized(liveLock) {
                    while (livePending == null) liveLock.wait()
                    livePending.also { livePending = null }
                }
                liveSh.exec(cmd!!)  // coalesces: only the newest slider position is sent
            }
        }
    }

    private fun togglePanel() {
        panel?.let { closePanel(); return }
        val pkg = curPkg ?: return
        thread {
            val g = Store.global()
            val saved = Store.apps(g)[pkg] ?: return@thread
            ui.post { if (panel == null) showPanel(pkg, saved) }
        }
    }

    private var pendingSave: (() -> Unit)? = null

    private fun closePanel() {
        pendingSave?.invoke()  // keep the values that were set
        pendingSave = null
        panel?.let { getSystemService(WindowManager::class.java).removeView(it) }
        panel = null
    }

    private fun showPanel(pkg: String, saved: Conf) {
        val dp = resources.displayMetrics.density
        var cur = saved
        var dirty = false
        val root = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            background = GradientDrawable().apply { cornerRadius = 20 * dp; setColor(0xE6101418.toInt()) }
            setPadding((16 * dp).toInt(), (12 * dp).toInt(), (16 * dp).toInt(), (12 * dp).toInt())
        }
        fun label(t: String, size: Float = 13f, color: Int = Color.WHITE) = TextView(this).apply {
            text = t; textSize = size; setTextColor(color)
        }
        root.addView(label(tr("HDR・光の効果 (リアルタイム)", "HDR & lighting (live)"), 15f).apply { typeface = Typeface.DEFAULT_BOLD })
        val status = label("", 11f, 0xFF9AA4AE.toInt())
        root.addView(status)
        // every change is kept: saved shortly after the last one, and at once when the panel closes,
        // so the panel shows the values that were set the next time it opens (and the game keeps them)
        var base = saved
        fun persist(toSave: Conf, done: ((Boolean) -> Unit)? = null) {
            thread {
                // merge into the file as it is now (other settings may have changed meanwhile)
                val g = Store.global()
                val latest = Store.apps(g)[pkg] ?: base
                val ok = Store.saveApp(pkg, latest.copy(hdr = toSave.hdr, hdrPeak = toSave.hdrPeak, hdrWhite = toSave.hdrWhite,
                    hdrBoost = toSave.hdrBoost, hdrGamma = toSave.hdrGamma, hdrContrast = toSave.hdrContrast, hdrSat = toSave.hdrSat,
                    light = toSave.light, lightAo = toSave.lightAo, lightRefl = toSave.lightRefl, lightBloom = toSave.lightBloom,
                    lightRays = toSave.lightRays, lightAoS = toSave.lightAoS, lightReflS = toSave.lightReflS,
                    lightBloomS = toSave.lightBloomS, lightRaysS = toSave.lightRaysS, lightBounceS = toSave.lightBounceS))
                ui.post {
                    if (ok && cur == toSave) { base = toSave; dirty = false }
                    done?.invoke(ok)
                }
            }
        }
        val autoSave = Runnable {
            val toSave = cur
            persist(toSave) { ok ->
                status.text = if (ok) tr("保存しました", "saved") else tr("保存に失敗", "save failed")
            }
        }
        pendingSave = { ui.removeCallbacks(autoSave); if (dirty) autoSave.run() }
        fun changed(n: Conf) {
            cur = n
            dirty = true
            status.text = tr("変更中…", "changing…")
            pushLive(pkg, cur)
            ui.removeCallbacks(autoSave)
            ui.postDelayed(autoSave, 700)
        }
        val onSw = android.widget.Switch(this).apply {
            text = tr("HDR 出力", "HDR output"); setTextColor(Color.WHITE); isChecked = cur.hdr
            setOnCheckedChangeListener { _, on -> changed(cur.copy(hdr = on)) }
        }
        root.addView(onSw)
        val lightSw = ArrayList<Pair<android.widget.Switch, (Conf) -> Boolean>>()
        fun lsw(t: String, get: (Conf) -> Boolean, set: (Conf, Boolean) -> Conf) {
            val w = android.widget.Switch(this).apply {
                text = t; setTextColor(Color.WHITE); textSize = 13f; isChecked = get(cur)
                setOnCheckedChangeListener { _, on -> changed(set(cur, on)) }
            }
            root.addView(w); lightSw.add(w to get)
        }
        lsw(tr("光の効果 (実験的)", "Lighting (experimental)"), { it.light }, { c, v -> c.copy(light = v) })
        lsw(tr("  影", "  Shadows"), { it.lightAo }, { c, v -> c.copy(lightAo = v) })
        lsw(tr("  反射", "  Reflections"), { it.lightRefl }, { c, v -> c.copy(lightRefl = v) })
        lsw(tr("  にじみ (ブルーム)", "  Glow (bloom)"), { it.lightBloom }, { c, v -> c.copy(lightBloom = v) })
        lsw(tr("  光の筋 (ゴッドレイ)", "  Light shafts"), { it.lightRays }, { c, v -> c.copy(lightRays = v) })
        val sliders = ArrayList<() -> Unit>()  // refresh from `cur` (revert)
        fun slider(name: String, min: Int, max: Int, step: Int, get: (Conf) -> Int, set: (Conf, Int) -> Conf,
                   fmt: (Int) -> String) {
            val t = label("", 12f)
            val sb = android.widget.SeekBar(this).apply { this.max = (max - min) / step }
            fun show() { t.text = "$name  ${fmt(get(cur))}" }
            fun load() { sb.progress = ((get(cur).coerceIn(min, max) - min) / step); show() }
            sb.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(b: android.widget.SeekBar, p: Int, fromUser: Boolean) {
                    if (!fromUser) return
                    changed(set(cur, min + p * step)); show()
                }
                override fun onStartTrackingTouch(b: android.widget.SeekBar) {}
                override fun onStopTrackingTouch(b: android.widget.SeekBar) {}
            })
            root.addView(t); root.addView(sb, android.widget.LinearLayout.LayoutParams(-1, -2))
            load(); sliders.add(::load)
        }
        slider(tr("  影の強さ", "  Shadow strength"), 0, 200, 5, { it.lightAoS }, { c, v -> c.copy(lightAoS = v) }, { "$it %" })
        slider(tr("  照り返しの強さ", "  Light bounce strength"), 0, 200, 5, { it.lightBounceS }, { c, v -> c.copy(lightBounceS = v) }, { "$it %" })
        slider(tr("  反射の強さ", "  Reflection strength"), 0, 200, 5, { it.lightReflS }, { c, v -> c.copy(lightReflS = v) }, { "$it %" })
        slider(tr("  にじみの強さ", "  Glow strength"), 0, 200, 5, { it.lightBloomS }, { c, v -> c.copy(lightBloomS = v) }, { "$it %" })
        slider(tr("  光の筋の強さ", "  Light shaft strength"), 0, 200, 5, { it.lightRaysS }, { c, v -> c.copy(lightRaysS = v) }, { "$it %" })
        val peakMax = saved.hdrPanel.coerceIn(400, 10000)
        slider(tr("白の明るさ", "SDR white"), 50, 2000, 10, { it.hdrWhite }, { c, v -> c.copy(hdrWhite = v, hdrPeak = maxOf(c.hdrPeak, v)) }, { "$it nits" })
        slider(tr("ピーク", "Peak"), 100, peakMax, 50, { it.hdrPeak }, { c, v -> c.copy(hdrPeak = maxOf(v, c.hdrWhite)) }, { "$it nits" })
        slider(tr("ハイライト強調", "Highlight boost"), 0, 100, 5, { it.hdrBoost }, { c, v -> c.copy(hdrBoost = v) }, { "$it %" })
        // leftmost position = the sRGB curve (stored as 0)
        slider(tr("ガンマ", "Gamma"), 140, 300, 5, { if (it.hdrGamma <= 0) 140 else it.hdrGamma },
            { c, v -> c.copy(hdrGamma = if (v < 150) 0 else v) }, { if (it < 150) "sRGB" else "%.2f".format(it / 100.0) })
        slider(tr("コントラスト", "Contrast"), 50, 150, 5, { it.hdrContrast }, { c, v -> c.copy(hdrContrast = v) }, { "$it %" })
        slider(tr("彩度", "Saturation"), 50, 150, 5, { it.hdrSat }, { c, v -> c.copy(hdrSat = v) }, { "$it %" })
        val opened = saved  // what the panel showed when it opened ("Revert")
        val row = android.widget.LinearLayout(this).apply { orientation = android.widget.LinearLayout.HORIZONTAL }
        fun button(t: String, act: () -> Unit) = android.widget.Button(this).apply {
            text = t; isAllCaps = false; textSize = 12f; minWidth = 0; minimumWidth = 0
            setPadding((4 * dp).toInt(), paddingTop, (4 * dp).toInt(), paddingBottom)
            setOnClickListener { act() }
        }.also { row.addView(it, android.widget.LinearLayout.LayoutParams(0, -2, 1f)) }
        button(tr("元に戻す", "Revert")) {
            // back to the values the panel opened with (and those are saved again)
            onSw.isChecked = opened.hdr
            lightSw.forEach { (w, g) -> w.isChecked = g(opened) }
            changed(opened)
            sliders.forEach { it() }
            status.text = tr("開いた時の値に戻しました", "back to the values on opening")
        }
        button(tr("初期値", "Defaults")) {
            // same defaults as the app's "Reset HDR settings" (HDR on/off is kept)
            cur = cur.copy(hdrWhite = 250, hdrPeak = minOf(1000, maxOf(saved.hdrPanel, 400)), hdrBoost = 100,
                hdrGamma = 220, hdrContrast = 100, hdrSat = 100)
            sliders.forEach { it() }
            dirty = true
            ui.removeCallbacks(autoSave)
            ui.postDelayed(autoSave, 700)
            status.text = tr("初期値に戻しました", "defaults applied")
            pushLive(pkg, cur)
        }
        button(tr("閉じる", "Close")) {
            closePanel()  // saves what was set
        }
        root.addView(row)
        val scroll = android.widget.ScrollView(this).apply { addView(root) }
        val plp = WindowManager.LayoutParams(
            (340 * dp).toInt(), WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT,
        ).apply { gravity = Gravity.CENTER_VERTICAL or Gravity.END; x = (16 * dp).toInt() }
        getSystemService(WindowManager::class.java).addView(scroll, plp)
        panel = scroll
        status.text = if (saved.hdr) tr("スライダーを動かすとゲームに即反映", "changes apply to the game at once")
            else tr("HDR はオフです (スイッチでオン)", "HDR is off (turn on with the switch)")
    }

    private fun foreground(): String? {
        val out = sh.exec("dumpsys activity activities | grep -m1 -E 'topResumedActivity|mResumedActivity'") ?: return null
        return Regex("\\s([A-Za-z0-9._]+)/").find(out)?.groupValues?.get(1)
    }

    /** Battery power draw in watts (positive = consumed). */
    private fun powerW(): Double? {
        val bm = getSystemService(BatteryManager::class.java) ?: return null
        var ua = bm.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
        if (ua == Long.MIN_VALUE || ua == 0L) return null
        if (abs(ua) < 20000) ua *= 1000  // some kernels report mA
        val st = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return null
        val mv = st.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0)
        if (mv <= 0) return null
        val charging = st.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0
        val w = abs(ua) / 1e6 * mv / 1000.0
        return if (charging) -w else w
    }

    private var lastReal = -1L
    private var lastGen = -1L
    private var genShare = 0.0
    private var lastStatic = -1L
    private var stillNow = false
    private var genActive = false
    private var lastLive = System.currentTimeMillis()

    private fun render(s: Map<String, String>?, live: Boolean): CharSequence {
        val b = SpannableStringBuilder()
        fun span(text: String, vararg what: Any) {
            val st = b.length
            b.append(text)
            for (w in what) b.setSpan(w, st, b.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        }
        if (!live || s == null) {
            span("KamiFG ", StyleSpan(Typeface.BOLD))
            span(tr("待機", "idle"), ForegroundColorSpan(0xFF9AA4AE.toInt()))
            if (Hud.power(this)) powerW()?.let { b.append("\n"); span("⚡ %.1f W".format(it), ForegroundColorSpan(0xFFFFD54F.toInt())) }
            return b
        }
        val src = s["src_fps"]?.toDoubleOrNull() ?: 0.0
        val out = s["out_fps"]?.toDoubleOrNull() ?: 0.0
        val state = s["state"]
        val gen = state == "2" && genActive  // only when generated frames really advance
        span("KamiFG ", StyleSpan(Typeface.BOLD))
        val fgState = state == "2"
        when {
            fgState && stillNow -> span(tr("◐ 静止 (省電力)", "◐ still (saving)"), ForegroundColorSpan(0xFF80CBC4.toInt()))
            gen -> span(tr("● 補間中", "● FG on"), ForegroundColorSpan(0xFF3DDC84.toInt()))
            fgState -> span(tr("◌ 生成待ち", "◌ waiting"), ForegroundColorSpan(0xFFFFB74D.toInt()))
            else -> span(tr("○ 素通し", "○ pass"), ForegroundColorSpan(0xFF9AA4AE.toInt()))
        }
        b.append("\n")
        span("%.0f".format(src), RelativeSizeSpan(1.5f), StyleSpan(Typeface.BOLD), ForegroundColorSpan(0xFFB0BEC5.toInt()))
        span(" → ", RelativeSizeSpan(1.2f))
        span("%.0f".format(out), RelativeSizeSpan(1.9f), StyleSpan(Typeface.BOLD), ForegroundColorSpan(0xFF3DDCFF.toInt()))
        span(" fps", RelativeSizeSpan(0.9f))
        if (src > 1 && gen) span("  ×%.1f".format(out / src), ForegroundColorSpan(0xFFFFD54F.toInt()))
        b.append("\n")
        span(tr("元 ", "src ") + "%.0f".format(src) + tr("fps → 補間後 ", "fps → out ") + "%.0f".format(out) + "fps",
            RelativeSizeSpan(0.85f), ForegroundColorSpan(0xFFB0BEC5.toInt()))
        if (Hud.detail(this)) {
            b.append("\n")
            val hz = s["refresh"]?.toDoubleOrNull() ?: 0.0
            span(tr("生成 ", "gen ") + "%.0f%%".format(genShare * 100) + "  " + "%.0f Hz".format(hz),
                RelativeSizeSpan(0.85f))
            val npu = s["npu"]
            val gpu = s["gpu_gen_ms"]
            val line = buildString {
                if (npu == "active") append("NPU ").append(s["npu_ms"]).append("ms  ")
                else if (npu != null && npu != "off") append("NPU ").append(npuName(npu)).append("  ")
                if (gpu != null) append("GPU ").append(gpu).append("ms")
            }
            if (line.isNotBlank()) { b.append("\n"); span(line, RelativeSizeSpan(0.85f), ForegroundColorSpan(0xFFB0BEC5.toInt())) }
        }
        if (Hud.power(this)) powerW()?.let {
            b.append("\n")
            span(if (it >= 0) "⚡ %.1f W".format(it) else tr("⚡ 充電中 %.1f W", "⚡ charging %.1f W").format(-it),
                ForegroundColorSpan(0xFFFFD54F.toInt()))
        }
        return b
    }

    private var gamePkg: String? = null
    private var recording = false

    private fun poll() {
        var lastPkg: String? = null
        var tick = 0
        while (running) {
            if (tick++ % 4 == 0) lastPkg = foreground()
            fun fresh(p: String?) = p?.let { if (it.matches(Regex("[A-Za-z0-9._]+"))) Store.stats(it, sh) else null }
                ?.takeIf { (it["age"]?.toIntOrNull() ?: 99) <= 2 }
            var pkg = lastPkg
            var s = fresh(pkg)
            // a screen recorder, its permission dialog or a floating window can take the
            // "resumed" slot while the game keeps rendering: stay with the game as long as
            // its frame statistics are fresh (only written while it presents frames)
            if (s == null && gamePkg != null && gamePkg != pkg) {
                s = fresh(gamePkg)
                if (s != null) pkg = gamePkg
            }
            if (s != null) gamePkg = pkg
            curPkg = pkg
            val live = s != null
            if (live) {
                val r = s!!["real"]?.toLongOrNull() ?: 0
                val g = s["gen"]?.toLongOrNull() ?: 0
                if (lastReal >= 0 && r + g > lastReal + lastGen) {
                    val share = (g - lastGen).toDouble() / ((r - lastReal) + (g - lastGen)).coerceAtLeast(1)
                    genShare = genShare * 0.5 + share.coerceIn(0.0, 1.0) * 0.5
                }
                genActive = lastGen >= 0 && g > lastGen
                lastReal = r; lastGen = g
                // nothing moves: generation is paused on purpose (static-scene skip)
                val sk = s["static_skips"]?.toLongOrNull() ?: 0
                stillNow = lastStatic >= 0 && sk - lastStatic > 20
                lastStatic = sk
            }
            // screen recording (a virtual display exists): the game's HDR output compensates the
            // recorder's fixed HDR->SDR conversion while it runs
            if (live && tick % 4 == 1) {
                val rec = (sh.exec("dumpsys SurfaceFlinger --display-id | grep -c 'Virtual display'")?.trim()?.toIntOrNull() ?: 0) > 0
                if (rec != recording) {
                    recording = rec
                    sh.exec("setprop debug.kamifg.rec ${if (rec) 1 else 0}")
                }
            } else if (!live && recording) {
                recording = false
                sh.exec("setprop debug.kamifg.rec 0")
            }
            if (live) lastLive = System.currentTimeMillis()
            else if (System.currentTimeMillis() - lastLive > 120000) { ui.post { stopSelf() }; break }  // safety net only
            // shown only while a game is running with KamiFG (fresh stats from the foreground app)
            val text = if (live) render(s, true) else null
            ui.post {
                view?.let { v ->
                    if (text != null) { v.text = text; v.visibility = android.view.View.VISIBLE }
                    else v.visibility = android.view.View.GONE
                }
                if (text == null && panel != null) closePanel()  // the game left
            }
            Thread.sleep(500)
        }
    }

    override fun onDestroy() {
        running = false
        closePanel()
        view?.let { getSystemService(WindowManager::class.java).removeView(it) }
        view = null
        sh.close()
        liveSh.close()
        isRunning = false
        super.onDestroy()
    }

    companion object {
        const val ACTION_STOP = "io.kamifg.app.STOP_OVERLAY"
        const val ACTION_RELOAD = "io.kamifg.app.RELOAD_OVERLAY"
        @Volatile var isRunning = false
        // The HUD is not a resident service: the module's watcher starts it while a game with
        // KamiFG is in front and stops it when the game leaves. This switch only says whether
        // it should appear (a flag file the root watcher can read).
        const val FLAG_OFF = "/data/adb/kamifg/hud_off"  // present = the user switched the HUD off
        fun stop(c: Context) { if (isRunning) c.startService(Intent(c, OverlayService::class.java).setAction(ACTION_STOP)) }
        fun reload(c: Context) { if (isRunning) c.startService(Intent(c, OverlayService::class.java).setAction(ACTION_RELOAD)) }
        fun enabled(c: Context) = c.getSharedPreferences("kfg", MODE_PRIVATE).getBoolean("overlay", true)
        fun setEnabled(c: Context, on: Boolean) {
            c.getSharedPreferences("kfg", MODE_PRIVATE).edit().putBoolean("overlay", on).apply()
            Thread { Root.run(if (on) "rm -f $FLAG_OFF" else "mkdir -p /data/adb/kamifg && touch $FLAG_OFF") }.start()
            if (!on) stop(c)
        }
    }
}

class OverlayTile : TileService() {
    override fun onStartListening() {
        qsTile?.apply { state = if (OverlayService.enabled(this@OverlayTile)) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE; updateTile() }
    }

    override fun onClick() {
        val on = !OverlayService.enabled(this)
        OverlayService.setEnabled(this, on)
        qsTile?.apply { state = if (on) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE; updateTile() }
    }
}

