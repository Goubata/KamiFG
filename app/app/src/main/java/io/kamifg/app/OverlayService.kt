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
        tv.setOnTouchListener { v, e ->
            when (e.action) {
                MotionEvent.ACTION_DOWN -> { dx = lp.x - e.rawX; dy = lp.y - e.rawY }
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

    private fun poll() {
        var lastPkg: String? = null
        var tick = 0
        while (running) {
            if (tick++ % 4 == 0) lastPkg = foreground()
            val pkg = lastPkg
            val s = pkg?.let { if (it.matches(Regex("[A-Za-z0-9._]+"))) Store.stats(it, sh) else null }
            val live = s != null && (s["age"]?.toIntOrNull() ?: 99) <= 2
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
            if (live) lastLive = System.currentTimeMillis()
            else if (System.currentTimeMillis() - lastLive > 120000) { ui.post { stopSelf() }; break }  // safety net only
            // shown only while a game is running with KamiFG (fresh stats from the foreground app)
            val text = if (live) render(s, true) else null
            ui.post {
                view?.let { v ->
                    if (text != null) { v.text = text; v.visibility = android.view.View.VISIBLE }
                    else v.visibility = android.view.View.GONE
                }
            }
            Thread.sleep(500)
        }
    }

    override fun onDestroy() {
        running = false
        view?.let { getSystemService(WindowManager::class.java).removeView(it) }
        view = null
        sh.close()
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

