package io.kamifg.app

import android.app.Activity
import android.graphics.Color
import android.os.Bundle
import android.util.Log
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import java.io.File
import kotlin.concurrent.thread

object SelfTest {
    init { System.loadLibrary("kamifg_selftest") }

    @JvmStatic external fun nativeRun(
        surface: android.view.Surface, srcFps: Int, target: Int, seconds: Int,
        engine: Int, quality: Int, mode: Int, speed: Float, dataDir: String,
    ): String

    @JvmStatic external fun nativeRunGl(
        surface: android.view.Surface, srcFps: Int, target: Int, seconds: Int,
        engine: Int, quality: Int, mode: Int, speed: Float, dataDir: String,
    ): String
}

/**
 * Runs the real hooks + engine against a GPU-rendered fake game on this display.
 * am start -n io.kamifg.app/.SelfTestActivity --ei src 30 --ei target 90 --ei secs 10 \
 *   --ei engine 2 --ei quality 2 --ei mode 0 --ef speed 1.0
 */
class SelfTestActivity : Activity(), SurfaceHolder.Callback {
    private lateinit var text: TextView
    @Volatile private var started = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_FULLSCREEN or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
        val root = FrameLayout(this)
        val sv = SurfaceView(this)
        sv.holder.addCallback(this)
        text = TextView(this).apply { setTextColor(Color.WHITE); setBackgroundColor(0xAA000000.toInt()); textSize = 12f; visibility = View.GONE }
        root.addView(sv)
        root.addView(text)
        setContentView(root)
    }

    override fun surfaceCreated(h: SurfaceHolder) {}
    override fun surfaceDestroyed(h: SurfaceHolder) {}

    override fun surfaceChanged(h: SurfaceHolder, format: Int, w: Int, hh: Int) {
        if (started) return
        started = true
        val i = intent
        val src = i.getIntExtra("src", 30)
        val target = i.getIntExtra("target", 90)
        val secs = i.getIntExtra("secs", 10)
        val engine = i.getIntExtra("engine", 2)
        val quality = i.getIntExtra("quality", 2)
        val mode = i.getIntExtra("mode", 0)
        val speed = i.getFloatExtra("speed", 1.0f)
        // watchdog: never leave a frozen surface on screen
        thread(name = "kfg-selftest-watchdog", isDaemon = true) {
            Thread.sleep((secs + 15) * 1000L)
            Log.e("kamifg", "SELFTEST-TIMEOUT: native test did not return, killing the process")
            android.os.Process.killProcess(android.os.Process.myPid())
        }
        thread(name = "kfg-selftest") {
            val r = try {
                if (i.getBooleanExtra("gl", false))
                    SelfTest.nativeRunGl(h.surface, src, target, secs, engine, quality, mode, speed, dataDir.absolutePath)
                else
                    SelfTest.nativeRun(h.surface, src, target, secs, engine, quality, mode, speed, dataDir.absolutePath)
            } catch (t: Throwable) {
                "ERROR " + Log.getStackTraceString(t)
            }
            File(filesDir, "selftest.txt").writeText(r)
            Log.i("kamifg", "SELFTEST-DONE")
            runOnUiThread {
                text.text = r
                text.visibility = View.VISIBLE
                if (i.getBooleanExtra("finish", true)) text.postDelayed({ finish() }, 1500)
            }
        }
    }
}
