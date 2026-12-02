package io.kamifg.app

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** Checks GitHub releases and installs a newer module zip + app APK (root). */
object Updater {
    private const val API = "https://api.github.com/repos/Goubata/KamiFG/releases/latest"

    data class Release(val version: String, val notes: String, val zipUrl: String?, val apkUrl: String?)

    private fun parse(v: String): List<Int> = v.trimStart('v', 'V').split('.', '-').mapNotNull { it.toIntOrNull() }

    fun newer(a: String, b: String): Boolean {
        val x = parse(a); val y = parse(b)
        for (i in 0 until maxOf(x.size, y.size)) {
            val p = x.getOrElse(i) { 0 }; val q = y.getOrElse(i) { 0 }
            if (p != q) return p > q
        }
        return false
    }

    fun current(c: Context): String = c.packageManager.getPackageInfo(c.packageName, 0).versionName ?: "0"

    /** Latest release if it is newer than this app, else null. Network errors -> null. */
    fun check(c: Context): Release? = try {
        val conn = URL(API).openConnection() as HttpURLConnection
        conn.connectTimeout = 8000
        conn.readTimeout = 8000
        conn.setRequestProperty("Accept", "application/vnd.github+json")
        conn.setRequestProperty("User-Agent", "KamiFG-app")
        val body = conn.inputStream.bufferedReader().readText()
        conn.disconnect()
        val j = JSONObject(body)
        val tag = j.getString("tag_name")
        var full: String? = null
        var lite: String? = null
        var apk: String? = null
        val assets = j.getJSONArray("assets")
        for (i in 0 until assets.length()) {
            val a = assets.getJSONObject(i)
            val name = a.getString("name")
            val url = a.getString("browser_download_url")
            if (name.endsWith("-lite.zip")) lite = url
            else if (name.endsWith(".zip")) full = url
            if (name.endsWith(".apk")) apk = url
        }
        // stay on the variant that is installed (the lite module has no bundled QNN runtime)
        val installedLite = !Root.run("[ -d /data/adb/modules/kamifg/qnn ]").ok
        val zip = if (installedLite) lite ?: full else full ?: lite
        if (newer(tag, current(c))) Release(tag, j.optString("body", ""), zip, apk) else null
    } catch (e: Exception) {
        null
    }

    private fun download(url: String, dst: File, progress: (Int) -> Unit) {
        var u = url
        repeat(5) {  // follow GitHub's redirects to the CDN
            val conn = URL(u).openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = false
            conn.setRequestProperty("User-Agent", "KamiFG-app")
            conn.connectTimeout = 15000
            conn.readTimeout = 30000
            val code = conn.responseCode
            if (code in 300..399) {
                u = conn.getHeaderField("Location") ?: throw Exception("redirect without location")
                conn.disconnect()
                return@repeat
            }
            if (code != 200) throw Exception("HTTP $code")
            val total = conn.contentLengthLong
            conn.inputStream.use { inp ->
                dst.outputStream().use { out ->
                    val buf = ByteArray(1 shl 16)
                    var done = 0L
                    while (true) {
                        val n = inp.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        if (total > 0) progress((done * 100 / total).toInt())
                    }
                }
            }
            return
        }
        throw Exception("too many redirects")
    }

    /** Downloads and installs; returns a human-readable result. */
    fun install(c: Context, r: Release, progress: (String) -> Unit): Boolean {
        return try {
            val dir = File(c.cacheDir, "update").apply { mkdirs() }
            var ok = true
            r.zipUrl?.let { url ->
                val zip = File(dir, "KamiFG.zip")
                download(url, zip) { progress(tr("モジュールをダウンロード中 $it%", "Downloading module $it%")) }
                progress(tr("モジュールをインストール中…", "Installing module…"))
                val p = Root.q(zip.absolutePath)
                ok = Root.run("cp $p /data/local/tmp/kamifg_update.zip && chmod 644 /data/local/tmp/kamifg_update.zip && " +
                    "( ksud module install /data/local/tmp/kamifg_update.zip || magisk --install-module /data/local/tmp/kamifg_update.zip || " +
                    "apd module install /data/local/tmp/kamifg_update.zip ); r=\$?; rm -f /data/local/tmp/kamifg_update.zip; exit \$r", 180).ok
            }
            r.apkUrl?.let { url ->
                val apk = File(dir, "KamiFG.apk")
                download(url, apk) { progress(tr("アプリをダウンロード中 $it%", "Downloading app $it%")) }
                progress(tr("アプリを更新中… (自動で再起動します)", "Updating app… (it will restart)"))
                // installing over ourselves kills this process: do it last, from a detached shell
                Root.run("cp ${Root.q(apk.absolutePath)} /data/local/tmp/kamifg_update.apk && chmod 644 /data/local/tmp/kamifg_update.apk && " +
                    "(sleep 1; pm install -r -d /data/local/tmp/kamifg_update.apk; rm -f /data/local/tmp/kamifg_update.apk; " +
                    "am start -n io.kamifg.app/.MainActivity) >/dev/null 2>&1 &")
            }
            ok
        } catch (e: Exception) {
            progress(tr("更新に失敗しました: ", "Update failed: ") + (e.message ?: ""))
            false
        }
    }
}
