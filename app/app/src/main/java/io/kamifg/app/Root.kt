package io.kamifg.app

import java.io.BufferedReader
import java.io.OutputStreamWriter
import java.util.UUID
import java.util.concurrent.TimeUnit

/** Root shell helpers (KernelSU / Magisk / APatch `su`). */
object Root {
    data class Result(val ok: Boolean, val out: String)

    fun run(cmd: String, timeoutSec: Long = 20): Result = try {
        val p = ProcessBuilder("su", "-c", cmd).redirectErrorStream(true).start()
        val text = p.inputStream.bufferedReader().readText()
        if (!p.waitFor(timeoutSec, TimeUnit.SECONDS)) {
            p.destroy(); Result(false, "timeout")
        } else Result(p.exitValue() == 0, text.trim())
    } catch (e: Exception) {
        Result(false, e.message ?: "su failed")
    }

    fun out(cmd: String): String? = run(cmd).let { if (it.ok) it.out else null }

    fun available(): Boolean = out("id")?.contains("uid=0") == true

    /** Writes [text] to [path] atomically as root (0644, root:root). */
    fun writeFile(path: String, text: String): Boolean = try {
        val tmp = "$path.tmp"
        val p = ProcessBuilder("su", "-c", "cat > ${q(tmp)} && chmod 0644 ${q(tmp)} && mv -f ${q(tmp)} ${q(path)}")
            .redirectErrorStream(true).start()
        p.outputStream.use { it.write(text.toByteArray()) }
        p.inputStream.bufferedReader().readText()
        p.waitFor(15, TimeUnit.SECONDS) && p.exitValue() == 0
    } catch (e: Exception) {
        false
    }

    /** Shell-quote a value for single-quoted use. */
    fun q(s: String) = "'" + s.replace("'", "'\\''") + "'"
}

/** One long-lived root shell for frequent polling (overlay), avoiding a su spawn per read. */
class RootShell : AutoCloseable {
    private var proc: Process? = null
    private var writer: OutputStreamWriter? = null
    private var reader: BufferedReader? = null

    @Synchronized
    fun exec(cmd: String): String? {
        try {
            if (proc?.isAlive != true) {
                val p = ProcessBuilder("su").redirectErrorStream(true).start()
                proc = p
                writer = OutputStreamWriter(p.outputStream)
                reader = p.inputStream.bufferedReader()
            }
            val marker = "__KFG_" + UUID.randomUUID().toString().replace("-", "") + "__"
            writer!!.write("$cmd\necho $marker\n")
            writer!!.flush()
            val sb = StringBuilder()
            while (true) {
                val line = reader!!.readLine() ?: return null
                if (line == marker) break
                sb.append(line).append('\n')
            }
            return sb.toString()
        } catch (e: Exception) {
            close()
            return null
        }
    }

    @Synchronized
    override fun close() {
        try { writer?.close() } catch (_: Exception) {}
        proc?.destroy()
        proc = null
    }
}
