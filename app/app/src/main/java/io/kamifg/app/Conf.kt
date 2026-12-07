package io.kamifg.app

/**
 * Mirror of native/config.h. Files live in /data/adb/kamifg (root only):
 *   global.conf          defaults + master switch ("enabled")
 *   apps/<package>.conf  per-app settings (file present => app is a target)
 */
data class Conf(
    val enabled: Boolean = true,
    val engine: Engine = Engine.HYBRID,
    val mode: Mode = Mode.TARGET,
    val targetFps: Int = 120,
    val multiplier: Int = 2,
    val maxGen: Int = 5,
    val quality: Quality = Quality.QUALITY,
    val hudProtect: Boolean = true,
    val sceneCut: Boolean = true,
    val passthroughAbove: Boolean = true,
    val minSourceFps: Int = 12,
    val frameRateVote: Boolean = true,
    val displayTiming: Boolean = true,
    val latencyMarginUs: Int = 1500,
    val npuPerf: NpuPerf = NpuPerf.BALANCED,
    val npuAuto: Boolean = true,  // automatic NPU/GPU choice (trust check + confidence gate)
    val stableSelect: Boolean = false,  // choose motion once per real pair (less shimmer)
    val elastic: Boolean = true,  // ease out of source hitches instead of skipping ahead
    val npuModel: Int = 0,
    val forceFifo: Boolean = true,
    val extraImages: Int = 3,
    val stats: Boolean = true,
    val debugLog: Boolean = false,
    val hdr: Boolean = false,  // SDR -> HDR (HLG) output while this app runs
    val hdrPeak: Int = 1000,   // highlight peak (nits)
    val hdrWhite: Int = 250,   // SDR white level (nits)
    val hdrPanel: Int = 1000,  // panel peak luminance (nits), measured by the app
    val hdrTf: String = "hlg", // hlg / pq: picked from the panel's HDR types
    val hdrBoost: Int = 100,   // highlight stretch toward the peak, %
    val hdrGamma: Int = 220,   // SDR decode gamma x100, 0 = sRGB curve
    val hdrContrast: Int = 100,
    val hdrSat: Int = 100,
    val refreshHz: Int = -1,
    val interp: Boolean = true,
    val lightAoS: Int = 60,         // strengths, % (0..200)
    val lightReflS: Int = 55,
    val lightBloomS: Int = 35,
    val lightRaysS: Int = 100,
    val lightBounceS: Int = 70,     // light where it lands and bounced off walls / floors (with shadows)      // frame interpolation (off: HDR / lighting only)
    val light: Boolean = false,      // experimental lighting from NPU depth (master switch)
    val lightAo: Boolean = true,     // contact shadows (ambient occlusion)
    val lightRefl: Boolean = true,   // reflections on smooth ground
    val lightBloom: Boolean = true,  // glow around strong highlights
    val lightRays: Boolean = true,   // god rays  // -1 lock to the FG target, 0 system, N lock the panel to N Hz
) {
    enum class Engine(val key: String) { GPU("gpu"), NPU("npu"), HYBRID("hybrid") }
    enum class Mode(val key: String) { TARGET("target"), MULTIPLIER("multiplier"), AUTO("auto") }
    enum class Quality(val key: String) { PERFORMANCE("performance"), BALANCED("balanced"), QUALITY("quality"), ULTRA("ultra") }
    enum class NpuPerf(val key: String) { EFFICIENT("efficient"), BALANCED("balanced"), BURST("burst") }

    fun serialize(header: String): String = buildString {
        append("# ").append(header).append('\n')
        append("enabled=").append(b(enabled)).append('\n')
        append("engine=").append(engine.key).append('\n')
        append("mode=").append(mode.key).append('\n')
        append("target_fps=").append(targetFps).append('\n')
        append("multiplier=").append(multiplier).append('\n')
        append("max_gen=").append(maxGen).append('\n')
        append("quality=").append(quality.key).append('\n')
        append("hud_protect=").append(b(hudProtect)).append('\n')
        append("scene_cut=").append(b(sceneCut)).append('\n')
        append("passthrough_above=").append(b(passthroughAbove)).append('\n')
        append("min_source_fps=").append(minSourceFps).append('\n')
        append("frame_rate_vote=").append(b(frameRateVote)).append('\n')
        append("display_timing=").append(b(displayTiming)).append('\n')
        append("latency_margin_us=").append(latencyMarginUs).append('\n')
        append("npu_perf=").append(npuPerf.key).append('\n')
        append("npu_auto=").append(b(npuAuto)).append('\n')
        append("stable_select=").append(b(stableSelect)).append('\n')
        append("elastic=").append(b(elastic)).append('\n')
        append("npu_model=").append(npuModel).append('\n')
        append("force_fifo=").append(b(forceFifo)).append('\n')
        append("extra_images=").append(extraImages).append('\n')
        append("stats=").append(b(stats)).append('\n')
        append("debug_log=").append(b(debugLog)).append('\n')
        append("refresh_hz=").append(refreshHz).append('\n')
        append("hdr=").append(b(hdr)).append('\n')
        append("hdr_peak=").append(hdrPeak).append('\n')
        append("hdr_white=").append(hdrWhite).append('\n')
        append("hdr_panel=").append(hdrPanel).append('\n')
        append("hdr_tf=").append(hdrTf).append('\n')
        append("hdr_boost=").append(hdrBoost).append('\n')
        append("hdr_gamma=").append(if (hdrGamma <= 0) "srgb" else hdrGamma.toString()).append('\n')
        append("hdr_contrast=").append(hdrContrast).append('\n')
        append("hdr_sat=").append(hdrSat).append('\n')
        append("interp=").append(b(interp)).append('\n')
        append("light_ao=").append(lightAoS).append('\n')
        append("light_refl=").append(lightReflS).append('\n')
        append("light_bloom=").append(lightBloomS).append('\n')
        append("light_rays=").append(lightRaysS).append('\n')
        append("light_bounce=").append(lightBounceS).append('\n')
        append("light=").append(b(light)).append('\n')
        append("light_ao_on=").append(b(lightAo)).append('\n')
        append("light_refl_on=").append(b(lightRefl)).append('\n')
        append("light_bloom_on=").append(b(lightBloom)).append('\n')
        append("light_rays_on=").append(b(lightRays)).append('\n')
    }

    companion object {
        private fun b(v: Boolean) = if (v) "1" else "0"

        fun parse(text: String, base: Conf = Conf()): Conf {
            var c = base
            for (raw in text.lineSequence()) {
                val line = raw.substringBefore('#').trim()
                val eq = line.indexOf('=')
                if (eq <= 0) continue
                val k = line.substring(0, eq).trim()
                val v = line.substring(eq + 1).trim()
                val bool = v == "1" || v.equals("true", true) || v.equals("on", true)
                val n = v.toIntOrNull()
                c = when (k) {
                    "enabled" -> c.copy(enabled = bool)
                    "engine" -> c.copy(engine = Engine.entries.firstOrNull { it.key == v } ?: c.engine)
                    "mode" -> c.copy(mode = Mode.entries.firstOrNull { it.key == v } ?: c.mode)
                    "target_fps" -> c.copy(targetFps = (n ?: c.targetFps).coerceIn(30, 240))
                    "multiplier" -> c.copy(multiplier = (n ?: c.multiplier).coerceIn(2, 8))
                    "max_gen" -> c.copy(maxGen = (n ?: c.maxGen).coerceIn(1, 7))
                    "quality" -> c.copy(quality = Quality.entries.firstOrNull { it.key == v } ?: c.quality)
                    "hud_protect" -> c.copy(hudProtect = bool)
                    "scene_cut" -> c.copy(sceneCut = bool)
                    "hdr" -> c.copy(hdr = bool)
                    "hdr_peak" -> c.copy(hdrPeak = (n ?: c.hdrPeak).coerceIn(100, 10000))
                    "hdr_white" -> c.copy(hdrWhite = (n ?: c.hdrWhite).coerceIn(50, 2000))
                    "hdr_panel" -> c.copy(hdrPanel = (n ?: c.hdrPanel).coerceIn(100, 10000))
                    "hdr_tf" -> c.copy(hdrTf = if (v == "pq") "pq" else "hlg")
                    "hdr_boost" -> c.copy(hdrBoost = (n ?: c.hdrBoost).coerceIn(0, 100))
                    "hdr_gamma" -> c.copy(hdrGamma = if (v == "srgb") 0 else (n ?: c.hdrGamma).coerceIn(150, 300))
                    "hdr_contrast" -> c.copy(hdrContrast = (n ?: c.hdrContrast).coerceIn(50, 150))
                    "hdr_sat" -> c.copy(hdrSat = (n ?: c.hdrSat).coerceIn(50, 150))
                    "passthrough_above" -> c.copy(passthroughAbove = bool)
                    "min_source_fps" -> c.copy(minSourceFps = (n ?: c.minSourceFps).coerceIn(0, 120))
                    "frame_rate_vote" -> c.copy(frameRateVote = bool)
                    "display_timing" -> c.copy(displayTiming = bool)
                    "latency_margin_us" -> c.copy(latencyMarginUs = (n ?: c.latencyMarginUs).coerceIn(0, 20000))
                    "npu_perf" -> c.copy(npuPerf = NpuPerf.entries.firstOrNull { it.key == v } ?: c.npuPerf)
                    "npu_auto" -> c.copy(npuAuto = bool)
                    "stable_select" -> c.copy(stableSelect = bool)
                    "elastic" -> c.copy(elastic = bool)
                    "npu_model" -> c.copy(npuModel = (n ?: c.npuModel).coerceIn(0, 3))
                    "force_fifo" -> c.copy(forceFifo = bool)
                    "extra_images" -> c.copy(extraImages = (n ?: c.extraImages).coerceIn(2, 4))
                    "stats" -> c.copy(stats = bool)
                    "debug_log" -> c.copy(debugLog = bool)
                    "interp" -> c.copy(interp = bool)
                    "light_ao" -> c.copy(lightAoS = (n ?: c.lightAoS).coerceIn(0, 200))
                    "light_refl" -> c.copy(lightReflS = (n ?: c.lightReflS).coerceIn(0, 200))
                    "light_bloom" -> c.copy(lightBloomS = (n ?: c.lightBloomS).coerceIn(0, 200))
                    "light_rays" -> c.copy(lightRaysS = (n ?: c.lightRaysS).coerceIn(0, 200))
                    "light_bounce" -> c.copy(lightBounceS = (n ?: c.lightBounceS).coerceIn(0, 200))
                    "light" -> c.copy(light = bool)
                    "light_ao_on" -> c.copy(lightAo = bool)
                    "light_refl_on" -> c.copy(lightRefl = bool)
                    "light_bloom_on" -> c.copy(lightBloom = bool)
                    "light_rays_on" -> c.copy(lightRays = bool)
                    "refresh_hz" -> c.copy(refreshHz = (n ?: c.refreshHz).coerceIn(-1, 240))
                    else -> c
                }
            }
            return c
        }
    }
}

/** One-tap presets. */
data class Preset(val id: String, val ja: String, val en: String, val apply: (Conf, Int) -> Conf)

val PRESETS = listOf(
    Preset("god", "神 (最高クオリティ・画面最大Hz)", "God (best quality, max Hz)") { c, maxHz ->
        c.copy(mode = Conf.Mode.TARGET, targetFps = maxHz, engine = Conf.Engine.HYBRID, quality = Conf.Quality.ULTRA,
            npuPerf = Conf.NpuPerf.BALANCED, hudProtect = true, sceneCut = true, maxGen = 5)
    },
    Preset("smooth120", "なめらか 120", "Smooth 120") { c, _ ->
        c.copy(mode = Conf.Mode.TARGET, targetFps = 120, engine = Conf.Engine.HYBRID, quality = Conf.Quality.QUALITY)
    },
    Preset("balanced90", "バランス 90", "Balanced 90") { c, _ ->
        c.copy(mode = Conf.Mode.TARGET, targetFps = 90, engine = Conf.Engine.HYBRID, quality = Conf.Quality.BALANCED,
            npuPerf = Conf.NpuPerf.EFFICIENT)
    },
    Preset("battery60", "省電力 60", "Battery 60") { c, _ ->
        c.copy(mode = Conf.Mode.TARGET, targetFps = 60, engine = Conf.Engine.GPU, quality = Conf.Quality.PERFORMANCE)
    },
    Preset("x2", "倍率 ×2", "Multiplier ×2") { c, _ ->
        c.copy(mode = Conf.Mode.MULTIPLIER, multiplier = 2, engine = Conf.Engine.HYBRID)
    },
    Preset("auto", "自動 (画面Hzに合わせる)", "Auto (match display)") { c, _ ->
        c.copy(mode = Conf.Mode.AUTO, engine = Conf.Engine.HYBRID, quality = Conf.Quality.QUALITY)
    },
)

object Store {
    const val DIR = "/data/adb/kamifg"
    const val APPS = "$DIR/apps"

    fun global(): Conf = Root.out("cat $DIR/global.conf 2>/dev/null")?.let { Conf.parse(it) } ?: Conf()

    fun saveGlobal(c: Conf) = Root.run("mkdir -p $APPS && chmod 0755 $DIR $APPS").ok &&
        Root.writeFile("$DIR/global.conf", c.serialize("KamiFG global defaults"))

    /** package -> conf for every configured app (merged over global). */
    fun apps(global: Conf): Map<String, Conf> {
        val out = Root.out("for f in $APPS/*.conf; do [ -f \"\$f\" ] || continue; echo \"@@\$f\"; cat \"\$f\"; done") ?: return emptyMap()
        val res = LinkedHashMap<String, Conf>()
        var pkg: String? = null
        val sb = StringBuilder()
        fun flush() { pkg?.let { res[it] = Conf.parse(sb.toString(), global.copy(enabled = true)) }; sb.clear() }
        for (line in out.lineSequence()) {
            if (line.startsWith("@@")) {
                flush()
                pkg = line.removePrefix("@@").substringAfterLast('/').removeSuffix(".conf")
            } else sb.append(line).append('\n')
        }
        flush()
        return res
    }

    fun saveApp(pkg: String, c: Conf): Boolean {
        require(pkg.matches(Regex("[A-Za-z0-9._]+")))
        return Root.run("mkdir -p $APPS && chmod 0755 $DIR $APPS").ok &&
            Root.writeFile("$APPS/$pkg.conf", c.serialize("KamiFG settings for $pkg"))
    }

    fun deleteApp(pkg: String): Boolean {
        require(pkg.matches(Regex("[A-Za-z0-9._]+")))
        return Root.run("rm -f $APPS/$pkg.conf").ok
    }

    /** Live stats written by the hook inside the game: key=value lines. */
    fun stats(pkg: String, sh: RootShell? = null): Map<String, String>? {
        require(pkg.matches(Regex("[A-Za-z0-9._]+")))
        // through init's mount namespace: a root shell started by an app inherits the app's
        // namespace, where other apps' /data/data directories are hidden (app data isolation)
        val cmd = "f=/proc/1/root/data/data/$pkg/cache/kamifg_stats; [ -f \$f ] || f=/data/data/$pkg/cache/kamifg_stats; " +
            "[ -f \$f ] && echo age=\$((\$(date +%s) - \$(stat -c %Y \$f))) && cat \$f"
        val t = (sh?.exec(cmd) ?: Root.out(cmd)) ?: return null
        if (t.isBlank()) return null
        return t.lineSequence().mapNotNull { l -> l.indexOf('=').takeIf { it > 0 }?.let { l.substring(0, it) to l.substring(it + 1) } }.toMap()
    }
}
