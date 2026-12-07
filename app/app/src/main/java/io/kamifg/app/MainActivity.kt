package io.kamifg.app

import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        I18n.update(this)
        ensurePermissions(this)
        setContent {
            val dark = isSystemInDarkTheme()
            val ctx = LocalContext.current
            val scheme = if (dark) dynamicDarkColorScheme(ctx) else dynamicLightColorScheme(ctx)
            MaterialTheme(colorScheme = scheme) { App() }
        }
    }
}

data class AppEntry(val pkg: String, val label: String, val game: Boolean, val system: Boolean, val icon: ImageBitmap?)

private fun loadApps(pm: PackageManager): List<AppEntry> {
    val launch = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
    val pkgs = pm.queryIntentActivities(launch, 0).map { it.activityInfo.packageName }.toSet()
    return pkgs.mapNotNull { p ->
        try {
            val ai = pm.getApplicationInfo(p, 0)
            if (p == "io.kamifg.app") return@mapNotNull null
            val game = ai.category == ApplicationInfo.CATEGORY_GAME || (ai.flags and ApplicationInfo.FLAG_IS_GAME) != 0
            val sys = (ai.flags and ApplicationInfo.FLAG_SYSTEM) != 0 && (ai.flags and ApplicationInfo.FLAG_UPDATED_SYSTEM_APP) == 0
            val d = pm.getApplicationIcon(ai)
            val bmp = Bitmap.createBitmap(96, 96, Bitmap.Config.ARGB_8888)
            d.setBounds(0, 0, 96, 96)
            d.draw(Canvas(bmp))
            AppEntry(p, pm.getApplicationLabel(ai).toString(), game, sys, bmp.asImageBitmap())
        } catch (_: Exception) {
            null
        }
    }.sortedWith(compareBy({ !it.game }, { it.label.lowercase() }))
}

enum class Tab { APPS, GLOBAL, MONITOR, STATUS }

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun App() {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var tab by remember { mutableStateOf(Tab.APPS) }
    var root by remember { mutableStateOf<Boolean?>(null) }
    var apps by remember { mutableStateOf<List<AppEntry>>(emptyList()) }
    var global by remember { mutableStateOf(Conf()) }
    var configured by remember { mutableStateOf<Map<String, Conf>>(emptyMap()) }
    var editing by remember { mutableStateOf<AppEntry?>(null) }
    val snack = remember { SnackbarHostState() }

    suspend fun reload() {
        withContext(Dispatchers.IO) {
            val r = Root.available()
            val g = if (r) Store.global() else Conf()
            val c = if (r) Store.apps(g) else emptyMap()
            val a = loadApps(ctx.packageManager)
            withContext(Dispatchers.Main) {
                root = r; global = g; configured = c; apps = a
            }
        }
    }
    LaunchedEffect(Unit) { reload() }

    // update check on every app start
    var update by remember { mutableStateOf<Updater.Release?>(null) }
    var updMsg by remember { mutableStateOf<String?>(null) }
    var updBusy by remember { mutableStateOf(false) }
    LaunchedEffect(Unit) { update = withContext(Dispatchers.IO) { Updater.check(ctx) } }
    update?.let { r ->
        AlertDialog(
            onDismissRequest = { if (!updBusy) update = null },
            title = { Text(tr("新しいバージョン ${r.version}", "New version ${r.version}")) },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    Text(tr("現在: ${Updater.current(ctx)}", "Installed: ${Updater.current(ctx)}"), style = MaterialTheme.typography.bodySmall)
                    Spacer(Modifier.height(8.dp))
                    Text(r.notes.take(2000), style = MaterialTheme.typography.bodySmall)
                    updMsg?.let { Spacer(Modifier.height(8.dp)); Text(it, color = MaterialTheme.colorScheme.primary) }
                }
            },
            confirmButton = {
                TextButton(enabled = !updBusy, onClick = {
                    updBusy = true
                    scope.launch {
                        val ok = withContext(Dispatchers.IO) { Updater.install(ctx, r) { m -> scope.launch { updMsg = m } } }
                        updBusy = false
                        updMsg = if (ok) tr("インストールしました。再起動すると反映されます。", "Installed. Reboot to apply.") else updMsg
                    }
                }) { Text(tr("更新する", "Update")) }
            },
            dismissButton = { TextButton(enabled = !updBusy, onClick = { update = null }) { Text(tr("あとで", "Later")) } },
        )
    }

    val e = editing
    if (e != null) {
        BackHandler { editing = null }
        AppEditor(e, configured[e.pkg], global, onClose = { editing = null }, onSaved = { msg ->
            scope.launch { reload(); snack.showSnackbar(msg) }
        })
        return
    }

    Scaffold(
        topBar = {
            TopAppBar(title = {
                Column {
                    Text("KamiFG", fontWeight = FontWeight.Bold)
                    Text(tr("GPU+NPU 協調フレーム生成", "GPU+NPU cooperative frame generation"),
                        style = MaterialTheme.typography.labelSmall)
                }
            })
        },
        snackbarHost = { SnackbarHost(snack) },
        bottomBar = {
            NavigationBar {
                NavigationBarItem(tab == Tab.APPS, { tab = Tab.APPS }, icon = { Text("▦") }, label = { Text(tr("アプリ", "Apps")) })
                NavigationBarItem(tab == Tab.GLOBAL, { tab = Tab.GLOBAL }, icon = { Text("⚙") }, label = { Text(tr("全体設定", "Global")) })
                NavigationBarItem(tab == Tab.MONITOR, { tab = Tab.MONITOR }, icon = { Text("◔") }, label = { Text(tr("モニター", "Monitor")) })
                NavigationBarItem(tab == Tab.STATUS, { tab = Tab.STATUS }, icon = { Text("ⓘ") }, label = { Text(tr("状態", "Status")) })
            }
        },
    ) { pad ->
        Box(Modifier.padding(pad).fillMaxSize()) {
            if (root == false) {
                Card(Modifier.padding(16.dp).fillMaxWidth()) {
                    Text(tr("root 権限がありません。KernelSU / Magisk でこのアプリに root を許可してください。",
                        "Root access is required. Grant root to this app in KernelSU / Magisk."), Modifier.padding(16.dp))
                }
            } else when (tab) {
                Tab.APPS -> AppsTab(apps, configured) { editing = it }
                Tab.GLOBAL -> GlobalTab(global) { g ->
                    scope.launch {
                        val ok = withContext(Dispatchers.IO) { Store.saveGlobal(g) }
                        reload()
                        snack.showSnackbar(if (ok) tr("保存しました", "Saved") else tr("保存に失敗しました", "Save failed"))
                    }
                }
                Tab.MONITOR -> MonitorTab(apps, configured)
                Tab.STATUS -> StatusTab(configured)
            }
        }
    }
}

// ------------------------------------------------------------------ apps
@Composable
fun AppsTab(apps: List<AppEntry>, configured: Map<String, Conf>, onPick: (AppEntry) -> Unit) {
    var query by remember { mutableStateOf("") }
    var showAll by remember { mutableStateOf(false) }
    val list = apps.filter { a ->
        (showAll || a.game || !a.system || configured.containsKey(a.pkg)) &&
            (query.isBlank() || a.label.contains(query, true) || a.pkg.contains(query, true))
    }.sortedWith(compareBy({ !configured.containsKey(it.pkg) }, { !it.game }, { it.label.lowercase() }))
    Column(Modifier.fillMaxSize()) {
        Box(Modifier.padding(horizontal = 16.dp)) { PermissionCard() }
        OutlinedTextField(query, { query = it }, Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
            singleLine = true, placeholder = { Text(tr("アプリを検索", "Search apps")) })
        Row(Modifier.padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
            FilterChip(showAll, { showAll = !showAll }, label = { Text(tr("システムアプリも表示", "Show system apps")) })
            Spacer(Modifier.width(8.dp))
            Text(tr("設定済み ${configured.size} 件", "${configured.size} configured"), style = MaterialTheme.typography.labelMedium)
        }
        if (apps.isEmpty()) {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
        } else LazyColumn(Modifier.fillMaxSize()) {
            items(list, key = { it.pkg }) { a ->
                val c = configured[a.pkg]
                ListItem(
                    modifier = Modifier.clickable { onPick(a) },
                    leadingContent = { a.icon?.let { Image(it, null, Modifier.size(44.dp)) } },
                    headlineContent = { Text(a.label, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                    supportingContent = {
                        Text(if (c != null) summary(c) else a.pkg, maxLines = 1, overflow = TextOverflow.Ellipsis,
                            color = if (c?.enabled == true) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
                    },
                    trailingContent = { if (a.game) AssistChip({}, label = { Text(tr("ゲーム", "Game")) }) },
                )
            }
        }
    }
}

fun summary(c: Conf): String {
    if (!c.enabled) return tr("オフ", "Off")
    val mode = when (c.mode) {
        Conf.Mode.TARGET -> tr("${c.targetFps}fpsへ", "→${c.targetFps}fps")
        Conf.Mode.MULTIPLIER -> "×${c.multiplier}"
        Conf.Mode.AUTO -> tr("画面Hzに自動", "auto Hz")
    }
    return "ON · $mode · ${engineName(c.engine)} · ${qualityName(c.quality)}"
}

fun engineName(e: Conf.Engine) = when (e) {
    Conf.Engine.HYBRID -> tr("GPU+NPU", "GPU+NPU")
    Conf.Engine.GPU -> "GPU"
    Conf.Engine.NPU -> "NPU"
}

fun qualityName(q: Conf.Quality) = when (q) {
    Conf.Quality.PERFORMANCE -> tr("軽量", "Performance")
    Conf.Quality.BALANCED -> tr("バランス", "Balanced")
    Conf.Quality.QUALITY -> tr("高クオリティ", "Quality")
    Conf.Quality.ULTRA -> tr("最高クオリティ", "Ultra")
}

// ------------------------------------------------------------------ editor
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppEditor(app: AppEntry, existing: Conf?, global: Conf, onClose: () -> Unit, onSaved: (String) -> Unit) {
    val scope = rememberCoroutineScope()
    var c by remember { mutableStateOf(existing ?: global.copy(enabled = true)) }
    var forceStop by remember { mutableStateOf(true) }
    var busy by remember { mutableStateOf(false) }
    Scaffold(topBar = {
        TopAppBar(
            title = { Text(app.label, maxLines = 1, overflow = TextOverflow.Ellipsis) },
            navigationIcon = { TextButton(onClick = onClose) { Text("←") } },
        )
    }) { pad ->
        Column(Modifier.padding(pad).verticalScroll(rememberScrollState()).padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                app.icon?.let { Image(it, null, Modifier.size(48.dp)) }
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(app.label, style = MaterialTheme.typography.titleMedium)
                    Text(app.pkg, style = MaterialTheme.typography.bodySmall)
                }
            }
            Spacer(Modifier.height(8.dp))
            SwitchRow(tr("フレーム生成を有効にする", "Enable frame generation"), c.enabled) { c = c.copy(enabled = it) }
            ConfEditor(c) { c = it }
            Spacer(Modifier.height(8.dp))
            SwitchRow(tr("保存時にアプリを強制停止 (すぐ反映)", "Force-stop the app on save (applies now)"), forceStop) { forceStop = it }
            Spacer(Modifier.height(8.dp))
            Row {
                Button(enabled = !busy, onClick = {
                    busy = true
                    scope.launch {
                        val ok = withContext(Dispatchers.IO) {
                            Store.saveApp(app.pkg, c).also { if (it && forceStop) Root.run("am force-stop ${app.pkg}") }
                        }
                        busy = false
                        onSaved(if (ok) tr("保存しました。次回起動から反映されます", "Saved. Applies on next launch") else tr("保存に失敗しました", "Save failed"))
                        if (ok) onClose()
                    }
                }) { Text(tr("保存", "Save")) }
                Spacer(Modifier.width(8.dp))
                if (existing != null) OutlinedButton(enabled = !busy, onClick = {
                    scope.launch {
                        val ok = withContext(Dispatchers.IO) { Store.deleteApp(app.pkg) }
                        onSaved(if (ok) tr("設定を削除しました", "Config deleted") else tr("削除に失敗しました", "Delete failed"))
                        if (ok) onClose()
                    }
                }) { Text(tr("設定を削除", "Delete config")) }
            }
            Spacer(Modifier.height(32.dp))
        }
    }
}

@Composable
fun SwitchRow(title: String, value: Boolean, sub: String? = null, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth().clickable { onChange(!value) }.padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title)
            if (sub != null) Text(sub, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(value, onChange)
    }
}

@Composable
fun Section(title: String, sub: String? = null) {
    Spacer(Modifier.height(14.dp))
    Text(title, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
    if (sub != null) Text(sub, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    Spacer(Modifier.height(6.dp))
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun <T> ChoiceRow(options: List<T>, selected: T, label: (T) -> String, onPick: (T) -> Unit) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        options.forEach { o -> FilterChip(o == selected, { onPick(o) }, label = { Text(label(o)) }) }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ConfEditor(c: Conf, onChange: (Conf) -> Unit) {
    val ctx = LocalContext.current
    val rates = remember { RefreshRates.read(ctx) }
    val maxHz = rates.maxOrNull() ?: 120
    var advanced by remember { mutableStateOf(false) }

    Section(tr("フレーム補間", "Frame interpolation"))
    SwitchRow(tr("フレーム補間 (オフ: HDR・光の効果だけ使う)", "Frame interpolation (off: HDR / lighting only)"), c.interp) {
        onChange(c.copy(interp = it))
    }

    Section(tr("プリセット", "Presets"))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        PRESETS.forEach { p -> AssistChip({ onChange(p.apply(c, maxHz)) }, label = { Text(tr(p.ja, p.en)) }) }
    }

    Section(tr("モード", "Mode"))
    ChoiceRow(Conf.Mode.entries, c.mode, {
        when (it) {
            Conf.Mode.TARGET -> tr("目標FPS", "Target FPS")
            Conf.Mode.MULTIPLIER -> tr("倍率", "Multiplier")
            Conf.Mode.AUTO -> tr("自動", "Auto")
        }
    }) { onChange(c.copy(mode = it)) }
    Text(
        when (c.mode) {
            Conf.Mode.TARGET -> tr("元のFPSがいくつでも (可変でも)、指定したFPSまで補間します。元が目標以上なら自動で素通し。",
                "Any (even fluctuating) source fps is interpolated up to the target. Above the target it passes through.")
            Conf.Mode.MULTIPLIER -> tr("元のFPS×倍率で出力します (画面Hzが上限)。", "Outputs source fps × N (capped at display Hz).")
            Conf.Mode.AUTO -> tr("画面の現在のリフレッシュレートまで補間します。", "Interpolates up to the current display refresh rate.")
        }, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant
    )
    when (c.mode) {
        Conf.Mode.TARGET -> {
            Spacer(Modifier.height(6.dp))
            val opts = (rates + listOf(60, 90, 120, 144, 165)).filter { it <= maxHz.coerceAtLeast(60) }.toSortedSet().toList()
            ChoiceRow(opts, c.targetFps, { "$it" }) { onChange(c.copy(targetFps = it)) }
            Text(tr("目標: ${c.targetFps} fps", "Target: ${c.targetFps} fps"))
            Slider(c.targetFps.toFloat(), { onChange(c.copy(targetFps = it.toInt())) }, valueRange = 30f..maxOf(maxHz, 60).toFloat())
            if (rates.none { r -> r % c.targetFps == 0 || c.targetFps % r == 0 })
                Text(tr("※ 画面Hzの約数/倍数でない値はカクつきの原因になります。", "Note: values that do not divide the display Hz may judder."),
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
        }
        Conf.Mode.MULTIPLIER -> ChoiceRow(listOf(2, 3, 4), c.multiplier, { "×$it" }) { onChange(c.copy(multiplier = it)) }
        Conf.Mode.AUTO -> {}
    }

    Section(tr("エンジン", "Engine"))
    ChoiceRow(listOf(Conf.Engine.HYBRID, Conf.Engine.GPU, Conf.Engine.NPU), c.engine, { engineName(it) }) { onChange(c.copy(engine = it)) }
    Text(
        when (c.engine) {
            Conf.Engine.HYBRID -> tr("NPU: 学習済みの動き推定と遮蔽マスク / GPU: 動き推定・合成・表示。ピクセルごとに最も一致する動きを選ぶので乱れにくく、NPUが間に合わないフレームはGPUが即座に補います。",
                "NPU: learned motion + occlusion mask / GPU: motion search, synthesis, pacing. The best-matching motion is chosen per pixel; when the NPU is late the GPU covers instantly.")
            Conf.Engine.GPU -> tr("GPUだけで動き推定と合成。最も軽量。", "GPU-only motion estimation and synthesis. Lightest.")
            Conf.Engine.NPU -> tr("動き推定はNPUのみ (GPUは合成)。NPU準備中はGPUで代替。", "Motion from the NPU only (GPU synthesises). GPU fallback while the NPU warms up.")
        }, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant
    )

    Section(tr("クオリティ", "Quality"))
    ChoiceRow(Conf.Quality.entries, c.quality, { qualityName(it) }) { onChange(c.copy(quality = it)) }

    Section(tr("リフレッシュレート (このアプリの間だけ固定・可変リフレッシュ無効)", "Refresh rate (locked while this app is in front, VRR off)"),
        tr("「自動」は補間の目標fpsに画面を固定します。60fpsや120fpsに頭打ちになる場合はここで固定してください。",
            "\"Auto\" locks the panel to the frame-generation target. Use this if output gets stuck at 60 or 120 fps."))
    ChoiceRow(listOf(-1, 0) + rates.filter { it >= 30 }.sortedDescending(), c.refreshHz, {
        when (it) { -1 -> tr("自動", "Auto"); 0 -> tr("システム任せ", "System"); else -> "$it Hz" }
    }) { onChange(c.copy(refreshHz = it)) }

    Section(tr("画面の乱れ対策", "Artifact protection"))
    SwitchRow(tr("HUD/UI保護", "HUD/UI protection"), c.hudProtect, tr("静止した文字やボタンをくっきり保つ", "Keeps static text and buttons crisp")) { onChange(c.copy(hudProtect = it)) }
    SwitchRow(tr("シーン切替検出", "Scene-cut detection"), c.sceneCut, tr("カット切替時に混ぜない", "Never blends across cuts")) { onChange(c.copy(sceneCut = it)) }
    val ctxHdr = androidx.compose.ui.platform.LocalContext.current
    SwitchRow(tr("HDRモード (このアプリの起動中)", "HDR mode (while this app runs)"), c.hdr,
        tr("SDRの映像をHDRに変換し、画面をHDR表示に切り替えます (ハイライトが明るく鮮やかに)",
           "Converts the SDR picture to HDR and switches the display to HDR (brighter, richer highlights)")) {
        onChange(c.copy(hdr = it, hdrPanel = panelNits(ctxHdr), hdrTf = panelTf(ctxHdr)))
    }
    if (c.hdr) {
        val panel = panelNits(ctxHdr)
        val tf = panelTf(ctxHdr)
        fun upd(n: Conf) = onChange(n.copy(hdrPanel = panel, hdrTf = tf))
        Text(tr("出力形式: ${if (tf == "pq") "HDR10 (PQ)" else "HLG"} ・ 画面の最大 $panel nits (自動判定)",
                "Output: ${if (tf == "pq") "HDR10 (PQ)" else "HLG"} · panel max $panel nits (detected)"),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)

        Text(tr("白の明るさ: ${c.hdrWhite} nits", "White brightness: ${c.hdrWhite} nits"))
        Text(tr("SDR の白 (ペーパーホワイト) の明るさ。上げると画面全体が明るくなります",
                "Brightness of SDR white (paper white). Higher = brighter picture overall"),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Slider(c.hdrWhite.toFloat(), { upd(c.copy(hdrWhite = (it / 10).toInt() * 10, hdrPeak = maxOf(c.hdrPeak, (it / 10).toInt() * 10))) },
            valueRange = 100f..1000f)
        ChoiceRow(listOf(150, 200, 300, 500), c.hdrWhite, { "$it nits" }) { w -> upd(c.copy(hdrWhite = w, hdrPeak = maxOf(c.hdrPeak, w))) }

        Text(tr("ピーク輝度: ${c.hdrPeak} nits", "Peak brightness: ${c.hdrPeak} nits"))
        Slider(c.hdrPeak.toFloat(), { upd(c.copy(hdrPeak = maxOf((it / 50).toInt() * 50, c.hdrWhite))) },
            valueRange = 200f..maxOf(panel, 400).toFloat())

        Text(tr("ハイライトの伸び: ${c.hdrBoost}%", "Highlight boost: ${c.hdrBoost}%"))
        Text(tr("明るい部分をピーク輝度へどこまで伸ばすか。0% = 白はペーパーホワイトのまま、100% = ピークまで",
                "How far highlights stretch toward the peak: 0% = white stays at paper white, 100% = reaches the peak"),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Slider(c.hdrBoost.toFloat(), { upd(c.copy(hdrBoost = (it / 5).toInt() * 5)) }, valueRange = 0f..100f)

        Text(tr("ガンマ (影の深さ): ${if (c.hdrGamma <= 0) "sRGB" else "%.1f".format(c.hdrGamma / 100.0)}",
                "Gamma (shadow depth): ${if (c.hdrGamma <= 0) "sRGB" else "%.1f".format(c.hdrGamma / 100.0)}"))
        Text(tr("SDR を光の量に戻すときのガンマ。高いほど影が深く、締まった絵になります (標準 2.2)",
                "Gamma used to turn SDR into linear light. Higher = deeper shadows (default 2.2)"),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        ChoiceRow(listOf(0, 180, 200, 220, 240, 260), c.hdrGamma, { if (it == 0) "sRGB" else "%.1f".format(it / 100.0) }) { g -> upd(c.copy(hdrGamma = g)) }

        Text(tr("コントラスト: ${c.hdrContrast}%", "Contrast: ${c.hdrContrast}%"))
        Text(tr("S 字カーブのコントラスト。100% = そのまま (黒と白の位置は変わりません)",
                "S-curve contrast. 100% = unchanged (black and white stay put)"),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Slider(c.hdrContrast.toFloat(), { upd(c.copy(hdrContrast = (it / 5).toInt() * 5)) }, valueRange = 50f..150f)

        Text(tr("彩度: ${c.hdrSat}%", "Saturation: ${c.hdrSat}%"))
        Text(tr("色の鮮やかさ。100% = ゲームが描いたまま", "Colour saturation. 100% = as the game draws it"),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Slider(c.hdrSat.toFloat(), { upd(c.copy(hdrSat = (it / 5).toInt() * 5)) }, valueRange = 50f..150f)

        TextButton({ upd(c.copy(hdrWhite = 250, hdrPeak = minOf(1000, maxOf(panel, 400)), hdrBoost = 100, hdrGamma = 220, hdrContrast = 100, hdrSat = 100)) }) {
            Text(tr("HDR 設定を初期値に戻す", "Reset HDR settings"))
        }
    }
    Section(tr("光の効果 (実験的)", "Lighting effects (experimental)"),
        tr("NPU が画面から奥行きを推定し、影・反射・光のにじみ・光の筋を描き足します。補間していない時も表示されたフレームにそのまま掛かります。",
           "The NPU estimates depth from the picture and adds shadows, reflections, glow and light shafts. Applied to every displayed frame, also while no frames are generated."))
    SwitchRow(tr("光の効果", "Lighting effects"), c.light) { onChange(c.copy(light = it)) }
    if (c.light) {
        @Composable fun strength(on: Boolean, v: Int, set: (Int) -> Conf) {
            if (!on) return
            Text(tr("  強さ: $v%", "  Strength: $v%"), style = MaterialTheme.typography.bodySmall)
            Slider(v.toFloat(), { onChange(set((it / 5).toInt() * 5)) }, valueRange = 0f..200f)
        }
        SwitchRow(tr("影 (接地・隙間)", "Contact shadows"), c.lightAo) { onChange(c.copy(lightAo = it)) }
        strength(c.lightAo, c.lightAoS) { c.copy(lightAoS = it) }
        if (c.lightAo) {
            Text(tr("  照り返し (光の当たる所・壁や床の反射光): ${c.lightBounceS}%", "  Light bounce (lit spots, light off walls and floors): ${c.lightBounceS}%"),
                style = MaterialTheme.typography.bodySmall)
            Slider(c.lightBounceS.toFloat(), { onChange(c.copy(lightBounceS = (it / 5).toInt() * 5)) }, valueRange = 0f..200f)
        }
        SwitchRow(tr("反射 (床・水面)", "Reflections (floors, water)"), c.lightRefl) { onChange(c.copy(lightRefl = it)) }
        strength(c.lightRefl, c.lightReflS) { c.copy(lightReflS = it) }
        SwitchRow(tr("光のにじみ (ブルーム)", "Glow (bloom)"), c.lightBloom) { onChange(c.copy(lightBloom = it)) }
        strength(c.lightBloom, c.lightBloomS) { c.copy(lightBloomS = it) }
        SwitchRow(tr("光の筋 (ゴッドレイ)", "Light shafts (god rays)"), c.lightRays) { onChange(c.copy(lightRays = it)) }
        strength(c.lightRays, c.lightRaysS) { c.copy(lightRaysS = it) }
    }
    SwitchRow(tr("ちらつき抑制 (動きの選択を固定)", "Anti-shimmer (fixed motion choice)"), c.stableSelect,
        tr("実フレーム 2 枚の間で生成する全フレームに同じ動きを使い、生成フレーム同士のちらつきを抑えます (1 枚ごとの正確さはわずかに下がります)",
           "All frames generated between two real frames use the same motion choice, so they do not shimmer against each other (each frame is slightly less exact)")) {
        onChange(c.copy(stableSelect = it))
    }
    SwitchRow(tr("引っかかりを滑らかに", "Smooth out hitches"), c.elastic,
        tr("ゲームが一瞬止まったとき、動きを飛ばさずに少し速めて追いつきます (カクつきが目立ちにくくなります)",
           "When the game hitches, motion catches up slightly faster instead of skipping ahead (stutter is less visible)")) {
        onChange(c.copy(elastic = it))
    }
    SwitchRow(tr("目標以上なら素通し", "Pass through above target"), c.passthroughAbove) { onChange(c.copy(passthroughAbove = it)) }

    Spacer(Modifier.height(8.dp))
    TextButton({ advanced = !advanced }) { Text(if (advanced) tr("▲ 詳細設定を閉じる", "▲ Hide advanced") else tr("▼ 詳細設定", "▼ Advanced")) }
    if (advanced) {
        Text(tr("1枚の実フレームあたり最大生成数: ${c.maxGen}", "Max generated per real frame: ${c.maxGen}"))
        Slider(c.maxGen.toFloat(), { onChange(c.copy(maxGen = it.toInt())) }, valueRange = 1f..7f, steps = 5)
        Text(tr("最低元FPS (これ未満は補間しない): ${c.minSourceFps}", "Min source fps (no FG below): ${c.minSourceFps}"))
        Slider(c.minSourceFps.toFloat(), { onChange(c.copy(minSourceFps = it.toInt())) }, valueRange = 0f..60f)
        Text(tr("ペーシング余裕: ${c.latencyMarginUs / 1000.0} ms", "Pacing margin: ${c.latencyMarginUs / 1000.0} ms"))
        Slider(c.latencyMarginUs.toFloat(), { onChange(c.copy(latencyMarginUs = (it / 250).toInt() * 250)) }, valueRange = 0f..8000f)
        Section(tr("NPU電力", "NPU power"))
        ChoiceRow(Conf.NpuPerf.entries, c.npuPerf, {
            when (it) {
                Conf.NpuPerf.EFFICIENT -> tr("省電力", "Efficient")
                Conf.NpuPerf.BALANCED -> tr("バランス", "Balanced")
                Conf.NpuPerf.BURST -> tr("最大", "Burst")
            }
        }) { onChange(c.copy(npuPerf = it)) }
        SwitchRow(tr("NPU / GPU を自動で切り替える", "Choose NPU / GPU automatically"), c.npuAuto,
            tr("オン: 起動時に NPU の精度を確かめ、GPU の方が正確なら NPU を使わない (省電力)。GPU だけで十分な場面でも NPU を休ませる。オフ: 常に NPU も使う",
               "On: the NPU is checked at start and left unused when the GPU is more accurate, and rests when the GPU alone is enough. Off: the NPU is always used")) {
            onChange(c.copy(npuAuto = it))
        }
        Section(tr("表示", "Presentation"))
        Text(tr("追加スワップチェーン画像: ${c.extraImages}", "Extra swapchain images: ${c.extraImages}"))
        Slider(c.extraImages.toFloat(), { onChange(c.copy(extraImages = it.toInt())) }, valueRange = 2f..4f, steps = 1)
        SwitchRow(tr("FIFOを強制 (均等ペーシング)", "Force FIFO (even pacing)"), c.forceFifo) { onChange(c.copy(forceFifo = it)) }
        SwitchRow(tr("表示タイミング指定 (GOOGLE_display_timing)", "Display timing (GOOGLE_display_timing)"), c.displayTiming) { onChange(c.copy(displayTiming = it)) }
        SwitchRow(tr("画面Hzを目標FPSに合わせる", "Vote display rate = target"), c.frameRateVote) { onChange(c.copy(frameRateVote = it)) }
        SwitchRow(tr("統計を書き出す (オーバーレイ用)", "Write stats (overlay)"), c.stats) { onChange(c.copy(stats = it)) }
        SwitchRow(tr("詳細ログ", "Verbose log"), c.debugLog) { onChange(c.copy(debugLog = it)) }
    }
}

// ------------------------------------------------------------------ global
@Composable
fun GlobalTab(global: Conf, onSave: (Conf) -> Unit) {
    val ctx = LocalContext.current
    var g by remember(global) { mutableStateOf(global) }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        SwitchRow(tr("KamiFG を有効にする (マスタースイッチ)", "Enable KamiFG (master switch)"), g.enabled) { g = g.copy(enabled = it) }
        Text(tr("ここでの値は新しくアプリを設定するときの初期値です。", "These values are the defaults for newly configured apps."),
            style = MaterialTheme.typography.bodySmall)
        ConfEditor(g) { g = it.copy(enabled = g.enabled) }
        Spacer(Modifier.height(12.dp))
        Button({ onSave(g) }) { Text(tr("全体設定を保存", "Save global settings")) }

        Section(tr("HUD (補間状況の表示)", "HUD (frame generation overlay)"),
            tr("元のFPS → 補間後のFPS、倍率、生成割合、画面Hz、NPU/GPU時間をゲームの上に表示します。",
                "Shows source fps → output fps, multiplier, generated share, panel Hz and NPU/GPU time over the game."))
        Column {
            var hudOn by remember { mutableStateOf(OverlayService.enabled(ctx)) }
            SwitchRow(tr("HUD を表示する", "Show the HUD"), hudOn,
                tr("KamiFG を設定したゲームの実行中だけ表示されます (アプリは常駐しません)",
                   "Appears only while a game set up with KamiFG is running (the app does not stay in the background)")) {
                hudOn = it
                OverlayService.setEnabled(ctx, it)
                if (it && !Settings.canDrawOverlays(ctx))
                    ctx.startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${ctx.packageName}"))
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
        }
        var hPower by remember { mutableStateOf(Hud.power(ctx)) }
        var hDetail by remember { mutableStateOf(Hud.detail(ctx)) }
        var hSize by remember { mutableStateOf(Hud.size(ctx)) }
        var hPos by remember { mutableStateOf(Hud.pos(ctx)) }
        SwitchRow(tr("消費電力を表示 (W)", "Show power draw (W)"), hPower) { hPower = it; Hud.setPower(ctx, it); OverlayService.reload(ctx) }
        SwitchRow(tr("詳細 (生成割合・Hz・NPU/GPU)", "Details (share, Hz, NPU/GPU)"), hDetail) { hDetail = it; Hud.setDetail(ctx, it); OverlayService.reload(ctx) }
        Text(tr("サイズ", "Size"))
        ChoiceRow(listOf(0, 1, 2), hSize, { when (it) { 0 -> tr("小", "S"); 1 -> tr("中", "M"); else -> tr("大", "L") } }) {
            hSize = it; Hud.setSize(ctx, it); OverlayService.reload(ctx)
        }
        Text(tr("位置", "Position"))
        ChoiceRow(listOf(0, 1, 2, 3), hPos, {
            when (it) { 0 -> tr("左上", "Top left"); 1 -> tr("右上", "Top right"); 2 -> tr("左下", "Bottom left"); else -> tr("右下", "Bottom right") }
        }) { hPos = it; Hud.setPos(ctx, it); OverlayService.reload(ctx) }
        Text(tr("クイック設定タイル「KamiFG overlay」からも切り替えられます。ドラッグで移動できます。",
            "Also toggled from the \"KamiFG overlay\" quick settings tile. Drag to move."), style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.height(32.dp))
    }
}

// ------------------------------------------------------------------ monitor
@Composable
fun MonitorTab(apps: List<AppEntry>, configured: Map<String, Conf>) {
    var stats by remember { mutableStateOf<Map<String, Map<String, String>>>(emptyMap()) }
    LaunchedEffect(configured) {
        val sh = RootShell()
        try {
            while (true) {
                stats = withContext(Dispatchers.IO) {
                    configured.keys.mapNotNull { p -> Store.stats(p, sh)?.let { p to it } }.toMap()
                }
                delay(1000)
            }
        } finally {
            sh.close()
        }
    }
    LazyColumn(Modifier.fillMaxSize().padding(horizontal = 16.dp)) {
        if (stats.isEmpty()) item {
            Text(tr("動作中の対象ゲームはありません。設定したゲームを起動するとここに表示されます。",
                "No target game running. Launch a configured game to see live stats."), Modifier.padding(vertical = 24.dp))
        }
        items(stats.entries.toList(), key = { it.key }) { (pkg, s) ->
            val label = apps.firstOrNull { it.pkg == pkg }?.label ?: pkg
            val live = (s["age"]?.toIntOrNull() ?: 99) <= 3
            Card(Modifier.fillMaxWidth().padding(vertical = 6.dp), shape = RoundedCornerShape(16.dp)) {
                Column(Modifier.padding(16.dp)) {
                    Text(label, style = MaterialTheme.typography.titleMedium)
                    Text(if (live) stateName(s["state"]) else tr("停止中 (最後の値)", "Not running (last values)"),
                        color = if (live) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant)
                    Spacer(Modifier.height(6.dp))
                    Text("${s["src_fps"] ?: "-"} → ${s["out_fps"] ?: "-"} fps", style = MaterialTheme.typography.headlineSmall)
                    Text(tr("実フレーム ${s["real"]} / 生成 ${s["gen"]} / 欠落 ${s["dropped"]} / 待ち ${s["starved"]}",
                        "real ${s["real"]} / generated ${s["gen"]} / dropped ${s["dropped"]} / starved ${s["starved"]}"))
                    Text("NPU: ${npuName(s["npu"])}  ${s["npu_ms"] ?: ""} ms  (${tr("使用", "used")} ${s["npu_used"]}, ${tr("遅延", "late")} ${s["npu_late"]})")
                    Text("GPU: ${tr("実フレーム", "per real frame")} ${s["gpu_flow_ms"] ?: "-"} ms / ${tr("生成1枚", "per generated")} ${s["gpu_gen_ms"] ?: "-"} ms")
                    Text("${s["size"]} @ ${s["refresh"]} Hz", style = MaterialTheme.typography.bodySmall)
                }
            }
        }
    }
}

fun stateName(s: String?) = when (s) {
    "2" -> tr("補間中", "Generating")
    "1" -> tr("素通し (元FPSが目標以上)", "Passthrough (source ≥ target)")
    else -> tr("待機", "Idle")
}

fun npuName(s: String?) = when (s) {
    "active" -> tr("協調中", "active")
    "calibrating" -> tr("較正中", "calibrating")
    "loading" -> tr("準備中", "loading")
    "untrusted" -> tr("不使用 (GPUの方が正確)", "unused (GPU more accurate)")
    "failed" -> tr("利用不可", "unavailable")
    "off" -> tr("オフ", "off")
    else -> s ?: "-"
}

// ------------------------------------------------------------------ status
@Composable
fun StatusTab(configured: Map<String, Conf>) {
    val scope = rememberCoroutineScope()
    var info by remember { mutableStateOf<List<Pair<String, String>>>(emptyList()) }
    var msg by remember { mutableStateOf("") }
    LaunchedEffect(Unit) { info = withContext(Dispatchers.IO) { Status.collect() } }
    Column(Modifier.verticalScroll(rememberScrollState()).padding(16.dp)) {
        PermissionCard()
        if (info.isEmpty()) CircularProgressIndicator()
        info.forEach { (k, v) ->
            Row(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                Text(k, Modifier.weight(0.42f), style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                Text(v, Modifier.weight(0.58f), style = MaterialTheme.typography.bodyMedium)
            }
            HorizontalDivider()
        }
        Spacer(Modifier.height(16.dp))
        val ctx = LocalContext.current
        var selftest by remember { mutableStateOf<String?>(null) }
        val life = androidx.lifecycle.compose.LocalLifecycleOwner.current
        DisposableEffect(life) {
            val obs = androidx.lifecycle.LifecycleEventObserver { _, e ->
                if (e == androidx.lifecycle.Lifecycle.Event.ON_RESUME) {
                    val f = java.io.File(ctx.filesDir, "selftest.txt")
                    if (f.exists()) selftest = f.readText()
                }
            }
            life.lifecycle.addObserver(obs)
            onDispose { life.lifecycle.removeObserver(obs) }
        }
        Section(tr("セルフテスト", "Self test"), tr("この端末の画面・GPU・NPUで、疑似ゲームに実際のフックとフレーム生成をかけて測定します (約10秒)。",
            "Runs the real hooks and frame generation on a fake game with this display, GPU and NPU (~10 s)."))
        Button({
            java.io.File(ctx.filesDir, "selftest.txt").delete()
            selftest = null
            ctx.startActivity(Intent(ctx, SelfTestActivity::class.java)
                .putExtra("src", 30).putExtra("target", RefreshRates.max(ctx)).putExtra("secs", 10)
                .putExtra("engine", 2).putExtra("quality", 2).putExtra("mode", 0).putExtra("speed", 1.0f))
        }) { Text(tr("セルフテストを実行", "Run self test")) }
        selftest?.let { r ->
            Card(Modifier.fillMaxWidth().padding(vertical = 8.dp)) {
                Text(r, Modifier.padding(12.dp), style = MaterialTheme.typography.bodySmall,
                    fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace)
            }
        }
        Spacer(Modifier.height(12.dp))
        Button({
            scope.launch {
                val ok = withContext(Dispatchers.IO) { Status.saveLog(Settings.canDrawOverlays(ctx)) }
                msg = if (ok) tr("/sdcard/Download/kamifg_log.txt に保存しました", "Saved to /sdcard/Download/kamifg_log.txt") else tr("失敗しました", "Failed")
            }
        }) { Text(tr("診断ログを保存", "Save diagnostic log")) }
        if (msg.isNotEmpty()) Text(msg, Modifier.padding(top = 8.dp))
        Spacer(Modifier.height(32.dp))
    }
}

object Status {
    fun collect(): List<Pair<String, String>> {
        val l = mutableListOf<Pair<String, String>>()
        l += tr("root", "root") to (if (Root.available()) "OK" else "NG")
        val prop = Root.out("cat /data/adb/modules/kamifg/module.prop 2>/dev/null") ?: ""
        val ver = prop.lineSequence().firstOrNull { it.startsWith("version=") }?.substringAfter('=')
        val disabled = Root.run("[ -f /data/adb/modules/kamifg/disable ]").ok
        l += tr("モジュール", "Module") to (ver?.let { if (disabled) "$it (${tr("無効", "disabled")})" else it } ?: tr("未インストール", "not installed"))
        val zyg = when {
            Root.run("[ -d /data/adb/modules/zygisksu ]").ok -> "Zygisk Next"
            Root.run("[ -d /data/adb/modules/rezygisk ]").ok -> "ReZygisk"
            Root.run("[ -d /data/adb/modules/zygisk_lsposed ] || magisk --sqlite \"SELECT value FROM settings WHERE key='zygisk'\" 2>/dev/null | grep -q value=1").ok -> "Magisk Zygisk"
            else -> tr("見つかりません (Zygisk 必須)", "not found (Zygisk required)")
        }
        l += "Zygisk" to zyg
        l += "SoC" to (Root.out("getprop ro.soc.model")?.ifBlank { null } ?: Root.out("getprop ro.board.platform") ?: "?")
        l += tr("NPU ランタイム", "NPU runtime") to (if (Root.run("[ -f /data/local/tmp/kamifg/lib/libQnnHtp.so ]").ok) "QAIRT 2.45 OK" else tr("未展開 (再起動してください)", "missing (reboot)"))
        l += tr("NPU モデル", "NPU models") to (Root.out("ls /data/local/tmp/kamifg/models 2>/dev/null | wc -l")?.trim()?.let { "$it" } ?: "0")
        l += "fastrpc" to (Root.out("ls -l /dev/fastrpc-cdsp 2>/dev/null | cut -d' ' -f1") ?: tr("なし", "none"))
        return l
    }

    fun saveLog(overlay: Boolean? = null): Boolean = Root.run(
        "{ echo '=== KamiFG diagnostic'; date; getprop ro.product.model; getprop ro.soc.model; uname -a; " +
            "echo '--- module'; cat /data/adb/modules/kamifg/module.prop; ls -la /data/adb/modules/kamifg; " +
            "echo '--- config'; cat /data/adb/kamifg/global.conf; for f in /data/adb/kamifg/apps/*.conf; do echo \"## \$f\"; cat \"\$f\"; done; " +
            "echo '--- runtime'; ls -lZ /data/local/tmp/kamifg/lib /data/local/tmp/kamifg/models; ls -lZ /dev/fastrpc-cdsp; " +
            "echo '--- system'; getprop ro.build.version.release; getprop ro.build.version.sdk; getprop ro.board.platform; " +
            "getprop ro.hardware.vulkan; getprop ro.hardware.egl; ls /data/adb/modules; " +
            "dumpsys SurfaceFlinger 2>/dev/null | grep -m3 -iE 'GLES|Vulkan|driver'; " +
            "dumpsys display 2>/dev/null | grep -m2 -oE 'hdrCapabilities[^}]*}|supportedColorModes[^]]*]'; " +
            "echo '--- hud'; appops get io.kamifg.app SYSTEM_ALERT_WINDOW; appops get io.kamifg.app POST_NOTIFICATION; " +
            "echo \"overlay permission (app): $overlay\"; echo '(watcher)'; tail -n 8 /data/adb/kamifg/log/hud.txt; " +
            "p=\$(cat /data/adb/kamifg/.watch.pid 2>/dev/null); echo \"watcher pid \$p: \$(tr '\\0' ' ' < /proc/\$p/cmdline 2>&1)\"; " +
            "ls -la /data/adb/kamifg/hud_off 2>&1; ps -A -o PID,ARGS | grep kamifg-watc[h]; " +
            "dumpsys activity services io.kamifg.app 2>/dev/null | grep -E 'ServiceRecord|isForeground' | head -4; " +
            "dumpsys window windows 2>/dev/null | grep -A3 'Window{.*io.kamifg.app}' | head -8; " +
            "logcat -d 2>/dev/null | grep -iE 'io.kamifg.app' | grep -iE 'denied|not allowed|block|forbid|overlay|fail' | tail -n 20; " +
            "echo '--- boot log'; cat \$(ls -r /data/adb/kamifg/log/kamifg.log*) 2>/dev/null | grep -v 'display refresh' | tail -n 400; " +
            "for f in /data/adb/kamifg/apps/*.conf; do p=\${f##*/}; p=\${p%.conf}; d=/proc/1/root/data/data/\$p/cache; " +
            "echo \"=== game \$p\"; cat \$d/kamifg_stats 2>/dev/null; echo '--- game log'; " +
            "grep -v 'display refresh' \$d/kamifg_log.txt 2>/dev/null | tail -n 300; " +
            "for t in \$(ls -t /data/tombstones/tombstone_[0-9]* 2>/dev/null | grep -v '\\.pb' | head -8); do " +
            "grep -q \"\$p\" \$t && { echo \"--- tombstone \$t\"; grep -m4 -E '^Timestamp|^Cmdline|^pid|^signal' \$t; " +
            "grep -m1 -A40 '^backtrace:' \$t; }; done; done; " +
            "echo '--- crash buffer'; logcat -d -b crash | tail -n 120; " +
            "echo '--- logcat'; logcat -d -s kamifg | grep -v 'display refresh' | tail -n 600; } > /sdcard/Download/kamifg_log.txt 2>&1; chmod 0644 /sdcard/Download/kamifg_log.txt"
    ).ok
}


// Panel peak luminance in nits (HDR capabilities of the built-in display)
@Suppress("DEPRECATION")
fun panelNits(ctx: android.content.Context): Int = try {
    val dm = ctx.getSystemService(android.hardware.display.DisplayManager::class.java)
    val l = dm.getDisplay(android.view.Display.DEFAULT_DISPLAY)?.hdrCapabilities?.desiredMaxLuminance ?: 0f
    if (l > 100f) l.toInt() else 1000
} catch (_: Throwable) { 1000 }


// Transfer function for the HDR output: HLG when the panel lists it, otherwise HDR10 (PQ)
@Suppress("DEPRECATION")
fun panelTf(ctx: android.content.Context): String = try {
    val dm = ctx.getSystemService(android.hardware.display.DisplayManager::class.java)
    val types = dm.getDisplay(android.view.Display.DEFAULT_DISPLAY)?.hdrCapabilities?.supportedHdrTypes ?: intArrayOf()
    when {
        types.contains(android.view.Display.HdrCapabilities.HDR_TYPE_HLG) -> "hlg"
        types.contains(android.view.Display.HdrCapabilities.HDR_TYPE_HDR10) ||
            types.contains(android.view.Display.HdrCapabilities.HDR_TYPE_HDR10_PLUS) -> "pq"
        else -> "hlg"
    }
} catch (_: Throwable) { "hlg" }


// Permissions the HUD needs. With root, "display over other apps" is granted silently;
// otherwise the UI offers the system screen. Notifications keep the HUD service alive.
fun ensurePermissions(a: android.app.Activity) {
    if (android.os.Build.VERSION.SDK_INT >= 33 &&
        a.checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED)
        a.requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 7)
    val prefs = a.getSharedPreferences("kfg", android.content.Context.MODE_PRIVATE)
    Thread {
        if (!Settings.canDrawOverlays(a)) Root.run("appops set ${a.packageName} SYSTEM_ALERT_WINDOW allow")
        // the root watcher (refresh lock + HUD start) must be running: restart it if a ROM or
        // root manager killed it after boot
        Root.run("p=\$(cat /data/adb/kamifg/.watch.pid 2>/dev/null); grep -q kamifg-watch /proc/\$p/cmdline 2>/dev/null || " +
            "{ [ -f /data/adb/modules/kamifg/kamifg-watch.sh ] && [ ! -f /data/adb/modules/kamifg/disable ] && " +
            "setsid sh /data/adb/modules/kamifg/kamifg-watch.sh </dev/null >/dev/null 2>&1 & }")
        // the HUD is on by default; keep the watcher's flag file in step with the switch
        OverlayService.setEnabled(a, OverlayService.enabled(a))
    }.start()
}

@Composable
fun PermissionCard() {
    val ctx = LocalContext.current
    var granted by remember { mutableStateOf(Settings.canDrawOverlays(ctx)) }
    LaunchedEffect(Unit) {
        while (!granted) { kotlinx.coroutines.delay(1000); granted = Settings.canDrawOverlays(ctx) }
    }
    if (granted) return
    Card(Modifier.fillMaxWidth().padding(bottom = 12.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)) {
        Column(Modifier.padding(14.dp)) {
            Text(tr("HUD を表示するには権限が必要です", "The HUD needs a permission"), fontWeight = FontWeight.Bold)
            Text(tr("「他のアプリの上に重ねて表示」を KamiFG に許可してください。",
                    "Allow KamiFG to \"display over other apps\"."), style = MaterialTheme.typography.bodySmall)
            Spacer(Modifier.height(8.dp))
            Button({
                Thread {
                    Root.run("appops set ${ctx.packageName} SYSTEM_ALERT_WINDOW allow")
                    if (!Settings.canDrawOverlays(ctx))
                        ctx.startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:${ctx.packageName}"))
                            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
                }.start()
            }) { Text(tr("許可する", "Allow")) }
        }
    }
}
