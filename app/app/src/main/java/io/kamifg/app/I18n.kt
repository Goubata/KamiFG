package io.kamifg.app

import android.content.Context
import android.content.res.Configuration
import android.hardware.display.DisplayManager
import android.view.Display

/** Japanese UI when the system language is Japanese, English otherwise. */
object I18n {
    fun isJa(c: Configuration): Boolean = !c.locales.isEmpty && c.locales[0].language == "ja"

    @Volatile var ja: Boolean = true
        private set

    fun update(c: Context) { ja = isJa(c.resources.configuration) }
}

fun tr(ja: String, en: String): String = if (I18n.ja) ja else en

/** Refresh rates the panel can run at (native modes + seamless alternatives). */
object RefreshRates {
    fun read(c: Context): List<Int> {
        val dm = c.getSystemService(DisplayManager::class.java)
        val d: Display = dm.getDisplay(Display.DEFAULT_DISPLAY) ?: return listOf(60, 90, 120)
        val rates = d.supportedModes.flatMap { m -> listOf(m.refreshRate) + m.alternativeRefreshRates.toList() }
            .map { Math.round(it) }.filter { it >= 30 }.toSortedSet()
        return if (rates.isEmpty()) listOf(60, 90, 120) else rates.toList()
    }

    fun max(c: Context): Int = read(c).maxOrNull() ?: 120
}
