/*=============================================================================
  Written by   (contributor)
  Settings     A few remembered choices (the Models tab's category and model,
               each tab's model): a key-value store the platform backs
               (desktop: java.util.prefs; Android: SharedPreferences).
=============================================================================*/

package ai.vai.app.model

interface Prefs {
    fun get(key: String): String?
    fun put(key: String, value: String)
}

/** Kept for the process only (tests, previews). */
class MemoryPrefs : Prefs {
    private val map = mutableMapOf<String, String>()
    override fun get(key: String) = map[key]
    override fun put(key: String, value: String) { map[key] = value }
}
