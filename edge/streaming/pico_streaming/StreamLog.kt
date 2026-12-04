package streaming

import android.util.Log
import java.util.concurrent.ConcurrentHashMap

/**
 * Logging facade for the streaming chain: writes to logcat **and** to an optional host sink.
 *
 * <p>Why it exists: the whole chain (capture → 224² → H.264 → batch → WSS) lives in native-side code,
 * so by default its logs only reach logcat, while field logs are usually collected from the host app's
 * log file. When the chain breaks at some hop, the host log alone cannot show where — you would need adb.
 * This class mirrors chain events into the host log so one log file pinpoints the failing hop.</p>
 *
 * <p>⚠ **Never log something that runs at 30 Hz on every frame** — that is tens of thousands of lines a
 * minute and floods the log file. Only three styles are provided:</p>
 * <ul>
 *   <li>[i] / [w]: **one-off** lifecycle events (session start/end, encoder ready, first frame, first batch, gate flips, failures)</li>
 *   <li>[once]: logged only the first time for a given key ("first time we got here" is the most useful diagnostic)</li>
 *   <li>[periodic]: aggregated over time (e.g. a counter snapshot every 2 seconds)</li>
 * </ul>
 *
 * <p>⚠ Credential hygiene: this class never touches the token or the random path segment; callers must not pass them in.</p>
 */
object StreamLog {

    private const val TAG = "StreamChain"

    /** Host-side receiver, injected by the host app; when null, only logcat is written. */
    @Volatile
    var sink: ((String) -> Unit)? = null

    private val onceKeys = ConcurrentHashMap<String, Boolean>()
    private val periodicAt = ConcurrentHashMap<String, Long>()

    private fun emit(level: String, stage: String, msg: String) {
        val line = "[$stage] $msg"
        when (level) {
            "W" -> Log.w(TAG, line)
            "E" -> Log.e(TAG, line)
            else -> Log.i(TAG, line)
        }
        try {
            sink?.invoke("$level $line")
        } catch (_: Throwable) {
            // Ignore a missing host or a failing callback; it must never affect streaming
        }
    }

    /** One-off info. */
    fun i(stage: String, msg: String) = emit("I", stage, msg)

    /** One-off warning. */
    fun w(stage: String, msg: String) = emit("W", stage, msg)

    fun e(stage: String, msg: String) = emit("E", stage, msg)

    /**
     * Logged only the first time for a given [key].
     * <p>"First time we got here" carries the most information in chain diagnostics: first frame in,
     * first frame scaled, first NAL out of the encoder, first batch enqueued, first batch sent — whichever
     * "first" is missing is where the chain breaks.</p>
     */
    fun once(key: String, stage: String, msg: String, level: String = "I") {
        if (onceKeys.putIfAbsent(key, true) == null) emit(level, stage, msg)
    }

    /** Time-aggregated: the same [key] logs at most once every [minIntervalMs]. */
    fun periodic(key: String, minIntervalMs: Long, stage: String, msg: () -> String) {
        val now = System.currentTimeMillis()
        val last = periodicAt[key]
        if (last != null && now - last < minIntervalMs) return
        periodicAt[key] = now
        emit("I", stage, msg())
    }

    /** Clear once/periodic state at the start of a new session so every "first time" is visible again. */
    fun resetSession() {
        onceKeys.clear()
        periodicAt.clear()
    }
}
