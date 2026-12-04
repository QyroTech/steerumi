package streaming

import android.os.SystemClock

/**
 * Time source for the streaming pipeline — **decoupled from the recording session**.
 *
 * Why it does not reuse the recording session's clock: that clock only hands out timestamps once the
 * recording gate is open, and preparing it writes files into the episode directory, while streaming must
 * run with the recording gate closed and **zero files on disk**.
 *
 * So this class owns its own [SensorTimebase] and reads the process-wide [StreamClock] (a global
 * singleton that is started at boot and kept warm 24/7).
 *
 * ⚠ **`ts` is always in nanoseconds.** The shared clock reports unified time in **microseconds**, so it
 * must be multiplied by 1000 — the same as on the gripper devices.
 *
 * ⚠ Streaming uses the **live anchor**, while recorded segments use the anchor frozen when the recording
 * gate opened. The same frame can therefore carry a slightly different `ts` in the stream and in the
 * episode; that is acceptable, but cross-device comparisons of the first decodable frame should use the
 * recorded side's timestamps.
 */
class StreamTimeSource(private val clock: StreamClock = NoTimecodeClock) {

    /** Result of one timestamping call. */
    data class Stamp(
        /** Authoritative timestamp in nanoseconds. */
        val tsNs: Long,
        /** [StreamConstants.TIME_SRC_TIMECODE] or [StreamConstants.TIME_SRC_LOCAL_MONO]. ⚠ Set truthfully when degraded. */
        val timeSrc: Int,
    )

    private val timebase = SensorTimebase()

    @Volatile
    private var wallFallbackSeen: Boolean = false

    /** Call once when streaming starts, to refresh the constant BOOTTIME−MONOTONIC offset. */
    fun remeasure() {
        timebase.measure()
        wallFallbackSeen = false
    }

    /** Set from the camera capability `SENSOR_INFO_TIMESTAMP_SOURCE`; false (MONOTONIC) on the vendor SDK capture path. */
    fun setCameraSourceRealtime(realtime: Boolean) {
        timebase.setCameraSourceRealtime(realtime)
    }

    fun cameraTimestampSourceName(): String = timebase.cameraTimestampSourceName()

    /** Whether a wall-clock fallback happened during this streaming session (reported truthfully in logs and metadata). */
    fun sawWallFallback(): Boolean = wallFallbackSeen

    /** Camera `SENSOR_TIMESTAMP` → authoritative ns timestamp. */
    fun stampForSensorTs(sensorTsNs: Long): Stamp = stampForBootNs(timebase.sensorToBoot(sensorTsNs))

    /** "Now" → authoritative ns timestamp (used by pose sampling). */
    fun stampNow(): Stamp = stampForBootNs(SystemClock.elapsedRealtimeNanos())

    private fun stampForBootNs(bootNs: Long): Stamp {
        val unifiedUs = clock.unifiedUsFromBootNs(bootNs)
        return if (unifiedUs > 0L) {
            Stamp(tsNs = unifiedUs * 1000L, timeSrc = StreamConstants.TIME_SRC_TIMECODE)
        } else {
            // Timecode unavailable → fall back to the wall clock and label it **truthfully** as time_src = 2.
            wallFallbackSeen = true
            Stamp(
                tsNs = System.currentTimeMillis() * 1_000_000L,
                timeSrc = StreamConstants.TIME_SRC_LOCAL_MONO,
            )
        }
    }
}
