package streaming

import android.os.SystemClock

// Integration points that the host app implements. The streaming pipeline only depends on these
// interfaces; the concrete headset SDK access, timecode hardware and wrist-fusion algorithm stay outside.

// ── Pose data ────────────────────────────────────────────────────────────

/** One rigid-body pose: position in metres, orientation as a unit quaternion (x, y, z, w). */
data class Pose(
    val px: Double,
    val py: Double,
    val pz: Double,
    val qx: Double,
    val qy: Double,
    val qz: Double,
    val qw: Double,
)

/**
 * One frame of semantic tracker roles plus the headset.
 *
 * [trackers] and [trackerOk] are indexed in the fixed role order LA, LB, RA, RB
 * (left-hand marker A/B, right-hand marker A/B).
 */
class RoleFrame(
    val headset: Pose,
    val headOk: Boolean,
    val trackers: List<Pose>,
    val trackerOk: BooleanArray,
)

/**
 * Reads the current headset and tracker poses.
 *
 * - **Purpose**: decouples the sampler from the headset SDK.
 * - **Why**: without it the pipeline would be tied to one vendor SDK; any device that can produce a
 *   [RoleFrame] can drive the stream.
 * - **Caller**: the [PoseSampler] thread, at [StreamConstants.POSE_SAMPLE_HZ], one call per sample.
 * - **Affects**: nothing — it must be a read-only snapshot.
 *
 * Implementations must be safe to call from a background thread and should return quickly; a thrown
 * exception only drops that one sample.
 */
fun interface PoseSource {
    fun readRoleFrame(): RoleFrame
}

// ── Wrist fusion ─────────────────────────────────────────────────────────

/** Fused wrist estimate for one hand. When [valid] is false the pose fields are ignored. */
class WristOutput(
    val valid: Boolean,
    val qx: Double = 0.0,
    val qy: Double = 0.0,
    val qz: Double = 0.0,
    val qw: Double = 1.0,
    val px: Double = 0.0,
    val py: Double = 0.0,
    val pz: Double = 0.0,
    /** Why the estimate is invalid (logged only). */
    val reason: String = "",
)

/** Fused left and right wrists for one sample. */
class WristPair(val left: WristOutput, val right: WristOutput)

/**
 * Online wrist fusion: turns the raw hand markers into one wrist pose per hand.
 *
 * - **Purpose**: produces the wrist poses written into the LB / RA cells of slot #2.
 * - **Why**: the raw markers sit several centimetres away from the actual wrist and have a different
 *   body-frame orientation; the model expects real wrist poses.
 * - **Caller**: the [PoseSampler] thread, **exactly once per sample**, in time order.
 * - **Affects**: the fuser's own internal state (it is stateful). A new instance is created for every
 *   session, so state never leaks across sessions.
 *
 * ⚠ Inputs: a lost body is passed as `null` (never as a zero pose). [tMs] is monotonic milliseconds.
 * ⚠ Not thread-safe by contract: one instance is used by one thread only.
 */
interface WristFuser {
    fun update(tMs: Double, head: Pose?, la: Pose?, lb: Pose?, ra: Pose?, rb: Pose?): WristPair
}

// ── Timecode clock ───────────────────────────────────────────────────────

/**
 * Shared absolute clock used to stamp frames and poses, so every device in a kit agrees on "when".
 *
 * - **Purpose**: maps a local BOOTTIME instant to the shared unified time (µs).
 * - **Why**: batches from several devices are aligned in the cloud by timestamp; without a shared clock
 *   they would each be on their own local time base.
 * - **Caller**: [StreamTimeSource] for every frame and pose sample; [StreamController] when arming the stream gate.
 * - **Affects**: nothing — read-only.
 */
interface StreamClock {
    /** Unified time (µs) for the given BOOTTIME instant (ns); **0 = clock unavailable**. */
    fun unifiedUsFromBootNs(bootNs: Long): Long

    /** Whether the clock is currently locked to its reference (connected and fresh). */
    val isLocked: Boolean

    /**
     * Block until unified time reaches [targetUnifiedUs]. Must only be called off the main thread.
     * @return true = degraded (opened on the wall clock because the timecode was not usable); false = clean.
     */
    fun awaitUnified(targetUnifiedUs: Long): Boolean
}

/**
 * Fallback clock for devices without timecode hardware: never locked, every timestamp falls back to the
 * wall clock and is labelled [StreamConstants.TIME_SRC_LOCAL_MONO].
 */
object NoTimecodeClock : StreamClock {
    override fun unifiedUsFromBootNs(bootNs: Long): Long = 0L

    override val isLocked: Boolean get() = false

    override fun awaitUnified(targetUnifiedUs: Long): Boolean {
        if (targetUnifiedUs <= 0L) return false
        val deadlineMs = SystemClock.elapsedRealtime() + 15_000L
        while (SystemClock.elapsedRealtime() < deadlineMs) {
            val remainingUs = targetUnifiedUs - System.currentTimeMillis() * 1000L
            if (remainingUs <= 0L) return true
            try {
                Thread.sleep((remainingUs / 1000L).coerceIn(1L, 5L))
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                return true
            }
        }
        return true
    }
}
