package streaming

import android.os.Process
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * **Shared pose sampler.**
 *
 * Calls [PoseSource.readRoleFrame] at [StreamConstants.POSE_SAMPLE_HZ] = 200 Hz, runs the online wrist
 * fusion [WristFuser.update] **exactly once** per sample, and pushes
 * **headset + four raw markers (LA/LB/RA/RB) + fused left wrist + fused right wrist**, with timestamps,
 * into a fixed-capacity ring.
 *
 * ── Why "compute once, everyone reads" ──────────────────────────────────────
 * The fuser is **stateful** (source selection, confirmation and dwell timers, residual decay — all of it
 * depends on history). If two instances ever see one different input, their source selection can diverge
 * and they produce different wrists for the same instant — the streamed wrist and any other consumer's
 * wrist would then disagree. The fuser must also be used by a single thread, and the sampler thread is
 * exactly the thread that produces samples in time order.
 *
 * ── Why LB/RA are replaced ──────────────────────────────────────────────────
 * Using marker LB as the left wrist and RA as the right wrist directly is wrong: the markers sit 5–10 cm
 * away from the real wrist and their body frames are oriented differently (measured as a ~175–179° angle
 * error against the model's predictions).
 *
 * ── Timestamps (two clocks, each with its own job) ──────────────────────────
 * - **The fuser gets `SystemClock.elapsedRealtimeNanos() / 1e6`** (ms, strictly monotonic). Its timestamps
 *   must never go backwards, and the timecode can jump when it re-syncs, so the timecode must **not** be
 *   fed to the fuser (it would break the fuser's timers).
 * - **The ring stores [StreamTimeSource.stampNow]** (timecode ns), so batching uses the shared clock.
 *
 * ── Lifecycle ───────────────────────────────────────────────────────────────
 * The host calls [start] **when a recording is requested (warm-up)** and [stop] when the session ends.
 * Every [start] **creates a new** [WristFuser] via [fuserFactory] (reusing an instance would drag the
 * previous segment's position into the new one). Warm-up writes nothing to disk and only lets the fuser
 * settle, so the first frame after recording starts already has a valid wrist.
 *
 * Threading: **single writer, multiple readers**. The writer is this class's sampler thread; readers only
 * read (the batching thread calls [findNearest] every 33 ms). Publication order is "fill the slot, then
 * increment `writeSeq`"; readers guard against stale data on top of that.
 */
class PoseSampler(
    private val provider: PoseSource,
    private val timeSource: StreamTimeSource,
    /** Creates a fresh fuser per session; null = fusion disabled (both wrists are always invalid). */
    private val fuserFactory: (() -> WristFuser)?,
) {
    companion object {
        /** Bodies per ring entry: headset + LA + LB + RA + RB + fused left wrist + fused right wrist. */
        const val BODIES_PER_SAMPLE = 7

        /** 7 floats per body: qx,qy,qz,qw,px,py,pz. */
        const val FLOATS_PER_BODY = 7

        /** Semantic position of each [bodyIndex]. */
        const val BODY_HEAD = 0
        const val BODY_TRACKER_LA = 1
        const val BODY_TRACKER_LB = 2
        const val BODY_TRACKER_RA = 3
        const val BODY_TRACKER_RB = 4

        /** Online wrist fusion output: left wrist. */
        const val BODY_WRIST_L = 5

        /** Online wrist fusion output: right wrist. */
        const val BODY_WRIST_R = 6
    }

    private val cap = StreamConstants.POSE_RING_CAPACITY
    private val tsRing = LongArray(cap)
    private val timeSrcRing = IntArray(cap)

    /** Validity bitmask: bit0 = headset, bit1..bit4 = LA/LB/RA/RB, bit5/bit6 = fused left/right wrist. */
    private val validRing = IntArray(cap)
    private val poseRing = FloatArray(cap * BODIES_PER_SAMPLE * FLOATS_PER_BODY)

    @Volatile private var writeSeq: Long = 0L

    private val running = AtomicBoolean(false)
    private var thread: Thread? = null

    /** Wrist fuser. Accessed only on the sampler thread (not thread-safe). null = fusion disabled. */
    private var fuser: WristFuser? = null

    /** Number of samples taken in this session (bring-up observability). */
    @Volatile var sampledCount: Long = 0L
        private set

    /** Fusion stats (logs only). */
    val wristValidL = AtomicLong(0)
    val wristValidR = AtomicLong(0)
    val wristInvalidL = AtomicLong(0)
    val wristInvalidR = AtomicLong(0)
    @Volatile var lastWristReasonL: String = ""
        private set
    @Volatile var lastWristReasonR: String = ""
        private set

    /** Whether fusion is enabled. */
    val fusionEnabled: Boolean get() = fuserFactory != null

    /** One entry read from the ring. */
    class Snapshot {
        var tsNs: Long = 0L
        var timeSrc: Int = StreamConstants.TIME_SRC_LOCAL_MONO
        var validMask: Int = 0
        /** 7 × 7 floats, laid out from [BODY_HEAD] to [BODY_WRIST_R]. */
        val pose = FloatArray(BODIES_PER_SAMPLE * FLOATS_PER_BODY)
        var found: Boolean = false

        fun isValid(bodyIndex: Int): Boolean = (validMask and (1 shl bodyIndex)) != 0
    }

    fun start() {
        if (!running.compareAndSet(false, true)) return
        writeSeq = 0L
        sampledCount = 0L
        wristValidL.set(0); wristValidR.set(0); wristInvalidL.set(0); wristInvalidR.set(0)
        lastWristReasonL = ""; lastWristReasonR = ""
        // ⚠ Always **create a new** fuser per session (reusing one drags the previous segment's position over)
        fuser = fuserFactory?.invoke()
        val t = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            loop()
        }, "PoseSampler")
        t.isDaemon = true
        thread = t
        t.start()
        StreamLog.i(
            "pose",
            "Shared pose sampler started hz=${StreamConstants.POSE_SAMPLE_HZ} cap=$cap " +
                "wristFusion=${if (fuser != null) "on (new instance)" else "⚠ off (all wrists invalid)"}",
        )
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        thread?.interrupt()
        thread = null
        StreamLog.i(
            "pose",
            "Shared pose sampler stopped sampled=$sampledCount wrist " +
                "L{valid=${wristValidL.get()} invalid=${wristInvalidL.get()}} " +
                "R{valid=${wristValidR.get()} invalid=${wristInvalidR.get()}}",
        )
    }

    val isRunning: Boolean get() = running.get()

    private fun loop() {
        val intervalNs = 1_000_000_000L / StreamConstants.POSE_SAMPLE_HZ.coerceIn(1, 400)
        var nextNs = System.nanoTime()
        while (running.get()) {
            val nowNs = System.nanoTime()
            if (nowNs < nextNs) {
                val sleepMs = (nextNs - nowNs) / 1_000_000L
                try {
                    if (sleepMs > 0) Thread.sleep(sleepMs) else Thread.sleep(0, 200_000)
                } catch (_: InterruptedException) {
                    return
                }
                continue
            }
            try {
                sampleOnce()
            } catch (t: Throwable) {
                // One failed read must not take the sampler thread down (the pose source may depend on a
                // system service that is briefly unavailable)
                StreamLog.periodic("pose.err", 2_000L, "pose") {
                    "Sample read failed: ${t.javaClass.simpleName}: ${t.message}"
                }
            }
            nextNs += intervalNs
            if (nextNs < nowNs) nextNs = nowNs + intervalNs
        }
    }

    private fun sampleOnce() {
        // ⚠ Read bootNs first: it is the fuser's timestamp source
        val bootNs = SystemClock.elapsedRealtimeNanos()
        val stamp = timeSource.stampNow()
        val frame = provider.readRoleFrame()

        val seq = writeSeq
        val slot = (seq % cap).toInt()
        val base = slot * BODIES_PER_SAMPLE * FLOATS_PER_BODY

        var mask = 0
        writeBody(base, BODY_HEAD, frame.headset)
        if (frame.headOk) mask = mask or (1 shl BODY_HEAD)

        for (i in 0 until 4) {
            val p = frame.trackers.getOrNull(i)
            val bodyIndex = BODY_TRACKER_LA + i
            if (p != null) {
                writeBody(base, bodyIndex, p)
                if (frame.trackerOk.getOrElse(i) { false }) mask = mask or (1 shl bodyIndex)
            } else {
                writeZeroBody(base, bodyIndex)
            }
        }

        // ── Online wrist fusion: computed exactly once per sample ──
        val f = fuser
        if (f != null) {
            val tMs = bootNs / 1_000_000.0 // monotonic clock in ms (timestamps must never go backwards)
            val out = f.update(
                tMs,
                validOrNull(frame.headset, frame.headOk),
                validOrNull(frame.trackers.getOrNull(0), frame.trackerOk.getOrElse(0) { false }),
                validOrNull(frame.trackers.getOrNull(1), frame.trackerOk.getOrElse(1) { false }),
                validOrNull(frame.trackers.getOrNull(2), frame.trackerOk.getOrElse(2) { false }),
                validOrNull(frame.trackers.getOrNull(3), frame.trackerOk.getOrElse(3) { false }),
            )
            if (writeWrist(base, BODY_WRIST_L, out.left)) {
                mask = mask or (1 shl BODY_WRIST_L)
                wristValidL.incrementAndGet()
            } else {
                wristInvalidL.incrementAndGet()
                lastWristReasonL = out.left.reason
            }
            if (writeWrist(base, BODY_WRIST_R, out.right)) {
                mask = mask or (1 shl BODY_WRIST_R)
                wristValidR.incrementAndGet()
            } else {
                wristInvalidR.incrementAndGet()
                lastWristReasonR = out.right.reason
            }
        } else {
            writeZeroBody(base, BODY_WRIST_L)
            writeZeroBody(base, BODY_WRIST_R)
        }

        tsRing[slot] = stamp.tsNs
        timeSrcRing[slot] = stamp.timeSrc
        validRing[slot] = mask
        // ⚠ Publication order: increment only after the slot is fully written; readers rely on this for visibility.
        writeSeq = seq + 1
        sampledCount = seq + 1
        if (seq == 0L) {
            StreamLog.i(
                "pose",
                "✅ First pose sample in ring headOk=${frame.headOk} " +
                    "trackerOk=${frame.trackerOk.joinToString(",")} " +
                    "tsNs=${stamp.tsNs} timeSrc=${stamp.timeSrc}",
            )
        }
        StreamLog.periodic("pose.stat", 5_000L, "pose") {
            "sampled=$sampledCount wrist L{valid=${wristValidL.get()} invalid=${wristInvalidL.get()} " +
                "lastReason=${lastWristReasonL.ifEmpty { "-" }}} " +
                "R{valid=${wristValidR.get()} invalid=${wristInvalidR.get()} " +
                "lastReason=${lastWristReasonR.ifEmpty { "-" }}}"
        }
    }

    /**
     * Source pose → fuser input.
     *
     * ⚠ A lost body must be passed as null: `ok=false` or an all-zero quaternion both become null.
     * ⚠ No handedness conversion: the pose source is expected to deliver the same right-handed frame
     *   the fuser was designed for.
     */
    private fun validOrNull(p: Pose?, ok: Boolean): Pose? {
        if (p == null || !ok) return null
        val n2 = p.qx * p.qx + p.qy * p.qy + p.qz * p.qz + p.qw * p.qw
        if (!(n2 > 1e-12) || !n2.isFinite()) return null
        return p
    }

    /** @return true = wrist valid and written; false = invalid (writes 7 zeros, same as a lost marker). */
    private fun writeWrist(base: Int, bodyIndex: Int, h: WristOutput): Boolean {
        if (!h.valid) {
            writeZeroBody(base, bodyIndex)
            return false
        }
        val o = base + bodyIndex * FLOATS_PER_BODY
        poseRing[o + 0] = h.qx.toFloat()
        poseRing[o + 1] = h.qy.toFloat()
        poseRing[o + 2] = h.qz.toFloat()
        poseRing[o + 3] = h.qw.toFloat()
        poseRing[o + 4] = h.px.toFloat()
        poseRing[o + 5] = h.py.toFloat()
        poseRing[o + 6] = h.pz.toFloat()
        return true
    }

    private fun writeBody(base: Int, bodyIndex: Int, p: Pose) {
        val o = base + bodyIndex * FLOATS_PER_BODY
        poseRing[o + 0] = p.qx.toFloat()
        poseRing[o + 1] = p.qy.toFloat()
        poseRing[o + 2] = p.qz.toFloat()
        poseRing[o + 3] = p.qw.toFloat()
        poseRing[o + 4] = p.px.toFloat()
        poseRing[o + 5] = p.py.toFloat()
        poseRing[o + 6] = p.pz.toFloat()
    }

    private fun writeZeroBody(base: Int, bodyIndex: Int) {
        val o = base + bodyIndex * FLOATS_PER_BODY
        for (k in 0 until FLOATS_PER_BODY) poseRing[o + k] = 0f
    }

    // ── For batching: pick the entry closest to the frame timestamp ─────

    /**
     * Take the entry whose `ts` is **closest** to [frameTsNs].
     *
     * ⚠ The anchor is **this frame's timestamp**, not "when the frame arrived". Poses run at 200 Hz, so
     * 6–7 samples accumulate per frame; only the closest one gives the model the state at the same instant
     * as the image.
     *
     * @return writes into [out] and returns true; returns false while the ring is still empty.
     */
    fun findNearest(frameTsNs: Long, out: Snapshot): Boolean {
        val seq = writeSeq
        if (seq <= 0L) {
            out.found = false
            return false
        }
        val count = if (seq < cap) seq.toInt() else cap
        val newest = seq - 1

        var bestSlot = -1
        var bestDelta = Long.MAX_VALUE
        for (k in 0 until count) {
            val s = newest - k
            if (s < 0) break
            val slot = (s % cap).toInt()
            val d = Math.abs(tsRing[slot] - frameTsNs)
            if (d < bestDelta) {
                bestDelta = d
                bestSlot = slot
            }
        }
        if (bestSlot < 0) {
            out.found = false
            return false
        }
        fillFrom(bestSlot, out)
        return true
    }

    private fun fillFrom(slot: Int, out: Snapshot) {
        out.tsNs = tsRing[slot]
        out.timeSrc = timeSrcRing[slot]
        out.validMask = validRing[slot]
        System.arraycopy(
            poseRing,
            slot * BODIES_PER_SAMPLE * FLOATS_PER_BODY,
            out.pose,
            0,
            BODIES_PER_SAMPLE * FLOATS_PER_BODY,
        )
        out.found = true
    }
}
