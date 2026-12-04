package streaming

import android.os.Handler
import android.os.HandlerThread
import android.os.Process
import android.os.SystemClock
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Top-level assembly of the streaming uplink: 224² branch → batching → bounded queue → WSS.
 *
 * **Gates** (headset side):
 * | Gate | Opens | Closes |
 * |---|---|---|
 * | Connection gate | at network-up ([startConnection]) | never — ending a recording does not disconnect |
 * | Stream gate | recording start ([setStreaming]`(true)`, or at T0 via [beginSession]) | [setStreaming]`(false)` from the host, or [endSession] as the backstop |
 *
 * **Thread split** (so we neither steal the encoder thread nor copy large buffers around):
 * - The source-dependent step (pad + scale + RGB→YUV) runs **on the capture callback thread** — the
 *   source buffer is reused and overwritten by the next frame, so it must not be held across threads;
 * - The output is only 224×224×1.5 = 73.5 KB and is handed to this class's `StreamPipe` thread for
 *   H.264 encoding + batching + enqueueing.
 *
 * ⚠ When streaming is disabled for a session the host must not call into this class at all, so the
 * regular recording path runs no new code.
 */
class StreamController(
    /** Shared timecode clock. Defaults to [NoTimecodeClock] (every timestamp falls back to the wall clock). */
    private val clock: StreamClock = NoTimecodeClock,
) {

    companion object {
        private const val SLOT_COUNT = 4
        private const val STALL_POLL_MS = 100L
    }

    /** Video stall callback (forwarded to the host UI to show a one-line notice). */
    fun interface StallListener {
        fun onVideoStall(sinceLastFrameMs: Long)
    }

    // ── Components ───────────────────────────────────────────────────────
    private val timeSource = StreamTimeSource(clock)
    private val encoder = Stream224Encoder()
    private var assembler: BatchAssembler? = null
    private var cloud: StreamCloudClient? = null
    private var poseSampler: PoseSampler? = null

    /**
     * The device's **real** `kit_id` in plain text (from [configure]).
     * Used for `register` and for the hash in batch header `0x0C`.
     * ⚠ The lazily created cloud client and assembler capture it on the first configure; changing
     * `kit_id` later only takes effect after an app restart (same as `deviceId`).
     */
    @Volatile private var kitIdLiteral: String = ""

    /** Thread waiting on the stream-gate phase gate (opens the gate at T0); interrupted by [endSession]. */
    @Volatile private var streamGateThread: Thread? = null

    /** After [endSession], the phase gate must not open the stream gate any more (guards against a late wake-up). */
    @Volatile private var allowStreamGateOpen = true

    private var pipeThread: HandlerThread? = null
    private var pipeHandler: Handler? = null
    private var stallThread: Thread? = null

    @Volatile var stallListener: StallListener? = null

    // ── Gates ────────────────────────────────────────────────────────────
    private val streamGate = AtomicBoolean(false)
    private val sessionActive = AtomicBoolean(false)

    /** Whether the stream gate is open. The camera capture callback checks this to decide whether to branch off a frame. */
    val isStreaming: Boolean get() = streamGate.get() && sessionActive.get()

    // ── YUV slot pool ────────────────────────────────────────────────────
    private class YuvSlot(size: Int) {
        enum class State { FREE, HELD }
        val state = AtomicReference(State.FREE)
        val yuv = ByteArray(size)
        var tsNs: Long = 0L
        var timeSrc: Int = StreamConstants.TIME_SRC_LOCAL_MONO
    }

    private var slots: Array<YuvSlot>? = null

    // ── Stats ────────────────────────────────────────────────────────────
    /** ⚠ `batch_seq` **increments once per frame**, not once per batch sent — it keeps advancing when batches are dropped locally. */
    private val batchSeq = AtomicInteger(0)
    private val framesIn = AtomicLong(0)
    private val framesScaled = AtomicLong(0)
    private val framesEncoded = AtomicLong(0)
    private val slotBusyDrops = AtomicLong(0)
    private val scaleErrors = AtomicLong(0)
    private val oversizeDrops = AtomicLong(0)

    @Volatile private var lastEncodeCompleteMs: Long = 0L
    @Volatile private var stallReported: Boolean = false

    private val poseSnapshot = PoseSampler.Snapshot()

    // ── Configuration and connection ─────────────────────────────────────

    /**
     * Configure cloud access and session identity. Comes from the network config pushed down by the host.
     *
     * ⚠ Credential hygiene: the random parts of `cloud_token` / `cloud_path` **never go into logs**.
     */
    fun configure(json: String?, deviceId: String, fwVer: String): Boolean {
        if (json.isNullOrBlank()) return false
        return try {
            val o = JSONObject(json)
            fun field(name: String): String? = o.optString(name, "").takeIf { it.isNotBlank() }
            val sid = o.optString("session_id", "")

            // ── Real kit_id in plain text (the cloud room name is the kit_id) ──
            // ⚠ The host has already validated it (empty / illegal characters / default placeholder never
            //   reach this point). Only trim here, never substitute a default — doing so would silently put
            //   this device into someone else's room.
            // ⚠ kit_id is not a credential; it may and must be logged — it is the only on-site clue when two kits collide.
            val kitIdPlain = o.optString("kit_id", "").trim()
            if (kitIdPlain.isEmpty()) {
                StreamLog.e(
                    "stream.cfg",
                    "⚠⚠ configure has no kit_id → register carries an empty value and is rejected by the cloud, and the batch header falls back to the fallback hash. " +
                        "The room name is the kit_id; check that the host's config includes it",
                )
            }
            // ⚠⚠ kit_id **changed value**: the cloud client and the assembler are created **once, lazily** (`?:`)
            //   and capture kit_id on the first configure; later configures do not update them.
            //   The device then stays in the **old** kit_id's room with the old header hash, while the host UI
            //   and logs show the new value — exactly the "everything looks fine but the data went to someone
            //   else's room" failure. Only an app restart fixes it, so shout about it right here.
            val prevKit = kitIdLiteral
            if (prevKit.isNotEmpty() && kitIdPlain.isNotEmpty() && prevKit != kitIdPlain) {
                StreamLog.e(
                    "stream.cfg",
                    "⚠⚠ kit_id changed (\"$prevKit\" → \"$kitIdPlain\") but the cloud client and the assembler are locked to the old value → " +
                        "this device is still in \"$prevKit\"'s room with the old header hash, while the host shows the new value. " +
                        "**Restart the app** to actually switch rooms",
                )
            }
            kitIdLiteral = kitIdPlain

            // ⚠ scheme: if the relay listens in plain text, a TLS handshake against that port fails at the TLS
            //   stage and **the cloud application layer sees nothing at all** — easily misread as "the cloud
            //   never received anything". Accepts "scheme":"ws"/"wss" or boolean "use_tls"; defaults to wss.
            val schemeStr = o.optString("scheme", "")
            val useTls = when {
                schemeStr.equals("ws", ignoreCase = true) -> false
                schemeStr.equals("wss", ignoreCase = true) -> true
                o.has("use_tls") -> o.optBoolean("use_tls", true)
                else -> true
            }
            val c = cloud ?: StreamCloudClient(deviceId, fwVer, kitIdPlain).also { cloud = it }
            val ok = c.configure(
                host = field("cloud_host"),
                path = field("cloud_path"),
                token = field("cloud_token"),
                sessionId = sid,
                useTls = useTls,
            )
            if (ok) {
                assembler = (assembler ?: BatchAssembler(deviceId, kitIdPlain)).also {
                    it.setSessionId(sid)
                    // episode_name does not exist yet at network-up (it is generated at recording start) →
                    // set 0 for now; beginStreaming passes the real one in via setEpisodeName.
                    it.setEpisodeName(null)
                }
                StreamLog.i(
                    "stream.cfg",
                    "Data plane configured cloud=${o.optString("cloud_host", "")}/<redacted> " +
                        "kit_id=${kitIdPlain.ifBlank { "(empty!)" }} " +
                        "deviceId=$deviceId fwVer=$fwVer session=${if (sid.isBlank()) "(empty)" else sid}",
                )
            } else {
                StreamLog.e("stream.cfg", "Data plane config rejected by the cloud client (incomplete) → nothing will be streamed")
            }
            ok
        } catch (t: Throwable) {
            StreamLog.e("stream.cfg", "configure threw: ${t.javaClass.simpleName} (invalid JSON?)")
            false
        }
    }

    /** Call once at network-up; the connection is then kept alive 24/7. Idempotent. */
    fun startConnection() {
        cloud?.start()
    }

    fun setSessionId(sessionId: String?) {
        cloud?.setSessionId(sessionId)
        assembler?.setSessionId(sessionId)
    }

    /**
     * Set this episode's readable name `yyyyMMdd_HHmmss_SSS` (UTC+8); encoded into batch header `0x2C`.
     * Generated at recording start and reused for the whole episode.
     */
    fun setEpisodeName(episodeName: String?) {
        assembler?.setEpisodeName(episodeName)
    }

    // ── Session (recording start with streaming enabled → recording end) ──

    /**
     * Open a streaming session. The camera is already capturing at this point, but **nothing is written to disk**.
     *
     * @param sampler the **shared pose sampler** (owned by the host recording controller and already
     *   started during warm-up). ⚠ This class only reads it and **does not start or stop it** — it is
     *   shared with other consumers, and wrist fusion runs only once per sample (see [PoseSampler]).
     * @param cameraSourceRealtime whether the camera `SENSOR_TIMESTAMP` source is REALTIME
     * @param streamGateT0UnixMs absolute timecode-domain moment at which the stream gate opens (the T0
     *   issued with recording start). >0 → camera and sampler warm up with the gate closed, and the phase
     *   gate opens it at T0; <=0 → open immediately (local / bring-up fallback).
     */
    fun beginSession(
        sampler: PoseSampler,
        cameraSourceRealtime: Boolean,
        streamGateT0UnixMs: Long,
    ): Boolean {
        // ⚠ New session: clear once/periodic state so every "first time here" is visible again
        StreamLog.resetSession()
        StreamLog.i(
            "stream.begin",
            "beginSession enter cameraSourceRealtime=$cameraSourceRealtime " +
                "streamGate=${streamGate.get()}",
        )
        if (!sessionActive.compareAndSet(false, true)) {
            StreamLog.w("stream.begin", "beginSession no-op: session already active")
            return true
        }
        if (assembler == null || cloud == null) {
            StreamLog.e(
                "stream.begin",
                "beginSession rejected: not configured yet (assembler=${assembler != null} " +
                    "cloud=${cloud != null}) → sessionActive reset to false, nothing will be streamed",
            )
            sessionActive.set(false)
            return false
        }

        timeSource.remeasure()
        timeSource.setCameraSourceRealtime(cameraSourceRealtime)
        cloud?.setTimeSrcLabel(clock.isLocked)

        if (!encoder.configure()) {
            // ⚠⚠ This is the hardest-to-spot break in "connected to the cloud but no batch is ever sent":
            //    sessionActive falls back to false → isStreaming is always false → the 224² branch in the
            //    capture callback never runs, and nothing else warns about it afterwards.
            StreamLog.e(
                "stream.begin",
                "❌ beginSession rejected: 224² encoder configure failed → nothing will be streamed this session. " +
                    "See the preceding enc.cfg line for the cause",
            )
            sessionActive.set(false)
            return false
        }

        slots = Array(SLOT_COUNT) { YuvSlot(encoder.yuvBufferBytes) }
        batchSeq.set(0)
        framesIn.set(0); framesScaled.set(0); framesEncoded.set(0)
        slotBusyDrops.set(0); scaleErrors.set(0); oversizeDrops.set(0)
        lastEncodeCompleteMs = SystemClock.elapsedRealtime()
        stallReported = false

        val ht = HandlerThread("StreamPipe").apply { start() }
        pipeThread = ht
        pipeHandler = Handler(ht.looper)
        try {
            Process.setThreadPriority(ht.threadId, Process.THREAD_PRIORITY_URGENT_DISPLAY)
        } catch (_: Throwable) {
        }

        // ⚠ Do not create a sampler here: use the host's shared sampler (shared by all consumers, fusion runs once)
        poseSampler = sampler
        if (!sampler.isRunning) {
            StreamLog.e("stream.begin", "⚠ Shared pose sampler is not running; slots #1/#2 will have no data")
        }
        startStallWatchdog()

        StreamLog.i(
            "stream.begin",
            "✅ Session open ${encoder.diagnostics()} src=" +
                "${StreamConstants.SRC_WIDTH}x${StreamConstants.SRC_HEIGHT} " +
                "pad=${StreamConstants.PAD_TOP}/${StreamConstants.PAD_BOTTOM} " +
                "out=${StreamConstants.OUT_WIDTH}x${StreamConstants.OUT_HEIGHT} " +
                "cameraTs=${timeSource.cameraTimestampSourceName()} " +
                "slots=$SLOT_COUNT isStreaming=$isStreaming",
        )
        armStreamGate(streamGateT0UnixMs)
        return true
    }

    /**
     * Hook the stream gate to the timecode phase gate: the gate opens only at T0 (absolute timecode-domain
     * time). During warm-up (the countdown) the camera runs but **nothing goes to the cloud**, so frames
     * from before the task starts never reach the model. `t0<=0` (no T0 in local / bring-up runs) → open
     * immediately as a fallback. A dedicated thread blocks on the wait; [endSession] interrupts it and
     * forbids it from opening the gate.
     */
    private fun armStreamGate(t0UnixMs: Long) {
        allowStreamGateOpen = true
        if (t0UnixMs <= 0L) {
            StreamLog.i("stream.gate", "No T0, opening the stream gate now (local/bring-up fallback)")
            setStreaming(true)
            return
        }
        val targetUs = t0UnixMs * 1000L
        val t = Thread({
            val degraded = clock.awaitUnified(targetUs)
            if (allowStreamGateOpen && sessionActive.get()) {
                StreamLog.i("stream.gate", "T0 reached, opening the stream gate t0_unix_ms=$t0UnixMs degraded=$degraded")
                setStreaming(true)
            } else {
                StreamLog.w(
                    "stream.gate",
                    "T0 reached but the session has ended, not opening the stream gate (allow=$allowStreamGateOpen active=${sessionActive.get()})",
                )
            }
        }, "StreamGate").apply { isDaemon = true }
        streamGateThread = t
        t.start()
        StreamLog.i("stream.gate", "Stream gate armed on the phase gate: opens at T0=$t0UnixMs (timecode domain); nothing is uploaded during warm-up")
    }

    /** Stream gate. The host may close it early (before [endSession]) when it no longer wants frames uploaded. */
    fun setStreaming(enable: Boolean) {
        val prev = streamGate.getAndSet(enable)
        if (prev != enable) {
            lastEncodeCompleteMs = SystemClock.elapsedRealtime()
            stallReported = false
            // ⚠ isStreaming = stream gate && session active. If sessionActive is still false when the gate
            //   opens (beginSession is asynchronous, and opening the gate before the session is a normal
            //   order on the host side), this line shows isStreaming=false — it only turns true after the
            //   ✅ line from stream.begin.
            StreamLog.i(
                "stream.gate",
                "Stream gate ${if (enable) "OPEN" else "CLOSE"} " +
                    "sessionActive=${sessionActive.get()} isStreaming=$isStreaming",
            )
        } else {
            StreamLog.i("stream.gate", "Stream gate set to ${enable} again (no change)")
        }
    }

    /** Recording end: close the stream gate, stop the encoder. ⚠ **Does not disconnect.** */
    fun endSession() {
        streamGate.set(false)
        allowStreamGateOpen = false
        streamGateThread?.interrupt()
        streamGateThread = null
        if (!sessionActive.compareAndSet(true, false)) return

        stallThread?.interrupt()
        stallThread = null
        // ⚠ Do not stop it: the shared sampler is owned by the host (other consumers may still be using it)
        poseSampler = null

        pipeHandler = null
        pipeThread?.quitSafely()
        pipeThread = null

        encoder.release()
        slots = null
        StreamLog.i(
            "stream.end",
            "Session ended framesIn=${framesIn.get()} scaled=${framesScaled.get()} " +
                "encoded=${framesEncoded.get()} batchSeq=${batchSeq.get()} " +
                "slotBusy=${slotBusyDrops.get()} scaleErr=${scaleErrors.get()} " +
                "oversize=${oversizeDrops.get()} cloud=${cloud?.diagnosticsJson()}",
        )
    }

    // ── Capture callback entry point ─────────────────────────────────────

    /**
     * Called from the camera capture callback, **reading the same pixels as the full-resolution encoder**.
     *
     * ⚠ This is how orientation is solved: every capture path passes a buffer with the same orientation as
     * the locally recorded MP4, so **no `flip_vertical` constant is needed** and "only the 224² stream is
     * upside down" cannot happen. It can be checked by eye against the MP4.
     *
     * Pad + scale + RGB→YUV run on the caller's thread (the source buffer is reused and must not be held
     * across threads); the 73.5 KB result is then handed to the pipe thread.
     */
    fun onSourceFrame(
        rgba: ByteArray,
        rowStride: Int,
        pixelStride: Int,
        srcW: Int,
        srcH: Int,
        sensorTsNs: Long,
    ) {
        if (!isStreaming) {
            // ⚠ Capture is running but the gate is closed — when "the camera has frames but the cloud has
            //   no data", this line narrows the problem down to the gate
            StreamLog.periodic("stream.in.gated", 2_000L, "stream.in") {
                "Source frame arrived but isStreaming=false (gate=${streamGate.get()} " +
                    "sessionActive=${sessionActive.get()}) → the 224² branch is skipped"
            }
            return
        }
        val pool = slots ?: return
        val nIn = framesIn.incrementAndGet()
        if (nIn == 1L) {
            StreamLog.i(
                "stream.in",
                "✅ First source frame entered the 224² branch src=${srcW}x$srcH rowStride=$rowStride " +
                    "pixelStride=$pixelStride sensorTsNs=$sensorTsNs",
            )
        }
        StreamLog.periodic("stream.in.stat", 2_000L, "stream.in") {
            "Counters in=$nIn scaled=${framesScaled.get()} encoded=${framesEncoded.get()} " +
                "slotBusy=${slotBusyDrops.get()} scaleErr=${scaleErrors.get()} " +
                "oversize=${oversizeDrops.get()} batchSeq=${batchSeq.get()}"
        }

        val slot = acquireSlot(pool)
        if (slot == null) {
            slotBusyDrops.incrementAndGet()
            StreamLog.periodic("stream.in.busy", 2_000L, "stream.in") {
                "$SLOT_COUNT YUV slots all busy, dropping frame slotBusy=${slotBusyDrops.get()} " +
                    "— encoding or sending cannot keep up with capture"
            }
            return
        }

        val rc = NativeScaler.scalePinned(
            rgba = rgba,
            rowStride = rowStride,
            pixelStride = pixelStride,
            srcW = srcW,
            srcH = srcH,
            yuvOut = slot.yuv,
            semiPlanar = encoder.semiPlanar,
        )
        if (rc != 0) {
            slot.state.set(YuvSlot.State.FREE)
            if (scaleErrors.incrementAndGet() == 1L) {
                // Warn only the first time: a source size mismatch (rc = -100) means the constant table does
                // not match the actual capture. That is not a transient error, so repeating it is pointless.
                StreamLog.e(
                    "stream.scale",
                    "❌ Pad+scale failed rc=$rc src=${srcW}x$srcH " +
                        "(constants expect ${StreamConstants.SRC_WIDTH}x${StreamConstants.SRC_HEIGHT})" +
                        (if (rc == -100) " → source size does not match the pinned constants; no batch will be produced this session" else "") +
                        (if (rc == NativeScaler.RC_NATIVE_UNAVAILABLE) {
                            " → native library unavailable: ${NativeScaler.loadErrorOrNull() ?: "unknown"}"
                        } else {
                            ""
                        }),
                )
            }
            return
        }
        val nScaled = framesScaled.incrementAndGet()
        if (nScaled == 1L) {
            StreamLog.i(
                "stream.scale",
                "✅ First frame padded and scaled → 224x224 ${if (encoder.semiPlanar) "NV12" else "I420"}",
            )
        }

        val stamp = timeSource.stampForSensorTs(sensorTsNs)
        slot.tsNs = stamp.tsNs
        slot.timeSrc = stamp.timeSrc

        val h = pipeHandler
        if (h == null) {
            slot.state.set(YuvSlot.State.FREE)
            StreamLog.periodic("stream.in.nopipe", 2_000L, "stream.in") {
                "pipeHandler is null, the frame cannot reach the encoder thread (session not open or already ended)"
            }
            return
        }
        if (!h.post { encodeAndSend(slot) }) {
            slot.state.set(YuvSlot.State.FREE)
            StreamLog.periodic("stream.in.postfail", 2_000L, "stream.in") {
                "Failed to post to the StreamPipe thread (looper has quit)"
            }
        }
    }

    private fun acquireSlot(pool: Array<YuvSlot>): YuvSlot? {
        for (s in pool) {
            if (s.state.compareAndSet(YuvSlot.State.FREE, YuvSlot.State.HELD)) return s
        }
        return null
    }

    /** Pipe thread: H.264 encode → batch → enqueue. */
    private fun encodeAndSend(slot: YuvSlot) {
        try {
            if (!isStreaming) return
            val asm = assembler ?: return
            val c = cloud ?: return
            StreamLog.once("stream.pipe.first", "stream.pipe", "✅ First frame entered the StreamPipe thread (encode + batch)")

            // ⚠ batch_seq increments once per frame (it keeps advancing when batches are dropped locally —
            //   a gap in the sequence on the cloud side is the only trace of a local drop)
            val seq = batchSeq.getAndIncrement()
            val ptsUs = slot.tsNs / 1000L

            encoder.encode(slot.yuv, ptsUs) { data, offset, length ->
                asm.begin()

                StreamLog.once(
                    "stream.enc.firstnal",
                    "stream.enc",
                    "✅ Encoder produced the first NAL length=$length (H.264 all-intra + SPS/PPS on every frame)",
                )
                if (!asm.putVideo(data, offset, length)) {
                    oversizeDrops.incrementAndGet()
                    StreamLog.periodic("stream.asm.oversize", 2_000L, "stream.asm") {
                        "Batch exceeds the ${StreamConstants.MAX_BATCH_BYTES}-byte cap, dropping the whole batch " +
                            "seq=$seq nal=$length oversize=${oversizeDrops.get()}"
                    }
                    return@encode
                }

                // #1 / #2: take the sample whose ts is closest to **this frame's ts**
                val ps = poseSampler
                val got = ps != null && ps.findNearest(slot.tsNs, poseSnapshot)
                if (got) {
                    if (!asm.putHeadPose(poseSnapshot)) {
                        asm.putInvalidNow(StreamConstants.SLOT_HEAD_POSE, StreamConstants.REASON_STALE)
                    }
                    if (!asm.putTrackers(poseSnapshot)) {
                        asm.putInvalidNow(StreamConstants.SLOT_TRACKER, StreamConstants.REASON_STALE)
                    }
                } else {
                    // No sample in the ring yet (first few ms after the gate opens) → status = 2 + reason code
                    asm.putInvalidNow(StreamConstants.SLOT_HEAD_POSE, StreamConstants.REASON_SERVICE_NOT_READY)
                    asm.putInvalidNow(StreamConstants.SLOT_TRACKER, StreamConstants.REASON_SERVICE_NOT_READY)
                    // ⚠ Normal for the first few ms after the gate opens; if it persists, the pose sampler thread
                    //   is not producing samples (slots #1/#2 are all status=2)
                    StreamLog.periodic("stream.asm.nopose", 2_000L, "stream.asm") {
                        "No pose sample available, slots #1/#2 set to status=2(service_not_ready) " +
                            "poseSampled=${poseSampler?.sampledCount ?: -1L}"
                    }
                }

                // #3 / #4: the headset has no such hardware — `payload_len = 0`, but the 12-byte slot header is still sent
                asm.putNoHardware(StreamConstants.SLOT_ESKIN)
                asm.putNoHardware(StreamConstants.SLOT_GRIPPER)

                val len = asm.finish(seq, slot.tsNs, slot.timeSrc)
                val out = asm.copyOut(len)

                // The only length assertion allowed: the structural equation (never compare against a fixed number)
                if (!BatchAssembler.selfCheckLength(out, len)) {
                    StreamLog.e(
                        "stream.asm",
                        "❌ Structural length check failed seq=$seq len=$len (124 + Σpayload_len ≠ frame length) → batch not sent",
                    )
                    return@encode
                }

                c.enqueue(out)
                val nEnc = framesEncoded.incrementAndGet()
                if (nEnc == 1L) {
                    StreamLog.i(
                        "stream.asm",
                        "✅ First batch assembled and enqueued seq=$seq totalBytes=$len video=$length " +
                            "pose=${if (got) "ok" else "invalid"} tsNs=${slot.tsNs} timeSrc=${slot.timeSrc}",
                    )
                }
                lastEncodeCompleteMs = SystemClock.elapsedRealtime()
                stallReported = false
            }
        } catch (t: Throwable) {
            // ⚠ Must be caught here: an uncaught exception on the pipe thread takes the whole process down,
            //   and the log would just stop at this point
            StreamLog.periodic("stream.pipe.err", 2_000L, "stream.pipe") {
                "Encode/batch threw: ${t.javaClass.simpleName}: ${t.message}"
            }
        } finally {
            slot.state.set(YuvSlot.State.FREE)
        }
    }

    // ── Video stall detection (minimal version; ⚠ only the headset does this) ──

    /**
     * While the stream gate is open, if more than [StreamConstants.VIDEO_STALL_ALERT_MS] passes since the
     * last 224² frame finished encoding → ① write one local log line ② call back to the host to show a
     * one-line notice on screen.
     *
     * ⚠ Nothing is sent to the cloud or the master controller, **no voice prompt**, no throttling.
     *
     * Why it must stay: batches are triggered by video frames, so if the camera or the encoder stalls,
     * **not a single batch is sent** — yet the WS connection stays open (there is no heartbeat to fail),
     * the cloud has no monitoring, and the session produces nothing. A dead camera would waste the whole
     * session and look exactly like "nothing unusual happened this time".
     */
    private fun startStallWatchdog() {
        stallThread?.interrupt()
        val t = Thread({
            while (sessionActive.get()) {
                try {
                    Thread.sleep(STALL_POLL_MS)
                } catch (_: InterruptedException) {
                    return@Thread
                }
                if (!streamGate.get()) continue
                val since = SystemClock.elapsedRealtime() - lastEncodeCompleteMs
                if (since > StreamConstants.VIDEO_STALL_ALERT_MS && !stallReported) {
                    stallReported = true
                    StreamLog.w(
                        "stream.stall",
                        "⚠ Video stalled: ${since}ms since the last 224² frame was encoded " +
                            "(in=${framesIn.get()} scaled=${framesScaled.get()} " +
                            "encoded=${framesEncoded.get()})",
                    )
                    try {
                        stallListener?.onVideoStall(since)
                    } catch (_: Throwable) {
                    }
                }
            }
        }, "StreamStall")
        t.isDaemon = true
        stallThread = t
        t.start()
    }

    // ── Diagnostics ──────────────────────────────────────────────────────

    /** Everything needed for bring-up observability. ⚠ Contains no token and no random path segment. */
    fun snapshotJson(): String = try {
        JSONObject()
            .put("session_active", sessionActive.get())
            .put("streaming", isStreaming)
            .put("batch_seq", batchSeq.get())
            .put("frames_in", framesIn.get())
            .put("frames_scaled", framesScaled.get())
            .put("frames_encoded", framesEncoded.get())
            .put("slot_busy_drops", slotBusyDrops.get())
            .put("scale_errors", scaleErrors.get())
            .put("oversize_drops", oversizeDrops.get())
            .put("pose_sampled", poseSampler?.sampledCount ?: 0L)
            .put("encoder", encoder.diagnostics())
            .put("rate_control", encoder.actualRateControl)
            .put("saw_wall_fallback", timeSource.sawWallFallback())
            .put("cloud", cloud?.diagnosticsJson() ?: JSONObject())
            .toString()
    } catch (t: Throwable) {
        "{\"error\":\"${t.javaClass.simpleName}\"}"
    }

    /** The rate control actually in effect, for the segment metadata. */
    fun actualRateControl(): String = encoder.actualRateControl
}
