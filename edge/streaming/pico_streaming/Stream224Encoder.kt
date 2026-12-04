package streaming

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.Build
import java.util.Locale

/**
 * A second `MediaCodec` instance for the 224² branch: H.264 all-intra, fixed QP, **raw Annex-B output, no muxer**.
 *
 * Three implementation points that follow directly from the spec:
 *
 * **① Fixed QP = 26, not CRF.** `MediaCodec` has no CRF knob; the gripper devices use MPP `fixqp qp-init=26`.
 * Here we use `BITRATE_MODE_CQ` + `KEY_VIDEO_QP_I_MIN = KEY_VIDEO_QP_I_MAX = 26` (introduced in **API 30**).
 * ⚠ "No error" does not mean "in effect" — the only ways to verify are parsing the actual QP from the slice
 * headers, or comparing mean/P95 frame sizes against a reference x264 `--qp 26` encode. The mode actually
 * in effect is reported truthfully via [actualRateControl] and written into the segment metadata.
 *
 * **② SPS/PPS repeated on every frame.** `KEY_PREPEND_HEADER_TO_SYNC_FRAMES` (API 29+) is preferred;
 * if the vendor ignores that key, the cached csd is prepended to every frame **manually** — the spec
 * requires "every frame carries it", so vendor behaviour cannot be relied on.
 *
 * **③ ⚠ `KEY_COLOR_STANDARD` / `KEY_COLOR_RANGE` / `KEY_COLOR_TRANSFER` are deliberately not set.**
 * On the gripper devices the hardware encoder cannot write them into the SPS VUI. If only the headset wrote
 * them, a standard decoder would apply an extra expansion to the other stream using the H.264 default of
 * limited range — the two streams' pixel values would differ systematically **without any error**. Keeping
 * both bitstreams in the same shape (neither annotated) removes that divergence; the authoritative
 * declaration lives in the `color` block of the stream metadata, and decoders **must** interpret the stream
 * as full-range BT.601.
 */
class Stream224Encoder {

    companion object {
        private const val MIME = "video/avc"
        private const val FRAME_RATE = 30
        private const val DEQUEUE_INPUT_TIMEOUT_US = 8_000L

        /** AVC NAL types. */
        private const val NAL_SPS = 7
    }

    /** One encoded frame. [data] is a **reused buffer**; the consumer must use it immediately or copy it. */
    fun interface FrameSink {
        fun onEncoded(data: ByteArray, offset: Int, length: Int)
    }

    private var codec: MediaCodec? = null
    private var colorFormat: Int = 0

    /** csd (for AVC, `csd-0` holds the Annex-B SPS+PPS). */
    private var csd: ByteArray? = null

    /** Whether the vendor already prepends SPS to every sync frame — if so, do not prepend a second copy. */
    private var encoderPrependsHeader: Boolean = false

    /** Output assembly buffer (csd + frame). A small fraction of the batch cap, far larger than one 224² frame. */
    private var outBuf: ByteArray = ByteArray(64 * 1024)

    private val bufferInfo = MediaCodec.BufferInfo()

    /** Rate control actually in effect, reported truthfully in the segment metadata. */
    @Volatile var actualRateControl: String = "unconfigured"
        private set

    @Volatile var codecName: String = ""
        private set

    /** Required YUV input buffer size (w*h*3/2 for both NV12 and I420). */
    val yuvBufferBytes: Int =
        StreamConstants.OUT_WIDTH * StreamConstants.OUT_HEIGHT * 3 / 2

    /** true = NV12 (interleaved UV); false = I420. Determined by the colorFormat actually selected. */
    val semiPlanar: Boolean
        get() = colorFormat != MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar

    fun isConfigured(): Boolean = codec != null

    fun configure(): Boolean {
        if (codec != null) return true
        val info = selectEncoder() ?: run {
            StreamLog.e("enc.cfg", "❌ No AVC encoder found on this device")
            return false
        }
        val caps = info.getCapabilitiesForType(MIME)
        val cf = pickColorFormat(caps) ?: run {
            StreamLog.e("enc.cfg", "❌ Encoder ${info.name} does not support YUV420 input")
            return false
        }
        colorFormat = cf

        val fmt = MediaFormat.createVideoFormat(MIME, StreamConstants.OUT_WIDTH, StreamConstants.OUT_HEIGHT).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, cf)
            setInteger(MediaFormat.KEY_FRAME_RATE, FRAME_RATE)
            // keyint = 1: every frame is an I-frame — no inter prediction, no GOP.
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 0)
            // Repeat SPS/PPS on every frame (API 29+). If the vendor ignores it, the manual prepend in ② covers it.
            setInteger(MediaFormat.KEY_PREPEND_HEADER_TO_SYNC_FRAMES, 1)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
                setInteger(MediaFormat.KEY_LATENCY, 0)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                setInteger(MediaFormat.KEY_PRIORITY, 0)
            }
        }

        actualRateControl = applyRateControl(fmt, caps)

        return try {
            val c = MediaCodec.createByCodecName(info.name)
            c.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            c.start()
            codec = c
            codecName = info.name
            encoderPrependsHeader = false
            csd = null
            StreamLog.i(
                "enc.cfg",
                "✅ 224² encoder ready codec=${info.name} color=$cf size=" +
                    "${StreamConstants.OUT_WIDTH}x${StreamConstants.OUT_HEIGHT} rc=$actualRateControl " +
                    "(VUI color keys deliberately unset)",
            )
            true
        } catch (t: Throwable) {
            // ⚠ A configure/start failure of the second hardware encoder instance (the full-resolution one
            //   already holds one) is a prime suspect for "connected to the cloud but no batch is ever sent" —
            //   report the exception verbatim.
            StreamLog.e(
                "enc.cfg",
                "❌ 224² encoder configure/start failed codec=${info.name} rc=$actualRateControl " +
                    "err=${t.javaClass.simpleName}: ${t.message} " +
                    "(two concurrent hardware AVC instances? CQ/QP keys rejected by the vendor?)",
            )
            releaseQuietly()
            false
        }
    }

    /**
     * Configure rate control and return **which variant was actually applied** (for the segment metadata).
     *
     * ⚠ Do not pretend this equals `crf = 26`: CQ with a pinned QP is the closest match to the gripper
     * devices' `fixqp`, but below API 30, or when the vendor ignores the QP keys, we can only fall back to
     * VBR — the data distribution then differs from fixed QP, and the dataset must be able to tell the two
     * apart afterwards.
     */
    private fun applyRateControl(fmt: MediaFormat, caps: MediaCodecInfo.CodecCapabilities): String {
        val qp = StreamConstants.FIXED_QP
        val encCaps = caps.encoderCapabilities
        val cqSupported = try {
            encCaps != null && encCaps.isBitrateModeSupported(
                MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ,
            )
        } catch (_: Throwable) {
            false
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && cqSupported) {
            fmt.setInteger(
                MediaFormat.KEY_BITRATE_MODE,
                MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CQ,
            )
            // Pin I/P/B to the same QP. With keyint=1 there are only I-frames; P/B are set too so that no
            // vendor implementation constrains the whole stream by the P-frame QP range.
            fmt.setInteger(MediaFormat.KEY_VIDEO_QP_I_MIN, qp)
            fmt.setInteger(MediaFormat.KEY_VIDEO_QP_I_MAX, qp)
            fmt.setInteger(MediaFormat.KEY_VIDEO_QP_P_MIN, qp)
            fmt.setInteger(MediaFormat.KEY_VIDEO_QP_P_MAX, qp)
            fmt.setInteger(MediaFormat.KEY_VIDEO_QP_B_MIN, qp)
            fmt.setInteger(MediaFormat.KEY_VIDEO_QP_B_MAX, qp)
            return "fixed_qp(qp=$qp, cq, KEY_VIDEO_QP_I_MIN/MAX)"
        }

        // ── Fallback: VBR + conservative target bitrate ─────────────────
        if (encCaps != null) {
            try {
                if (encCaps.isBitrateModeSupported(MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)) {
                    fmt.setInteger(
                        MediaFormat.KEY_BITRATE_MODE,
                        MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR,
                    )
                }
            } catch (_: Throwable) {
            }
        }
        fmt.setInteger(MediaFormat.KEY_BIT_RATE, StreamConstants.FALLBACK_VBR_BITRATE)
        val why = if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) {
            "sdk<30"
        } else {
            "cq_unsupported"
        }
        StreamLog.w(
            "enc.cfg",
            "Fixed QP unavailable ($why) → falling back to VBR ${StreamConstants.FALLBACK_VBR_BITRATE}bps (recorded in segment metadata)",
        )
        return "vbr(${StreamConstants.FALLBACK_VBR_BITRATE}, degraded:$why)"
    }

    /**
     * Feed one YUV frame and hand the encoded result to [sink].
     *
     * Called on the batching thread; independent of the full-resolution encoder (two separate `MediaCodec` instances).
     *
     * @return true = at least one encoded frame was produced for this input
     */
    fun encode(yuv: ByteArray, ptsUs: Long, sink: FrameSink): Boolean {
        val c = codec ?: return false
        try {
            var idx = c.dequeueInputBuffer(0)
            if (idx < 0) idx = c.dequeueInputBuffer(DEQUEUE_INPUT_TIMEOUT_US)
            if (idx < 0) {
                StreamLog.periodic("enc.noinput", 2_000L, "enc") {
                    "No input buffer, dropping frame pts=$ptsUs (encoder is falling behind)"
                }
                return false
            }
            val input = c.getInputBuffer(idx) ?: return false
            input.clear()
            input.put(yuv, 0, yuvBufferBytes)
            c.queueInputBuffer(idx, 0, yuvBufferBytes, ptsUs, 0)
        } catch (t: Throwable) {
            StreamLog.periodic("enc.queuefail", 2_000L, "enc") {
                "queueInputBuffer failed: ${t.javaClass.simpleName}: ${t.message}"
            }
            return false
        }
        return drain(sink)
    }

    private fun drain(sink: FrameSink): Boolean {
        val c = codec ?: return false
        var produced = false
        while (true) {
            val outIndex = try {
                c.dequeueOutputBuffer(bufferInfo, 0)
            } catch (t: Throwable) {
                StreamLog.periodic("enc.dequeuefail", 2_000L, "enc") {
                    "dequeueOutputBuffer failed: ${t.javaClass.simpleName}: ${t.message}"
                }
                return produced
            }
            when {
                outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> return produced
                outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    // The csd may also arrive here (instead of as a CODEC_CONFIG buffer)
                    captureCsdFromFormat(c)
                }
                outIndex >= 0 -> {
                    val buf = c.getOutputBuffer(outIndex)
                    if (buf != null && bufferInfo.size > 0) {
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                            // This is csd, not a picture: cache it and do not pass it on
                            val h = ByteArray(bufferInfo.size)
                            buf.position(bufferInfo.offset)
                            buf.limit(bufferInfo.offset + bufferInfo.size)
                            buf.get(h)
                            csd = h
                            StreamLog.i("enc", "Captured csd ${h.size}B (SPS+PPS, prepended to every frame)")
                        } else {
                            emit(buf, bufferInfo.offset, bufferInfo.size, sink)
                            produced = true
                        }
                    }
                    try {
                        c.releaseOutputBuffer(outIndex, false)
                    } catch (_: Throwable) {
                    }
                }
            }
        }
    }

    private fun captureCsdFromFormat(c: MediaCodec) {
        if (csd != null) return
        try {
            val f = c.outputFormat
            val b0 = f.getByteBuffer("csd-0")
            val b1 = f.getByteBuffer("csd-1")
            val n0 = b0?.remaining() ?: 0
            val n1 = b1?.remaining() ?: 0
            if (n0 + n1 <= 0) return
            val h = ByteArray(n0 + n1)
            if (b0 != null) b0.get(h, 0, n0)
            if (b1 != null) b1.get(h, n0, n1)
            csd = h
            StreamLog.i("enc", "Captured csd from outputFormat ${h.size}B")
        } catch (_: Throwable) {
        }
    }

    /**
     * Send one frame out, prepending SPS/PPS when needed.
     *
     * ⚠ The spec requires **SPS/PPS on every frame** (a decoder joining mid-stream must be able to decode
     * immediately). If the vendor already prepends it (the first NAL is an SPS), do not add a second copy.
     */
    private fun emit(buf: java.nio.ByteBuffer, offset: Int, size: Int, sink: FrameSink) {
        buf.position(offset)
        buf.limit(offset + size)

        // Check whether the first NAL is an SPS (once it is seen, the conclusion sticks)
        val firstNal = peekFirstNalType(buf, offset, size)
        if (firstNal == NAL_SPS) encoderPrependsHeader = true

        val header = if (encoderPrependsHeader) null else csd
        val headerLen = header?.size ?: 0
        val total = headerLen + size
        if (outBuf.size < total) outBuf = ByteArray(total + 8 * 1024)

        if (header != null) System.arraycopy(header, 0, outBuf, 0, headerLen)
        buf.position(offset)
        buf.get(outBuf, headerLen, size)

        sink.onEncoded(outBuf, 0, total)
    }

    /** Read the type of the first Annex-B NAL; returns -1 if it cannot be read. */
    private fun peekFirstNalType(buf: java.nio.ByteBuffer, offset: Int, size: Int): Int {
        if (size < 5) return -1
        val p = buf.duplicate()
        p.position(offset)
        val b0 = p.get().toInt() and 0xFF
        val b1 = p.get().toInt() and 0xFF
        val b2 = p.get().toInt() and 0xFF
        return when {
            b0 == 0 && b1 == 0 && b2 == 1 -> (p.get().toInt() and 0x1F)
            b0 == 0 && b1 == 0 && b2 == 0 -> {
                val b3 = p.get().toInt() and 0xFF
                if (b3 == 1) (p.get().toInt() and 0x1F) else -1
            }
            else -> -1
        }
    }

    /** Diagnostic string for the controller snapshot. ⚠ Contains no credentials. */
    fun diagnostics(): String = String.format(
        Locale.US,
        "codec=%s rc=%s color=%s prependByEncoder=%b csd=%dB",
        codecName,
        actualRateControl,
        if (semiPlanar) "NV12" else "I420",
        encoderPrependsHeader,
        csd?.size ?: 0,
    )

    fun release() {
        releaseQuietly()
    }

    private fun releaseQuietly() {
        val c = codec ?: return
        codec = null
        try {
            c.stop()
        } catch (_: Throwable) {
        }
        try {
            c.release()
        } catch (_: Throwable) {
        }
        csd = null
        actualRateControl = "released"
        StreamLog.i("enc", "224² encoder released")
    }

    private fun selectEncoder(): MediaCodecInfo? {
        val all = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
        val encoders = all.filter { i ->
            i.isEncoder && i.supportedTypes.any { it.equals(MIME, ignoreCase = true) }
        }
        if (encoders.isEmpty()) return null
        fun isSoftware(name: String): Boolean {
            val l = name.lowercase(Locale.US)
            return l.contains("google") || l.contains("sw") ||
                l == "c2.android.avc.encoder" || l == "omx.google.h264.encoder"
        }
        // Same preference as the full-resolution encoder: hardware first. Whether two instances can run
        // concurrently must be verified on the actual device.
        return encoders.firstOrNull { !isSoftware(it.name) } ?: encoders.first()
    }

    private fun pickColorFormat(caps: MediaCodecInfo.CodecCapabilities): Int? {
        val supported = caps.colorFormats.toSet()
        return listOf(
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar,
            MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Planar,
        ).firstOrNull { it in supported }
    }
}
