package streaming

/**
 * Native entry point for the 224² observation transform (`stream_scale.cpp`).
 *
 * Lives in the shared native library `stream_native`; this object only declares its JNI functions.
 * ⚠ It is a **separate** full-range implementation. If the host already has an RGBA→YUV converter for its
 * full-resolution MP4 recording (typically BT.601 **limited** range), leave that one untouched — changing it
 * would alter the existing recordings.
 */
object NativeScaler {

    /**
     * Return code of [scalePinned]: the native library is unavailable (.so missing from the APK, ABI
     * mismatch, wrong symbol names).
     *
     * ⚠ Why this code exists: an `external fun` throws [UnsatisfiedLinkError] when the library is not
     * loaded, and the call chain of `StreamController.onSourceFrame` (capture callback → handler post) has
     * no catch — an uncaught `Error` **takes the whole process down**, the log stops mid-sentence, and on
     * site it looks like "it just quit" instead of "one hop failed".
     */
    const val RC_NATIVE_UNAVAILABLE: Int = -200

    @Volatile private var loadError: String? = null
    @Volatile private var loaded: Boolean = false

    init {
        try {
            System.loadLibrary("stream_native")
            loaded = true
        } catch (t: Throwable) {
            loadError = "${t.javaClass.simpleName}: ${t.message}"
            loaded = false
        }
    }

    /** Whether the native library is available. When false, [scalePinned] always returns [RC_NATIVE_UNAVAILABLE]. */
    fun isAvailable(): Boolean = loaded

    /** Why loading/calling failed (reported verbatim in logs); null when available. */
    fun loadErrorOrNull(): String? = loadError

    /**
     * Pad → bilinear scale → BT.601 **full range** RGB→YUV420.
     *
     * Padding and scaling are **fused**: sample coordinates live on the padded image, and rows/columns that
     * fall outside the content area read RGB(0,0,0) directly, so **no PADDED_WIDTH×PADDED_HEIGHT intermediate
     * buffer is allocated**. The result is identical to "pad first, then scale".
     *
     * @param rgba        source RGBA (the same pixels the full-resolution encoder reads, so orientation matches by construction)
     * @param rowStride   source row stride (bytes)
     * @param pixelStride source pixel stride (bytes, 4 for RGBA)
     * @param semiPlanar  true = NV12 (interleaved UV); false = I420 (separate U and V planes)
     * @return 0 on success; negative values are argument-validation failure codes (see the cpp file)
     */
    external fun padScaleRgbaToYuv420Full601(
        rgba: ByteArray,
        rgbaOffset: Int,
        rowStride: Int,
        pixelStride: Int,
        srcW: Int,
        srcH: Int,
        padLeft: Int,
        padTop: Int,
        paddedW: Int,
        paddedH: Int,
        outW: Int,
        outH: Int,
        yuvOut: ByteArray,
        semiPlanar: Boolean,
    ): Int

    /** Pad + scale only, output rgb24. For offline pixel-by-pixel self-checks; not on the streaming path. */
    external fun padScaleRgbaToRgb24(
        rgba: ByteArray,
        rgbaOffset: Int,
        rowStride: Int,
        pixelStride: Int,
        srcW: Int,
        srcH: Int,
        padLeft: Int,
        padTop: Int,
        paddedW: Int,
        paddedH: Int,
        outW: Int,
        outH: Int,
        rgbOut: ByteArray,
    ): Int

    /** Calls [padScaleRgbaToYuv420Full601] with the pinned constants from [StreamConstants]. */
    fun scalePinned(
        rgba: ByteArray,
        rowStride: Int,
        pixelStride: Int,
        srcW: Int,
        srcH: Int,
        yuvOut: ByteArray,
        semiPlanar: Boolean,
    ): Int {
        // The source must be exactly SRC_WIDTH×SRC_HEIGHT (1024×768); otherwise the padding is wrong, so reject outright instead of silently computing garbage.
        if (srcW != StreamConstants.SRC_WIDTH || srcH != StreamConstants.SRC_HEIGHT) return -100
        if (!loaded) return RC_NATIVE_UNAVAILABLE
        return try {
            padScaleRgbaToYuv420Full601(
                rgba = rgba,
                rgbaOffset = 0,
                rowStride = rowStride,
                pixelStride = pixelStride,
                srcW = srcW,
                srcH = srcH,
                padLeft = StreamConstants.PAD_LEFT,
                padTop = StreamConstants.PAD_TOP,
                paddedW = StreamConstants.PADDED_WIDTH,
                paddedH = StreamConstants.PADDED_HEIGHT,
                outW = StreamConstants.OUT_WIDTH,
                outH = StreamConstants.OUT_HEIGHT,
                yuvOut = yuvOut,
                semiPlanar = semiPlanar,
            )
        } catch (t: UnsatisfiedLinkError) {
            // The library loaded but the symbol is missing (stale .so, or a package rename broke the JNI function names)
            loaded = false
            loadError = "UnsatisfiedLinkError: ${t.message}"
            RC_NATIVE_UNAVAILABLE
        }
    }
}
