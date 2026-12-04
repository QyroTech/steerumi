// 224² observation transform (pad → bilinear scale → BT.601 full-range RGB→YUV420)
//
// ⚠⚠ Every numeric detail in this file must match the gripper devices exactly.
// There is no runtime spec negotiation: every endpoint hard-codes the same literals. If any of them
// drifts, the cloud-side check `Σ payload_len + 124 == frame length` still passes, but the model receives
// a misdecoded image — no error, no crash, nothing in the logs.
//
// ⚠ This is a **separate** full-range implementation. Do not reuse or modify any existing limited-range
// RGBA→YUV converter that serves full-resolution MP4 recording; changing it would alter those recordings.

#include <jni.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

inline uint8_t clampToByte(int v) {
    return static_cast<uint8_t>(std::max(0, std::min(255, v)));
}

// The padding area is 0 (black in RGB). ⚠ Pad in the RGB domain: padding with 0 in YUV gives Y=0,U=0,V=0, which is dark green.
struct Rgb {
    int r, g, b;
};

// Read one pixel of the padded image. Outside the content area → pure black (0,0,0).
// px/py are coordinates in the **padded** image.
inline Rgb readPadded(
        const uint8_t *rgba,
        int rowStride,
        int pixelStride,
        int srcW,
        int srcH,
        int padLeft,
        int padTop,
        int px,
        int py) {
    const int sx = px - padLeft;
    const int sy = py - padTop;
    if (sx < 0 || sy < 0 || sx >= srcW || sy >= srcH) {
        return Rgb{0, 0, 0};
    }
    const uint8_t *p = rgba + static_cast<ptrdiff_t>(sy) * rowStride + static_cast<ptrdiff_t>(sx) * pixelStride;
    return Rgb{p[0], p[1], p[2]};
}

void padScaleToYuv420Full601Impl(
        const uint8_t *rgba,
        int rowStride,
        int pixelStride,
        int srcW,
        int srcH,
        int padLeft,
        int padTop,
        int paddedW,
        int paddedH,
        int outW,
        int outH,
        uint8_t *out,
        bool semiPlanar) {

    uint8_t *yPlane = out;
    uint8_t *uvBase = out + static_cast<ptrdiff_t>(outW) * outH;
    // I420: U plane first, then V plane; NV12: interleaved UV.
    uint8_t *uPlane = uvBase;
    uint8_t *vPlane = semiPlanar ? uvBase : (uvBase + static_cast<ptrdiff_t>(outW) * outH / 4);

    // ⚠ scale is given as an **integer pair** and computed in fp64 here. Never write it as a fixed decimal —
    // the true value 1024/224 = 32/7 repeats forever, and float on one side vs double on the other are not the same number.
    const double scaleX = static_cast<double>(paddedW) / static_cast<double>(outW);
    const double scaleY = static_cast<double>(paddedH) / static_cast<double>(outH);

    for (int oy = 0; oy < outH; ++oy) {
        // half-pixel centre: srcY = (oy+0.5)*scale − 0.5. ⚠ Not oy*scale.
        const double srcYd = (oy + 0.5) * scaleY - 0.5;
        int i0 = static_cast<int>(std::floor(srcYd));
        // With the current constants scale > 1, so i0 is never negative; the clamp is defensive only and does not change the result.
        if (i0 < 0) i0 = 0;
        int i1 = i0 + 1;
        if (i1 > paddedH - 1) i1 = paddedH - 1;
        // Weights in fp32 (a fixed-point approximation would introduce a systematic bias).
        const float wy = static_cast<float>(srcYd - static_cast<double>(i0));
        const float wy0 = 1.0f - wy;

        for (int ox = 0; ox < outW; ++ox) {
            const double srcXd = (ox + 0.5) * scaleX - 0.5;
            int j0 = static_cast<int>(std::floor(srcXd));
            if (j0 < 0) j0 = 0;
            int j1 = j0 + 1;
            if (j1 > paddedW - 1) j1 = paddedW - 1;
            const float wx = static_cast<float>(srcXd - static_cast<double>(j0));
            const float wx0 = 1.0f - wx;

            const Rgb p00 = readPadded(rgba, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j0, i0);
            const Rgb p01 = readPadded(rgba, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j1, i0);
            const Rgb p10 = readPadded(rgba, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j0, i1);
            const Rgb p11 = readPadded(rgba, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j1, i1);

            // Bilinear, antialiasing **off** (matches cv2.INTER_LINEAR / antialias=False on the training side).
            const float topR = static_cast<float>(p00.r) * wx0 + static_cast<float>(p01.r) * wx;
            const float topG = static_cast<float>(p00.g) * wx0 + static_cast<float>(p01.g) * wx;
            const float topB = static_cast<float>(p00.b) * wx0 + static_cast<float>(p01.b) * wx;
            const float botR = static_cast<float>(p10.r) * wx0 + static_cast<float>(p11.r) * wx;
            const float botG = static_cast<float>(p10.g) * wx0 + static_cast<float>(p11.g) * wx;
            const float botB = static_cast<float>(p10.b) * wx0 + static_cast<float>(p11.b) * wx;

            // Rounding: round-half-up. The difference is at most 1 LSB, far below QP 26 quantisation noise,
            // but it is pinned anyway so the pre-encode buffer is reproducible.
            const int R = clampToByte(static_cast<int>(topR * wy0 + botR * wy + 0.5f));
            const int G = clampToByte(static_cast<int>(topG * wy0 + botG * wy + 0.5f));
            const int B = clampToByte(static_cast<int>(topB * wy0 + botB * wy + 0.5f));

            // ── BT.601 **full range** RGB→YUV ────────────────────────
            // Coefficients sum to 256 / 0 / 0 (no DC offset).
            // ⚠ **Not the same** as limited range (66R+129G+25B+128)>>8 + 16.
            const int yy = (77 * R + 150 * G + 29 * B + 128) >> 8;
            yPlane[static_cast<ptrdiff_t>(oy) * outW + ox] = clampToByte(yy);

            // Chroma 2×2 subsampling: **take the top-left pixel of the block**, no averaging.
            if ((oy & 1) == 0 && (ox & 1) == 0) {
                const int uu = ((-43 * R - 85 * G + 128 * B + 128) >> 8) + 128;
                const int vv = ((128 * R - 107 * G - 21 * B + 128) >> 8) + 128;
                const int cy = oy >> 1;
                const int cx = ox >> 1;
                if (semiPlanar) {
                    // NV12: interleaved UV, row width = outW
                    const ptrdiff_t idx = static_cast<ptrdiff_t>(cy) * outW + cx * 2;
                    uPlane[idx] = clampToByte(uu);
                    uPlane[idx + 1] = clampToByte(vv);
                } else {
                    // I420: U and V planes, each (outW/2) × (outH/2)
                    const ptrdiff_t idx = static_cast<ptrdiff_t>(cy) * (outW / 2) + cx;
                    uPlane[idx] = clampToByte(uu);
                    vPlane[idx] = clampToByte(vv);
                }
            }
        }
    }
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_streaming_NativeScaler_padScaleRgbaToYuv420Full601(
        JNIEnv *env,
        jobject /* thiz */,
        jbyteArray rgbaBytes,
        jint rgbaOffset,
        jint rowStride,
        jint pixelStride,
        jint srcW,
        jint srcH,
        jint padLeft,
        jint padTop,
        jint paddedW,
        jint paddedH,
        jint outW,
        jint outH,
        jbyteArray yuvOut,
        jboolean semiPlanar) {

    if (rgbaBytes == nullptr || yuvOut == nullptr) return -1;
    if (srcW <= 0 || srcH <= 0 || outW <= 0 || outH <= 0) return -2;
    if (paddedW < srcW + padLeft || paddedH < srcH + padTop) return -3;
    if (rowStride < srcW * pixelStride || pixelStride < 3) return -4;
    if ((outW & 1) != 0 || (outH & 1) != 0) return -5; // 4:2:0 needs even dimensions

    const jsize rgbaLen = env->GetArrayLength(rgbaBytes);
    const int needRgba = rowStride * srcH;
    if (rgbaOffset < 0 || static_cast<jsize>(rgbaOffset) + needRgba > rgbaLen) return -6;

    const jsize outLen = env->GetArrayLength(yuvOut);
    const int needOut = outW * outH * 3 / 2;
    if (outLen < needOut) return -7;

    jboolean rgbaCopy = JNI_FALSE;
    auto *rgba = reinterpret_cast<uint8_t *>(env->GetPrimitiveArrayCritical(rgbaBytes, &rgbaCopy));
    if (rgba == nullptr) return -8;

    jboolean yuvCopy = JNI_FALSE;
    auto *out = reinterpret_cast<uint8_t *>(env->GetPrimitiveArrayCritical(yuvOut, &yuvCopy));
    if (out == nullptr) {
        env->ReleasePrimitiveArrayCritical(rgbaBytes, rgba, JNI_ABORT);
        return -9;
    }

    padScaleToYuv420Full601Impl(
            rgba + rgbaOffset,
            rowStride,
            pixelStride,
            srcW,
            srcH,
            padLeft,
            padTop,
            paddedW,
            paddedH,
            outW,
            outH,
            out,
            semiPlanar == JNI_TRUE);

    env->ReleasePrimitiveArrayCritical(yuvOut, out, 0);
    env->ReleasePrimitiveArrayCritical(rgbaBytes, rgba, JNI_ABORT);
    return 0;
}

/**
 * Pad + scale + RGB→RGB only, output rgb24.
 * For offline pixel-by-pixel comparison (managed reference implementation vs this file); not on the streaming path.
 */
extern "C" JNIEXPORT jint JNICALL
Java_streaming_NativeScaler_padScaleRgbaToRgb24(
        JNIEnv *env,
        jobject /* thiz */,
        jbyteArray rgbaBytes,
        jint rgbaOffset,
        jint rowStride,
        jint pixelStride,
        jint srcW,
        jint srcH,
        jint padLeft,
        jint padTop,
        jint paddedW,
        jint paddedH,
        jint outW,
        jint outH,
        jbyteArray rgbOut) {

    if (rgbaBytes == nullptr || rgbOut == nullptr) return -1;
    if (srcW <= 0 || srcH <= 0 || outW <= 0 || outH <= 0) return -2;
    if (rowStride < srcW * pixelStride || pixelStride < 3) return -4;

    const jsize rgbaLen = env->GetArrayLength(rgbaBytes);
    if (rgbaOffset < 0 || static_cast<jsize>(rgbaOffset) + rowStride * srcH > rgbaLen) return -6;
    if (env->GetArrayLength(rgbOut) < outW * outH * 3) return -7;

    jboolean c1 = JNI_FALSE, c2 = JNI_FALSE;
    auto *rgba = reinterpret_cast<uint8_t *>(env->GetPrimitiveArrayCritical(rgbaBytes, &c1));
    if (rgba == nullptr) return -8;
    auto *out = reinterpret_cast<uint8_t *>(env->GetPrimitiveArrayCritical(rgbOut, &c2));
    if (out == nullptr) {
        env->ReleasePrimitiveArrayCritical(rgbaBytes, rgba, JNI_ABORT);
        return -9;
    }

    const uint8_t *src = rgba + rgbaOffset;
    const double scaleX = static_cast<double>(paddedW) / static_cast<double>(outW);
    const double scaleY = static_cast<double>(paddedH) / static_cast<double>(outH);

    for (int oy = 0; oy < outH; ++oy) {
        const double srcYd = (oy + 0.5) * scaleY - 0.5;
        int i0 = static_cast<int>(std::floor(srcYd));
        if (i0 < 0) i0 = 0;
        int i1 = std::min(i0 + 1, paddedH - 1);
        const float wy = static_cast<float>(srcYd - static_cast<double>(i0));
        const float wy0 = 1.0f - wy;
        for (int ox = 0; ox < outW; ++ox) {
            const double srcXd = (ox + 0.5) * scaleX - 0.5;
            int j0 = static_cast<int>(std::floor(srcXd));
            if (j0 < 0) j0 = 0;
            int j1 = std::min(j0 + 1, paddedW - 1);
            const float wx = static_cast<float>(srcXd - static_cast<double>(j0));
            const float wx0 = 1.0f - wx;

            const Rgb p00 = readPadded(src, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j0, i0);
            const Rgb p01 = readPadded(src, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j1, i0);
            const Rgb p10 = readPadded(src, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j0, i1);
            const Rgb p11 = readPadded(src, rowStride, pixelStride, srcW, srcH, padLeft, padTop, j1, i1);

            const float tR = p00.r * wx0 + p01.r * wx, bR = p10.r * wx0 + p11.r * wx;
            const float tG = p00.g * wx0 + p01.g * wx, bG = p10.g * wx0 + p11.g * wx;
            const float tB = p00.b * wx0 + p01.b * wx, bB = p10.b * wx0 + p11.b * wx;

            const ptrdiff_t o = (static_cast<ptrdiff_t>(oy) * outW + ox) * 3;
            out[o + 0] = clampToByte(static_cast<int>(tR * wy0 + bR * wy + 0.5f));
            out[o + 1] = clampToByte(static_cast<int>(tG * wy0 + bG * wy + 0.5f));
            out[o + 2] = clampToByte(static_cast<int>(tB * wy0 + bB * wy + 0.5f));
        }
    }

    env->ReleasePrimitiveArrayCritical(rgbOut, out, 0);
    env->ReleasePrimitiveArrayCritical(rgbaBytes, rgba, JNI_ABORT);
    return 0;
}
