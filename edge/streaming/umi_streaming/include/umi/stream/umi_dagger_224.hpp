/**
 * @file umi_dagger_224.hpp
 * @brief 224x224 branch: raw frame -> letterbox padding -> resize -> all-intra H.264 -> raw Annex-B NAL.
 *
 * The branch is fed from the camera capture callback (a raw frame per capture). It runs a
 * dedicated GStreamer pipeline: pad 1920x1536 to 1920x1920 in the RGB domain (fill 0),
 * resize to 224x224, encode with a second mpph264enc (all intra), then hand the raw NAL to
 * the callback, which triggers batch assembly.
 *
 * Every constant below is part of the cross-endpoint visual contract: producers and
 * consumers must agree or the decoded image will differ. Keep them in one place.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace umi::net::dagger {

struct Dagger224Impl; // GStreamer handles, defined only in the .cpp (no gst types in headers)

/** UMI 224x224 transform constants (hardcoded, deliberately a single source of truth). */
struct Umi224Spec {
    // Source frame: 1920x1536 (5:4).
    static constexpr int kSrcW = 1920;
    static constexpr int kSrcH = 1536;
    // Step 0 - flip: not applied on this endpoint.
    static constexpr bool kFlipVertical = false;
    // Step 1 - geometry: pad to square with 0, in the RGB domain.
    static constexpr int kPadTop    = 192; // (1920-1536)/2
    static constexpr int kPadBottom = 192;
    static constexpr int kPadLeft   = 0;
    static constexpr int kPadRight  = 0;
    static constexpr std::uint8_t kPadValueRGB = 0;
    static constexpr int kPaddedW = 1920;
    static constexpr int kPaddedH = 1920;
    // Step 2 - resize: bilinear, antialiasing off, half-pixel centering; scale = 1920/224.
    static constexpr bool kAntialias = false;
    static constexpr int  kScaleNum  = 1920;
    static constexpr int  kScaleDen  = 224;
    static constexpr int  kOutW = 224;
    static constexpr int  kOutH = 224;
    // Step 3 - encode: H.264 all-intra, keyint=1, SPS/PPS on every frame, yuv420p, raw Annex-B.
    // Rockchip MPP has no CRF: constant quality maps to rc-mode=fixqp with qp-init; a full
    // I-frame stream uses gop=1, and each-idr repeats the parameter sets every frame.
    static constexpr int kKeyint = 1;
    static constexpr int kQpInit = 26;
    // Rate control for the 224 branch:
    //   "fixqp" = constant quality, variable bitrate;
    //   "vbr"/"cbr" = target kBitrateKbps, encoder adjusts QP.
    // Always keep gop=1 so any dropped batch still decodes.
    static constexpr const char *kRcMode = "vbr";
    static constexpr int kBitrateKbps = 600;
    // Black bars: rows 0..21 and 202..223 are pure black; content occupies 22..201.
    static constexpr int kContentRowFirst = 22;
    static constexpr int kContentRowLast  = 201;
};

class Dagger224Encoder {
public:
    /// nal: raw Annex-B data; ts_ns: authoritative frame timestamp in nanoseconds.
    using NalCallback = std::function<void(const std::uint8_t *nal, std::uint32_t len, std::int64_t ts_ns)>;

    Dagger224Encoder();
    ~Dagger224Encoder();

    Dagger224Encoder(const Dagger224Encoder &) = delete;
    Dagger224Encoder &operator=(const Dagger224Encoder &) = delete;

    void set_nal_callback(NalCallback cb) { on_nal_ = std::move(cb); }

    /// Set the GStreamer pixel format of frames pushed into appsrc (call before start()).
    /// It must match the bytes actually pushed, otherwise videoconvert misinterprets them and
    /// the stream comes out black or corrupted. Default is UYVY.
    void set_src_format(const std::string &gst_fmt)
    {
        if (!gst_fmt.empty())
            src_format_ = gst_fmt;
    }

    /// Build and start the second pipeline (idempotent). Returns false if GStreamer support
    /// was not compiled in or the pipeline failed to start.
    bool start();
    void stop();
    bool running() const { return running_; }

    /// Push one raw frame from the capture side. UYVY is 2 B/pixel, NV12 is 1.5 B/pixel.
    void push_frame(const std::uint8_t *frame, std::size_t len, int w, int h, std::int64_t ts_ns);

private:
    NalCallback on_nal_;
    bool running_ = false;
    std::string src_format_ = "UYVY";
    std::unique_ptr<Dagger224Impl> impl_;
};

} // namespace umi::net::dagger
