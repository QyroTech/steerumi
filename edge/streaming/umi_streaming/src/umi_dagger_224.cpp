/**
 * @file umi_dagger_224.cpp
 * @brief Implementation of the 224x224 encoding branch.
 *
 * With GStreamer available (UMI_HAVE_GSTREAMER):
 *   appsrc(raw 1920x1536) -> videoconvert->RGB -> videobox pad to 1920x1920 (black)
 *   -> videoscale to 224x224 -> videoconvert->NV12
 *   -> mpph264enc (fixqp/qp26, gop=1, each-idr)
 *   -> h264parse (byte-stream, au) -> appsink (new-sample -> raw NAL callback)
 *
 * Without GStreamer the branch degrades to a stub: start() returns false and pushes are
 * dropped, so the rest of the package still compiles.
 */
#include "umi_dagger_224.hpp"

#include <cstdio>

#ifdef UMI_HAVE_GSTREAMER
#include <cstring>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#endif

namespace umi::net::dagger {

#ifdef UMI_HAVE_GSTREAMER

struct Dagger224Impl {
    GstElement *pipe    = nullptr;
    GstElement *appsrc  = nullptr;
    GstAppSink *appsink = nullptr;
    Dagger224Encoder::NalCallback cb; // copied from on_nal_ at start(), called on the appsink thread
};

namespace {

void ensure_gst_init()
{
    static bool inited = false;
    if (!inited) {
        int argc = 0;
        char **argv = nullptr;
        gst_init(&argc, &argv);
        inited = true;
    }
}

// One appsink sample is one encoded raw Annex-B NAL; the PTS is the timestamp set on push.
GstFlowReturn on_new_sample(GstAppSink *sink, gpointer user_data)
{
    auto *impl = static_cast<Dagger224Impl *>(user_data);
    GstSample *sample = gst_app_sink_pull_sample(sink);
    if (sample == nullptr)
        return GST_FLOW_OK;
    GstBuffer *buf = gst_sample_get_buffer(sample);
    GstMapInfo mi;
    if (buf != nullptr && gst_buffer_map(buf, &mi, GST_MAP_READ)) {
        const std::int64_t ts_ns =
            GST_BUFFER_PTS_IS_VALID(buf) ? static_cast<std::int64_t>(GST_BUFFER_PTS(buf)) : 0;
        if (impl->cb && mi.size > 0)
            impl->cb(mi.data, static_cast<std::uint32_t>(mi.size), ts_ns);
        gst_buffer_unmap(buf, &mi);
    }
    gst_sample_unref(sample);
    return GST_FLOW_OK;
}

} // namespace

Dagger224Encoder::~Dagger224Encoder()
{
    stop();
}

bool Dagger224Encoder::start()
{
    if (running_)
        return true;
    ensure_gst_init();

    // The pipeline is built from Umi224Spec, which is the single source of truth for the
    // transform constants.
    char desc[1024];
    std::snprintf(desc, sizeof(desc),
                  "appsrc name=dsrc is-live=true format=time do-timestamp=false block=false ! queue ! "
                  "videoconvert ! video/x-raw,format=RGB ! queue ! "
                  "videobox top=%d bottom=%d left=%d right=%d fill=black ! queue ! "
                  "videoscale ! video/x-raw,width=%d,height=%d ! queue ! "
                  "videoconvert chroma-resampler=0 ! video/x-raw,format=NV12 ! queue ! "
                  "mpph264enc rc-mode=%s bps=%d qp-init=%d gop=%d header-mode=each-idr ! "
                  "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
                  "appsink name=dsink sync=false max-buffers=8 drop=false",
                  -Umi224Spec::kPadTop, -Umi224Spec::kPadBottom, -Umi224Spec::kPadLeft, -Umi224Spec::kPadRight,
                  Umi224Spec::kOutW, Umi224Spec::kOutH, Umi224Spec::kRcMode, Umi224Spec::kBitrateKbps * 1000,
                  Umi224Spec::kQpInit, Umi224Spec::kKeyint);
    // Queues between stages are required: they let convert/scale/encode run in parallel
    // threads, so throughput is the slowest stage instead of the sum. Without them the
    // pipeline dropped to roughly half the target frame rate on real hardware.
    // videobox negative values add bars (padding); positive values crop.
    // Padding happens in RGB to avoid a greenish tint from YUV-domain zero fill.
    // chroma-resampler=0 selects point sampling (no averaging) for the RGB->NV12 step, so
    // the chroma downsample matches the agreed wire behaviour.
    // TODO: explicitly set BT.601 full-range and the video_full_range_flag VUI if the
    //       downstream decoder does not assume it.

    GError *ge = nullptr;
    GstElement *pipe = gst_parse_launch(desc, &ge);
    if (pipe == nullptr) {
        std::fprintf(stderr, "[dagger.224] gst_parse_launch failed: %s\n", ge != nullptr ? ge->message : "?");
        g_clear_error(&ge);
        return false;
    }
    GstElement *src = gst_bin_get_by_name(GST_BIN(pipe), "dsrc");
    GstElement *sink = gst_bin_get_by_name(GST_BIN(pipe), "dsink");
    if (src == nullptr || sink == nullptr) {
        std::fprintf(stderr, "[dagger.224] appsrc/appsink not found\n");
        if (src != nullptr)
            gst_object_unref(src);
        if (sink != nullptr)
            gst_object_unref(sink);
        gst_object_unref(pipe);
        return false;
    }

    // appsrc input caps follow the actual pixel format of the captured frames.
    GstCaps *caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, src_format_.c_str(), "width",
                                        G_TYPE_INT, Umi224Spec::kSrcW, "height", G_TYPE_INT, Umi224Spec::kSrcH,
                                        "framerate", GST_TYPE_FRACTION, 30, 1, nullptr);
    gst_app_src_set_caps(GST_APP_SRC(src), caps);
    gst_caps_unref(caps);
    std::fprintf(stderr, "[dagger.224] appsrc format=%s %dx%d -> 224x224 H.264 rc=%s bps=%d(kbps=%d) qp=%d gop=%d\n",
                 src_format_.c_str(), Umi224Spec::kSrcW, Umi224Spec::kSrcH, Umi224Spec::kRcMode,
                 Umi224Spec::kBitrateKbps * 1000, Umi224Spec::kBitrateKbps, Umi224Spec::kQpInit, Umi224Spec::kKeyint);

    impl_ = std::make_unique<Dagger224Impl>();
    impl_->pipe = pipe;
    impl_->appsrc = src;      // gst_bin_get_by_name added a reference; released with the pipe in stop()
    impl_->appsink = GST_APP_SINK(sink);
    impl_->cb = on_nal_;

    GstAppSinkCallbacks cbs;
    std::memset(&cbs, 0, sizeof(cbs));
    cbs.new_sample = on_new_sample;
    gst_app_sink_set_callbacks(impl_->appsink, &cbs, impl_.get(), nullptr);

    if (gst_element_set_state(pipe, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        std::fprintf(stderr, "[dagger.224] pipeline failed to reach PLAYING\n");
        gst_object_unref(src);
        gst_object_unref(sink);
        gst_object_unref(pipe);
        impl_.reset();
        return false;
    }
    running_ = true;
    return true;
}

void Dagger224Encoder::stop()
{
    if (!running_ || !impl_)
        return;
    if (impl_->appsrc != nullptr)
        gst_app_src_end_of_stream(GST_APP_SRC(impl_->appsrc));
    if (impl_->pipe != nullptr)
        gst_element_set_state(impl_->pipe, GST_STATE_NULL);
    if (impl_->appsrc != nullptr)
        gst_object_unref(impl_->appsrc);
    if (impl_->appsink != nullptr)
        gst_object_unref(impl_->appsink);
    if (impl_->pipe != nullptr)
        gst_object_unref(impl_->pipe);
    impl_.reset();
    running_ = false;
}

void Dagger224Encoder::push_frame(const std::uint8_t *frame, std::size_t len, int /*w*/, int /*h*/,
                                  std::int64_t ts_ns)
{
    if (!running_ || !impl_ || impl_->appsrc == nullptr || frame == nullptr || len == 0)
        return;
    GstBuffer *gb = gst_buffer_new_allocate(nullptr, len, nullptr);
    if (gb == nullptr)
        return;
    GstMapInfo mi;
    if (gst_buffer_map(gb, &mi, GST_MAP_WRITE)) {
        std::memcpy(mi.data, frame, len);
        gst_buffer_unmap(gb, &mi);
    }
    GST_BUFFER_PTS(gb) = static_cast<GstClockTime>(ts_ns); // carried through to appsink
    GST_BUFFER_DTS(gb) = static_cast<GstClockTime>(ts_ns);
    (void)gst_app_src_push_buffer(GST_APP_SRC(impl_->appsrc), gb); // takes ownership of gb
}

#else // no GStreamer: stub

struct Dagger224Impl {};

Dagger224Encoder::~Dagger224Encoder() { stop(); }

bool Dagger224Encoder::start()
{
    static bool warned = false;
    if (!warned) {
        std::fprintf(stderr, "[dagger.224] built without GStreamer (UMI_HAVE_GSTREAMER not defined); 224 branch unavailable\n");
        warned = true;
    }
    return false;
}

void Dagger224Encoder::stop() { running_ = false; }

void Dagger224Encoder::push_frame(const std::uint8_t *, std::size_t, int, int, std::int64_t) {}

#endif

// Constructor out of line so that the unique_ptr destructor is instantiated here, where
// Dagger224Impl is complete.
Dagger224Encoder::Dagger224Encoder() = default;

} // namespace umi::net::dagger
