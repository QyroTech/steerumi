/**
 * @file umi_dagger_stream.cpp
 * @brief Implementation of DaggerStream: streaming gate + batch assembly + send.
 */
#include "umi_dagger_stream.hpp"

#include <chrono>
#include <cstdio>

namespace umi::net::dagger {

namespace {
std::int64_t now_unix_ms()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}
} // namespace

DaggerStream::DaggerStream()
{
    // A completed 224x224 encode triggers batch assembly.
    enc_.set_nal_callback(
        [this](const std::uint8_t *nal, std::uint32_t len, std::int64_t ts_ns) {
            on_nal_ready(nal, len, ts_ns);
        });
}

void DaggerStream::configure(const Config &cfg)
{
    cfg_ = cfg;
    identity_.role       = cfg.cloud.role;
    identity_.kit_id     = cfg.kit_id;
    identity_.device_id  = hash_id(cfg.cloud.device_id);
    identity_.session_id = hash_id(cfg.cloud.session_id);
    cloud_.configure(cfg.cloud);
    enc_.set_src_format(cfg.rgb_src_format); // must be set before start()
    configured_ = true;
}

void DaggerStream::start_connection()
{
    if (configured_)
        cloud_.start();
}

void DaggerStream::stop_connection()
{
    cloud_.stop();
}

void DaggerStream::on_record_start(const std::string &dagger_session_id)
{
    // Open the streaming gate and start the 224 branch. Writing episodes to local storage is
    // handled by the recording subsystem and runs independently of this class.
    identity_.session_id = hash_id(dagger_session_id);
    episode_id_hash_     = 0; // batches carry no episode hash; episode info lives in metadata
    batch_seq_.store(0);
    {
        std::lock_guard<std::mutex> lk(enc_lat_mu_);
        enc_push_ts_.clear();
        last_enc_latency_ms_ = 0;
    }
    enc_.start();
    streaming_.store(true);
}

void DaggerStream::on_dagger_record_start(std::int64_t /*t0_unix_ms*/)
{
    // Signals that an out-of-distribution event occurred: close the streaming gate only.
    // Local recording continues until on_record_end().
    streaming_.store(false);
}

void DaggerStream::on_record_end()
{
    // Fallback close + stop the 224 branch.
    streaming_.store(false);
    enc_.stop();
}

void DaggerStream::push_raw_frame(const std::uint8_t *uyvy, std::size_t len, int w, int h,
                                  std::int64_t ts_ns)
{
    if (!streaming_.load())
        return;
    {
        // Diagnostic: timestamp when the frame enters the encoder pipeline; on_nal_ready
        // computes the elapsed time.
        std::lock_guard<std::mutex> lk(enc_lat_mu_);
        enc_push_ts_.push_back(std::chrono::steady_clock::now());
        while (enc_push_ts_.size() > 240) // safety cap (~8 s at 30 fps)
            enc_push_ts_.pop_front();
    }
    enc_.push_frame(uyvy, len, w, h, ts_ns); // on_nal_ready is called when encoding finishes
}

void DaggerStream::push_skin_sample(const std::uint8_t *body, std::uint16_t len, std::int64_t ts_ns)
{
    skin_ring_.push(body, len, ts_ns, TimeSrc::kT3Timecode);
}

void DaggerStream::push_gripper_sample(const std::uint8_t *body, std::uint16_t len, std::int64_t ts_ns)
{
    gripper_ring_.push(body, len, ts_ns, TimeSrc::kT3Timecode);
}

void DaggerStream::on_nal_ready(const std::uint8_t *nal, std::uint32_t len, std::int64_t ts_ns)
{
    if (!streaming_.load())
        return;

    const std::uint32_t seq = batch_seq_.fetch_add(1); // increments per frame, including dropped batches

    BatchWriter w(identity_);
    w.begin(seq, episode_id_hash_, static_cast<std::uint64_t>(now_unix_ms()));

    // Slot #0 video: payload is the raw NAL; the frame timestamp goes into the batch header.
    w.add_video(nal, len, ts_ns);
    // Slot #1 head pose / #2 tracker: no such hardware on this endpoint.
    w.add_empty(SlotStatus::kNoHardware);
    w.add_empty(SlotStatus::kNoHardware);
    // Slot #3 skin: nearest sample to the frame timestamp.
    if (auto s = skin_ring_.nearest(ts_ns))
        w.add_single_sample(s->body, s->len, s->sample_seq, s->ts_ns, s->time_src);
    else
        w.add_empty(SlotStatus::kInvalidNow, static_cast<std::uint8_t>(InvalidReason::kReadTimeout));
    // Slot #4 gripper: nearest sample to the frame timestamp.
    if (auto g = gripper_ring_.nearest(ts_ns))
        w.add_single_sample(g->body, g->len, g->sample_seq, g->ts_ns, g->time_src);
    else
        w.add_empty(SlotStatus::kInvalidNow, static_cast<std::uint8_t>(InvalidReason::kReadTimeout));

    // Send (bounded queue; when full the oldest batch is dropped, and a dropped batch keeps
    // its sequence number because seq was already incremented above).
    // Diagnostic: encoder pipeline time (push_raw_frame -> now, FIFO order).
    {
        std::lock_guard<std::mutex> lk(enc_lat_mu_);
        if (!enc_push_ts_.empty()) {
            const auto d = std::chrono::steady_clock::now() - enc_push_ts_.front();
            enc_push_ts_.pop_front();
            last_enc_latency_ms_ = static_cast<std::uint32_t>(
                std::chrono::duration_cast<std::chrono::milliseconds>(d).count());
        }
    }
    cloud_.send_binary(std::vector<std::uint8_t>(w.finish()));

    // Visibility: one line every 30 batches (~1 s at 30 Hz).
    //   depth / send dwell large -> sender backlog; encode latency large -> encoder backlog;
    //   both small while the receiver lags -> clock skew or network between endpoints.
    if ((seq % 30) == 0) {
        const auto st = cloud_.queue_stats();
        std::fprintf(stderr,
                     "[dagger.stream] batch_seq=%u NAL=%uB "
                     "queue(pushed=%llu dropped=%llu depth=%u) encode=%ums dwell=%ums(peak %ums) connected=%d\n",
                     seq, len, (unsigned long long)st.pushed, (unsigned long long)st.dropped, st.depth,
                     last_enc_latency_ms_, st.last_dwell_ms, st.max_dwell_ms, cloud_.connected() ? 1 : 0);
    }
}

} // namespace umi::net::dagger
