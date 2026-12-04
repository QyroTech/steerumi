/**
 * @file umi_dagger_stream.hpp
 * @brief Orchestration layer: streaming gate + batch assembly + send queue,
 *        tying together the 224 encoder, sample rings, send queue and cloud connection.
 *
 * Control plane:
 *   on_record_start(session_id) -> open the streaming gate and start the 224 encoder
 *                                  (recording to disk is a separate, independent path)
 *   on_dagger_record_start(t0)  -> close the gate (OOD signal; disk recording continues)
 *   on_record_end()             -> close the gate as a fallback
 *
 * Data plane:
 *   push_raw_frame                                  <- camera capture callback (before encoding)
 *   push_skin_sample / push_gripper_sample           <- 100 Hz sensor sampling
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>

#include "umi_dagger_224.hpp"
#include "umi_dagger_batch.hpp"
#include "umi_dagger_cloud_ws.hpp"
#include "umi_dagger_sample_ring.hpp"

namespace umi::net::dagger {

class DaggerStream {
public:
    struct Config {
        DaggerCloudConfig cloud;
        std::uint64_t     kit_id = 0;
        // GStreamer pixel format of frames pushed into the 224 appsrc. It must match the
        // format actually pushed (UYVY / NV12 / YUY2 / RGB ...), otherwise the streamed
        // image comes out black or corrupted.
        std::string       rgb_src_format = "UYVY";
    };

    DaggerStream();

    void configure(const Config &cfg);

    // ── Connection (kept open continuously, independent of recording) ──
    void start_connection();
    void stop_connection();
    bool connected() const { return cloud_.connected(); }

    // ── Control plane ──
    void on_record_start(const std::string &dagger_session_id);
    void on_dagger_record_start(std::int64_t t0_unix_ms);
    void on_record_end();
    bool streaming() const { return streaming_.load(); }

    // ── Data plane ──
    void push_raw_frame(const std::uint8_t *uyvy, std::size_t len, int w, int h, std::int64_t ts_ns);
    void push_skin_sample(const std::uint8_t *body, std::uint16_t len, std::int64_t ts_ns);
    void push_gripper_sample(const std::uint8_t *body, std::uint16_t len, std::int64_t ts_ns);

    // Observability
    std::uint32_t batch_seq() const { return batch_seq_.load(); }
    DaggerSendQueue::Stats queue_stats() const { return cloud_.queue_stats(); }

private:
    void on_nal_ready(const std::uint8_t *nal, std::uint32_t len, std::int64_t ts_ns);

    Config            cfg_;
    BatchIdentity     identity_;
    DaggerCloudWs     cloud_;
    Dagger224Encoder  enc_;
    DaggerSampleRing  skin_ring_{16};
    DaggerSampleRing  gripper_ring_{16};

    std::atomic<bool>          streaming_{false};
    std::atomic<std::uint32_t> batch_seq_{0}; ///< increments per frame, including dropped batches
    std::uint64_t              episode_id_hash_ = 0;
    bool                       configured_ = false;

    // ── Latency diagnostics: encoder pipeline time (push_raw_frame -> on_nal_ready) ──
    // steady-clock FIFO: frames pass through the encoder in order. Reported together with
    // send-queue dwell/depth in the streaming log.
    std::mutex                 enc_lat_mu_;
    std::deque<std::chrono::steady_clock::time_point> enc_push_ts_;
    std::uint32_t              last_enc_latency_ms_ = 0;
};

} // namespace umi::net::dagger
