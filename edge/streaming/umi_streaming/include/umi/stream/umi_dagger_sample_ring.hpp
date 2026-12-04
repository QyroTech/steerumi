/**
 * @file umi_dagger_sample_ring.hpp
 * @brief Timestamped sensor sample ring with "nearest to frame timestamp" lookup.
 *
 * Batching is anchored on the video frame timestamp: for every non-video modality we pick
 * the single sample whose timestamp is closest to that frame. Production sensors only
 * expose a polled stream, so this ring keeps a short history that the batching thread can
 * query.
 *
 * Thread safety: push() runs on the sampling thread, nearest() on the batching thread;
 * both take the internal mutex.
 * Timestamp unit: nanoseconds. Callers convert millisecond clocks by multiplying by 1e6.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

#include "umi_dagger_batch.hpp" // TimeSrc

namespace umi::net::dagger {

inline constexpr std::size_t kMaxSensorBody = 512; ///< left+right skin is 2x186=372 B; gripper is 4 B

struct NearestSample {
    std::uint32_t sample_seq = 0;
    std::int64_t  ts_ns      = 0;
    TimeSrc       time_src   = TimeSrc::kT3Timecode;
    std::uint16_t len        = 0;
    std::uint8_t  body[kMaxSensorBody] = {};
};

class DaggerSampleRing {
public:
    explicit DaggerSampleRing(std::size_t capacity = 16)
        : cap_(capacity ? capacity : 1), buf_(cap_) {}

    /// Append one sample (sampling thread). Bodies longer than kMaxSensorBody are truncated
    /// and counted. sample_seq is assigned internally.
    void push(const std::uint8_t *body, std::uint16_t body_len, std::int64_t ts_ns, TimeSrc src);

    /// Return the sample whose timestamp is nearest to frame_ts_ns; nullopt when empty.
    std::optional<NearestSample> nearest(std::int64_t frame_ts_ns) const;

    std::uint64_t truncated_count() const;

private:
    struct Entry {
        bool          valid    = false;
        std::uint32_t seq      = 0;
        std::int64_t  ts_ns    = 0;
        TimeSrc       time_src = TimeSrc::kT3Timecode;
        std::uint16_t len      = 0;
        std::uint8_t  body[kMaxSensorBody] = {};
    };

    mutable std::mutex mu_;
    std::size_t cap_;
    std::vector<Entry> buf_;
    std::size_t head_ = 0;          ///< next write position
    std::size_t count_ = 0;         ///< number of filled entries (<= cap_)
    std::uint32_t next_seq_ = 0;
    std::uint64_t truncated_ = 0;
};

} // namespace umi::net::dagger
