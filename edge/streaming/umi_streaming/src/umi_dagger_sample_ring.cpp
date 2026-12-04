/**
 * @file umi_dagger_sample_ring.cpp
 * @brief Implementation of DaggerSampleRing.
 */
#include "umi_dagger_sample_ring.hpp"

#include <cstdlib> // std::llabs
#include <cstring>

namespace umi::net::dagger {

void DaggerSampleRing::push(const std::uint8_t *body, std::uint16_t body_len,
                            std::int64_t ts_ns, TimeSrc src)
{
    std::lock_guard<std::mutex> lk(mu_);
    Entry &e = buf_[head_];
    e.valid    = true;
    e.seq      = next_seq_++;
    e.ts_ns    = ts_ns;
    e.time_src = src;
    std::uint16_t n = body_len;
    if (n > kMaxSensorBody) {
        n = kMaxSensorBody;
        ++truncated_;
    }
    e.len = n;
    if (n > 0 && body != nullptr)
        std::memcpy(e.body, body, n);

    head_ = (head_ + 1) % cap_;
    if (count_ < cap_)
        ++count_;
}

std::optional<NearestSample> DaggerSampleRing::nearest(std::int64_t frame_ts_ns) const
{
    std::lock_guard<std::mutex> lk(mu_);
    if (count_ == 0)
        return std::nullopt;

    const Entry *best = nullptr;
    std::int64_t best_dist = 0;
    for (std::size_t i = 0; i < count_; ++i) {
        const Entry &e = buf_[i];
        if (!e.valid)
            continue;
        const std::int64_t d = std::llabs(e.ts_ns - frame_ts_ns);
        if (best == nullptr || d < best_dist) {
            best = &e;
            best_dist = d;
        }
    }
    if (best == nullptr)
        return std::nullopt;

    NearestSample out;
    out.sample_seq = best->seq;
    out.ts_ns      = best->ts_ns;
    out.time_src   = best->time_src;
    out.len        = best->len;
    std::memcpy(out.body, best->body, best->len);
    return out;
}

std::uint64_t DaggerSampleRing::truncated_count() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return truncated_;
}

} // namespace umi::net::dagger
