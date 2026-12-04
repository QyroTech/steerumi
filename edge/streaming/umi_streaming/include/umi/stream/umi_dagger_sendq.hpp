/**
 * @file umi_dagger_sendq.hpp
 * @brief Bounded send queue: when full, the oldest whole batch is dropped.
 *
 * The queue exists to protect memory and keep latency bounded. In this package it is
 * instantiated with capacity 1 (see umi_dagger_cloud_ws.hpp): only the newest batch is
 * kept, so a slow link drops old frames instead of building a backlog. This is safe
 * because the 224x224 encoder produces all-intra frames (gop=1, one IDR per frame):
 * dropping intermediate batches never breaks decoding downstream.
 */
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace umi::net::dagger {

class DaggerSendQueue {
public:
    struct Stats {
        std::uint64_t pushed  = 0; ///< batches enqueued
        std::uint64_t dropped = 0; ///< batches dropped because the queue was full
        std::uint64_t popped  = 0; ///< batches taken by the sender
        // ── Latency diagnostics ──
        std::uint32_t depth         = 0; ///< current queue depth (batches)
        std::uint32_t last_dwell_ms = 0; ///< enqueue->dequeue time of the most recent batch
        std::uint32_t max_dwell_ms  = 0; ///< peak dwell time since process start
    };

    explicit DaggerSendQueue(std::size_t max_batches = 90,
                             std::size_t max_bytes   = 90 * 3300) // ~290 KB
        : max_batches_(max_batches), max_bytes_(max_bytes) {}

    /// Enqueue a batch (move semantics). Drops batches from the front until both limits fit.
    /// @return true if at least one batch was dropped during this call.
    bool push(std::vector<std::uint8_t> &&batch);

    /// Take the oldest batch (FIFO). Blocks until data is available or stop() is called.
    /// @return false when stop() was called and the queue is drained.
    bool pop_blocking(std::vector<std::uint8_t> &out);

    enum class PopStatus { kItem, kTimeout, kStopped };

    /// Timed variant of pop_blocking; waits up to timeout_ms.
    PopStatus pop_blocking_for(std::vector<std::uint8_t> &out, int timeout_ms);

    /// Non-blocking take; returns false when empty.
    bool try_pop(std::vector<std::uint8_t> &out);

    /// Wake up a blocked pop_blocking() so the sender thread can exit.
    void stop();

    void clear();

    Stats stats() const;
    std::size_t size() const;
    std::size_t bytes() const;

private:
    void drop_oldest_until_fit_locked();
    void note_pop_dwell_locked(); ///< must be called with the mutex held

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::vector<std::uint8_t>> q_;
    std::deque<std::chrono::steady_clock::time_point> enq_ts_; ///< parallel to q_: enqueue time
    std::size_t cur_bytes_ = 0;
    const std::size_t max_batches_;
    const std::size_t max_bytes_;
    bool stopped_ = false;
    Stats stats_;
};

} // namespace umi::net::dagger
