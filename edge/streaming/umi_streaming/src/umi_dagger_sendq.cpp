/**
 * @file umi_dagger_sendq.cpp
 * @brief Implementation of DaggerSendQueue.
 */
#include "umi_dagger_sendq.hpp"

#include <chrono>

namespace umi::net::dagger {

void DaggerSendQueue::drop_oldest_until_fit_locked()
{
    // Drop from the front while either limit is exceeded, but always keep the batch that
    // was just enqueued.
    while (q_.size() > max_batches_ || (cur_bytes_ > max_bytes_ && q_.size() > 1)) {
        cur_bytes_ -= q_.front().size();
        q_.pop_front();
        if (!enq_ts_.empty())
            enq_ts_.pop_front();
        ++stats_.dropped;
    }
}

// On dequeue: compute dwell time from the oldest enqueue timestamp, update last/max, then drop it.
void DaggerSendQueue::note_pop_dwell_locked()
{
    if (enq_ts_.empty())
        return;
    const auto dwell = std::chrono::steady_clock::now() - enq_ts_.front();
    enq_ts_.pop_front();
    const auto ms = static_cast<std::uint32_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(dwell).count());
    stats_.last_dwell_ms = ms;
    if (ms > stats_.max_dwell_ms)
        stats_.max_dwell_ms = ms;
}

bool DaggerSendQueue::push(std::vector<std::uint8_t> &&batch)
{
    const std::uint64_t dropped_before = [this] {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_.dropped;
    }();

    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_)
            return false;
        cur_bytes_ += batch.size();
        q_.push_back(std::move(batch));
        enq_ts_.push_back(std::chrono::steady_clock::now());
        ++stats_.pushed;
        drop_oldest_until_fit_locked();
    }
    cv_.notify_one();

    std::lock_guard<std::mutex> lk(mu_);
    return stats_.dropped != dropped_before;
}

bool DaggerSendQueue::pop_blocking(std::vector<std::uint8_t> &out)
{
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return !q_.empty() || stopped_; });
    if (q_.empty())
        return false; // stopped and drained
    out = std::move(q_.front());
    cur_bytes_ -= out.size();
    q_.pop_front();
    note_pop_dwell_locked();
    ++stats_.popped;
    return true;
}

DaggerSendQueue::PopStatus DaggerSendQueue::pop_blocking_for(std::vector<std::uint8_t> &out, int timeout_ms)
{
    std::unique_lock<std::mutex> lk(mu_);
    // The predicate form returns the predicate value: false means the timeout expired with
    // an empty queue.
    const bool ready = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                    [this] { return !q_.empty() || stopped_; });
    if (!ready)
        return PopStatus::kTimeout; // idle connection
    if (q_.empty())
        return PopStatus::kStopped;
    out = std::move(q_.front());
    cur_bytes_ -= out.size();
    q_.pop_front();
    note_pop_dwell_locked();
    ++stats_.popped;
    return PopStatus::kItem;
}

bool DaggerSendQueue::try_pop(std::vector<std::uint8_t> &out)
{
    std::lock_guard<std::mutex> lk(mu_);
    if (q_.empty())
        return false;
    out = std::move(q_.front());
    cur_bytes_ -= out.size();
    q_.pop_front();
    note_pop_dwell_locked();
    ++stats_.popped;
    return true;
}

void DaggerSendQueue::stop()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopped_ = true;
    }
    cv_.notify_all();
}

void DaggerSendQueue::clear()
{
    std::lock_guard<std::mutex> lk(mu_);
    q_.clear();
    enq_ts_.clear();
    cur_bytes_ = 0;
}

DaggerSendQueue::Stats DaggerSendQueue::stats() const
{
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.depth = static_cast<std::uint32_t>(q_.size());
    return s;
}

std::size_t DaggerSendQueue::size() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return q_.size();
}

std::size_t DaggerSendQueue::bytes() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return cur_bytes_;
}

} // namespace umi::net::dagger
