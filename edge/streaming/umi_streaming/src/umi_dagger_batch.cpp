/**
 * @file umi_dagger_batch.cpp
 * @brief Little-endian serialization of batches, slots and samples.
 */
#include "umi_dagger_batch.hpp"

#include <cassert>

namespace umi::net::dagger {

void BatchWriter::begin(std::uint32_t batch_seq, std::uint64_t episode_id_hash,
                        std::uint64_t t_sent_unix_ms)
{
    batch_seq_      = batch_seq;
    episode_id_     = episode_id_hash;
    t_sent_unix_ms_ = t_sent_unix_ms;
    frame_ts_ns_    = 0;
    slots_.clear();
    out_.clear();
}

void BatchWriter::append_sample_to(SlotData &slot, const std::uint8_t *body, std::uint16_t body_len,
                                   std::uint32_t sample_seq, std::uint64_t ts_ns, TimeSrc src)
{
    const std::size_t base = slot.payload.size();
    slot.payload.resize(base + kSampleHeaderSize + body_len);
    std::uint8_t *h = slot.payload.data() + base;

    put_u32_le(h + kSampOffSampleSeq, sample_seq);
    put_u64_le(h + kSampOffTs,        ts_ns);
    put_u8    (h + kSampOffTimeSrc,   static_cast<std::uint8_t>(src));
    put_u8    (h + kSampOffFlags,     0); // reserved
    put_u16_le(h + kSampOffLen,       body_len);
    if (body_len > 0 && body != nullptr)
        std::memcpy(h + kSampleHeaderSize, body, body_len);

    ++slot.sample_count;
}

void BatchWriter::add_video(const std::uint8_t *nal, std::uint32_t nal_len, std::int64_t frame_ts_ns)
{
    // Slot #0 video: payload is the raw NAL, with no 16-byte sample header.
    // The frame timestamp goes into the batch header frame_ts_ns field instead.
    frame_ts_ns_ = frame_ts_ns;
    SlotData slot;
    slot.status = SlotStatus::kHasData;
    slot.sample_count = 1; // exactly one video frame
    if (nal_len > 0 && nal != nullptr)
        slot.payload.assign(nal, nal + nal_len);
    slots_.push_back(std::move(slot));
}

void BatchWriter::add_empty(SlotStatus status, std::uint8_t invalid_reason)
{
    SlotData slot;
    slot.status         = status;
    slot.invalid_reason = invalid_reason;
    slot.sample_count   = 0; // no samples, no payload; the slot header is still emitted
    slots_.push_back(std::move(slot));
}

void BatchWriter::add_single_sample(const std::uint8_t *body, std::uint16_t body_len,
                                    std::uint32_t sample_seq, std::uint64_t ts_ns, TimeSrc src)
{
    SlotData slot;
    slot.status = SlotStatus::kHasData;
    append_sample_to(slot, body, body_len, sample_seq, ts_ns, src);
    slots_.push_back(std::move(slot));
}

void BatchWriter::add_slot_begin()
{
    SlotData slot;
    slot.status = SlotStatus::kHasData;
    slots_.push_back(std::move(slot));
}

void BatchWriter::add_sample(const std::uint8_t *body, std::uint16_t body_len,
                             std::uint32_t sample_seq, std::uint64_t ts_ns, TimeSrc src)
{
    assert(!slots_.empty() && "add_slot_begin() must be called before add_sample()");
    append_sample_to(slots_.back(), body, body_len, sample_seq, ts_ns, src);
}

const std::vector<std::uint8_t> &BatchWriter::finish()
{
    assert(slots_.size() == kSlotCount && "exactly 5 slots must be added");

    std::size_t payload_total = 0;
    for (const auto &s : slots_)
        payload_total += s.payload.size();

    out_.assign(kMetaRegionSize + payload_total, 0);

    // ── Batch header ──
    std::uint8_t *bh = out_.data();
    std::memcpy(bh + kOffMagic, kMagic, 4);
    put_u8    (bh + kOffProtoVer,     kProtoVer);
    put_u8    (bh + kOffSlotTableVer, kSlotTableVer);
    put_u8    (bh + kOffRole,         static_cast<std::uint8_t>(id_.role));
    put_u8    (bh + kOffFlags,        0); // bits 0-2 always 0
    put_u8    (bh + kOffSlotCount,    static_cast<std::uint8_t>(kSlotCount));
    // 0x09..0x0B padding is already 0
    put_u64_le(bh + kOffKitId,        id_.kit_id);
    put_u64_le(bh + kOffDeviceId,     id_.device_id);
    put_u64_le(bh + kOffSessionId,    id_.session_id);
    put_u64_le(bh + kOffEpisodeId,    episode_id_);
    put_u64_le(bh + kOffFrameTsNs,    static_cast<std::uint64_t>(frame_ts_ns_)); // video frame ts (ns)
    put_u32_le(bh + kOffBatchSeq,     batch_seq_);
    put_u64_le(bh + kOffTSentUnixMs,  t_sent_unix_ms_);

    // ── Five slot headers ──
    for (std::size_t i = 0; i < kSlotCount; ++i) {
        const SlotData &s = slots_[i];
        std::uint8_t *sh = out_.data() + kBatchHeaderSize + i * kSlotHeaderSize;
        put_u8    (sh + kSlotOffStatus,        static_cast<std::uint8_t>(s.status));
        put_u8    (sh + kSlotOffInvalidReason, s.invalid_reason);
        put_u16_le(sh + kSlotOffSampleCount,   s.sample_count);
        put_u32_le(sh + kSlotOffDroppedTotal,  0);
        put_u32_le(sh + kSlotOffPayloadLen,    static_cast<std::uint32_t>(s.payload.size()));
    }

    // ── Payloads, concatenated in slot order ──
    std::size_t off = kMetaRegionSize;
    for (const auto &s : slots_) {
        if (!s.payload.empty())
            std::memcpy(out_.data() + off, s.payload.data(), s.payload.size());
        off += s.payload.size();
    }

    return out_;
}

bool BatchWriter::structurally_valid() const
{
    if (out_.size() < kMetaRegionSize)
        return false;
    const std::uint8_t *bh = out_.data();
    if (std::memcmp(bh + kOffMagic, kMagic, 4) != 0)
        return false;
    if (bh[kOffSlotCount] != kSlotCount)
        return false;

    std::uint64_t sum = kMetaRegionSize;
    for (std::size_t i = 0; i < kSlotCount; ++i) {
        const std::uint8_t *sh = bh + kBatchHeaderSize + i * kSlotHeaderSize;
        sum += get_u32_le(sh + kSlotOffPayloadLen);
    }
    return sum == out_.size();
}

} // namespace umi::net::dagger
