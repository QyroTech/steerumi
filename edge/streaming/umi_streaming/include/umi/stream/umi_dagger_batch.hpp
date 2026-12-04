/**
 * @file umi_dagger_batch.hpp
 * @brief Binary batch layout and serialization for streamed multimodal data.
 *
 * A batch = 64-byte batch header + 12-byte slot header x 5 + payloads
 * (sum of slot payload_len). The first 124 bytes form the metadata region, which is
 * the only part a receiver has to parse for routing.
 *
 * Wire conventions that must match every producer/consumer:
 *   - Endianness: little-endian everywhere. No byte swapping on the hot path.
 *   - Magic: 4-byte ASCII "DGB1".
 *   - Hash fields: kit_id/device_id/session_id/episode_id are 8-byte FNV-1a hashes of
 *     their string values, stored little-endian (see hash_id).
 *   - role/status/time_src enum values are part of the wire contract.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace umi::net::dagger {

// ── Fixed byte-layout constants (changing one byte changes the wire protocol) ──────────
inline constexpr std::size_t kBatchHeaderSize  = 64;  ///< batch header
inline constexpr std::size_t kSlotHeaderSize   = 12;  ///< per-slot header
inline constexpr std::size_t kSlotCount        = 5;   ///< fixed number of slots
inline constexpr std::size_t kMetaRegionSize   = kBatchHeaderSize + kSlotHeaderSize * kSlotCount; // 124
inline constexpr std::size_t kSampleHeaderSize = 16;  ///< header preceding each sample in a slot
inline constexpr std::size_t kMaxBatchBytes    = 256 * 1024; ///< hard upper bound for one batch

static_assert(kMetaRegionSize == 124, "metadata region must stay 124 bytes");

inline constexpr std::uint8_t kProtoVer     = 1;
inline constexpr std::uint8_t kSlotTableVer = 1;
inline constexpr std::uint8_t kMagic[4]     = {'D', 'G', 'B', '1'};

// Batch header field offsets
inline constexpr std::size_t kOffMagic        = 0x00; // 4
inline constexpr std::size_t kOffProtoVer     = 0x04; // 1
inline constexpr std::size_t kOffSlotTableVer = 0x05; // 1
inline constexpr std::size_t kOffRole         = 0x06; // 1
inline constexpr std::size_t kOffFlags        = 0x07; // 1  bits 0-2 always 0
inline constexpr std::size_t kOffSlotCount    = 0x08; // 1  always 5
// 0x09..0x0B is zero padding
inline constexpr std::size_t kOffKitId        = 0x0C; // 8  hash
inline constexpr std::size_t kOffDeviceId     = 0x14; // 8  hash
inline constexpr std::size_t kOffFrameTsNs    = 0x1C; // 8  video frame timestamp (ns, LE)
inline constexpr std::size_t kOffSessionId    = 0x24; // 8  hash (session id)
inline constexpr std::size_t kOffEpisodeId    = 0x2C; // 8  hash (0 when no episode scope)
inline constexpr std::size_t kOffBatchSeq     = 0x34; // 4  increments once per frame
inline constexpr std::size_t kOffTSentUnixMs  = 0x38; // 8  send time (informational)

// Slot header field offsets (relative to the slot header start)
inline constexpr std::size_t kSlotOffStatus        = 0x00; // 1
inline constexpr std::size_t kSlotOffInvalidReason = 0x01; // 1
inline constexpr std::size_t kSlotOffSampleCount   = 0x02; // 2
inline constexpr std::size_t kSlotOffDroppedTotal  = 0x04; // 4  always 0
inline constexpr std::size_t kSlotOffPayloadLen    = 0x08; // 4

// Sample header field offsets (relative to the sample header start)
inline constexpr std::size_t kSampOffSampleSeq = 0x00; // 4
inline constexpr std::size_t kSampOffTs        = 0x04; // 8  nanoseconds
inline constexpr std::size_t kSampOffTimeSrc   = 0x0C; // 1
inline constexpr std::size_t kSampOffFlags     = 0x0D; // 1  reserved, 0
inline constexpr std::size_t kSampOffLen       = 0x0E; // 2  sample body length (self-describing)

// ── Enums (values are part of the wire contract) ──────────────────────────────────────
enum SlotIndex : std::uint8_t {
    kSlotVideo    = 0, ///< 224x224 video frame
    kSlotHeadPose = 1, ///< headset pose (not present on this device)
    kSlotTracker  = 2, ///< tracker data (not present on this device)
    kSlotSkin     = 3, ///< tactile skin
    kSlotGripper  = 4, ///< gripper opening distance
};

enum class SlotStatus : std::uint8_t {
    kHasData           = 0, ///< data present
    kNoHardware        = 1, ///< empty: this device has no such hardware
    kInvalidNow        = 2, ///< empty: temporarily invalid (not calibrated / unavailable)
    kNoNewSample       = 3, ///< empty: no new sample for this frame (reserved)
    kCongestionDropped = 4, ///< empty: dropped under congestion (reserved)
};

enum class TimeSrc : std::uint8_t {
    kT3Timecode = 1, ///< hardware timecode (authoritative)
    kLocalMono  = 2, ///< local monotonic clock (must be reported honestly as a fallback)
};

/// Reason code carried when status == kInvalidNow (0 otherwise).
enum class InvalidReason : std::uint8_t {
    kUnclassified  = 0, ///< should never appear; indicates a missing branch
    kNotConnected  = 1, ///< hardware not connected / not enumerated
    kNotCalibrated = 2, ///< calibration incomplete
    kReadTimeout   = 3, ///< no valid reading within the timeout
    kOutOfRange    = 4, ///< reading out of range / self-check failed
    kHardwareError = 5, ///< hardware reported an error
    kDepsNotReady  = 6, ///< permissions or dependent services not ready
    // 7-255 reserved
};

enum class Role : std::uint8_t {
    kPicoRecord = 1,
    kUmiLeft    = 2,
    kUmiRight   = 3,
    kModel      = 4, ///< reserved
};

// ── Little-endian helpers (independent of host endianness and struct layout) ──────────
inline void put_u8(std::uint8_t *p, std::uint8_t v) { p[0] = v; }
inline void put_u16_le(std::uint8_t *p, std::uint16_t v) { p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; }
inline void put_u32_le(std::uint8_t *p, std::uint32_t v)
{
    for (int i = 0; i < 4; ++i)
        p[i] = (v >> (8 * i)) & 0xFF;
}
inline void put_u64_le(std::uint8_t *p, std::uint64_t v)
{
    for (int i = 0; i < 8; ++i)
        p[i] = (v >> (8 * i)) & 0xFF;
}

inline std::uint16_t get_u16_le(const std::uint8_t *p) { return std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8); }
inline std::uint32_t get_u32_le(const std::uint8_t *p)
{
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v |= std::uint32_t(p[i]) << (8 * i);
    return v;
}
inline std::uint64_t get_u64_le(const std::uint8_t *p)
{
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
        v |= std::uint64_t(p[i]) << (8 * i);
    return v;
}

/** FNV-1a 64-bit hash (string -> 8-byte identifier). All producers must use the same algorithm. */
inline std::uint64_t hash_id(std::string_view s)
{
    std::uint64_t h = 0xCBF29CE484222325ULL; // FNV-1a 64 offset basis
    for (unsigned char c : s)
        h = (h ^ c) * 0x00000100000001B3ULL; // FNV-1a 64 prime
    return h;
}

/** Identity fields that stay constant for every batch of a session. */
struct BatchIdentity {
    Role          role       = Role::kUmiLeft;
    std::uint64_t kit_id     = 0;
    std::uint64_t device_id  = 0;
    std::uint64_t session_id = 0; ///< hash_id(session id string)
};

/**
 * @brief Build one batch. Slots must be added in order #0..#4; finish() emits the bytes.
 *
 * Example:
 *   BatchWriter w(id);
 *   w.begin(batch_seq, episode_id_hash, t_sent_unix_ms);
 *   w.add_video(nal, nal_len, frame_ts_ns);
 *   w.add_empty(SlotStatus::kNoHardware);   // #1
 *   w.add_empty(SlotStatus::kNoHardware);   // #2
 *   w.add_single_sample(skin, 372, s_seq, ts, src);
 *   w.add_single_sample(grip, 4,  g_seq, ts, src);
 *   const std::vector<uint8_t>& bytes = w.finish();
 */
class BatchWriter {
public:
    explicit BatchWriter(const BatchIdentity &id) : id_(id) {}

    void begin(std::uint32_t batch_seq, std::uint64_t episode_id_hash, std::uint64_t t_sent_unix_ms);

    /// #0 video: payload is a raw Annex-B NAL (no 16-byte sample header); its timestamp
    /// goes into the batch header frame_ts_ns field.
    void add_video(const std::uint8_t *nal, std::uint32_t nal_len, std::int64_t frame_ts_ns);

    /// Empty slot (status 1 = no hardware / status 2 = temporarily invalid): no payload.
    void add_empty(SlotStatus status, std::uint8_t invalid_reason = 0);

    /// Single-sample slot (skin / gripper): status 0, one sample (16-byte header + body).
    void add_single_sample(const std::uint8_t *body, std::uint16_t body_len, std::uint32_t sample_seq,
                           std::uint64_t ts_ns, TimeSrc src);

    /// Open a status-0 slot and append several samples to it (e.g. tracker).
    void add_slot_begin();
    void add_sample(const std::uint8_t *body, std::uint16_t body_len, std::uint32_t sample_seq,
                    std::uint64_t ts_ns, TimeSrc src);

    /// Seal the batch and return its bytes. Asserts that exactly 5 slots were added.
    const std::vector<std::uint8_t> &finish();

    /// Structural check: 124 + sum(payload_len) == total size.
    bool structurally_valid() const;

    std::size_t slot_count_added() const { return slots_.size(); }

private:
    struct SlotData {
        SlotStatus    status         = SlotStatus::kNoHardware;
        std::uint8_t  invalid_reason = 0;
        std::uint16_t sample_count   = 0;
        std::vector<std::uint8_t> payload; ///< serialized (sample headers + bodies)
    };

    BatchIdentity id_;
    std::uint32_t batch_seq_      = 0;
    std::uint64_t episode_id_     = 0;
    std::uint64_t t_sent_unix_ms_ = 0;
    std::int64_t  frame_ts_ns_    = 0;
    std::vector<SlotData> slots_;
    std::vector<std::uint8_t> out_;

    void append_sample_to(SlotData &slot, const std::uint8_t *body, std::uint16_t body_len,
                          std::uint32_t sample_seq, std::uint64_t ts_ns, TimeSrc src);
};

} // namespace umi::net::dagger
