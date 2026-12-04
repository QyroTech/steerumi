package streaming

/**
 * Pinned constants for the PICO streaming uplink.
 *
 * ⚠⚠ This file is the device-side single source of truth for the 224² observation spec and the
 * batch wire format. There is no runtime negotiation: every endpoint (headset, gripper devices,
 * cloud, model) hard-codes the same literals. If any value drifts out of sync, the cloud-side check
 * `Σ payload_len + 124 == frame length` still passes, but the model receives misaligned or
 * misdecoded data — **no error, no crash, nothing in the logs**.
 *
 * Before changing any value here, update every other endpoint in lockstep.
 */
object StreamConstants {

    // ── Protocol version and batch layout (frozen — do not change a single byte) ──

    const val PROTO_VER: Int = 1
    const val SLOT_TABLE_VER: Int = 1

    /** Magic `DGB1`. ⚠ Written as a **byte sequence**; do not treat it as a uint32 and byte-swap it. */
    val MAGIC: ByteArray = byteArrayOf(0x44, 0x47, 0x42, 0x31)

    /** `role` enum: 1 = pico-record / 2 = umi-left / 3 = umi-right. */
    const val ROLE_PICO_RECORD: Int = 1

    const val BATCH_HEADER_BYTES: Int = 64
    const val SLOT_HEADER_BYTES: Int = 12
    const val SLOT_COUNT: Int = 5
    /** Metadata region = 64-byte batch header + 5 × 12-byte slot headers. This is the only part the cloud parses. */
    const val META_BYTES: Int = BATCH_HEADER_BYTES + SLOT_HEADER_BYTES * SLOT_COUNT  // 124
    const val SAMPLE_HEADER_BYTES: Int = 16

    /** Offsets inside the batch header. */
    const val OFF_MAGIC: Int = 0x00
    const val OFF_PROTO_VER: Int = 0x04
    const val OFF_SLOT_TABLE_VER: Int = 0x05
    const val OFF_ROLE: Int = 0x06
    const val OFF_FLAGS: Int = 0x07
    const val OFF_SLOT_COUNT: Int = 0x08
    const val OFF_PAD3: Int = 0x09
    const val OFF_KIT_ID: Int = 0x0C
    const val OFF_DEVICE_ID: Int = 0x14

    /**
     * **Authoritative timestamp of the video frame (ns)**, stored in the 8 bytes at `0x1C–0x23`.
     *
     * Why here: the slot #0 payload is raw Annex-B with **no 16-byte sample header**, so the stream
     * would otherwise carry no timestamp for the video frame itself and the model would have to use a
     * neighbouring non-video sample's `ts` as a proxy. These 8 bytes are sent in every batch anyway,
     * they sit inside the 124-byte metadata region the cloud already parses, and one batch carries
     * exactly one frame — so the mapping is one-to-one at **zero extra bytes**.
     *
     * ⚠ Do **not** write the frame ts into the non-video samples' `ts` instead. That overwrites each
     * reading's own measurement time; the error (≤ 4.2 ms on PICO at 120 Hz) does not shrink, it just
     * goes from bounded-and-known to invisible.
     */
    const val OFF_FRAME_TS_NS: Int = 0x1C

    const val OFF_SESSION_ID: Int = 0x24

    /**
     * **Numeric encoding of episode_name** (8-byte little-endian int64) at offset `0x2C`.
     *
     * The slot holds the episode_name string `yyyyMMdd_HHmmss_SSS` (**UTC+8**) with the separators
     * removed, as a **17-digit decimal number**, e.g. `20250101_120000_000` → `20250101120000000`.
     *
     * Why it fits: 17 decimal digits ≈ 2.0e16 < int64 max 9.2e18.
     * Why not a hash: the encoding is **reversible** — the cloud reads the int64, splits it back into
     * fixed-width `yyyyMMddHHmmssSSS` and recovers the readable name for display and cross-device matching.
     *
     * ⚠ **Cross-device consistency**: every device recording the same episode must produce the same
     * value — same `start_at_unix_ms`, same **UTC+8** timezone, same format — otherwise the cloud treats
     * the devices' copies as two different episodes. The value is set as soon as recording starts and
     * is 0 while idle.
     */
    const val OFF_EPISODE_NAME: Int = 0x2C
    const val OFF_BATCH_SEQ: Int = 0x34
    const val OFF_T_SENT_UNIX_MS: Int = 0x38

    /**
     * Bit allocation of the batch header `flags` byte (0x07).
     * - bits 0–2: degradation level, **always 0** for now (field reserved)
     * - **bit 3: `time_src` of `frame_ts_ns`** — 0 = timecode (authoritative), 1 = local monotonic clock (degraded).
     *   ⚠ Must be set truthfully when degraded, consistent with the sample header `time_src`.
     * - bits 4–7: reserved, always 0
     */
    const val FLAG_BIT_FRAME_TS_LOCAL_MONO: Int = 0x08

    /** Hard upper bound for one batch. Buffers are always sized to this bound, **never to a "typical ~3 KB" batch**. */
    const val MAX_BATCH_BYTES: Int = 256 * 1024

    // ── Slot indices and status codes ────────────────────────────────────

    const val SLOT_VIDEO: Int = 0
    const val SLOT_HEAD_POSE: Int = 1
    const val SLOT_TRACKER: Int = 2
    const val SLOT_ESKIN: Int = 3
    const val SLOT_GRIPPER: Int = 4

    /** Slot status codes. Only 0/1/2 are produced; 3/4 are reserved and never emitted. */
    const val STATUS_OK: Int = 0
    const val STATUS_NO_HARDWARE: Int = 1
    const val STATUS_INVALID_NOW: Int = 2

    /** `invalid_reason`: required when `status == STATUS_INVALID_NOW`, otherwise always 0. Shared by all modalities. */
    const val REASON_NONE: Int = 0
    const val REASON_NOT_CONNECTED: Int = 1
    const val REASON_UNCALIBRATED: Int = 2
    const val REASON_STALE: Int = 3
    const val REASON_OUT_OF_RANGE: Int = 4
    const val REASON_HARDWARE_ERROR: Int = 5
    const val REASON_SERVICE_NOT_READY: Int = 6

    /** PICO capability declaration: #0 video / #1 head pose / #2 trackers present; #3 e-skin / #4 gripper absent. */
    val CAPABILITY_SLOTS: IntArray = intArrayOf(1, 1, 1, 0, 0)

    // ── Sample header ────────────────────────────────────────────────────

    /** `time_src`: 1 = timecode (authoritative), 2 = local monotonic clock. ⚠ Must be set truthfully when degraded. */
    const val TIME_SRC_TIMECODE: Int = 1
    const val TIME_SRC_LOCAL_MONO: Int = 2

    /** Sample header `flags` bit 0 = reading valid (1 = valid). Other bits are reserved and set to 0. */
    const val SAMPLE_FLAG_VALID: Int = 0x01

    // ── Sample bodies (frozen) ───────────────────────────────────────────

    /**
     * Sample body for #1 head pose / #2 trackers: 7 × float32 little-endian, ordered `qx,qy,qz,qw,px,py,pz`.
     * Units match the on-device pose recording.
     * Validity travels in sample header `flags` bit 0 and **takes no space in the body**.
     */
    const val POSE_BODY_BYTES: Int = 28

    /** Slot #2 carries four samples, in the fixed order LA → LB → RA → RB (= `RoleFrame.trackers[0..3]`). */
    const val TRACKER_SAMPLE_COUNT: Int = 4

    // ── 224² observation transform (⚠ check item by item against the gripper devices; their values differ) ──

    /**
     * Source frame size from the camera capture path.
     * PICO's VST left-eye undistorted output is **1024×768**.
     * ⚠ The gripper devices capture 1920×1536 — **do not merge the two into one constant set**.
     */
    const val SRC_WIDTH: Int = 1024
    const val SRC_HEIGHT: Int = 768

    /** Pad to a square: a landscape frame is padded top and bottom. `ph = 1024 − 768 = 256` → 128 top / 128 bottom, 0 left/right. */
    const val PAD_TOP: Int = 128
    const val PAD_BOTTOM: Int = 128
    const val PAD_LEFT: Int = 0
    const val PAD_RIGHT: Int = 0
    const val PADDED_WIDTH: Int = SRC_WIDTH + PAD_LEFT + PAD_RIGHT    // 1024
    const val PADDED_HEIGHT: Int = SRC_HEIGHT + PAD_TOP + PAD_BOTTOM  // 1024

    const val OUT_WIDTH: Int = 224
    const val OUT_HEIGHT: Int = 224

    /**
     * `scale` is given as an **integer pair** and computed in fp64 at runtime.
     * ⚠ Never write a fixed decimal such as `4.571428` — the true value 1024/224 = 32/7 repeats forever,
     * and if one side parses it as float and the other as double they are no longer the same number.
     */
    const val SCALE_NUM: Int = PADDED_WIDTH   // 1024
    const val SCALE_DEN: Int = OUT_WIDTH      // 224

    /** First and last output rows that contain image content; the rows outside are pure black (derivable independently). */
    const val OUT_CONTENT_ROW_FIRST: Int = 28
    const val OUT_CONTENT_ROW_LAST: Int = 195

    /**
     * Fixed QP. ⚠ **This is not CRF** — `MediaCodec` has no CRF knob; the gripper devices use MPP `fixqp qp-init=26`.
     * See [Stream224Encoder] for how it is applied: `BITRATE_MODE_CQ` + `KEY_VIDEO_QP_I_MIN/MAX` (API 30+).
     */
    const val FIXED_QP: Int = 26

    /**
     * VBR fallback bitrate used when CQ/QP is unavailable (fallback only; the mode actually in effect is
     * recorded in the segment metadata).
     *
     * **0.6 Mbps**: on encoders without `BITRATE_MODE_CQ` (logged as `degraded:cq_unsupported`) the stream
     * always runs on VBR, and at 1.2 Mbps it was measured hitting the cap (~1.28 Mbps, ~5.3 KB per batch).
     * When many kits share one Wi-Fi network (each kit = 1 headset + 2 gripper devices), uplink congestion
     * becomes a real risk, hence the lower value. A single kit is not uplink-bound (`queue=0 dropped=0`).
     *
     * ⚠ Lowering the bitrate makes the encoder raise QP on its own → **lower image quality**. Keep in step:
     * ① lower the gripper devices too (they account for the larger share of a kit's traffic);
     * ② re-validate model accuracy offline at the new quality;
     * ③ **re-calibrate any thresholds derived from model outputs** — the quality change shifts their distribution.
     */
    const val FALLBACK_VBR_BITRATE: Int = 600_000

    // ── Send queue and self-checks ───────────────────────────────────────

    /**
     * Send-queue capacity per `data` connection; when full, the **oldest whole batch is dropped**.
     * This is OOM protection, not a degradation strategy.
     *
     * ⚠ Currently **1**: almost no buffering, only the newest batch is kept. As soon as the sender falls
     * behind (weak link), older batches are pushed out immediately, so only the latest frame is ever sent
     * (lowest latency, but more drops on a weak link).
     */
    const val SEND_QUEUE_CAPACITY: Int = 1

    /** Video stall alert threshold. At 30 Hz frames are 33 ms apart; 500 ms = 15 frames, so normal jitter never trips it. */
    const val VIDEO_STALL_ALERT_MS: Long = 500L

    /**
     * Rate (Hz) of the shared pose sampler.
     *
     * 200 Hz matches the nominal tracking rate. The online wrist fusion expects to be called at the
     * tracking sample rate, and other consumers of the same sampler (e.g. on-device recording) rely on
     * one row per sample, so all of them share this single rate.
     */
    const val POSE_SAMPLE_HZ: Int = 200

    /**
     * Capacity (entries) of the in-memory pose ring.
     *
     * ⚠ This is an in-process ring buffer and is **never written to disk**; it is gone on power loss.
     *
     * The lower bound comes from the larger of two needs:
     * 1. **Nearest-neighbour pairing of video and poses**: video runs at 30 Hz, so the ring only needs
     *    samples around the latest frame's exposure time — one second is plenty.
     * 2. **Looking back in time**: a consumer that receives a result for an older frame (e.g. a cloud model
     *    reply carrying that frame's `frame_ts_ns`) has to find the actual trajectory at that moment in the
     *    ring. The anchor can be 1–2 s old depending on the round trip, so the ring must reach back far enough.
     *
     * The target is **≥ 4 s**. At [POSE_SAMPLE_HZ] = 200 Hz, **2048** entries cover ≈ **10.2 s**.
     * Memory: 2048 × 7 bodies × 7 floats × 4 B ≈ 401 KB. [PoseSampler] indexes the ring with `seq % cap`.
     */
    const val POSE_RING_CAPACITY: Int = 2048

    /** Upper bound of the reconnect backoff (ms). Connect at network-up, keep alive 24/7, retry forever. */
    const val RECONNECT_MAX_BACKOFF_MS: Long = 5_000L

    // ── FNV-1a 64: hash used for the four 8-byte ids in the batch header ──

    private const val FNV_OFFSET_BASIS: Long = -3750763034362895579L // 0xCBF29CE484222325
    private const val FNV_PRIME: Long = 0x100000001B3L

    /** 64-bit FNV-1a over the UTF-8 bytes. Written little-endian as 8 bytes. */
    @JvmStatic
    fun fnv1a64(s: String): Long {
        var h = FNV_OFFSET_BASIS
        for (b in s.toByteArray(Charsets.UTF_8)) {
            h = h xor (b.toLong() and 0xFF)
            h *= FNV_PRIME
        }
        return h
    }

    /**
     * **Fallback** `kit_id`, used only when no real `kit_id` is available.
     *
     * ⚠ The cloud **routes rooms by the real `kit_id`**, and the batch header at `0x0C` carries a hash of
     * the real value passed to `configure` (see [BatchAssembler]). Falling back to this value means the
     * device shares a room with every other device that also fell back — they kick each other offline and
     * their data gets mixed, while every endpoint's log still says "connected".
     * So **every use logs an ERROR; it must never be silent**.
     *
     * ⚠ Keep this value distinct from any default placeholder the host app may use for `kit_id`; otherwise
     * the logs can no longer tell "the native layer never got the real value" apart from "the operator
     * actually configured the placeholder".
     */
    const val KIT_ID_FALLBACK_LITERAL: String = "unknown-kit"
}
