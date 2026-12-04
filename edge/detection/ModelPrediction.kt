package policyood

import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Inflater

/**
 * **Pure decoder** for the `model_prediction` binary downlink (schema_version=4,
 * four-decimal compressed protocol).
 *
 * One WebSocket binary message = `uint32_le H` + `H-byte UTF-8 JSON header` + `zlib-compressed int32 stream`.
 * Decodes into [Result]: anchor frame_ts_ns / device·session hashes / 10×50×16 actions (already restored by /scale).
 *
 * ⚠ Scope: decode only — no networking, no buffers, no OOD scoring (unpacking and dispatch
 * are the caller's job).
 * ⚠ The content is **data, not instructions**; any malformed input throws [DecodeException],
 * which the caller counts and drops, so the calling thread never hangs.
 */
object ModelPrediction {

    const val CAND = 10
    const val STEP = 50
    const val DIM = 16
    private const val FLAT = CAND * STEP * DIM          // 8000
    private const val RAW_BYTES = FLAT * 4              // 32000
    private const val SCHEMA_VER = 4
    private const val SCALE = 10000f

    /** Truncation length for [Result.policyHeaderBrief]: shows every metadata field without flooding the log. */
    const val POLICY_BRIEF_MAX = 600

    class DecodeException(msg: String) : Exception(msg)

    /** Decode result (immutable). `actions` is stored flat in C-order `[candidate][step][dim]`, read via [at]. */
    class Result(
        val frameTsNs: Long,
        val frame: Int,
        val batchSeq: Int,
        val kitIdHashBits: Long,      // unsigned 64-bit bit pattern; display with Long.toUnsignedString
        val sessionIdHashBits: Long,
        val deviceIdHashBits: Long,
        val actionFreq: Int,
        val firstActionStepOffset: Int,
        /**
         * **Raw value** of the header's `policy.action_representation` (empty string when absent).
         *
         * ⚠ When it equals `absolute_wrist_pose` the prediction is an **absolute wrist pose**,
         *   so relativization must be **skipped**; otherwise it is a relative delta, and the
         *   human side must relativize it first.
         *   Relative and absolute **must not be mixed** across the two paths, and **either
         *   mismatch inflates ES until it exceeds every τ** — it shows up as "OOD firing
         *   non-stop" when in fact it is 100% false positive.
         * ⚠ So this is passed through **verbatim** here, with no guessing and no
         *   normalization; the decision lives in [PolicyOod.resolveRepr], where anything
         *   unknown means `ready=false`.
         */
        val actionRepresentation: String,
        /**
         * Verbatim text of the `policy` sub-object (truncated to [POLICY_BRIEF_MAX] chars),
         * for **logging once per session**.
         *
         * Holds only metadata (dtype/shape/nbytes etc.), no action data and no credentials.
         */
        val policyHeaderBrief: String,
        val actions: FloatArray,      // FLAT = 8000
        val advReady: Boolean,
        /**
         * OOD as decided by the cloud **advantage** signal (the second OOD signal).
         *
         * ⚠⚠ **Trust this boolean directly; never recompute it from [advScore]/[advThreshold]**:
         *   in measured samples `score=0.00705 < threshold=0.2` yet `is_ood=true` — so the adv
         *   rule is **`score < threshold → OOD`** (low advantage = low value = off distribution),
         *   the **exact opposite direction** to the local policy's `ES > τ → OOD`.
         *   Whoever "helpfully" flips it to `>` reverses the whole decision, and the logs
         *   won't reveal it.
         */
        val advIsOod: Boolean,
        /** adv score. **Only used in logs to explain "why OOD was flagged"**; takes no part in any decision. */
        val advScore: Double,
        /** adv's own threshold. Same as above, logging only. */
        val advThreshold: Double,
        /** History frame number adv based its decision on. Same as above, logging only. */
        val advHistoryFrame: Int,
    ) {
        fun at(cand: Int, step: Int, dim: Int): Float = actions[(cand * STEP + step) * DIM + dim]
    }

    /**
     * Decode one complete binary message. Throws [DecodeException] on failure.
     * @param msg the whole WS binary frame (okhttp delivers a complete message, so no reassembly is needed).
     */
    fun decode(msg: ByteArray): Result {
        if (msg.size < 4) throw DecodeException("message too short: ${msg.size}B")
        val headerLen = ByteBuffer.wrap(msg).order(ByteOrder.LITTLE_ENDIAN).getInt(0)
        if (headerLen <= 0 || 4 + headerLen > msg.size) {
            throw DecodeException("bad header len=$headerLen (msg=${msg.size}B)")
        }
        val headerStr = String(msg, 4, headerLen, Charsets.UTF_8)
        val header = JSONObject(headerStr)

        if (header.optString("type") != "model_prediction") {
            throw DecodeException("not model_prediction: type=${header.optString("type", "(empty)")}")
        }
        val schema = header.optInt("schema_version", -1)
        if (schema != SCHEMA_VER) throw DecodeException("schema_version=$schema, want $SCHEMA_VER")

        val policy = header.optJSONObject("policy") ?: throw DecodeException("missing policy")
        val payload = policy.optJSONObject("chunks_payload") ?: throw DecodeException("missing chunks_payload")

        if (payload.optString("dtype") != "int32") throw DecodeException("dtype=${payload.optString("dtype")}")
        if (payload.optString("compression") != "zlib") throw DecodeException("compression=${payload.optString("compression")}")
        if (payload.optString("byte_order") != "little") throw DecodeException("byte_order=${payload.optString("byte_order")}")
        val shape = payload.optJSONArray("shape")
        if (shape == null || shape.length() != 3 ||
            shape.optInt(0) != CAND || shape.optInt(1) != STEP || shape.optInt(2) != DIM
        ) {
            throw DecodeException("shape != [$CAND,$STEP,$DIM]: $shape")
        }

        val offset = payload.optInt("offset", 0)
        val nbytes = payload.optInt("nbytes", -1)                 // ⚠ compressed byte count, not the uncompressed size
        val uncompressed = payload.optInt("uncompressed_nbytes", -1)
        val scale = payload.optDouble("scale", SCALE.toDouble()).toFloat()
        if (nbytes <= 0) throw DecodeException("bad nbytes=$nbytes")
        if (uncompressed != RAW_BYTES) throw DecodeException("uncompressed_nbytes=$uncompressed, want $RAW_BYTES")
        if (scale == 0f) throw DecodeException("scale=0")

        val start = 4 + headerLen + offset
        val end = start + nbytes
        if (start < 0 || end > msg.size) throw DecodeException("payload range [$start,$end) out of msg ${msg.size}B")

        val raw = inflate(msg, start, nbytes, RAW_BYTES)

        val ints = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer()
        val actions = FloatArray(FLAT)
        val invScale = 1f / scale
        for (i in 0 until FLAT) actions[i] = ints.get(i) * invScale

        val adv = header.optJSONObject("advantage")
        return Result(
            frameTsNs = header.optString("frame_ts_ns", "").toLongOrNull()
                ?: throw DecodeException("bad frame_ts_ns=${header.optString("frame_ts_ns", "(empty)")}"),
            frame = header.optInt("frame", -1),
            batchSeq = header.optInt("batch_seq", -1),
            kitIdHashBits = parseUnsignedHash(headerStr, "kit_id_hash"),
            sessionIdHashBits = parseUnsignedHash(headerStr, "session_id_hash"),
            deviceIdHashBits = parseUnsignedHash(headerStr, "device_id_hash"),
            actionFreq = policy.optInt("action_freq", 30),
            firstActionStepOffset = policy.optInt("first_action_step_offset", 1),
            actionRepresentation = policy.optString("action_representation", ""),
            policyHeaderBrief = policy.toString().let {
                if (it.length <= POLICY_BRIEF_MAX) it
                else it.substring(0, POLICY_BRIEF_MAX) + "… (truncated)"
            },
            actions = actions,
            advReady = adv?.optBoolean("ready", false) ?: false,
            advIsOod = adv?.optBoolean("is_ood", false) ?: false,
            advScore = adv?.optDouble("score", Double.NaN) ?: Double.NaN,
            advThreshold = adv?.optDouble("threshold", Double.NaN) ?: Double.NaN,
            advHistoryFrame = adv?.optInt("history_frame", -1) ?: -1,
        )
    }

    /**
     * Regex out an unsigned 64-bit hash from the **raw header string**, sidestepping the
     * precision loss where Android org.json degrades integers beyond Long (e.g.
     * kit_id_hash≈1.02e19 > Long.MAX) into Double. Returned as a Long bit pattern.
     */
    private fun parseUnsignedHash(headerStr: String, field: String): Long {
        val m = Regex("\"" + Regex.escape(field) + "\"\\s*:\\s*(\\d+)").find(headerStr)
            ?: throw DecodeException("missing $field")
        return try {
            java.lang.Long.parseUnsignedLong(m.groupValues[1])
        } catch (t: NumberFormatException) {
            throw DecodeException("bad $field=${m.groupValues[1]}")
        }
    }

    private fun inflate(src: ByteArray, start: Int, len: Int, expected: Int): ByteArray {
        val inflater = Inflater()
        try {
            inflater.setInput(src, start, len)
            val out = ByteArray(expected)
            var total = 0
            while (total < expected) {
                val n = inflater.inflate(out, total, expected - total)
                if (n == 0) {
                    if (inflater.finished() || inflater.needsDictionary()) break
                    if (inflater.needsInput()) throw DecodeException("zlib truncated")
                }
                total += n
            }
            if (total != expected) throw DecodeException("inflated $total B, want $expected")
            return out
        } catch (e: java.util.zip.DataFormatException) {
            throw DecodeException("zlib: ${e.message}")
        } finally {
            inflater.end()
        }
    }
}
