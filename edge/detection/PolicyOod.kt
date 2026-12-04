package policyood

/**
 * Policy OOD decision based on the Energy Score.
 * **Pure function, stateless, no network.**
 *
 * ```
 * ES = sum(10 human↔prediction distances)/10 − sum(45 prediction↔prediction distances)/90
 * is_ood = (ES > τ)          // strict greater-than
 * ```
 *
 * ⚠ Seven details that silently skew the result when written wrong:
 * 1. Quaternion order is **xyzw**; `q_inverse = (−x,−y,−z,+w)`; Hamilton product `q_future ⊗ q_inverse`;
 *    normalize the result and negate it wholesale when `w<0`.
 * 2. Rotation angles are in **radians**, and use `abs(dot)` (q and −q are the same rotation).
 * 3. The denominator of ρ is **K** (both hands are summed first; only time is averaged), not 2K.
 * 4. `pair_sum` is divided by **90** (45 pairs ÷ 90), not ÷45.
 * 5. The threshold comparison is a **strict `>`**.
 * 6. Non-finite values / zero quaternion / missing sample → `ready=false`; **no zero-filling, and not treated as non-OOD**.
 * 7. **The gripper difference is divided by [GRIPPER_SCALE]=118**, and **both groups — human↔prediction and prediction↔prediction — use the same normalization**
 *    — guaranteed by both groups sharing the one [accumulateStep], not by "writing the two places the same way".
 *
 * ⚠ Accumulation and square roots use `Double` internally throughout; only inputs and outputs are `Float`.
 *
 * τ is passed in by the caller (reference value [OodConstants.OOD_TAU_DEFAULT] = 1.6).
 *   Passing [Float.NaN] means "not configured" → `ready=false`, `invalid_reason=tau_not_configured`.
 *
 * ⚠ Three-term weights: position [W_POS]=0.6999, rotation [W_ROT]=0.3, gripper [W_GRIP]=0.0001.
 *   The gripper difference is still divided by 118 before squaring.
 *
 * 16-dim action layout (one step of each candidate trajectory):
 * ```
 * [0:3]   left wrist position xyz    [3:7]   left wrist quaternion xyzw    [7]  left gripper
 * [8:11]  right wrist position xyz   [11:15] right wrist quaternion xyzw   [15] right gripper
 * ```
 * The prediction array is stored flat in C order as `[candidate][step][dim]`; candidate stride [CAND_STRIDE], step stride [DIM].
 *
 * ── Two computation paths (results are **bit-identical**) ────────────────
 * - **Accumulating path** (online): [accumulateAllPairsAtStep] folds the three terms into a 165-slot accumulator step by step,
 *   then [computeFromAccum] produces ES. The growing-prefix loop pays only for the newly added steps each round.
 * - **Full path** (reference / self-check): [compute] takes the whole human trajectory and evaluates it in one go.
 *
 * Their summation **order and grouping are exactly the same** (both go step ascending × distance order × hand(0,8), with the three terms accumulated separately),
 * so ES is bit-identical; [compute] can be used to validate the accumulating path.
 */
object PolicyOod {

    const val DIM = 16
    const val STEPS = ModelPrediction.STEP            // 50
    const val CANDS = ModelPrediction.CAND            // 10
    const val CAND_STRIDE = STEPS * DIM               // 800
    const val PAIRS = CANDS * (CANDS - 1) / 2         // 45

    /**
     * Gripper full-scale normalization factor: `gripper_squared = ((Xg − Yg)/118)²`.
     *
     * ⚠ This is a **convention based on the device's full scale**, not a normative rule from the paper. If full scale changes:
     *   ① this constant must change; ② **τ must be recalibrated** (the score scale shifts as a whole).
     * ⚠ The gripper value passed in by the caller is **raw 0–118**; **do not divide again outside**, do not binarize, do not clip.
     */
    const val GRIPPER_SCALE = 118.0

    // ── step_hand_error three-term weights ──
    /** Weight of the squared position difference. */
    const val W_POS = 0.6999

    /** Weight of the squared rotation angle (radians). */
    const val W_ROT = 0.3

    /** Weight of the squared gripper difference (after ÷118). */
    const val W_GRIP = 0.0001

    // ── Three terms (the three components of step_hand_error) ──────────────────────
    const val TERMS = 3

    /** Accumulator slot offset of `W_POS × squared position difference`. */
    const val TERM_POS = 0

    /** Accumulator slot offset of `W_ROT × squared rotation-angle difference` (radians). */
    const val TERM_ROT = 1

    /** Accumulator slot offset of `W_GRIP × ((predicted gripper − human gripper)/118)²`. */
    const val TERM_GRIP = 2

    /** Length occupied by the 10 human↔prediction distances in the accumulator. */
    const val HUMAN_ACC_LEN = CANDS * TERMS           // 30

    /** Length occupied by the 45 prediction↔prediction pairs in the accumulator. */
    const val PAIR_ACC_LEN = PAIRS * TERMS            // 135

    /** Total accumulator length one growing-prefix loop needs = 55 distances × 3 terms. */
    const val ACC_LEN = HUMAN_ACC_LEN + PAIR_ACC_LEN  // 165

    // ── Trajectory representation ────────────────────────────────
    /** No header, or an unrecognized value → **do not guess**; evaluation yields `ready=false` outright. */
    const val REPR_UNKNOWN = 0

    /** Predictions are absolute wrist poses → **skip** [makeHumanRelative]; absolute against absolute. */
    const val REPR_ABSOLUTE = 1

    /** Predictions are deltas relative to the input frame → run the human through [makeHumanRelative] first. */
    const val REPR_RELATIVE = 2

    /** The only representation that has a literal name. */
    const val REPR_ABSOLUTE_LITERAL = "absolute_wrist_pose"

    fun reprName(mode: Int): String = when (mode) {
        REPR_ABSOLUTE -> "absolute (wrist pose)"
        REPR_RELATIVE -> "relative (anchor delta)"
        else -> "unknown or missing"
    }

    /**
     * Parse the `ood_action_representation` setting into a forced mode.
     * @return [REPR_UNKNOWN] means "not forced; decide from the header".
     */
    fun parseReprOverride(s: String?): Int {
        val v = s?.trim()?.lowercase() ?: return REPR_UNKNOWN
        return when (v) {
            "", "auto", "header" -> REPR_UNKNOWN
            "absolute", "abs", REPR_ABSOLUTE_LITERAL -> REPR_ABSOLUTE
            "relative", "rel", "delta" -> REPR_RELATIVE
            else -> REPR_UNKNOWN
        }
    }

    /**
     * Decide the representation for this batch of predictions.
     *
     * Rules (safety principle):
     * - If config forces a value, use it (emergency use; a warning is logged);
     * - Otherwise, if the header's `policy.action_representation` is **exactly** [REPR_ABSOLUTE_LITERAL] → absolute;
     * - **Any other value (missing, empty, unrecognized) → [REPR_UNKNOWN]**.
     *
     * ⚠ Why not default to relative: "**relative and absolute must never be mixed**", and either kind of mismatch
     *   inflates ES so it always exceeds any τ — presenting as "OOD always fires", looking like it works
     *   when it is actually a 100% false-positive rate; once τ is calibrated under the wrong mode, that error gets
     *   baked into τ and can never be detected again.
     *   So here we **prefer not to decide** (a failed alignment returns `ready=false`, never treated as non-OOD).
     */
    fun resolveRepr(headerValue: String?, override: Int): Int {
        if (override != REPR_UNKNOWN) return override
        val v = headerValue?.trim() ?: return REPR_UNKNOWN
        return if (v == REPR_ABSOLUTE_LITERAL) REPR_ABSOLUTE else REPR_UNKNOWN
    }

    /** Start offsets of the left and right hands within the 16 dims. */
    private val HAND_OFFSETS = intArrayOf(0, 8)

    /** Accumulator start of the i-th human↔prediction distance. */
    fun humanAccOff(i: Int): Int = i * TERMS

    /** Index of `(i,j)` (`i<j`) among the 45 pairs: upper triangle unwound row by row. */
    fun pairIndex(i: Int, j: Int): Int = i * (2 * CANDS - i - 1) / 2 + (j - i - 1)

    /** Accumulator start of the `(i,j)` prediction↔prediction distance. */
    fun pairAccOff(i: Int, j: Int): Int = HUMAN_ACC_LEN + pairIndex(i, j) * TERMS

    /** Reusable evaluation result (avoids per-item allocation). */
    class Result {
        var ready: Boolean = false
        var k: Int = 0
        var humanMean: Double = 0.0
        var correction: Double = 0.0
        var energyScore: Double = 0.0
        var tau: Float = Float.NaN
        var isOod: Boolean = false
        var invalidReason: String? = null

        /**
         * The three terms, **defined as the sum of the `step_hand_error` components** (over every
         * distance in this group × K steps × both hands, **before** the `/K` and the square root).
         *
         * ⚠ ρ takes a square root at the end, so `sqrt(a+b+c) ≠ sqrt(a)+sqrt(b)+sqrt(c)` —
         *   **the three terms cannot be linearly combined into ES**. A share may only be read as
         *   "the fraction of the summed `step_hand_error`", **not** "the fraction of ES". Logs must carry
         *   this caveat, or it will certainly be misread.
         */
        var humanPos: Double = 0.0
        var humanRot: Double = 0.0
        var humanGrip: Double = 0.0
        var pairPos: Double = 0.0
        var pairRot: Double = 0.0
        var pairGrip: Double = 0.0

        /** Representation actually in effect for this evaluation ([REPR_ABSOLUTE] / [REPR_RELATIVE]). */
        var representation: Int = REPR_UNKNOWN

        /** Provenance of τ, log only: `config` / `table(K)` / unconfigured. */
        var tauSource: String = "unconfigured"

        fun reset() {
            ready = false; k = 0; humanMean = 0.0; correction = 0.0
            energyScore = 0.0; tau = Float.NaN; isOod = false; invalidReason = null
            humanPos = 0.0; humanRot = 0.0; humanGrip = 0.0
            pairPos = 0.0; pairRot = 0.0; pairGrip = 0.0
            representation = REPR_UNKNOWN; tauSource = "unconfigured"
        }

        fun line(): String =
            if (!ready) {
                "ready=false reason=${invalidReason ?: "?"} K=$k representation=${reprName(representation)}"
            } else {
                ("ready=true K=%d ES=%.6f τ=%s(%s) is_ood=%s human_mean=%.6f pair_corr=%.6f representation=%s")
                    .format(
                        k, energyScore,
                        if (tau.isNaN()) "unconfigured" else "%.6f".format(tau),
                        tauSource, isOod, humanMean, correction, reprName(representation),
                    )
            }

        /** The three terms (both groups) on one line. ⚠ Must carry the share caveat; see the note on [humanPos]. */
        fun termsLine(): String {
            fun grp(tag: String, p: Double, r: Double, g: Double): String {
                val sum = p + r + g
                fun pct(v: Double) = if (sum > 0.0) v * 100.0 / sum else 0.0
                return ("Terms [%s] position=%.6f(%.1f%%) rotation=%.6f(%.1f%%) gripper=%.6f(%.1f%%) total=%.6f")
                    .format(tag, p, pct(p), r, pct(r), g, pct(g), sum)
            }
            // Minuend / subtrahend / ES on the same row as the three terms, so ES = human_mean − correction can be checked row by row
            val head = if (ready) {
                ("human_mean(10 distances ÷ 10)=%.6f − correction(45 pairs ÷ 90)=%.6f = ES=%.6f ｜ ")
                    .format(humanMean, correction, energyScore)
            } else "human_mean and correction unavailable (ready=false) ｜ "
            return head + grp("human vs. prediction ×10", humanPos, humanRot, humanGrip) + " ｜ " +
                grp("prediction vs. prediction ×45", pairPos, pairRot, pairGrip) +
                " ｜ weights=position %.4f/rotation %.4f/gripper %.4f(gripper ÷ 118)".format(W_POS, W_ROT, W_GRIP) +
                " ｜ Percentages are shares of summed step_hand_error. The square root in ρ prevents linear decomposition of ES."
        }
    }

    // ────────────────────────────────────────────────────────────────
    //  Relativization
    // ────────────────────────────────────────────────────────────────

    /**
     * In place, convert **one step** of absolute human 16-dim data to the anchor-relative representation.
     *
     * - Position: `future − anchor`, subtracted along the **shared world axes** (not rotated into a wrist-local frame);
     * - Rotation: `q_relative = normalize(q_future ⊗ inverse(q_anchor))`, negated when `w<0`;
     * - Gripper: **kept absolute**; the anchor gripper is not subtracted.
     *
     * Every step uses the **same anchor** (not the delta to the adjacent frame).
     *
     * ⚠ This is the **only** relativization entry point for the growing-prefix loop: the accumulating path handles
     *   just the newly added steps each round, so reusing a "whole-segment transform" would subtract the anchor a **second time**.
     * ⚠ [makeHumanRelative] (whole-segment version) calls this function too, keeping the math of both paths bit-identical.
     *
     * @return false = invalid input (non-finite / zero quaternion); the step's content in `buf` is then unusable.
     */
    fun makeHumanRelativeStep(anchor: FloatArray, buf: FloatArray, bufOff: Int): Boolean {
        if (anchor.size < DIM || buf.size < bufOff + DIM) return false
        if (!isFinite(anchor, 0, DIM)) return false
        if (!isFinite(buf, bufOff, DIM)) return false

        for (h in HAND_OFFSETS) {
            // Normalized anchor quaternion and its inverse (for a unit quaternion the inverse equals the conjugate)
            val an = norm4(anchor, h + 3)
            if (an <= 0.0 || !an.isFinite()) return false
            val qax = anchor[h + 3] / an
            val qay = anchor[h + 4] / an
            val qaz = anchor[h + 5] / an
            val qaw = anchor[h + 6] / an
            val ix = -qax; val iy = -qay; val iz = -qaz; val iw = qaw

            val ax = anchor[h + 0].toDouble()
            val ay = anchor[h + 1].toDouble()
            val az = anchor[h + 2].toDouble()

            val b = bufOff + h

            // Position: world-axis difference
            buf[b + 0] = (buf[b + 0] - ax).toFloat()
            buf[b + 1] = (buf[b + 1] - ay).toFloat()
            buf[b + 2] = (buf[b + 2] - az).toFloat()

            // Rotation: q_future ⊗ q_anchor⁻¹ (Hamilton, xyzw)
            val fn = norm4(buf, b + 3)
            if (fn <= 0.0 || !fn.isFinite()) return false
            val fx = buf[b + 3] / fn
            val fy = buf[b + 4] / fn
            val fz = buf[b + 5] / fn
            val fw = buf[b + 6] / fn

            // vector = w1*v2 + w2*v1 + cross(v1, v2); scalar = w1*w2 − dot(v1, v2)
            var rx = fw * ix + iw * fx + (fy * iz - fz * iy)
            var ry = fw * iy + iw * fy + (fz * ix - fx * iz)
            var rz = fw * iz + iw * fz + (fx * iy - fy * ix)
            var rw = fw * iw - (fx * ix + fy * iy + fz * iz)

            val rn = Math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
            if (rn <= 0.0 || !rn.isFinite()) return false
            rx /= rn; ry /= rn; rz /= rn; rw /= rn
            // Negate everything when w<0 (ensures a unique representation of a given rotation)
            if (rw < 0.0) { rx = -rx; ry = -ry; rz = -rz; rw = -rw }

            buf[b + 3] = rx.toFloat()
            buf[b + 4] = ry.toFloat()
            buf[b + 5] = rz.toFloat()
            buf[b + 6] = rw.toFloat()
            // Gripper buf[b + 7] is already absolute; leave it as is
        }
        return true
    }

    /**
     * Whole-segment version (reference / self-check): convert `k` steps of absolute human 16-dim data to the
     * anchor-relative representation in place. Delegates per step to [makeHumanRelativeStep], so the math is
     * **bit-identical** to the accumulating path.
     */
    fun makeHumanRelative(anchor: FloatArray, future: FloatArray, k: Int): Boolean {
        if (future.size < k * DIM || k <= 0) return false
        for (s in 0 until k) {
            if (!makeHumanRelativeStep(anchor, future, s * DIM)) return false
        }
        return true
    }

    // ────────────────────────────────────────────────────────────────
    //  Distance ρ — three-term accumulation
    // ────────────────────────────────────────────────────────────────

    /**
     * **Accumulate** the three `step_hand_error` terms of **one step** (both hands) into `acc[accOff..accOff+2]`.
     *
     * ```
     * position_squared = Δx²+Δy²+Δz²
     * rotation_angle   = 2·acos(clamp(|dot(q̂a, q̂b)|, 0, 1))        // radians
     * gripper_squared  = ((Ag − Bg)/118)²                          // ⚠ divided by 118
     * acc[POS]  += W_POS  × position_squared      // 0.6999
     * acc[ROT]  += W_ROT  × rotation_angle²       // 0.3
     * acc[GRIP] += W_GRIP × gripper_squared       // 0.0001
     * ```
     *
     * ⚠ **Both groups (human↔prediction and prediction↔prediction) call this one function** — that is the
     *   structural guarantee that "both distance terms use the same normalization", not two copies of the same code.
     * ⚠ On a failed validation **not one byte of `acc` is written** (values are computed into locals, validated,
     *   then accumulated), so a failure never pollutes the accumulator and the next round can retry from the same step.
     *
     * @param aOff / bOff point to the **start of that step's** 16 dims (not the trajectory start).
     * @return false = the step is non-finite / has a zero quaternion → the caller should set `ready=false` and **not** advance accUpTo.
     */
    fun accumulateStep(
        a: FloatArray,
        aOff: Int,
        b: FloatArray,
        bOff: Int,
        acc: DoubleArray,
        accOff: Int,
    ): Boolean {
        if (!isFinite(a, aOff, DIM) || !isFinite(b, bOff, DIM)) return false

        var dPos = 0.0
        var dRot = 0.0
        var dGrip = 0.0
        for (h in HAND_OFFSETS) {
            val ax = aOff + h
            val bx = bOff + h

            // Squared position distance
            val dx = (a[ax + 0] - b[bx + 0]).toDouble()
            val dy = (a[ax + 1] - b[bx + 1]).toDouble()
            val dz = (a[ax + 2] - b[bx + 2]).toDouble()
            val posSq = dx * dx + dy * dy + dz * dz

            // Rotation angle (radians): normalize each first, then take abs(dot)
            val na = norm4(a, ax + 3)
            val nb = norm4(b, bx + 3)
            if (na <= 0.0 || nb <= 0.0 || !na.isFinite() || !nb.isFinite()) return false
            var dot = (
                a[ax + 3].toDouble() * b[bx + 3] +
                    a[ax + 4].toDouble() * b[bx + 4] +
                    a[ax + 5].toDouble() * b[bx + 5] +
                    a[ax + 6].toDouble() * b[bx + 6]
                ) / (na * nb)
            dot = Math.abs(dot)
            if (dot > 1.0) dot = 1.0
            if (dot < 0.0) dot = 0.0
            val angle = 2.0 * Math.acos(dot)

            // Gripper: difference of the raw 0–118 values, **divided by 118**, then squared
            val dg = (a[ax + 7] - b[bx + 7]).toDouble() / GRIPPER_SCALE

            dPos += W_POS * posSq
            dRot += W_ROT * angle * angle
            dGrip += W_GRIP * dg * dg
        }
        if (!dPos.isFinite() || !dRot.isFinite() || !dGrip.isFinite()) return false

        acc[accOff + TERM_POS] += dPos
        acc[accOff + TERM_ROT] += dRot
        acc[accOff + TERM_GRIP] += dGrip
        return true
    }

    /**
     * Validate **all inputs** of step `step` (0-based): 1 human trajectory + 10 predictions.
     *
     * The human trajectory and all 10 predictions are fully validated **before** any ρ is computed;
     * a single invalid one makes the whole evaluation `ready=false`, **computing not a single number**.
     *
     * ⚠ Why this step is mandatory: the accumulation **writes the accumulator in place**, so with interleaved
     *   validation, a failure at pair i would leave the in-step contributions of pairs 0..i−1 already written.
     *   The argument "the next round fails at the same place again and never produces a result" does hold
     *   (predictions are immutable once they arrive), but it rests on **reasoning**, not on a **structural
     *   guarantee**. Validating first makes "partial writes" impossible outright.
     *
     * What is validated: all 16 dims finite + both hand quaternions non-zero.
     *
     * @return false = the step has an invalid value → the caller sets `ready=false` and **must not** advance accUpTo.
     */
    fun validateStep(
        predictions: FloatArray,
        human: FloatArray,
        step: Int,
        humanStepOff: Int,
    ): Boolean {
        if (!checkStep(human, humanStepOff)) return false
        val ps = step * DIM
        for (i in 0 until CANDS) {
            if (!checkStep(predictions, i * CAND_STRIDE + ps)) return false
        }
        return true
    }

    /** One step's 16 dims: all finite + both hand quaternions non-zero. */
    private fun checkStep(arr: FloatArray, off: Int): Boolean {
        if (off < 0 || arr.size < off + DIM) return false
        if (!isFinite(arr, off, DIM)) return false
        for (h in HAND_OFFSETS) {
            val n = norm4(arr, off + h + 3)
            if (n <= 0.0 || !n.isFinite()) return false
        }
        return true
    }

    /**
     * For step `step` (0-based): accumulate **all** 10 human↔prediction distances + 45 prediction↔prediction pairs into `acc`.
     *
     * The accumulation order is fixed to "the 10 human distances first (candidate ascending), then the 45 pairs (i ascending, j ascending)".
     * Both the online accumulating path and the full path go through this function, so the two are bit-identical.
     *
     * **Atomicity**: [validateStep] validates all 11 trajectories of the step up front, and only then is `acc` touched —
     * so it is **all writes or not a single byte**; there is no "partial write".
     *
     * @param humanStepOff start of the human's 16 dims for this step within `human` (the online path passes 0, since it uses a single-step scratch).
     * @return false = the step has an invalid value and `acc` **was left unmodified**; the caller should set `ready=false` and not advance accUpTo.
     */
    fun accumulateAllPairsAtStep(
        predictions: FloatArray,
        human: FloatArray,
        step: Int,
        humanStepOff: Int,
        acc: DoubleArray,
    ): Boolean {
        // ⚠ Validate all 11 trajectories first, then touch the accumulator — this guarantees atomicity (see [validateStep])
        if (!validateStep(predictions, human, step, humanStepOff)) return false
        val ps = step * DIM
        for (i in 0 until CANDS) {
            if (!accumulateStep(
                    predictions, i * CAND_STRIDE + ps,
                    human, humanStepOff,
                    acc, humanAccOff(i),
                )
            ) return false
        }
        for (i in 0 until CANDS) {
            for (j in i + 1 until CANDS) {
                if (!accumulateStep(
                        predictions, i * CAND_STRIDE + ps,
                        predictions, j * CAND_STRIDE + ps,
                        acc, pairAccOff(i, j),
                    )
                ) return false
            }
        }
        return true
    }

    /**
     * Distance ρ between two **equal-length, step-aligned** trajectories (full version, reference / self-check).
     *
     * ```
     * ρ = sqrt( Σ(over K steps and both hands) step_hand_error / K )
     * ```
     * The summation order and grouping (step ascending × hand × three terms accumulated separately) are **exactly the same** as the accumulating path, hence bit-identical.
     *
     * @return ρ; [Double.NaN] when the input is invalid.
     */
    fun rho(a: FloatArray, aOff: Int, b: FloatArray, bOff: Int, k: Int): Double {
        val tmp = DoubleArray(TERMS)
        for (s in 0 until k) {
            if (!accumulateStep(a, aOff + s * DIM, b, bOff + s * DIM, tmp, 0)) return Double.NaN
        }
        val sum = tmp[TERM_POS] + tmp[TERM_ROT] + tmp[TERM_GRIP]
        if (!sum.isFinite()) return Double.NaN
        return Math.sqrt(sum / k)
    }

    // ────────────────────────────────────────────────────────────────
    //  Energy Score
    // ────────────────────────────────────────────────────────────────

    /**
     * Produce the Energy Score from an **already accumulated** 165-slot accumulator and decide OOD (online path).
     *
     * ⚠ This function calls [Result.reset] first, but **keeps** the `representation` and `tauSource` the caller set
     *   beforehand (they are context, not computed), so a `ready=false` log still shows which mode was in effect.
     *
     * @param acc length ≥ [ACC_LEN], filled by [accumulateAllPairsAtStep].
     * @param k number of steps already accumulated (`1..50`); this is the denominator of ρ.
     * @param tau threshold. **[Float.NaN] = not configured** → `ready=false`, no ES, no OOD decision.
     */
    fun computeFromAccum(acc: DoubleArray, k: Int, tau: Float, res: Result) {
        val repr = res.representation
        val tauSrc = res.tauSource
        res.reset()
        res.representation = repr
        res.tauSource = tauSrc
        res.k = k
        res.tau = tau

        if (k < 1 || k > STEPS) { res.invalidReason = "k_out_of_range"; return }
        // ⚠ No default threshold is built in; the caller must pass it explicitly. NaN = not configured.
        if (tau.isNaN()) { res.invalidReason = "tau_not_configured"; return }
        if (!tau.isFinite() || tau < 0f) { res.invalidReason = "bad_tau"; return }
        if (acc.size < ACC_LEN) { res.invalidReason = "acc_too_small"; return }

        val kd = k.toDouble()

        // human_sum: the 10 ρ(Ai, H)
        var humanSum = 0.0
        var hp = 0.0; var hr = 0.0; var hg = 0.0
        for (i in 0 until CANDS) {
            val o = humanAccOff(i)
            val p = acc[o + TERM_POS]; val r = acc[o + TERM_ROT]; val g = acc[o + TERM_GRIP]
            val s = p + r + g
            if (!s.isFinite() || s < 0.0) { res.invalidReason = "acc_human_$i"; return }
            humanSum += Math.sqrt(s / kd)
            hp += p; hr += r; hg += g
        }
        // pair_sum: the 45 ρ(Ai, Aj), i<j
        var pairSum = 0.0
        var pp = 0.0; var pr = 0.0; var pg = 0.0
        for (i in 0 until CANDS) {
            for (j in i + 1 until CANDS) {
                val o = pairAccOff(i, j)
                val p = acc[o + TERM_POS]; val r = acc[o + TERM_ROT]; val g = acc[o + TERM_GRIP]
                val s = p + r + g
                if (!s.isFinite() || s < 0.0) { res.invalidReason = "acc_pair_${i}_$j"; return }
                pairSum += Math.sqrt(s / kd)
                pp += p; pr += r; pg += g
            }
        }

        val humanMean = humanSum / 10.0
        val correction = pairSum / 90.0   // ⚠ 45 pairs are divided by 90, not by 45
        val energy = humanMean - correction
        if (!energy.isFinite()) { res.invalidReason = "nonfinite_score"; return }

        res.humanMean = humanMean
        res.correction = correction
        res.energyScore = energy
        res.humanPos = hp; res.humanRot = hr; res.humanGrip = hg
        res.pairPos = pp; res.pairRot = pr; res.pairGrip = pg
        res.isOod = energy > tau.toDouble()   // ⚠ strictly greater
        res.ready = true
    }

    /**
     * **Full path** (reference / self-check): take the whole human trajectory and evaluate it in one go.
     *
     * The only difference from the online accumulating path is whether the human trajectory is given all at once or
     * accumulated step by step — ES is bit-identical, so the `ood_verify_accum` comparison catches bugs in the
     * accumulating path such as "accUpTo advanced wrongly / stale anchor / relativized twice".
     *
     * @param human flat `≥k*16`; its representation must **match** `predictions` (both absolute or both relative).
     * @param tau same as [computeFromAccum]: [Float.NaN] = not configured.
     * @param accScratch reusable 165-slot scratch space, avoiding an allocation per call.
     */
    fun compute(
        predictions: FloatArray,
        human: FloatArray,
        k: Int,
        tau: Float,
        res: Result,
        accScratch: DoubleArray = DoubleArray(ACC_LEN),
    ) {
        fun fail(reason: String) {
            val repr = res.representation; val src = res.tauSource
            res.reset(); res.representation = repr; res.tauSource = src
            res.k = k; res.invalidReason = reason
        }
        if (k < 1 || k > STEPS) { fail("k_out_of_range"); return }
        if (predictions.size < CANDS * CAND_STRIDE) { fail("pred_too_small"); return }
        if (human.size < k * DIM) { fail("human_too_small"); return }
        if (accScratch.size < ACC_LEN) { fail("acc_too_small"); return }

        java.util.Arrays.fill(accScratch, 0, ACC_LEN, 0.0)
        for (s in 0 until k) {
            if (!accumulateAllPairsAtStep(predictions, human, s, s * DIM, accScratch)) {
                fail("step${s + 1}_invalid")
                return
            }
        }
        computeFromAccum(accScratch, k, tau, res)
    }

    private fun isFinite(arr: FloatArray, off: Int, len: Int): Boolean {
        for (i in off until off + len) if (!arr[i].isFinite()) return false
        return true
    }

    /** Quaternion norm of `arr[off..off+3]` (as Double). */
    private fun norm4(arr: FloatArray, off: Int): Double {
        val x = arr[off + 0].toDouble()
        val y = arr[off + 1].toDouble()
        val z = arr[off + 2].toDouble()
        val w = arr[off + 3].toDouble()
        return Math.sqrt(x * x + y * y + z * z + w * w)
    }
}
