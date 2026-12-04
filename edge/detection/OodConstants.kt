package policyood

/**
 * Shared constants used for OOD decisions.
 *
 * These values come from tuning on the actual deployment:
 * - [OOD_TAU_DEFAULT] belongs with [PolicyOod.W_POS] / [PolicyOod.W_ROT] / [PolicyOod.W_GRIP]
 *   and [PolicyOod.GRIPPER_SCALE] as one matched parameter set; change any of them and τ
 *   must be recalibrated.
 * - [OOD_K_MIN_DEFAULT] sets the minimum prefix length that takes part in the decision;
 *   too small a K means few samples and heavy noise.
 */
object OodConstants {

    /** Predicted action rate (Hz). Used when the header's `policy.action_freq` is missing. */
    const val ACTION_FREQ_HZ: Int = 30

    /** Time span of one prediction step (ns) = 1e9 / 30. */
    const val STEP_NS: Long = 33_333_333L

    /** Number of prediction steps (per candidate trajectory). */
    const val PRED_STEPS: Int = 50

    /** Number of prediction candidates. */
    const val PRED_CAND: Int = 10

    /**
     * Reference OOD threshold: `ES > τ` → OOD (strictly greater).
     *
     * Only valid under this particular three-term weighting and gripper normalization;
     * after switching model, scale or weights, use [OodCalibration] to re-observe the
     * distribution and recalibrate.
     */
    const val OOD_TAU_DEFAULT: Float = 1.6f

    /** Minimum prefix length K for a decision: below it no decision is made (`ready=false`). */
    const val OOD_K_MIN_DEFAULT: Int = 8
}
