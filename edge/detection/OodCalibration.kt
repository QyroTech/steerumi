package policyood

import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicLong

/**
 * **ES distribution observation stats**: collects the empirical distribution of ES and
 * produces a "τ candidate → trigger rate" table.
 *
 * τ is normally a fixed constant (see [OodConstants.OOD_TAU_DEFAULT] = 1.6); this class
 * **is not used to choose τ** — only to observe the ES distribution and judge whether that
 * threshold's actual trigger rate is reasonable.
 *
 * The three tables answer three questions:
 * 1. **Quantile table** — what magnitude does ES actually land in?
 * 2. **τ candidate trigger-rate table** — which τ yields "N triggers per minute"?
 *    (Derived backwards from an acceptable trigger rate; needs no labelled data.)
 * 3. **Quantiles bucketed by K** — answers "does the prefix need its own threshold per K":
 *    if the buckets broadly agree, a scalar τ is a **well-supported** simplification;
 *    if they drift clearly, a τ(K) table is mandatory.
 *
 * ⚠ This class **only measures, never decides**; `is_ood` plays no part here.
 *
 * Threading: `add` is called only by the evaluation thread; `report*` / `toJson` may be
 * called from other threads, so all shared state is `synchronized` (≈20ns uncontended,
 * negligible next to the µs-level solve per round).
 */
class OodCalibration {

    companion object {
        /**
         * τ candidate ladder: a **geometric series** spanning four orders of magnitude.
         *
         * ⚠ Deliberately not narrowed to the estimated magnitude — after normalization the
         *   scale of ES is unknown in advance. The ladder covers 0.01~50, so a meaningful
         *   trigger rate can be read off wherever ES lands.
         */
        val TAU_CANDIDATES = doubleArrayOf(
            0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0,
        )

        /** Reservoir capacity: 2048 Doubles = 16KB per bucket, 80KB across the 5 buckets. */
        const val RESERVOIR_CAP = 2048

        /** **Upper bound (inclusive)** of each K bucket. Aligned with the 50 steps; the last bucket must take 50. */
        val K_BUCKET_HI = intArrayOf(15, 25, 35, 50)

        private fun bucketName(i: Int): String {
            val lo = if (i == 0) 1 else K_BUCKET_HI[i - 1] + 1
            return "K${lo}-${K_BUCKET_HI[i]}"
        }
    }

    /**
     * Fixed-capacity reservoir sampling: once the sample count exceeds capacity, entries are
     * **replaced equiprobably**, giving an unbiased sample.
     *
     * Why not a fixed-width histogram: the magnitude of ES is unknown (could be 0.01, could
     * be 50), and fixed-width binning would crush the whole distribution into one bin. The
     * reservoir assumes nothing about scale.
     * ⚠ The random seed is **hard-coded**, so replaying the same session yields the same
     * sample (easy to reproduce and reconcile).
     */
    private class Reservoir {
        val buf = DoubleArray(RESERVOIR_CAP)
        var n = 0
        var seen = 0L
        var min = Double.POSITIVE_INFINITY
        var max = Double.NEGATIVE_INFINITY
        var sum = 0.0
        private val rnd = java.util.Random(0x5EEDL)

        fun add(v: Double) {
            seen++
            sum += v
            if (v < min) min = v
            if (v > max) max = v
            if (n < buf.size) {
                buf[n++] = v
            } else {
                // The seen-th sample enters the pool with probability cap/seen (classic Algorithm R)
                val j = (rnd.nextDouble() * seen).toLong()
                if (j < buf.size) buf[j.toInt()] = v
            }
        }

        fun quantiles(): String {
            if (n == 0) return "(no samples)"
            val a = buf.copyOf(n)
            a.sort()
            fun q(p: Double): Double {
                var idx = Math.ceil(p * a.size).toInt() - 1
                if (idx < 0) idx = 0
                if (idx >= a.size) idx = a.size - 1
                return a[idx]
            }
            return ("n=%d min=%.6f p25=%.6f p50=%.6f p75=%.6f p90=%.6f p95=%.6f p99=%.6f max=%.6f avg=%.6f")
                .format(seen, min, q(0.25), q(0.50), q(0.75), q(0.90), q(0.95), q(0.99), max, sum / seen)
        }

        fun toJson(): JSONObject {
            val o = JSONObject().put("n", seen).put("sampled", n)
            if (n == 0) return o
            val a = buf.copyOf(n)
            a.sort()
            fun q(p: Double): Double {
                var idx = Math.ceil(p * a.size).toInt() - 1
                if (idx < 0) idx = 0
                if (idx >= a.size) idx = a.size - 1
                return a[idx]
            }
            return o.put("min", min).put("max", max).put("avg", sum / seen)
                .put("p25", q(0.25)).put("p50", q(0.50)).put("p75", q(0.75))
                .put("p90", q(0.90)).put("p95", q(0.95)).put("p99", q(0.99))
        }

        fun clear() {
            n = 0; seen = 0L; sum = 0.0
            min = Double.POSITIVE_INFINITY; max = Double.NEGATIVE_INFINITY
        }
    }

    private val global = Reservoir()
    private val buckets = Array(K_BUCKET_HI.size) { Reservoir() }

    /** **Exact** count of crossings per τ candidate (not a sampling estimate). */
    private val tauHits = LongArray(TAU_CANDIDATES.size)

    /** Total number of evaluations counted (= number of ready=true evaluations). */
    private val total = AtomicLong(0)

    /** Record one evaluation with `ready=true`. */
    fun add(energyScore: Double, k: Int) {
        if (!energyScore.isFinite()) return
        synchronized(this) {
            total.incrementAndGet()
            global.add(energyScore)
            var bi = K_BUCKET_HI.size - 1
            for (i in K_BUCKET_HI.indices) {
                if (k <= K_BUCKET_HI[i]) { bi = i; break }
            }
            buckets[bi].add(energyScore)
            for (i in TAU_CANDIDATES.indices) {
                // Same convention as the decision path: strictly greater
                if (energyScore > TAU_CANDIDATES[i]) tauHits[i]++
            }
        }
    }

    fun sampleCount(): Long = total.get()

    /** Table 1: global ES quantiles. */
    fun quantileLine(): String = synchronized(this) { "ES distribution " + global.quantiles() }

    /**
     * Table 2: τ candidate → trigger rate.
     *
     * @param evalPerSec evaluation rate (evaluations/second), used to turn the trigger rate
     *   into "roughly how often". No conversion when <=0.
     */
    fun tauTableLine(evalPerSec: Double): String {
        // ⚠ Must be a block-body function: Kotlin does not allow `return` in an
        //   expression-body function ("Returns are not allowed for functions with expression body").
        synchronized(this) {
            val n = total.get()
            if (n == 0L) return "τ candidate table (no samples)"
            val sb = StringBuilder("τ candidate table (n=").append(n).append(" strict >) ")
            for (i in TAU_CANDIDATES.indices) {
                val hit = tauHits[i]
                val pct = hit * 100.0 / n
                sb.append("τ=").append("%.2f".format(TAU_CANDIDATES[i]))
                    .append("→").append("%.1f%%".format(pct))
                if (evalPerSec > 0.0 && hit > 0L) {
                    val everySec = n / (hit * evalPerSec)
                    sb.append("(about once every ").append("%.1fs".format(everySec)).append(")")
                } else if (hit == 0L) {
                    sb.append("(no triggers)")
                }
                if (i != TAU_CANDIDATES.size - 1) sb.append("  ")
            }
            return sb.toString()
        }
    }

    /**
     * Table 3: quantiles bucketed by K — answers "does τ really need to vary with K".
     *
     * How to read: if p50/p95 broadly agree across buckets → a scalar τ is acceptable
     * (and backed by data); if they drift monotonically with K → switch to a τ(K) table.
     */
    fun kBucketLines(): List<String> = synchronized(this) {
        buckets.indices.map { i -> "ES distribution [${bucketName(i)}] " + buckets[i].quantiles() }
    }

    /** Emit all three tables at once (end of session / low-frequency logging). */
    fun report(evalPerSec: Double): String {
        val sb = StringBuilder()
        sb.append("── Three ES distribution tables for diagnostics ──\n")
        sb.append("  ").append(quantileLine()).append('\n')
        sb.append("  ").append(tauTableLine(evalPerSec)).append('\n')
        for (l in kBucketLines()) sb.append("  ").append(l).append('\n')
        sb.append("  Check the trigger rate near τ=1.6 and the distributions by K. ")
        sb.append("Consider adjusting τ if either looks unusual.\n")
        // ⚠ This line must be printed with it, else "roughly how often" is read as the real trigger interval
        sb.append("  Table 2 estimates intervals from the evaluation rate. Each chunk gets about 36 evaluations, ")
        sb.append("and the first OOD decision ends the remaining evaluations, so actual triggers are much closer together. ")
        sb.append("Use Table 2 to compare sensitivity and measure actual intervals in operation (evaluation rate=")
        sb.append("%.1f/s)".format(evalPerSec))
        return sb.toString()
    }

    fun toJson(): JSONObject = synchronized(this) {
        val cand = JSONArray()
        val n = total.get()
        for (i in TAU_CANDIDATES.indices) {
            cand.put(
                JSONObject()
                    .put("tau", TAU_CANDIDATES[i])
                    .put("hits", tauHits[i])
                    .put("rate_pct", if (n > 0L) tauHits[i] * 100.0 / n else 0.0),
            )
        }
        val bk = JSONObject()
        for (i in buckets.indices) bk.put(bucketName(i), buckets[i].toJson())
        JSONObject()
            .put("n", n)
            .put("es", global.toJson())
            .put("tau_candidates", cand)
            .put("es_by_k_bucket", bk)
    }

    fun reset() = synchronized(this) {
        total.set(0)
        global.clear()
        for (b in buckets) b.clear()
        java.util.Arrays.fill(tauHits, 0L)
    }
}
