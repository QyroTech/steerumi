package streaming;

import android.os.SystemClock;

/**
 * Unifies the time bases of the different sensors.
 *
 * <p>The single host reference clock is <b>CLOCK_BOOTTIME</b> ({@code SystemClock.elapsedRealtimeNanos()}).
 * Every sensor timestamp is converted to BOOTTIME first, then mapped to unified time by the shared clock.</p>
 *
 * <p>The three monotonic sources on Android:</p>
 * <ul>
 *   <li>{@code System.nanoTime()} = CLOCK_MONOTONIC (pauses during sleep).</li>
 *   <li>{@code SystemClock.elapsedRealtimeNanos()} = CLOCK_BOOTTIME (keeps running during sleep).</li>
 *   <li>Camera {@code SENSOR_TIMESTAMP}: with source=UNKNOWN it is on the same base as {@code System.nanoTime()}
 *       (MONOTONIC); with source=REALTIME it is BOOTTIME.</li>
 * </ul>
 *
 * <p>The device does not deep-sleep while recording, so the BOOTTIME − MONOTONIC difference
 * ({@link #bootMinusMonoNs}) is constant and only needs to be measured once at start.</p>
 */
public final class SensorTimebase {

    /** BOOTTIME − MONOTONIC in ns (measured at start, constant during recording). */
    private volatile long bootMinusMonoNs;
    /** Whether the camera SENSOR_TIMESTAMP source is REALTIME (BOOTTIME); false = UNKNOWN (MONOTONIC). */
    private volatile boolean cameraSourceIsRealtime;

    public SensorTimebase() {
        measure();
        this.cameraSourceIsRealtime = false;
    }

    /** Read both clocks and refresh the constant BOOTTIME − MONOTONIC offset. Call once at start. */
    public void measure() {
        // Read back to back to minimise drift between the two reads
        long mono = System.nanoTime();
        long boot = SystemClock.elapsedRealtimeNanos();
        this.bootMinusMonoNs = boot - mono;
    }

    /** Set from the camera capability SENSOR_INFO_TIMESTAMP_SOURCE (REALTIME = true). */
    public void setCameraSourceRealtime(boolean realtime) {
        this.cameraSourceIsRealtime = realtime;
    }

    public long getBootMinusMonoNs() {
        return bootMinusMonoNs;
    }

    public boolean isCameraSourceRealtime() {
        return cameraSourceIsRealtime;
    }

    public String cameraTimestampSourceName() {
        return cameraSourceIsRealtime ? "REALTIME" : "UNKNOWN";
    }

    /** Offset added to a camera timestamp to get BOOTTIME (0 for a REALTIME source, otherwise bootMinusMonoNs). */
    public long cameraSensorToBootOffsetNs() {
        return cameraSourceIsRealtime ? 0L : bootMinusMonoNs;
    }

    // ------------------------- Pure conversions (unit-testable, no Android dependency) -------------------------

    /** CLOCK_MONOTONIC (nanoTime) → BOOTTIME. */
    public static long monotonicToBoot(long monoNanoTime, long bootMinusMonoNs) {
        return monoNanoTime + bootMinusMonoNs;
    }

    /** Camera SENSOR_TIMESTAMP → BOOTTIME. */
    public static long sensorToBoot(long sensorTs, boolean cameraSourceIsRealtime, long bootMinusMonoNs) {
        return cameraSourceIsRealtime ? sensorTs : sensorTs + bootMinusMonoNs;
    }

    // ------------------------- Instance convenience methods -------------------------

    public long monotonicToBoot(long monoNanoTime) {
        return monotonicToBoot(monoNanoTime, bootMinusMonoNs);
    }

    public long sensorToBoot(long sensorTs) {
        return sensorToBoot(sensorTs, cameraSourceIsRealtime, bootMinusMonoNs);
    }

    /** Current BOOTTIME ("now" on the single reference clock). */
    public static long nowBootNs() {
        return SystemClock.elapsedRealtimeNanos();
    }
}
