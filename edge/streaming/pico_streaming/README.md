# streaming

Real-time uplink of headset sensor data to a cloud relay, for Android (Kotlin + a small C++ JNI part).

Each camera frame is downscaled to 224×224, encoded as a single H.264 intra frame, packed into a binary
batch together with the headset pose and four tracker poses taken at the same instant, and sent over a
WebSocket. One batch carries exactly one video frame.

The package was extracted from a production data-collection app for a VR headset with hand trackers.
It contains the device-side pipeline only. The cloud relay that receives the batches is not included.

## Contents

| File | Role |
|---|---|
| `StreamController.kt` | Entry point. Owns the gates, threads and per-session state; wires all parts together. |
| `NativeScaler.kt` | JNI bindings for the 224² transform. |
| `cpp/stream_scale.cpp` | Pad → bilinear scale → BT.601 full-range RGB→YUV420, in one pass. |
| `cpp/CMakeLists.txt` | Builds `libstream_native.so`. |
| `Stream224Encoder.kt` | `MediaCodec` H.264 encoder: all-intra, fixed QP, SPS/PPS on every frame, raw Annex-B output. |
| `BatchAssembler.kt` | Builds the binary batch (header, slot headers, payloads). |
| `StreamCloudClient.kt` | Send-only WebSocket client (OkHttp) with a bounded drop-oldest queue and endless reconnect. |
| `PoseSampler.kt` | 200 Hz pose sampler with an in-memory ring; looks up the pose nearest to a frame timestamp. |
| `StreamTimeSource.kt` | Converts camera and "now" timestamps to the shared clock, with a wall-clock fallback. |
| `SensorTimebase.java` | BOOTTIME / MONOTONIC / camera timestamp conversions. |
| `StreamInterfaces.kt` | Integration points you implement: `PoseSource`, `WristFuser`, `StreamClock`. |
| `StreamConstants.kt` | Wire format, image transform and queue constants. |
| `StreamLog.kt` | Logging facade (logcat plus an optional host sink), with once/periodic helpers. |
| `NetDiag.kt` | One-line network state snapshot, attached to connect and stall logs. |

## Pipeline

```
camera callback thread                       StreamPipe thread                       sender thread
──────────────────────                       ─────────────────                       ─────────────
RGBA 1024×768                                                    
  │ NativeScaler (pad to 1024×1024,                                               
  │   scale to 224×224, RGB→YUV420)                                                 
  ▼                                                                              
YUV slot (4 slots, ~73.5 KB each) ──post──►  Stream224Encoder (H.264 intra, QP 26)
                                               │
                                               ▼
                                             BatchAssembler ◄── PoseSampler.findNearest(frame ts)
                                               │                  (headset + 4 trackers)
                                               ▼
                                             StreamCloudClient.enqueue ──queue(1)──►  WebSocket send
```

- The scaling step runs on the capture thread because the camera reuses its buffer for the next frame.
- If all four YUV slots are busy, the new frame is dropped and counted as `slot_busy_drops`.
- The send queue holds one batch. When it is full the oldest batch is dropped, so a slow link always
  sends the newest frame.

## Requirements

- Android 10 (API 29) or later. Fixed-QP encoding needs API 30 and encoder support for
  `BITRATE_MODE_CQ`; otherwise the encoder falls back to VBR at 600 kbps and reports it.
- OkHttp 4.x (uses `okhttp3` and `okio`).
- `org.json` (part of the Android SDK).
- NDK with CMake 3.22.1 or later.
- Permissions: `INTERNET` and `ACCESS_NETWORK_STATE`.
  Plain-text `ws://` also needs `android:usesCleartextTraffic="true"` on the `<application>` element.
- The device must allow a second hardware AVC encoder instance if the app records full-resolution video at the same time.

Compiled during extraction with Kotlin 2.2.10, `android.jar` API 34, OkHttp 4.12.0 and NDK 28 (arm64-v8a).

### Gradle

```kotlin
android {
    defaultConfig { minSdk = 29 }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
}

dependencies {
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
}
```

Keep the Kotlin package name `streaming`. The JNI symbols in `stream_scale.cpp` are named
`Java_streaming_NativeScaler_*`; if you move the classes to another package, rename those functions to match.

## What you provide

The pipeline depends on three interfaces in `StreamInterfaces.kt`. Their implementations are not part of this package.

| Interface | Called by | What it must do |
|---|---|---|
| `PoseSource` | `PoseSampler` thread, 200 times a second | Return the current headset pose and four tracker poses (roles LA, LB, RA, RB) as a `RoleFrame`. Read-only and fast. |
| `WristFuser` | `PoseSampler` thread, once per sample | Turn the raw hand markers into one wrist pose per hand. Stateful; a new instance is created for each session. Pass `null` as `fuserFactory` to skip it. |
| `StreamClock` | every frame and pose sample | Map BOOTTIME to a clock shared by all devices of a kit (µs). Return 0 when unavailable. `NoTimecodeClock` is a ready-made fallback. |

With `NoTimecodeClock`, all timestamps use the wall clock and are marked as `time_src = 2` (local) in the
stream, so the receiver can tell them apart from timecode-based timestamps.

Without a `WristFuser`, the LB and RA cells of slot #2 are sent as zero poses with the valid flag cleared.

## Usage

```kotlin
// Once, at app start
NetDiag.init(applicationContext)
StreamLog.sink = { line -> hostLogger.info(line) }   // optional

val clock: StreamClock = NoTimecodeClock               // or your timecode implementation
val controller = StreamController(clock)

// When the network config arrives (connect once, keep alive)
val config = """
{
  "cloud_host": "relay.example.com",
  "cloud_path": "/ingest/<unguessable-path>",
  "cloud_token": "<token>",
  "kit_id": "kit-01",
  "session_id": "session-123",
  "scheme": "wss"
}
"""
if (controller.configure(config, deviceId = "device-01", fwVer = "1.0.0")) {
    controller.startConnection()
}

// Warm-up, before a recording starts
val sampler = PoseSampler(
    provider = myPoseSource,
    timeSource = StreamTimeSource(clock),
    fuserFactory = { MyWristFuser() },                 // or null
)
sampler.start()

// Recording start
controller.setEpisodeName("20250101_120000_000")
controller.beginSession(
    sampler = sampler,
    cameraSourceRealtime = false,                      // true if SENSOR_TIMESTAMP source is REALTIME
    streamGateT0UnixMs = 0L,                           // > 0: open the gate at this shared-clock time
)

// In the camera callback, for every frame
controller.onSourceFrame(rgba, rowStride, pixelStride = 4, srcW = 1024, srcH = 768, sensorTsNs = ts)

// Recording end (the connection stays open)
controller.endSession()
sampler.stop()
```

### Config fields

| Field | Required | Meaning |
|---|---|---|
| `cloud_host` | yes | Relay host name, without scheme. |
| `cloud_path` | yes | WebSocket path; a leading `/` is added if missing. Treated as a secret. |
| `cloud_token` | yes | Sent in the `X-Stream-Token` handshake header. Treated as a secret. |
| `kit_id` | strongly recommended | Plain-text kit id. The relay groups connections into rooms by this value. |
| `session_id` | no | Hashed into the batch header. Can also be set later with `setSessionId`. |
| `scheme` / `use_tls` | no | `"ws"` or `"wss"`, or a boolean `use_tls`. Defaults to `wss`. |

If any of the first three fields is missing, `configure` returns `false` and nothing is streamed.

### Lifecycle and gates

| Gate | Opens | Closes |
|---|---|---|
| Connection | `startConnection()` | Never by recording events. `StreamCloudClient.stop()` only on shutdown. |
| Stream | `beginSession()` (immediately, or at `streamGateT0UnixMs`) or `setStreaming(true)` | `setStreaming(false)` or `endSession()` |

Frames are only processed while `isStreaming` is true (stream gate open and session active).
`onSourceFrame` checks this itself, so the camera callback can call it unconditionally.

Use `streamGateT0UnixMs` to keep the camera and sampler warm during a countdown without uploading anything,
and to have every device of a kit start at the same instant.

## Wire format

All multi-byte fields are **little-endian**. Ids are hashed with 64-bit FNV-1a over UTF-8.

### Batch

```
| batch header (64 B) | 5 × slot header (12 B) | slot 0 payload | slot 1 payload | ... | slot 4 payload |
```

Structural invariant, checked before every send: `124 + Σ payload_len == batch length`.
Batch size varies with image content; the hard cap is 256 KB.

### Batch header

| Offset | Size | Field | Value |
|---|---|---|---|
| 0x00 | 4 | magic | ASCII `DGB1` |
| 0x04 | 1 | proto_ver | 1 |
| 0x05 | 1 | slot_table_ver | 1 |
| 0x06 | 1 | role | 1 = headset |
| 0x07 | 1 | flags | bit 3: 1 = `frame_ts_ns` from the local clock (degraded) |
| 0x08 | 1 | slot_count | 5 |
| 0x09 | 3 | padding | 0 |
| 0x0C | 8 | kit_id hash | FNV-1a(`kit_id`) |
| 0x14 | 8 | device_id hash | FNV-1a(`deviceId`) |
| 0x1C | 8 | frame_ts_ns | Timestamp of this batch's video frame, ns |
| 0x24 | 8 | session_id hash | FNV-1a(`session_id`), 0 if empty |
| 0x2C | 8 | episode_name | Digits of `yyyyMMdd_HHmmss_SSS` as an integer, 0 when idle |
| 0x34 | 4 | batch_seq | Increments once per frame, including frames dropped locally |
| 0x38 | 8 | t_sent_unix_ms | Filled right before the socket write |

`episode_name` is reversible: split the 17 digits back into `yyyyMMddHHmmssSSS`. Every device of a kit
must derive it from the same start time and timezone.

A gap in `batch_seq` on the receiving side is the only sign of a batch dropped on the device.

### Slot header

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | status: 0 = OK, 1 = no hardware, 2 = invalid now |
| 1 | 1 | invalid_reason (only when status = 2) |
| 2 | 2 | sample_count |
| 4 | 4 | dropped_total (always 0) |
| 8 | 4 | payload_len |

`invalid_reason`: 0 none, 1 not connected, 2 uncalibrated, 3 stale, 4 out of range, 5 hardware error,
6 service not ready.

### Slots

| Slot | Content | Payload |
|---|---|---|
| 0 | Video | One H.264 Annex-B access unit, SPS/PPS included. **No sample header**; its timestamp is `frame_ts_ns`. |
| 1 | Headset pose | 1 pose sample |
| 2 | Trackers | 4 pose samples in fixed order: LA, **fused left wrist**, **fused right wrist**, RB |
| 3 | E-skin | none (status 1) |
| 4 | Gripper | none (status 1) |

In slot #2, the second and fourth raw markers (LB, RA) are replaced by the `WristFuser` output, so
consumers that read those two cells as wrists get real wrist poses without a format change.

If the pose ring is still empty (the first milliseconds of a session), slots 1 and 2 are sent with
status 2 and reason 6.

### Pose sample (44 B)

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | sample_seq (per slot) |
| 4 | 8 | ts_ns |
| 12 | 1 | time_src: 1 = shared timecode, 2 = local clock |
| 13 | 1 | flags: bit 0 = valid |
| 14 | 2 | body_len = 28 |
| 16 | 28 | 7 × float32: qx, qy, qz, qw, px, py, pz |

The pose is the sample in the 200 Hz ring whose timestamp is closest to the frame timestamp.

### Register message

Sent as a text frame right after the WebSocket opens. Batches are dropped until it has been sent.

```json
{
  "type": "register",
  "role": "pico-record",
  "conn": "data",
  "kit_id": "kit-01",
  "device_id": "device-01",
  "session_id": "session-123",
  "fw_ver": "1.0.0",
  "proto_ver": 1,
  "slot_table_ver": 1,
  "time_src": "timecode",
  "capabilities": { "slots": [1, 1, 1, 0, 0] }
}
```

`time_src` is `"local_mono"` when the shared clock is not locked at session start.

## Image transform

These details must match whatever produced the training data. Changing any of them does not raise an
error; it silently changes the images the model sees.

| Step | Value |
|---|---|
| Source | 1024 × 768 RGBA. Any other size is rejected (`rc = -100`). |
| Padding | 128 rows of black at top and bottom → 1024 × 1024. Padding is done in RGB. |
| Scaling | Bilinear, half-pixel centres, no antialiasing, scale = 1024/224 computed in double. |
| Rounding | Round half up, clamp to 0–255. |
| Colour | BT.601 **full range**. Chroma 4:2:0 taken from the top-left pixel of each 2×2 block. |
| Layout | NV12 if the encoder supports it, otherwise I420. |

Output rows 28–195 hold image content; the rest are black.

The encoder does not write colour information into the SPS VUI. Decoders must treat the stream as
full-range BT.601; a decoder that assumes the H.264 default (limited range) will show wrong levels.

## Encoder

- Every frame is an I-frame (`KEY_I_FRAME_INTERVAL = 0`). There is no GOP.
- Fixed QP 26 via `BITRATE_MODE_CQ` and `KEY_VIDEO_QP_*_MIN/MAX` when available.
  Otherwise VBR at 600 kbps. The mode in use is available from `actualRateControl()`.
- SPS/PPS are prepended to every frame, either by the encoder or manually from the cached codec config.
- Hardware encoders are preferred over software ones.

## Connection behaviour

- Connects at `startConnection()` and reconnects forever, with backoff from 200 ms doubling up to 5 s.
- No WebSocket ping and no application heartbeat. A half-open connection is detected only through the
  send-stall diagnostics.
- While not connected or not registered, batches are dropped. There is no offline buffer.
- OkHttp's own send buffer is unbounded, so the sender waits until it is below 64 KB before handing over
  the next batch. Above 128 KB the connection is logged as stalled.
- The token and path never appear in logs. Logs show `cloud=<host>/<redacted>`.
- `kit_id` and `deviceId` are captured when the client is first configured. A later `configure` with a
  different `kit_id` logs an error; restart the app to apply it.

## Threads

| Thread | Work |
|---|---|
| camera callback (yours) | `onSourceFrame`: scale and colour-convert into a YUV slot |
| `StreamPipe` | encode, look up pose, assemble, enqueue |
| `PoseSampler` | 200 Hz pose reads and wrist fusion |
| `StreamCloudConnect` | connect and reconnect loop |
| `StreamCloudSender` | dequeue and write to the socket |
| `StreamGate` | wait for `streamGateT0UnixMs` (only when T0 > 0) |
| `StreamStall` | video stall watchdog |

## Diagnostics

- **Logs**: logcat tag `StreamChain`, lines prefixed with a stage such as `[stream.in]`, `[stream.enc]`,
  `[stream.asm]`, `[cloud.try]`, `[cloud.send]`. Per-frame events are only logged the first time and then
  as periodic counters, so logs stay small. The first occurrence of each step (first frame in, first frame
  scaled, first NAL, first batch enqueued, first batch sent) shows where the chain breaks.
- **Snapshot**: `controller.snapshotJson()` returns counters (frames in/scaled/encoded, drops, batch_seq,
  pose samples), encoder state and connection stats. It contains no credentials.
- **Video stall**: if no frame is encoded for 500 ms while the gate is open, `stallListener` is called once.
  Use it to tell the operator; otherwise a dead camera produces no batches and no error.
- **Network snapshot**: connect, failure and stall logs include `net{...}` with the active transport,
  validation state, IPv4 addresses and default route.

## Not included

- The cloud relay and any consumer of the batches.
- A `PoseSource` for a specific headset SDK.
- A `WristFuser` implementation.
- A `StreamClock` backed by timecode hardware.
- Local recording to disk; this package only streams.
