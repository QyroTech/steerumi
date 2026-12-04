# UMI Streamed Upload (minimal open-source package)

中文版：[README.zh-CN.md](README.zh-CN.md)

A self-contained C++17 library that streams multimodal capture data
(video + tactile skin + gripper) to a cloud ingest service over a persistent
WebSocket connection.

This package contains six implementation files and their headers:

| Implementation file | Header | Role |
|---|---|---|
| `src/umi_dagger_batch.cpp` | `umi_dagger_batch.hpp` | Binary batch layout and serialization (batch header, 5 slot headers, sample headers) |
| `src/umi_dagger_sample_ring.cpp` | `umi_dagger_sample_ring.hpp` | Timestamped sample ring; returns the sample nearest to a video frame timestamp |
| `src/umi_dagger_sendq.cpp` | `umi_dagger_sendq.hpp` | Bounded send queue; drops the oldest batch under congestion to keep latency bounded |
| `src/umi_dagger_224.cpp` | `umi_dagger_224.hpp` | 224×224 all-intra H.264 encoder branch (GStreamer / Rockchip MPP) |
| `src/umi_dagger_cloud_ws.cpp` | `umi_dagger_cloud_ws.hpp` | Cloud WebSocket client: TLS, upgrade, register, binary frames, keepalive, reconnect |
| `src/umi_dagger_stream.cpp` | `umi_dagger_stream.hpp` | Orchestration: streaming gate, batch assembly, dispatch to the send queue |

`include/umi/stream/json_minimal.hpp` is a header-only helper used by the cloud
client for JSON escaping.

---

## 1. Data flow

```
 push_raw_frame()  (video, per frame)         push_skin_sample() / push_gripper_sample()  (100 Hz)
        │                                                    │
        ▼                                                    ▼
 umi_dagger_224.cpp                                    umi_dagger_sample_ring.cpp
 pad 1920×1536→1920×1920 (RGB, black)                  keep a short history of samples
 resize → 224×224
 NV12 → H.264 (gop=1, every frame IDR)
        │                                                    │
        ▼                                                    │
 umi_dagger_stream.cpp: on_nal_ready() ── nearest sample ───┘
        │
        ▼
 umi_dagger_batch.cpp: batch = 64 B header + 5×12 B slots + payloads
        │
        ▼
 umi_dagger_sendq.cpp: bounded queue (capacity = 1 batch, drop oldest)
        │
        ▼
 umi_dagger_cloud_ws.cpp: TCP/TLS + WS upgrade + register + binary frames
        │
        ▼
      cloud
```

## 2. The six files in detail

### `umi_dagger_batch.cpp` — wire format

A batch always carries five slots in a fixed order:

| Slot | Content |
|---|---|
| `#0` | 224×224 video frame; the payload is a raw Annex-B NAL and its timestamp lives in the batch header |
| `#1` | head pose (optional modality) |
| `#2` | tracker (optional modality) |
| `#3` | tactile skin: one sample (16-byte sample header + body) |
| `#4` | gripper: one sample, `float32` opening distance in millimetres |

Slots `#1` and `#2` are reserved for sources that carry headset pose and tracker
data. Every source still emits all five slot headers; when a source has no such
sensor, the slot is written with status `kNoHardware` (value 1) and an empty
payload. This lets a receiver distinguish "this source has no such sensor" from
a lost or corrupted sample.

All integers are little-endian. Identity fields (`kit_id`, `device_id`,
`session_id`, `episode_id`) are 8-byte FNV-1a hashes. `BatchWriter::finish()`
seals the batch; `structurally_valid()` checks `124 + Σpayload_len == size`.

### `umi_dagger_sample_ring.cpp` — sample history

Thread-safe ring of timestamped samples. The sampling thread calls `push()`;
the batching thread calls `nearest(frame_ts_ns)` to attach the sample closest to
each video frame. Timestamps are nanoseconds.

### `umi_dagger_sendq.cpp` — bounded queue

Keeps at most one batch by default (configured in `umi_dagger_cloud_ws.hpp`), so
a slow link drops old frames instead of growing memory. Safe downstream because
every encoded frame is a keyframe. Also tracks queue depth and per-batch dwell
time for latency diagnostics.

### `umi_dagger_224.cpp` — 224×224 encoding

A dedicated GStreamer pipeline fed by `push_frame()`:

```
appsrc → videoconvert(RGB) → videobox pad → videoscale 224×224
       → videoconvert(NV12) → mpph264enc(gop=1, each-idr)
       → h264parse(byte-stream) → appsink → NAL callback
```

Transform constants (padding, scale, rate control) live in `Umi224Spec` in the
header. Without GStreamer the file compiles to a stub and `start()` returns false.

### `umi_dagger_cloud_ws.cpp` — cloud connection

A send-only connection worker:

- parses `ws://host[:port]/path` or `wss://...`;
- connects TCP, optionally performs TLS, sends the WebSocket upgrade with an
  optional `X-Dagger-Token` header;
- sends a `register` text frame describing role, kit, session, firmware and slot
  capabilities `[1,0,0,1,1]`;
- sends queued batches as masked binary frames;
- sends a ping after 15 s of idleness and reconnects with exponential backoff
  (500 ms → 5 s) after any failure.

The endpoint URL, path and token are treated as credentials and never logged.

### `umi_dagger_stream.cpp` — orchestration

Owns the encoder, both sample rings, the cloud client and the streaming gate.
Its public API is the integration surface:

- `push_raw_frame(data, len, w, h, ts_ns)` — call once per captured frame,
  before local encoding;
- `push_skin_sample(body, len, ts_ns)` and
  `push_gripper_sample(body, len, ts_ns)` — call from the sensor poll;
- `on_record_start(session_id)` / `on_dagger_record_start()` /
  `on_record_end()` — open and close the gate.

## 3. Threading model

| Thread | Work |
|---|---|
| capture callback | `DaggerStream::push_raw_frame` (copies into GStreamer appsrc) |
| GStreamer appsink | `on_nal_ready`: batch assembly + non-blocking enqueue |
| sensor poll | `push_skin_sample` / `push_gripper_sample` (mutex-protected ring) |
| cloud worker | pop queue → WS binary write; reconnect with backoff |
| control thread | `on_record_start` / `on_dagger_record_start` / `on_record_end` |

## 4. Requirements

- C++17 compiler
- OpenSSL (TLS, SHA-1 for the WebSocket handshake, random framing masks)
- GStreamer 1.0 + `gstreamer-app-1.0`
- Rockchip `mpph264enc` element for hardware H.264 (on RK3588)
- CMake ≥ 3.16

Without GStreamer the library still builds; the 224 branch becomes a stub.

## 5. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This produces the static library `libumi_stream.a`. Link the library into your
application and call the `DaggerStream` API listed above.

## 6. Configuration and credentials

`DaggerCloudConfig` (`umi_dagger_cloud_ws.hpp`) holds the endpoint URL, optional
token, role, kit id, device id, session id, firmware version and time source.
No endpoint or token is hardcoded. Do not log `url`, `path` or `token`; they are
credentials.
