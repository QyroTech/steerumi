# Wire protocol

## Transport and registration

By default the relay listens on `127.0.0.1:8080` and serves `/healthz` and the WebSocket endpoints `/dagger/<path-secret>` and `/dagger/<path-secret>/ctrl`. Provide the single header `X-Dagger-Token` on upgrade. Both secrets are local configuration, not literal examples. Use the `/ctrl` path for head control; use the base path for device data and model roles. Keep the path and header out of logs.

The first WebSocket message must be one UTF-8 JSON object of type `register`. A typical device registration, using a synthetic kit and no host identity:

```json
{"type":"register","role":"pico-record","conn":"data","kit_id":"demo-kit","device_id":"demo-head","proto_ver":1,"slot_table_ver":1}
```

- Rooms are keyed by the trimmed, case-sensitive `kit_id`, matching `[A-Za-z0-9_-]{1,64}`. `DAGGER_BANNED_KIT_IDS` can reject known legacy placeholders in a deployment.
- The head registers `pico-record/data` and `pico-record/ctrl` on separate sockets. Hands use `umi-left/data` and `umi-right/data`. A new matching device connection can replace the previous room slot.
- Wait for `register_ack` and check `accepted`. Rejections include `bad_request`, `bad_kit_id`, `room_not_found`, or `model_identity_mismatch` as applicable. Room state is routing/state bookkeeping, not authorization.
- A registered head `ctrl` can request `dagger_model_apply` with `kit_id`, `msg_id`, `model_version`, and `run_id`, plus an optional `model_path` for a selected checkpoint. Legacy `dagger_*` aliases are also accepted. Check the corresponding `dagger_model_apply_ack`; common errors include `scheduler_unavailable`, `model_not_found`, `capacity_exhausted`, and `kit_id_mismatch`. Do not interpret `starting` as ready.
- A ready model registers on the relay as `model/model` with the same `kit_id`, `model_version`, and `run_id`. A separate `model_prediction` socket uses `conn: ""` and the same identity. Text messages of type `model_prediction` are forwarded to that room's control socket. `dagger_room_state` and `alignment_status` on control are asynchronous; correlate replies by `type` and, when applicable, `msg_id`.

## Device frame layout

One binary WebSocket message is one `DGB1` batch. Numbers are little-endian. It begins with a 64-byte batch header and five 12-byte slot headers, followed by the slot payloads in order: video, head pose, tracker, skin, gripper.

- Batch header: magic at `0x00`; protocol and slot-table versions at `0x04/0x05`; role and flags at `0x06/0x07`; slot count at `0x08`. Role codes 1, 2, 3 are head, left and right.
- Identity hashes are unsigned 64-bit: kit at `0x0C`, device at `0x14`, session at `0x24`, episode at `0x2C`. Exposure timestamp is signed 64-bit nanoseconds at `0x1C`; sequence is unsigned 32-bit at `0x34`; send wall-clock milliseconds are unsigned 64-bit at `0x38`.
- Each slot header encodes status at byte 0, unsigned 16-bit sample count at byte 2, and unsigned 32-bit payload length at byte 8. Slot lengths must match the payload exactly. Use the parser and synthetic fixture builder in [`src/protocol.py`](../src/protocol.py) and [`src/batch_align.py`](../src/batch_align.py) as the source of truth.
- Alignment uses exposure timestamps from a common clock domain, not network arrival or send times. Wall-clock fallback is opt-in (`--allow-wallclock-domain`).

## Aligned model subscription

Connect to `ws://127.0.0.1:8766/` with the same token. Register as `model/model` with the **already running** room and model identity, and wait for an accepted ACK. This is a separate subscription, not the model's relay registration. A single `aligned_frame` is a little-endian uint32 JSON byte length, UTF-8 JSON, then head/left/right image blobs sized by `views.head.nbytes`, `views.left.nbytes`, and `views.right.nbytes`. An `APR1` message is that four-byte prefix followed by two complete frames: current, then historical. Use the three sizes in each frame's metadata to find its boundary. Despite its legacy name, `t_unix_ms` is an exposure time and may not be Unix wall time.

Compatibility mode (`DAGGER_PHASE2_ENABLED=0`) is explicitly single-session, and its unauthenticated output **must** remain on loopback. Prefer room mode.

## Alignment status

The server sends an `alignment_status` JSON message to the registered `pico-record/ctrl` connection about every three seconds. No ACK is required. Example from room mode with no aligned frames in the reporting window:

```json
{
  "type": "alignment_status",
  "kit_id": "demo-kit",
  "seq": 13,
  "window_ms": 3000,
  "server_time_unix_ms": 1793088003000,
  "aligned_frames": 0,
  "align_tolerance_ms": 25.0,
  "left_head_min_diff_ms": 42.5,
  "right_head_min_diff_ms": null
}
```

- `kit_id` is included in room mode. `seq` increases within the room and does not reset when its control connection reconnects. Reports are not queued for offline clients; under backpressure only the latest pending report is kept, so the sequence can skip values.
- `window_ms` is the elapsed sampling interval measured by the server's monotonic clock. `server_time_unix_ms` is the wall-clock time when the interval ended, not an exposure timestamp.
- `aligned_frames` counts matched head/left/right triplets, not predictions or re-sent historical frames. `align_tolerance_ms` reports the configured matching tolerance (default 25 ms).
- `left_head_min_diff_ms` and `right_head_min_diff_ms` are present only when `aligned_frames` is zero. Each is the smallest absolute exposure-time difference between a head frame and a candidate from that side during the interval, rounded to three decimal places. `null` means no comparable candidate, not a zero difference. The two minima may come from different head frames. Counts and minima reset after each interval.
