"""Validate and unpack DGB1 device batches."""

from __future__ import annotations

import json
import struct
from typing import Any

BATCH_HEADER_LEN = 64
SLOT_HEADER_LEN = 12
SLOT_COUNT = 5
METADATA_LEN = BATCH_HEADER_LEN + SLOT_HEADER_LEN * SLOT_COUNT

SLOT_COUNT_OFFSET = 0x08
PAYLOAD_LEN_OFFSET_IN_SLOT = 0x08
MAX_FRAME_BYTES = 256 * 1024

PROTO_VER_OFFSET = 0x04
SLOT_TABLE_VER_OFFSET = 0x05
FRAME_TS_NS_OFFSET = 0x1C
BATCH_SEQ_OFFSET = 0x34
SENT_UNIX_MS_OFFSET = 0x38

MAGIC = b"DGB1"
PAYLOAD_LEN_OFFSETS = tuple(
    BATCH_HEADER_LEN + SLOT_HEADER_LEN * i + PAYLOAD_LEN_OFFSET_IN_SLOT for i in range(SLOT_COUNT)
)

ROLE_NAMES = {1: "pico-record", 2: "umi-left", 3: "umi-right", 4: "pico-record-2"}
SLOT_NAMES = ("video", "head_pose", "tracker", "skin", "gripper")


class ValidationError(Exception):
    def __init__(self, status: str, reason: str, frame_len: int, slot_count: int) -> None:
        self.status = status
        self.reason = reason
        self.frame_len = frame_len
        self.slot_count = slot_count
        super().__init__(f"{status}: {reason}")


def _slot_count_or_unknown(frame: bytes) -> int:
    if len(frame) <= SLOT_COUNT_OFFSET:
        return -1
    return frame[SLOT_COUNT_OFFSET]


def _validation_error(reason: str, frame: bytes, slot_count: int | None = None) -> ValidationError:
    return ValidationError(
        "INVALID",
        reason,
        len(frame),
        _slot_count_or_unknown(frame) if slot_count is None else slot_count,
    )


def validate_frame(frame: bytes, max_frame_bytes: int = 0) -> None:
    """Check the 124-byte header and five payload lengths without reading the images."""
    if max_frame_bytes <= 0:
        max_frame_bytes = MAX_FRAME_BYTES
    frame_len = len(frame)
    if frame_len < METADATA_LEN:
        raise _validation_error("frame_too_short", frame)
    if frame_len > max_frame_bytes:
        raise _validation_error("frame_too_large", frame)
    if frame[: len(MAGIC)] != MAGIC:
        raise _validation_error("invalid_magic", frame, frame[SLOT_COUNT_OFFSET])
    slot_count = frame[SLOT_COUNT_OFFSET]
    if slot_count != SLOT_COUNT:
        raise _validation_error("invalid_slot_count", frame, slot_count)
    _check_payload_lens(frame, max_frame_bytes)


def _check_payload_lens(frame: bytes, max_frame_bytes: int) -> None:
    max_payload = max_frame_bytes - METADATA_LEN
    total = 0
    for off in PAYLOAD_LEN_OFFSETS:
        size = struct.unpack_from("<I", frame, off)[0]
        if size > max_payload or total > max_payload - size:
            raise _validation_error("payload_length_overflow", frame, SLOT_COUNT)
        total += size
    if total != len(frame) - METADATA_LEN:
        raise _validation_error("payload_length_mismatch", frame, SLOT_COUNT)


def frame_timestamp_ns(frame: bytes) -> tuple[int, bool]:
    if len(frame) < FRAME_TS_NS_OFFSET + 8:
        return 0, False
    value = struct.unpack_from("<q", frame, FRAME_TS_NS_OFFSET)[0]
    if value == 0:
        return 0, False
    return value, True


def sent_unix_ms(frame: bytes) -> tuple[int, bool]:
    if len(frame) < SENT_UNIX_MS_OFFSET + 8:
        return 0, False
    value = struct.unpack_from("<Q", frame, SENT_UNIX_MS_OFFSET)[0]
    if value == 0:
        return 0, False
    return value, True


def batch_seq(frame: bytes) -> int:
    if len(frame) < BATCH_SEQ_OFFSET + 4:
        return 0
    return struct.unpack_from("<I", frame, BATCH_SEQ_OFFSET)[0]


def proto_ver(frame: bytes) -> int:
    if len(frame) <= PROTO_VER_OFFSET:
        return 0
    return frame[PROTO_VER_OFFSET]


def slot_table_ver(frame: bytes) -> int:
    if len(frame) <= SLOT_TABLE_VER_OFFSET:
        return 0
    return frame[SLOT_TABLE_VER_OFFSET]


def _u32(frame: bytes, offset: int, order: str) -> int:
    return struct.unpack_from(order + "I", frame, offset)[0]


def _payload_lens(frame: bytes, order: str) -> list[int]:
    return [_u32(frame, off, order) for off in PAYLOAD_LEN_OFFSETS]


def _lengths_fit(frame_len: int, lens: list[int]) -> bool:
    total = METADATA_LEN
    for size in lens:
        if size < 0 or size > frame_len - METADATA_LEN:
            return False
        total += size
        if total > frame_len:
            return False
    return total == frame_len


def _slot_status_name(status: int) -> str:
    return {0: "ok", 1: "empty", 2: "invalid"}.get(status, "")


def _decode_slot_header(frame: bytes, index: int) -> dict[str, Any]:
    header_off = BATCH_HEADER_LEN + index * SLOT_HEADER_LEN
    status = frame[header_off]
    slot = {
        "index": index,
        "name": SLOT_NAMES[index],
        "status": status,
        "invalid_reason": frame[header_off + 1],
        "sample_count": struct.unpack_from("<H", frame, header_off + 2)[0],
        "dropped_total": struct.unpack_from("<I", frame, header_off + 4)[0],
        "header_hex": frame[header_off : header_off + SLOT_HEADER_LEN].hex(),
    }
    name = _slot_status_name(status)
    if name:
        slot["status_name"] = name
    return slot


def _sniff_kind(payload: bytes) -> str:
    if len(payload) >= 3 and payload[0] == 0xFF and payload[1] == 0xD8 and payload[2] == 0xFF:
        return "jpeg"
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if payload.startswith(b"\x00\x00\x00\x01") or payload.startswith(b"\x00\x00\x01"):
        return "h264"
    if payload[:1] in (b"{", b"[") and _json_ok(payload):
        return "json"
    return "bytes"


def _json_ok(payload: bytes) -> bool:
    try:
        json.loads(payload)
    except (ValueError, UnicodeError):
        return False
    return True


def _float32_le(buf: bytes) -> float:
    return struct.unpack_from("<f", buf, 0)[0]


def _parse_samples(payload: bytes, sample_count: int) -> list[dict[str, Any]] | None:
    if sample_count <= 0 or len(payload) < 16:
        return None
    out: list[dict[str, Any]] = []
    offset = 0
    for _ in range(sample_count):
        if offset + 16 > len(payload):
            break
        body_len = struct.unpack_from("<H", payload, offset + 14)[0]
        end = offset + 16 + body_len
        if body_len < 0 or end > len(payload):
            break
        body = payload[offset + 16 : end]
        sample: dict[str, Any] = {
            "sample_seq": struct.unpack_from("<I", payload, offset)[0],
            "timestamp_ns": struct.unpack_from("<Q", payload, offset + 4)[0],
            "time_src": payload[offset + 12],
            "flags": payload[offset + 13],
            "body_len": body_len,
        }
        if body_len == 28 and len(body) == 28:
            sample["pose"] = {
                "quat": [_float32_le(body[i : i + 4]) for i in (0, 4, 8, 12)],
                "xyz": [_float32_le(body[i : i + 4]) for i in (16, 20, 24)],
            }
        elif 0 < body_len <= 256 and body_len % 4 == 0:
            sample["floats"] = [_float32_le(body[i : i + 4]) for i in range(0, body_len, 4)]
        elif body_len > 0:
            sample["body_hex"] = body.hex()
        out.append(sample)
        offset = end
    return out or None


def episode_name_from_wire(value: int) -> str:
    """At 0x2C, episode_name is a little-endian int64 in decimal yyyyMMddHHmmssSSS format. Zero means unset."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return ""
    return str(value)


def _parse_batch_header(frame: bytes) -> dict[str, Any]:
    role_code = frame[0x06]
    episode_wire = struct.unpack_from("<q", frame, 0x2C)[0]
    return {
        "magic": frame[:4].decode("ascii", errors="replace"),
        "proto_ver": frame[0x04],
        "slot_table_ver": frame[0x05],
        "role_code": role_code,
        "role": ROLE_NAMES.get(role_code, "unknown"),
        "flags": frame[0x07],
        "slot_count": frame[0x08],
        "kit_id_hash": struct.unpack_from("<Q", frame, 0x0C)[0],
        "device_id_hash": struct.unpack_from("<Q", frame, 0x14)[0],
        "timestamp_ns": struct.unpack_from("<Q", frame, 0x1C)[0],
        "session_id_hash": struct.unpack_from("<Q", frame, 0x24)[0],
        "episode_id_hash": episode_wire,
        "episode_name": episode_name_from_wire(episode_wire),
        "batch_seq": struct.unpack_from("<I", frame, 0x34)[0],
        "t_sent_unix_ms": struct.unpack_from("<Q", frame, 0x38)[0],
    }


def _fill_slots(base: dict[str, Any], frame: bytes, lens: list[int]) -> tuple[dict[str, Any], list[bytes]]:
    base["status"] = "unpacked"
    slots = []
    payloads: list[bytes] = []
    offset = METADATA_LEN
    little = base.get("endian") in ("le", "either")
    for index, size in enumerate(lens):
        slot = _decode_slot_header(frame, index)
        if size:
            slot["payload_len"] = size
            slot["payload_off"] = offset
            payload = frame[offset : offset + size]
            kind = _sniff_kind(payload)
            slot["kind"] = kind
            slot["prefix_hex"] = payload[:16].hex()
            if little and kind == "bytes":
                samples = _parse_samples(payload, slot["sample_count"])
                if samples:
                    slot["samples"] = samples
            payloads.append(payload)
        else:
            payloads.append(b"")
        slots.append(slot)
        offset += size
    base["slots"] = slots
    return base, payloads


def decode_binary(frame: bytes) -> tuple[dict[str, Any], list[bytes] | None]:
    """Split the batch header, five slot headers, and payloads. Select byte order only when the lengths match."""
    out: dict[str, Any] = {"frame_len": len(frame), "slot_count": -1}
    if len(frame) < METADATA_LEN:
        out["status"] = "INVALID"
        out["reason"] = "short_frame"
        if len(frame) > SLOT_COUNT_OFFSET:
            out["slot_count"] = frame[SLOT_COUNT_OFFSET]
        return out, None
    out["slot_count"] = frame[SLOT_COUNT_OFFSET]
    out["header"] = _parse_batch_header(frame)
    out["header_hex"] = frame[:BATCH_HEADER_LEN].hex()
    if frame[SLOT_COUNT_OFFSET] != SLOT_COUNT:
        out["status"] = "INVALID"
        out["reason"] = "bad_slot_count"
        return out, None
    little = _payload_lens(frame, "<")
    big = _payload_lens(frame, ">")
    little_ok = _lengths_fit(len(frame), little)
    big_ok = _lengths_fit(len(frame), big)
    if little_ok and big_ok and little == big:
        out["endian"] = "either"
        return _fill_slots(out, frame, little)
    if little_ok and big_ok:
        out["status"] = "endian_ambiguous"
        out["le_payload_lens"] = little
        out["be_payload_lens"] = big
        out["slots"] = [_decode_slot_header(frame, i) for i in range(SLOT_COUNT)]
        return out, None
    if little_ok:
        out["endian"] = "le"
        return _fill_slots(out, frame, little)
    if big_ok:
        out["endian"] = "be"
        return _fill_slots(out, frame, big)
    out["status"] = "length_mismatch"
    out["reason"] = "payload lengths do not add up to the frame"
    out["le_payload_lens"] = little
    out["be_payload_lens"] = big
    out["slots"] = [_decode_slot_header(frame, i) for i in range(SLOT_COUNT)]
    return out, None
