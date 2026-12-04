"""Decode and align three streams of UMI video and sensor data.

Match the nearest left and right frames to the head exposure time ``frame_ts_ns`` within the match window.
Emit sensor samples with their batch images and keep history per episode. See ``docs/protocol.md``.
"""

from __future__ import annotations

import json
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

from .protocol import episode_name_from_wire
from .timestamp_align_op import nearest_sorted_index


IMAGE_KEYS = ("image_head", "image_left", "image_right")
VIEW_OF = {"image_head": "head", "image_left": "left", "image_right": "right"}

DEFAULT_ALIGN_TOL_MS = 25.0

CLOCK_DOMAIN_TIMECODE = "timecode"
CLOCK_DOMAIN_WALLCLOCK = "wallclock"

DEFAULT_HISTORY_MS = 120_000.0
DEFAULT_HISTORY_LAG_MS = 1670.0

BATCH_HEADER_SIZE = 64
SLOT_HEADER_SIZE = 12
SLOT_COUNT = 5
METADATA_SIZE = BATCH_HEADER_SIZE + SLOT_COUNT * SLOT_HEADER_SIZE
SAMPLE_HEADER_SIZE = 16
SLOT_NAMES = ("video", "head_pose", "tracker", "skin", "gripper")
ROLE_CAMERA = {1: "head", 2: "left", 3: "right"}
ROLE_NAME = {
    1: "pico-record",
    2: "umi-left",
    3: "umi-right",
    4: "pico-record-2",
}
SESSION_TEXT_KEYS = (
    "kit_id",
    "session_id",
    "episode_name",
    "instruction",
    "task_instruction",
    "task",
    "task_name",
    "sop_name",
)
SKIP_CONTROL_TYPES = ("tick", "noop", "register_ack")
SENSOR_KEY = {
    ("head", "head_pose"): "head_pose",
    ("head", "tracker"): "tracker",
    ("left", "skin"): "skin_left",
    ("left", "gripper"): "gripper_left",
    ("right", "skin"): "skin_right",
    ("right", "gripper"): "gripper_right",
}


@dataclass
class Sample:
    t_ms: float
    key: str
    meta: dict
    payload: Optional[bytes] = None
    seq: int = 0
    # Image samples carry sensor slots from the same UMI batch, keyed by slot name.
    sensors: dict = field(default_factory=dict)


@dataclass
class HeadJob:
    head: Sample
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None
    finished: bool = False
    # Latest candidate frame offset. None means no candidate.
    left_off: Optional[float] = None
    right_off: Optional[float] = None


def carried_sensors(*images: Sample) -> dict[str, dict]:
    """Keep device-paired samples together. In the same clock domain, offset_ms is diagnostic only."""
    out: dict[str, dict] = {}
    for image in images:
        view = VIEW_OF[image.key]
        for key, meta in image.sensors.items():
            t_ms = meta.get("t_unix_ms")
            out[key] = {
                "t_unix_ms": t_ms,
                "offset_ms": (float(t_ms) - image.t_ms) if t_ms is not None else None,
                "matched_by": "batch",
                "from_view": view,
                "frame": image.meta.get("frame"),
                "data": meta,
            }
    return out


class TimeAligner:
    """Align the three buffered streams to the head image timestamp."""

    def __init__(
        self,
        buffer_ms: float = 100.0,
        tolerance_ms: float = DEFAULT_ALIGN_TOL_MS,
        on_frame: Optional[Callable[[bytes], None]] = None,
        history_ms: float = DEFAULT_HISTORY_MS,
        history_lag_ms: float = DEFAULT_HISTORY_LAG_MS,
        match_window_ms: Optional[float] = None,
    ):
        if buffer_ms <= 0:
            raise ValueError("buffer_ms must be greater than 0")
        if tolerance_ms <= 0:
            raise ValueError("tolerance_ms must be greater than 0")
        if history_ms <= 0:
            raise ValueError("history_ms must be greater than 0")
        if float(history_lag_ms) <= 0:
            raise ValueError("history_lag_ms must be greater than 0")
        if match_window_ms is not None and match_window_ms <= 0:
            raise ValueError("match_window_ms must be greater than 0")
        self.buffer_ms = float(buffer_ms)
        self.match_window_ms = float(
            self.buffer_ms if match_window_ms is None else match_window_ms
        )
        self.tolerance_ms = float(tolerance_ms)
        self.history_ms = float(history_ms)
        self.history_lag_ms = float(history_lag_ms)
        self.on_frame = on_frame
        self.cond = threading.Condition()
        self.buffers: dict[str, list[Sample]] = {}
        self.jobs: list[HeadJob] = []
        self._inflight = 0
        self.seq = 0
        # history_ms only limits the self-check queue. History is retained per episode.
        self.emitted: deque[dict] = deque(maxlen=int(self.history_ms / 1000.0 * 60) + 1)
        self.history_buffer: dict[float, list[dict]] = {}
        self._history_frames: list[dict] = []
        self._history_episode: str = ""
        self._seq_lock = threading.Lock()
        self.session_meta: dict = {}
        self.controls: dict[str, dict] = {}
        # cond protects both statistics and sample resets.
        self._status_window_started = time.monotonic()
        self._status_aligned_frames = 0
        self._status_min_diff_ms: dict[str, Optional[float]] = {"left": None, "right": None}

    def take_alignment_status(self) -> dict:
        """Read and reset window statistics. None means no comparable frames."""
        with self.cond:
            now = time.monotonic()
            result = {
                "window_ms": round((now - self._status_window_started) * 1000),
                "server_time_unix_ms": int(time.time() * 1000),
                "aligned_frames": self._status_aligned_frames,
                "align_tolerance_ms": self.tolerance_ms,
            }
            if self._status_aligned_frames == 0:
                for hand, value in self._status_min_diff_ms.items():
                    result[f"{hand}_head_min_diff_ms"] = None if value is None else round(value, 3)
            self._status_window_started = now
            self._status_aligned_frames = 0
            self._status_min_diff_ms = {"left": None, "right": None}
            return result

    def note_control(self, payload: dict) -> None:
        """Keep the uploaded kit_id, session_id, and instruction for subsequent aligned frames."""
        kind = str(payload.get("type") or "")
        if kind in SKIP_CONTROL_TYPES:
            return
        promoted = {}
        episode_name = ""
        for key in SESSION_TEXT_KEYS:
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            if key == "episode_name":
                episode_name = value.strip()
                continue
            promoted[key] = value
        if "instruction" not in promoted:
            for key in ("task_instruction", "task", "task_name", "sop_name"):
                if key in promoted:
                    promoted["instruction"] = promoted[key]
                    break
        with self.cond:
            if kind:
                self.controls[kind] = dict(payload)
            self.session_meta.update(promoted)
        if episode_name:
            self._adopt_episode_name(episode_name)

    def add_json(self, payload: dict) -> None:
        kind = payload.get("type")
        if kind in ("session_start", "session_end", "session_ack"):
            return
        if kind == "imu":
            hand = payload.get("hand")
            for sample in payload.get("samples") or []:
                if "t_unix_ms" not in sample:
                    continue
                meta = dict(sample)
                meta["hand"] = hand
                self.add_sample(Sample(float(sample["t_unix_ms"]), f"imu_{hand}", meta))
            return
        if kind == "gripper":
            self._add_timed(payload, f"gripper_{payload.get('hand')}")
            return
        if kind == "skin":
            self._add_timed(payload, f"skin_{payload.get('hand')}_{payload.get('side')}")
            return
        if kind in ("pose", "clock"):
            self._add_timed(payload, kind)
            return
        raise ValueError(f"Unknown message {kind}")

    def add_image(
        self, header: dict, payload: bytes, sensors: Optional[dict] = None
    ) -> None:
        """Accept an image using frame_ts_ns (ns) or fall back to t_unix_ms (ms)."""
        camera = header.get("camera")
        key = f"image_{camera}"
        if key not in IMAGE_KEYS:
            raise ValueError(f"Unknown camera {camera}")
        source = header.get("source") if isinstance(header.get("source"), dict) else {}
        raw_name = header.get("episode_name") or source.get("episode_name") or ""
        if isinstance(raw_name, str) and raw_name.strip():
            self._adopt_episode_name(raw_name.strip())
        if header.get("frame_ts_ns") is not None:
            t_ms = float(header["frame_ts_ns"]) / 1_000_000.0
        elif "t_unix_ms" in header:
            t_ms = float(header["t_unix_ms"])
        else:
            raise ValueError("Image header lacks both frame_ts_ns and t_unix_ms")
        self.add_sample(
            Sample(
                t_ms,
                key,
                dict(header),
                payload,
                sensors=dict(sensors or {}),
            )
        )

    def add_sample(self, sample: Sample) -> None:
        job: Optional[HeadJob] = None
        with self._seq_lock:
            self.seq += 1
            sample.seq = self.seq
        with self.cond:
            bucket = self.buffers.setdefault(sample.key, [])
            bucket.append(sample)
            bucket.sort(key=lambda item: (item.t_ms, item.seq))
            self._trim_unlocked(sample.key)
            self.cond.notify_all()
            if sample.key == "image_head":
                job = HeadJob(head=sample)
                thread = threading.Thread(
                    target=self._align_head,
                    args=(job,),
                    name=f"head-{sample.t_ms:.0f}-{sample.seq}",
                    daemon=True,
                )
                job.thread = thread
                self.jobs.append(job)
                self._inflight += 1
        if job is not None and job.thread is not None:
            job.thread.start()

    def wait_idle(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        with self.cond:
            while self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Alignment thread did not stop in time")
                self.cond.wait(remaining)

    def _add_timed(self, payload: dict, key: str) -> None:
        if "t_unix_ms" not in payload:
            raise ValueError(f"{key} is missing t_unix_ms")
        self.add_sample(Sample(float(payload["t_unix_ms"]), key, dict(payload)))

    def _trim_unlocked(self, key: str) -> None:
        """Trim buffers while keeping possible matches for the oldest pending head frame."""
        bucket = self.buffers.get(key) or []
        if len(bucket) < 2:
            return
        newest = bucket[-1].t_ms
        horizon = self.buffer_ms
        if self.jobs:
            oldest_head = min(job.head.t_ms for job in self.jobs)
            horizon = max(horizon, newest - oldest_head + self.match_window_ms)
        keep_from = newest - horizon
        self.buffers[key] = [sample for sample in bucket if sample.t_ms >= keep_from]

    def _has_cover(self, key: str, head_t: float) -> bool:
        return any(sample.t_ms >= head_t for sample in self.buffers.get(key, []))

    def _align_head(self, job: HeadJob) -> None:
        """Wait for left and right matches within a separate window, even if current candidates exceed tolerance."""
        head = job.head
        deadline = time.monotonic() + self.match_window_ms / 1000.0
        ready: Optional[tuple] = None
        try:
            with self.cond:
                while not job.cancel.is_set() and not job.finished:
                    # Try matching once both streams cover the head timestamp.
                    if self._has_cover("image_left", head.t_ms) and self._has_cover(
                        "image_right", head.t_ms
                    ):
                        ready = self._try_match_unlocked(job)
                        if ready is not None or job.finished:
                            break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # At expiry, also try candidates older than the head frame.
                        ready = self._try_match_unlocked(job)
                        if ready is None and not job.finished:
                            self._expire_unlocked(job)
                        break
                    self.cond.wait(remaining)
            if ready is not None:
                record, packet, matched_head, left, right = ready
                self._publish(packet, record)
                self._remember_history(record, matched_head, left, right)
        finally:
            with self.cond:
                if not job.finished:
                    self._retire_unlocked(job)
                self._inflight -= 1
                self.cond.notify_all()

    def _try_match_unlocked(self, job: HeadJob) -> Optional[tuple]:
        """Match the current nearest neighbors. Keep the buffer for a retry if they exceed tolerance."""
        head = job.head
        if job.finished or job.cancel.is_set() or not self._still_buffered(head):
            self._retire_unlocked(job)
            return None
        left = self._nearest("image_left", head.t_ms)
        right = self._nearest("image_right", head.t_ms)
        job.left_off = (left.t_ms - head.t_ms) if left is not None else None
        job.right_off = (right.t_ms - head.t_ms) if right is not None else None
        for hand, offset in (("left", job.left_off), ("right", job.right_off)):
            if offset is not None:
                previous = self._status_min_diff_ms[hand]
                self._status_min_diff_ms[hand] = abs(offset) if previous is None else min(previous, abs(offset))
        if left is None or right is None:
            return None
        if (
            abs(job.left_off) > self.tolerance_ms
            or abs(job.right_off) > self.tolerance_ms
        ):
            return None
        matched = self._nearest_sensors(head.t_ms)
        self._drop_head_unlocked(head)
        self._drop_matched_unlocked("image_left", left)
        self._drop_matched_unlocked("image_right", right)
        for key, sample in matched.items():
            self._drop_matched_unlocked(key, sample)
        self._drop_earlier_unmatched_unlocked(job)
        sensors = {
            key: {
                "t_unix_ms": sample.t_ms,
                "offset_ms": sample.t_ms - head.t_ms,
                "matched_by": "nearest",
                "data": sample.meta,
            }
            for key, sample in matched.items()
        }
        # Prefer device-paired samples from the same batch over nearest neighbors.
        sensors.update(carried_sensors(head, left, right))
        record, packet = self._pack(head, left, right, sensors)
        self.emitted.append(record)
        self._status_aligned_frames += 1
        self._retire_unlocked(job)
        return (record, packet, head, left, right)

    def _expire_unlocked(self, job: HeadJob) -> None:
        """Drop an unmatched head frame at expiry and keep left/right frames for later matches."""
        head = job.head
        self._drop_head_unlocked(head)
        self._retire_unlocked(job)
        if job.left_off is None or job.right_off is None:
            detail = (
                "no candidates in buffer"
                f"{' left' if job.left_off is None else ''}"
                f"{' right' if job.right_off is None else ''}"
            )
        else:
            detail = (
                f"nearest offsets left Δ{job.left_off:+.1f}ms right Δ{job.right_off:+.1f}ms "
                f"exceed ±{self.tolerance_ms:.0f}ms"
            )
        print(
            f"Alignment failed for head_t={head.t_ms:.3f} after {self.match_window_ms:.0f}ms: "
            f"{detail}. Dropping head frame",
            flush=True,
        )
        self.cond.notify_all()

    def _drop_earlier_unmatched_unlocked(self, job: HeadJob) -> None:
        """Emit the matched frame now and stop waiting for earlier unmatched head frames."""
        kept = []
        for other in self.jobs:
            earlier = (other.head.t_ms, other.head.seq) < (job.head.t_ms, job.head.seq)
            if other is not job and earlier and not other.finished:
                other.cancel.set()
                other.finished = True
                self._drop_head_unlocked(other.head)
                print(
                    f"Dropping earlier unmatched head_t={other.head.t_ms:.3f}. "
                    f"head_t={job.head.t_ms:.3f} matched",
                    flush=True,
                )
                continue
            kept.append(other)
        self.jobs = kept
        self.cond.notify_all()

    def _retire_unlocked(self, job: HeadJob) -> None:
        job.finished = True
        self.jobs = [item for item in self.jobs if item is not job]

    def _still_buffered(self, sample: Sample) -> bool:
        return any(item.seq == sample.seq for item in self.buffers.get(sample.key, []))

    def _nearest(self, key: str, head_t: float) -> Optional[Sample]:
        bucket = self.buffers.get(key) or []
        if not bucket:
            return None
        index = nearest_sorted_index([sample.t_ms for sample in bucket], head_t)
        return bucket[index]

    def _nearest_sensors(self, head_t: float) -> dict[str, Sample]:
        """Align separately reported sensors. Samples paired in a batch skip nearest-neighbor matching."""
        found = {}
        for key, bucket in self.buffers.items():
            if key in IMAGE_KEYS or not bucket:
                continue
            index = nearest_sorted_index([sample.t_ms for sample in bucket], head_t)
            found[key] = bucket[index]
        return found

    def _drop_head_unlocked(self, head: Sample) -> None:
        bucket = self.buffers.get("image_head", [])
        self.buffers["image_head"] = [sample for sample in bucket if sample.seq != head.seq]

    def _drop_matched_unlocked(self, key: str, matched: Sample) -> None:
        """Remove only the samples used in this frame."""
        bucket = self.buffers.get(key, [])
        self.buffers[key] = [sample for sample in bucket if sample.seq != matched.seq]

    def _pack(
        self,
        head: Sample,
        left: Sample,
        right: Sample,
        sensors: dict[str, dict],
    ) -> tuple[dict, bytes]:
        views = {}
        blobs = []
        for sample in (head, left, right):
            name = VIEW_OF[sample.key]
            payload = sample.payload or b""
            views[name] = {
                "frame_ts_ns": sample.meta.get("frame_ts_ns"),
                "clock_domain": sample.meta.get("clock_domain"),
                "t_sent_unix_ms": sample.meta.get("t_sent_unix_ms"),
                "t_unix_ms": sample.t_ms,
                "offset_ms": sample.t_ms - head.t_ms,
                "frame": sample.meta.get("frame"),
                "camera": sample.meta.get("camera", name),
                "height": sample.meta.get("height"),
                "width": sample.meta.get("width"),
                "encoding": sample.meta.get("encoding", "rgb8"),
                "nbytes": len(payload),
                "source": dict(sample.meta.get("source") or {}),
            }
            blobs.append(payload)
        sensor_out = dict(sorted(sensors.items()))
        head_source = dict(head.meta.get("source") or {})
        # Exclude frames with conflicting episode IDs. Use the current episode when all three are unlabeled.
        view_names = _episode_names(head, left, right)
        if len(view_names) == 1:
            episode_name = view_names[0]
        elif len(view_names) > 1:
            episode_name = ""
        else:
            episode_name = self.session_meta.get("episode_name") or ""
        record = {
            "type": "aligned_frame",
            # t_unix_ms is the exposure time in the source clock domain.
            "frame_ts_ns": head.meta.get("frame_ts_ns"),
            "clock_domain": head.meta.get("clock_domain"),
            "t_sent_unix_ms": head.meta.get("t_sent_unix_ms"),
            "t_unix_ms": head.t_ms,
            "buffer_ms": self.buffer_ms,
            "match_window_ms": self.match_window_ms,
            "align_tol_ms": self.tolerance_ms,
            "kit_id": self.session_meta.get("kit_id"),
            "session_id": self.session_meta.get("session_id"),
            "episode_name": episode_name,
            "instruction": self.session_meta.get("instruction"),
            "source": head_source,
            "controls": {key: dict(value) for key, value in self.controls.items()},
            "views": views,
            "sensors": sensor_out,
        }
        raw = json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        packet = struct.pack("<I", len(raw)) + raw + b"".join(blobs)
        return record, packet

    def _publish(self, packet: bytes, record: dict) -> None:
        views = record["views"]
        t_sent = record.get("t_sent_unix_ms")
        sent_text = f" head_t_sent={t_sent:.0f}" if t_sent else ""
        print(
            "Aligned head_t={head:.3f} left_t={left:.3f} (Δ{ld:+.1f}ms) "
            "right_t={right:.3f} (Δ{rd:+.1f}ms)".format(
                head=record["t_unix_ms"],
                left=views["left"]["t_unix_ms"],
                ld=views["left"]["offset_ms"],
                right=views["right"]["t_unix_ms"],
                rd=views["right"]["offset_ms"],
            )
            + sent_text
            + (f" episode={record.get('episode_name')}" if record.get("episode_name") else ""),
            flush=True,
        )
        self._sync_history_episode(str(record.get("episode_name") or ""))
        if self.on_frame is not None:
            self.on_frame(packet)

    def _clear_history_unlocked(self) -> None:
        self.history_buffer.clear()
        self._history_frames.clear()

    def _adopt_episode_name(self, name: str) -> None:
        """Clear history on episode change so frame pairs stay within one episode."""
        name = name.strip()
        if not name:
            return
        with self.cond:
            prev = self.session_meta.get("episode_name") or ""
            if name == prev:
                return
            self.session_meta["episode_name"] = name
            self._clear_history_unlocked()
            self._history_episode = name
        print(f"episode_name {prev or '-'} -> {name}. Cleared history", flush=True)

    def _sync_history_episode(self, episode_name: str) -> None:
        """Update the history episode before emitting. Older episodes cannot roll the buffer back."""
        episode_name = episode_name or ""
        with self.cond:
            active = self.session_meta.get("episode_name") or ""
            if active and episode_name != active:
                return
            if episode_name != self._history_episode:
                self._clear_history_unlocked()
                self._history_episode = episode_name
            if episode_name and episode_name != active:
                self.session_meta["episode_name"] = episode_name

    def _remember_history(
        self,
        record: dict,
        head: Sample,
        left: Sample,
        right: Sample,
    ) -> None:
        """Retain emitted aligned frames for the current episode_name without time-based eviction."""
        episode_name = str(record.get("episode_name") or "")
        entry = {
            "t_unix_ms": record["t_unix_ms"],
            "episode_name": episode_name,
            "record": record,
            "payloads": {
                "head": head.payload or b"",
                "left": left.payload or b"",
                "right": right.payload or b"",
            },
        }
        key = float(record["t_unix_ms"])
        with self.cond:
            active = self.session_meta.get("episode_name") or ""
            if active and episode_name != active:
                return
            if episode_name != self._history_episode:
                return
            self.history_buffer.setdefault(key, []).append(entry)
            self._history_frames.append(entry)

    def history_frame_before(
        self,
        episode_name: Optional[str] = None,
        now_ms: Optional[float] = None,
        lag_ms: Optional[float] = None,
    ) -> Optional[tuple[dict, bytes, bytes, bytes]]:
        """Return same-episode history nearest to now_ms - lag_ms, preferring the earlier frame on ties."""
        if now_ms is None:
            return None
        lag = self.history_lag_ms if lag_ms is None else float(lag_ms)
        if lag <= 0:
            return None
        target = float(now_ms) - lag
        with self.cond:
            if episode_name is None:
                episode_name = self._history_episode
            episode_name = episode_name or ""
            if episode_name != self._history_episode or not self._history_frames:
                return None
            item = min(
                self._history_frames,
                key=lambda entry: (abs(float(entry["t_unix_ms"]) - target), float(entry["t_unix_ms"])),
            )
            payloads = item["payloads"]
            return (
                item["record"],
                payloads.get("head") or b"",
                payloads.get("left") or b"",
                payloads.get("right") or b"",
            )


class H264Decoder:
    """Keep an Annex-B H264 decoder per camera and retain SPS across frames."""

    def __init__(self) -> None:
        import av

        self._av = av
        # PyAV 17 uses av.error.FFmpegError because av.AVError was removed.
        self._decode_error = av.error.FFmpegError
        self._ctx = av.CodecContext.create("h264", "r")

    def decode(self, payload: bytes) -> list:
        frames = []
        try:
            for frame in self._ctx.decode(self._av.Packet(payload)):
                frames.append(frame.to_ndarray(format="rgb24"))
        except self._decode_error:
            return []
        return frames


def parse_umi_batch(raw: bytes) -> dict:
    """Unpack a binary UMI batch. The video slot holds the full image. Other slots contain samples with 16-byte headers."""
    if len(raw) < METADATA_SIZE:
        raise ValueError(f"UMI batch too short: {len(raw)} < {METADATA_SIZE}")
    if raw[0x08] != SLOT_COUNT:
        raise ValueError(f"UMI slot_count={raw[0x08]}, expected {SLOT_COUNT}")
    slots = []
    offset = METADATA_SIZE
    for slot_id, name in enumerate(SLOT_NAMES):
        base = BATCH_HEADER_SIZE + slot_id * SLOT_HEADER_SIZE
        payload_len = struct.unpack_from("<I", raw, base + 8)[0]
        end = offset + payload_len
        if end > len(raw):
            raise ValueError(f"UMI {name} payload out of bounds: {end} > {len(raw)}")
        slots.append(
            {
                "name": name,
                "status": raw[base],
                "invalid_reason": raw[base + 1],
                "sample_count": struct.unpack_from("<H", raw, base + 2)[0],
                "dropped_total": struct.unpack_from("<I", raw, base + 4)[0],
                "payload": raw[offset:end],
            }
        )
        offset = end
    if offset != len(raw):
        raise ValueError(f"UMI batch length mismatch: header implies {offset}, got {len(raw)}")
    role_code = raw[0x06]
    flags = raw[0x07]
    frame_ts_ns = struct.unpack_from("<q", raw, 0x1C)[0]
    episode_wire = struct.unpack_from("<q", raw, 0x2C)[0]
    return {
        "role_code": role_code,
        "role": ROLE_NAME.get(role_code, f"role_{role_code}"),
        "proto_ver": raw[0x04],
        "slot_table_ver": raw[0x05],
        "flags": flags,
        "kit_id_hash": struct.unpack_from("<Q", raw, 0x0C)[0],
        "device_id_hash": struct.unpack_from("<Q", raw, 0x14)[0],
        "frame_ts_ns": frame_ts_ns,
        # Flags bit 3: 0 for timecode, 1 for wall clock.
        "clock_domain": CLOCK_DOMAIN_WALLCLOCK
        if (flags >> 3) & 1
        else CLOCK_DOMAIN_TIMECODE,
        # Compatibility alias.
        "timestamp_ns": frame_ts_ns,
        "session_id_hash": struct.unpack_from("<Q", raw, 0x24)[0],
        # 0x2C holds the decimal episode ID. Zero means unset.
        "episode_id_hash": episode_wire,
        "episode_name": episode_name_from_wire(episode_wire),
        "batch_seq": struct.unpack_from("<I", raw, 0x34)[0],
        "t_sent_unix_ms": float(struct.unpack_from("<Q", raw, 0x38)[0]),
        "slots": slots,
    }


def batch_source(batch: dict) -> dict:
    """Batch identity fields carried with each image view on port 8766."""
    return {
        "role": batch.get("role"),
        "role_code": batch.get("role_code"),
        "proto_ver": batch.get("proto_ver"),
        "slot_table_ver": batch.get("slot_table_ver"),
        "flags": batch.get("flags"),
        "kit_id_hash": batch.get("kit_id_hash"),
        "device_id_hash": batch.get("device_id_hash"),
        "frame_ts_ns": batch.get("frame_ts_ns"),
        "clock_domain": batch.get("clock_domain"),
        "t_sent_unix_ms": batch.get("t_sent_unix_ms"),
        # Compatibility alias.
        "timestamp_ns": batch.get("frame_ts_ns"),
        "session_id_hash": batch.get("session_id_hash"),
        "episode_id_hash": batch.get("episode_id_hash"),
        "episode_name": batch.get("episode_name") or "",
        "batch_seq": batch.get("batch_seq"),
    }


def _sample_episode_name(sample: Sample) -> str:
    source = sample.meta.get("source") if isinstance(sample.meta.get("source"), dict) else {}
    raw = sample.meta.get("episode_name") or source.get("episode_name") or ""
    if not isinstance(raw, str):
        return ""
    return raw.strip()


def _episode_names(*samples: Sample) -> list[str]:
    names: list[str] = []
    for sample in samples:
        name = _sample_episode_name(sample)
        if name and name not in names:
            names.append(name)
    return names


def decode_sensor_body(body: bytes) -> dict:
    """Decode 28-byte poses or short float arrays with a length divisible by four. The caller puts raw bytes in body_hex."""
    if len(body) == 28:
        quat = struct.unpack_from("<4f", body, 0)
        xyz = struct.unpack_from("<3f", body, 16)
        return {"pose": {"quat": list(quat), "xyz": list(xyz)}}
    if body and len(body) % 4 == 0 and len(body) <= 256:
        count = len(body) // 4
        return {"floats": list(struct.unpack_from(f"<{count}f", body, 0))}
    return {}


def iter_sensor_samples(payload: bytes, sample_count: int):
    offset = 0
    found = 0
    while found < sample_count and offset + SAMPLE_HEADER_SIZE <= len(payload):
        sample_seq, timestamp_ns, time_src, flags, body_len = struct.unpack_from(
            "<IQBBH", payload, offset
        )
        start = offset + SAMPLE_HEADER_SIZE
        end = start + body_len
        if end > len(payload):
            break
        yield sample_seq, timestamp_ns, time_src, flags, payload[start:end]
        offset = end
        found += 1


def decode_compressed_image(payload: bytes):
    """Decode JPEG/PNG to RGB uint8 HWC bytes, or return None on failure."""
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return rgb.tobytes(), height, width


def _looks_like_h264(payload: bytes) -> bool:
    return payload.startswith(b"\x00\x00\x00\x01") or payload.startswith(b"\x00\x00\x01")


class UmiIngest:
    """Decode the three batch streams from the upload connection and pass them to TimeAligner."""

    def __init__(self, aligner: TimeAligner, allow_wallclock: bool = False) -> None:
        self.aligner = aligner
        self.allow_wallclock = bool(allow_wallclock)
        self._decoders: dict[str, H264Decoder] = {}
        self._logged_shape: set[str] = set()
        self._decode_warned: set[str] = set()
        self._sensor_only_warned: set[str] = set()
        self._domain_warned: set[str] = set()
        self.dropped_clock: dict[str, int] = {}

    def _usable_frame_ts(self, camera: str, batch: dict) -> bool:
        """Reject unusable exposure timestamps. Device send times come from a different clock."""
        reason = None
        if batch["frame_ts_ns"] <= 0:
            reason = f"frame_ts_ns={batch['frame_ts_ns']}"
        elif batch["clock_domain"] != CLOCK_DOMAIN_TIMECODE and not self.allow_wallclock:
            reason = (
                f"Clock domain fallback flags=0x{batch['flags']:02x} "
                f"clock_domain={batch['clock_domain']}"
            )
        if reason is None:
            return True
        self.dropped_clock[camera] = self.dropped_clock.get(camera, 0) + 1
        if camera not in self._domain_warned:
            self._domain_warned.add(camera)
            print(
                f"Invalid frame_ts_ns. Dropping batch camera={camera} "
                f"frame={batch['batch_seq']} {reason}"
                f" (once per stream, see dropped_clock for totals)",
                flush=True,
            )
        return False

    def feed(self, message) -> None:
        if isinstance(message, str):
            payload = json.loads(message)
            if isinstance(payload, dict):
                self.aligner.note_control(payload)
            return
        if not isinstance(message, (bytes, bytearray)):
            return
        batch = parse_umi_batch(bytes(message))
        camera = ROLE_CAMERA.get(batch["role_code"])
        if camera is None:
            return
        if not self._usable_frame_ts(camera, batch):
            return
        sensors: dict = {}
        video = None
        for slot in batch["slots"]:
            if slot["status"] != 0 or not slot["payload"]:
                continue
            if slot["name"] == "video":
                video = slot["payload"]
                continue
            key = SENSOR_KEY.get((camera, slot["name"]))
            if key is None:
                continue
            meta = self._sensor_meta(key, camera, batch, slot)
            if meta is not None:
                sensors[key] = meta
        if video is not None:
            self._feed_video(camera, batch, video, sensors)
        elif sensors and camera not in self._sensor_only_warned:
            self._sensor_only_warned.add(camera)
            print(
                f"Dropping sensor-only batch without video camera={camera} "
                f"frame={batch['batch_seq']} keys={sorted(sensors)}",
                flush=True,
            )

    def _feed_video(
        self, camera: str, batch: dict, payload: bytes, sensors: Optional[dict] = None
    ) -> None:
        decoded = self._decode_video(camera, payload)
        if decoded is None:
            if camera not in self._decode_warned:
                self._decode_warned.add(camera)
                print(
                    f"Image decode failed camera={camera} frame={batch['batch_seq']} "
                    f"nbytes={len(payload)} head={payload[:8].hex()}",
                    flush=True,
                )
            return
        self._decode_warned.discard(camera)
        rgb, height, width = decoded
        if camera not in self._logged_shape:
            self._logged_shape.add(camera)
            print(f"Decoded {camera} {width}x{height} rgb", flush=True)
        self.aligner.add_image(
            {
                "camera": camera,
                "frame_ts_ns": batch["frame_ts_ns"],
                "t_sent_unix_ms": batch["t_sent_unix_ms"],
                "clock_domain": batch["clock_domain"],
                "frame": batch["batch_seq"],
                "height": height,
                "width": width,
                "encoding": "rgb8",
                "source": batch_source(batch),
            },
            rgb,
            sensors,
        )

    def _decode_video(self, camera: str, payload: bytes):
        if not _looks_like_h264(payload):
            image = decode_compressed_image(payload)
            if image is not None:
                return image
        if _looks_like_h264(payload) or payload[:2] != b"\xff\xd8":
            decoder = self._decoders.get(camera)
            if decoder is None:
                decoder = H264Decoder()
                self._decoders[camera] = decoder
            frames = decoder.decode(payload)
            if frames:
                rgb = frames[-1]
                height, width = rgb.shape[:2]
                return rgb.tobytes(), height, width
        return decode_compressed_image(payload)

    def _sensor_meta(
        self, key: str, camera: str, batch: dict, slot: dict
    ) -> Optional[dict]:
        """Keep every slot sample. Expose the last sample at the top level for legacy readers."""
        count = slot["sample_count"] or 1
        samples = []
        for sample_seq, timestamp_ns, time_src, flags, body in iter_sensor_samples(
            slot["payload"], count
        ):
            item = {
                "sample_seq": sample_seq,
                "t_unix_ms": timestamp_ns / 1_000_000.0
                if timestamp_ns
                else batch["frame_ts_ns"] / 1_000_000.0,
                "timestamp_ns": timestamp_ns,
                "time_src": time_src,
                "flags": flags,
                "body_hex": body.hex(),
            }
            item.update(decode_sensor_body(body))
            samples.append(item)
        if not samples:
            return None
        meta = dict(samples[-1])
        meta.update(
            {
                "type": key,
                "camera": camera,
                "sample_count": count,
                "dropped_total": slot.get("dropped_total", 0),
                "invalid_reason": slot.get("invalid_reason", 0),
                "samples": samples,
            }
        )
        return meta


def self_check() -> None:
    aligner = TimeAligner(buffer_ms=200)
    aligner.add_image({"camera": "left", "t_unix_ms": 0, "frame": 0}, b"L0")
    aligner.add_image({"camera": "right", "t_unix_ms": 5, "frame": 0}, b"R0")
    aligner.add_json({"type": "gripper", "hand": "left", "t_unix_ms": 2, "value": 0.1})
    aligner.add_image({"camera": "head", "t_unix_ms": 0, "frame": 0}, b"H0")
    aligner.wait_idle()
    if len(aligner.emitted) != 1:
        raise SystemExit(f"Immediate alignment should emit 1 frame, got {len(aligner.emitted)}")
    frame = aligner.emitted[0]
    if frame["views"]["left"]["t_unix_ms"] != 0 or frame["views"]["right"]["t_unix_ms"] != 5:
        raise SystemExit(f"Incorrect nearest neighbors: {frame['views']}")
    if frame["sensors"]["gripper_left"]["data"]["value"] != 0.1:
        raise SystemExit("Sensors did not align")
    if aligner.buffers.get("image_head") or aligner.buffers.get("image_left"):
        raise SystemExit(f"Used samples remain in the buffer: {aligner.buffers}")
    saved = aligner.history_buffer.get(0.0)
    if (
        not saved
        or saved[-1]["payloads"]["head"] != b"H0"
        or saved[-1]["payloads"]["left"] != b"L0"
        or saved[-1]["record"]["sensors"]["gripper_left"]["data"]["value"] != 0.1
    ):
        raise SystemExit(f"history_buffer did not retain the aligned frames by timestamp: {aligner.history_buffer}")

    # Keep device-paired samples together regardless of timestamp offsets.
    carried = TimeAligner(buffer_ms=200)
    carried.add_image(
        {"camera": "left", "t_unix_ms": 0, "frame": 7},
        b"L",
        {"skin_left": {"type": "skin_left", "t_unix_ms": -2000.0, "sample_seq": 11}},
    )
    carried.add_image({"camera": "right", "t_unix_ms": 0, "frame": 7}, b"R")
    carried.add_image(
        {"camera": "head", "t_unix_ms": 0, "frame": 7},
        b"H",
        {"head_pose": {"type": "head_pose", "t_unix_ms": -2000.0, "sample_seq": 22}},
    )
    carried.wait_idle()
    if len(carried.emitted) != 1:
        raise SystemExit(f"Batch-paired sensors should emit 1 frame, got {len(carried.emitted)}")
    got = carried.emitted[0]["sensors"]
    if got["head_pose"]["from_view"] != "head" or got["head_pose"]["frame"] != 7:
        raise SystemExit(f"head_pose should come from the head batch: {got}")
    if got["skin_left"]["from_view"] != "left":
        raise SystemExit(f"skin_left should come from the left batch without matching against the head: {got}")
    if got["head_pose"]["data"]["sample_seq"] != 22 or got["head_pose"]["t_unix_ms"] != -2000.0:
        raise SystemExit(f"Keep sensor timestamps unchanged and exclude them from matching: {got}")
    if any(entry["matched_by"] != "batch" for entry in got.values()):
        raise SystemExit(f"Batch-paired sensors should bypass nearest-neighbor matching: {got}")
    if carried.buffers.get("head_pose") or carried.buffers.get("skin_left"):
        raise SystemExit(f"Batch-paired sensors should bypass the buffer: {carried.buffers}")

    rolling = TimeAligner(buffer_ms=100, history_lag_ms=1000)
    for index, t_ms in enumerate((0.0, 800.0, 2500.0)):
        rolling.note_control({"type": "episode", "episode_name": "ep-a"})
        before = rolling.history_frame_before("ep-a", t_ms)
        if index == 0 and before is not None:
            raise SystemExit(f"An empty buffer should not yield a second frame: {before}")
        if index == 1 and (before is None or before[0]["t_unix_ms"] != 0.0):
            raise SystemExit(f"Fall back to the nearest frame at t=0 when history is shorter than 1.0s: {before}")
        if index == 2 and (before is None or before[0]["t_unix_ms"] != 800.0):
            raise SystemExit(f"The closest frame to t=1500 should be t=800: {before}")
        rolling.add_image({"camera": "left", "t_unix_ms": t_ms, "frame": index}, b"L")
        rolling.add_image({"camera": "right", "t_unix_ms": t_ms, "frame": index}, b"R")
        rolling.add_image({"camera": "head", "t_unix_ms": t_ms, "frame": index}, b"H")
        rolling.wait_idle()
    if [item["t_unix_ms"] for item in rolling._history_frames] != [0.0, 800.0, 2500.0]:
        raise SystemExit(f"Incorrect history order: {rolling._history_frames}")
    exact = rolling.history_frame_before("ep-a", 1800.0)
    if exact is None or exact[0]["t_unix_ms"] != 800.0:
        raise SystemExit(f"An exact 1000ms lag should select t=800: {exact}")
    if rolling.history_frame_before("ep-b", 2500.0) is not None:
        raise SystemExit("Other episodes should not see frames from ep-a")
    rolling.note_control({"type": "episode", "episode_name": "ep-b"})
    if rolling.history_buffer or rolling._history_frames:
        raise SystemExit(f"A new episode_name should clear history immediately: {rolling.history_buffer}")
    if rolling.history_frame_before("ep-b", 400.0) is not None:
        raise SystemExit("A new episode should have no second frame until it has history")
    rolling.add_image({"camera": "left", "t_unix_ms": 400.0, "frame": 3}, b"L2")
    rolling.add_image({"camera": "right", "t_unix_ms": 400.0, "frame": 3}, b"R2")
    rolling.add_image({"camera": "head", "t_unix_ms": 400.0, "frame": 3}, b"H2")
    rolling.wait_idle()
    if list(rolling.history_buffer) != [400.0]:
        raise SystemExit(f"After clearing, keep only frames from the new episode: {rolling.history_buffer}")
    if rolling.emitted[-1].get("episode_name") != "ep-b":
        raise SystemExit(f"Emitted frames should carry the new episode_name: {rolling.emitted[-1]}")

    name_a = "20261016144955560"
    name_b = "20261016150000000"
    if episode_name_from_wire(20261016144955560) != name_a or episode_name_from_wire(0) != "":
        raise SystemExit("Failed to decode episode_name from 0x2C")
    parsed = parse_umi_batch(
        build_umi_batch(
            1, 1, 0, [b"", b"", b"", b"", b""], episode_id_hash=20261016144955560, frame_ts_ns=1_000_000
        )
    )
    if parsed["episode_name"] != name_a:
        raise SystemExit(f"Header offset 0x2C should decode to episode_name: {parsed['episode_name']}")

    def push_named(aligner: TimeAligner, names: dict, t_ms: float, index: int) -> None:
        for camera in ("left", "right", "head"):
            source = {"episode_name": names[camera]} if names.get(camera) else {}
            aligner.add_image(
                {"camera": camera, "t_unix_ms": t_ms, "frame": index, "source": source},
                camera[:1].encode(),
            )
        aligner.wait_idle()

    named = TimeAligner(buffer_ms=100, history_lag_ms=1000)
    push_named(named, {"left": name_a, "right": name_a, "head": name_a}, 0.0, 0)
    push_named(named, {"left": name_a, "right": name_a, "head": name_a}, 800.0, 1)
    push_named(named, {}, 1600.0, 2)
    if [item["episode_name"] for item in named._history_frames] != [name_a, name_a, name_a]:
        raise SystemExit(f"Zero should preserve the current episode: {named._history_frames}")
    push_named(named, {"left": name_b, "right": name_b, "head": name_b}, 2400.0, 3)
    if list(named.history_buffer) != [2400.0] or named.emitted[-1].get("episode_name") != name_b:
        raise SystemExit(f"A new episode_name should clear old history: {named.history_buffer}")
    push_named(named, {"left": name_b, "right": name_a, "head": name_a}, 3000.0, 4)
    if named.history_buffer or named._history_frames:
        raise SystemExit(f"History should be empty when the streams disagree on episode_name: {named.history_buffer}")

    late = TimeAligner(buffer_ms=200, tolerance_ms=17.0)
    late.add_image({"camera": "head", "t_unix_ms": 0, "frame": 0}, b"H0")
    late.add_image({"camera": "head", "t_unix_ms": 100, "frame": 1}, b"H1")
    time.sleep(0.05)
    late.add_image({"camera": "left", "t_unix_ms": 100, "frame": 1}, b"L1")
    late.add_image({"camera": "right", "t_unix_ms": 100, "frame": 1}, b"R1")
    late.wait_idle()
    if len(late.emitted) != 1 or late.emitted[0]["t_unix_ms"] != 100:
        raise SystemExit(f"The late left/right frames should match head t=100, got {late.emitted}")
    if list(late.history_buffer) != [100.0]:
        raise SystemExit(f"Pending head frames should stay out of history_buffer: {late.history_buffer}")

    # In this 60 fps stream, left and right arrive one sampling period after head.
    stream = TimeAligner(buffer_ms=100.0, tolerance_ms=17.0)
    total = 30
    for index in range(total):
        t_ms = index * 1000.0 / 60
        stream.add_image({"camera": "head", "t_unix_ms": t_ms, "frame": index}, b"H")
        if index:
            prev = (index - 1) * 1000.0 / 60
            stream.add_image({"camera": "left", "t_unix_ms": prev, "frame": index - 1}, b"L")
            stream.add_image({"camera": "right", "t_unix_ms": prev, "frame": index - 1}, b"R")
        time.sleep(1 / 60)
    last = (total - 1) * 1000.0 / 60
    stream.add_image({"camera": "left", "t_unix_ms": last, "frame": total - 1}, b"L")
    stream.add_image({"camera": "right", "t_unix_ms": last, "frame": total - 1}, b"R")
    stream.wait_idle()
    if len(stream.emitted) != total:
        raise SystemExit(f"Every head frame should match in the 60 fps stream, got {len(stream.emitted)}/{total}")
    stamps = [frame["t_unix_ms"] for frame in stream.emitted]
    if stamps != sorted(stamps):
        raise SystemExit(f"Wrist frames arrive in head order, so output should follow head timestamps: {stamps}")
    if any(
        abs(frame["views"][view]["offset_ms"]) > 1e-6
        for frame in stream.emitted
        for view in ("left", "right")
    ):
        raise SystemExit("Matching timestamps should yield zero offset")

    tol = TimeAligner(buffer_ms=50, tolerance_ms=17.0)
    tol.add_image({"camera": "left", "t_unix_ms": 17, "frame": 0}, b"L0")
    tol.add_image({"camera": "right", "t_unix_ms": -17, "frame": 0}, b"R0")
    tol.add_image({"camera": "head", "t_unix_ms": 0, "frame": 0}, b"H0")
    tol.wait_idle()
    if len(tol.emitted) != 1 or tol.emitted[0]["align_tol_ms"] != 17.0:
        raise SystemExit(f"An offset of exactly ±17ms should match: {tol.emitted}")

    over = TimeAligner(buffer_ms=50, tolerance_ms=17.0)
    over.add_image({"camera": "left", "t_unix_ms": 18, "frame": 0}, b"L0")
    over.add_image({"camera": "right", "t_unix_ms": 0, "frame": 0}, b"R0")
    over.add_image({"camera": "head", "t_unix_ms": 0, "frame": 0}, b"H0")
    over.wait_idle()
    if over.emitted or over.history_buffer:
        raise SystemExit(f"Offsets beyond 17ms should prevent emission: {over.emitted}")
    if over.buffers.get("image_head"):
        raise SystemExit(f"Drop the head frame that exceeded tolerance: {over.buffers['image_head']}")
    if not over.buffers.get("image_left") or not over.buffers.get("image_right"):
        raise SystemExit("Keep out-of-tolerance left/right candidates for the next head frame")

    retry = TimeAligner(buffer_ms=300, tolerance_ms=17.0)
    retry.add_image({"camera": "left", "t_unix_ms": 200, "frame": 9}, b"L9")
    retry.add_image({"camera": "right", "t_unix_ms": 200, "frame": 9}, b"R9")
    retry.add_image({"camera": "head", "t_unix_ms": 0, "frame": 0}, b"H0")
    time.sleep(0.02)
    if retry.emitted:
        raise SystemExit(f"Do not emit when only out-of-tolerance neighbors are available: {retry.emitted}")
    if not retry.buffers.get("image_head"):
        raise SystemExit("Keep the unmatched head frame in the buffer while the match window remains open")
    retry.add_image({"camera": "left", "t_unix_ms": 4, "frame": 0}, b"L0")
    retry.add_image({"camera": "right", "t_unix_ms": -3, "frame": 0}, b"R0")
    retry.wait_idle()
    if len(retry.emitted) != 1:
        raise SystemExit(f"Matching left/right arrivals should emit a frame, got {len(retry.emitted)}")
    got_views = retry.emitted[0]["views"]
    if got_views["left"]["t_unix_ms"] != 4 or got_views["right"]["t_unix_ms"] != -3:
        raise SystemExit(f"Match the later pair within tolerance: {got_views}")
    if retry.emitted[0]["match_window_ms"] != 300.0:
        raise SystemExit(f"Match window missing from the output: {retry.emitted[0]}")

    window = TimeAligner(buffer_ms=200, tolerance_ms=17.0, match_window_ms=60.0)
    if window.match_window_ms != 60.0 or window.buffer_ms != 200.0:
        raise SystemExit(f"The match window should be independent of the buffer window: {window.match_window_ms}")
    window.add_image({"camera": "left", "t_unix_ms": 500, "frame": 0}, b"L0")
    window.add_image({"camera": "right", "t_unix_ms": 500, "frame": 0}, b"R0")
    window.add_image({"camera": "head", "t_unix_ms": 0, "frame": 0}, b"H0")
    window.wait_idle()
    if window.emitted:
        raise SystemExit(f"Do not emit without a match within the window: {window.emitted}")
    if window.buffers.get("image_head"):
        raise SystemExit("Drop the head frame when the match window expires")

    self_check_umi()
    print("self-check ok", flush=True)


def build_umi_batch(
    role_code: int,
    seq: int,
    t_ms: int,
    payloads: list[bytes],
    *,
    kit_id_hash: int = 0,
    device_id_hash: int = 0,
    session_id_hash: int = 0,
    episode_id_hash: int = 0,
    frame_ts_ns: int = 0,
    flags: int = 0,
) -> bytes:
    """Build a UMI batch for self-checks. Store t_ms at 0x38 (t_sent) and frame_ts_ns at 0x1C."""
    if len(payloads) != SLOT_COUNT:
        raise ValueError(f"Expected {SLOT_COUNT} slots, got {len(payloads)}")
    raw = bytearray(METADATA_SIZE + sum(len(item) for item in payloads))
    raw[0:4] = b"UMI1"
    raw[0x04] = 1
    raw[0x05] = 1
    raw[0x06] = role_code
    raw[0x07] = flags
    raw[0x08] = SLOT_COUNT
    struct.pack_into("<Q", raw, 0x0C, kit_id_hash)
    struct.pack_into("<Q", raw, 0x14, device_id_hash)
    struct.pack_into("<q", raw, 0x1C, frame_ts_ns)
    struct.pack_into("<Q", raw, 0x24, session_id_hash)
    struct.pack_into("<Q", raw, 0x2C, episode_id_hash)
    struct.pack_into("<I", raw, 0x34, seq)
    struct.pack_into("<Q", raw, 0x38, t_ms)
    offset = METADATA_SIZE
    for slot_id, payload in enumerate(payloads):
        base = BATCH_HEADER_SIZE + slot_id * SLOT_HEADER_SIZE
        sample_count = 0
        if slot_id != 0 and payload:
            cursor = 0
            while cursor + SAMPLE_HEADER_SIZE <= len(payload):
                body_len = struct.unpack_from("<H", payload, cursor + 14)[0]
                next_cursor = cursor + SAMPLE_HEADER_SIZE + body_len
                if next_cursor > len(payload):
                    break
                cursor = next_cursor
                sample_count += 1
        raw[base] = 0 if payload else 1
        struct.pack_into("<H", raw, base + 2, sample_count if payload else 0)
        struct.pack_into("<I", raw, base + 8, len(payload))
        raw[offset : offset + len(payload)] = payload
        offset += len(payload)
    return bytes(raw)


def sensor_payload(sample_seq: int, t_ms: float, body: bytes) -> bytes:
    timestamp_ns = int(round(t_ms * 1_000_000))
    return struct.pack("<IQBBH", sample_seq, timestamp_ns, 1, 0, len(body)) + body


def self_check_umi() -> None:
    import cv2
    import numpy as np

    def png(red: int) -> bytes:
        # cv2 uses BGR. Write red to channel 2 and convert back to RGB after decoding.
        bgr = np.zeros((2, 2, 3), dtype=np.uint8)
        bgr[..., 2] = red
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise SystemExit("PNG encoding failed")
        return encoded.tobytes()

    aligner = TimeAligner(buffer_ms=200)
    session = UmiIngest(aligner)
    session.feed(
        json.dumps(
            {
                "type": "task",
                "kit_id": "KIT-UMI-FROZEN-25",
                "session_id": "S-20261012-102510",
                "instruction": "Stack cubes",
            }
        )
    )
    empty = b""
    # Use different send and exposure times to verify clock selection.
    session.feed(
        build_umi_batch(
            2,
            3,
            5,
            [png(10), empty, empty, empty, sensor_payload(9, 2, b"\x01\x02")],
            kit_id_hash=11,
            device_id_hash=12,
            session_id_hash=13,
            episode_id_hash=14,
            frame_ts_ns=105_000_000,
        )
    )
    session.feed(
        build_umi_batch(
            3, 4, 8, [png(20), empty, empty, empty, empty], frame_ts_ns=108_000_000
        )
    )
    session.feed(
        build_umi_batch(
            4, 1, 1, [png(30), empty, empty, empty, empty], frame_ts_ns=101_000_000
        )
    )
    session.feed(
        build_umi_batch(
            1,
            2,
            9000,
            [png(255), empty, empty, empty, empty],
            kit_id_hash=21,
            session_id_hash=13,
            frame_ts_ns=100_000_000,
        )
    )
    aligner.wait_idle()
    if len(aligner.emitted) != 1 or aligner.emitted[0]["t_unix_ms"] != 100.0:
        raise SystemExit(f"UMI alignment should use the head frame_ts_ns, got {aligner.emitted}")
    frame = aligner.emitted[0]
    if frame["frame_ts_ns"] != 100_000_000 or frame["clock_domain"] != CLOCK_DOMAIN_TIMECODE:
        raise SystemExit(f"Incorrect top-level frame_ts_ns or clock_domain: {frame}")
    if frame["t_sent_unix_ms"] != 9000.0:
        raise SystemExit(f"t_sent_unix_ms should preserve the value at 0x38: {frame['t_sent_unix_ms']}")
    if frame["views"]["left"]["t_unix_ms"] != 105 or frame["views"]["right"]["t_unix_ms"] != 108:
        raise SystemExit(f"Left and right frames did not align with the head frame: {frame['views']}")
    if frame["views"]["left"]["frame_ts_ns"] != 105_000_000:
        raise SystemExit(f"View lacks the original frame_ts_ns: {frame['views']['left']}")
    if frame["views"]["left"]["t_sent_unix_ms"] != 5.0:
        raise SystemExit(f"View send time should come from 0x38: {frame['views']['left']}")
    if frame["views"]["head"]["height"] != 2 or frame["views"]["head"]["encoding"] != "rgb8":
        raise SystemExit(f"Head image was not decoded to RGB: {frame['views']['head']}")
    head_rgb = aligner.history_buffer[100.0][-1]["payloads"]["head"]
    if len(head_rgb) != 2 * 2 * 3 or head_rgb[0] != 255:
        raise SystemExit(f"Incorrect decoded head pixels: {head_rgb[:6]!r}")
    gripper = frame["sensors"].get("gripper_left")
    if gripper is None or gripper["data"]["body_hex"] != "0102":
        raise SystemExit(f"Left gripper samples were not emitted with their batch image: {frame['sensors']}")
    if gripper["from_view"] != "left" or gripper["matched_by"] != "batch":
        raise SystemExit(f"Left gripper data should come from the left batch: {gripper}")
    if gripper["data"]["samples"][-1]["body_hex"] != "0102":
        raise SystemExit(f"Sensor samples are missing: {gripper['data']}")
    if frame["kit_id"] != "KIT-UMI-FROZEN-25" or frame["session_id"] != "S-20261012-102510":
        raise SystemExit(f"kit_id or session_id missing from port 8766 output: {frame}")
    if frame["instruction"] != "Stack cubes":
        raise SystemExit(f"Task instruction missing from port 8766 output: {frame}")
    if frame["source"]["kit_id_hash"] != 21 or frame["source"]["session_id_hash"] != 13:
        raise SystemExit(f"Head batch identity missing from source: {frame['source']}")
    if frame["views"]["left"]["source"]["kit_id_hash"] != 11:
        raise SystemExit(f"Left batch identity missing from view: {frame['views']['left']}")
    if frame["episode_name"] != "14" or frame["views"]["left"]["source"]["episode_name"] != "14":
        raise SystemExit(f"Left batch offset 0x2C should decode to episode_name: {frame['episode_name']}")
    if frame["views"]["head"]["source"].get("episode_name"):
        raise SystemExit(f"Zero at head batch offset 0x2C should leave episode_name unset: {frame['views']['head']['source']}")
    if frame["controls"]["task"]["instruction"] != "Stack cubes":
        raise SystemExit(f"Text message missing from controls: {frame['controls']}")
    if aligner.buffers.get("image_head"):
        raise SystemExit("pico-record-2 should stay out of the head buffer")

    for label, kwargs in (
        ("frame_ts_ns=0", {"frame_ts_ns": 0}),
        ("timecode fallback bit3=1", {"frame_ts_ns": 100_000_000, "flags": 0x08}),
    ):
        gate = UmiIngest(TimeAligner(buffer_ms=200))
        gate.feed(
            build_umi_batch(
                1,
                1,
                9000,
                [png(255), empty, empty, empty, sensor_payload(1, 2, b"\x03")],
                **kwargs,
            )
        )
        if gate.aligner.buffers.get("image_head"):
            raise SystemExit(f"{label} batch should stay out of the alignment buffer")
        if gate.dropped_clock.get("head") != 1:
            raise SystemExit(f"{label} should count toward dropped_clock: {gate.dropped_clock}")

    allowed = UmiIngest(TimeAligner(buffer_ms=200), allow_wallclock=True)
    allowed.feed(
        build_umi_batch(
            1, 1, 9000, [png(255), empty, empty, empty, empty],
            frame_ts_ns=100_000_000, flags=0x08,
        )
    )
    if len(allowed.aligner.buffers.get("image_head") or []) != 1:
        raise SystemExit("--allow-wallclock-domain should accept fallback batches")
    allowed.feed(
        build_umi_batch(1, 2, 9000, [png(255), empty, empty, empty, empty], frame_ts_ns=0)
    )
    if allowed.dropped_clock.get("head") != 1:
        raise SystemExit("Reject frame_ts_ns=0 even with fallback enabled")

    # Check time conversion on the left stream to avoid starting the head match thread.
    for header, want in (
        ({"camera": "left", "frame_ts_ns": 100_500_000}, 100.5),
        ({"camera": "left", "t_unix_ms": 100.5}, 100.5),
    ):
        entry = TimeAligner(buffer_ms=200)
        entry.add_image(dict(header), b"L")
        got = (entry.buffers.get("image_left") or [None])[0]
        if got is None or got.t_ms != want:
            raise SystemExit(f"add_image with {header} should yield t_ms={want}, got {got}")
    try:
        TimeAligner(buffer_ms=200).add_image({"camera": "left"}, b"L")
    except ValueError:
        pass
    else:
        raise SystemExit("add_image should fail when both timestamp fields are missing")
