"""Subscribe to aligned UMI observations and relay policy predictions.

Supports single aligned frames and APR1 current/history pairs. Preserves
source identities and timestamps for inference and trajectory restoration."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import struct
import time
import zlib
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import websockets
from websockets.exceptions import ConnectionClosed
from umi_policy_state import quat_rotate, state_row, valid_pair

VIEWS = (("head", "pico"), ("left", "umi-left"), ("right", "umi-right"))
IMAGE_BYTES = 224 * 224 * 3
FIXED4_SCALE = 10_000


def _pose_xyzw(pose: object) -> list[float]:
    """Parse a pose as xyz+xyzw from named fields or a seven-value sequence."""
    if isinstance(pose, dict):
        if "xyz" in pose and "quat" in pose:
            xyz, quat = pose["xyz"], pose["quat"]
            if not isinstance(xyz, list) or len(xyz) != 3 or not isinstance(quat, list) or len(quat) != 4:
                raise ValueError("tracker xyz/quat need three/four components")
            pose = xyz + quat
        elif all(key in pose for key in ("x", "y", "z", "qx", "qy", "qz", "qw")):
            pose = [pose[key] for key in ("x", "y", "z", "qx", "qy", "qz", "qw")]
        elif "position" in pose and "rotation" in pose:
            position, rotation = pose["position"], pose["rotation"]
            if isinstance(position, dict) and isinstance(rotation, dict):
                pose = [position[key] for key in ("x", "y", "z")] + [
                    rotation[key] for key in ("x", "y", "z", "w")]
            else:
                raise ValueError("tracker nested position/rotation need named components")
        else:
            raise ValueError("unknown tracker pose layout; preserve raw sensors for inspection")
    if not isinstance(pose, (list, tuple)) or len(pose) != 7:
        raise ValueError("tracker pose must contain xyz + quaternion xyzw")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in pose):
        raise ValueError("tracker pose contains nonnumeric components")
    values = [float(value) for value in pose]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("tracker pose contains nonfinite components")
    norm = math.sqrt(sum(value * value for value in values[3:]))
    if norm <= 1e-12:
        raise ValueError("tracker pose contains a zero quaternion")
    return values[:3] + [value / norm for value in values[3:]]


def decode_tracker_anchor(record: dict) -> dict:
    """Bind the aligned frame to its left/right wrist anchors.
    
    Slots 1 and 2 provide the left and right wrist poses. Check sensor
    sample timestamps against the aligned frame tolerance."""
    tracker = record["sensors"]["tracker"]
    samples = tracker["data"]["samples"]
    left = _pose_xyzw(samples[1]["pose"])
    right = _pose_xyzw(samples[2]["pose"])
    anchor_stamp = timestamp_ns(record["frame_ts_ns"])
    sensor_stamp = tracker.get("frame_ts_ns", tracker["data"].get("timestamp_ns"))
    sensor_offset = tracker.get("offset_ms")
    tolerance = float(record["align_tol_ms"])
    alignment_verified = False
    if sensor_stamp is not None:
        sensor_stamp = timestamp_ns(sensor_stamp)
        if abs(sensor_stamp - anchor_stamp) > tolerance * 1_000_000 + 1_000:
            raise ValueError("tracker timestamp exceeds aligned-frame tolerance")
        alignment_verified = True
    if sensor_offset is not None:
        if isinstance(sensor_offset, bool) or not isinstance(sensor_offset, (int, float)):
            raise ValueError("tracker offset_ms is not numeric")
        if not math.isfinite(sensor_offset) or abs(sensor_offset) > tolerance + 0.001:
            raise ValueError("tracker offset_ms exceeds aligned-frame tolerance")
        alignment_verified = True
    sample_timestamps = {}
    for name, index in (("left", 1), ("right", 2)):
        stamp = samples[index].get("timestamp_ns")
        if stamp is not None:
            stamp = timestamp_ns(stamp)
            if abs(stamp - anchor_stamp) > tolerance * 1_000_000 + 1_000:
                raise ValueError(f"{name} tracker sample timestamp exceeds aligned-frame tolerance")
            sample_timestamps[name] = str(stamp)
    return {
        "frame_ts_ns": str(anchor_stamp),
        "left_pose": left, "right_pose": right,
        "left_sample_index": 1, "right_sample_index": 2,
        "pose_layout": "xyz_quaternion_xyzw",
        "tracker_frame_ts_ns": None if sensor_stamp is None else str(sensor_stamp),
        "tracker_offset_ms": sensor_offset,
        "sample_timestamps_ns": sample_timestamps,
        "alignment_verified": alignment_verified,
        "coordinate_convention_verified": False,
    }


def _quat_mul_xyzw(a: list[float], b: list[float]) -> list[float]:
    av, bv, aw, bw = a[:3], b[:3], a[3], b[3]
    cross = [av[1] * bv[2] - av[2] * bv[1],
             av[2] * bv[0] - av[0] * bv[2],
             av[0] * bv[1] - av[1] * bv[0]]
    q = [aw * bv[i] + bw * av[i] + cross[i] for i in range(3)]
    q.append(aw * bw - sum(av[i] * bv[i] for i in range(3)))
    norm = math.sqrt(sum(value * value for value in q))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("prediction contains an invalid quaternion")
    return [value / norm for value in q]


def restore_absolute_chunks(chunks: list, anchor: dict, mode: str = "world") -> list:
    """Restore all trajectory steps using the same observation anchor.
    
    World delta: p = p_anchor + dp, q = dq * q_anchor.
    Body delta: p = p_anchor + R_anchor * dp, q = q_anchor * dq.
    Gripper distances remain absolute."""
    poses = [_pose_xyzw(anchor[key]) for key in ("left_pose", "right_pose")]
    if mode not in ("world", "body"):
        raise ValueError("unknown Policy delta coordinate frame")
    restored = []
    for chunk in chunks:
        trajectory = []
        for step in chunk:
            if len(step) != 16 or not all(math.isfinite(value) for value in step):
                raise ValueError("restoration needs finite 16-dimensional actions")
            absolute = list(step)
            for offset, pose in zip((0, 8), poses):
                delta_xyz = step[offset:offset + 3]
                if mode == "body":
                    delta_xyz = quat_rotate(pose[3:7], delta_xyz)
                absolute[offset:offset + 3] = [pose[i] + delta_xyz[i] for i in range(3)]
                absolute[offset + 3:offset + 7] = (
                    _quat_mul_xyzw(pose[3:7], step[offset + 3:offset + 7]) if mode == "body"
                    else _quat_mul_xyzw(step[offset + 3:offset + 7], pose[3:7]))
            trajectory.append(absolute)
        restored.append(trajectory)
    return restored


def timestamp_ns(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("frame_ts_ns must be a positive integer")
    return value


def _aligned_json(packet: bytes) -> dict:
    offset = 4 if packet[:4] == b"APR1" else 0
    if len(packet) < offset + 4:
        raise ValueError("aligned packet has no JSON length")
    length = struct.unpack_from("<I", packet, offset)[0]
    if not 2 <= length <= 1_000_000 or len(packet) < offset + 4 + length:
        raise ValueError("aligned JSON length is invalid")
    record = json.loads(packet[offset + 4:offset + 4 + length])
    if record.get("type") != "aligned_frame":
        raise ValueError("expected aligned_frame")
    return record


def _gripper_distance(record: dict, side: str) -> float:
    sensor = record["sensors"][f"gripper_{side}"]
    data = sensor["data"]
    samples = data.get("samples", [])
    reading = samples[0] if len(samples) == 1 else data
    values = reading["floats"]
    if len(values) != 1 or isinstance(values[0], bool):
        raise ValueError(f"gripper_{side} requires one real_distance")
    distance = float(values[0])
    if not math.isfinite(distance) or not 0 <= distance <= 118:
        raise ValueError(f"gripper_{side} real_distance must be in 0..118")
    return distance


def _policy_state_snapshot(record: dict) -> dict:
    anchor = decode_tracker_anchor(record)
    head = record["views"]["head"]
    return {
        "row": state_row(anchor["left_pose"], anchor["right_pose"],
                         _gripper_distance(record, "left"),
                         _gripper_distance(record, "right")),
        "timestamp_ns": timestamp_ns(record["frame_ts_ns"]),
        "frame_index": int(head["frame"]),
        "clock_domain": record.get("clock_domain"),
        "source_ids": {key: head.get("source", {}).get(key) for key in
                       ("kit_id_hash", "device_id_hash", "session_id_hash", "episode_id_hash")},
    }


def _decode_aligned_frame(packet: bytes, offset: int, kit_id: str,
                          session_id: str, instruction: str) -> tuple[dict, int]:
    """Decode one legacy aligned frame starting at an arbitrary byte offset."""
    if len(packet) < offset + 4:
        raise ValueError("aligned packet is missing its JSON length")
    header_size = struct.unpack_from("<I", packet, offset)[0]
    if not 2 <= header_size <= 1_000_000 or len(packet) < offset + 4 + header_size:
        raise ValueError("invalid aligned JSON length")
    record = json.loads(packet[offset + 4:offset + 4 + header_size])
    if record.get("type") != "aligned_frame":
        raise ValueError("expected an aligned_frame packet")
    views = record["views"]
    if set(views) != {source for source, _ in VIEWS}:
        raise ValueError("aligned packet needs head, left and right views")
    tolerance = float(record["align_tol_ms"])
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid alignment tolerance")
    images, stamps = {}, {}
    offset += 4 + header_size
    head_stamp = timestamp_ns(views["head"]["frame_ts_ns"])
    if timestamp_ns(record["frame_ts_ns"]) != head_stamp:
        raise ValueError("aligned frame timestamp differs from head frame_ts_ns")
    for source, role in VIEWS:
        view = views[source]
        if (int(view["width"]), int(view["height"]), view["encoding"]) != (224, 224, "rgb8"):
            raise ValueError(f"{source} must be 224x224 rgb8")
        count = int(view["nbytes"])
        if count != IMAGE_BYTES or len(packet) < offset + count:
            raise ValueError(f"{source} rgb8 payload is incomplete")
        stamp = timestamp_ns(view["frame_ts_ns"])
        if abs(stamp - head_stamp) > tolerance * 1_000_000 + 1_000:
            raise ValueError(f"{source} exceeds the alignment tolerance")
        images[role] = base64.b64encode(packet[offset:offset + count]).decode("ascii")
        stamps[role] = stamp
        offset += count
    frame_index = int(views["head"]["frame"])
    if frame_index < 0:
        raise ValueError("head frame index must be nonnegative")
    anchor, anchor_error = None, None
    try:
        anchor = decode_tracker_anchor(record)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        anchor_error = f"{type(exc).__name__}: {exc}"
    policy_row, policy_error = None, None
    try:
        policy_row = _policy_state_snapshot(record)["row"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        policy_error = f"{type(exc).__name__}: {exc}"
    return {
        "kit_id": kit_id, "session_id": session_id, "instruction": instruction,
        "frame_index": frame_index, "timestamp_ns": head_stamp,
        "clock_domain": record.get("clock_domain"),
        "image_timestamps_ns": stamps, "images_rgb8_b64": images,
        "source_ids": {
            source: {key: views[source].get("source", {}).get(key)
                     for key in ("role", "kit_id_hash", "device_id_hash",
                                 "session_id_hash", "episode_id_hash", "batch_seq")}
            for source, _ in VIEWS
        },
        "view_frames": {source: int(views[source]["frame"]) for source, _ in VIEWS},
        "view_timestamps_ns": {source: stamps[role] for source, role in VIEWS},
        "sensors": record.get("sensors"),
        "anchor_state": anchor, "anchor_state_error": anchor_error,
        "policy_state_row": policy_row, "policy_state_error": policy_error,
    }, offset


def _validate_pair_history(current: dict, history: dict) -> bool:
    if history["timestamp_ns"] >= current["timestamp_ns"]:
        raise ValueError("upstream history must precede the current observation")
    if history["frame_index"] >= current["frame_index"]:
        raise ValueError("upstream history frame must precede the current frame")
    if history["clock_domain"] != current["clock_domain"]:
        raise ValueError("current/history clock domains differ")
    episode_verified = True
    for view, _ in VIEWS:
        current_ids, old_ids = current["source_ids"][view], history["source_ids"][view]
        for key in ("kit_id_hash", "device_id_hash", "session_id_hash"):
            value = current_ids[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{view} has no valid {key} for history matching")
            if value != old_ids[key]:
                raise ValueError(f"{view} current/history {key} differ")
        episode, old_episode = current_ids.get("episode_id_hash"), old_ids.get("episode_id_hash")
        if episode and old_episode and episode != old_episode:
            raise ValueError(f"{view} current/history episodes differ")
        if not episode or not old_episode:
            episode_verified = False
    return episode_verified


def decode_packet(packet: bytes, kit_id: str, session_id: str, instruction: str) -> dict:
    """Decode a single aligned frame or an APR1 current/history pair."""
    if not isinstance(packet, bytes) or len(packet) < 4:
        raise ValueError("aligned packet must be a binary WebSocket message")
    paired = packet[:4] == b"APR1"
    current, offset = _decode_aligned_frame(packet, 4 if paired else 0,
                                           kit_id, session_id, instruction)
    if not paired:
        if offset != len(packet):
            raise ValueError("unexpected bytes after aligned RGB payloads")
        return current
    current["adv_history"] = None
    current["adv_episode_verified"] = False
    current["adv_history_error"] = None
    try:
        history, offset = _decode_aligned_frame(packet, offset, kit_id, session_id, instruction)
        if offset != len(packet):
            raise ValueError("unexpected bytes after APR1 history payloads")
        current["adv_episode_verified"] = _validate_pair_history(current, history)
        current["adv_history"] = history
    except (KeyError, TypeError, ValueError, struct.error) as exc:
        current["adv_history_error"] = str(exc)
    return current


def select_adv_reference(observation: dict, source: str = "model-cache", *,
                         history_seconds: float | None = None,
                         tolerance_ms: float = 150.0) -> dict:
    """Use upstream history as supplied; retain the span only for diagnostics."""
    if source == "upstream":
        if "adv_history" not in observation:
            return {**observation, "adv_history": None,
                    "adv_history_error": "upstream packet has no history observation",
                    "adv_episode_verified": False}
        return observation
    if source != "model-cache":
        raise ValueError("Adv reference source must be model-cache or upstream")
    return {key: value for key, value in observation.items()
            if key not in ("adv_history", "adv_history_error", "adv_episode_verified")}


def output_message(result: dict, observation: dict) -> dict:
    """Return model outputs with the exact source frames used for inference."""
    sources = observation["source_ids"]
    head = sources["head"]
    policy = dict(result["policy"])
    policy["action_representation"] = "anchor_relative_wrist_pose"
    anchor = observation.get("anchor_state")
    restoration = {"ready": False, "error": observation.get("anchor_state_error"),
                   "coordinate_convention_verified": False}
    if anchor is not None:
        if int(anchor["frame_ts_ns"]) != observation["timestamp_ns"]:
            raise ValueError("tracker anchor does not match prediction input frame_ts_ns")
        try:
            policy["absolute_chunks"] = restore_absolute_chunks(
                policy["chunks"], anchor, policy.get("delta_coordinate_frame", "world"))
            restoration["ready"] = True
            restoration["error"] = None
        except (KeyError, TypeError, ValueError) as exc:
            restoration["error"] = str(exc)
    return {
        "type": "model_prediction",
        "schema_version": 1,
        "request_id": (
            f"{head['session_id_hash']}:{head['device_id_hash']}:"
            f"{observation['view_frames']['head']}"
        ),
        "kit_id_hash": head["kit_id_hash"],
        "device_id_hash": head["device_id_hash"],
        "session_id_hash": head["session_id_hash"],
        "source_ids": sources,
        "input_frame": {
            "anchor_timestamp_ns": observation["timestamp_ns"],
            "frames": observation["view_frames"],
            "timestamps_ns": observation["view_timestamps_ns"],
            "anchor_state": anchor,
            "anchor_state_error": observation.get("anchor_state_error"),
        },
        "sensors": observation.get("sensors"),
        "trajectory_restoration": restoration,
        "binding": {
            "kit_id": observation["kit_id"],
            "session_id": observation["session_id"],
            "instruction": observation["instruction"],
            "origin": "model_adapter",
        },
        "policy": policy,
        "advantage": result["advantage"],
        "inference_finished_unix_ms": time.time_ns() / 1_000_000,
    }


def encode_action_payload(values: list[float], shape: tuple[int, int, int], codec: str) -> tuple[bytes, dict]:
    """Encode action chunks in sample, step, dimension order."""
    if codec == "float32":
        actions = struct.pack(f"<{len(values)}f", *values)
        return actions, {
            "dtype": "float32", "byte_order": "little", "order": "C",
            "shape": list(shape), "offset": 0, "nbytes": len(actions),
        }

    if codec != "fixed4_zlib":
        raise ValueError(f"unsupported output codec: {codec}")
    if shape[2] != 16:
        raise ValueError("fixed4_zlib requires 16 action dimensions")
    quantized = [round(value * FIXED4_SCALE) for value in values]
    if any(value < -2_147_483_648 or value > 2_147_483_647 for value in quantized):
        raise ValueError("action exceeds the fixed4 int32 range")
    raw = struct.pack(f"<{len(quantized)}i", *quantized)
    actions = zlib.compress(raw, level=6)
    return actions, {
        "dtype": "int32", "byte_order": "little", "order": "C",
        "shape": list(shape), "offset": 0, "nbytes": len(actions),
        "scale": FIXED4_SCALE, "compression": "zlib",
        "uncompressed_nbytes": len(raw),
    }


def encode_prediction_packet(result: dict, n_samples: int | None = None,
                             codec: str = "float32", *,
                             action_representation: str = "anchor_relative") -> bytes:
    """Pack metadata followed by the selected binary action encoding."""
    policy = dict(result["policy"])
    if action_representation == "absolute":
        if not result.get("trajectory_restoration", {}).get("ready"):
            raise ValueError("absolute trajectory unavailable: current tracker state is missing or invalid")
        chunks = policy["absolute_chunks"]
        representation = "absolute_wrist_pose"
    elif action_representation == "anchor_relative":
        chunks = policy["chunks"]
        representation = "anchor_relative_wrist_pose"
    else:
        raise ValueError("unknown output action representation")
    shape = (int(policy["samples"]), int(policy["action_len"]), int(policy["action_dim"]))
    if len(chunks) != shape[0] or any(
        len(chunk) != shape[1] or any(len(step) != shape[2] for step in chunk)
        for chunk in chunks
    ):
        raise ValueError("Policy chunks do not match the declared shape")
    if n_samples is not None:
        if not 1 <= n_samples <= shape[0]:
            raise ValueError("invalid number of transmitted Policy samples")
        chunks = chunks[:n_samples]
        shape = (n_samples, shape[1], shape[2])
    values = [value for chunk in chunks for step in chunk for value in step]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Policy chunks contain non-finite values")
    actions, action_descriptor = encode_action_payload(values, shape, codec)
    advantage = result["advantage"]
    metadata = {
        "type": "model_prediction",
        "schema_version": 4 if codec == "fixed4_zlib" else 3,
        "frame_ts_ns": str(result["input_frame"]["anchor_timestamp_ns"]),
        "frame": result["input_frame"]["frames"]["head"],
        "kit_id_hash": result["kit_id_hash"],
        "session_id_hash": result["session_id_hash"],
        "device_id_hash": result["device_id_hash"],
        "batch_seq": result["source_ids"]["head"].get("batch_seq"),
        "policy": {
            "model_name": policy.get("model_name"),
            "action_freq": policy["action_freq"],
            "first_action_step_offset": policy["first_action_step_offset"],
            "chunks_payload": action_descriptor,
            "action_representation": representation,
        },
        "advantage": {
            "ready": advantage["ready"],
            "score": advantage["score"],
            "threshold": advantage["threshold"],
            "is_ood": advantage["is_ood"],
            "history_source": advantage.get("history_source", "model_cache"),
            "history_delta_ms": advantage.get("history_delta_ms"),
            "episode_verified": advantage.get("episode_verified"),
            "ood_ready": advantage.get("ood_ready", advantage["is_ood"] is not None),
            "ood_reason": advantage.get("ood_reason"),
            "history_frame": advantage["history_frame_index"],
            "history_frame_ts_ns": (
                None if advantage["history_timestamp_ns"] is None
                else str(advantage["history_timestamp_ns"])
            ),
        },
    }
    if action_representation == "absolute":
        metadata["policy"]["anchor_state"] = result["input_frame"]["anchor_state"]
        metadata["policy"]["quaternion_order"] = "xyzw"
        metadata["policy"]["gripper_representation"] = "absolute_real_distance"
    header = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack("<I", len(header)) + header + actions


class PredictionBroadcast:
    """Fan out latest predictions without allowing slow readers to block inference."""

    def __init__(self, codec: str, action_representation: str = "anchor_relative") -> None:
        self.codec = codec
        self.action_representation = action_representation
        self.subscribers: set[asyncio.Queue[bytes]] = set()

    async def subscribe(self, websocket) -> None:
        queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        self.subscribers.add(queue)
        try:
            while True:
                await websocket.send(await queue.get())
        except ConnectionClosed:
            pass
        finally:
            self.subscribers.discard(queue)

    def publish(self, result: dict) -> None:
        payload = encode_prediction_packet(result, codec=self.codec,
                                           action_representation=self.action_representation)
        for queue in self.subscribers:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(payload)


class PredictionRelay:
    """Push ten Policy candidates to a dedicated relay output connection."""

    def __init__(self, args, status: dict) -> None:
        self.args = args
        self.status = status
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1)

    def publish(self, result: dict) -> None:
        packet = encode_prediction_packet(result, n_samples=10, codec=self.args.output_codec,
                                           action_representation=self.args.output_action_representation)
        if self.queue.full():
            self.queue.get_nowait()
            self.status["output_dropped"] = self.status.get("output_dropped", 0) + 1
        self.queue.put_nowait(packet)

    async def _send(self, websocket) -> None:
        while True:
            packet = await self.queue.get()
            await websocket.send(packet)
            self.status["output_sent"] = self.status.get("output_sent", 0) + 1
            self.status["output_bytes"] = len(packet)
            write_json(self.args.status, self.status)

    async def run(self) -> None:
        while True:
            sender = None
            closed = None
            try:
                headers = None
                if self.args.relay_token_env:
                    token = os.environ.get(self.args.relay_token_env)
                    if not token:
                        raise ValueError("relay token environment variable is unset")
                    headers = {"X-Dagger-Token": token}
                async with websockets.connect(
                    self.args.relay_url, additional_headers=headers,
                    max_size=8 * 1024 * 1024, compression=None,
                ) as websocket:
                    await websocket.send(json.dumps({"type": "register", "role": self.args.relay_role}))
                    ack = json.loads(await asyncio.wait_for(websocket.recv(), timeout=5))
                    if not isinstance(ack, dict) or ack.get("type") != "register_ack":
                        raise ValueError("relay output registration was not acknowledged")
                    self.status["relay_connected"] = True
                    self.status["relay_error"] = None
                    write_json(self.args.status, self.status)
                    sender = asyncio.create_task(self._send(websocket))
                    closed = asyncio.create_task(websocket.wait_closed())
                    done, _ = await asyncio.wait((sender, closed), return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        task.result()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Do not include URLs or header values in shared status logs.
                self.status["relay_error"] = type(exc).__name__
            finally:
                for task in (sender, closed):
                    if task is not None:
                        task.cancel()
                await asyncio.gather(*(task for task in (sender, closed) if task is not None), return_exceptions=True)
                self.status["relay_connected"] = False
                write_json(self.args.status, self.status)
            await asyncio.sleep(1)


def http_request(url: str, payload: dict, method: str = "POST") -> dict:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    request = Request(url, data=body, method=method,
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read(500).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


def write_json(path: str, value: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False)
    os.replace(temporary, target)


async def run(args: argparse.Namespace) -> None:
    service = args.service_url.rstrip("/")
    adv_service = args.adv_service_url.rstrip("/") if args.adv_service_url else None
    services = [service] + ([adv_service] if adv_service else [])
    session = {"kit_id": args.kit_id, "session_id": args.session_id,
               "instruction": args.instruction}
    # A restarted adapter must not reuse model history from its previous process.
    async def reset_sessions() -> None:
        await asyncio.gather(*(asyncio.to_thread(
            http_request, url + f"/sessions/{args.kit_id}/{args.session_id}",
            {}, "DELETE") for url in services))
        await asyncio.gather(*(asyncio.to_thread(
            http_request, url + "/sessions", session) for url in services))

    await reset_sessions()
    queue: asyncio.Queue[tuple[float, bytes, list | None, str | None, str]] = asyncio.Queue(maxsize=1)
    status = {
        "connected": False, "received": 0, "dropped": 0, "submitted": 0,
        "rejected": 0, "last_frame": None, "last_error": None,
        "roundtrip_ms": None, "source_url": args.url,
        "policy_service_url": service, "adv_service_url": adv_service,
        "adv_reference_source": args.adv_reference_source,
        "adv_history_seconds": args.adv_history_seconds,
        "adv_history_tolerance_ms": args.adv_history_tolerance_ms,
        "kit_id": args.kit_id, "session_id": args.session_id,
        "episode_name": None, "session_resets": 0,
    }
    write_json(args.status, status)
    broadcast = (PredictionRelay(args, status) if args.relay_url else
                 PredictionBroadcast(args.output_codec, args.output_action_representation))
    status["output_action_representation"] = args.output_action_representation

    async def infer_latest() -> None:
        last_submit = 0.0
        last_frame = -1
        last_timestamp = -1
        last_sources = None
        rollback_candidate = None
        seen_episode = None
        # Track submitted frames even when no prediction is published.
        last_posted_frame = -1
        last_posted_stamp = -1
        posted_rollback = None

        async def forget_capture() -> None:
            nonlocal last_frame, last_timestamp, last_sources, rollback_candidate
            nonlocal last_posted_frame, last_posted_stamp, posted_rollback
            await reset_sessions()
            last_frame = -1
            last_timestamp = -1
            last_sources = None
            rollback_candidate = None
            last_posted_frame = -1
            last_posted_stamp = -1
            posted_rollback = None
            status["session_resets"] = status.get("session_resets", 0) + 1

        while True:
            received_at, packet, state_pair, state_error, episode_name = await queue.get()
            wait = last_submit + 1.0 / args.max_hz - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            while not queue.empty():
                received_at, packet, state_pair, state_error, episode_name = queue.get_nowait()
                status["dropped"] += 1
            if (time.monotonic() - received_at) * 1000 > args.max_frame_age_ms:
                status["dropped"] += 1
                write_json(args.status, status)
                continue
            try:
                # Reset model history when a new capture begins.
                if episode_name and seen_episode and episode_name != seen_episode:
                    await forget_capture()
                if episode_name:
                    seen_episode = episode_name
                    status["episode_name"] = episode_name
                observation = select_adv_reference(
                    decode_packet(packet, **session), args.adv_reference_source,
                    history_seconds=args.adv_history_seconds,
                    tolerance_ms=args.adv_history_tolerance_ms,
                )
                observation["policy_state_raw"] = state_pair
                if state_pair is None:
                    observation["policy_state_error"] = state_error
                frame = observation["frame_index"]
                stamp = observation["timestamp_ns"]
                sources = tuple(
                    tuple(observation["source_ids"][view][key] for key in
                          ("kit_id_hash", "device_id_hash", "session_id_hash", "episode_id_hash"))
                    for view, _ in VIEWS
                )
                source_changed = last_sources is not None and sources != last_sources
                frame_reset = False
                if not source_changed and frame < last_frame and stamp > last_timestamp:
                    # Require consecutive advancing packets before accepting a counter reset.
                    if rollback_candidate is not None:
                        old_frame, old_stamp, count = rollback_candidate
                        count = count + 1 if frame > old_frame and stamp > old_stamp else 1
                    else:
                        count = 1
                    rollback_candidate = (frame, stamp, count)
                    frame_reset = count >= 3
                    if not frame_reset:
                        status["dropped"] += 1
                        write_json(args.status, status)
                        continue
                if source_changed or frame_reset:
                    # Clear both model history and predictions; never mix capture sessions.
                    await forget_capture()
                if (not episode_name and last_posted_frame >= 0
                        and frame < last_posted_frame and stamp > last_posted_stamp):
                    if posted_rollback is not None:
                        old_frame, old_stamp, count = posted_rollback
                        count = count + 1 if frame > old_frame and stamp > old_stamp else 1
                    else:
                        count = 1
                    posted_rollback = (frame, stamp, count)
                    if count < 3:
                        status["dropped"] += 1
                        write_json(args.status, status)
                        continue
                    await forget_capture()
                elif not episode_name:
                    posted_rollback = None
                if frame <= last_frame or stamp <= last_timestamp:
                    status["dropped"] += 1
                    write_json(args.status, status)
                    continue
                rollback_candidate = None
                last_posted_frame = frame
                last_posted_stamp = stamp
                last_submit = time.monotonic()
                if adv_service:
                    result, adv_result = await asyncio.gather(
                        asyncio.to_thread(http_request, service + "/observations", observation),
                        asyncio.to_thread(http_request, adv_service + "/observations/advantage", observation),
                    )
                    responses = (result, adv_result)
                else:
                    result = await asyncio.to_thread(
                        http_request, service + "/observations", observation
                    )
                    responses = (result,)
                for response in responses:
                    if (response.get("kit_id") != session["kit_id"] or
                            response.get("session_id") != session["session_id"] or
                            response.get("frame_index") != frame or
                            response.get("timestamp_ns") != stamp):
                        raise ValueError("model response identity/frame_ts_ns does not match input")
                if adv_service:
                    result["advantage"] = adv_result["advantage"]
                published = output_message(result, observation)
                if args.latest_prediction:
                    await asyncio.to_thread(write_json, args.latest_prediction, published)
                if args.output_action_representation == "absolute" and not published["trajectory_restoration"]["ready"]:
                    status["output_blocked"] = status.get("output_blocked", 0) + 1
                    status["output_error"] = published["trajectory_restoration"]["error"]
                else:
                    broadcast.publish(published)
                    status["output_error"] = None
                last_frame = frame
                last_timestamp = stamp
                last_sources = sources
                status["submitted"] += 1
                status["last_frame"] = frame
                status["policy_model"] = result["policy"].get("model_name")
                status["roundtrip_ms"] = round((time.monotonic() - last_submit) * 1000, 1)
                status["last_error"] = None
                status["anchor_state_ready"] = observation.get("anchor_state") is not None
                status["anchor_state_error"] = observation.get("anchor_state_error")
                status["trajectory_restoration"] = published["trajectory_restoration"]
            except Exception as exc:
                status["rejected"] += 1
                status["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            write_json(args.status, status)

    output_server = None
    relay_task = None
    if args.relay_url:
        relay_task = asyncio.create_task(broadcast.run())
    else:
        output_server = await websockets.serve(
            broadcast.subscribe, args.output_host, args.output_port,
            max_size=8 * 1024 * 1024, compression=None,
        )
    worker = asyncio.create_task(infer_latest())
    try:
        while True:
            try:
                async with websockets.connect(
                    args.url, max_size=8 * 1024 * 1024, compression=None,
                ) as websocket:
                    status["connected"] = True
                    status["last_error"] = None
                    write_json(args.status, status)
                    last_status = time.monotonic()
                    previous_state = None
                    seen_episode = None
                    async for packet in websocket:
                        status["received"] += 1
                        episode_name = ""
                        try:
                            record = _aligned_json(packet)
                            episode_name = str(record.get("episode_name") or "").strip()
                            if episode_name and seen_episode and episode_name != seen_episode:
                                previous_state = None
                            if episode_name:
                                seen_episode = episode_name
                                status["episode_name"] = episode_name
                            current_state = _policy_state_snapshot(record)
                            if valid_pair(previous_state, current_state):
                                state_pair = [previous_state["row"], current_state["row"]]
                                state_error = None
                            else:
                                state_pair = None
                                state_error = "no adjacent previous frame with aligned wrists and grippers"
                            previous_state = current_state
                        except (KeyError, IndexError, TypeError, ValueError, struct.error) as exc:
                            state_pair = None
                            state_error = f"{type(exc).__name__}: {exc}"
                            previous_state = None
                            episode_name = ""
                        if queue.full():
                            queue.get_nowait()
                            status["dropped"] += 1
                        queue.put_nowait((time.monotonic(), packet, state_pair, state_error, episode_name))
                        if time.monotonic() - last_status >= 1:
                            write_json(args.status, status)
                            last_status = time.monotonic()
            except Exception as exc:
                status["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
            status["connected"] = False
            write_json(args.status, status)
            await asyncio.sleep(1)
    finally:
        if output_server is not None:
            output_server.close()
            await output_server.wait_closed()
        if relay_task is not None:
            relay_task.cancel()
            await asyncio.gather(relay_task, return_exceptions=True)
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UMI aligned WebSocket to model client")
    parser.add_argument("--url", required=True, help="time_server.py aligned output")
    parser.add_argument("--service-url", required=True)
    parser.add_argument("--adv-service-url", help="optional Advantage-only HTTP service")
    parser.add_argument("--adv-reference-source", choices=("model-cache", "upstream"),
                        default="model-cache",
                        help="default: original fixed-time history cache; ignore APR1 reference")
    parser.add_argument("--adv-history-seconds", type=float,
                        help="validate upstream span; no cache lookup in upstream mode")
    parser.add_argument("--adv-history-tolerance-ms", type=float, default=150.0)
    parser.add_argument("--kit-id", required=True)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--latest-prediction")
    parser.add_argument("--relay-url", help="dedicated relay prediction WebSocket endpoint")
    parser.add_argument("--relay-role", help="prediction role accepted by the relay")
    parser.add_argument("--relay-token-env", help="environment variable containing X-Dagger-Token")
    parser.add_argument("--output-host", default="127.0.0.1")
    parser.add_argument("--output-port", type=int, default=8767)
    parser.add_argument("--output-codec", choices=("float32", "fixed4_zlib"),
                        default="float32")
    parser.add_argument("--output-action-representation", choices=("anchor_relative", "absolute"),
                        default="anchor_relative",
                        help="absolute requires the current frame LA/RB tracker; never reuse old state")
    parser.add_argument("--max-hz", type=float, default=10.0)
    parser.add_argument("--max-frame-age-ms", type=float, default=500.0)
    args = parser.parse_args()
    if args.adv_service_url and args.adv_service_url.rstrip("/") == args.service_url.rstrip("/"):
        parser.error("Advantage service must be separate from the Policy service")
    if args.adv_service_url and args.adv_reference_source != "upstream":
        parser.error("Advantage-only service requires --adv-reference-source upstream")
    if args.adv_history_seconds is not None and (
            not math.isfinite(args.adv_history_seconds) or args.adv_history_seconds <= 0):
        parser.error("--adv-history-seconds must be finite and positive")
    if not math.isfinite(args.adv_history_tolerance_ms) or args.adv_history_tolerance_ms < 0:
        parser.error("--adv-history-tolerance-ms must be finite and nonnegative")
    if args.relay_url and (not args.relay_role or args.relay_role == "model"):
        parser.error("direct output requires a dedicated relay role; model would replace the alignment connection")
    if args.max_hz <= 0 or not math.isfinite(args.max_hz):
        parser.error("--max-hz must be finite and positive")
    if args.max_frame_age_ms <= 0 or not math.isfinite(args.max_frame_age_ms):
        parser.error("--max-frame-age-ms must be finite and positive")
    return args


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
