"""Write raw frames and unpacked slots for each connection to recordings/<device>/."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from . import protocol

TEXT_MESSAGE = 1
BINARY_MESSAGE = 2


def stable_device_dir(role: str, conn_name: str) -> str:
    if role == "umi-left":
        return "left"
    if role == "umi-right":
        return "right"
    if role == "pico-record":
        return "head"
    if role == "model":
        return "model"
    if role == "model_prediction":
        return "model_prediction"
    name = _safe_token(role)
    if conn_name:
        name += "_" + _safe_token(conn_name)
    return name or "unknown"


def _safe_token(value: str) -> str:
    chars = [ch for ch in value if ch.isalnum() or ch in "-_"]
    return "".join(chars) or "unknown"


def _last_recorded_seq(directory: Path) -> int:
    path = directory / "frames.jsonl"
    if not path.is_file():
        return 0
    last = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            seq = row.get("seq")
            if isinstance(seq, int) and seq > last:
                last = seq
    return last


def _write_register_file(directory: Path, register_json: bytes) -> None:
    pretty = register_json
    try:
        parsed = json.loads(register_json)
        pretty = (json.dumps(parsed, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    except (json.JSONDecodeError, UnicodeError):
        pretty = register_json
    (directory / "register.json").write_bytes(pretty)
    with (directory / "register_history.jsonl").open("ab") as handle:
        handle.write(register_json.strip() + b"\n")


@dataclass
class FrameSummary:
    seq: int = 0
    type: str = ""
    nbytes: int = 0
    status: str = ""
    endian: str = ""
    payload_lens: str = ""
    kinds: str = ""
    directory: str = ""
    has_lag: bool = False
    lag_ms: float = 0.0
    sent_unix_ms: int = 0


class Recorder:
    def __init__(self, root: str) -> None:
        path = Path(root).resolve()
        path.mkdir(parents=True, exist_ok=True)
        self.root = path
        self._mu = threading.Lock()
        self.live: dict[str, SessionLog] = {}

    def open(self, conn_id: str, role: str, conn_name: str, register_json: bytes) -> "SessionLog":
        del conn_id
        key = stable_device_dir(role, conn_name)
        with self._mu:
            existing = self.live.get(key)
            if existing is not None:
                existing.refs += 1
                _write_register_file(existing.directory, register_json)
                return existing
            directory = self.root / key
            (directory / "raw").mkdir(parents=True, exist_ok=True)
            (directory / "slots").mkdir(parents=True, exist_ok=True)
            _write_register_file(directory, register_json)
            session = SessionLog(key=key, directory=directory, frames=_last_recorded_seq(directory), recorder=self)
            session.refs = 1
            session.start()
            self.live[key] = session
            return session

    def release(self, session: "SessionLog") -> None:
        if session is None:
            return
        with self._mu:
            session.refs -= 1
            if session.refs > 0:
                return
            if self.live.get(session.key) is session:
                del self.live[session.key]
        session.close()


class SessionLog:
    def __init__(self, key: str, directory: Path, frames: int, recorder: Recorder) -> None:
        self.key = key
        self.directory = directory
        self.frames = frames
        self.refs = 0
        self.recorder = recorder
        self.on_recorded: Optional[Callable[[FrameSummary, Optional[BaseException]], None]] = None
        self._cond = threading.Condition()
        self._queue: list[tuple[int, bytes]] = []
        self._closed = False
        self._done = threading.Event()
        self._images: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None
        self._err_mu = threading.Lock()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._record_loop, name=f"record-{self.key}", daemon=True)
        self._thread.start()
        if shutil.which("ffmpeg"):
            self._images = queue.Queue(maxsize=8192)
            threading.Thread(target=self._decode_loop, name=f"decode-{self.key}", daemon=True).start()

    def submit(self, message_type: int, payload: bytes) -> None:
        with self._cond:
            if self._closed:
                return
            self._queue.append((message_type, bytes(payload)))
            self._cond.notify()

    def close(self) -> None:
        with self._cond:
            if not self._closed:
                self._closed = True
                self._cond.notify_all()
        self._done.wait()

    def dir(self) -> str:
        return str(self.directory)

    def _record_loop(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._queue and not self._closed:
                        self._cond.wait()
                    if not self._queue and self._closed:
                        return
                    message_type, payload = self._queue.pop(0)
                summary: FrameSummary
                err: Optional[BaseException] = None
                try:
                    summary = self.write_frame(message_type, payload)
                except Exception as exc:
                    summary = FrameSummary()
                    err = exc
                if self.on_recorded is not None:
                    self.on_recorded(summary, err)
        finally:
            self._done.set()
            if self._images is not None:
                try:
                    self._images.put_nowait(None)
                except queue.Full:
                    pass

    def write_frame(self, message_type: int, payload: bytes) -> FrameSummary:
        self.frames += 1
        seq = self.frames
        if message_type == TEXT_MESSAGE:
            return self._write_text(seq, payload)
        if message_type == BINARY_MESSAGE:
            return self._write_binary(seq, payload)
        return self._write_opaque(seq, message_type, payload)

    def _write_text(self, seq: int, payload: bytes) -> FrameSummary:
        name = f"raw/{seq:06d}.txt"
        (self.directory / name).write_bytes(payload)
        line: dict = {"seq": seq, "type": "text", "bytes": len(payload), "file": name}
        try:
            line["json"] = json.loads(payload)
        except (json.JSONDecodeError, UnicodeError):
            line["text"] = payload.decode("utf-8", errors="replace")
        self._append_jsonl(line)
        return FrameSummary(seq=seq, type="text", nbytes=len(payload), status="text", directory=str(self.directory))

    def _write_binary(self, seq: int, payload: bytes) -> FrameSummary:
        name = f"raw/{seq:06d}.bin"
        (self.directory / name).write_bytes(payload)
        decoded, parts = protocol.decode_binary(payload)
        if decoded.get("status") == "unpacked" and parts is not None:
            for index, part in enumerate(parts):
                if not part:
                    continue
                rel = f"slots/{seq:06d}_{index}.bin"
                (self.directory / rel).write_bytes(part)
                decoded["slots"][index]["payload_file"] = rel
                if index == 0:
                    self._enqueue_image(seq, part)
        line = {"seq": seq, "type": "binary", "bytes": len(payload), "file": name, "decoded": decoded}
        summary = FrameSummary(
            seq=seq,
            type="binary",
            nbytes=len(payload),
            status=str(decoded.get("status") or ""),
            endian=str(decoded.get("endian") or ""),
            directory=str(self.directory),
        )
        sent, ok = protocol.sent_unix_ms(payload)
        if ok:
            import time

            lag = float(int(time.time() * 1000) - sent)
            line["t_sent_unix_ms"] = sent
            line["lag_ms"] = lag
            line["lag_frames"] = lag / (1000.0 / 30.0)
            summary.has_lag = True
            summary.lag_ms = lag
            summary.sent_unix_ms = sent
        self._append_jsonl(line)
        if decoded.get("status") == "unpacked":
            lens = []
            kinds = []
            for slot in decoded.get("slots") or []:
                lens.append(int(slot.get("payload_len") or 0))
                kinds.append(slot.get("kind") or "-")
            summary.payload_lens = ",".join(str(n) for n in lens)
            summary.kinds = ",".join(kinds)
        return summary

    def _write_opaque(self, seq: int, message_type: int, payload: bytes) -> FrameSummary:
        name = f"raw/{seq:06d}.type{message_type}.bin"
        (self.directory / name).write_bytes(payload)
        self._append_jsonl(
            {"seq": seq, "type": "other", "message_type": message_type, "bytes": len(payload), "file": name}
        )
        return FrameSummary(seq=seq, type="other", nbytes=len(payload), status="saved", directory=str(self.directory))

    def _append_jsonl(self, value: dict) -> None:
        encoded = json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n"
        with (self.directory / "frames.jsonl").open("ab") as handle:
            handle.write(encoded)

    def _enqueue_image(self, seq: int, payload: bytes) -> None:
        if self._images is None or not _is_annex_b(payload):
            return
        try:
            self._images.put_nowait((seq, bytes(payload)))
        except queue.Full:
            self._note_decode_error(seq, "image queue full")

    def _decode_loop(self) -> None:
        assert self._images is not None
        while True:
            job = self._images.get()
            if job is None:
                return
            seq, payload = job
            try:
                _decode_h264_jpeg(self.directory, seq, payload)
            except Exception as exc:
                self._note_decode_error(seq, str(exc))

    def _note_decode_error(self, seq: int, err: str) -> None:
        with self._err_mu:
            with (self.directory / "decode-errors.log").open("a", encoding="utf-8") as handle:
                handle.write(f"seq={seq} {err}\n")


def _is_annex_b(payload: bytes) -> bool:
    return payload.startswith(b"\x00\x00\x00\x01") or payload.startswith(b"\x00\x00\x01")


def _decode_h264_jpeg(directory: Path, seq: int, payload: bytes) -> None:
    img_dir = directory / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    src = img_dir / f".frame-{seq}-{threading.get_ident()}.h264"
    try:
        src.write_bytes(payload)
        out = img_dir / f"{seq:06d}.jpg"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-frames:v", "1", str(out)],
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg: {detail}")
    finally:
        try:
            os.remove(src)
        except OSError:
            pass
