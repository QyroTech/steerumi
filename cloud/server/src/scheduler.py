"""Manage owned Linux worker processes; model registration determines readiness."""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import string
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager

from .model_paths import resolve_model_path


class SchedulerError(Exception):
    """Public failure with a stable, credential-free machine-readable code."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _proc(pid: int):
    try:
        # Split after the last parenthesis because comm may contain spaces and parentheses.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], int(fields[2]), int(fields[3]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _environment(pid: int):
    try:
        return dict(item.split(b"=", 1) for item in
                    Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                    if b"=" in item)
    except OSError:
        return {}


class LocalProcessScheduler:
    def __init__(self, command: list[str] | None = None, model_root: str = "",
                 state_dir: str = "", host: str = "127.0.0.1", path: str = "",
                 token: str = "", kill_timeout: float = 5):
        if sys.platform != "linux":
            raise ValueError("local model process scheduling requires Linux with /proc mounted")
        if not state_dir or not math.isfinite(kill_timeout) or kill_timeout <= 0:
            raise ValueError("private state_dir and positive kill_timeout required")
        self.command = tuple(command or ())
        self.model_root = Path(model_root).resolve() if model_root else None
        self.state_dir = Path(state_dir).resolve()
        self.host, self.path, self.token = host, path, token
        self._aligned_url = ""
        self.kill_timeout = kill_timeout
        self._locks: dict[str, asyncio.Lock] = {}
        self._children: dict[str, subprocess.Popen] = {}
        self._boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._file_lock("owner"):
            owner_file = self.state_dir / "owner.json"
            if owner_file.exists():
                try:
                    self._owner = json.loads(owner_file.read_text())["owner"]
                    if not isinstance(self._owner, str) or len(self._owner) != 32:
                        raise ValueError()
                except (OSError, ValueError, KeyError, TypeError):
                    raise SchedulerError("scheduler_unavailable") from None
            else:
                self._owner = uuid.uuid4().hex
                self._write_json(owner_file, {"owner": self._owner})

    @contextmanager
    def _file_lock(self, key):
        digest = hashlib.sha256(key.encode()).hexdigest()
        with (self.state_dir / (digest + ".lock")).open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)

    def _record_path(self, handle):
        return self.state_dir / (hashlib.sha256(handle.encode()).hexdigest() + ".json")

    def _write_json(self, target, data):
        fd, name = tempfile.mkstemp(prefix=".pending-", dir=self.state_dir)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(data, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, target)
            directory = os.open(self.state_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def _read_record(self, filename):
        try:
            record = json.loads(filename.read_text())
            if (record["owner"] != self._owner or record["boot"] != self._boot
                    or record["handle"] != f'{record["pid"]}:{record["starttime"]}:{record["nonce"]}'
                    or filename != self._record_path(record["handle"])
                    or not isinstance(record["pid"], int) or record["pid"] <= 1
                    or not isinstance(record["starttime"], int) or record["starttime"] < 0
                    or not isinstance(record["nonce"], str) or len(record["nonce"]) != 32
                    or any(c not in "0123456789abcdef" for c in record["nonce"])
                    or record["state"] not in {"starting", "stopping", "none"}
                    or ("model_path" in record and (not isinstance(record["model_path"], str)
                                                    or not record["model_path"] or "\0" in record["model_path"]))
                    or any(not isinstance(record[k], str) or not record[k]
                           for k in ("room_key", "model_version", "run_id", "nonce"))):
                return None
            return record
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _records(self):
        return [r for p in self.state_dir.glob("*.json")
                if (r := self._read_record(p)) is not None]

    def _matches(self, record):
        stat = _proc(record["pid"])
        if (not stat or stat[0] in {"Z", "X"}
                or stat[1:] != (record["pid"], record["pid"], record["starttime"])):
            return False
        env = _environment(record["pid"])
        expected = {"DAGGER_MODEL_OWNER": self._owner,
                    "DAGGER_MODEL_NONCE": record["nonce"],
                    "DAGGER_MODEL_KIT_ID": record["room_key"],
                    "DAGGER_MODEL_VERSION": record["model_version"],
                    "DAGGER_MODEL_RUN_ID": record["run_id"]}
        if record.get("model_path"):
            expected["DAGGER_MODEL_PATH"] = record["model_path"]
        return all(env.get(k.encode()) == v.encode() for k, v in expected.items())

    def _recover(self, room=None):
        # Recover owned session leaders after a crash between spawn and metadata write.
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            stat = _proc(pid)
            if not stat or stat[0] in {"Z", "X"} or stat[1:3] != (pid, pid):
                continue
            env = _environment(pid)
            if env.get(b"DAGGER_MODEL_OWNER") != self._owner.encode():
                continue
            try:
                nonce = env[b"DAGGER_MODEL_NONCE"].decode()
                uuid.UUID(hex=nonce)
                record = {"owner": self._owner, "boot": self._boot, "pid": pid,
                          "starttime": stat[3], "nonce": nonce,
                          "handle": f"{pid}:{stat[3]}:{nonce}", "state": "starting",
                          "room_key": env[b"DAGGER_MODEL_KIT_ID"].decode(),
                          "model_version": env[b"DAGGER_MODEL_VERSION"].decode(),
                          "run_id": env[b"DAGGER_MODEL_RUN_ID"].decode()}
                if env.get(b"DAGGER_MODEL_PATH"):
                    record["model_path"] = env[b"DAGGER_MODEL_PATH"].decode()
            except (KeyError, UnicodeError, ValueError):
                continue
            # Avoid waiting on another room's long-running kill/start.
            if room is not None and record["room_key"] != room:
                continue
            if self._record_path(record["handle"]).exists():
                continue
            # Never overwrite tombstones or concurrent stopping state.
            with self._file_lock("room:" + record["room_key"]):
                if (not self._record_path(record["handle"]).exists()
                        and self._matches(record)):
                    self._write_json(self._record_path(record["handle"]), record)

    def _model_path(self, version, model_path=None):
        try:
            if model_path is not None:
                result = resolve_model_path(model_path, strict=True)
            else:
                if self.model_root is None or not version or Path(version).is_absolute():
                    raise ValueError()
                result = (self.model_root / version).resolve(strict=True)
            if self.model_root is not None:
                result.relative_to(self.model_root)
                if result == self.model_root:
                    raise ValueError()
            return str(result)
        except (OSError, ValueError, RuntimeError):
            raise SchedulerError("model_not_found") from None

    def set_aligned_url(self, url: str) -> None:
        """Provide the bound alignment endpoint to new worker processes."""
        self._aligned_url = url

    def _start(self, room, version, run, requested_path=None):
        with self._file_lock("room:" + room):
            if not self.command:
                raise SchedulerError("scheduler_unavailable")
            model_path = self._model_path(version, requested_path)
            for record in self._records():
                if (record["room_key"], record["model_version"], record["run_id"]) == (room, version, run):
                    if record["state"] != "none" and self._matches(record):
                        if record.get("model_path", model_path) != model_path:
                            raise SchedulerError("model_identity_mismatch")
                        return record["handle"], False
            values = dict(model_version=version, run_id=run, kit_id=room,
                          model_path=model_path)
            try:
                # No attribute/index lookup, conversions or secret placeholders.
                for arg in self.command:
                    for _, field, spec, conversion in string.Formatter().parse(arg):
                        if field is not None and (field not in values or spec or conversion):
                            raise ValueError()
                argv = [arg.format(**values) for arg in self.command]
            except (ValueError, KeyError, TypeError, AttributeError):
                raise SchedulerError("scheduler_unavailable") from None
            nonce = uuid.uuid4().hex
            env = {k: v for k, v in os.environ.items() if not k.startswith("DAGGER_")}
            env.update(DAGGER_MODEL_OWNER=self._owner, DAGGER_MODEL_NONCE=nonce,
                       DAGGER_MODEL_KIT_ID=room, DAGGER_MODEL_VERSION=version,
                       DAGGER_MODEL_RUN_ID=run, DAGGER_MODEL_PATH=model_path,
                       DAGGER_WS_HOST=self.host, DAGGER_WS_PATH=self.path,
                       DAGGER_WS_TOKEN=self.token)
            if self._aligned_url:
                env["DAGGER_ALIGNED_WS_URL"] = self._aligned_url
            child = None
            try:
                child = subprocess.Popen(argv, env=env, start_new_session=True,
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL, close_fds=True)
                stat = _proc(child.pid)
                if not stat or stat[0] in {"Z", "X"}:
                    raise OSError("child exited during spawn")
                handle = f"{child.pid}:{stat[3]}:{nonce}"
                record = dict(owner=self._owner, boot=self._boot, pid=child.pid,
                              starttime=stat[3], nonce=nonce, handle=handle,
                              room_key=room, model_version=version, run_id=run,
                              model_path=model_path, state="starting")
                self._write_json(self._record_path(handle), record)
                self._children[handle] = child
                return handle, True
            except (OSError, ValueError):
                if child is not None:
                    # The unreaped direct child cannot have a reused PID.
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=self.kill_timeout)
                    except subprocess.TimeoutExpired:
                        raise SchedulerError("kill_timeout") from None
                raise SchedulerError("scheduler_unavailable") from None

    async def start(self, room_key: str, model_version: str, run_id: str,
                    model_path: str | None = None) -> str:
        if any(not isinstance(v, str) or not v or "\0" in v
               for v in (room_key, model_version, run_id)):
            raise SchedulerError("scheduler_unavailable")
        if model_path is not None and (not isinstance(model_path, str) or not model_path or "\0" in model_path):
            raise SchedulerError("model_not_found")
        async with self._locks.setdefault(room_key, asyncio.Lock()):
            await asyncio.to_thread(self._recover, room_key)
            args = (room_key, model_version, run_id)
            if model_path is not None:
                args += (model_path,)
            task = asyncio.create_task(asyncio.to_thread(self._start, *args))
            try:
                handle, _ = await asyncio.shield(task)
                return handle
            except asyncio.CancelledError:
                # Do not strand a new process or kill an existing idempotent one.
                try:
                    handle, created = await task
                    if created:
                        await asyncio.to_thread(self._kill, handle)
                finally:
                    raise

    def _group_alive(self, record):
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                stat = _proc(int(entry.name))
                if stat and stat[0] not in {"Z", "X"} and stat[1:3] == (record["pid"], record["pid"]):
                    return True
        return False

    def _owned_group(self, record):
        """Permit kill retries after the original session leader has died."""
        leader = _proc(record["pid"])
        if leader and leader[1:] != (record["pid"], record["pid"], record["starttime"]):
            return False
        found = False
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            stat = _proc(pid)
            if not stat or stat[0] in {"Z", "X"} or stat[1:3] != (record["pid"], record["pid"]):
                continue
            env = _environment(pid)
            if (env.get(b"DAGGER_MODEL_OWNER") != self._owner.encode()
                    or env.get(b"DAGGER_MODEL_NONCE") != record["nonce"].encode()):
                return False
            found = True
        return found

    def _kill(self, handle):
        record = self._read_record(self._record_path(handle))
        if record is None:
            return
        with self._file_lock("room:" + record["room_key"]):
            record = self._read_record(self._record_path(handle))
            if record is None or record["state"] == "none":
                return
            if not (self._matches(record)
                    or record["state"] == "stopping" and self._owned_group(record)):
                # Never signal an unverified process group; only finalize a completed kill.
                if record["state"] == "stopping" and not self._group_alive(record):
                    record["state"] = "none"
                    self._write_json(self._record_path(handle), record)
                    child = self._children.pop(handle, None)
                    if child is not None:
                        child.poll()
                return
            record["state"] = "stopping"
            self._write_json(self._record_path(handle), record)
            if not (self._matches(record) or self._owned_group(record)):
                return
            try:
                os.killpg(record["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
                raise SchedulerError("kill_timeout") from None
            deadline = time.monotonic() + self.kill_timeout
            while self._group_alive(record):
                if time.monotonic() >= deadline:
                    raise SchedulerError("kill_timeout")
                time.sleep(min(0.02, max(0, deadline - time.monotonic())))
            child = self._children.pop(handle, None)
            if child is not None:
                child.poll()  # Reap the direct child.
            record["state"] = "none"
            self._write_json(self._record_path(handle), record)

    async def kill(self, handle: str) -> None:
        record = await asyncio.to_thread(self._read_record, self._record_path(handle))
        if record is None:
            return
        # Queue same-room kills before reserving a worker thread.
        async with self._locks.setdefault(record["room_key"], asyncio.Lock()):
            task = asyncio.create_task(asyncio.to_thread(self._kill, handle))
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

    def _status(self, handle):
        child = self._children.get(handle)
        if child is not None:
            child.poll()
        record = self._read_record(self._record_path(handle))
        if record is None or record["state"] == "none":
            return "none"
        if self._matches(record) or record["state"] == "stopping" and self._owned_group(record):
            return record["state"]
        return "failed"

    async def status(self, handle: str) -> str:
        await asyncio.to_thread(self._recover)
        return await asyncio.to_thread(self._status, handle)

    def _list(self):
        self._recover()
        result = []
        for record in self._records():
            state = self._status(record["handle"])
            if state in {"starting", "stopping"}:
                item = {k: record[k] for k in
                        ("room_key", "model_version", "run_id", "handle")} | {"state": state}
                if record.get("model_path"):
                    item["model_path"] = record["model_path"]
                result.append(item)
        return sorted(result, key=lambda r: (r["room_key"], r["handle"]))

    async def list(self) -> list[dict]:
        return await asyncio.to_thread(self._list)
