"""Room membership and model lifecycle. The relay owns socket writes and slot replacement cleanup."""
from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .model_paths import resolve_model_path
from .session import (Session, SLOT_MODEL, SLOT_MODEL_PREDICTION, SLOT_PICO_CTRL, SLOT_PICO_DATA,
                      SLOT_UMI_LEFT, SLOT_UMI_RIGHT, slot_for_register)

TERMINAL_SLOTS = (SLOT_PICO_DATA, SLOT_PICO_CTRL, SLOT_UMI_LEFT, SLOT_UMI_RIGHT)
MODEL_STATES = frozenset({"none", "starting", "running", "stopping", "failed"})


def _unix_ms() -> int:
    return time.time_ns() // 1_000_000


class RoomError(Exception):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def normalize_kit_id(value: Any, banned: Iterable[str] | None = None) -> str:
    if not isinstance(value, str):
        raise RoomError("bad_kit_id")
    value = value.strip()
    if (re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is None
            or (banned is not None and value in banned)):
        raise RoomError("bad_kit_id")
    return value


def _identity_string(value: Any, limit: int) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and len(value) <= limit
            and not any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in value))


@dataclass
class ModelState:
    state: str = "none"
    model_version: str = ""
    run_id: str = ""
    handle: Any = None
    since_unix_ms: int = field(default_factory=_unix_ms)
    last_error: str = ""
    model_path: str = ""

    def __post_init__(self) -> None:
        if self.state not in MODEL_STATES:
            raise ValueError("invalid model state")


class Room(Session):
    def __init__(self, kit_id: str) -> None:
        super().__init__()
        self.kit_id = kit_id
        self.room_key = kit_id
        self.lock = self._mu
        self.created_unix_ms = _unix_ms()
        self.model = ModelState()
        self.model_link: Any = None
        self.retired_clients: list[Any] = []
        self.seq = 0
        self.idle_timer: asyncio.Task | None = None
        self._idle_deadline: float | None = None
        # Only lifecycle operations take _op; readers/joins never do.
        self._op = asyncio.Lock()
        self._ready = asyncio.Event()
        self._handle_ready = asyncio.Event()
        self._gap_started = 0.0
        self._gap_ms = 0
        self._unresolved_start = False
        self.stats: dict[str, Any] = {"forwarded": {}, "dropped": {},
                                      "last_batch_unix_ms": None}

    def members_snapshot(self) -> dict:
        return {"pico-record": any(self._slots[s] is not None
                                   for s in (SLOT_PICO_DATA, SLOT_PICO_CTRL)),
                "umi-left": self._slots[SLOT_UMI_LEFT] is not None,
                "umi-right": self._slots[SLOT_UMI_RIGHT] is not None}

    def model_snapshot(self) -> dict:
        m = self.model
        result = {"state": m.state, "model_version": m.model_version,
                  "run_id": m.run_id, "since_unix_ms": m.since_unix_ms}
        if m.model_path:
            result["model_path"] = m.model_path
        return result

    def snapshot(self) -> dict:
        eta = None if self._idle_deadline is None else max(
            0, int((self._idle_deadline - time.monotonic()) * 1000))
        return {"type": "dagger_room_state", "kit_id": self.kit_id,
                "seq": self.seq, "members": self.members_snapshot(),
                "model": self.model_snapshot(), "idle_kill_eta_ms": eta}

    def _empty(self) -> bool:
        return not any(self._slots[s] is not None for s in TERMINAL_SLOTS)

    def _retire_slot_locked(self, slot: str) -> None:
        client = self._slots[slot]
        if client is not None:
            client.replaced = True
            self.retired_clients.append(client)
        self._slots[slot] = None

    def _retire_model_locked(self) -> None:
        self._retire_slot_locked(SLOT_MODEL)
        self._retire_slot_locked(SLOT_MODEL_PREDICTION)
        self.model_link = None

    def _set_state(self, state: str, error: str = "") -> None:
        self.model.state = state
        self.model.since_unix_ms = _unix_ms()
        self.model.last_error = error
        if state != "starting":
            self._ready.set()


@dataclass
class _ApplyEntry:
    future: asyncio.Future
    expires: float = float("inf")


class RoomManager:
    def __init__(self, cfg: Any, scheduler: Any, logger: Any,
                 on_change: Callable | None = None) -> None:
        self.cfg, self.scheduler, self.log = cfg, scheduler, logger
        self.on_change = on_change
        self.rooms: dict[str, Room] = {}
        self._mu = asyncio.Lock()
        self._capacity_mu = asyncio.Lock()
        self._starting = asyncio.Semaphore(self._cfg("model_max_starting", 1))
        self._cache: dict[tuple[Room, str], _ApplyEntry] = {}
        self._reservations: set[Room] = set()
        self._tasks: set[asyncio.Task] = set()
        self._closed = False
        self._started = False
        self._boot_task: asyncio.Task | None = None

    def _cfg(self, key: str, default: Any) -> Any:
        return getattr(self.cfg, key, default)

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        def finished(t: asyncio.Task) -> None:
            self._tasks.discard(t)
            if not t.cancelled() and t.exception() is not None:
                self.log.warn("room background task failed", error=type(t.exception()).__name__)
        task.add_done_callback(finished)
        return task

    async def notify(self, room: Room) -> None:
        if self._closed:
            return
        async with room._mu:
            room.seq += 1
        if self.on_change is not None:
            async def invoke() -> None:
                result = self.on_change(room)
                if inspect.isawaitable(result):
                    await result
            self._spawn(invoke())

    async def join(self, client: Any, reg: dict) -> dict:
        if self._closed:
            raise RoomError("bad_request")
        key = normalize_kit_id(reg.get("kit_id"), self._cfg("banned_kit_ids", ()))
        role, conn = reg.get("role"), reg.get("conn", "")
        try:
            slot = SLOT_MODEL if role == "model" and conn == "model" else slot_for_register(role, conn)
            if slot not in (*TERMINAL_SLOTS, SLOT_MODEL, SLOT_MODEL_PREDICTION):
                raise ValueError("unsupported room slot")
        except (ValueError, TypeError):
            raise RoomError("bad_request") from None
        rejected = False
        async with self._mu:
            room = self.rooms.get(key)
            created = room is None
            if created:
                if slot in (SLOT_MODEL, SLOT_MODEL_PREDICTION):
                    self.log.warn("model registration rejected", kit_id=key, error="room_not_found")
                    raise RoomError("room_not_found")
                room = Room(key)
                self.rooms[key] = room
            async with room._mu:
                old = room._slots[slot]
                if slot in (SLOT_MODEL, SLOT_MODEL_PREDICTION):
                    identity = (reg.get("model_version"), reg.get("run_id"))
                    expected = (room.model.model_version, room.model.run_id)
                    old_identity = None if old is None else (
                        getattr(old, "model_version", None), getattr(old, "run_id", None))
                    if (not _identity_string(identity[0], 4096)
                            or not _identity_string(identity[1], 1024)
                            or identity != expected
                            or room.model.state not in (("starting", "running") if slot == SLOT_MODEL else ("running",))
                            or (old_identity is not None and old_identity != identity)):
                        if slot == SLOT_MODEL:
                            room._set_state("failed", "model_identity_mismatch")
                        rejected = True
                    else:
                        client.model_version, client.run_id = identity
                        if slot == SLOT_MODEL:
                            room._set_state("running")
                            room._gap_ms = max(0, int((time.monotonic() - room._gap_started) * 1000))
                if not rejected:
                    if old is not None and old is not client:
                        old.replaced = True
                        if getattr(old, "device_id", "") != reg.get("device_id", getattr(client, "device_id", "")):
                            self.log.warn("room slot collision", kit_id=key, slot=slot,
                                          old_device=getattr(old, "device_id", ""),
                                          new_device=reg.get("device_id", getattr(client, "device_id", "")))
                    client.slot = slot
                    client.room, client.kit_id = room, key
                    client.replaced_client = old if old is not client else None
                    room._slots[slot] = client
                    cancelled = False
                    if slot in TERMINAL_SLOTS and room.idle_timer is not None:
                        cancelled = True
                        # Reconnection must not cancel an in-flight kill.
                        room._idle_deadline = None
                        if not room._op.locked():
                            room.idle_timer.cancel()
                        room.idle_timer = None
                        self.log.info("room idle cancelled", kit_id=key, by=role)
                    ack = {"kit_id": key, "room_created": created,
                           "room_members": room.members_snapshot(),
                           "model": room.model_snapshot(), "idle_kill_cancelled": cancelled}
        await self.notify(room)
        if rejected:
            self.log.warn("model registration rejected", kit_id=key,
                          error="model_identity_mismatch")
            if slot == SLOT_MODEL:
                self._spawn(self._failed_cleanup(room, "model_identity_mismatch"))
            raise RoomError("model_identity_mismatch")
        self.log.info("room register", kit_id=key, created=created, slot=slot,
                      device=getattr(client, "device_id", ""), members=ack["room_members"])
        return ack

    def _idle_locked(self, room: Room) -> None:
        if room._empty() and room.idle_timer is None:
            delay = self._cfg("room_idle_kill_sec", 300)
            room._idle_deadline = time.monotonic() + delay
            room.idle_timer = self._spawn(self._idle(room, delay))
            self.log.info("room idle started", kit_id=room.kit_id, eta_sec=delay)

    async def leave(self, client: Any) -> bool:
        room = getattr(client, "room", None)
        if room is None or self._closed:
            return False
        disconnected = False
        async with self._mu:
            async with room._mu:
                if (self.rooms.get(room.kit_id) is not room
                        or room._slots.get(client.slot) is not client):
                    return False
                if client.slot == SLOT_MODEL:
                    room._retire_model_locked()
                    if room.model.state in ("running", "starting"):
                        room._set_state("failed", "model_disconnected")
                        disconnected = True
                elif client.slot == SLOT_MODEL_PREDICTION:
                    room._retire_slot_locked(SLOT_MODEL_PREDICTION)
                else:
                    room._slots[client.slot] = None
                if room._empty():
                    if (room.model.state == "none" and room.model.handle is None
                            and not room._unresolved_start and not room._op.locked()):
                        self.rooms.pop(room.kit_id, None)
                    else:
                        self._idle_locked(room)
        await self.notify(room)
        if disconnected:
            self._spawn(self._failed_cleanup(room, "model_disconnected"))
        return True

    async def _failed_cleanup(self, room: Room, error: str) -> None:
        async with room._op:
            async with room._mu:
                if room.model.state != "failed" or room.model.last_error != error:
                    return
            await self._reclaim(room, final_state="failed", final_error=error)

    def _ack(self, room: Room | None, payload: dict, *, error: str = "",
             no_op: bool = False, killed: dict | None = None) -> dict:
        m = room.model if room is not None else ModelState()
        result = {"type": "dagger_model_apply_ack", "msg_id": payload.get("msg_id", ""),
                  "accepted": not bool(error), "state": "starting" if m.state == "stopping" else m.state,
                  "model_version": m.model_version, "run_id": m.run_id,
                  "no_op": no_op, "killed_previous": killed,
                  "gap_ms": 0 if no_op or room is None else room._gap_ms, "error": error}
        if m.model_path:
            result["model_path"] = m.model_path
        return result

    @staticmethod
    def _same_model(model: ModelState, payload: dict) -> bool:
        return (model.model_version, model.run_id, model.model_path) == (
            payload["model_version"], payload["run_id"], payload.get("model_path", ""))

    async def apply(self, client: Any, payload: dict) -> dict:
        room = getattr(client, "room", None)
        if not isinstance(payload, dict):
            return self._ack(room, {}, error="bad_request")
        if self._closed:
            return self._ack(room, payload, error="scheduler_unavailable")
        if room is None or self.rooms.get(room.kit_id) is not room:
            return self._ack(None, payload, error="room_not_found")
        if getattr(client, "role", None) != "pico-record" or getattr(client, "conn", None) != "ctrl":
            return self._ack(room, payload, error="bad_request")
        payload = dict(payload)
        for incoming, canonical in (("dagger_model_version", "model_version"),
                                    ("dagger_run_id", "run_id"),
                                    ("dagger_model_path", "model_path")):
            if incoming in payload:
                payload[canonical] = payload[incoming]
        if "dagger_model_version" not in payload and "source_model_version" in payload:
            payload["model_version"] = payload["source_model_version"]
        if type(payload.get("run_id")) is int and payload["run_id"] >= 0:
            payload["run_id"] = str(payload["run_id"])
        needs_path = (any(k in payload for k in ("dagger_model_version", "dagger_run_id",
                                                "dagger_model_path", "source_model_version", "model_path"))
                      or getattr(self.scheduler, "requires_model_path", False))
        if needs_path and not _identity_string(payload.get("model_path"), 4096):
            return self._ack(room, payload, error="bad_request")
        if not all(_identity_string(payload.get(k), limit) for k, limit in (
                ("msg_id", 256), ("kit_id", 64), ("model_version", 4096), ("run_id", 1024))):
            return self._ack(room, payload, error="bad_request")
        if payload["kit_id"] != getattr(client, "kit_id", None):
            return self._ack(room, payload, error="kit_id_mismatch")
        async with room._mu:
            if room._slots.get(client.slot) is not client:
                return self._ack(room, payload, error="bad_request")
        if not getattr(self.scheduler, "enabled", True):
            return self._ack(room, payload, error="scheduler_unavailable")
        if needs_path:
            try:
                # URI/local aliases share lifecycle identity and persisted metadata.
                payload["model_path"] = str(resolve_model_path(payload["model_path"]))
            except (OSError, ValueError, RuntimeError):
                return self._ack(room, payload, error="model_not_found")
        # Cache by room object so a recreated kit cannot replay old ACKs.
        key = (room, payload["msg_id"])
        # Cache lookup and insertion must not yield.
        self._expire_cache()
        entry = self._cache.get(key)
        if entry is None:
            entry = _ApplyEntry(asyncio.get_running_loop().create_future())
            self._cache[key] = entry
            async with room._mu:
                same = self._same_model(room.model, payload)
                immediate = same and room.model.state in ("starting", "running")
                ack = self._ack(room, payload, no_op=True) if immediate else None
            if immediate:
                entry.future.set_result(ack)
                entry.expires = time.monotonic() + self._cfg("apply_cache_ttl_sec", 600)
            else:
                self._spawn(self._apply_task(room, dict(payload), entry))
        # A cancelled WS reader cannot cancel the operation or shared Future.
        return await asyncio.shield(entry.future)

    def _expire_cache(self) -> None:
        now = time.monotonic()
        for key, entry in list(self._cache.items()):
            if entry.expires <= now:
                del self._cache[key]

    async def _apply_task(self, room: Room, payload: dict, entry: _ApplyEntry) -> None:
        try:
            async with room._op:
                try:
                    result = await self._perform(room, payload)
                finally:
                    # Release unused backend reservations before the next operation.
                    release = getattr(self.scheduler, "release_reservation", None)
                    if release is not None:
                        await release(room.kit_id)
            entry.future.set_result(result)
            entry.expires = time.monotonic() + self._cfg("apply_cache_ttl_sec", 600)
            self.log.info("model apply", kit_id=room.kit_id, state=result["state"],
                          model_version=result["model_version"], run_id=result["run_id"],
                          gap_ms=result["gap_ms"], error=result["error"],
                          no_op=result["no_op"], killed_previous=result["killed_previous"],
                          action="no_op" if result["no_op"] else "kill_then_start" if result["killed_previous"] else "start")
        except asyncio.CancelledError:
            if not entry.future.done():
                entry.future.cancel()
            raise
        except Exception as exc:
            if not entry.future.done():
                entry.future.set_result(self._ack(room, payload, error=self._code(exc, "scheduler_unavailable")))
            entry.expires = time.monotonic() + self._cfg("apply_cache_ttl_sec", 600)
            self.log.warn("model apply failed", kit_id=room.kit_id, error=type(exc).__name__)
        finally:
            self._reservations.discard(room)

    async def _perform(self, room: Room, payload: dict) -> dict:
        prepare = getattr(self.scheduler, "prepare_switch", None)
        validate = getattr(self.scheduler, "validate_switch", None)
        if prepare is not None or validate is not None:
            try:
                options = {"model_path": payload["model_path"]} if "model_path" in payload else {}
                if prepare is not None:
                    await prepare(room.kit_id, payload["model_version"], room.model.handle, **options)
                else:
                    await validate(payload["model_version"], room.model.handle, **options)
            except Exception as exc:
                return self._ack(room, payload, error=self._code(exc, "scheduler_unavailable"))
        identity = (payload["model_version"], payload["run_id"])
        async with room._mu:
            if self.rooms.get(room.kit_id) is not room:
                return self._ack(room, payload, error="room_not_found")
            m = room.model
            if self._same_model(m, payload) and m.state in ("running", "starting"):
                return self._ack(room, payload, no_op=True)
            killed = ({"model_version": m.model_version, "run_id": m.run_id}
                      if m.handle is not None else None)
            unresolved = room._unresolved_start
        async with self._capacity_mu:
            # Reserve capacity across the gap between kill and start.
            used = sum(r in self._reservations or r.model.handle is not None
                       or r._unresolved_start or r.model.state in ("starting", "running", "stopping")
                       for r in self.rooms.values() if r is not room)
            if used >= self._cfg("model_max_running", 1):
                return self._ack(room, payload, error="capacity_exhausted")
            self._reservations.add(room)
        if unresolved and not await self._discover(room):
            return self._ack(room, payload, error="scheduler_unavailable")
        async with room._mu:
            had_handle = room.model.handle is not None
            if had_handle and killed is None:
                killed = {"model_version": room.model.model_version, "run_id": room.model.run_id}
        if not await self._reclaim(room):
            return self._ack(room, payload, error=room.model.last_error, killed=killed)
        async with room._mu:
            room.model = ModelState("starting", *identity, model_path=payload.get("model_path", ""))
            room._ready.clear()
            room._handle_ready.clear()
            if not had_handle:
                room._gap_started = time.monotonic()
            room._gap_ms = 0
        await self.notify(room)
        async with self._starting:
            launch_error = await self._launch(room)
        error = "" if room.model.state == "running" else room.model.last_error or launch_error
        return self._ack(room, payload, error=error, killed=killed)

    @staticmethod
    def _code(exc: Exception, fallback: str) -> str:
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            return fallback
        return getattr(exc, "code", None) or fallback

    async def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        attempts = max(1, self._cfg("scheduler_retry_attempts", 3))
        timeout = self._cfg("model_kill_timeout_sec", 5) if method == "kill" else self._cfg("model_start_timeout_sec", 120)
        for attempt in range(attempts):
            try:
                return await asyncio.wait_for(getattr(self.scheduler, method)(*args, **kwargs), timeout)
            except Exception as exc:
                fallback = {"start": "start_timeout", "kill": "kill_timeout"}.get(method, "scheduler_unavailable")
                code = self._code(exc, fallback)
                retry = code == "scheduler_unavailable" or (method == "kill" and code == "kill_timeout")
                if not retry or attempt + 1 == attempts:
                    raise RoomError(code) from exc
                await asyncio.sleep(min(5, self._cfg("scheduler_retry_base_sec", .25) * 2 ** attempt))

    async def _discover(self, room: Room) -> bool:
        """Recover a handle after a start error; never assume an unknown start died."""
        try:
            entries = await self._call("list")
        except RoomError:
            async with room._mu:
                room._unresolved_start = True
                room._set_state("failed", "scheduler_unavailable")
            await self.notify(room)
            self.log.warn("start handle unresolved", kit_id=room.kit_id)
            return False
        matches = [e for e in entries if e.get("room_key", e.get("kit_id")) == room.kit_id
                   and (e.get("model_version"), e.get("run_id")) == (room.model.model_version, room.model.run_id)
                   and (not room.model.model_path or e.get("model_path") == room.model.model_path)]
        async with room._mu:
            room._unresolved_start = False
            if matches:
                room.model.handle = matches[0]["handle"]
            room._handle_ready.set()
        for extra in matches[1:]:
            self.log.warn("duplicate scheduler identity", kit_id=room.kit_id)
            try:
                await self._call("kill", extra["handle"])
            except RoomError:
                # Keep each unkillable handle represented, reserving capacity.
                await self._retain_orphan(extra)
        return True

    async def _launch(self, room: Room) -> str:
        deadline = time.monotonic() + self._cfg("model_start_timeout_sec", 120)
        async with room._mu:
            room._unresolved_start = True
        try:
            options = {"model_path": room.model.model_path} if room.model.model_path else {}
            handle = await asyncio.wait_for(
                self._call("start", room.kit_id, room.model.model_version, room.model.run_id, **options),
                max(0, deadline - time.monotonic()))
            async with room._mu:
                room.model.handle = handle
                room._unresolved_start = False
                room._handle_ready.set()
            # Registration can finish before start returns the handle.
            async with room._mu:
                if room.model.state == "running":
                    return ""
            remaining = max(0, deadline - time.monotonic())
            await asyncio.wait_for(room._ready.wait(), remaining)
            async with room._mu:
                state, error = room.model.state, room.model.last_error
            if state == "running":
                return ""
            await self._reclaim(room, final_state="failed", final_error=error or "model_disconnected")
            return room.model.last_error
        except (RoomError, TimeoutError, asyncio.TimeoutError) as exc:
            code = self._code(exc, "start_timeout")
            if room._unresolved_start and not await self._discover(room):
                return room.model.last_error
            final = "none" if code == "start_timeout" else "failed"
            if not await self._reclaim(room, final_state=final, final_error=code):
                return room.model.last_error
            return code
        finally:
            room._handle_ready.set()
            await self.notify(room)

    async def _reclaim(self, room: Room, *, final_state: str = "none", final_error: str = "") -> bool:
        async with room._mu:
            handle = room.model.handle
            if handle is not None:
                room._set_state("stopping")
                room._retire_model_locked()
        if handle is not None:
            await self.notify(room)
            try:
                await self._call("kill", handle)
                reclaimed_at = time.monotonic()
            except RoomError as exc:
                async with room._mu:
                    room._set_state("failed", exc.code)
                self.log.warn("model reclaim failed; handle retained", kit_id=room.kit_id, error=exc.code)
                await self.notify(room)
                return False
        async with room._mu:
            if handle is not None:
                room._gap_started = reclaimed_at
            room.model.handle = None
            room._retire_model_locked()
            if final_state == "none":
                room.model = ModelState()
            else:
                room._set_state(final_state, final_error)
        await self.notify(room)
        return True

    async def _idle(self, room: Room, delay: float) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(delay)
            async with room._op:
                async with room._mu:
                    if not room._empty() or room.idle_timer is not task:
                        return
                self.log.info("room idle expired", kit_id=room.kit_id)
                if room._unresolved_start and not await self._discover(room):
                    return
                if not await self._reclaim(room):
                    return
                async with self._mu:
                    async with room._mu:
                        if room._empty() and self.rooms.get(room.kit_id) is room:
                            self.rooms.pop(room.kit_id)
        finally:
            async with room._mu:
                if room.idle_timer is task:
                    room.idle_timer = None
                    room._idle_deadline = None
            await self.notify(room)

    async def _retain_orphan(self, entry: dict) -> None:
        # Quarantine unreclaimed handles for the next recovery.
        key = f"__orphan_{len(self.rooms)}"
        while key in self.rooms:
            key += "_"
        room = Room(key)
        room.model = ModelState("failed", entry.get("model_version", ""),
                                entry.get("run_id", ""), entry.get("handle"),
                                last_error="kill_timeout", model_path=entry.get("model_path", ""))
        self.rooms[key] = room

    async def start(self) -> None:
        if self._started or self._closed:
            return
        if self._boot_task is None or self._boot_task.done():
            self._boot_task = self._spawn(self._restore())
        await asyncio.shield(self._boot_task)

    async def _restore(self) -> None:
        entries = await self._call("list")
        for entry in entries:
            handle = entry.get("handle")
            if handle is None or entry.get("state") == "none":
                continue
            try:
                key = normalize_kit_id(entry.get("room_key", entry.get("kit_id")),
                                       self._cfg("banned_kit_ids", ()))
                if not (_identity_string(entry.get("model_version"), 4096)
                        and _identity_string(entry.get("run_id"), 1024)):
                    raise RoomError("bad_request")
                if "model_path" in entry and not _identity_string(entry["model_path"], 4096):
                    raise RoomError("bad_request")
                async with self._mu:
                    if key in self.rooms:
                        room = self.rooms[key]
                        if room.model.handle == handle:
                            continue
                        # Recovery must not replace a live room.
                        if room.model.handle is not None or room.model.state != "none":
                            raise RoomError("model_identity_mismatch")
                    else:
                        room = Room(key)
                        self.rooms[key] = room
                    async with room._mu:
                        room.model = ModelState("starting", entry["model_version"], entry["run_id"], handle,
                                                model_path=entry.get("model_path", ""))
                        room._ready.clear()
                        room._handle_ready.set()
                        room._gap_started = time.monotonic()
                        self._idle_locked(room)
                self._spawn(self._recovery_watch(room, room.model))
                await self.notify(room)
            except RoomError:
                self.log.warn("orphan model during recovery")
                try:
                    await self._call("kill", handle)
                except RoomError:
                    await self._retain_orphan(entry)
        self._started = True
        self._spawn(self.periodic())

    async def _recovery_watch(self, room: Room, recovered_model: ModelState) -> None:
        try:
            await asyncio.wait_for(room._ready.wait(), self._cfg("model_start_timeout_sec", 120))
        except (TimeoutError, asyncio.TimeoutError):
            async with room._op:
                async with room._mu:
                    if room.model is not recovered_model or room.model.state != "starting":
                        return
                await self._reclaim(room, final_error="start_timeout")

    async def periodic(self) -> None:
        while not self._closed:
            await asyncio.sleep(10)
            self._expire_cache()
            for room in list(self.rooms.values()):
                await self.notify(room)
                async with room._mu:
                    snap, stats = room.snapshot(), dict(room.stats)
                self.log.info("room summary", kit_id=room.kit_id, members=snap["members"],
                              model=snap["model"]["state"], stats=stats,
                              idle_kill_eta_ms=snap["idle_kill_eta_ms"])

    async def close(self) -> None:
        self._closed = True
        # Owned worker processes survive server shutdown for restart recovery.
        while self._tasks:
            tasks = list(self._tasks)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        for entry in self._cache.values():
            if not entry.future.done():
                entry.future.cancel()
        for room in self.rooms.values():
            room.idle_timer = None
            room._idle_deadline = None
