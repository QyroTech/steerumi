"""Device WebSocket intake, relay, and alignment callbacks."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, PayloadTooBig

from . import protocol
from .config import Config, dial_address, parse_listen
from .health import HealthMonitor
from .link import ModelLink
from .logx import SafeLogger
from .record import BINARY_MESSAGE, TEXT_MESSAGE, Recorder
from .rooms import RoomManager, RoomError
from .session import (
    CAMERA_OF_SLOT,
    SLOT_MODEL,
    SLOT_MODEL_PREDICTION,
    SLOT_PICO_CTRL,
    UPLINK_SLOTS,
    ClientConn,
    Session,
    slot_for_register,
)

TOKEN_HEADER = "X-Dagger-Token"
REGISTER_TIMEOUT_S = 5.0
MAX_CONTROL_BYTES = 1 << 20

OnFrame = Callable[[bytes], None]
OnText = Callable[[str], None]
OnCamera = Callable[[str], None]


def read_limit(max_frame_bytes: int) -> int:
    return max(max_frame_bytes, MAX_CONTROL_BYTES)


def _base36(n: int) -> str:
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    if n == 0:
        return "0"
    chars = []
    while n:
        n, rem = divmod(n, 36)
        chars.append(alphabet[rem])
    return "".join(reversed(chars))


def _constant_time_equal(got: str, want: str) -> bool:
    if len(got) != len(want):
        return False
    return hmac.compare_digest(got.encode(), want.encode())


def _control_type(payload: bytes) -> str:
    try:
        head = json.loads(payload)
    except (json.JSONDecodeError, UnicodeError):
        return ""
    if isinstance(head, dict) and isinstance(head.get("type"), str):
        return head["type"]
    return ""


def _logged_control_type(typ: str) -> str:
    if not typ:
        return "-"
    return typ[:64]


class DisabledScheduler:
    """Rooms can run without touching process or persistent model state."""

    enabled = False

    async def list(self) -> list[dict]:
        return []


def _configured_scheduler(cfg: Config):
    if not cfg.model_command:
        return DisabledScheduler()
    from .scheduler import LocalProcessScheduler
    host, port = parse_listen(cfg.addr)
    return LocalProcessScheduler(command=list(cfg.model_command), model_root=cfg.model_root,
                                 state_dir=cfg.scheduler_state_dir, host=dial_address(host, port),
                                 path=cfg.websocket_path, token=cfg.token,
                                 kill_timeout=cfg.model_kill_timeout_sec)


class RelayServer:
    def __init__(
        self,
        cfg: Config,
        logger: SafeLogger,
        on_uplink_frame: Optional[OnFrame] = None,
        on_uplink_text: Optional[OnText] = None,
        on_camera_reset: Optional[OnCamera] = None,
        health_log_path: str = "dagger-health.log",
        sync_log_path: str = "dagger-sync.jsonl",
        scheduler=None,
        on_room_frame: Optional[Callable] = None,
        on_room_text: Optional[Callable] = None,
        on_room_camera_reset: Optional[Callable] = None,
        on_room_destroy: Optional[Callable] = None,
    ) -> None:
        cfg.validate()
        self.cfg = cfg
        self.log = logger
        self.session = Session()
        self.health = HealthMonitor(logger, sync_log_path=sync_log_path, health_log_path=health_log_path)
        self.recorder: Optional[Recorder] = None
        if cfg.recording_enabled:
            self.recorder = Recorder(cfg.record_dir)
        self.on_uplink_frame = on_uplink_frame
        self.on_uplink_text = on_uplink_text
        self.on_camera_reset = on_camera_reset
        self.next_id = 0
        self.model: Optional[ModelLink] = None
        self.model_mu = asyncio.Lock()
        self.test_model_hold: Optional[asyncio.Event] = None
        self._last_offline_log = 0
        self._last_queue_log = 0
        self._servers = []
        self._accepting = False
        self._alignment_status_queue: asyncio.Queue = asyncio.Queue(maxsize=1)
        self.on_room_frame = on_room_frame
        self.on_room_text = on_room_text
        self.on_room_camera_reset = on_room_camera_reset
        self.on_room_destroy = on_room_destroy
        self._room_status_pending: dict[str, dict] = {}
        self._room_alignment_pending: dict[str, dict] = {}
        self._room_writers: dict[str, asyncio.Task] = {}
        self._room_wake: dict[str, asyncio.Event] = {}
        self._apply_tasks: set[asyncio.Task] = set()
        self.rooms = None
        if cfg.phase2_enabled:
            if scheduler is None:
                scheduler = _configured_scheduler(cfg)
            self.rooms = RoomManager(cfg, scheduler, logger, on_change=self._room_changed)
        # Serialize decode and reset outside the event loop.
        self._callback_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dagger-ingest")

    def record_dir(self) -> str:
        if self.recorder is None:
            return ""
        return str(self.recorder.root)

    async def serve(self, stop: asyncio.Event) -> None:
        host, port = parse_listen(self.cfg.addr)
        self.health.start()
        limit = read_limit(self.cfg.max_frame_bytes)
        logging.getLogger("websockets.server").setLevel(logging.ERROR)
        ws_server = await serve(
            self.handle,
            host,
            port,
            process_request=self.process_request,
            compression=None,
            max_size=limit,
            max_queue=None,
            ping_interval=None,
            ping_timeout=None,
            close_timeout=1,
            open_timeout=5,
            start_serving=False,
        )
        self._servers.append(ws_server)
        try:
            if self.rooms is not None:
                # Complete recovery before accepting model requests.
                if hasattr(self.rooms.scheduler, "host"):
                    address = ws_server.sockets[0].getsockname()
                    self.rooms.scheduler.host = dial_address(address[0], address[1])
                await self.rooms.start()
            await ws_server.start_serving()
            self._accepting = True
        except BaseException:
            ws_server.close()
            await ws_server.wait_closed()
            if self.rooms is not None:
                await self.rooms.close()
            self.health.stop()
            await asyncio.to_thread(self._callback_pool.shutdown, wait=True, cancel_futures=True)
            raise
        lag_task = asyncio.create_task(self._monitor_loop_lag())
        alignment_writer = asyncio.create_task(self._write_alignment_status())
        try:
            await stop.wait()
        finally:
            lag_task.cancel()
            alignment_writer.cancel()
            await asyncio.gather(lag_task, alignment_writer, return_exceptions=True)
            if self.rooms is not None:
                await self.rooms.close()
            for task in list(self._apply_tasks) + list(self._room_writers.values()):
                task.cancel()
            await asyncio.gather(*self._apply_tasks, *self._room_writers.values(), return_exceptions=True)
            ws_server.close()
            await ws_server.wait_closed()
            self.health.stop()
            await asyncio.to_thread(self._callback_pool.shutdown, wait=True, cancel_futures=True)

    def _session_for(self, client: ClientConn):
        return client.room if self.rooms is not None else self.session

    async def _close_retired(self, client) -> None:
        if client.link is not None:
            await client.link.close()
        else:
            await client.close_with_reason("model_retired")

    async def _room_changed(self, room) -> None:
        retired = list(getattr(room, "retired_clients", ()))
        room.retired_clients.clear()
        for client in retired:
            task = asyncio.create_task(self._close_retired(client))
            self._apply_tasks.add(task)
            task.add_done_callback(self._apply_tasks.discard)
        if self.rooms.rooms.get(room.kit_id) is not room:
            self._room_status_pending.pop(room.kit_id, None)
            self._room_alignment_pending.pop(room.kit_id, None)
            task = self._room_writers.pop(room.kit_id, None)
            if task is not None:
                task.cancel()
            self._room_wake.pop(room.kit_id, None)
            if self.on_room_destroy is not None:
                await self._run_callback(self.on_room_destroy, room)
            return
        self._room_status_pending[room.kit_id] = room.snapshot()
        self._wake_room_writer(room)

    def _wake_room_writer(self, room) -> None:
        kit_id = room.kit_id
        event = self._room_wake.setdefault(kit_id, asyncio.Event())
        task = self._room_writers.get(kit_id)
        if task is None or task.done():
            self._room_writers[kit_id] = asyncio.create_task(self._write_room_status(room, event))
        event.set()

    def submit_room_alignment_status(self, room, payload: dict) -> None:
        if self.rooms.rooms.get(room.kit_id) is not room:
            return
        self._room_alignment_pending[room.kit_id] = dict(payload)
        self._wake_room_writer(room)

    async def _write_room_status(self, room, event: asyncio.Event) -> None:
        while True:
            await event.wait()
            event.clear()
            payloads = [self._room_status_pending.pop(room.kit_id, None),
                        self._room_alignment_pending.pop(room.kit_id, None)]
            for payload in payloads:
                if payload is None:
                    continue
                client = await room.get(SLOT_PICO_CTRL)
                if client is None or not client.registration_complete or client._closed:
                    continue
                if not await self._sender_current(client):
                    continue
                try:
                    await client.write_json(payload)
                except Exception as exc:
                    self.log.warn("room status send failed", kit_id=room.kit_id,
                                  error_type=type(exc).__name__)

    async def _run_callback(self, callback: Callable, value) -> None:
        await asyncio.get_running_loop().run_in_executor(self._callback_pool, callback, value)

    async def _run_room_callback(self, callback: Callable, room, payload) -> None:
        # Capture the generation at ingress so queued frames cannot cross model switches.
        model = room.model
        generation = (model.since_unix_ms, model.handle, room.model_link)

        def invoke(_):
            if (self.rooms.rooms.get(room.kit_id) is room and room.model is model
                    and model.state == "running"
                    and (model.since_unix_ms, model.handle, room.model_link) == generation):
                callback(room, payload)

        await self._run_callback(invoke, None)

    def submit_alignment_status(self, payload: dict) -> None:
        """Event-loop-only, bounded latest-report queue; never stalls the timer."""
        if self._alignment_status_queue.full():
            self._alignment_status_queue.get_nowait()
        self._alignment_status_queue.put_nowait(dict(payload))

    async def _write_alignment_status(self) -> None:
        while True:
            payload = await self._alignment_status_queue.get()
            client = await self.session.get(SLOT_PICO_CTRL)
            # A periodic report must never precede this socket's register_ack.
            if client is None or not client.registration_complete or client._closed:
                continue
            if not await self._sender_current(client):
                continue
            try:
                await client.write_json(payload)
            except Exception as exc:
                self.log.warn("alignment status send failed", conn_id=client.id,
                              seq=payload.get("seq"), error_type=type(exc).__name__, error=str(exc))

    async def _monitor_loop_lag(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            expected = loop.time() + 1.0
            await asyncio.sleep(1.0)
            lag_ms = (loop.time() - expected) * 1000
            if lag_ms > 250:
                self.log.warn("event loop delayed", lag_ms=round(lag_ms, 1))

    def bound_port(self) -> int:
        if not self._accepting or not self._servers or not self._servers[0].sockets:
            return 0
        return int(self._servers[0].sockets[0].getsockname()[1])

    def process_request(self, connection, request):
        path = request.path.split("?", 1)[0]
        if path == "/healthz":
            return connection.respond(200, "ok\n")
        allowed = path in (self.cfg.websocket_path, self.cfg.ctrl_websocket_path)
        if not allowed:
            if path.startswith("/dagger/"):
                self.log.warn("websocket handshake rejected", reason="bad_path")
            return connection.respond(404, "404 page not found\n")
        tokens = request.headers.get_all(TOKEN_HEADER)
        if len(tokens) != 1 or not _constant_time_equal(tokens[0], self.cfg.token):
            self.log.warn("websocket handshake rejected", reason="bad_token")
            return connection.respond(401, "unauthorized\n")
        return None

    async def handle(self, ws) -> None:
        conn_id = self._next_conn_id()
        self.log.info("websocket connected", conn_id=conn_id)
        try:
            await self._handle_connection(conn_id, ws)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log.warn("websocket handler failed", conn_id=conn_id, error=str(exc))

    async def _handle_connection(self, conn_id: str, ws) -> None:
        started = time.monotonic()
        try:
            client, reg_raw = await self._register(conn_id, ws)
        except Exception as exc:
            self.log.warn("websocket disconnected", conn_id=conn_id, reason=str(exc))
            try:
                await ws.close()
            except Exception:
                pass
            return

        client.registration_complete = True
        if self.rooms is not None:
            await self.rooms.notify(client.room)
        recorded = None
        if self.recorder is not None:
            try:
                recorded = self.recorder.open(client.id, client.role, client.conn, reg_raw)
                self.log.info("recording session", conn_id=conn_id, dir=recorded.dir())
            except Exception as exc:
                self.log.warn("record session failed", conn_id=conn_id, error=str(exc))
                recorded = None
        if recorded is not None:
            def _on_recorded(summary, err, conn_id=conn_id):
                if err is not None:
                    self.log.warn("record frame failed", conn_id=conn_id, error=str(err))
                    return
                if summary.seq <= 1 or summary.seq % 30 == 0:
                    self.log.info("frame recorded", **_frame_log_fields(conn_id, summary))

            recorded.on_recorded = _on_recorded

        echo_task: Optional[asyncio.Task] = None
        if client.slot == SLOT_PICO_CTRL and self.cfg.echo_interval_ms > 0:
            echo_task = asyncio.create_task(self._pico_ctrl_echo_loop(client))
        end_reason = "peer_closed"
        try:
            async for message in ws:
                record_type = None
                record_payload = None
                if isinstance(message, (bytes, bytearray)):
                    payload = bytes(message)
                    record_type = BINARY_MESSAGE
                    record_payload = payload
                    if client.slot == SLOT_MODEL_PREDICTION:
                        await self._forward_binary_to_pico(client, payload)
                    else:
                        try:
                            protocol.validate_frame(payload, self.cfg.max_frame_bytes)
                        except protocol.ValidationError as exc:
                            self._log_frame_rejected(conn_id, client, exc)
                            end_reason = "invalid_frame"
                            await client.close_with_reason("invalid_frame")
                            return
                        self.health.observe(client.role, client.conn, payload)
                        if client.slot in UPLINK_SLOTS and await self._sender_current(client):
                            forwarded = await self._forward_to_model(payload, client)
                            if self.rooms is not None:
                                if forwarded and self.on_room_frame is not None:
                                    await self._run_room_callback(self.on_room_frame, client.room, payload)
                            elif self.on_uplink_frame is not None:
                                await self._run_callback(self.on_uplink_frame, payload)
                elif isinstance(message, str):
                    raw = message.encode("utf-8")
                    record_type = TEXT_MESSAGE
                    record_payload = raw
                    await self._handle_control(client, raw)
                    if client.slot in UPLINK_SLOTS and await self._sender_current(client):
                        if self.rooms is not None:
                            if client.room.model.state == "running" and self.on_room_text is not None:
                                await self._run_room_callback(self.on_room_text, client.room, message)
                        elif self.on_uplink_text is not None:
                            await self._run_callback(self.on_uplink_text, message)
                if recorded is not None and record_payload is not None and record_type is not None:
                    recorded.submit(record_type, record_payload)
        except PayloadTooBig:
            end_reason = "frame_too_large"
            self.log.warn(
                "binary frame rejected",
                conn_id=conn_id,
                role=client.role,
                reason="frame_too_large",
                frame_len=-1,
                slot_count=-1,
            )
        except ConnectionClosed as exc:
            end_reason = str(exc)
        except asyncio.CancelledError:
            end_reason = "handler_cancelled"
            raise
        except Exception as exc:
            end_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.log.info(
                "websocket read ended",
                conn_id=conn_id,
                role=client.role,
                conn=client.conn,
                reason=end_reason,
                close_code=ws.close_code,
                close_reason=ws.close_reason,
                duration_s=round(time.monotonic() - started, 3),
            )
            # Close before recorder / model cleanup, which may take time.
            await client.close_with_reason("closed")
            if echo_task is not None:
                echo_task.cancel()
                try:
                    await echo_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
            frames = 0
            if recorded is not None and self.recorder is not None:
                await asyncio.to_thread(self.recorder.release, recorded)
                frames = recorded.frames
            if self.rooms is not None:
                cleared = await self.rooms.leave(client)
            else:
                cleared = await self.session.clear(client)
            if client.link is not None:
                await self._detach_model(client.link)
                await client.link.close()
            else:
                await client.close_with_reason("closed")
            if cleared:
                self.health.mark_offline(client.role, client.conn)
            self.log.info(
                "websocket disconnected",
                conn_id=conn_id,
                role=client.role,
                conn=client.conn,
                slot_cleared=cleared,
                frames=frames,
                reason=end_reason,
                close_code=ws.close_code,
                close_reason=ws.close_reason,
                duration_s=round(time.monotonic() - started, 3),
            )

    def _log_frame_rejected(self, conn_id: str, client: ClientConn, err: protocol.ValidationError) -> None:
        self.log.warn(
            "binary frame rejected",
            conn_id=conn_id,
            role=client.role,
            reason=err.reason,
            frame_len=err.frame_len,
            slot_count=err.slot_count,
        )

    async def _register(self, conn_id: str, ws) -> tuple[ClientConn, bytes]:
        try:
            message = await asyncio.wait_for(ws.recv(), REGISTER_TIMEOUT_S)
        except Exception as exc:
            raise RuntimeError("register read failed") from exc
        if not isinstance(message, str):
            raise RuntimeError("first message must be register text")
        try:
            reg = json.loads(message)
        except json.JSONDecodeError as exc:
            raise RuntimeError("invalid register json") from exc
        if not isinstance(reg, dict) or reg.get("type") != "register":
            raise RuntimeError("first message must be register")
        try:
            slot = slot_for_register(str(reg.get("role") or ""), str(reg.get("conn") or ""))
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        client = ClientConn(
            conn_id,
            slot,
            str(reg.get("role") or ""),
            str(reg.get("conn") or ""),
            str(reg.get("device_id") or ""),
            str(reg.get("session_id") or ""),
            ws,
        )
        room_fields = {}
        if self.rooms is not None:
            try:
                room_fields = await self.rooms.join(client, reg)
            except RoomError as exc:
                await client.write_json({"type": "register_ack", "accepted": False,
                                         "conn_id": conn_id, "error": exc.code})
                await client.close_with_reason(exc.code)
                self.log.warn("room registration rejected", conn_id=conn_id, error=exc.code)
                raise RuntimeError(exc.code) from exc
            replaced = client.replaced_client
        else:
            replaced = await self.session.register(client)
        self.log.info(
            "websocket registered",
            conn_id=conn_id,
            role=client.role,
            conn=client.conn,
            device_id=client.device_id,
            session_id=client.session_id,
            fw_ver=str(reg.get("fw_ver") or ""),
            proto_ver=reg.get("proto_ver") or 0,
            slot_table_ver=reg.get("slot_table_ver") or 0,
            time_src=str(reg.get("time_src") or ""),
            capabilities=reg.get("capabilities"),
            echo_interval_ms=self.cfg.echo_interval_ms if client.slot == SLOT_PICO_CTRL else 0,
            keepalive_sec=self.cfg.keepalive_sec,
        )
        link = None
        if client.slot == SLOT_MODEL:
            link = await self._publish_model(client)
        echo_ms = self.cfg.echo_interval_ms if client.slot == SLOT_PICO_CTRL else 0
        try:
            await client.write_json(
                {
                    "type": "register_ack",
                    "accepted": True,
                    "conn_id": conn_id,
                    "role": client.role,
                    "conn": client.conn,
                    "keepalive_sec": self.cfg.keepalive_sec,
                    "echo_interval_ms": echo_ms,
                    "server_time_unix_ms": int(time.time() * 1000),
                    "redirect_to": None,
                    **room_fields,
                }
            )
        except Exception as exc:
            if link is not None:
                await self._detach_model(link)
                await link.close()
            if self.rooms is not None:
                await self.rooms.leave(client)
            else:
                await self.session.clear(client)
            if replaced is not None:
                await replaced.close_with_reason("replaced")
            raise RuntimeError("register ack failed") from exc
        if link is not None:
            link.run_task = asyncio.create_task(link.run())
        self.health.mark_online(client.role, client.conn)
        camera = CAMERA_OF_SLOT.get(client.slot)
        if camera:
            if self.rooms is not None and self.on_room_camera_reset is not None:
                await self._run_callback(
                    lambda value: self.on_room_camera_reset(*value), (client.room, camera)
                )
            elif self.on_camera_reset is not None:
                await self._run_callback(self.on_camera_reset, camera)
        if replaced is not None:
            self.log.info(
                "websocket slot replaced",
                old_conn_id=replaced.id,
                new_conn_id=conn_id,
                role=client.role,
                conn=client.conn,
                old_device_id=replaced.device_id,
                new_device_id=client.device_id,
                old_session_id=replaced.session_id,
                new_session_id=client.session_id,
            )
            if replaced.link is not None:
                await self._detach_model(replaced.link)
                await replaced.link.close()
            else:
                await replaced.close_with_reason("replaced")
        return client, message.encode("utf-8")

    async def _publish_model(self, client: ClientConn) -> Optional[ModelLink]:
        link = ModelLink(client, self.cfg.queue_capacity, self.test_model_hold)
        session = self._session_for(client)
        async with session._mu:
            if session._slots.get(SLOT_MODEL) is not client:
                return None
            client.link = link
            if self.rooms is not None:
                client.room.model_link = link
            else:
                async with self.model_mu:
                    self.model = link
        return link

    async def _detach_model(self, link: Optional[ModelLink]) -> None:
        if link is None:
            return
        if self.rooms is not None:
            room = link.client.room
            async with room._mu:
                if room.model_link is link:
                    room.model_link = None
        else:
            async with self.model_mu:
                if self.model is link:
                    self.model = None

    async def _forward_to_model(self, frame: bytes, client: Optional[ClientConn] = None) -> bool:
        if self.rooms is not None:
            if client is None or not await self._sender_current(client):
                return False
            room = client.room
            async with room._mu:
                link = room.model_link if room.model.state == "running" else None
                if link is not None and (not link.client.registration_complete or link.client._closed):
                    link = None
            if link is None:
                self._note_room_drop(room, client.role)
                return False
        else:
            async with self.model_mu:
                link = self.model
        if link is None:
            self._note_drop("offline")
            return False
        queued, dropped_oldest = await link.enqueue(frame)
        if not queued:
            if self.rooms is not None:
                self._note_room_drop(client.room, client.role)
            else:
                self._note_drop("offline")
            return False
        if self.rooms is not None:
            counts = client.room.stats["forwarded"]
            counts[client.role] = counts.get(client.role, 0) + 1
            client.room.stats["last_batch_unix_ms"] = int(time.time() * 1000)
        if dropped_oldest:
            if self.rooms is not None:
                self._note_room_drop(client.room, client.role)
            else:
                self._note_drop("queue_full")
        return True

    def _note_room_drop(self, room, role: str) -> None:
        counts = room.stats["dropped"]
        counts[role] = counts.get(role, 0) + 1
        room.stats["last_batch_unix_ms"] = int(time.time() * 1000)
        now = time.monotonic()
        if now - getattr(room, "_last_drop_log", -3.0) >= 3:
            room._last_drop_log = now
            self.log.info("room batch dropped", kit_id=room.kit_id,
                          model_state=room.model.state, dropped=dict(counts))

    def _note_drop(self, reason: str) -> None:
        now = int(time.time())
        if reason == "queue_full":
            if self._last_queue_log == now:
                return
            self._last_queue_log = now
        else:
            if self._last_offline_log == now:
                return
            self._last_offline_log = now
        self.log.info("model frame dropped", reason=reason)

    async def model_stats(self) -> tuple[int, int]:
        async with self.model_mu:
            link = self.model
        if link is None:
            return 0, 0
        return await link.stats()

    async def _sender_current(self, client: Optional[ClientConn]) -> bool:
        if client is None or client.replaced:
            return False
        if self.rooms is not None and client.slot in (SLOT_MODEL, SLOT_MODEL_PREDICTION):
            m = client.room.model
            if m.state != "running" or (client.model_version, client.run_id) != (m.model_version, m.run_id):
                return False
        return await self._session_for(client).get(client.slot) is client

    async def _pico_ctrl_echo_loop(self, client: ClientConn) -> None:
        """Send protocol v1 dagger_echo to PICO ctrl every echo_interval_ms to prevent idle watchdog timeouts."""
        interval_s = self.cfg.echo_interval_ms / 1000.0
        if interval_s <= 0:
            return
        seq = 0
        try:
            while True:
                await asyncio.sleep(interval_s)
                if client.replaced or client._closed:
                    return
                if not await self._sender_current(client):
                    return
                seq += 1
                try:
                    await client.write_json(
                        {
                            "type": "dagger_echo",
                            "seq": seq,
                            "sent_at_unix_ms": int(time.time() * 1000),
                        }
                    )
                except Exception as exc:
                    self.log.warn(
                        "ctrl echo failed",
                        conn_id=client.id,
                        seq=seq,
                        error_type=type(exc).__name__,
                        error=str(exc),
                    )
                    await client.close_with_reason("echo_write_failed")
                    return
        except asyncio.CancelledError:
            raise

    async def _handle_control(self, client: ClientConn, payload: bytes) -> None:
        if len(payload) > MAX_CONTROL_BYTES:
            self.log.info(
                "control message dropped",
                type="-",
                reason="too_large",
                bytes=len(payload),
                role=client.role,
                conn=client.conn,
            )
            return
        typ = _control_type(payload)
        if self.rooms is not None and client.slot == SLOT_PICO_CTRL and typ == "dagger_model_apply":
            if not await self._sender_current(client):
                return
            task = asyncio.create_task(self._apply_model(client, json.loads(payload)))
            self._apply_tasks.add(task)
            task.add_done_callback(self._apply_tasks.discard)
            return
        if client.slot in (SLOT_MODEL, SLOT_MODEL_PREDICTION) and typ in ("ood", "ts_echo", "model_prediction"):
            await self._forward_text_to_pico(client, typ, payload)
            return
        if client.slot == SLOT_PICO_CTRL and typ == "ood_ack":
            await self._forward_ood_ack(client, payload)
            return
        if client.slot == SLOT_PICO_CTRL and typ == "dagger_echo_ack":
            return
        self.log.info(
            "control message dropped",
            type=_logged_control_type(typ),
            reason="not_allowed",
            role=client.role,
            conn=client.conn,
        )

    async def _apply_model(self, client: ClientConn, payload: dict) -> None:
        try:
            ack = await self.rooms.apply(client, payload)
            self.log.info("model apply ack", kit_id=client.kit_id, msg_id=ack.get("msg_id", ""),
                          accepted=ack["accepted"], state=ack["state"], error=ack["error"],
                          no_op=ack["no_op"])
            # A replacement control socket must retry the request to get its ACK.
            if await self._sender_current(client) and not client._closed:
                await client.write_json(ack)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log.warn("model apply handler failed", kit_id=client.kit_id,
                          error_type=type(exc).__name__)

    async def _forward_binary_to_pico(self, src: ClientConn, payload: bytes) -> None:
        if not await self._sender_current(src):
            self.log.info("model binary dropped", reason="stale_sender", bytes=len(payload))
            return
        dst = await self._session_for(src).get(SLOT_PICO_CTRL)
        if dst is None or not await self._sender_current(dst):
            self.log.info("model binary dropped", reason="offline", bytes=len(payload))
            return
        if not await self._sender_current(src) or await self._session_for(src).get(SLOT_PICO_CTRL) is not dst:
            self.log.info("model binary dropped", reason="offline", bytes=len(payload))
            return
        try:
            await dst.write_binary(payload)
        except Exception:
            self.log.info("model binary dropped", reason="write_failed", bytes=len(payload))
            return
        self.log.info("model binary forwarded", bytes=len(payload))

    async def _forward_text_to_pico(self, src: ClientConn, typ: str, payload: bytes) -> None:
        if not await self._sender_current(src):
            self.log.info("control message dropped", type=typ, reason="stale_sender")
            return
        dst = await self._session_for(src).get(SLOT_PICO_CTRL)
        if dst is None or not await self._sender_current(dst):
            self.log.info("control message dropped", type=typ, reason="offline")
            return
        if not await self._sender_current(src) or await self._session_for(src).get(SLOT_PICO_CTRL) is not dst:
            self.log.info("control message dropped", type=typ, reason="offline")
            return
        try:
            await dst.write_text(payload)
        except Exception:
            self.log.info("control message dropped", type=typ, reason="write_failed")
            return
        self.log.info("control message forwarded", type=typ, bytes=len(payload))

    async def _forward_ood_ack(self, src: ClientConn, payload: bytes) -> None:
        if not await self._sender_current(src):
            self.log.info("control message dropped", type="ood_ack", reason="stale_sender")
            return
        if self.rooms is not None:
            async with src.room._mu:
                link = src.room.model_link if src.room.model.state == "running" else None
        else:
            async with self.model_mu:
                link = self.model
        if link is None or link.client is None or not await self._sender_current(link.client):
            self.log.info("control message dropped", type="ood_ack", reason="offline")
            return
        if not await self._sender_current(src) or await self._session_for(src).get(SLOT_MODEL) is not link.client:
            self.log.info("control message dropped", type="ood_ack", reason="offline")
            return
        if not await link.enqueue_text(payload):
            self.log.info("control message dropped", type="ood_ack", reason="offline")
            return
        self.log.info("control message forwarded", type="ood_ack", bytes=len(payload))

    def _next_conn_id(self) -> str:
        self.next_id += 1
        return "c-" + _base36(self.next_id)


def _frame_log_fields(conn_id: str, summary) -> dict:
    fields = {
        "conn_id": conn_id,
        "seq": summary.seq,
        "type": summary.type,
        "bytes": summary.nbytes,
        "status": summary.status,
        "dir": summary.directory,
    }
    if summary.endian:
        fields["endian"] = summary.endian
    if summary.payload_lens:
        fields["payload_lens"] = summary.payload_lens
        fields["kinds"] = summary.kinds
    if summary.has_lag:
        fields["lag_ms"] = summary.lag_ms
        fields["t_sent_unix_ms"] = summary.sent_unix_ms
    return fields
