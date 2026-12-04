"""Phase-two room-local alignment and authenticated APR1 subscriptions."""
from __future__ import annotations

import asyncio
import hmac
import json
import threading
from dataclasses import dataclass, field
from http import HTTPStatus

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .batch_align import TimeAligner, UmiIngest
from .config import dial_address, verify_bind_host
from .logx import SafeLogger
from .rooms import RoomError, normalize_kit_id
from .server import RelayServer

ALIGNMENT_STATUS_INTERVAL_S = 3.0
REGISTER_TIMEOUT_S = 5.0
WRITE_TIMEOUT_S = 2.0


def _generation(room):
    # Worker threads read this snapshot without taking the asyncio room lock.
    model = room.model
    if model.state != "running":
        return None
    return (model.model_version, model.run_id, model.since_unix_ms,
            model.handle, id(room.model_link))


def _close_aligner(aligner):
    """Cancel jobs and reclaim episode data, including a racing history append."""
    close = getattr(aligner, "close", None)
    if close is not None:
        close()
    else:
        with aligner.cond:
            for job in aligner.jobs:
                job.cancel.set()
            aligner.cond.notify_all()
        aligner.wait_idle()
    with aligner.cond:
        aligner.buffers.clear()
        aligner.history_buffer.clear()
        aligner._history_frames.clear()
        aligner.emitted.clear()
        aligner.session_meta.clear()
        aligner.controls.clear()


@dataclass(eq=False)
class _Context:
    room: object
    lock: threading.RLock = field(default_factory=threading.RLock)
    aligner: object = None
    bridge: object = None
    generation: object = None
    seq: int = 0
    active: bool = True
    latest: object = None
    scheduled: bool = False


@dataclass(eq=False)
class _Subscription:
    websocket: object
    room: object
    generation: object
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=1))


def _put_latest(queue, value):
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(value)


async def serve_rooms(cfg, options, stop, logger=None,
                      health_log_path="dagger-health.log",
                      sync_log_path="dagger-sync.jsonl", ready=None, scheduler=None):
    """Serve room-local alignment to authenticated subscriptions for running models."""
    from .service import pack_frame_pair, pack_stored_frame, packet_frame_meta

    verify_bind_host(options.out_host, allow_non_loopback=cfg.allow_non_loopback)
    if logger is None:
        logger = SafeLogger(None, cfg.token, cfg.path_secret, cfg.websocket_path)
    loop = asyncio.get_running_loop()
    contexts = {}
    contexts_lock = threading.RLock()
    aligners, bridges = {}, {}
    subscriptions = set()  # event-loop-owned
    closing = False

    def current(room, generation):
        return (not closing and relay.rooms is not None
                and relay.rooms.rooms.get(room.kit_id) is room
                and generation is not None and _generation(room) == generation)

    def deliver(ctx):
        # One scheduled drain per context, not one task/callback per frame.
        with contexts_lock:
            item, ctx.latest = ctx.latest, None
            ctx.scheduled = False
            active = ctx.active and contexts.get(ctx.room.kit_id) is ctx
        if not active or item is None:
            return
        generation, packet = item
        if not current(ctx.room, generation):
            return
        for sub in tuple(subscriptions):
            if sub.room is ctx.room and sub.generation == generation:
                _put_latest(sub.queue, packet)

    def publish(ctx, aligner, generation, packet):
        if not current(ctx.room, generation):
            return
        episode, stamp = packet_frame_meta(packet)
        history = aligner.history_frame_before(episode, stamp)
        if history is not None:
            packet = pack_frame_pair(packet, pack_stored_frame(*history))
        with contexts_lock:
            if (closing or not ctx.active or ctx.aligner is not aligner
                    or contexts.get(ctx.room.kit_id) is not ctx
                    or not current(ctx.room, generation)):
                return
            ctx.latest = (generation, packet)
            if not ctx.scheduled:
                ctx.scheduled = True
                loop.call_soon_threadsafe(deliver, ctx)

    def context(room):
        # Release contexts_lock before decoding, joining workers or taking ctx.lock.
        stale = None
        with contexts_lock:
            if closing or relay.rooms.rooms.get(room.kit_id) is not room:
                return None
            ctx = contexts.get(room.kit_id)
            if ctx is not None and ctx.room is not room:
                stale = ctx
                stale.active = False
                stale.latest = None
                aligners.pop(room.kit_id, None)
                bridges.pop(room.kit_id, None)
                ctx = None
            if ctx is None:
                ctx = _Context(room)
                contexts[room.kit_id] = ctx
        if stale is not None:
            with stale.lock:
                if stale.aligner is not None:
                    _close_aligner(stale.aligner)
        return ctx

    def refresh(ctx, generation):
        # Hold ctx.lock and reset alignment state across model generations.
        if ctx.aligner is not None and ctx.generation == generation:
            return
        started = None
        if ctx.aligner is not None:
            started = ctx.aligner._status_window_started
            _close_aligner(ctx.aligner)
        aligner = TimeAligner(
            buffer_ms=options.buffer_ms, tolerance_ms=options.align_tol_ms,
            history_ms=options.history_ms, history_lag_ms=options.history_lag_ms,
            match_window_ms=options.match_window_ms,
        )
        if started is not None:
            aligner._status_window_started = started
        aligner.note_control({"type": "room", "kit_id": ctx.room.kit_id})
        bridge = UmiIngest(aligner, allow_wallclock=options.allow_wallclock)
        ctx.aligner, ctx.bridge, ctx.generation = aligner, bridge, generation
        aligner.on_frame = lambda packet: publish(ctx, aligner, generation, packet)
        with contexts_lock:
            ctx.latest = None
            if ctx.active:
                aligners[ctx.room.kit_id] = aligner
                bridges[ctx.room.kit_id] = bridge

    def feed(room, payload):
        # Snapshot before locking; queued frames must not enter a new generation.
        generation = _generation(room)
        ctx = context(room)
        if ctx is None:
            return
        with ctx.lock:
            if not ctx.active:
                return
            if not current(room, generation):
                if _generation(room) is None:
                    refresh(ctx, None)
                return
            refresh(ctx, generation)
            if not current(room, generation):
                return
            try:
                # Text cannot override the authoritative registration room.
                if isinstance(payload, str):
                    value = json.loads(payload)
                    if isinstance(value, dict):
                        value["kit_id"] = room.kit_id
                        payload = json.dumps(value)
                ctx.bridge.feed(payload)
            except Exception as exc:
                logger.warn("room alignment input discarded", kit_id=room.kit_id,
                            error_type=type(exc).__name__)

    def reset(room, camera):
        generation = _generation(room)
        ctx = context(room)
        if ctx is None:
            return
        with ctx.lock:
            if not ctx.active or _generation(room) != generation:
                return
            refresh(ctx, generation)
            ctx.bridge._decoders.pop(camera, None)
            ctx.bridge._logged_shape.discard(camera)

    def destroy(room):
        with contexts_lock:
            ctx = contexts.get(room.kit_id)
            if ctx is None or ctx.room is not room:
                return
            ctx.active = False
            contexts.pop(room.kit_id, None)
            aligners.pop(room.kit_id, None)
            bridges.pop(room.kit_id, None)
            ctx.latest = None
        with ctx.lock:
            if ctx.aligner is not None:
                _close_aligner(ctx.aligner)

    relay = RelayServer(
        cfg, logger, scheduler=scheduler, on_room_frame=feed, on_room_text=feed,
        on_room_camera_reset=reset, on_room_destroy=destroy,
        health_log_path=health_log_path, sync_log_path=sync_log_path,
    )
    if relay.rooms is None:
        raise ValueError("serve_rooms requires phase2_enabled=True")

    def authenticate(connection, request):
        tokens = request.headers.get_all("X-Dagger-Token")
        if (len(tokens) != 1 or not cfg.token
                or not hmac.compare_digest(tokens[0].encode(), cfg.token.encode())):
            return connection.respond(HTTPStatus.UNAUTHORIZED, "Unauthorized\n")

    async def writer(sub):
        while True:
            packet = await sub.queue.get()
            if not current(sub.room, sub.generation):
                await sub.websocket.close(code=1008, reason="model identity expired")
                return
            try:
                await asyncio.wait_for(sub.websocket.send(packet), WRITE_TIMEOUT_S)
            except asyncio.TimeoutError:
                await sub.websocket.close(code=1008, reason="slow subscriber")
                return

    async def subscribe(websocket):
        sub = None
        write_task = closed_task = None
        try:
            error = "bad_request"
            room = None
            try:
                raw = await asyncio.wait_for(websocket.recv(), REGISTER_TIMEOUT_S)
                reg = json.loads(raw) if isinstance(raw, str) else None
                if (isinstance(reg, dict) and reg.get("type") == "register"
                        and reg.get("role") == "model" and reg.get("conn") == "model"):
                    key = normalize_kit_id(reg.get("kit_id"), cfg.banned_kit_ids)
                    room = relay.rooms.rooms.get(key)
                    if room is None:
                        error = "room_not_found"
                    else:
                        generation = _generation(room)
                        identity = (reg.get("model_version"), reg.get("run_id"))
                        if (generation is None or not all(isinstance(v, str) and v for v in identity)
                                or identity != generation[:2]):
                            error = "model_identity_mismatch"
                        else:
                            error = ""
            except (ValueError, RoomError, asyncio.TimeoutError) as exc:
                error = exc.code if isinstance(exc, RoomError) else "bad_request"
            ack = {"type": "register_ack", "accepted": not error, "error": error}
            if room is not None:
                ack.update(kit_id=room.kit_id, room_created=False,
                           room_members=room.members_snapshot(), model=room.model_snapshot())
            # Writer/subscription isn't installed until ACK has completed.
            await asyncio.wait_for(websocket.send(json.dumps(ack)), WRITE_TIMEOUT_S)
            if error:
                await websocket.close(code=1008, reason=error)
                return
            if not current(room, generation):
                await websocket.close(code=1008, reason="model identity expired")
                return
            sub = _Subscription(websocket, room, generation)
            subscriptions.add(sub)
            write_task = asyncio.create_task(writer(sub))
            closed_task = asyncio.create_task(websocket.wait_closed())
            await asyncio.wait((write_task, closed_task), return_when=asyncio.FIRST_COMPLETED)
        except ConnectionClosed:
            pass
        finally:
            if sub is not None:
                subscriptions.discard(sub)
            tasks = [t for t in (write_task, closed_task) if t is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def measure(room):
        ctx = context(room)
        if ctx is None:
            return None
        with ctx.lock:
            if not ctx.active:
                return None
            refresh(ctx, _generation(room))
            status = ctx.aligner.take_alignment_status()
            ctx.seq += 1
            return {"type": "alignment_status", "kit_id": room.kit_id,
                    "seq": ctx.seq, **status}

    async def report_status():
        deadline = loop.time() + ALIGNMENT_STATUS_INTERVAL_S
        while True:
            await asyncio.sleep(max(0, deadline - loop.time()))
            rooms = list(relay.rooms.rooms.values())
            results = await asyncio.gather(*(asyncio.to_thread(measure, room) for room in rooms))
            for room, payload in zip(rooms, results):
                if payload is not None:
                    relay.submit_room_alignment_status(room, payload)
            # Expire stale subscriptions even when no frames arrive.
            for sub in tuple(subscriptions):
                if not current(sub.room, sub.generation):
                    _put_latest(sub.queue, None)
            deadline += ALIGNMENT_STATUS_INTERVAL_S
            if deadline <= loop.time():
                deadline = loop.time() + ALIGNMENT_STATUS_INTERVAL_S

    out_server = None
    relay_task = status_task = stop_task = None
    failure = None
    try:
        out_server = await serve(
            subscribe, options.out_host, options.out_port, process_request=authenticate,
            max_size=16 * 1024 * 1024, compression=None, ping_interval=None,
            ping_timeout=None, close_timeout=1, open_timeout=REGISTER_TIMEOUT_S,
        )
        configure_source = getattr(relay.rooms.scheduler, "set_aligned_url", None)
        if configure_source is not None:
            address = out_server.sockets[0].getsockname()
            configure_source("ws://" + dial_address(address[0], address[1]))
        relay_task = asyncio.create_task(relay.serve(stop))
        while (relay.bound_port() == 0 or not relay.rooms._started) and not relay_task.done():
            await asyncio.sleep(.01)
        if relay_task.done():
            relay_task.result()
            raise RuntimeError("relay exited before becoming ready")
        status_task = asyncio.create_task(report_status())
        logger.info("starting room server", addr=cfg.addr,
                    aligned_port=out_server.sockets[0].getsockname()[1],
                    phase2_enabled=True, room_idle_kill_sec=cfg.room_idle_kill_sec,
                    model_max_starting=cfg.model_max_starting,
                    model_max_running=cfg.model_max_running,
                    model_start_timeout_sec=cfg.model_start_timeout_sec)
        if not cfg.model_command and scheduler is None:
            logger.warn("model scheduling requires DAGGER_MODEL_COMMAND")
        if ready is not None and not ready.done():
            ready.set_result({"relay": relay, "relay_port": relay.bound_port(),
                              "out_port": out_server.sockets[0].getsockname()[1],
                              "aligners": aligners, "bridges": bridges})
        stop_task = asyncio.create_task(stop.wait())
        done, _ = await asyncio.wait((relay_task, status_task, stop_task),
                                     return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    except BaseException as exc:
        failure = exc
        raise
    finally:
        closing = True
        stop.set()
        for task in (status_task, stop_task):
            if task is not None:
                task.cancel()
        if out_server is not None:
            out_server.close()
        tasks = [t for t in (relay_task, status_task, stop_task) if t is not None]
        await asyncio.gather(*tasks, return_exceptions=True)
        if out_server is not None:
            await out_server.wait_closed()
        # Clean up resources acquired before relay startup completed.
        for server in relay._servers:
            server.close()
        await asyncio.gather(*(s.wait_closed() for s in relay._servers))
        await relay.rooms.close()
        relay.health.stop()
        await asyncio.to_thread(relay._callback_pool.shutdown, wait=True, cancel_futures=True)
        with contexts_lock:
            remaining = [ctx.room for ctx in contexts.values()]
        await asyncio.gather(*(asyncio.to_thread(destroy, room) for room in remaining))
        if ready is not None and not ready.done() and failure is not None:
            if isinstance(failure, asyncio.CancelledError):
                ready.cancel()
            else:
                ready.set_exception(failure)
