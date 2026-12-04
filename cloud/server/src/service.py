"""Start the device relay and alignment service in authenticated room mode by default."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from .batch_align import (
    DEFAULT_ALIGN_TOL_MS,
    DEFAULT_HISTORY_LAG_MS,
    DEFAULT_HISTORY_MS,
    TimeAligner,
    UmiIngest,
    self_check as aligner_self_check,
)
from .config import Config, load_env_file, load_from_env, parse_listen, verify_bind_host, write_initial_env
from .logx import SafeLogger
from .server import RelayServer

DEFAULT_ENV_FILE = str(Path(__file__).resolve().parent.parent / ".env")
PAIR_MAGIC = b"APR1"
ALIGNMENT_STATUS_INTERVAL_S = 3.0


def packet_frame_meta(packet: bytes) -> tuple[str, Optional[float]]:
    """Read episode_name and t_unix_ms from a single-frame packet's JSON."""
    if len(packet) < 4:
        return "", None
    size = struct.unpack_from("<I", packet, 0)[0]
    end = 4 + size
    if size <= 0 or end > len(packet):
        return "", None
    try:
        payload = json.loads(packet[4:end])
    except json.JSONDecodeError:
        return "", None
    if not isinstance(payload, dict):
        return "", None
    name = payload.get("episode_name")
    episode = name.strip() if isinstance(name, str) else ""
    stamp = payload.get("t_unix_ms")
    if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
        return episode, None
    return episode, float(stamp)


def pack_stored_frame(record: dict, head: bytes, left: bytes, right: bytes) -> bytes:
    """Use the port 8766 frame format: uint32 JSON length, JSON, head, left, and right."""
    raw = json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack("<I", len(raw)) + raw + head + left + right


def pack_frame_pair(current: bytes, history: bytes) -> bytes:
    """Pack APR1 followed by the current and historical frames, each in single-frame format."""
    return PAIR_MAGIC + current + history


@dataclass
class AlignOptions:
    out_host: str = "127.0.0.1"
    out_port: int = 8766
    buffer_ms: float = 100.0
    match_window_ms: Optional[float] = None
    history_ms: float = DEFAULT_HISTORY_MS
    history_lag_ms: float = DEFAULT_HISTORY_LAG_MS
    align_tol_ms: float = DEFAULT_ALIGN_TOL_MS
    allow_wallclock: bool = False


class AlignerBridge:
    """Accept device batches in-process. Reset a reconnecting stream's H264 decoder and wait for SPS."""

    def __init__(self, aligner: TimeAligner, allow_wallclock: bool) -> None:
        self.ingest = UmiIngest(aligner, allow_wallclock=allow_wallclock)

    def feed_binary(self, payload: bytes) -> None:
        try:
            self.ingest.feed(payload)
        except Exception as exc:
            print(f"Dropped malformed frame: {exc}", flush=True)

    def feed_text(self, text: str) -> None:
        try:
            self.ingest.feed(text)
        except Exception as exc:
            print(f"Dropped malformed frame: {exc}", flush=True)

    def reset_camera(self, camera: str) -> None:
        self.ingest._decoders.pop(camera, None)
        self.ingest._logged_shape.discard(camera)


async def serve_forever(
    cfg: Config,
    options: AlignOptions,
    stop: asyncio.Event,
    logger: Optional[SafeLogger] = None,
    health_log_path: str = "dagger-health.log",
    sync_log_path: str = "dagger-sync.jsonl",
    ready: Optional[asyncio.Future] = None,
    scheduler=None,
) -> None:
    if cfg.phase2_enabled:
        from .service_rooms import serve_rooms
        await serve_rooms(cfg, options, stop, logger, health_log_path, sync_log_path,
                          ready=ready, scheduler=scheduler)
        return
    # The legacy output listener is unauthenticated and must remain local.
    verify_bind_host(options.out_host, allow_non_loopback=False)
    if logger is None:
        logger = SafeLogger(sys.stdout, cfg.token, cfg.path_secret, cfg.websocket_path)
    loop = asyncio.get_running_loop()
    outgoing: asyncio.Queue = asyncio.Queue()
    subscribers: set = set()

    aligner = TimeAligner(
        buffer_ms=options.buffer_ms,
        tolerance_ms=options.align_tol_ms,
        history_ms=options.history_ms,
        history_lag_ms=options.history_lag_ms,
        match_window_ms=options.match_window_ms,
    )

    def on_frame(packet: bytes) -> None:
        episode, now_ms = packet_frame_meta(packet)
        sampled = aligner.history_frame_before(episode, now_ms)
        if sampled is None:
            outgoing_packet = packet
        else:
            record, head, left, right = sampled
            outgoing_packet = pack_frame_pair(packet, pack_stored_frame(record, head, left, right))
        loop.call_soon_threadsafe(outgoing.put_nowait, outgoing_packet)

    aligner.on_frame = on_frame
    bridge = AlignerBridge(aligner, options.allow_wallclock)
    relay = RelayServer(
        cfg,
        logger,
        on_uplink_frame=bridge.feed_binary,
        on_uplink_text=bridge.feed_text,
        on_camera_reset=bridge.reset_camera,
        health_log_path=health_log_path,
        sync_log_path=sync_log_path,
    )

    async def subscribe(websocket):
        subscribers.add(websocket)
        peer = getattr(websocket, "remote_address", None)
        print(f"Model subscribed: {peer}", flush=True)
        try:
            await websocket.wait_closed()
        finally:
            subscribers.discard(websocket)
            print(f"Model disconnected: {peer}", flush=True)

    async def broadcast(queue: asyncio.Queue, targets: set) -> None:
        while True:
            packet = await queue.get()
            dead = []
            for websocket in list(targets):
                try:
                    await websocket.send(packet)
                except ConnectionClosed:
                    dead.append(websocket)
            for websocket in dead:
                targets.discard(websocket)

    record_dir = relay.record_dir() or "disabled"
    logger.info(
        "starting one server",
        addr=cfg.addr,
        connection_routing="role_conn",
        record_dir=record_dir,
        aligned=f"ws://{options.out_host}:{options.out_port}",
        buffer_ms=options.buffer_ms,
        match_window_ms=aligner.match_window_ms,
        align_tol_ms=options.align_tol_ms,
    )
    logging.getLogger("websockets.server").setLevel(logging.ERROR)
    out_server = await serve(
        subscribe,
        options.out_host,
        options.out_port,
        max_size=16 * 1024 * 1024,
        compression=None,
        ping_interval=None,
        ping_timeout=None,
    )
    relay_task = asyncio.create_task(relay.serve(stop))
    broadcast_task = asyncio.create_task(broadcast(outgoing, subscribers))

    async def report_alignment_status() -> None:
        seq = 0
        deadline = loop.time() + ALIGNMENT_STATUS_INTERVAL_S
        while True:
            await asyncio.sleep(max(0.0, deadline - loop.time()))
            status = await asyncio.to_thread(aligner.take_alignment_status)
            seq += 1
            relay.submit_alignment_status({"type": "alignment_status", "seq": seq, **status})
            deadline += ALIGNMENT_STATUS_INTERVAL_S
            # Skip missed ticks rather than emitting synthetic windows.
            if deadline <= loop.time():
                deadline = loop.time() + ALIGNMENT_STATUS_INTERVAL_S

    status_task = asyncio.create_task(report_alignment_status())
    try:
        while relay.bound_port() == 0 and not relay_task.done():
            await asyncio.sleep(0.01)
        if relay_task.done():
            relay_task.result()
        relay_port = relay.bound_port()
        out_port = int(out_server.sockets[0].getsockname()[1]) if out_server.sockets else options.out_port
        host, _ = parse_listen(cfg.addr)
        print(
            f"Device relay ws://{host}:{relay_port}/dagger/<path-secret>, "
            f"buffer {options.buffer_ms:.0f}ms, match window {aligner.match_window_ms:.0f}ms, "
            f"alignment tolerance ±{options.align_tol_ms:.0f}ms",
            flush=True,
        )
        print(
            f"Current frames at ws://{options.out_host}:{out_port}, "
            f"second frame at a {options.history_lag_ms / 1000:.2f}s lag or the nearest available frame",
            flush=True,
        )
        if ready is not None and not ready.done():
            ready.set_result(
                {
                    "relay_port": relay_port,
                    "out_port": out_port,
                    "relay": relay,
                    "aligner": aligner,
                }
            )
        await stop.wait()
    finally:
        broadcast_task.cancel()
        status_task.cancel()
        out_server.close()
        if not stop.is_set():
            stop.set()
        await asyncio.gather(relay_task, broadcast_task, status_task, return_exceptions=True)
        await out_server.wait_closed()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SteerUmi device relay and three-stream alignment")
    parser.add_argument("--env-file", help="configuration file (default: DAGGER_ENV_FILE or the checkout's .env)")
    parser.add_argument("--out-host", default="127.0.0.1", help="Bind address for aligned output")
    parser.add_argument("--out-port", type=int, default=8766, help="Model output port for the current frame and the frame from 1.67s earlier")
    parser.add_argument("--buffer-ms", type=float, default=100.0, help="Three-stream buffer window in ms and default match window")
    parser.add_argument("--match-window-ms", type=float, default=None, help="Maximum time in ms to find left/right matches for a head frame")
    parser.add_argument(
        "--history-ms",
        type=float,
        default=DEFAULT_HISTORY_MS,
        help="Legacy option. History is retained by episode_name regardless of this window.",
    )
    parser.add_argument(
        "--history-lag-ms",
        type=float,
        default=DEFAULT_HISTORY_LAG_MS,
        help="Historical frame lag in ms. Use the nearest aligned frame.",
    )
    parser.add_argument("--align-tol-ms", type=float, default=DEFAULT_ALIGN_TOL_MS, help="Maximum left/right exposure offset from head in ms")
    parser.add_argument("--allow-wallclock-domain", action="store_true", help="Allow alignment of batches using the wall-clock fallback")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--self-check", action="store_true", help="run the alignment self-check and exit")
    action.add_argument("--init-config", action="store_true", help="create a private env file with random credentials")
    return parser


def main(argv: Optional[list] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.self_check:
        aligner_self_check()
        return
    selected = args.env_file or os.environ.get("DAGGER_ENV_FILE")
    env_file = selected or DEFAULT_ENV_FILE
    try:
        if args.init_config:
            write_initial_env(env_file)
            print(f"Created {env_file} (credentials not printed)")
            return
        load_env_file(env_file, required=bool(selected))
        cfg = load_from_env()
        verify_bind_host(args.out_host, allow_non_loopback=cfg.allow_non_loopback and cfg.phase2_enabled)
    except (OSError, ValueError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    options = AlignOptions(
        out_host=args.out_host,
        out_port=args.out_port,
        buffer_ms=args.buffer_ms,
        match_window_ms=args.match_window_ms,
        history_ms=args.history_ms,
        history_lag_ms=args.history_lag_ms,
        align_tol_ms=args.align_tol_ms,
        allow_wallclock=args.allow_wallclock_domain,
    )
    stop = asyncio.Event()

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:
                pass
        here = Path(__file__).resolve().parent.parent
        await serve_forever(
            cfg,
            options,
            stop,
            health_log_path=os.environ.get("DAGGER_HEALTH_LOG_PATH", str(here / "dagger-health.log")),
            sync_log_path=os.environ.get("DAGGER_SYNC_LOG_PATH", str(here / "dagger-sync.jsonl")),
        )

    try:
        asyncio.run(_run())
    except (OSError, ValueError) as exc:
        print(f"startup error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
