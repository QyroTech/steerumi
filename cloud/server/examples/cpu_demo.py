"""Run with `python -m server.examples.cpu_demo`. No hardware, GPU, or model weights."""
from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import io
import json
from pathlib import Path
import secrets
import struct
import tempfile

import cv2
import numpy as np
from websockets.asyncio.client import connect

from server.src.batch_align import build_umi_batch
from server.src.config import Config
from server.src.logx import SafeLogger
from server.src.protocol import MAGIC
from server.src.service import AlignOptions, serve_forever


class DemoScheduler:
    """Signal the demo's in-process model client, not an external worker."""

    def __init__(self):
        self.requested = asyncio.Event()
        self.entry = None

    async def start(self, room_key, model_version, run_id):
        self.entry = dict(handle="cpu-demo", room_key=room_key,
                          model_version=model_version, run_id=run_id)
        self.requested.set()
        return self.entry["handle"]

    async def list(self):
        return [self.entry] if self.entry else []

    async def kill(self, handle):
        if self.entry and self.entry["handle"] == handle:
            self.entry = None


async def receive_json(ws, kind):
    while True:
        packet = await ws.recv()
        if isinstance(packet, str):
            message = json.loads(packet)
            if message.get("type") == kind:
                return message


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


async def exchange(info, cfg, scheduler):
    relay = f"ws://127.0.0.1:{info['relay_port']}{cfg.websocket_path}"
    output = f"ws://127.0.0.1:{info['out_port']}"
    kit = "demo-kit"
    identity = {"kit_id": kit, "model_version": "fixed-cpu", "run_id": "demo-run"}
    async with AsyncExitStack() as stack:
        async def register(url, role, conn, **fields):
            ws = await stack.enter_async_context(connect(url, additional_headers={"X-Dagger-Token": cfg.token},
                                                         ping_interval=None, close_timeout=1))
            await ws.send(json.dumps(dict(type="register", role=role, conn=conn, proto_ver=1,
                                          slot_table_ver=1, device_id=f"demo-{role}-{conn}", **fields)))
            ack = await receive_json(ws, "register_ack")
            check(ack.get("accepted"), f"{role} registration failed: {ack.get('error')}")
            return ws

        ctrl = await register(relay + "/ctrl", "pico-record", "ctrl", kit_id=kit)
        await ctrl.send(json.dumps(dict(type="dagger_model_apply", msg_id="demo-start", **identity)))
        await scheduler.requested.wait()
        await register(relay, "model", "model", **identity)
        ack = await receive_json(ctrl, "dagger_model_apply_ack")
        check(ack.get("accepted") and ack["state"] == "running", f"model did not start: {ack.get('error')}")
        aligned = await register(output, "model", "model", **identity)
        prediction = await register(relay, "model_prediction", "", **identity)

        ok, png = cv2.imencode(".png", np.full((2, 2, 3), 37, dtype=np.uint8))
        check(ok, "could not encode synthetic image")
        for role, code, time_ms in (("umi-left", 2, 1004), ("umi-right", 3, 1006), ("pico-record", 1, 1000)):
            device = await register(relay, role, "data", kit_id=kit)
            batch = build_umi_batch(code, 1, 2000, [png.tobytes(), b"", b"", b"", b""],
                                    frame_ts_ns=time_ms * 1_000_000, episode_id_hash=1)
            await device.send(MAGIC + batch[4:])

        frame = await aligned.recv()
        check(isinstance(frame, bytes), "expected a binary aligned frame")
        size, = struct.unpack_from("<I", frame)
        meta = json.loads(frame[4:4 + size])
        check(meta["kit_id"] == kit and meta["t_unix_ms"] == 1000, "unexpected aligned frame")
        marker = {"type": "model_prediction", "source": "cpu-demo", "label": "synthetic-alignment-ok"}
        await prediction.send(json.dumps(marker))
        check(await receive_json(ctrl, "model_prediction") == marker, "unexpected prediction payload")
        print(f"CPU demo OK: received an aligned triplet for {kit} and the synthetic prediction on ctrl.")


async def demo():
    cfg = Config("127.0.0.1:0", secrets.token_urlsafe(24), secrets.token_urlsafe(32),
                 echo_interval_ms=0, model_start_timeout_sec=5)
    stop = asyncio.Event()
    ready = asyncio.get_running_loop().create_future()
    scheduler = DemoScheduler()
    with tempfile.TemporaryDirectory(prefix="steerumi-demo-") as directory:
        root = Path(directory)
        service = asyncio.create_task(serve_forever(
            cfg, AlignOptions(out_port=0, match_window_ms=250), stop,
            logger=SafeLogger(io.StringIO(), cfg.token, cfg.path_secret, cfg.websocket_path),
            health_log_path=str(root / "health.log"), sync_log_path=str(root / "sync.jsonl"),
            ready=ready, scheduler=scheduler,
        ))
        try:
            info = await asyncio.wait_for(ready, 5)
            await asyncio.wait_for(exchange(info, cfg, scheduler), 10)
        finally:
            stop.set()
            await asyncio.wait_for(service, 5)


if __name__ == "__main__":
    asyncio.run(demo())
