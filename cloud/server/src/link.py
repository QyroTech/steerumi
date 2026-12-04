"""Queue outgoing model messages and discard pending data when the connection changes."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import Optional

from .session import ClientConn

MAX_CONTROL_QUEUE = 8


class ModelLink:
    def __init__(self, client: ClientConn, capacity: int, hold: Optional[asyncio.Event] = None) -> None:
        if capacity <= 0:
            capacity = 90
        self.client = client
        self.cap = capacity
        self.hold = hold
        self.cond = asyncio.Condition()
        self.q: deque[bytes] = deque()
        self.ctrl: deque[bytes] = deque()
        self.closed = False
        self.dropped = 0
        self.ctrl_dropped = 0
        self.done = asyncio.Event()
        self._close_lock = asyncio.Lock()
        self._did_close = False
        self.run_task: Optional[asyncio.Task] = None

    async def enqueue(self, frame: bytes) -> tuple[bool, bool]:
        async with self.cond:
            if self.closed:
                return False, False
            dropped_oldest = False
            if len(self.q) >= self.cap:
                self.q.popleft()
                self.dropped += 1
                dropped_oldest = True
            self.q.append(bytes(frame))
            self.cond.notify()
            return True, dropped_oldest

    async def enqueue_text(self, payload: bytes) -> bool:
        async with self.cond:
            if self.closed:
                return False
            if len(self.ctrl) >= MAX_CONTROL_QUEUE:
                self.ctrl.popleft()
                self.ctrl_dropped += 1
            self.ctrl.append(bytes(payload))
            self.cond.notify()
            return True

    async def pop(self) -> tuple[Optional[bytes], bool, bool]:
        async with self.cond:
            while not self.q and not self.ctrl and not self.closed:
                await self.cond.wait()
            if self.ctrl:
                return self.ctrl.popleft(), True, True
            if not self.q:
                return None, False, False
            return self.q.popleft(), False, True

    async def stats(self) -> tuple[int, int]:
        async with self.cond:
            return len(self.q), self.dropped

    async def close(self) -> None:
        async with self._close_lock:
            if self._did_close:
                return
            self._did_close = True
            async with self.cond:
                self.closed = True
                self.q.clear()
                self.ctrl.clear()
                self.cond.notify_all()
            self.done.set()
            try:
                await self.client.ws.close()
            except Exception:
                pass

    async def run(self) -> None:
        try:
            if self.hold is not None:
                hold_task = asyncio.create_task(self.hold.wait())
                done_task = asyncio.create_task(self.done.wait())
                finished, pending = await asyncio.wait(
                    {hold_task, done_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                if done_task in finished or self.closed:
                    return
            while True:
                payload, is_text, ok = await self.pop()
                if not ok or payload is None:
                    return
                try:
                    if is_text:
                        await self.client.write_text(payload)
                    else:
                        await self.client.write_binary(payload)
                except Exception:
                    return
        finally:
            if not self._did_close:
                asyncio.create_task(self.close())
