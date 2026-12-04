"""Six connection slots. A new connection replaces the previous one in its slot."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

SLOT_PICO_DATA = "picoData"
SLOT_PICO_CTRL = "picoCtrl"
SLOT_UMI_LEFT = "umiLeft"
SLOT_UMI_RIGHT = "umiRight"
SLOT_MODEL = "model"
SLOT_MODEL_PREDICTION = "modelPrediction"
WRITE_TIMEOUT_S = 5.0

UPLINK_SLOTS = frozenset({SLOT_PICO_DATA, SLOT_UMI_LEFT, SLOT_UMI_RIGHT})

CAMERA_OF_SLOT = {
    SLOT_PICO_DATA: "head",
    SLOT_UMI_LEFT: "left",
    SLOT_UMI_RIGHT: "right",
}


class ConnectionReplaced(Exception):
    pass


def slot_for_register(role: str, conn: str) -> str:
    if role == "pico-record":
        if conn == "data":
            return SLOT_PICO_DATA
        if conn == "ctrl":
            return SLOT_PICO_CTRL
        raise ValueError("invalid pico conn")
    if role == "umi-left":
        if conn not in ("", "data"):
            raise ValueError("invalid umi-left conn")
        return SLOT_UMI_LEFT
    if role == "umi-right":
        if conn not in ("", "data"):
            raise ValueError("invalid umi-right conn")
        return SLOT_UMI_RIGHT
    if role == "model":
        if conn not in ("", "model"):
            raise ValueError("invalid model conn")
        return SLOT_MODEL
    if role == "model_prediction":
        if conn:
            raise ValueError("invalid model_prediction conn")
        return SLOT_MODEL_PREDICTION
    raise ValueError("unknown role")


class ClientConn:
    def __init__(self, conn_id: str, slot: str, role: str, conn: str, device_id: str, session_id: str, ws: Any) -> None:
        self.id = conn_id
        self.slot = slot
        self.role = role
        self.conn = conn
        self.device_id = device_id
        self.session_id = session_id
        self.ws = ws
        self.link: Any = None
        self.write_lock = asyncio.Lock()
        self.replaced = False
        self._closed = False
        self.registration_complete = False
        self.kit_id = ""
        self.room: Any = None
        self.model_version = ""
        self.run_id = ""
        self.replaced_client: Optional[ClientConn] = None

    async def write_json(self, payload: dict) -> None:
        import json

        text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
        await self._write(text)

    async def write_binary(self, payload: bytes) -> None:
        await self._write(payload)

    async def write_text(self, payload: bytes) -> None:
        await self._write(payload.decode("utf-8"))

    async def _write(self, payload: str | bytes) -> None:
        async def send() -> None:
            async with self.write_lock:
                if self.replaced:
                    raise ConnectionReplaced("connection replaced")
                if self._closed:
                    raise ConnectionError("connection closed")
                await self.ws.send(payload)

        try:
            # The deadline includes lock wait; a cancelled send closes the connection.
            await asyncio.wait_for(send(), WRITE_TIMEOUT_S)
        except asyncio.TimeoutError:
            await self.close_with_reason("write_timeout")
            raise
        except asyncio.CancelledError:
            await self.close_with_reason("write_cancelled")
            raise
        except ConnectionReplaced:
            raise
        except Exception:
            await self.close_with_reason("write_failed")
            raise

    async def close_with_reason(self, reason: str) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self.ws.close(code=1000, reason=reason)
        except Exception:
            pass


class Session:
    def __init__(self) -> None:
        self._mu = asyncio.Lock()
        # Device and session IDs are metadata, not routing keys.
        self._slots: dict[str, Optional[ClientConn]] = {
            SLOT_PICO_DATA: None,
            SLOT_PICO_CTRL: None,
            SLOT_UMI_LEFT: None,
            SLOT_UMI_RIGHT: None,
            SLOT_MODEL: None,
            SLOT_MODEL_PREDICTION: None,
        }

    async def register(self, client: ClientConn) -> Optional[ClientConn]:
        async with self._mu:
            replaced = self._slots.get(client.slot)
            if replaced is not None:
                replaced.replaced = True
            self._slots[client.slot] = client
            return replaced

    async def clear(self, client: ClientConn) -> bool:
        async with self._mu:
            if self._slots.get(client.slot) is not client:
                return False
            self._slots[client.slot] = None
            return True

    async def get(self, slot: str) -> Optional[ClientConn]:
        async with self._mu:
            return self._slots.get(slot)
