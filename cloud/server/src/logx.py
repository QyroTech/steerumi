"""Redact the token and path secret from logs, including handshake errors."""

from __future__ import annotations

import json
import sys
import threading
from datetime import datetime
from typing import Any, TextIO

REDACTED = "[REDACTED]"


class SafeLogger:
    def __init__(self, stream: TextIO | None = None, *secrets: str) -> None:
        self.stream = stream if stream is not None else sys.stdout
        self.secrets = [item for item in secrets if isinstance(item, str) and item]
        self._lock = threading.Lock()

    def info(self, msg: str, **fields: Any) -> None:
        self._log("INFO", msg, fields)

    def warn(self, msg: str, **fields: Any) -> None:
        self._log("WARN", msg, fields)

    def _log(self, level: str, msg: str, fields: dict[str, Any]) -> None:
        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        parts = [
            f"time={stamp}",
            f"level={level}",
            f"msg={self._format(self._sanitize(msg))}",
        ]
        for key, value in fields.items():
            parts.append(f"{key}={self._format(self._sanitize_value(value))}")
        line = " ".join(parts)
        with self._lock:
            self.stream.write(line + "\n")
            self.stream.flush()

    def _sanitize_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._sanitize(value)
        return value

    def _sanitize(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, REDACTED)
        return text

    @staticmethod
    def _format(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return "<nil>"
        if isinstance(value, (int, float)):
            return str(value)
        text = value if isinstance(value, str) else str(value)
        if text == "" or any(ch.isspace() or ch in '="' for ch in text):
            return json.dumps(text, ensure_ascii=False)
        return text
