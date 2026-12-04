"""Listener, authentication, and recording settings for the device relay."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path


DEFAULT_ADDR = "127.0.0.1:8080"
DEFAULT_QUEUE_CAPACITY = 90
DEFAULT_MAX_FRAME_BYTES = 256 * 1024
# The heartbeat interval must be shorter than the PICO control client's idle timeout.
DEFAULT_ECHO_INTERVAL_MS = 2000
DEFAULT_KEEPALIVE_SEC = 5


@dataclass
class Config:
    addr: str
    path_secret: str
    token: str
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES
    record_dir: str = "recordings"
    record_disabled: bool = True
    echo_interval_ms: int = DEFAULT_ECHO_INTERVAL_MS
    keepalive_sec: int = DEFAULT_KEEPALIVE_SEC
    # A missing kit_id does not trigger fallback to single-session mode.
    phase2_enabled: bool = True
    room_idle_kill_sec: float = 300.0
    model_start_timeout_sec: float = 120.0
    model_kill_timeout_sec: float = 5.0
    model_max_starting: int = 1
    model_max_running: int = 1
    scheduler_retry_attempts: int = 3
    scheduler_retry_base_sec: float = 0.25
    apply_cache_ttl_sec: float = 600.0
    model_command: tuple[str, ...] = ()
    model_root: str = ""
    scheduler_state_dir: str = "model-state"
    banned_kit_ids: tuple[str, ...] = ()
    allow_non_loopback: bool = False

    def validate(self) -> None:
        if not self.addr.strip():
            raise ValueError("listen address is required")
        verify_bind_host(parse_listen(self.addr)[0], allow_non_loopback=self.allow_non_loopback)
        if not self.path_secret.strip():
            raise ValueError("DAGGER_PATH_SECRET is required; run --init-config")
        if (self.path_secret in {".", "..", "replace-with-private-path"}
                or not re.fullmatch(r"[A-Za-z0-9._~-]+", self.path_secret)):
            raise ValueError("DAGGER_PATH_SECRET must be a URL-safe segment, not a placeholder")
        if not self.token.strip():
            raise ValueError("DAGGER_TOKEN is required; run --init-config")
        if self.token == "replace-with-private-token" or not re.fullmatch(r"[!-~]+", self.token):
            raise ValueError("DAGGER_TOKEN must be printable ASCII without spaces, not a placeholder")
        if self.queue_capacity <= 0:
            raise ValueError("queue capacity must be positive")
        if self.max_frame_bytes <= 0:
            raise ValueError("max frame bytes must be positive")
        if self.echo_interval_ms < 0:
            raise ValueError("echo interval must be nonnegative")
        if self.keepalive_sec <= 0:
            raise ValueError("keepalive_sec must be positive")
        for name in ("room_idle_kill_sec", "model_start_timeout_sec", "model_kill_timeout_sec",
                     "scheduler_retry_base_sec", "apply_cache_ttl_sec"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("model_max_starting", "model_max_running", "scheduler_retry_attempts"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.model_command, (tuple, list)) or any(
            not isinstance(arg, str) or not arg or "\x00" in arg for arg in self.model_command
        ):
            raise ValueError("model_command must be an argv array")
        if self.phase2_enabled and self.model_command and not Path(self.model_root).is_absolute():
            raise ValueError("an absolute DAGGER_MODEL_ROOT is required when scheduling local models")
        if not self.scheduler_state_dir.strip():
            raise ValueError("scheduler_state_dir is required")

    @property
    def websocket_path(self) -> str:
        return "/dagger/" + self.path_secret

    @property
    def ctrl_websocket_path(self) -> str:
        return self.websocket_path + "/ctrl"

    @property
    def recording_enabled(self) -> bool:
        return not self.record_disabled and bool(self.record_dir.strip())


def load_env_file(path: str, *, required: bool = False) -> None:
    """Load literal DAGGER_* assignments without evaluating shell syntax."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        if not required:
            return
        raise ValueError(f"env file not found: {path}") from None
    except (OSError, UnicodeError):
        raise ValueError(f"cannot read env file: {path}") from None
    values = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"DAGGER_[A-Z0-9_]+", key) or "\0" in value:
            raise ValueError(f"invalid env assignment at line {number}; expected DAGGER_NAME=value")
        if value.startswith(("'", '"')):
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"unclosed quote in env file at line {number}")
            value = value[1:-1]
        values[key] = value
    for key, value in values.items():
        os.environ.setdefault(key, value)


def write_initial_env(path: str) -> None:
    """Create a local configuration without overwriting even an empty file."""
    body = (f"DAGGER_ADDR={DEFAULT_ADDR}\n"
            f"DAGGER_PATH_SECRET={secrets.token_urlsafe(24)}\n"
            f"DAGGER_TOKEN={secrets.token_urlsafe(32)}\n"
            "DAGGER_RECORD_ENABLED=0\n")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        file.write(body)


def load_from_env() -> Config:
    cfg = Config(
        addr=_value_or_default(os.environ.get("DAGGER_ADDR", ""), DEFAULT_ADDR),
        path_secret=os.environ.get("DAGGER_PATH_SECRET", ""),
        token=os.environ.get("DAGGER_TOKEN", ""),
        queue_capacity=DEFAULT_QUEUE_CAPACITY,
        max_frame_bytes=DEFAULT_MAX_FRAME_BYTES,
        record_dir=_value_or_default(os.environ.get("DAGGER_RECORD_DIR", ""), "recordings"),
    )
    raw_enabled = os.environ.get("DAGGER_RECORD_ENABLED", "")
    if raw_enabled.strip():
        cfg.record_disabled = not _parse_bool(raw_enabled, "DAGGER_RECORD_ENABLED")
    if "DAGGER_ALLOW_NON_LOOPBACK" in os.environ:
        cfg.allow_non_loopback = _parse_bool(os.environ["DAGGER_ALLOW_NON_LOOPBACK"], "DAGGER_ALLOW_NON_LOOPBACK")
    raw_queue = os.environ.get("DAGGER_QUEUE_CAPACITY", "")
    if raw_queue:
        try:
            cfg.queue_capacity = int(raw_queue)
        except ValueError as exc:
            raise ValueError("invalid DAGGER_QUEUE_CAPACITY") from exc
        if cfg.queue_capacity <= 0:
            raise ValueError("invalid DAGGER_QUEUE_CAPACITY")
    raw_max = os.environ.get("DAGGER_MAX_FRAME_BYTES", "")
    if raw_max:
        try:
            cfg.max_frame_bytes = int(raw_max)
        except ValueError as exc:
            raise ValueError("invalid DAGGER_MAX_FRAME_BYTES") from exc
        if cfg.max_frame_bytes <= 0:
            raise ValueError("invalid DAGGER_MAX_FRAME_BYTES")
    raw_echo = os.environ.get("DAGGER_ECHO_INTERVAL_MS", "")
    if raw_echo:
        try:
            cfg.echo_interval_ms = int(raw_echo)
        except ValueError as exc:
            raise ValueError("invalid DAGGER_ECHO_INTERVAL_MS") from exc
        if cfg.echo_interval_ms < 0:
            raise ValueError("invalid DAGGER_ECHO_INTERVAL_MS")
    raw_keepalive = os.environ.get("DAGGER_KEEPALIVE_SEC", "")
    if raw_keepalive:
        try:
            cfg.keepalive_sec = int(raw_keepalive)
        except ValueError as exc:
            raise ValueError("invalid DAGGER_KEEPALIVE_SEC") from exc
        if cfg.keepalive_sec <= 0:
            raise ValueError("invalid DAGGER_KEEPALIVE_SEC")
    if "DAGGER_PHASE2_ENABLED" in os.environ:
        cfg.phase2_enabled = _parse_bool(os.environ["DAGGER_PHASE2_ENABLED"], "DAGGER_PHASE2_ENABLED")
    for field, env, convert in (
        ("room_idle_kill_sec", "DAGGER_ROOM_IDLE_KILL_SEC", float),
        ("model_start_timeout_sec", "DAGGER_MODEL_START_TIMEOUT_SEC", float),
        ("model_kill_timeout_sec", "DAGGER_MODEL_KILL_TIMEOUT_SEC", float),
        ("model_max_starting", "DAGGER_MODEL_MAX_STARTING", int),
        ("model_max_running", "DAGGER_MODEL_MAX_RUNNING", int),
        ("scheduler_retry_attempts", "DAGGER_SCHEDULER_RETRY_ATTEMPTS", int),
        ("scheduler_retry_base_sec", "DAGGER_SCHEDULER_RETRY_BASE_SEC", float),
        ("apply_cache_ttl_sec", "DAGGER_APPLY_CACHE_TTL_SEC", float),
    ):
        if env in os.environ:
            try:
                setattr(cfg, field, convert(os.environ[env]))
            except ValueError as exc:
                raise ValueError(f"invalid {env}") from exc
    command = os.environ.get("DAGGER_MODEL_COMMAND", "")
    if command:
        try:
            cfg.model_command = json.loads(command)
        except json.JSONDecodeError as exc:
            raise ValueError("DAGGER_MODEL_COMMAND must be a JSON argv array") from exc
    cfg.model_root = os.environ.get("DAGGER_MODEL_ROOT", "")
    cfg.scheduler_state_dir = os.environ.get("DAGGER_SCHEDULER_STATE_DIR", "model-state")
    extra_banned = os.environ.get("DAGGER_BANNED_KIT_IDS", "")
    cfg.banned_kit_ids += tuple(value.strip() for value in extra_banned.split(",") if value.strip())
    cfg.validate()
    return cfg


def parse_listen(addr: str) -> tuple[str, int]:
    """Split ':80' or '0.0.0.0:80' into the host and port expected by websockets."""
    host, sep, port_text = addr.rpartition(":")
    if not sep:
        raise ValueError(f"invalid listen address {addr!r}")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError(f"invalid listen address {addr!r}") from exc
    if port < 0 or port > 65535:
        raise ValueError(f"invalid listen address {addr!r}")
    if host in ("", "*"):
        host = "0.0.0.0"
    elif host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host, port


def verify_bind_host(host: str, *, allow_non_loopback: bool) -> None:
    if not host:
        raise ValueError("listen host must not be empty")
    if allow_non_loopback or host.lower() == "localhost":
        return
    try:
        if ipaddress.ip_address(host).is_loopback:
            return
    except ValueError:
        pass
    raise ValueError("non-loopback listeners require DAGGER_ALLOW_NON_LOOPBACK=1 (trusted networks only)")


def dial_address(host: str, port: int) -> str:
    """Address for internal workers, including listeners bound to wildcards."""
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _parse_bool(value: str, key: str) -> bool:
    switch = value.strip().lower()
    if switch in ("1", "t", "true", "y", "yes", "on"):
        return True
    if switch in ("0", "f", "false", "n", "no", "off"):
        return False
    raise ValueError(f"invalid {key}")


def _value_or_default(value: str, fallback: str) -> str:
    return value if value else fallback
