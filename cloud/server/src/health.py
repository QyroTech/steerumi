"""Log per-stream frame rates and latency and the first/latest frame offsets across streams every 5 seconds."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Optional

from . import protocol
from .logx import SafeLogger

HEALTH_INTERVAL_S = 5.0
HEALTH_WINDOW = timedelta(seconds=2)
EXPECTED_FPS = 30.0
HEALTH_TIMEOUT = timedelta(milliseconds=500)
FRAME_PERIOD_NS = 1_000_000_000 // 30
OFFLINE_AGE = timedelta(seconds=2)


@dataclass
class HealthSample:
    recv: datetime
    lag_ms: float = 0.0
    has_lag: bool = False
    seq: int = 0
    proto: int = 0
    table: int = 0


@dataclass
class StreamHealth:
    role: str
    conn: str
    samples: list[HealthSample] = field(default_factory=list)
    last: Optional[HealthSample] = None
    first_recv: Optional[datetime] = None
    online: bool = False
    seen_frame: bool = False


@dataclass
class SyncEvent:
    time: str
    kind: str
    gap_ms: float
    gap_frames: float
    first: str
    last: str
    over_one_frame: bool
    recv_ms: dict[str, int]

    def to_json(self) -> dict:
        return {
            "time": self.time,
            "kind": self.kind,
            "gap_ms": self.gap_ms,
            "gap_frames": self.gap_frames,
            "first": self.first,
            "last": self.last,
            "over_one_frame": self.over_one_frame,
            "recv_unix_ms": self.recv_ms,
        }


def health_label(role: str, conn: str) -> str:
    if role == "umi-left":
        return "left-hand"
    if role == "umi-right":
        return "right-hand"
    if role == "pico-record":
        return "head-ctrl" if conn == "ctrl" else "head"
    if role == "model":
        return "model"
    if role == "model_prediction":
        return "prediction"
    if conn:
        return f"{role}/{conn}"
    return role


class HealthMonitor:
    def __init__(
        self,
        log: Optional[SafeLogger],
        sync_log_path: str = "dagger-sync.jsonl",
        health_log_path: str = "dagger-health.log",
    ) -> None:
        self.log = log
        self.sync_log_path = sync_log_path
        self.health_log_path = health_log_path
        self._mu = threading.Lock()
        self.streams: dict[str, StreamHealth] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.start_logged = False
        self.last_start: Optional[SyncEvent] = None
        self.last_live: Optional[SyncEvent] = None
        self._file_mu = threading.Lock()

    def start(self) -> None:
        with self._mu:
            if self._thread is not None:
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="dagger-health", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._thread = None

    def _loop(self) -> None:
        self.print()
        while not self._stop.wait(HEALTH_INTERVAL_S):
            self.print()

    def mark_online(self, role: str, conn: str) -> None:
        if not role:
            return
        key = f"{role}/{conn}"
        with self._mu:
            st = self.streams.get(key)
            if st is None:
                st = StreamHealth(role=role, conn=conn)
                self.streams[key] = st
            st.online = True

    def mark_offline(self, role: str, conn: str) -> None:
        if not role:
            return
        key = f"{role}/{conn}"
        with self._mu:
            st = self.streams.get(key)
            if st is None:
                return
            st.online = False
            st.first_recv = None
            if not st.seen_frame:
                del self.streams[key]
            if (
                self._sync_stream("pico-record") is None
                and self._sync_stream("umi-left") is None
                and self._sync_stream("umi-right") is None
            ):
                self.start_logged = False
            elif (
                not self._has_first("pico-record")
                and not self._has_first("umi-left")
                and not self._has_first("umi-right")
            ):
                self.start_logged = False

    def observe(self, role: str, conn: str, frame: bytes) -> None:
        self.observe_at(role, conn, frame, datetime.now().astimezone())

    def observe_at(self, role: str, conn: str, frame: bytes, now: datetime) -> None:
        if not role:
            return
        sample = HealthSample(
            recv=now,
            seq=protocol.batch_seq(frame),
            proto=protocol.proto_ver(frame),
            table=protocol.slot_table_ver(frame),
        )
        sent, ok = protocol.sent_unix_ms(frame)
        if ok:
            sample.lag_ms = float(int(now.timestamp() * 1000) - sent)
            sample.has_lag = True
        key = f"{role}/{conn}"
        start: Optional[SyncEvent] = None
        with self._mu:
            st = self.streams.get(key)
            if st is None:
                st = StreamHealth(role=role, conn=conn)
                self.streams[key] = st
            st.online = True
            st.seen_frame = True
            if st.first_recv is None:
                st.first_recv = now
            st.last = sample
            st.samples.append(sample)
            cut = now - HEALTH_WINDOW
            st.samples = [item for item in st.samples if item.recv >= cut]
            if not self.start_logged:
                event = self._gap_event("start", now, lambda item: item.first_recv)
                if event is not None:
                    self.start_logged = True
                    self.last_start = event
                    start = event
        if start is not None:
            self.emit_sync(start)

    def print(self) -> None:
        now = datetime.now().astimezone()
        lines = self.snapshot(now)
        if not lines:
            return
        if self.log is not None:
            for line in lines[1:]:
                self.log.info("stream health", line=line.strip())
        else:
            print("\n".join(lines), flush=True)
        if not self.health_log_path:
            return
        try:
            with self._file_mu:
                with open(self.health_log_path, "a", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
        except OSError:
            return

    def snapshot(self, now: datetime) -> list[str]:
        with self._mu:
            if not self.streams:
                return [
                    f"---------- health {now.strftime('%H:%M:%S')} ----------",
                    "  devices: (none)",
                ]
            out = [f"---------- health {now.strftime('%H:%M:%S')} ----------"]
            for key in sorted(self.streams):
                st = self.streams[key]
                label = health_label(st.role, st.conn)
                if not st.seen_frame:
                    if not st.online:
                        continue
                    out.append(
                        f"  {label:<12} WAIT fps=0.00   age=--       lag=--       "
                        "lag_frames=--     seq=0 proto=0 table=0"
                    )
                    continue
                assert st.last is not None
                age = now - st.last.recv
                fps = len(st.samples) / HEALTH_WINDOW.total_seconds()
                if not st.online or age > OFFLINE_AGE:
                    status = "OFF"
                elif age > HEALTH_TIMEOUT:
                    status = "STALE"
                else:
                    status = "OK"
                age_text = f"{age.total_seconds() * 1000:.1f}ms"
                if st.last.has_lag:
                    lag_text = f"{st.last.lag_ms:.1f}ms"
                    lag_frames_text = f"{st.last.lag_ms / (1000.0 / EXPECTED_FPS):.1f}f"
                else:
                    lag_text = "--"
                    lag_frames_text = "--"
                out.append(
                    f"  {label:<12} {status}  fps={fps:<6.2f} age={age_text:<8} "
                    f"lag={lag_text:<8} lag_frames={lag_frames_text:<6} "
                    f"seq={st.last.seq} proto={st.last.proto} table={st.last.table}"
                )
            live = self._gap_event(
                "live",
                now,
                lambda st: st.last.recv if st.seen_frame and st.last is not None and (now - st.last.recv) <= OFFLINE_AGE else None,
            )
            if live is not None:
                self.last_live = live
                out.append(_format_sync_line(live, self.last_start))
                if live.over_one_frame:
                    event = live
                    threading.Thread(target=self.emit_sync, args=(event,), daemon=True).start()
            elif self.last_start is not None:
                out.append(_format_sync_line(None, self.last_start))
            return out

    def _sync_stream(self, role: str) -> Optional[StreamHealth]:
        st = self.streams.get(role + "/data")
        if st is not None:
            return st
        if role != "pico-record":
            return self.streams.get(role + "/")
        return None

    def _has_first(self, role: str) -> bool:
        st = self._sync_stream(role)
        return st is not None and st.first_recv is not None

    def _gap_event(
        self,
        kind: str,
        now: datetime,
        pick: Callable[[StreamHealth], Optional[datetime]],
    ) -> Optional[SyncEvent]:
        hits = []
        for role in ("pico-record", "umi-left", "umi-right"):
            st = self._sync_stream(role)
            if st is None:
                return None
            moment = pick(st)
            if moment is None:
                return None
            hits.append((health_label(role, "data"), moment))
        first = last = hits[0]
        recv: dict[str, int] = {}
        for label, moment in hits:
            recv[label] = int(moment.timestamp() * 1000)
            if moment < first[1]:
                first = (label, moment)
            if moment > last[1]:
                last = (label, moment)
        delta = last[1] - first[1]
        gap_ns = delta.days * 86_400_000_000_000 + delta.seconds * 1_000_000_000 + delta.microseconds * 1000
        gap_ms = gap_ns / 1_000_000.0
        return SyncEvent(
            time=now.isoformat(),
            kind=kind,
            gap_ms=gap_ms,
            gap_frames=gap_ms / (1000.0 / EXPECTED_FPS),
            first=first[0],
            last=last[0],
            over_one_frame=gap_ns > FRAME_PERIOD_NS,
            recv_ms=recv,
        )

    def emit_sync(self, event: SyncEvent) -> None:
        if self.log is not None:
            level = "OVER_1_FRAME" if event.over_one_frame else "ok"
            self.log.info(
                "stream sync",
                kind=event.kind,
                gap_ms=f"{event.gap_ms:.1f}",
                gap_frames=f"{event.gap_frames:.2f}",
                first=event.first,
                last=event.last,
                status=level,
            )
        if not self.sync_log_path:
            return
        try:
            encoded = json.dumps(event.to_json(), ensure_ascii=False).encode("utf-8") + b"\n"
            with self._file_mu:
                with open(self.sync_log_path, "ab") as handle:
                    handle.write(encoded)
        except (OSError, TypeError, ValueError):
            return


def _format_sync_line(live: Optional[SyncEvent], start: Optional[SyncEvent]) -> str:
    if live is None:
        live_text = "live=--              "
    else:
        flag = " OVER_1_FRAME" if live.over_one_frame else ""
        live_text = (
            f"live={live.gap_ms:.1f}ms ({live.gap_frames:.2f}f) "
            f"first={live.first} last={live.last}{flag}"
        )
    if start is None:
        start_text = "start=--"
    else:
        flag = " OVER_1_FRAME" if start.over_one_frame else ""
        start_text = (
            f"start={start.gap_ms:.1f}ms ({start.gap_frames:.2f}f) "
            f"first={start.first} last={start.last}{flag}"
        )
    return "  sync         " + live_text + "  " + start_text
