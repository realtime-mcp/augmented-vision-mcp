"""Outbound Dockable Telemetry & Event Stream Hub for `realtime-vision-mcp`.

Exposes a zero-dependency localhost HTTP streaming server (`127.0.0.1` by default)
so any external consumer — browsers, scripts, dashboards, `curl | jq`, Home Assistant,
Node-RED, or another AI agent — can dock onto the MCP server and consume detected
heartbeats (BPM/HRV), stress scores, 3D gaze, blinks/fatigue, posture, voice stress,
multi-person snapshots, and CNCF CloudEvents v1.0 alerts in real time.

Supported standard stream formats:
- **SSE (`text/event-stream`)**:
  - `GET /v1/streams/events`               All monitors (live telemetry + alerts + lifecycle)
  - `GET /v1/streams/{monitor_id}/events`  Single monitor SSE stream
  - `GET /v1/streams/alerts`               CloudEvents v1.0 alerts only (SSE)
  - `GET /v1/streams/{monitor_id}/alerts`  Single monitor alerts only (SSE)
- **NDJSON (`application/x-ndjson`)**:
  - `GET /v1/streams/ndjson`               All monitors, one JSON object per line
  - `GET /v1/streams/{monitor_id}/ndjson`  Single monitor NDJSON stream
- **REST Discovery & Snapshot (`application/json`)**:
  - `GET /v1/streams`                      Lists active monitors & ready-to-dock URLs
  - `GET /v1/streams/latest`               Latest telemetry envelope across all monitors
  - `GET /v1/streams/{monitor_id}/latest`  Latest telemetry envelope for a monitor
  - `GET /health`                          Server readiness & subscriber count

Environment configuration:
- `TELEMETRY_STREAM_ENABLED` (`true` | `false`, default: `true`)
- `TELEMETRY_STREAM_HOST` (default: `127.0.0.1`)
- `TELEMETRY_STREAM_PORT` (default: `0` = OS-assigned free port; set e.g. `8765` for a fixed port)
- `TELEMETRY_STREAM_TOKEN` (optional; when set, requires `?token=...` or `Authorization: Bearer ...`)
"""

from __future__ import annotations

import atexit
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import secrets
import threading
import time
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

logger = logging.getLogger("augmented_vision_mcp.telemetry_stream")


def is_telemetry_stream_enabled() -> bool:
    """Returns True unless TELEMETRY_STREAM_ENABLED is explicitly disabled ('0', 'false', 'off', 'no')."""
    raw = os.environ.get("TELEMETRY_STREAM_ENABLED", "true").strip().lower()
    return raw not in ("0", "false", "off", "no")


@dataclass
class _StreamSubscriber:
    monitor_id: str | None
    event_types: set[str] | None
    queue: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=128))
    cond: threading.Condition = field(default_factory=threading.Condition)
    closed: bool = False

    def matches(self, monitor_id: str, event_type: str) -> bool:
        if self.monitor_id is not None and self.monitor_id != monitor_id:
            return False
        if self.event_types is not None and event_type not in self.event_types:
            return False
        return True

    def push(self, envelope: dict[str, Any]) -> None:
        with self.cond:
            if self.closed:
                return
            self.queue.append(envelope)
            self.cond.notify()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()


class TelemetryStreamHub:
    """Thread-safe multi-subscriber SSE + NDJSON outbound stream server."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        token: str | None = None,
        keepalive_interval_s: float = 15.0,
    ) -> None:
        self.host = (host if host is not None else os.environ.get("TELEMETRY_STREAM_HOST", "127.0.0.1")).strip() or "127.0.0.1"
        if port is not None:
            bind_port = int(port)
        else:
            env_port = os.environ.get("TELEMETRY_STREAM_PORT", "").strip()
            bind_port = int(env_port) if env_port.isdigit() else 0
        self.token = (token if token is not None else os.environ.get("TELEMETRY_STREAM_TOKEN", "")).strip()
        self.keepalive_interval_s = max(1.0, float(keepalive_interval_s))

        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._seq = 0
        self._monitors: dict[str, dict[str, Any]] = {}
        self._latest_by_monitor: dict[str, dict[str, Any]] = {}
        self._latest_global: dict[str, Any] | None = None
        self._subscribers: list[_StreamSubscriber] = []
        self._video_frames: dict[str, tuple[int, bytes]] = {}
        self._video_cond = threading.Condition(self._lock)

        hub = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("TelemetryStreamHub %s", format % args)

            def _write_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

            def _check_auth(self) -> tuple[str, dict[str, list[str]], bool]:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                if not hub.token:
                    return parsed.path, qs, True
                q_tok = (qs.get("token") or [""])[0]
                auth_hdr = (self.headers.get("Authorization") or "").strip()
                b_tok = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
                provided = q_tok or b_tok
                if not provided or not secrets.compare_digest(provided, hub.token):
                    body = json.dumps({"error": "unauthorized"}).encode("utf-8")
                    self.send_response(401)
                    self._write_cors_headers()
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return parsed.path, qs, False
                return parsed.path, qs, True

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self._write_cors_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _parse_event_filter(self, qs: dict[str, list[str]], default_filter: set[str] | None) -> set[str] | None:
                raw_vals = qs.get("events") or qs.get("event")
                if not raw_vals:
                    return default_filter
                out: set[str] = set()
                for item in raw_vals:
                    for part in item.split(","):
                        cleaned = part.strip().lower()
                        if cleaned:
                            out.add(cleaned)
                return out or default_filter

            def _stream_events(
                self,
                *,
                fmt: str,
                monitor_id: str | None,
                event_types: set[str] | None,
                replay_latest: bool,
            ) -> None:
                sub = hub._add_subscriber(
                    monitor_id=monitor_id,
                    event_types=event_types,
                    replay_latest=replay_latest,
                )
                self.send_response(200)
                self._write_cors_headers()
                if fmt == "sse":
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                else:
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()

                try:
                    if fmt == "sse":
                        hello = (
                            f": docked to realtime-vision-mcp telemetry stream "
                            f"(monitor={monitor_id or 'all'})\n\n"
                        ).encode("utf-8")
                        self.wfile.write(hello)
                        self.wfile.flush()

                    last_write = time.monotonic()
                    while not hub._stopped.is_set() and not sub.closed:
                        items: list[dict[str, Any]] = []
                        with sub.cond:
                            if not sub.queue and not sub.closed and not hub._stopped.is_set():
                                sub.cond.wait(timeout=min(1.0, hub.keepalive_interval_s))
                            while sub.queue:
                                items.append(sub.queue.popleft())

                        if items:
                            for env in items:
                                if fmt == "sse":
                                    ev_name = str(env.get("event") or "telemetry")
                                    seq_id = env.get("seq", 0)
                                    chunk = (
                                        f"id: {seq_id}\n"
                                        f"event: {ev_name}\n"
                                        f"data: {json.dumps(env)}\n\n"
                                    ).encode("utf-8")
                                else:
                                    chunk = (json.dumps(env) + "\n").encode("utf-8")
                                self.wfile.write(chunk)
                            self.wfile.flush()
                            last_write = time.monotonic()
                        elif fmt == "sse" and (time.monotonic() - last_write) >= hub.keepalive_interval_s:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            last_write = time.monotonic()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub._remove_subscriber(sub)

            def _stream_mjpeg(self, monitor_id: str) -> None:
                boundary = b"ypipeframe"
                self.send_response(200)
                self._write_cors_headers()
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ypipeframe")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self.end_headers()
                last_seq = 0
                try:
                    while not hub._stopped.is_set():
                        frame_bytes: bytes | None = None
                        with hub._video_cond:
                            cur = hub._video_frames.get(monitor_id)
                            if cur is None or cur[0] == last_seq:
                                hub._video_cond.wait(timeout=1.0)
                                cur = hub._video_frames.get(monitor_id)
                            if cur is not None and cur[0] != last_seq:
                                last_seq, frame_bytes = cur
                        if frame_bytes is not None:
                            header = (
                                b"--" + boundary + b"\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                            )
                            self.wfile.write(header + frame_bytes + b"\r\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self._write_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                path, qs, ok = self._check_auth()
                if not ok:
                    return
                norm_path = path.rstrip("/") or "/"
                replay = (qs.get("replay") or ["1"])[0].strip().lower() not in ("0", "false", "no")

                if norm_path == "/health":
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "activeMonitors": hub.active_monitor_count(),
                            "subscribers": hub.subscriber_count(),
                        },
                    )
                    return

                if norm_path in ("/", "/v1/streams"):
                    self._send_json(200, hub.describe_streams())
                    return

                if norm_path == "/v1/streams/latest":
                    latest = hub.get_latest(None)
                    self._send_json(200, latest if latest is not None else {"status": "waiting", "monitorId": None})
                    return

                if norm_path == "/v1/streams/events":
                    ev_filter = self._parse_event_filter(qs, None)
                    q_mon = (qs.get("monitor_id") or [None])[0]
                    self._stream_events(fmt="sse", monitor_id=q_mon or None, event_types=ev_filter, replay_latest=replay)
                    return

                if norm_path == "/v1/streams/ndjson":
                    ev_filter = self._parse_event_filter(qs, None)
                    q_mon = (qs.get("monitor_id") or [None])[0]
                    self._stream_events(fmt="ndjson", monitor_id=q_mon or None, event_types=ev_filter, replay_latest=replay)
                    return

                if norm_path == "/v1/streams/alerts":
                    q_mon = (qs.get("monitor_id") or [None])[0]
                    self._stream_events(fmt="sse", monitor_id=q_mon or None, event_types={"alert"}, replay_latest=False)
                    return

                # Per-monitor routes: /v1/streams/{monitor_id}/{events|ndjson|alerts|latest}
                parts = [p for p in norm_path.split("/") if p]
                if len(parts) == 4 and parts[0] == "v1" and parts[1] == "streams":
                    mon_id = parts[2]
                    action = parts[3]
                    if action == "events":
                        ev_filter = self._parse_event_filter(qs, None)
                        self._stream_events(fmt="sse", monitor_id=mon_id, event_types=ev_filter, replay_latest=replay)
                        return
                    if action == "ndjson":
                        ev_filter = self._parse_event_filter(qs, None)
                        self._stream_events(fmt="ndjson", monitor_id=mon_id, event_types=ev_filter, replay_latest=replay)
                        return
                    if action == "alerts":
                        self._stream_events(fmt="sse", monitor_id=mon_id, event_types={"alert"}, replay_latest=False)
                        return
                    if action == "latest":
                        latest = hub.get_latest(mon_id)
                        if latest is None:
                            self._send_json(200, {"status": "waiting", "monitorId": mon_id})
                        else:
                            self._send_json(200, latest)
                        return
                    if action == "video.mjpg":
                        self._stream_mjpeg(mon_id)
                        return

                self._send_json(404, {"error": "not_found", "path": norm_path})

        self._server = ThreadingHTTPServer((self.host, bind_port), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name=f"telemetry-stream-hub-{self.port}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Outbound telemetry stream hub listening on %s", self.base_url)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _with_token(self, path: str) -> str:
        url = f"{self.base_url}{path}"
        if self.token:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}token={quote(self.token, safe='')}"
        return url

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def active_monitor_count(self) -> int:
        with self._lock:
            return sum(1 for m in self._monitors.values() if m.get("status") == "streaming")

    def _add_subscriber(
        self,
        *,
        monitor_id: str | None,
        event_types: set[str] | None,
        replay_latest: bool,
    ) -> _StreamSubscriber:
        sub = _StreamSubscriber(monitor_id=monitor_id, event_types=event_types)
        with self._lock:
            self._subscribers.append(sub)
            if replay_latest:
                seed = self._latest_by_monitor.get(monitor_id) if monitor_id else self._latest_global
                if seed is not None and sub.matches(str(seed.get("monitorId") or ""), str(seed.get("event") or "telemetry")):
                    sub.queue.append(seed)
        return sub

    def _remove_subscriber(self, sub: _StreamSubscriber) -> None:
        sub.close()
        with self._lock:
            try:
                self._subscribers.remove(sub)
            except ValueError:
                pass

    def register_monitor(self, monitor_id: str, mode: str, stream_source: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._monitors[monitor_id] = {
                "monitorId": monitor_id,
                "mode": mode,
                "status": "streaming",
                "streamSource": stream_source.split("?")[0],
                "startedAt": now_iso,
            }
        self.publish(
            monitor_id=monitor_id,
            event_type="session_started",
            payload={
                "mode": mode,
                "status": "streaming",
            },
        )

    def unregister_monitor(self, monitor_id: str, session_summary: dict[str, Any] | None = None) -> None:
        with self._lock:
            meta = self._monitors.get(monitor_id)
            if meta is not None:
                meta["status"] = "stopped"
                meta["stoppedAt"] = datetime.now(timezone.utc).isoformat()
        stop_payload: dict[str, Any] = {"status": "stopped"}
        if session_summary is not None:
            stop_payload["sessionSummary"] = session_summary
        self.publish(
            monitor_id=monitor_id,
            event_type="session_stopped",
            payload=stop_payload,
        )

    def publish(self, monitor_id: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Publishes a telemetry, alert, or lifecycle envelope to all docked subscribers."""
        with self._lock:
            self._seq += 1
            seq = self._seq
            envelope: dict[str, Any] = {
                "seq": seq,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event_type,
                "monitorId": monitor_id,
            }
            envelope.update(payload)
            if event_type in ("telemetry", "lip_candidates", "face_puppet", "object_counts", "screen_change", "visual_trigger"):
                self._latest_by_monitor[monitor_id] = envelope
                self._latest_global = envelope
            subs = list(self._subscribers)

        for sub in subs:
            if sub.matches(monitor_id, event_type):
                sub.push(envelope)
        return envelope

    def publish_video_frame(self, monitor_id: str, jpeg_bytes: bytes) -> None:
        """Publishes the latest processed JPEG frame for zero-driver MJPEG virtual camera consumption."""
        if not jpeg_bytes:
            return
        with self._video_cond:
            prev = self._video_frames.get(monitor_id)
            next_seq = (prev[0] + 1) if prev is not None else 1
            self._video_frames[monitor_id] = (next_seq, jpeg_bytes)
            self._video_cond.notify_all()

    def get_latest(self, monitor_id: str | None) -> dict[str, Any] | None:
        with self._lock:
            if monitor_id:
                snap = self._latest_by_monitor.get(monitor_id)
            else:
                snap = self._latest_global
            return dict(snap) if snap is not None else None

    def endpoints(self, monitor_id: str | None = None) -> dict[str, Any]:
        safe_id = quote(monitor_id, safe="") if monitor_id else None
        return {
            "baseUrl": self.base_url,
            "discoveryUrl": self._with_token("/v1/streams"),
            "sseUrl": self._with_token(f"/v1/streams/{safe_id}/events" if safe_id else "/v1/streams/events"),
            "allMonitorsSseUrl": self._with_token("/v1/streams/events"),
            "ndjsonUrl": self._with_token(f"/v1/streams/{safe_id}/ndjson" if safe_id else "/v1/streams/ndjson"),
            "allMonitorsNdjsonUrl": self._with_token("/v1/streams/ndjson"),
            "alertsSseUrl": self._with_token(f"/v1/streams/{safe_id}/alerts" if safe_id else "/v1/streams/alerts"),
            "latestUrl": self._with_token(f"/v1/streams/{safe_id}/latest" if safe_id else "/v1/streams/latest"),
            "videoMjpgUrl": self._with_token(f"/v1/streams/{safe_id}/video.mjpg") if safe_id else None,
            "protocol": "sse+ndjson",
            "authRequired": bool(self.token),
            "subscriberCount": self.subscriber_count(),
        }

    def describe_streams(self) -> dict[str, Any]:
        with self._lock:
            monitors_copy = [dict(m) for m in self._monitors.values()]
            sub_count = len(self._subscribers)
        enriched = []
        for m in monitors_copy:
            mid = str(m["monitorId"])
            m_ep = self.endpoints(mid)
            m["sseUrl"] = m_ep["sseUrl"]
            m["ndjsonUrl"] = m_ep["ndjsonUrl"]
            m["alertsSseUrl"] = m_ep["alertsSseUrl"]
            m["latestUrl"] = m_ep["latestUrl"]
            enriched.append(m)
        return {
            "server": "realtime-vision-mcp",
            "protocol": "sse+ndjson",
            "baseUrl": self.base_url,
            "allMonitorsSseUrl": self._with_token("/v1/streams/events"),
            "allMonitorsNdjsonUrl": self._with_token("/v1/streams/ndjson"),
            "alertsSseUrl": self._with_token("/v1/streams/alerts"),
            "latestUrl": self._with_token("/v1/streams/latest"),
            "subscriberCount": sub_count,
            "monitors": enriched,
        }

    def stop(self) -> None:
        self._stopped.set()
        with self._lock:
            subs = list(self._subscribers)
            self._subscribers.clear()
            self._video_cond.notify_all()
        for sub in subs:
            sub.close()
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass


_global_hub_lock = threading.Lock()
_global_hub: TelemetryStreamHub | None = None


def get_telemetry_stream_hub() -> TelemetryStreamHub | None:
    """Returns the lazily-started singleton outbound TelemetryStreamHub (or None if disabled)."""
    global _global_hub
    if not is_telemetry_stream_enabled():
        return None
    with _global_hub_lock:
        if _global_hub is None:
            _global_hub = TelemetryStreamHub()
            atexit.register(_shutdown_global_hub)
        return _global_hub


def _shutdown_global_hub() -> None:
    global _global_hub
    with _global_hub_lock:
        hub = _global_hub
        _global_hub = None
    if hub is not None:
        hub.stop()
