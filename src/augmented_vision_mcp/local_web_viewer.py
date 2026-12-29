"""Standalone localhost (`127.0.0.1`) Web Viewer & Browser Capture Relay.

Activated strictly when ``STREAM_VIEWER_MODE=web`` (e.g. Claude Desktop, Cursor,
or standalone ``uvx`` runs without YPipe's built-in live stream UI).

Supports 3 explicit capture modes inside the local viewer:
1. **Camera** (Webcam mode)
2. **Screen / Window** (Full screen or window share mode)
3. **Sub-Screen (Select Region)** (Share screen/window and drag-mark a sub-region
   so only pixels inside the marked rectangle leave the browser canvas)

Exposes the exact same relay endpoints as YPipe's ``DefaultChatStreamController``
plus region metadata and direct SSE/NDJSON telemetry docking:
- ``GET  /?token=<tok>``           Self-contained HTML/JS capture + live HUD page
- ``POST /frame?token=<tok>``      Browser pushes raw JPEG frames (Camera / Screen / Sub-Screen)
- ``GET  /raw.mjpg?token=<tok>``   OpenCV reads browser frames as MJPEG stream
- ``POST /overlay?token=<tok>``    Python pushes annotated OpenCV HUD JPEG frames
- ``GET  /overlay.mjpg?token=<tok>`` Browser displays live annotated MJPEG video
- ``POST /telemetry?token=<tok>``  Python pushes live JSON telemetry snapshots
- ``GET  /telemetry?token=<tok>``  Browser polls live JSON metrics & participants
- ``GET  /events?token=<tok>``     SSE (`text/event-stream`) live telemetry dock
- ``GET  /ndjson?token=<tok>``     NDJSON (`application/x-ndjson`) live telemetry dock
- ``POST /region?token=<tok>``     Records active sub-screen crop region metadata
- ``GET  /region?token=<tok>``     Returns active sub-screen crop region metadata
- ``POST /audio?token=<tok>``      Browser pushes 16 kHz Int16 mono PCM chunks
- ``GET  /audio?token=<tok>``      Python drains queued PCM chunks for voice stress
- ``POST /tags?token=<tok>``       Browser updates participant tags / focus
- ``GET  /tags?token=<tok>``       Python polls participant tags / focus
- ``POST /stop?token=<tok>``       Stops the active session and revokes stream
"""

from __future__ import annotations

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import secrets
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

logger = logging.getLogger("augmented_vision_mcp.web_viewer")

_MJPEG_BOUNDARY = b"ypipelocalframe"


class LocalWebStreamRelay:
    """Thread-safe localhost-only HTTP relay + browser HUD for standalone MCP hosts."""

    def __init__(
        self,
        stop_event: threading.Event,
        mode_label: str = "stress_sentinel",
        port: int = 0,
        outbound_stream_endpoints: dict[str, Any] | None = None,
    ) -> None:
        self.token = secrets.token_urlsafe(18)
        self.stop_event = stop_event
        self.mode_label = mode_label
        self.outbound_stream_endpoints = dict(outbound_stream_endpoints) if outbound_stream_endpoints else None
        self._lock = threading.Lock()
        self._raw_cond = threading.Condition(self._lock)
        self._overlay_cond = threading.Condition(self._lock)
        self._telemetry_cond = threading.Condition(self._lock)

        self._latest_raw_jpeg: bytes | None = None
        self._raw_seq = 0
        self._latest_overlay_jpeg: bytes | None = None
        self._overlay_seq = 0
        self._latest_telemetry: dict[str, Any] = {}
        self._telemetry_seq = 0
        self._tags: dict[str, str] = {}
        self._focused_track_id: str | None = None
        self._region: dict[str, float] | None = None
        self._audio_queue: deque[bytes] = deque(maxlen=64)

        relay = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                logger.debug("LocalWebViewer %s", format % args)

            def _check_token(self) -> tuple[str, bool]:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                tok = (qs.get("token") or [""])[0]
                if not secrets.compare_digest(tok, relay.token):
                    self.send_response(403)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", "9")
                    self.end_headers()
                    self.wfile.write(b"Forbidden")
                    return parsed.path, False
                return parsed.path, True

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return b""
                return self.rfile.read(min(length, 8 * 1024 * 1024))

            def _stream_mjpeg(self, is_overlay: bool) -> None:
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    f"multipart/x-mixed-replace; boundary={_MJPEG_BOUNDARY.decode('ascii')}",
                )
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()

                last_seq = -1
                cond = relay._overlay_cond if is_overlay else relay._raw_cond
                try:
                    while not relay.stop_event.is_set():
                        with cond:
                            curr_seq = relay._overlay_seq if is_overlay else relay._raw_seq
                            if curr_seq == last_seq:
                                cond.wait(timeout=0.5)
                            if relay.stop_event.is_set():
                                break
                            curr_seq = relay._overlay_seq if is_overlay else relay._raw_seq
                            frame = relay._latest_overlay_jpeg if is_overlay else relay._latest_raw_jpeg
                            if frame is None or curr_seq == last_seq:
                                continue
                            last_seq = curr_seq
                        part = (
                            b"--" + _MJPEG_BOUNDARY + b"\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                            + frame + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _stream_telemetry(self, fmt: str) -> None:
                self.send_response(200)
                self.send_header("Access-Control-Allow-Origin", "*")
                if fmt == "sse":
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                else:
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Connection", "close")
                self.end_headers()

                last_seq = 0
                try:
                    if fmt == "sse":
                        self.wfile.write(b": connected to local viewer telemetry stream\n\n")
                        self.wfile.flush()
                    while not relay.stop_event.is_set():
                        with relay._telemetry_cond:
                            if relay._telemetry_seq == last_seq:
                                relay._telemetry_cond.wait(timeout=1.0)
                            if relay.stop_event.is_set():
                                break
                            if relay._telemetry_seq == last_seq or not relay._latest_telemetry:
                                continue
                            last_seq = relay._telemetry_seq
                            snap = dict(relay._latest_telemetry)
                        if fmt == "sse":
                            chunk = f"id: {last_seq}\nevent: telemetry\ndata: {json.dumps(snap)}\n\n".encode("utf-8")
                        else:
                            chunk = (json.dumps(snap) + "\n").encode("utf-8")
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self) -> None:  # noqa: N802
                path, ok = self._check_token()
                if not ok:
                    return
                if path in ("/", "/index.html"):
                    html = _build_viewer_html(
                        relay.token,
                        relay.mode_label,
                        relay.outbound_stream_endpoints,
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if path == "/raw.mjpg":
                    self._stream_mjpeg(is_overlay=False)
                    return
                if path == "/overlay.mjpg":
                    self._stream_mjpeg(is_overlay=True)
                    return
                if path == "/events":
                    self._stream_telemetry("sse")
                    return
                if path == "/ndjson":
                    self._stream_telemetry("ndjson")
                    return
                if path == "/telemetry":
                    if relay.stop_event.is_set():
                        self._send_json(410, {"status": "stopped"})
                        return
                    with relay._lock:
                        snap = dict(relay._latest_telemetry)
                    self._send_json(200, snap)
                    return
                if path == "/region":
                    if relay.stop_event.is_set():
                        self._send_json(410, {"status": "stopped"})
                        return
                    with relay._lock:
                        reg = dict(relay._region) if relay._region is not None else None
                    self._send_json(200, {"region": reg})
                    return
                if path == "/tags":
                    if relay.stop_event.is_set():
                        self._send_json(410, {"status": "stopped"})
                        return
                    with relay._lock:
                        payload = {"tags": dict(relay._tags), "focusedTrackId": relay._focused_track_id}
                    self._send_json(200, payload)
                    return
                if path == "/audio":
                    if relay.stop_event.is_set():
                        self._send_json(410, {"status": "stopped"})
                        return
                    chunks: list[bytes] = []
                    with relay._lock:
                        while relay._audio_queue:
                            chunks.append(relay._audio_queue.popleft())
                    blob = b"".join(chunks)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    if blob:
                        self.wfile.write(blob)
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                path, ok = self._check_token()
                if not ok:
                    return
                if relay.stop_event.is_set() and path != "/stop":
                    self._send_json(410, {"status": "stopped"})
                    return
                body = self._read_body()
                if path == "/frame":
                    if body:
                        with relay._raw_cond:
                            relay._latest_raw_jpeg = body
                            relay._raw_seq += 1
                            relay._raw_cond.notify_all()
                    self._send_json(200, {"ok": True})
                    return
                if path == "/overlay":
                    if body:
                        with relay._overlay_cond:
                            relay._latest_overlay_jpeg = body
                            relay._overlay_seq += 1
                            relay._overlay_cond.notify_all()
                    self._send_json(200, {"ok": True})
                    return
                if path == "/telemetry":
                    try:
                        parsed = json.loads(body.decode("utf-8")) if body else {}
                        if isinstance(parsed, dict):
                            with relay._telemetry_cond:
                                relay._latest_telemetry = parsed
                                relay._telemetry_seq += 1
                                relay._telemetry_cond.notify_all()
                    except Exception:
                        pass
                    self._send_json(200, {"ok": True})
                    return
                if path == "/region":
                    try:
                        parsed = json.loads(body.decode("utf-8")) if body else {}
                        if isinstance(parsed, dict):
                            reg = parsed.get("region")
                            with relay._lock:
                                if reg is None:
                                    relay._region = None
                                elif isinstance(reg, dict):
                                    x = max(0.0, min(0.95, float(reg.get("x", 0.0))))
                                    y = max(0.0, min(0.95, float(reg.get("y", 0.0))))
                                    w = max(0.03, min(1.0 - x, float(reg.get("w", 1.0))))
                                    h = max(0.03, min(1.0 - y, float(reg.get("h", 1.0))))
                                    relay._region = {
                                        "x": round(x, 4),
                                        "y": round(y, 4),
                                        "w": round(w, 4),
                                        "h": round(h, 4),
                                    }
                    except Exception:
                        pass
                    with relay._lock:
                        cur_reg = dict(relay._region) if relay._region is not None else None
                    self._send_json(200, {"ok": True, "region": cur_reg})
                    return
                if path == "/audio":
                    if body:
                        with relay._lock:
                            relay._audio_queue.append(body)
                    self._send_json(200, {"ok": True})
                    return
                if path == "/tags":
                    try:
                        parsed = json.loads(body.decode("utf-8")) if body else {}
                        if isinstance(parsed, dict):
                            with relay._lock:
                                if isinstance(parsed.get("tags"), dict):
                                    for k, v in parsed["tags"].items():
                                        if v:
                                            relay._tags[str(k)] = str(v)
                                        else:
                                            relay._tags.pop(str(k), None)
                                if "focusedTrackId" in parsed:
                                    fid = parsed.get("focusedTrackId")
                                    relay._focused_track_id = str(fid) if fid else None
                    except Exception:
                        pass
                    self._send_json(200, {"ok": True})
                    return
                if path == "/stop":
                    relay.stop()
                    self._send_json(200, {"status": "stopped"})
                    return
                self._send_json(404, {"error": "not_found"})

        bind_port = port
        if bind_port == 0:
            env_port = os.environ.get("STREAM_VIEWER_PORT", "").strip()
            if env_port.isdigit():
                bind_port = int(env_port)

        self._server = ThreadingHTTPServer(("127.0.0.1", bind_port), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name=f"local-web-viewer-{self.port}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Local web viewer listening on http://127.0.0.1:%d", self.port)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def viewer_url(self) -> str:
        return f"{self.base_url}/?token={self.token}"

    @property
    def raw_stream_url(self) -> str:
        return f"{self.base_url}/raw.mjpg?token={self.token}"

    def endpoints(self) -> dict[str, str]:
        tok = self.token
        base = self.base_url
        return {
            "viewerUrl": self.viewer_url,
            "rawStreamUrl": self.raw_stream_url,
            "overlayPushUrl": f"{base}/overlay?token={tok}",
            "telemetryPushUrl": f"{base}/telemetry?token={tok}",
            "tagsUrl": f"{base}/tags?token={tok}",
            "audioUrl": f"{base}/audio?token={tok}",
            "regionUrl": f"{base}/region?token={tok}",
            "liveOverlayStreamUri": f"{base}/overlay.mjpg?token={tok}",
            "liveTelemetrySseUri": f"{base}/telemetry?token={tok}",
            "liveEventsSseUri": f"{base}/events?token={tok}",
            "liveNdjsonUri": f"{base}/ndjson?token={tok}",
            "liveTagsUri": f"{base}/tags?token={tok}",
            "liveAudioPushUri": f"{base}/audio?token={tok}",
            "stopStreamUri": f"{base}/stop?token={tok}",
        }

    def set_outbound_stream_endpoints(self, endpoints: dict[str, Any] | None) -> None:
        with self._lock:
            self.outbound_stream_endpoints = dict(endpoints) if endpoints else None

    def stop(self) -> None:
        self.stop_event.set()
        with self._raw_cond:
            self._raw_cond.notify_all()
        with self._overlay_cond:
            self._overlay_cond.notify_all()
        with self._telemetry_cond:
            self._telemetry_cond.notify_all()
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass


def _build_viewer_html(
    token: str,
    mode_label: str,
    outbound_stream_endpoints: dict[str, Any] | None = None,
) -> str:
    title = "Biometric & Focus Sentinel" if mode_label == "stress_sentinel" else "Live rPPG Heartbeat Monitor"
    sse_url = (outbound_stream_endpoints or {}).get("sseUrl", "")
    ndjson_url = (outbound_stream_endpoints or {}).get("ndjsonUrl", "")
    alerts_url = (outbound_stream_endpoints or {}).get("alertsSseUrl", "")
    dock_html = ""
    if sse_url or ndjson_url:
        dock_html = f"""
    <div class="dock">
      <div class="dock-title">Outbound Telemetry Stream (Dock External Consumers):</div>
      <div class="dock-row">
        <span class="dock-k">SSE</span>
        <code id="dockSse">{sse_url}</code>
        <button type="button" onclick="copyText('dockSse', this)">Copy</button>
      </div>
      <div class="dock-row">
        <span class="dock-k">NDJSON</span>
        <code id="dockNdjson">{ndjson_url}</code>
        <button type="button" onclick="copyText('dockNdjson', this)">Copy</button>
      </div>
      <div class="dock-row">
        <span class="dock-k">Alerts</span>
        <code id="dockAlerts">{alerts_url}</code>
        <button type="button" onclick="copyText('dockAlerts', this)">Copy</button>
      </div>
    </div>"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{title} — Local MCP Viewer</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0d1117; color:#e6edf3; }}
  .wrap {{ max-width:1040px; margin:16px auto; padding:0 14px; display:grid; gap:12px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:12px; overflow:hidden; }}
  .head {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px; padding:10px 14px; border-bottom:1px solid #30363d; background:#1c2128; }}
  .badges {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px; }}
  .badge {{ font:700 11px/1 ui-monospace,monospace; padding:4px 8px; border-radius:999px; border:1px solid #30363d; background:#21262d; }}
  .badge.sub {{ border-color:#06b6d4; color:#67e8f9; background:rgba(6,182,212,.14); }}
  .notice {{ padding:10px 14px; background:rgba(245,158,11,.10); border-bottom:1px solid rgba(245,158,11,.35); font-size:12px; line-height:1.45; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:10px 14px; border-bottom:1px solid #30363d; }}
  button {{ cursor:pointer; border-radius:8px; border:1px solid #30363d; background:#21262d; color:#e6edf3; padding:6px 12px; font-size:12px; font-weight:600; transition:background .15s, border-color .15s; }}
  button:hover:not(:disabled) {{ background:#2b313a; }}
  button.primary {{ background:#0891b2; border-color:#06b6d4; color:#fff; }}
  button.primary:hover:not(:disabled) {{ background:#0e7490; }}
  button.active-mode {{ background:#0e7490; border-color:#22d3ee; box-shadow:0 0 0 2px rgba(34,211,238,.28); color:#fff; }}
  button.danger {{ background:#b91c1c; border-color:#ef4444; color:#fff; }}
  button:disabled {{ opacity:.45; cursor:not-allowed; }}
  .grid {{ display:grid; grid-template-columns:1.15fr 1fr; gap:12px; padding:14px; }}
  @media (max-width:780px) {{ .grid {{ grid-template-columns:1fr; }} }}
  .viewport {{ position:relative; background:#000; border-radius:10px; overflow:hidden; min-height:280px; display:flex; align-items:center; justify-content:center; user-select:none; }}
  .viewport video, .viewport img {{ width:100%; max-height:420px; object-fit:contain; display:block; }}
  .crop-layer {{ position:absolute; inset:0; display:none; cursor:crosshair; touch-action:none; z-index:10; }}
  .crop-layer.open {{ display:block; }}
  .crop-hint {{ position:absolute; top:8px; left:8px; right:8px; display:flex; align-items:center; justify-content:space-between; gap:8px; background:rgba(13,17,23,.86); border:1px solid rgba(6,182,212,.55); border-radius:8px; padding:6px 10px; font-size:11px; color:#e6edf3; z-index:12; pointer-events:auto; }}
  .crop-box {{ position:absolute; display:none; border:2px solid #22d3ee; background:rgba(34,211,238,.10); box-shadow:0 0 0 9999px rgba(0,0,0,.58); pointer-events:none; border-radius:2px; }}
  .crop-dim {{ position:absolute; top:-22px; left:0; background:#0891b2; color:#fff; font:700 10px/1.2 ui-monospace,monospace; padding:2px 6px; border-radius:4px; white-space:nowrap; }}
  .tiles {{ display:grid; grid-template-columns:repeat(2,1fr); gap:8px; }}
  .tile {{ background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:8px 10px; }}
  .tile .k {{ font-size:11px; color:#8b949e; }}
  .tile .v {{ font:700 16px/1.3 ui-monospace,monospace; margin-top:2px; }}
  .people {{ margin-top:10px; display:grid; gap:6px; }}
  .person {{ display:flex; align-items:center; justify-content:space-between; gap:8px; background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:6px 10px; font-size:12px; }}
  .dock {{ padding:10px 14px; border-top:1px solid #30363d; background:#0f141b; display:grid; gap:6px; font-size:11px; }}
  .dock-title {{ font-weight:700; color:#8b949e; text-transform:uppercase; letter-spacing:.04em; font-size:10px; }}
  .dock-row {{ display:flex; align-items:center; gap:8px; }}
  .dock-k {{ min-width:52px; font:700 10px/1 ui-monospace,monospace; color:#67e8f9; text-transform:uppercase; }}
  .dock code {{ flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; background:#161b22; border:1px solid #30363d; border-radius:6px; padding:4px 8px; font:11px/1.3 ui-monospace,monospace; color:#c9d1d9; }}
  .dock button {{ padding:3px 8px; font-size:11px; }}
  .foot {{ padding:8px 14px; border-top:1px solid #30363d; font-size:11px; color:#8b949e; background:#1c2128; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <strong>{title} (Local MCP Viewer)</strong>
      <div class="badges">
        <span id="modeBadge" class="badge" style="display:none;"></span>
        <span id="stressBadge" class="badge">WAITING FOR SOURCE</span>
      </div>
    </div>
    <div id="ypipeBanner" style="display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 12px;background:rgba(6,182,212,0.12);border-bottom:1px solid rgba(6,182,212,0.28);font-size:12px;">
      <span><strong>Standalone MCP Fallback Viewer</strong> &mdash; Works best in <strong>YPipe</strong> with inline chat video HUD, drag-to-crop Part of Screen, live Applets &amp; reactive automations.</span>
      <span style="display:inline-flex;align-items:center;gap:8px;white-space:nowrap;">
        <a href="https://ypipe.com" target="_blank" rel="noopener noreferrer" style="color:#22d3ee;font-weight:600;text-decoration:none;">Download YPipe &rarr;</a>
        <button type="button" onclick="document.getElementById('ypipeBanner').style.display='none'" style="background:transparent;border:none;color:#94a3b8;cursor:pointer;font-size:14px;padding:0 4px;" title="Dismiss">&times;</button>
      </span>
    </div>
    <div class="notice">
      <label style="display:flex;gap:8px;align-items:flex-start;cursor:pointer;">
        <input id="legalChk" type="checkbox" style="margin-top:3px;" />
        <span><strong>Legal &amp; Consent Notice:</strong> I confirm this live biometric/focus analysis is for personal self-coaching, authorized safety/medical research, or private non-workplace / non-educational use — <strong>not</strong> for employee, applicant, or student emotion inference (EU AI Act Art. 5(1)(f) &amp; German BetrVG § 87) — any other visible individuals have given informed consent (GDPR Art. 9), and results are experimental wellness estimates (not a medical device).</span>
      </label>
    </div>
    <div class="controls">
      <button id="btnCam" class="primary" disabled>Start Camera</button>
      <button id="btnScreen" class="primary" disabled>Share Screen / Window</button>
      <button id="btnSubScreen" class="primary" disabled title="Share screen/window and drag-mark a specific region to analyze (only the marked region leaves the browser)">Sub-Screen (Select Region)</button>
      <button id="btnAdjustRegion" style="display:none;">Adjust Region</button>
      <label style="font-size:12px;display:inline-flex;align-items:center;gap:4px;">
        <input id="micChk" type="checkbox" checked /> Include Mic (Voice Stress)
      </label>
      <button id="btnStop" class="danger" style="margin-left:auto;">Stop</button>
    </div>
    <div class="grid">
      <div id="viewport" class="viewport">
        <video id="rawVideo" autoplay muted playsinline style="transform:scaleX(-1);"></video>
        <img id="overlayImg" alt="Live annotated HUD" style="display:none;" />
        <div id="cropLayer" class="crop-layer">
          <div class="crop-hint" onpointerdown="event.stopPropagation()">
            <span><strong>Sub-Screen Mode:</strong> Drag a box over the screen area you want analyzed (Esc to cancel)</span>
            <button id="btnCancelCrop" type="button" style="padding:3px 8px;font-size:11px;">Cancel</button>
          </div>
          <div id="cropBox" class="crop-box"><span id="cropDim" class="crop-dim"></span></div>
        </div>
      </div>
      <div>
        <div class="tiles">
          <div class="tile"><div class="k">Heart Rate</div><div id="mBpm" class="v">--</div></div>
          <div class="tile"><div class="k">Stress Index</div><div id="mStress" class="v">--</div></div>
          <div class="tile"><div class="k">Where Looking</div><div id="mGaze" class="v">--</div></div>
          <div class="tile"><div class="k">Voice</div><div id="mVoice" class="v">--</div></div>
          <div class="tile"><div class="k">Blink / Fatigue</div><div id="mEye" class="v">--</div></div>
          <div class="tile"><div class="k">Posture</div><div id="mPosture" class="v">--</div></div>
        </div>
        <div id="peopleList" class="people"></div>
      </div>
    </div>{dock_html}
    <div class="foot">100% local in-memory processing on 127.0.0.1 (nothing recorded) • Experimental wellness estimate, not a medical device • Not for workplace/education emotion monitoring (EU AI Act Art. 5(1)(f)).</div>
  </div>
</div>
<script>
const TOKEN = {json.dumps(token)};
const q = '?token=' + encodeURIComponent(TOKEN);
const legalChk = document.getElementById('legalChk');
const btnCam = document.getElementById('btnCam');
const btnScreen = document.getElementById('btnScreen');
const btnSubScreen = document.getElementById('btnSubScreen');
const btnAdjustRegion = document.getElementById('btnAdjustRegion');
const btnCancelCrop = document.getElementById('btnCancelCrop');
const btnStop = document.getElementById('btnStop');
const micChk = document.getElementById('micChk');
const rawVideo = document.getElementById('rawVideo');
const overlayImg = document.getElementById('overlayImg');
const viewport = document.getElementById('viewport');
const cropLayer = document.getElementById('cropLayer');
const cropBox = document.getElementById('cropBox');
const cropDim = document.getElementById('cropDim');
const modeBadge = document.getElementById('modeBadge');

let stream = null, frameTimer = null, audioCtx = null, busy = false;
let captureMode = null; // 'camera' | 'screen' | 'subscreen'
let cropRegion = null;  // {{ x, y, w, h }} normalized 0..1
let isSelectingRegion = false;
let dragOrigin = null;
let draftRegion = null;
let overlayReady = false;

function copyText(id, btn) {{
  const el = document.getElementById(id);
  if (!el || !navigator.clipboard) return;
  navigator.clipboard.writeText(el.textContent || '').then(() => {{
    const old = btn.textContent;
    btn.textContent = 'Copied';
    setTimeout(() => {{ btn.textContent = old; }}, 1200);
  }}).catch(() => {{}});
}}

function syncModeUi() {{
  btnCam.classList.toggle('active-mode', captureMode === 'camera');
  btnScreen.classList.toggle('active-mode', captureMode === 'screen');
  btnSubScreen.classList.toggle('active-mode', captureMode === 'subscreen');
  btnAdjustRegion.style.display = (captureMode === 'subscreen' && stream) ? 'inline-block' : 'none';
  if (!captureMode) {{
    modeBadge.style.display = 'none';
    return;
  }}
  modeBadge.style.display = 'inline-block';
  if (captureMode === 'subscreen' && cropRegion) {{
    modeBadge.className = 'badge sub';
    modeBadge.textContent = 'SUB-SCREEN ' + Math.round(cropRegion.w * 100) + '%×' + Math.round(cropRegion.h * 100) + '%';
  }} else if (captureMode === 'subscreen') {{
    modeBadge.className = 'badge sub';
    modeBadge.textContent = 'SUB-SCREEN: MARK REGION';
  }} else if (captureMode === 'screen') {{
    modeBadge.className = 'badge';
    modeBadge.textContent = 'FULL SCREEN';
  }} else {{
    modeBadge.className = 'badge';
    modeBadge.textContent = 'WEBCAM';
  }}
}}

function pushRegionMetadata(reg) {{
  fetch('/region' + q, {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify({{ region: reg }}),
  }}).catch(() => {{}});
}}

function getVideoContentRect() {{
  const vpRect = viewport.getBoundingClientRect();
  const vidRect = rawVideo.getBoundingClientRect();
  const vw = rawVideo.videoWidth || vidRect.width || vpRect.width;
  const vh = rawVideo.videoHeight || vidRect.height || vpRect.height;
  if (!vw || !vh || !vidRect.width || !vidRect.height) {{
    return {{ left: 0, top: 0, width: vpRect.width, height: vpRect.height, vpLeft: vpRect.left, vpTop: vpRect.top, vw: vw || 1280, vh: vh || 720 }};
  }}
  const elAspect = vidRect.width / vidRect.height;
  const vidAspect = vw / vh;
  let drawW = vidRect.width, drawH = vidRect.height, offX = 0, offY = 0;
  if (vidAspect > elAspect) {{
    drawH = vidRect.width / vidAspect;
    offY = (vidRect.height - drawH) / 2;
  }} else {{
    drawW = vidRect.height * vidAspect;
    offX = (vidRect.width - drawW) / 2;
  }}
  return {{
    left: (vidRect.left - vpRect.left) + offX,
    top: (vidRect.top - vpRect.top) + offY,
    width: drawW,
    height: drawH,
    vpLeft: vpRect.left,
    vpTop: vpRect.top,
    vw,
    vh,
  }};
}}

function renderDraftCropBox(reg) {{
  if (!reg) {{
    cropBox.style.display = 'none';
    return;
  }}
  const cr = getVideoContentRect();
  cropBox.style.display = 'block';
  cropBox.style.left = (cr.left + reg.x * cr.width) + 'px';
  cropBox.style.top = (cr.top + reg.y * cr.height) + 'px';
  cropBox.style.width = (reg.w * cr.width) + 'px';
  cropBox.style.height = (reg.h * cr.height) + 'px';
  const pxW = Math.round(reg.w * cr.vw);
  const pxH = Math.round(reg.h * cr.vh);
  cropDim.textContent = pxW + '×' + pxH + ' px (' + Math.round(reg.w * 100) + '%×' + Math.round(reg.h * 100) + '%)';
}}

function enterRegionSelection() {{
  if (!stream) return;
  isSelectingRegion = true;
  dragOrigin = null;
  draftRegion = cropRegion ? {{ ...cropRegion }} : null;
  overlayImg.style.display = 'none';
  rawVideo.style.display = 'block';
  cropLayer.classList.add('open');
  renderDraftCropBox(draftRegion);
  syncModeUi();
}}

function exitRegionSelection() {{
  isSelectingRegion = false;
  dragOrigin = null;
  cropLayer.classList.remove('open');
  cropBox.style.display = 'none';
  if (overlayReady) {{
    overlayImg.style.display = 'block';
    rawVideo.style.display = 'none';
  }}
  syncModeUi();
}}

function clientToNorm(clientX, clientY) {{
  const cr = getVideoContentRect();
  const relX = (clientX - cr.vpLeft - cr.left) / Math.max(1, cr.width);
  const relY = (clientY - cr.vpTop - cr.top) / Math.max(1, cr.height);
  return {{
    x: Math.max(0, Math.min(1, relX)),
    y: Math.max(0, Math.min(1, relY)),
  }};
}}

cropLayer.addEventListener('pointerdown', (e) => {{
  if (!isSelectingRegion) return;
  e.preventDefault();
  dragOrigin = clientToNorm(e.clientX, e.clientY);
  draftRegion = {{ x: dragOrigin.x, y: dragOrigin.y, w: 0, h: 0 }};
  try {{ cropLayer.setPointerCapture(e.pointerId); }} catch {{}}
  renderDraftCropBox(draftRegion);
}});

cropLayer.addEventListener('pointermove', (e) => {{
  if (!isSelectingRegion || !dragOrigin) return;
  const cur = clientToNorm(e.clientX, e.clientY);
  const x0 = Math.min(dragOrigin.x, cur.x);
  const y0 = Math.min(dragOrigin.y, cur.y);
  const x1 = Math.max(dragOrigin.x, cur.x);
  const y1 = Math.max(dragOrigin.y, cur.y);
  draftRegion = {{ x: x0, y: y0, w: x1 - x0, h: y1 - y0 }};
  renderDraftCropBox(draftRegion);
}});

function finishCropDrag(e) {{
  if (!isSelectingRegion || !dragOrigin) return;
  try {{ cropLayer.releasePointerCapture(e.pointerId); }} catch {{}}
  dragOrigin = null;
  if (draftRegion && draftRegion.w >= 0.03 && draftRegion.h >= 0.03) {{
    cropRegion = {{
      x: Number(draftRegion.x.toFixed(4)),
      y: Number(draftRegion.y.toFixed(4)),
      w: Number(draftRegion.w.toFixed(4)),
      h: Number(draftRegion.h.toFixed(4)),
    }};
    captureMode = 'subscreen';
    pushRegionMetadata(cropRegion);
    exitRegionSelection();
  }}
}}

cropLayer.addEventListener('pointerup', finishCropDrag);
cropLayer.addEventListener('pointercancel', finishCropDrag);
btnCancelCrop.addEventListener('click', (e) => {{
  e.stopPropagation();
  if (!cropRegion && captureMode === 'subscreen') {{
    captureMode = 'screen';
  }}
  exitRegionSelection();
}});
window.addEventListener('keydown', (e) => {{
  if (e.key === 'Escape' && isSelectingRegion) {{
    if (!cropRegion && captureMode === 'subscreen') {{
      captureMode = 'screen';
    }}
    exitRegionSelection();
  }}
}});

legalChk.addEventListener('change', () => {{
  const disabled = !legalChk.checked;
  btnCam.disabled = disabled;
  btnScreen.disabled = disabled;
  btnSubScreen.disabled = disabled;
}});

async function startCapture(src) {{
  // Fast switch between Full Screen and Sub-Screen when screen is already shared!
  const hasLiveScreen = Boolean(
    stream &&
    (captureMode === 'screen' || captureMode === 'subscreen') &&
    stream.getVideoTracks().some(t => t.readyState === 'live')
  );
  if (src === 'subscreen' && hasLiveScreen) {{
    captureMode = 'subscreen';
    enterRegionSelection();
    return;
  }}
  if (src === 'screen' && hasLiveScreen && captureMode === 'subscreen') {{
    captureMode = 'screen';
    cropRegion = null;
    pushRegionMetadata(null);
    exitRegionSelection();
    return;
  }}

  stopLocalMedia();
  cropRegion = null;
  pushRegionMetadata(null);
  const wantMic = micChk.checked;
  if (src === 'screen' || src === 'subscreen') {{
    stream = await navigator.mediaDevices.getDisplayMedia({{
      video: {{ width:{{ideal:1920}}, height:{{ideal:1080}}, frameRate:{{ideal:20}} }},
      audio: wantMic,
    }});
    rawVideo.style.transform = 'none';
  }} else {{
    stream = await navigator.mediaDevices.getUserMedia({{
      video: {{ width:{{ideal:640}}, height:{{ideal:480}}, frameRate:{{ideal:24}}, facingMode:'user' }},
      audio: wantMic,
    }});
    rawVideo.style.transform = 'scaleX(-1)';
  }}
  captureMode = src;
  overlayReady = false;
  rawVideo.srcObject = stream;
  rawVideo.style.display = 'block';
  overlayImg.style.display = 'none';
  await rawVideo.play();

  overlayImg.src = '/overlay.mjpg' + q + '&t=' + Date.now();
  overlayImg.onload = () => {{
    overlayReady = true;
    if (!isSelectingRegion) {{
      overlayImg.style.display = 'block';
      rawVideo.style.display = 'none';
    }}
  }};

  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  frameTimer = setInterval(() => {{
    if (busy || !rawVideo.videoWidth || !rawVideo.videoHeight) return;
    // Wait until the user finishes marking a sub-screen box so full screen never leaks out before selection
    if (captureMode === 'subscreen' && !cropRegion) return;
    busy = true;
    const vw = rawVideo.videoWidth;
    const vh = rawVideo.videoHeight;
    let sx = 0, sy = 0, sw = vw, sh = vh;
    if (captureMode === 'subscreen' && cropRegion) {{
      sx = Math.max(0, Math.min(vw - 16, Math.round(cropRegion.x * vw)));
      sy = Math.max(0, Math.min(vh - 16, Math.round(cropRegion.y * vh)));
      sw = Math.max(32, Math.min(vw - sx, Math.round(cropRegion.w * vw)));
      sh = Math.max(32, Math.min(vh - sy, Math.round(cropRegion.h * vh)));
    }}
    const maxEdge = (captureMode === 'camera') ? 640 : 896;
    let scale = Math.min(1, maxEdge / Math.max(sw, sh, 1));
    if (captureMode === 'subscreen' && Math.max(sw, sh) < 380) {{
      scale = Math.min(2.0, 380 / Math.max(sw, sh, 1));
    }}
    canvas.width = Math.max(64, Math.round(sw * scale));
    canvas.height = Math.max(64, Math.round(sh * scale));
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(rawVideo, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(async (blob) => {{
      try {{ if (blob) await fetch('/frame' + q, {{ method:'POST', headers:{{'Content-Type':'image/jpeg'}}, body:blob }}); }}
      catch {{}} finally {{ busy = false; }}
    }}, 'image/jpeg', captureMode === 'camera' ? 0.80 : 0.86);
  }}, 70);

  if (wantMic && stream.getAudioTracks().length > 0) {{
    try {{
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
      const srcNode = audioCtx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
      const proc = audioCtx.createScriptProcessor(4096, 1, 1);
      const gain = audioCtx.createGain(); gain.gain.value = 0;
      let buf = [];
      proc.onaudioprocess = (ev) => {{
        const inp = ev.inputBuffer.getChannelData(0);
        const ratio = (ev.inputBuffer.sampleRate || 48000) / 16000;
        for (let i = 0; i < Math.floor(inp.length / ratio); i++) buf.push(inp[Math.floor(i * ratio)]);
        while (buf.length >= 6400) {{
          const sl = buf.splice(0, 6400);
          const pcm = new Int16Array(6400);
          for (let i = 0; i < 6400; i++) {{ const c = Math.max(-1, Math.min(1, sl[i])); pcm[i] = c < 0 ? c * 32768 : c * 32767; }}
          fetch('/audio' + q, {{ method:'POST', headers:{{'Content-Type':'application/octet-stream'}}, body:pcm.buffer }}).catch(()=>{{}});
        }}
      }};
      srcNode.connect(proc); proc.connect(gain); gain.connect(audioCtx.destination);
    }} catch {{}}
  }}

  if (src === 'subscreen') {{
    enterRegionSelection();
  }} else {{
    exitRegionSelection();
  }}
}}

function stopLocalMedia() {{
  if (frameTimer) {{ clearInterval(frameTimer); frameTimer = null; }}
  if (audioCtx) {{ try {{ audioCtx.close(); }} catch {{}} audioCtx = null; }}
  if (stream) {{ stream.getTracks().forEach(t => t.stop()); stream = null; }}
  isSelectingRegion = false;
  cropLayer.classList.remove('open');
  cropBox.style.display = 'none';
  captureMode = null;
  cropRegion = null;
  syncModeUi();
}}

btnCam.onclick = () => startCapture('camera').catch(e => alert(e.message));
btnScreen.onclick = () => startCapture('screen').catch(e => alert(e.message));
btnSubScreen.onclick = () => startCapture('subscreen').catch(e => alert(e.message));
btnAdjustRegion.onclick = () => enterRegionSelection();
btnStop.onclick = async () => {{
  stopLocalMedia();
  await fetch('/stop' + q, {{ method:'POST' }}).catch(()=>{{}});
  document.getElementById('stressBadge').textContent = 'STOPPED';
}};

async function renamePerson(tid) {{
  const name = prompt('Enter name tag for ' + tid + ' (e.g. Tim, Alex):');
  if (!name) return;
  await fetch('/tags' + q, {{ method:'POST', headers:{{'Content-Type':'application/json'}}, body:JSON.stringify({{ tags: {{ [tid]: name.trim() }} }}) }});
}}

setInterval(async () => {{
  try {{
    const res = await fetch('/telemetry' + q);
    if (res.status === 410) {{ stopLocalMedia(); document.getElementById('stressBadge').textContent = 'STOPPED'; return; }}
    const data = await res.json();
    const m = data.metrics || {{}};
    if (m.heart_rate_bpm != null) document.getElementById('mBpm').textContent = Math.round(m.heart_rate_bpm) + ' BPM';
    if (m.stress_score != null) {{
      document.getElementById('mStress').textContent = Math.round(m.stress_score) + '/100';
      document.getElementById('stressBadge').textContent = (m.stress_state || 'LIVE').toUpperCase() + ' (' + Math.round(m.stress_score) + '/100)';
    }}
    if (m.gaze_direction) document.getElementById('mGaze').textContent = m.gaze_direction.replace(/_/g,' ');
    if (m.voice_state) document.getElementById('mVoice').textContent = m.voice_state.replace(/_/g,' ');
    if (m.blink_rate_per_min != null) document.getElementById('mEye').textContent = m.blink_rate_per_min.toFixed(0) + '/m';
    if (m.posture_state) document.getElementById('mPosture').textContent = m.posture_state;
    const parts = data.participants || [];
    document.getElementById('peopleList').innerHTML = parts.map(p =>
      `<div class="person"><span><strong>${{p.tag || p.track_id}}</strong> (${{p.track_id}}) • Stress ${{p.stress_score != null ? Math.round(p.stress_score)+'/100' : '--'}}</span><button onclick="renamePerson('${{p.track_id}}')">Tag</button></div>`
    ).join('');
  }} catch {{}}
}}, 750);
</script>
</body>
</html>
"""
