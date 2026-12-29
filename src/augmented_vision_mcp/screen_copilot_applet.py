"""Dual-Mode Live Screen Co-Pilot Applet (`realtime-vision-screen-copilot-applet`).

Consumes `event: screen_change` over SSE from `realtime-vision-mcp`'s TelemetryStreamHub,
calls Coordinator's local LLM (`/v1/serving/models/default/v1/chat/completions`) ONLY when
meaningful visual/OCR changes occur, and streams concise live commentary (`event: subtitle`
and `event: copilot_update`) to the browser-bound `video_footer` MCP App.
Also supports headless SmartPipes `POST /v1/process`.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import queue
import secrets
import sys
import threading
import time
from typing import Any
from urllib import parse as urllib_parse
from urllib import request as urllib_request

logging.basicConfig(
    level=logging.INFO,
    stream=sys.stderr,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("augmented_vision_mcp.screen_copilot_applet")


class ScreenCopilotAnalyzer:
    """Summarizes change-triggered screen events via Coordinator's local LLM."""

    def __init__(
        self,
        coordinator_url: str | None = None,
        llm_base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.coordinator_url = (
            coordinator_url or os.environ.get("YPIPE_COORDINATOR_URL", "http://127.0.0.1:12000")
        ).strip().rstrip("/")
        self.llm_base_url = (
            llm_base_url
            or os.environ.get("YPIPE_LLM_BASE_URL", "")
            or f"{self.coordinator_url}/v1/serving/models/default/v1"
        ).strip().rstrip("/")
        self.api_key = (api_key or os.environ.get("YPIPE_LLM_API_KEY", "")).strip()
        self.timeout_s = max(2.0, float(timeout_s))
        self._opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))

    def summarize_change(self, event: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        change_score = float(event.get("changeScore") or 0.0)
        ocr_delta = str(event.get("ocrDelta") or "").strip()
        ocr_text = str(event.get("ocrText") or "").strip()
        instruction = str(event.get("instruction") or "Summarize notable changes, metrics, or errors.").strip()
        regions = int(event.get("changedRegionCount") or 0)

        fallback_summary = (
            f"Visual change detected ({int(change_score * 100)}% delta across {regions} region(s))."
            + (f" New text: {ocr_delta[:180]}" if ocr_delta else "")
        )

        # Only call LLM if we have OCR text/delta (or explicit text payload)
        if not (ocr_delta or ocr_text):
            return {
                "summary": fallback_summary,
                "usedLlm": False,
                "latencyMs": int((time.monotonic() - t0) * 1000),
            }

        payload = {
            "model": "default",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a concise real-time Screen Co-Pilot. Summarize the new screen change in "
                        "1 short sentence (max 25 words), highlighting errors, metrics, or key updates."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"User goal: {instruction}\n"
                        f"Visual delta: {int(change_score * 100)}%\n"
                        f"Newly appeared OCR text:\n{(ocr_delta or ocr_text)[:800]}"
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": 64,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib_request.Request(
            f"{self.llm_base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                txt = ""
                if choices and isinstance(choices[0], dict):
                    txt = str((choices[0].get("message") or {}).get("content") or "").strip()
                if txt and not any(bad in txt for bad in ("```", "import ", "def ")):
                    return {
                        "summary": txt.splitlines()[0].strip(),
                        "usedLlm": True,
                        "latencyMs": int((time.monotonic() - t0) * 1000),
                    }
        except Exception:
            pass

        return {
            "summary": fallback_summary,
            "usedLlm": False,
            "latencyMs": int((time.monotonic() - t0) * 1000),
        }


class ScreenCopilotAppletRuntime:
    """Per-user isolated Screen Co-Pilot Applet HTTP + SSE server."""

    def __init__(
        self,
        analyzer: ScreenCopilotAnalyzer | None = None,
        applet_token: str | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.analyzer = analyzer or ScreenCopilotAnalyzer()
        self.applet_token = (
            applet_token if applet_token is not None else os.environ.get("YPIPE_APPLET_TOKEN", "").strip()
        )
        self.host = host
        self.requested_port = int(port)
        self._lock = threading.Lock()
        self._subscribers: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._next_sub_id = 1
        self._latest_event: dict[str, Any] | None = None
        self._bound_monitor_id: str | None = None
        self._upstream_stop: threading.Event | None = None
        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self.port: int = 0

    def is_authorized(self, auth_header: str | None, applet_header: str | None, query_token: str | None) -> bool:
        if not self.applet_token:
            return True
        if applet_header and secrets.compare_digest(applet_header.strip(), self.applet_token):
            return True
        if auth_header and auth_header.startswith("Bearer ") and secrets.compare_digest(auth_header[7:].strip(), self.applet_token):
            return True
        if query_token and secrets.compare_digest(query_token.strip(), self.applet_token):
            return True
        return False

    def handle_screen_change(self, event: dict[str, Any]) -> dict[str, Any]:
        res = self.analyzer.summarize_change(event)
        out = {
            "event": "subtitle",
            "copilotEvent": True,
            "monitorId": event.get("monitorId") or self._bound_monitor_id,
            "seq": event.get("seq", 1),
            "changeScore": event.get("changeScore", 0.0),
            "ocrDelta": event.get("ocrDelta", ""),
            "summary": res["summary"],
            "draftText": res["summary"],
            "committedText": "",
            "usedLlm": res["usedLlm"],
            "latencyMs": res["latencyMs"],
        }
        with self._lock:
            self._latest_event = out
            queues = list(self._subscribers.values())
        for q in queues:
            try:
                q.put_nowait(out)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(out)
                except Exception:
                    pass
        return out

    def bind_upstream_stream(
        self,
        upstream_sse_url: str,
        upstream_token: str | None = None,
        monitor_id: str | None = None,
    ) -> dict[str, Any]:
        url = (upstream_sse_url or "").strip()
        if not url:
            raise ValueError("upstreamSseUrl is required.")
        with self._lock:
            if self._upstream_stop is not None:
                self._upstream_stop.set()
            stop_evt = threading.Event()
            self._upstream_stop = stop_evt
            self._bound_monitor_id = monitor_id

        def _reader() -> None:
            opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
            headers = {"Accept": "text/event-stream"}
            if upstream_token:
                headers["Authorization"] = f"Bearer {upstream_token}"
            while not stop_evt.is_set():
                try:
                    req = urllib_request.Request(url, headers=headers, method="GET")
                    with opener.open(req, timeout=30.0) as resp:
                        current_event = "message"
                        data_lines: list[str] = []
                        for raw_line in resp:
                            if stop_evt.is_set():
                                break
                            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                            if not line:
                                if data_lines:
                                    raw_json = "\n".join(data_lines)
                                    data_lines = []
                                    if current_event in ("screen_change", "message"):
                                        try:
                                            parsed = json.loads(raw_json)
                                            if isinstance(parsed, dict) and parsed.get("event") == "screen_change":
                                                self.handle_screen_change(parsed)
                                        except Exception:
                                            pass
                                current_event = "message"
                                continue
                            if line.startswith("event:"):
                                current_event = line[6:].strip()
                            elif line.startswith("data:"):
                                data_lines.append(line[5:].lstrip())
                except Exception:
                    if not stop_evt.is_set():
                        stop_evt.wait(1.0)

        threading.Thread(target=_reader, name="screen-copilot-sse-reader", daemon=True).start()
        return {"status": "bound", "upstreamSseUrl": url, "monitorId": monitor_id}

    def start(self) -> int:
        rt = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> tuple[str, dict[str, list[str]], bool]:
                parsed = urllib_parse.urlparse(self.path)
                qs = urllib_parse.parse_qs(parsed.query)
                q_tok = (qs.get("token") or [None])[0]
                if not rt.is_authorized(self.headers.get("Authorization"), self.headers.get("X-YPipe-Applet-Token"), q_tok):
                    self._send_json(401, {"error": "unauthorized"})
                    return parsed.path, qs, False
                return parsed.path, qs, True

            def do_GET(self) -> None:  # noqa: N802
                path, _, ok = self._check_auth()
                if not ok:
                    return
                norm = path.rstrip("/") or "/"
                if norm == "/health":
                    self._send_json(200, {"status": "ok", "applet": "screen-copilot", "boundMonitorId": rt._bound_monitor_id})
                    return
                if norm == "/events":
                    with rt._lock:
                        sid = rt._next_sub_id
                        rt._next_sub_id += 1
                        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=32)
                        rt._subscribers[sid] = q
                        latest = rt._latest_event
                    if latest is not None:
                        q.put_nowait(latest)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        self.wfile.write(b": connected screen-copilot\n\n")
                        self.wfile.flush()
                        while True:
                            try:
                                ev = q.get(timeout=15.0)
                                chunk = f"event: subtitle\ndata: {json.dumps(ev)}\n\n".encode("utf-8")
                                self.wfile.write(chunk)
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with rt._lock:
                            rt._subscribers.pop(sid, None)
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                path, _, ok = self._check_auth()
                if not ok:
                    return
                norm = path.rstrip("/") or "/"
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(400, {"error": "invalid_json"})
                    return
                if norm == "/v1/bind-stream":
                    try:
                        res = rt.bind_upstream_stream(
                            upstream_sse_url=str(body.get("upstreamSseUrl") or ""),
                            upstream_token=body.get("upstreamToken"),
                            monitor_id=body.get("monitorId"),
                        )
                        self._send_json(200, res)
                    except Exception as exc:
                        self._send_json(400, {"error": str(exc)})
                    return
                if norm == "/v1/process":
                    self._send_json(200, rt.handle_screen_change(body if isinstance(body, dict) else {}))
                    return
                self._send_json(404, {"error": "not_found"})

        self._server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._server_thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._server_thread.start()
        return self.port

    def stop(self) -> None:
        if self._upstream_stop is not None:
            self._upstream_stop.set()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass


def main() -> None:
    port = int(os.environ.get("YPIPE_APPLET_PORT", "0") or "0")
    rt = ScreenCopilotAppletRuntime(port=port)
    bound_port = rt.start()
    logger.info("realtime-vision-screen-copilot-applet listening on http://127.0.0.1:%d", bound_port)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        rt.stop()


if __name__ == "__main__":
    main()
