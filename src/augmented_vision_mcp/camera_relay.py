"""Local Loopback OpenCV Webcam -> HTTP MJPEG Stream Relay with Out-of-Band Session Tokens.

Allows an OS camera (cv2.VideoCapture(index)) to be exposed as a standard HTTP stream URI
(multipart/x-mixed-replace; mimeType='video/x-motion-jpeg') bound strictly to 127.0.0.1 so
downstream MCP tools and YPipe's CanonicalResourceRegistry consume a clean RFC 3986 URI
while vaulting the ephemeral ?token=... secret out-of-band in SecretResolverService.
"""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import secrets
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse


@dataclass
class ActiveCameraRelay:
    stream_id: str
    camera_index: int
    port: int
    token: str
    width: int
    height: int
    fps: int
    stop_event: threading.Event
    server: ThreadingHTTPServer
    latest_jpeg: bytes = b""
    frame_lock: threading.Lock = threading.Lock()
    last_access_s: float = 0.0

    @property
    def tokenized_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}/streams/{self.stream_id}.mjpg?token={self.token}"

    @property
    def clean_uri(self) -> str:
        return f"http://127.0.0.1:{self.port}/streams/{self.stream_id}.mjpg"


class CameraRelayManager:
    """Manages local loopback MJPEG camera relays with clean shutdown."""

    def __init__(self) -> None:
        self._relays: dict[str, ActiveCameraRelay] = {}
        self._lock = threading.Lock()

    def open_camera_relay(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        require_token: bool = True,
    ) -> dict[str, Any]:
        import cv2

        stream_id = f"cam{camera_index}_{secrets.token_hex(4)}"
        token = secrets.token_urlsafe(24) if require_token else ""

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open local camera index {camera_index}")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, float(fps))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            raise RuntimeError(f"Camera {camera_index} opened but delivered no video frames")

        actual_h, actual_w = first_frame.shape[:2]
        ok_enc, first_buf = cv2.imencode(".jpg", first_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_enc:
            cap.release()
            raise RuntimeError("OpenCV failed to encode JPEG frame")

        stop_event = threading.Event()
        relay_holder: dict[str, ActiveCameraRelay] = {}

        class MjpegHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return  # Never write HTTP logs to stdout (reserved for MCP stdio JSON-RPC)

            def do_GET(self) -> None:  # noqa: N802
                relay = relay_holder.get("instance")
                if relay is None:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                parsed = urlparse(self.path)
                if parsed.path != f"/streams/{relay.stream_id}.mjpg":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if relay.token:
                    qs_token = parse_qs(parsed.query).get("token", [""])[0]
                    auth = self.headers.get("Authorization", "")
                    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                    if not (
                        (qs_token and secrets.compare_digest(qs_token, relay.token))
                        or (bearer and secrets.compare_digest(bearer, relay.token))
                    ):
                        self.send_error(HTTPStatus.UNAUTHORIZED)
                        return

                self.send_response(HTTPStatus.OK)
                self.send_header("Cache-Control", "no-store, private")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                interval_s = 1.0 / max(5.0, float(relay.fps))
                try:
                    while not relay.stop_event.is_set():
                        relay.last_access_s = time.monotonic()
                        with relay.frame_lock:
                            jpg = relay.latest_jpeg
                        if jpg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                            self.wfile.flush()
                        time.sleep(interval_s)
                except (BrokenPipeError, ConnectionResetError):
                    return

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), MjpegHandler)
        port = int(httpd.server_address[1])
        relay = ActiveCameraRelay(
            stream_id=stream_id,
            camera_index=camera_index,
            port=port,
            token=token,
            width=actual_w,
            height=actual_h,
            fps=fps,
            stop_event=stop_event,
            server=httpd,
            latest_jpeg=first_buf.tobytes(),
            last_access_s=time.monotonic(),
        )
        relay_holder["instance"] = relay

        def capture_loop() -> None:
            interval_s = 1.0 / max(5.0, float(fps))
            try:
                while not stop_event.is_set():
                    ok_f, frm = cap.read()
                    if not ok_f or frm is None:
                        time.sleep(0.05)
                        continue
                    ok_j, enc = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    if ok_j:
                        with relay.frame_lock:
                            relay.latest_jpeg = enc.tobytes()
                    time.sleep(interval_s * 0.5)
            finally:
                cap.release()

        threading.Thread(target=capture_loop, name=f"opencv-cap-{stream_id}", daemon=True).start()
        threading.Thread(target=httpd.serve_forever, name=f"mjpeg-http-{stream_id}", daemon=True).start()

        with self._lock:
            self._relays[stream_id] = relay

        return {
            "streamId": stream_id,
            "streamUri": relay.tokenized_uri if token else relay.clean_uri,
            "mimeType": "video/x-motion-jpeg",
            "protocol": "https",
            "resolution": f"{actual_w}x{actual_h}",
            "fps": fps,
        }

    def close_camera_relay(self, stream_id: str) -> bool:
        with self._lock:
            relay = self._relays.pop(stream_id, None)
        if relay is None:
            return False
        relay.stop_event.set()
        relay.server.shutdown()
        relay.server.server_close()
        return True

    def close_all(self) -> None:
        with self._lock:
            ids = list(self._relays.keys())
        for sid in ids:
            self.close_camera_relay(sid)
