"""OpenCV + NumPy Remote Photoplethysmography (rPPG) and Real-Time Video Stream Analytics.

Implements illumination-robust Plane-Orthogonal-to-Skin (POS, Wang et al., IEEE TBME 2017)
chrominance pulse extraction over OpenCV Haar-cascade forehead + bilateral malar (cheek)
YCrCb skin-masked ROIs, uniform time-grid resampling for jittery network streams (RTSP/WHEP/MJPEG),
zero-padded Hann-windowed spectral estimation, Signal Quality Index (SQI / SNR), inter-beat
HRV (RMSSD), respiratory baseline modulation, scene motion/glare/QR diagnostics, and synthetic
physiological pulse video generation for deterministic headless verification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import math
import socket
import tempfile
import threading
import time
from typing import Any, Callable
import os
from urllib import request as urllib_request
from urllib.parse import parse_qs, urlparse
from urllib.request import url2pathname

import numpy as np

try:
    import cv2 as _eager_cv2  # Bootstrap cv2.abi3.so on the main thread to avoid worker-thread import races
except ImportError:
    _eager_cv2 = None


DEFAULT_UNIFORM_FPS = 30.0
MIN_PHYSIOLOGICAL_BPM = 42.0
MAX_PHYSIOLOGICAL_BPM = 210.0


@dataclass(frozen=True)
class RppgMeasurement:
    """Structured symbolic measurement produced from a video stream window."""

    heart_rate_bpm: float | None
    unit: str
    signal_quality: float
    snr_db: float
    hrv_rmssd_ms: float | None
    respiration_rate_brpm: float | None
    face_detected_ratio: float
    skin_pixel_ratio: float
    mean_luminance: float
    lighting_status: str
    frames_analyzed: int
    window_duration_s: float
    effective_fps: float
    algorithm: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": self.status,
            "unit": self.unit,
            "signal_quality": round(self.signal_quality, 3),
            "snr_db": round(self.snr_db, 2),
            "face_detected_ratio": round(self.face_detected_ratio, 3),
            "skin_pixel_ratio": round(self.skin_pixel_ratio, 3),
            "mean_luminance": round(self.mean_luminance, 1),
            "lighting_status": self.lighting_status,
            "frames_analyzed": self.frames_analyzed,
            "window_duration_s": round(self.window_duration_s, 2),
            "effective_fps": round(self.effective_fps, 2),
            "algorithm": self.algorithm,
        }
        if self.heart_rate_bpm is not None:
            payload["heart_rate_bpm"] = round(self.heart_rate_bpm, 1)
        else:
            payload["heart_rate_bpm"] = None
        if self.hrv_rmssd_ms is not None:
            payload["hrv_rmssd_ms"] = round(self.hrv_rmssd_ms, 1)
        if self.respiration_rate_brpm is not None:
            payload["respiration_rate_brpm"] = round(self.respiration_rate_brpm, 1)
        return payload


_FINITE_MEDIA_EXTENSIONS = (".webm", ".mp4", ".avi", ".mov", ".mkv", ".m4v", ".ogv")


def parse_stream_duration_hint(stream_url: str) -> float | None:
    """Extracts an optional ?duration_s=<float> query hint attached by browser MediaRecorder."""
    try:
        q = parse_qs(urlparse((stream_url or "").strip()).query)
        vals = q.get("duration_s")
        if vals:
            v = float(vals[0])
            if 1.0 <= v <= 120.0:
                return v
    except Exception:
        pass
    return None


def resolve_video_capture_target(stream_url: str) -> str:
    """Normalizes consented file://, /v1/chat/files/..., and network stream URIs for cv2.VideoCapture.

    Rejects bare nouns ('webcam', '0', '') so backend processes never silently open /dev/video0
    without browser-side user consent. Finite HTTP(S) media clip URLs (such as uploaded browser
    WebM/MP4 samples under /v1/chat/files/...) are materialized to a temporary local file so
    OpenCV reads container presentation timestamps (CAP_PROP_POS_MSEC) accurately.
    """
    cleaned = (stream_url or "").strip()
    if not cleaned or cleaned.lower() in ("0", "webcam", "camera", "local", "default") or cleaned.isdigit() or cleaned.lower().startswith("/dev/video"):
        raise ValueError(
            "Direct host camera access without an explicit consented stream URI is disabled. "
            "Provide a browser-consented media URI (e.g. /v1/chat/files/conversations/... or https://...)."
        )
    if cleaned.startswith(("/v1/chat/files/", "/v1/chat/streams/", "/v1/yagent/")):
        coord_base = os.environ.get("YPIPE_COORDINATOR_URL", "http://127.0.0.1:12000").rstrip("/")
        cleaned = f"{coord_base}{cleaned}"
    if cleaned.startswith("file://"):
        parsed = urlparse(cleaned)
        return url2pathname(parsed.path)
    if cleaned.startswith(("http://", "https://")):
        parsed = urlparse(cleaned)
        lower_path = (parsed.path or "").lower()
        is_finite_clip = (
            "/v1/chat/files/" in lower_path
            or "/v1/yagent/" in lower_path
            or lower_path.endswith(_FINITE_MEDIA_EXTENSIONS)
        )
        if is_finite_clip:
            suffix = Path(lower_path).suffix if Path(lower_path).suffix in _FINITE_MEDIA_EXTENSIONS else ".webm"
            tmp_dir = Path(tempfile.gettempdir()) / "ypipe_rppg_clips"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = tmp_dir / f"clip_{int(time.time() * 1000)}_{os.getpid()}{suffix}"
            opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
            req = urllib_request.Request(cleaned, method="GET")
            with opener.open(req, timeout=10.0) as resp:
                tmp_path.write_bytes(resp.read())
            return str(tmp_path)
    if "://" not in cleaned and not Path(cleaned).is_absolute():
        raise ValueError(f"Expected a valid stream URI, got '{cleaned}'.")
    return cleaned


class _HttpMjpegCapture:
    """Zero-latency multipart/x-mixed-replace MJPEG reader using native cv2.imdecode per frame.

    Unlike FFmpeg's cv2.VideoCapture MJPEG demuxer (which locks onto the initial frame's
    width/height and silently stretches subsequent frames if dimensions change mid-stream),
    decoding each JPEG independently preserves exact native aspect ratios whenever the user
    dynamically marks, resizes, or clears a screen crop region.
    """

    def __init__(self, resp: Any) -> None:
        self._resp = resp
        self._closed = False
        self._lock = threading.Lock()
        self._last_w = 0.0
        self._last_h = 0.0
        self._start_wall = time.monotonic()
        self._scan_buf = bytearray()

    def isOpened(self) -> bool:
        return not self._closed

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        import cv2

        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return self._last_w
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return self._last_h
        if prop_id == cv2.CAP_PROP_FPS:
            return 20.0
        if prop_id == cv2.CAP_PROP_POS_MSEC:
            return (time.monotonic() - self._start_wall) * 1000.0
        return 0.0

    def _read_exact(self, n: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = n
        consecutive_timeouts = 0
        while remaining > 0 and not self._closed:
            try:
                chunk = self._resp.read(remaining)
                if not chunk:
                    return None
                chunks.append(chunk)
                remaining -= len(chunk)
                consecutive_timeouts = 0
            except TimeoutError:
                consecutive_timeouts += 1
                if self._closed or consecutive_timeouts >= 16:
                    return None
            except OSError:
                return None
        return b"".join(chunks) if remaining == 0 else None

    def _read_jpeg_by_markers(self) -> bytes | None:
        consecutive_timeouts = 0
        while not self._closed:
            soi = self._scan_buf.find(b"\xff\xd8")
            if soi >= 0:
                if soi > 0:
                    del self._scan_buf[:soi]
                eoi = self._scan_buf.find(b"\xff\xd9", 2)
                if eoi >= 0:
                    jpg = bytes(self._scan_buf[: eoi + 2])
                    del self._scan_buf[: eoi + 2]
                    return jpg
            try:
                chunk = self._resp.read(8192)
                if not chunk:
                    return None
                self._scan_buf.extend(chunk)
                if len(self._scan_buf) > 8 * 1024 * 1024:
                    del self._scan_buf[:-1024 * 1024]
                consecutive_timeouts = 0
            except TimeoutError:
                consecutive_timeouts += 1
                if self._closed or consecutive_timeouts >= 16:
                    return None
            except OSError:
                return None
        return None

    def read(self) -> tuple[bool, np.ndarray | None]:
        import cv2

        consecutive_timeouts = 0
        while not self._closed:
            content_length: int | None = None
            saw_header = False
            while not self._closed:
                try:
                    line = self._resp.readline(4096)
                except TimeoutError:
                    consecutive_timeouts += 1
                    if self._closed or consecutive_timeouts >= 16:
                        return False, None
                    continue
                except OSError:
                    return False, None
                if not line:
                    return False, None
                consecutive_timeouts = 0
                stripped = line.strip()
                if not stripped:
                    if saw_header:
                        break
                    continue
                saw_header = True
                lower = stripped.lower()
                if lower.startswith(b"content-length:"):
                    try:
                        content_length = int(lower.split(b":", 1)[1].strip())
                    except ValueError:
                        content_length = None

            if self._closed:
                return False, None

            if content_length is not None and 0 < content_length <= 16 * 1024 * 1024:
                jpeg_bytes = self._read_exact(content_length)
            else:
                jpeg_bytes = self._read_jpeg_by_markers()

            if not jpeg_bytes:
                return False, None

            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None and frame.size > 0:
                self._last_h, self._last_w = float(frame.shape[0]), float(frame.shape[1])
                return True, frame
        return False, None

    def release(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            resp = self._resp
        try:
            fp = getattr(resp, "fp", None)
            raw = getattr(fp, "raw", None)
            sock = getattr(raw, "_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass
        except Exception:
            pass
        try:
            resp.close()
        except Exception:
            pass


def _try_open_http_mjpeg_capture(url: str) -> _HttpMjpegCapture | None:
    """Opens HTTP/HTTPS multipart/x-mixed-replace MJPEG streams natively via urllib + cv2.imdecode."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        opener = (
            urllib_request.build_opener(urllib_request.ProxyHandler({}))
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib_request.build_opener()
        )
        req = urllib_request.Request(
            url,
            headers={"Accept": "multipart/x-mixed-replace, image/jpeg, */*"},
            method="GET",
        )
        resp = opener.open(req, timeout=6.0)
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "multipart/x-mixed-replace" in ctype:
            try:
                fp = getattr(resp, "fp", None)
                raw = getattr(fp, "raw", None)
                sock = getattr(raw, "_sock", None)
                if sock is not None:
                    sock.settimeout(20.0)
            except Exception:
                pass
            return _HttpMjpegCapture(resp)
        resp.close()
    except Exception:
        return None
    return None


def _open_opencv_capture(target: int | str) -> Any:
    """Opens cv2.VideoCapture with native HTTP MJPEG support, Linux V4L2 preference, and auto-exposure warmup."""
    import sys
    import cv2

    if isinstance(target, str) and (target.startswith("http://") or target.startswith("https://")):
        mjpeg_cap = _try_open_http_mjpeg_capture(target)
        if mjpeg_cap is not None:
            return mjpeg_cap

    if isinstance(target, int):
        candidates = [target] + [idx for idx in (0, 1, 2) if idx != target]
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if sys.platform.startswith("linux") and hasattr(cv2, "CAP_V4L2") else [cv2.CAP_ANY]
        for cam_idx in candidates:
            for backend in backends:
                cap = cv2.VideoCapture(cam_idx, backend) if backend != cv2.CAP_ANY else cv2.VideoCapture(cam_idx)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640.0)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480.0)
                cap.set(cv2.CAP_PROP_FPS, 30.0)
                ok, test_frame = cap.read()
                if ok and test_frame is not None and test_frame.size > 0:
                    # Warm up 5 frames (~160ms) so USB webcam auto-exposure stabilizes
                    for _ in range(5):
                        cap.read()
                    return cap
                cap.release()
        raise RuntimeError(f"OpenCV could not open local webcam (probed indices {candidates})")

    cap = cv2.VideoCapture(target)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video stream source: {target}")
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
    return cap


class LatestFrameGrabber:
    """Zero-backlog real-time frame reader for live network streams (MJPEG / RTSP / HTTP).

    Continuously drains OpenCV's underlying FFmpeg socket buffer on a dedicated reader thread
    so downstream vision/MediaPipe workers always process the newest live frame (0 ms queue lag)
    with true monotonic arrival timestamps and strictly increasing frame sequence numbers.
    """

    def __init__(self, cap: Any, stop_event: threading.Event) -> None:
        self._cap = cap
        self._stop_event = stop_event
        self._cond = threading.Condition()
        self._latest_frame: np.ndarray | None = None
        self._latest_t_s: float = 0.0
        self._seq: int = 0
        self._eof: bool = False
        self._wall_start = time.monotonic()
        self._thread = threading.Thread(target=self._reader_loop, name="rppg-latest-frame-grabber", daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if not self._stop_event.is_set():
                    logger.warning("LatestFrameGrabber reached EOF after %d frames.", self._seq)
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                break
            t_s = time.monotonic() - self._wall_start
            with self._cond:
                self._latest_frame = frame
                self._latest_t_s = t_s
                self._seq += 1
                self._cond.notify_all()

    def wait_latest(self, last_seq: int, timeout_s: float = 1.0) -> tuple[int, float, np.ndarray | None, bool]:
        with self._cond:
            if self._seq == last_seq and not self._eof and not self._stop_event.is_set():
                self._cond.wait(timeout=timeout_s)
            if self._seq == last_seq:
                return last_seq, self._latest_t_s, None, self._eof
            return self._seq, self._latest_t_s, self._latest_frame, self._eof

    def close_and_release(self, join_timeout_s: float = 2.0) -> None:
        """Signals reader thread to stop, waits for in-flight cap.read() to return, and safely releases VideoCapture."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=join_timeout_s)
        if not self._thread.is_alive():
            try:
                self._cap.release()
            except Exception:
                pass


def _flat_top_fft_bandpass(
    signal: np.ndarray,
    fs: float,
    low_hz: float = 0.72,
    high_hz: float = 3.10,
    transition_hz: float = 0.14,
) -> np.ndarray:
    """Zero-phase flat-top raised-cosine FFT bandpass filter (exact 0.00 dB ripple in [low_hz..high_hz]).

    Unlike short Hamming FIR filters (which attenuate resting 55-65 BPM by 3-6.5 dB and push
    estimates upward toward ~80 BPM), this frequency-domain mask preserves unity 0.00 dB gain
    across the entire cardiac passband while remaining safe for low-FPS webcams (6-15 FPS).
    """
    n = int(len(signal))
    if n < 8:
        return signal - float(np.mean(signal)) if n > 0 else signal.copy()

    nyq = 0.5 * fs
    f_lo = max(0.35, min(low_hz, nyq * 0.80))
    f_hi = max(f_lo + 0.15, min(high_hz, nyq * 0.94))
    trans_lo = min(transition_hz, max(0.05, f_lo - 0.25))
    trans_hi = min(transition_hz, max(0.05, nyq * 0.98 - f_hi))

    pad = min(n - 1, max(8, int(round(1.5 * fs))))
    x = np.asarray(signal, dtype=np.float64) - float(np.mean(signal))
    padded = np.pad(x, (pad, pad), mode="reflect")
    m = len(padded)

    freqs = np.fft.rfftfreq(m, d=1.0 / fs)
    mask = np.zeros_like(freqs, dtype=np.float64)

    pass_idx = (freqs >= f_lo) & (freqs <= f_hi)
    mask[pass_idx] = 1.0

    lo_start = max(0.0, f_lo - trans_lo)
    lo_ramp = (freqs > lo_start) & (freqs < f_lo)
    if np.any(lo_ramp):
        mask[lo_ramp] = 0.5 * (1.0 - np.cos(math.pi * (freqs[lo_ramp] - lo_start) / max(1e-6, f_lo - lo_start)))

    hi_end = min(nyq, f_hi + trans_hi)
    hi_ramp = (freqs > f_hi) & (freqs < hi_end)
    if np.any(hi_ramp):
        mask[hi_ramp] = 0.5 * (1.0 + np.cos(math.pi * (freqs[hi_ramp] - f_hi) / max(1e-6, hi_end - f_hi)))

    spec = np.fft.rfft(padded) * mask
    filtered = np.fft.irfft(spec, n=m)
    return filtered[pad : pad + n]


def filter_frozen_rgb_samples(
    rgb_trace: np.ndarray,
    timestamps_s: np.ndarray,
    freeze_eps: float = 0.012,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Removes consecutive duplicate RGB frames caused by lagging/frozen video-call tiles (Zoom/Meet/Teams).

    Returns:
        (unique_rgb_trace, unique_timestamps_s, unique_frame_ratio)
    """
    n = int(rgb_trace.shape[0])
    if n <= 2:
        return rgb_trace, timestamps_s, 1.0

    keep_idx = [0]
    for i in range(1, n):
        dt = float(timestamps_s[i] - timestamps_s[keep_idx[-1]])
        max_diff = float(np.max(np.abs(rgb_trace[i] - rgb_trace[keep_idx[-1]])))
        # Keep frame if pixels actually changed OR at least 0.35s elapsed (anchor point)
        if max_diff >= freeze_eps or dt >= 0.35:
            keep_idx.append(i)

    unique_ratio = float(len(keep_idx)) / float(n)
    return rgb_trace[keep_idx], timestamps_s[keep_idx], unique_ratio


def _trim_startup_ae_transient(
    rgb_trace: np.ndarray,
    timestamps_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Trims initial ~1.0s camera auto-exposure / auto-white-balance slew right after webcam turn-on."""
    if len(timestamps_s) < 42:
        return rgb_trace, timestamps_s
    t0 = float(timestamps_s[0])
    total_dur = float(timestamps_s[-1] - t0)
    if total_dur < 5.0:
        return rgb_trace, timestamps_s

    rel_t = timestamps_s - t0
    head_mask = rel_t <= 1.15
    tail_mask = rel_t > 1.35
    if int(np.count_nonzero(head_mask)) < 8 or int(np.count_nonzero(tail_mask)) < 32:
        return rgb_trace, timestamps_s

    head_diffs = np.linalg.norm(np.diff(rgb_trace[head_mask], axis=0), axis=1)
    tail_diffs = np.linalg.norm(np.diff(rgb_trace[tail_mask], axis=0), axis=1)
    head_drift = float(np.linalg.norm(rgb_trace[head_mask][-1] - rgb_trace[head_mask][0]))
    tail_std = max(0.35, float(np.median(tail_diffs)) * 4.0)

    if float(np.percentile(head_diffs, 85)) > 2.6 * max(0.15, float(np.percentile(tail_diffs, 85))) or head_drift > 3.2 * tail_std:
        keep = rel_t >= 1.05
        if int(np.count_nonzero(keep)) >= 32:
            return rgb_trace[keep], timestamps_s[keep]
    return rgb_trace, timestamps_s


def _compute_chrom_projection(rgb_u: np.ndarray, win_len: int) -> np.ndarray:
    """Computes de Haan & Jeanne (IEEE TBME 2013) CHROM pulse projection for consensus verification."""
    n_u = rgb_u.shape[0]
    bvp = np.zeros(n_u, dtype=np.float64)
    if n_u <= win_len:
        cn = rgb_u / np.mean(rgb_u, axis=0, keepdims=True)
        xs = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
        ys = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        alpha = float(np.std(xs) / (np.std(ys) + 1e-8))
        return xs - alpha * ys

    for start in range(0, n_u - win_len + 1):
        end = start + win_len
        seg = rgb_u[start:end]
        cn = seg / np.mean(seg, axis=0, keepdims=True)
        xs = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
        ys = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        alpha = float(np.std(xs) / (np.std(ys) + 1e-8))
        h = xs - alpha * ys
        bvp[start:end] += h - np.mean(h)
    return bvp


def compute_pos_bvp_signal(
    rgb_trace: np.ndarray,
    timestamps_s: np.ndarray,
    uniform_fps: float = DEFAULT_UNIFORM_FPS,
    pos_window_s: float = 2.0,
    low_hz: float = 0.72,
    high_hz: float = 3.10,
    source_fps: float | None = None,
) -> tuple[np.ndarray, float]:
    """Computes the Blood Volume Pulse (BVP) waveform via Plane-Orthogonal-to-Skin (POS).

    Uses a 2.0s sliding normalization window and a flat-top raised-cosine FFT bandpass
    (exact 0.00 dB gain across [45..180 BPM]) with automatic Nyquist clamping for low-FPS
    webcams (down to ~5-10 FPS) and uniform time-grid resampling for jittery MJPEG feeds.

    Args:
        rgb_trace: Array of shape (N, 3) containing spatial-mean [R, G, B] values per frame.
        timestamps_s: Monotonic timestamps in seconds of shape (N,).
        uniform_fps: Target uniform resampling rate in Hz to remove network jitter.
        pos_window_s: Sliding temporal normalization window length in seconds (2.0s covers resting HR).
        low_hz: Flat-passband lower edge in Hz (default 0.72 Hz = 43.2 BPM).
        high_hz: Flat-passband upper edge in Hz (automatically clamped below 0.44 * source_fps).
        source_fps: Effective native FPS of the input camera/stream (for Nyquist-safe clamping).

    Returns:
        Tuple of (detrended_bvp_signal, uniform_fps).
    """
    if rgb_trace.ndim != 2 or rgb_trace.shape[1] != 3:
        raise ValueError("rgb_trace must have shape (N, 3) in [R, G, B] order")
    n_raw = rgb_trace.shape[0]
    if n_raw < 16:
        raise ValueError(f"Insufficient frames for rPPG estimation ({n_raw} < 16)")

    t0 = float(timestamps_s[0])
    rel_t = np.asarray(timestamps_s, dtype=np.float64) - t0
    duration = float(rel_t[-1])
    if duration <= 0.5:
        raise ValueError(f"Observation window too short ({duration:.2f}s <= 0.50s)")

    # Enforce strictly non-decreasing timestamps prior to linear interpolation
    for i in range(1, len(rel_t)):
        if rel_t[i] <= rel_t[i - 1]:
            rel_t[i] = rel_t[i - 1] + 1e-4

    eff_src_fps = source_fps if (source_fps is not None and source_fps > 1.0) else ((n_raw - 1) / max(duration, 1e-3))
    eff_high_hz = min(high_hz, 0.44 * eff_src_fps, 0.45 * uniform_fps)
    eff_low_hz = min(low_hz, max(0.55, eff_high_hz - 0.35))

    n_uniform = max(32, int(round(duration * uniform_fps)) + 1)
    t_uniform = np.linspace(0.0, duration, n_uniform, dtype=np.float64)
    rgb_u = np.column_stack([
        np.interp(t_uniform, rel_t, rgb_trace[:, ch].astype(np.float64))
        for ch in range(3)
    ])

    # Guard against near-zero dark channels
    rgb_u = np.maximum(rgb_u, 1.0)
    mean_global = np.mean(rgb_u, axis=0, keepdims=True)
    rel_green_std = float(np.std(rgb_u[:, 1])) / max(1.0, float(mean_global[0, 1]))

    win_len = max(12, int(round(pos_window_s * uniform_fps)))
    bvp = np.zeros(n_uniform, dtype=np.float64)

    # Local 2.0s sliding-window POS normalization (Wang et al. 2017) cleanly spans full resting beats
    if n_uniform <= win_len:
        cn = rgb_u / mean_global
        s1 = cn[:, 1] - cn[:, 2]
        s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
        alpha = float(np.std(s1) / (np.std(s2) + 1e-8))
        bvp = s1 + alpha * s2
    else:
        for start in range(0, n_uniform - win_len + 1):
            end = start + win_len
            seg = rgb_u[start:end]
            cn = seg / np.mean(seg, axis=0, keepdims=True)
            s1 = cn[:, 1] - cn[:, 2]
            s2 = cn[:, 1] + cn[:, 2] - 2.0 * cn[:, 0]
            alpha = float(np.std(s1) / (np.std(s2) + 1e-8))
            h = s1 + alpha * s2
            bvp[start:end] += h - np.mean(h)

    # Zero-ripple flat-top FFT bandpass (0.00 dB across resting and active cardiac frequencies)
    clean_pos = _flat_top_fft_bandpass(bvp, fs=uniform_fps, low_hz=eff_low_hz, high_hz=eff_high_hz)

    # Companion CHROM projection filtered with identical flat passband for illumination resilience
    raw_chrom = _compute_chrom_projection(rgb_u, win_len)
    clean_chrom = _flat_top_fft_bandpass(raw_chrom, fs=uniform_fps, low_hz=eff_low_hz, high_hz=eff_high_hz)

    pos_std = float(np.std(clean_pos))
    chrom_std = float(np.std(clean_chrom))
    if pos_std > 1e-9:
        clean_pos = (clean_pos - np.mean(clean_pos)) / pos_std
    if chrom_std > 1e-9:
        clean_chrom = (clean_chrom - np.mean(clean_chrom)) / chrom_std
        corr = float(np.mean(clean_pos * clean_chrom))
        if abs(corr) >= 0.35:
            aligned_chrom = clean_chrom if corr >= 0 else -clean_chrom
            clean_bvp = 0.65 * clean_pos + 0.35 * aligned_chrom
        else:
            clean_bvp = clean_pos
    else:
        clean_bvp = clean_pos

    # Stationary-subject Green hemoglobin reinforcement (capped at 0.55 weight so POS+CHROM stays anchored)
    if rel_green_std < 0.014:
        g_centered = (rgb_u[:, 1] / max(1.0, float(mean_global[0, 1]))) - 1.0
        green_bp = _flat_top_fft_bandpass(g_centered, fs=uniform_fps, low_hz=eff_low_hz, high_hz=eff_high_hz)
        g_std = float(np.std(green_bp))
        b_std = float(np.std(clean_bvp))
        if g_std > 1e-9 and b_std > 1e-9:
            green_norm = (green_bp - np.mean(green_bp)) / g_std
            bvp_norm = (clean_bvp - np.mean(clean_bvp)) / b_std
            win_h = np.hanning(n_uniform)
            f_grid = np.fft.rfftfreq(2048, d=1.0 / uniform_fps)
            c_mask = (f_grid >= eff_low_hz) & (f_grid <= eff_high_hz)
            if np.any(c_mask):
                p_bvp = np.abs(np.fft.rfft(bvp_norm * win_h, n=2048)[c_mask]) ** 2
                p_grn = np.abs(np.fft.rfft(green_norm * win_h, n=2048)[c_mask]) ** 2
                prom_bvp = float(np.max(p_bvp) / (np.median(p_bvp) + 1e-12))
                prom_grn = float(np.max(p_grn) / (np.median(p_grn) + 1e-12))
                w_green = min(0.55, max(0.15, 0.55 * prom_grn / max(prom_bvp + prom_grn, 1e-9)))
                g_corr = float(np.mean(bvp_norm * green_norm))
                aligned_green = green_norm if g_corr >= 0 else -green_norm
                clean_bvp = (1.0 - w_green) * bvp_norm + w_green * aligned_green

    std_val = float(np.std(clean_bvp))
    if std_val > 1e-9:
        clean_bvp = (clean_bvp - np.mean(clean_bvp)) / std_val
    return clean_bvp, uniform_fps


def _autocorrelation_periodicity(bvp: np.ndarray, fs: float, freq_hz: float) -> float:
    """Evaluates normalized autocorrelation strength at lag T = 1 / freq_hz (true beat-to-beat periodicity)."""
    lag = int(round(fs / max(0.5, freq_hz)))
    if lag <= 2 or lag >= len(bvp) - 8:
        return 0.0
    best_r = -1.0
    for l in range(max(2, lag - 2), min(len(bvp) - 4, lag + 3)):
        a = bvp[:-l]
        b = bvp[l:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        r = float(np.dot(a, b)) / denom
        if r > best_r:
            best_r = r
    return max(0.0, best_r)


def estimate_vitals_from_rgb_trace(
    rgb_trace: np.ndarray,
    timestamps_s: np.ndarray,
    min_bpm: float = MIN_PHYSIOLOGICAL_BPM,
    max_bpm: float = MAX_PHYSIOLOGICAL_BPM,
    face_detected_ratio: float = 1.0,
    skin_pixel_ratio: float = 1.0,
    mean_luminance: float = 128.0,
    prev_bpm: float | None = None,
) -> tuple[RppgMeasurement, np.ndarray]:
    """Estimates heart rate (BPM), SNR/SQI, HRV RMSSD, and respiration rate from an RGB ROI trace."""
    raw_n_frames = int(rgb_trace.shape[0])
    if raw_n_frames >= 2:
        rgb_trace, timestamps_s = _trim_startup_ae_transient(rgb_trace, timestamps_s)
        rgb_unique, ts_unique, unique_ratio = filter_frozen_rgb_samples(rgb_trace, timestamps_s)
    else:
        rgb_unique, ts_unique, unique_ratio = rgb_trace, timestamps_s, 1.0

    n_frames = int(rgb_unique.shape[0])
    duration_s = float(ts_unique[-1] - ts_unique[0]) if n_frames >= 2 else 0.0
    eff_fps = (n_frames - 1) / duration_s if duration_s > 0 else 0.0

    lighting_status = "optimal"
    if mean_luminance < 38.0:
        lighting_status = "too_dark"
    elif mean_luminance > 242.0:
        lighting_status = "overexposed_glare"

    min_frames_needed = 16
    min_fps_needed = 4.5
    min_dur_needed = 2.8 if eff_fps < 8.0 else 1.8
    if n_frames < min_frames_needed or duration_s < min_dur_needed or eff_fps < min_fps_needed:
        status_code = "video_stream_frozen_or_lagging" if (raw_n_frames >= 20 and eff_fps < min_fps_needed) else "insufficient_window_frames"
        return (
            RppgMeasurement(
                heart_rate_bpm=None,
                unit="bpm",
                signal_quality=0.0,
                snr_db=-20.0,
                hrv_rmssd_ms=None,
                respiration_rate_brpm=None,
                face_detected_ratio=face_detected_ratio,
                skin_pixel_ratio=skin_pixel_ratio,
                mean_luminance=mean_luminance,
                lighting_status=lighting_status,
                frames_analyzed=n_frames,
                window_duration_s=duration_s,
                effective_fps=eff_fps,
                algorithm="POS_CHROM_FlatFFT_OpenCV",
                status=status_code,
            ),
            np.zeros(0, dtype=np.float64),
        )

    f_low = max(0.55, min_bpm / 60.0)
    f_high = min(DEFAULT_UNIFORM_FPS * 0.45, eff_fps * 0.44, max_bpm / 60.0)
    if f_high <= f_low + 0.15:
        f_high = min(DEFAULT_UNIFORM_FPS * 0.45, max(f_low + 0.25, eff_fps * 0.47))

    bvp, fs = compute_pos_bvp_signal(
        rgb_unique,
        ts_unique,
        uniform_fps=DEFAULT_UNIFORM_FPS,
        pos_window_s=2.0,
        low_hz=max(0.68, f_low),
        high_hz=f_high,
        source_fps=eff_fps,
    )
    n_u = len(bvp)

    # Zero-padded Hann-windowed rFFT for < 0.3 BPM bin resolution
    window = np.hanning(n_u)
    n_fft = max(4096, 1 << int(math.ceil(math.log2(n_u * 4))))
    spec = np.fft.rfft(bvp * window, n=n_fft)
    power = (np.abs(spec) ** 2) / max(1.0, float(np.sum(window**2)))
    freqs_hz = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    band_mask = (freqs_hz >= f_low) & (freqs_hz <= f_high)
    if not np.any(band_mask):
        raise ValueError(f"Empty cardiac frequency band [{min_bpm}, {max_bpm}] BPM")

    band_indices = np.flatnonzero(band_mask)
    p_band_max = float(np.max(power[band_indices]))
    # Flat-passband Harmonic Sum Spectrum (P(f0) + 0.30 * P(2*f0)) within true camera Nyquist (0.44 * eff_fps)
    scored_band = power[band_indices].copy()
    max_harm_idx = len(power) - 1
    nyq_safe_hz = min(fs * 0.45, eff_fps * 0.44)
    for pos_k, b_idx in enumerate(band_indices):
        ib = int(b_idx)
        p_val = float(power[ib])
        f_cand_bpm = float(freqs_hz[ib]) * 60.0
        is_local_max = (0 < ib < max_harm_idx) and (p_val >= float(power[ib - 1])) and (p_val >= float(power[ib + 1]))
        score_val = p_val
        if is_local_max and p_val >= 0.25 * p_band_max:
            idx_2f = ib * 2
            if idx_2f <= max_harm_idx and freqs_hz[idx_2f] <= nyq_safe_hz:
                lo2 = max(0, idx_2f - 2)
                hi2 = min(len(power), idx_2f + 3)
                score_val = p_val + 0.30 * float(np.max(power[lo2:hi2]))
        # Temporal continuity prior: gently reinforces the active cardiac ridge around prev_bpm
        if prev_bpm is not None and 40.0 <= prev_bpm <= 200.0:
            dist = (f_cand_bpm - prev_bpm) / 14.0
            score_val *= 1.0 + 0.32 * math.exp(-0.5 * dist * dist)
        scored_band[pos_k] = score_val
    local_peak_offset = int(np.argmax(scored_band))
    peak_idx = int(band_indices[local_peak_offset])

    def _interp_peak_hz(idx: int) -> float:
        if 0 < idx < len(power) - 1:
            y0 = math.log(float(power[idx - 1]) + 1e-12)
            y1 = math.log(float(power[idx]) + 1e-12)
            y2 = math.log(float(power[idx + 1]) + 1e-12)
            denom = 2.0 * (2.0 * y1 - y0 - y2)
            delta = (y2 - y0) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
            df = float(freqs_hz[1] - freqs_hz[0])
            return float(freqs_hz[idx]) + delta * df
        return float(freqs_hz[idx])

    f_peak_hz = _interp_peak_hz(peak_idx)

    # Guard against 2nd-harmonic doubling on resting pulses (e.g., 124 BPM locking instead of 62 BPM)
    if f_peak_hz > (105.0 / 60.0):
        f_half = 0.5 * f_peak_hz
        if (44.0 / 60.0) <= f_half <= (95.0 / 60.0) and f_half >= f_low:
            half_mask = np.abs(freqs_hz - f_half) <= 0.10
            if np.any(half_mask):
                half_indices = np.flatnonzero(half_mask)
                half_idx = int(half_indices[int(np.argmax(power[half_indices]))])
                if float(power[half_idx]) >= 0.48 * float(power[peak_idx]):
                    f_half_est = _interp_peak_hz(half_idx)
                    if _autocorrelation_periodicity(bvp, fs, f_half_est) >= 0.22:
                        peak_idx = half_idx
                        f_peak_hz = f_half_est

    # Disambiguate low-edge drift / sub-harmonic lock (< 54 BPM) vs true normal cardiac peak (56..135 BPM):
    # A genuine athletic ~48-55 BPM pulse has strong lag-T autocorrelation AND/OR a 2nd harmonic at 96-110 BPM;
    # residual slow sway/AWB drift lacks beat periodicity while the true cardiac peak in [58..135 BPM] is periodic.
    if f_peak_hz < (56.0 / 60.0):
        mid_mask = (freqs_hz >= (58.0 / 60.0)) & (freqs_hz <= min(f_high, 140.0 / 60.0))
        if np.any(mid_mask):
            mid_indices = np.flatnonzero(mid_mask)
            mid_idx = int(mid_indices[int(np.argmax(power[mid_indices]))])
            f_mid_hz = _interp_peak_hz(mid_idx)
            # Only compare if f_mid_hz is NOT simply the 2nd harmonic of a genuine slow pulse
            is_second_harmonic = abs(f_mid_hz - 2.0 * f_peak_hz) <= 0.11
            if not is_second_harmonic and float(power[mid_idx]) >= 0.38 * float(power[peak_idx]):
                acf_low = _autocorrelation_periodicity(bvp, fs, f_peak_hz)
                acf_mid = _autocorrelation_periodicity(bvp, fs, f_mid_hz)
                harm2_mask = np.abs(freqs_hz - 2.0 * f_peak_hz) <= 0.09
                harm2_ratio = (
                    float(np.max(power[harm2_mask])) / max(float(power[peak_idx]), 1e-12)
                    if np.any(harm2_mask)
                    else 0.0
                )
                if acf_mid > acf_low + 0.08 and harm2_ratio < 0.08:
                    peak_idx = mid_idx
                    f_peak_hz = f_mid_hz

    bpm = f_peak_hz * 60.0

    # Spectral SNR + Peak-to-Median Prominence (bandwidth-invariant for real indoor human ±0.4 gray-level pulses!)
    sig_mask = band_mask & (
        (np.abs(freqs_hz - f_peak_hz) <= 0.11) | (np.abs(freqs_hz - 2.0 * f_peak_hz) <= 0.12)
    )
    noise_mask = band_mask & (~sig_mask)
    p_sig = float(np.sum(power[sig_mask]))
    noise_bins = power[noise_mask]
    p_noise = float(np.sum(noise_bins)) + 1e-12
    snr_linear = p_sig / p_noise
    snr_db = 10.0 * math.log10(max(snr_linear, 1e-6))

    med_noise = float(np.median(noise_bins)) + 1e-12 if len(noise_bins) > 0 else 1e-12
    prominence_db = 10.0 * math.log10(max(float(power[peak_idx]) / med_noise, 1e-6))

    acf_periodicity = _autocorrelation_periodicity(bvp, fs, f_peak_hz)
    # Real indoor human webcam pulses have snr_db in [-5..+4 dB] and prominence_db in [+8..+18 dB]
    sqi_snr = 1.0 / (1.0 + math.exp(-0.42 * (snr_db + 3.6)))
    sqi_prom = 1.0 / (1.0 + math.exp(-0.45 * (prominence_db - 7.5)))
    sqi_acf = min(1.0, max(0.0, (acf_periodicity - 0.08) / 0.45))
    core_sqi = 0.42 * sqi_snr + 0.35 * sqi_prom + 0.23 * sqi_acf

    lag_penalty = min(1.0, max(0.45, unique_ratio / 0.65))
    lum_penalty = 0.72 if lighting_status != "optimal" else 1.0
    skin_factor = min(1.0, max(0.50, skin_pixel_ratio * 1.45))
    sqi = float(max(0.0, min(1.0, core_sqi * lag_penalty * lum_penalty * skin_factor)))

    hrv_rmssd_ms = _estimate_hrv_rmssd_ms(bvp, fs, f_peak_hz) if sqi >= 0.35 and duration_s >= 4.0 else None
    resp_brpm = _estimate_respiration_brpm(rgb_unique[:, 1], ts_unique, fs) if duration_s >= 5.0 else None

    status = "ok" if sqi >= 0.22 else "low_signal_quality"
    measurement = RppgMeasurement(
        heart_rate_bpm=bpm if sqi >= 0.16 else None,
        unit="bpm",
        signal_quality=sqi,
        snr_db=snr_db,
        hrv_rmssd_ms=hrv_rmssd_ms,
        respiration_rate_brpm=resp_brpm,
        face_detected_ratio=face_detected_ratio,
        skin_pixel_ratio=skin_pixel_ratio,
        mean_luminance=mean_luminance,
        lighting_status=lighting_status,
        frames_analyzed=n_frames,
        window_duration_s=duration_s,
        effective_fps=eff_fps,
        algorithm="POS_CHROM_FlatFFT_OpenCV",
        status=status,
    )
    return measurement, bvp


class HeartRateOutlierSmoother:
    """Physiological outlier gate, 7-point median filter, and slew-rate limiter for live rPPG BPM.

    Prevents impossible instant harmonic/noise jumps (e.g. 54 -> 120 -> 54 BPM in <1s) while smoothly
    tracking genuine physiological heart-rate changes and accepting sustained step shifts after 3 agreeing ticks.
    """

    def __init__(
        self,
        max_single_jump_bpm: float = 16.0,
        max_slew_per_tick_bpm: float = 4.5,
        confirm_step_ticks: int = 3,
    ) -> None:
        self.max_single_jump_bpm = max_single_jump_bpm
        self.max_slew_per_tick_bpm = max_slew_per_tick_bpm
        self.confirm_step_ticks = max(2, confirm_step_ticks)
        self.smoothed_bpm: float | None = None
        self._inliers: deque[float] = deque(maxlen=7)
        self._pending_step: list[float] = []

    def update(self, raw_bpm: float | None, sqi: float) -> float | None:
        if raw_bpm is None or not math.isfinite(raw_bpm) or sqi < 0.16:
            return self.smoothed_bpm

        val = float(raw_bpm)
        if self.smoothed_bpm is None:
            self._inliers.append(val)
            self.smoothed_bpm = val
            self._pending_step.clear()
            return self.smoothed_bpm

        jump = abs(val - self.smoothed_bpm)
        if jump > self.max_single_jump_bpm:
            # Reject single/double-tick harmonic or motion outliers; only accept a large step
            # if confirm_step_ticks consecutive medium/high-SQI readings agree within +/-12 BPM
            if sqi >= 0.28:
                if self._pending_step and abs(val - float(np.median(self._pending_step))) <= 12.0:
                    self._pending_step.append(val)
                else:
                    self._pending_step = [val]
                if len(self._pending_step) >= self.confirm_step_ticks:
                    new_anchor = float(np.median(self._pending_step))
                    delta = max(-12.0, min(12.0, new_anchor - self.smoothed_bpm))
                    self.smoothed_bpm = self.smoothed_bpm + delta
                    self._inliers.clear()
                    self._inliers.append(self.smoothed_bpm)
                    self._pending_step.clear()
            return self.smoothed_bpm

        # Valid inlier within physiological band
        self._pending_step.clear()
        self._inliers.append(val)
        med = float(np.median(np.asarray(self._inliers, dtype=np.float64)))
        alpha = 0.34 if sqi >= 0.42 else 0.18
        target = alpha * med + (1.0 - alpha) * self.smoothed_bpm
        delta = max(-self.max_slew_per_tick_bpm, min(self.max_slew_per_tick_bpm, target - self.smoothed_bpm))
        self.smoothed_bpm = self.smoothed_bpm + delta
        return self.smoothed_bpm


def _estimate_hrv_rmssd_ms(bvp: np.ndarray, fs: float, f_peak_hz: float) -> float | None:
    expected_period_samples = fs / max(0.6, f_peak_hz)
    min_dist = max(4, int(round(0.62 * expected_period_samples)))
    peaks: list[int] = []
    for i in range(1, len(bvp) - 1):
        if bvp[i] > 0.15 and bvp[i] >= bvp[i - 1] and bvp[i] > bvp[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
            elif bvp[i] > bvp[peaks[-1]]:
                peaks[-1] = i
    if len(peaks) < 4:
        return None
    ibis_ms = np.diff(np.asarray(peaks, dtype=np.float64)) * (1000.0 / fs)
    median_ibi = float(np.median(ibis_ms))
    valid_ibis = ibis_ms[np.abs(ibis_ms - median_ibi) <= 0.28 * median_ibi]
    if len(valid_ibis) < 3:
        return None
    succ_diffs = np.diff(valid_ibis)
    return float(np.sqrt(np.mean(succ_diffs**2)))


def _estimate_respiration_brpm(green_raw: np.ndarray, timestamps_s: np.ndarray, fs: float) -> float | None:
    rel_t = np.asarray(timestamps_s, dtype=np.float64) - float(timestamps_s[0])
    dur = float(rel_t[-1])
    if dur < 5.0:
        return None
    t_u = np.linspace(0.0, dur, max(64, int(round(dur * fs)) + 1))
    g_u = np.interp(t_u, rel_t, green_raw.astype(np.float64))
    g_u = g_u - np.mean(g_u)
    win = np.hanning(len(g_u))
    spec = np.fft.rfft(g_u * win, n=4096)
    freqs = np.fft.rfftfreq(4096, d=1.0 / fs)
    mask = (freqs >= 0.13) & (freqs <= 0.45)
    if not np.any(mask):
        return None
    idx = np.flatnonzero(mask)
    best = int(idx[int(np.argmax(np.abs(spec[idx]) ** 2))])
    return float(freqs[best] * 60.0)


def _is_skin_face_candidate(frame_bgr: np.ndarray, x: float, y: float, w: float, h: float) -> tuple[bool, float]:
    """Rejects non-skin Haar false positives (e.g. dark office chairs, wall frames) via YCrCb skin ratio."""
    import cv2

    h_img, w_img = frame_bgr.shape[:2]
    ix, iy, iw, ih = _clip_rect(x + 0.18 * w, y + 0.12 * h, 0.64 * w, 0.72 * h, w_img, h_img)
    if iw < 12 or ih < 12:
        return False, 0.0
    patch = frame_bgr[iy : iy + ih, ix : ix + iw]
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr_ch = ycrcb[:, :, 1]
    cb_ch = ycrcb[:, :, 2]
    mean_y = float(np.mean(y_ch))
    if mean_y < 36.0 or mean_y > 246.0:
        return False, 0.0
    mask = (y_ch > 36) & (y_ch < 246) & (cr_ch >= 130) & (cr_ch <= 180) & (cb_ch >= 75) & (cb_ch <= 132)
    ratio = float(np.count_nonzero(mask)) / float(max(1, patch.shape[0] * patch.shape[1]))
    return ratio >= 0.16, ratio


class _MediaPipeSingleFaceTracker:
    """Glasses-tolerant, head-tilt-tolerant MediaPipe FaceLandmarker tracker for rppg_opencv live streams."""

    _FOREHEAD_IDX = (151, 9, 107, 336, 108, 337, 69, 299)
    _LEFT_CHEEK_IDX = (118, 119, 120, 50, 101, 36)
    _RIGHT_CHEEK_IDX = (347, 348, 349, 280, 330, 266)

    def __init__(self) -> None:
        self._landmarker: Any | None = None
        self._mp: Any | None = None
        self._last_ts_ms: int = 0
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            model_candidates = [
                Path(os.environ.get("YPIPE_MEDIAPIPE_CACHE_DIR", "")) / "face_landmarker.task"
                if os.environ.get("YPIPE_MEDIAPIPE_CACHE_DIR")
                else None,
                Path(tempfile.gettempdir()) / "ypipe_mediapipe_models" / "face_landmarker.task",
                Path(__file__).resolve().parent.parent.parent / ".cache" / "mediapipe" / "face_landmarker.task",
            ]
            model_path = next((p for p in model_candidates if p is not None and p.exists() and p.stat().st_size > 100_000), None)
            if model_path is not None:
                self._landmarker = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(model_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_faces=1,
                        min_face_detection_confidence=0.30,
                        min_face_presence_confidence=0.30,
                        min_tracking_confidence=0.30,
                        output_face_blendshapes=False,
                    )
                )
                self._mp = mp
        except Exception:
            self._landmarker = None

    @property
    def available(self) -> bool:
        return self._landmarker is not None and self._mp is not None

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def detect_face_and_rois(
        self,
        frame_bgr: np.ndarray,
        t_s: float,
    ) -> tuple[tuple[float, float, float, float] | None, list[tuple[int, int, int, int]]]:
        import cv2

        if not self.available:
            return None, []
        h_img, w_img = frame_bgr.shape[:2]
        ts_ms = max(self._last_ts_ms + 1, int(round(t_s * 1000.0)))
        self._last_ts_ms = ts_ms
        rgb_img = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_img)
        res = self._landmarker.detect_for_video(mp_img, ts_ms)
        if not res.face_landmarks:
            return None, []
        lms = res.face_landmarks[0]
        xs = [float(p.x) * w_img for p in lms]
        ys = [float(p.y) * h_img for p in lms]
        x0, x1 = max(0.0, min(xs)), min(float(w_img), max(xs))
        y0, y1 = max(0.0, min(ys)), min(float(h_img), max(ys))
        face_box = (x0, y0, max(16.0, x1 - x0), max(16.0, y1 - y0))

        def _box_from_idx(indices: tuple[int, ...]) -> tuple[int, int, int, int]:
            pxs = [float(lms[i].x) * w_img for i in indices if i < len(lms)]
            pys = [float(lms[i].y) * h_img for i in indices if i < len(lms)]
            if not pxs or not pys:
                return _clip_rect(x0 + 0.25 * face_box[2], y0 + 0.12 * face_box[3], 0.50 * face_box[2], 0.18 * face_box[3], w_img, h_img)
            return _clip_rect(min(pxs), min(pys), max(6.0, max(pxs) - min(pxs)), max(6.0, max(pys) - min(pys)), w_img, h_img)

        rois = [
            _box_from_idx(self._FOREHEAD_IDX),
            _box_from_idx(self._LEFT_CHEEK_IDX),
            _box_from_idx(self._RIGHT_CHEEK_IDX),
        ]
        return face_box, rois


def extract_skin_roi_rgb(
    frame_bgr: np.ndarray,
    face_cascade: Any | None,
    prev_face_box: tuple[float, float, float, float] | None,
    detect_face_this_frame: bool = True,
    override_face_box: tuple[float, float, float, float] | None = None,
    override_rois: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float] | None, bool, float, float, list[tuple[int, int, int, int]]]:
    """Extracts mean [R, G, B] across forehead + bilateral malar skin ROIs using MediaPipe or skin-verified OpenCV."""
    import cv2

    h_img, w_img = frame_bgr.shape[:2]
    face_box = prev_face_box
    detected_now = False

    if override_face_box is not None:
        if prev_face_box is not None:
            alpha = 0.40
            face_box = tuple(
                alpha * override_face_box[k] + (1.0 - alpha) * prev_face_box[k] for k in range(4)
            )  # type: ignore[assignment]
        else:
            face_box = override_face_box
        detected_now = True
    elif face_cascade is not None and detect_face_this_frame:
        scale = min(1.0, 320.0 / float(max(w_img, 1)))
        small = (
            cv2.resize(frame_bgr, (max(32, int(w_img * scale)), max(32, int(h_img * scale))))
            if scale < 1.0
            else frame_bgr
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(36, 36))
        if len(faces) > 0:
            inv = 1.0 / scale
            # Filter out dark non-skin false positives (chairs, monitors) via YCrCb skin verification
            skin_verified: list[tuple[float, tuple[float, float, float, float]]] = []
            for b in faces:
                cand = (float(b[0]) * inv, float(b[1]) * inv, float(b[2]) * inv, float(b[3]) * inv)
                ok_skin, s_ratio = _is_skin_face_candidate(frame_bgr, *cand)
                if ok_skin:
                    skin_verified.append((s_ratio * cand[2] * cand[3], cand))
            if skin_verified:
                raw_box = max(skin_verified, key=lambda item: item[0])[1]
                if prev_face_box is not None:
                    alpha = 0.35
                    face_box = tuple(
                        alpha * raw_box[k] + (1.0 - alpha) * prev_face_box[k] for k in range(4)
                    )  # type: ignore[assignment]
                else:
                    face_box = raw_box
                detected_now = True
    elif face_box is not None:
        detected_now = True

    roi_rects: list[tuple[int, int, int, int]] = []
    if override_rois:
        roi_rects = list(override_rois)
    elif face_box is not None:
        x, y, w, h = face_box
        # 1. Forehead ROI (avoids eyebrows/hairline)
        roi_rects.append(_clip_rect(x + 0.25 * w, y + 0.09 * h, 0.50 * w, 0.19 * h, w_img, h_img))
        # 2. Left & right malar (cheek) ROIs (avoids eyes & mouth motion)
        roi_rects.append(_clip_rect(x + 0.16 * w, y + 0.52 * h, 0.22 * w, 0.20 * h, w_img, h_img))
        roi_rects.append(_clip_rect(x + 0.62 * w, y + 0.52 * h, 0.22 * w, 0.20 * h, w_img, h_img))
    else:
        # Close-up skin / forehead / fingertip fallback ROI (center 45% of frame)
        roi_rects.append(_clip_rect(0.275 * w_img, 0.225 * h_img, 0.45 * w_img, 0.55 * h_img, w_img, h_img))

    bgr_means: list[np.ndarray] = []
    total_pixels = 0
    skin_pixels = 0
    lum_values: list[float] = []

    for rx, ry, rw, rh in roi_rects:
        if rw <= 1 or rh <= 1:
            continue
        patch = frame_bgr[ry : ry + rh, rx : rx + rw]
        ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        y_ch = ycrcb[:, :, 0]
        cr_ch = ycrcb[:, :, 1]
        cb_ch = ycrcb[:, :, 2]
        lum_values.append(float(np.mean(y_ch)))

        mask = (y_ch > 30) & (y_ch < 248) & (cr_ch >= 130) & (cr_ch <= 180) & (cb_ch >= 75) & (cb_ch <= 132)
        n_pix = patch.shape[0] * patch.shape[1]
        n_skin = int(np.count_nonzero(mask))
        total_pixels += n_pix
        skin_pixels += n_skin

        if n_skin >= max(12, int(0.15 * n_pix)):
            selected = patch[mask]
        else:
            selected = patch.reshape(-1, 3)
        bgr_means.append(np.mean(selected.astype(np.float64), axis=0))

    if not bgr_means:
        mean_bgr = np.mean(frame_bgr.reshape(-1, 3).astype(np.float64), axis=0)
        mean_lum = float(np.mean(mean_bgr))
        skin_ratio = 0.5
    else:
        mean_bgr = np.mean(np.vstack(bgr_means), axis=0)
        mean_lum = float(np.mean(lum_values)) if lum_values else float(np.mean(mean_bgr))
        skin_ratio = float(skin_pixels) / float(max(total_pixels, 1)) if total_pixels > 0 else 0.5

    rgb = np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64)
    return rgb, face_box, detected_now, max(skin_ratio, 0.25 if face_box is None else skin_ratio), mean_lum, roi_rects


def _clip_rect(x: float, y: float, w: float, h: float, max_w: int, max_h: int) -> tuple[int, int, int, int]:
    ix = max(0, min(max_w - 2, int(round(x))))
    iy = max(0, min(max_h - 2, int(round(y))))
    iw = max(2, min(max_w - ix, int(round(w))))
    ih = max(2, min(max_h - iy, int(round(h))))
    return ix, iy, iw, ih


def extract_background_ref_rgb(
    frame_bgr: np.ndarray,
    exclude_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray | None:
    """Samples non-skin upper-corner background patches to cancel global webcam AWB and monitor glow."""
    h_img, w_img = frame_bgr.shape[:2]
    cw = max(8, int(0.12 * w_img))
    ch = max(8, int(0.14 * h_img))
    corners = [
        (0, 0, cw, ch),
        (max(0, w_img - cw), 0, cw, ch),
    ]
    patches: list[np.ndarray] = []
    for cx, cy, pw, ph in corners:
        if exclude_box is not None:
            fx, fy, fw, fh = exclude_box
            # Skip corner if face overlaps it
            ix1, iy1 = max(cx, fx), max(cy, fy)
            ix2, iy2 = min(cx + pw, fx + fw), min(cy + ph, fy + fh)
            if max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) > 0.15 * pw * ph:
                continue
        patch = frame_bgr[cy : cy + ph, cx : cx + pw]
        if patch.size == 0:
            continue
        mean_bgr = np.mean(patch.reshape(-1, 3).astype(np.float64), axis=0)
        # Only use non-saturated, non-pitch-black background reference
        if 22.0 <= float(np.mean(mean_bgr)) <= 238.0:
            patches.append(np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64))
    if not patches:
        return None
    return np.mean(np.vstack(patches), axis=0)


def cancel_background_awb_drift(
    skin_rgb_trace: np.ndarray,
    bg_rgb_trace: list[np.ndarray | None],
) -> np.ndarray:
    """Normalizes out shared global camera auto-white-balance / monitor-glow RGB ratio fluctuations."""
    if len(bg_rgb_trace) != len(skin_rgb_trace) or len(skin_rgb_trace) < 16:
        return skin_rgb_trace
    valid_indices = [i for i, b in enumerate(bg_rgb_trace) if b is not None]
    if len(valid_indices) < int(0.75 * len(skin_rgb_trace)):
        return skin_rgb_trace

    bg_mat = np.zeros_like(skin_rgb_trace, dtype=np.float64)
    idx_arr = np.asarray(valid_indices, dtype=np.float64)
    all_idx = np.arange(len(skin_rgb_trace), dtype=np.float64)
    valid_bg = np.vstack([bg_rgb_trace[i] for i in valid_indices])  # type: ignore[misc]
    for ch in range(3):
        bg_mat[:, ch] = np.interp(all_idx, idx_arr, valid_bg[:, ch])

    bg_mean = np.maximum(np.mean(bg_mat, axis=0, keepdims=True), 12.0)
    # Smooth background reference (5-frame moving average) so background noise isn't injected into skin
    kernel = np.ones(5, dtype=np.float64) / 5.0
    bg_smooth = np.column_stack([
        np.convolve(np.pad(bg_mat[:, ch], (2, 2), mode="edge"), kernel, mode="valid")
        for ch in range(3)
    ])
    gain = np.clip(bg_mean / np.maximum(bg_smooth, 12.0), 0.93, 1.07)
    # Gentle 0.55 coupling removes global AWB hunting while preserving skin chrominance
    return skin_rgb_trace * (1.0 + 0.55 * (gain - 1.0))


def estimate_autonomic_stress_from_vitals(
    heart_rate_bpm: float | None,
    hrv_rmssd_ms: float | None,
    respiration_rate_brpm: float | None = None,
    baseline_bpm: float = 72.0,
) -> tuple[float | None, str]:
    """Computes continuous autonomic Stress Score (0-100) & state from HR (BPM), HRV (RMSSD), and respiration."""
    if heart_rate_bpm is None:
        return None, "acquiring"
    delta_bpm = max(0.0, heart_rate_bpm - min(baseline_bpm, 75.0))
    abs_excess = max(0.0, heart_rate_bpm - 82.0)
    hr_comp = min(54.0, 14.0 + delta_bpm * 1.45 + abs_excess * 0.90)

    hrv_comp = 0.0
    if hrv_rmssd_ms is not None:
        if hrv_rmssd_ms < 34.0:
            hrv_comp = min(32.0, (34.0 - hrv_rmssd_ms) * 1.25)
        elif hrv_rmssd_ms > 52.0:
            hrv_comp = -7.0

    resp_comp = 0.0
    if respiration_rate_brpm is not None and respiration_rate_brpm > 18.0:
        resp_comp = min(14.0, (respiration_rate_brpm - 18.0) * 1.6)

    score = round(max(6.0, min(100.0, hr_comp + hrv_comp + resp_comp)), 1)
    if score >= 70.0:
        state = "stressed"
    elif score >= 50.0:
        state = "elevated"
    elif score >= 30.0:
        state = "focused"
    else:
        state = "calm"
    return score, state


def measure_stream_rppg_opencv(
    stream_url: str,
    window_ms: int = 6000,
    min_bpm: float = MIN_PHYSIOLOGICAL_BPM,
    max_bpm: float = MAX_PHYSIOLOGICAL_BPM,
    annotate_frame_out: Path | None = None,
) -> tuple[RppgMeasurement, Path | None]:
    """Captures a video stream window with OpenCV and computes universal POS+CHROM rPPG heart rate & vitals."""
    import cv2

    window_ms = max(2000, min(30000, int(window_ms)))
    target_duration_s = window_ms / 1000.0
    duration_hint_s = parse_stream_duration_hint(stream_url)
    target = resolve_video_capture_target(stream_url)
    is_file_source = isinstance(target, str) and Path(target).exists()

    cap = _open_opencv_capture(target)
    stop_grab = threading.Event()
    grabber = LatestFrameGrabber(cap, stop_grab) if not is_file_source else None

    try:
        face_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            if Path(cascade_path).exists():
                fc = cv2.CascadeClassifier(cascade_path)
                if not fc.empty():
                    face_cascade = fc

        raw_cap_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        has_valid_header_fps = 5.0 <= raw_cap_fps <= 120.0
        src_fps = raw_cap_fps if has_valid_header_fps else 30.0

        rgb_samples: list[np.ndarray] = []
        bg_samples: list[np.ndarray | None] = []
        timestamps: list[float] = []
        pos_msec_valid_count = 0
        face_hits = 0
        skin_ratios: list[float] = []
        luminances: list[float] = []
        face_box: tuple[float, float, float, float] | None = None
        last_frame: np.ndarray | None = None
        last_rois: list[tuple[int, int, int, int]] = []

        frame_idx = 0
        last_seq = 0
        no_frame_timeouts = 0
        wall_deadline = time.monotonic() + target_duration_s + 4.0
        max_frames = int(round(target_duration_s * max(src_fps, 30.0))) + 90

        while frame_idx < max_frames:
            if not is_file_source and time.monotonic() > wall_deadline:
                break
            if grabber is not None:
                seq, t_s, frame, eof = grabber.wait_latest(last_seq, timeout_s=1.0)
                if frame is None:
                    no_frame_timeouts += 1
                    if eof or no_frame_timeouts >= 3:
                        break
                    continue
                no_frame_timeouts = 0
                last_seq = seq
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_msec > 0 and frame_idx > 0:
                    t_s = pos_msec / 1000.0
                    pos_msec_valid_count += 1
                else:
                    t_s = frame_idx / src_fps

            rgb, face_box, has_face, skin_r, lum, rois = extract_skin_roi_rgb(
                frame,
                face_cascade,
                face_box,
                detect_face_this_frame=(frame_idx % 3 == 0),
            )
            rgb_samples.append(rgb)
            bg_samples.append(extract_background_ref_rgb(frame, face_box))
            timestamps.append(t_s)
            if has_face:
                face_hits += 1
            skin_ratios.append(skin_r)
            luminances.append(lum)
            last_frame = frame
            last_rois = rois
            frame_idx += 1

            if not is_file_source and len(timestamps) >= 2 and (timestamps[-1] - timestamps[0]) >= target_duration_s:
                break
            if is_file_source and pos_msec_valid_count >= 5 and len(timestamps) >= 2 and (timestamps[-1] - timestamps[0]) >= target_duration_s + 1.5:
                break
    finally:
        if grabber is not None:
            grabber.close_and_release()
        else:
            stop_grab.set()
            cap.release()

    if not rgb_samples:
        raise RuntimeError(f"Zero video frames received from stream: {stream_url}")

    # Ground WebM variable-FPS timestamps when container header reported 1000fps and CAP_PROP_POS_MSEC was absent
    ts_arr = np.asarray(timestamps, dtype=np.float64)
    if is_file_source and not has_valid_header_fps and pos_msec_valid_count < max(3, len(timestamps) // 3):
        true_dur = duration_hint_s if duration_hint_s is not None else target_duration_s
        ts_arr = np.linspace(0.0, true_dur, len(rgb_samples), dtype=np.float64)

    rgb_arr = cancel_background_awb_drift(np.vstack(rgb_samples), bg_samples)
    measurement, bvp = estimate_vitals_from_rgb_trace(
        rgb_arr,
        ts_arr,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        face_detected_ratio=float(face_hits) / float(len(rgb_samples)),
        skin_pixel_ratio=float(np.mean(skin_ratios)) if skin_ratios else 0.0,
        mean_luminance=float(np.mean(luminances)) if luminances else 0.0,
    )

    saved_overlay: Path | None = None
    if annotate_frame_out is not None and last_frame is not None:
        saved_overlay = _render_rppg_overlay_image(
            last_frame, face_box, last_rois, bvp, measurement, annotate_frame_out
        )
    return measurement, saved_overlay


def _draw_rppg_hud_canvas(
    frame_bgr: np.ndarray,
    face_box: tuple[float, float, float, float] | None,
    rois: list[tuple[int, int, int, int]],
    bvp: np.ndarray,
    measurement: RppgMeasurement | None,
    warmup_elapsed_s: float = 0.0,
) -> np.ndarray:
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    if face_box is not None:
        fx, fy, fw, fh = [int(round(v)) for v in face_box]
        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), (255, 190, 40), 2)

    for rx, ry, rw, rh in rois:
        cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (60, 235, 100), 2)

    # Bottom HUD banner with live BVP pulse waveform sparkline
    hud_h = max(78, int(0.22 * h))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, h - hud_h), (w, h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    if measurement is not None and measurement.heart_rate_bpm is not None:
        s_score, s_state = estimate_autonomic_stress_from_vitals(
            measurement.heart_rate_bpm,
            measurement.hrv_rmssd_ms,
            measurement.respiration_rate_brpm,
        )
        stress_txt = f" | STRESS: {s_state.upper()} ({s_score:.0f}/100)" if s_score is not None else ""
        bpm_label = f"LIVE HR: {measurement.heart_rate_bpm:.1f} BPM{stress_txt}"
        meta_label = (
            f"SQI: {measurement.signal_quality:.2f} | HRV: {measurement.hrv_rmssd_ms or '--'} ms | {measurement.lighting_status}"
        )
    else:
        bpm_label = f"HR: acquiring ({warmup_elapsed_s:.1f}s)..."
        meta_label = "Align face in frame & hold steady"

    cv2.putText(canvas, bpm_label, (14, h - hud_h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80, 245, 130), 2)
    cv2.putText(canvas, meta_label, (14, h - hud_h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 225, 235), 1)

    if len(bvp) >= 16:
        tail = bvp[-min(len(bvp), 180) :]
        max_abs = max(float(np.max(np.abs(tail))), 1e-3)
        x0, x1 = int(0.46 * w), w - 16
        y_mid = h - int(0.46 * hud_h)
        amp = int(0.32 * hud_h)
        if x1 > x0 + 20:
            xs = np.linspace(x0, x1, len(tail)).astype(np.int32)
            ys = (y_mid - (tail / max_abs) * amp).astype(np.int32)
            pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], isClosed=False, color=(70, 240, 140), thickness=2, lineType=cv2.LINE_AA)
    return canvas


def _render_rppg_overlay_image(
    frame_bgr: np.ndarray,
    face_box: tuple[float, float, float, float] | None,
    rois: list[tuple[int, int, int, int]],
    bvp: np.ndarray,
    measurement: RppgMeasurement,
    output_path: Path,
) -> Path:
    import cv2

    canvas = _draw_rppg_hud_canvas(frame_bgr, face_box, rois, bvp, measurement)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)
    return output_path


def apply_normalized_crop_bgr(
    frame_bgr: np.ndarray,
    crop_region: tuple[float, float, float, float] | None,
) -> np.ndarray:
    """Crops a BGR frame using a normalized (x, y, width, height) rectangle in [0.0, 1.0]."""
    if crop_region is None or frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    rx, ry, rw, rh = crop_region
    if rx <= 0.001 and ry <= 0.001 and rw >= 0.999 and rh >= 0.999:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if h < 32 or w < 32:
        return frame_bgr
    x0 = max(0, min(w - 32, int(round(rx * w))))
    y0 = max(0, min(h - 32, int(round(ry * h))))
    cw = max(32, min(w - x0, int(round(rw * w))))
    ch = max(32, min(h - y0, int(round(rh * h))))
    if x0 == 0 and y0 == 0 and cw == w and ch == h:
        return frame_bgr
    return np.ascontiguousarray(frame_bgr[y0 : y0 + ch, x0 : x0 + cw])


def run_sliding_window_rppg_stream(
    stream_url: str,
    stop_event: threading.Event,
    window_ms: int = 7000,
    update_interval_ms: int = 800,
    overlay_interval_ms: int = 180,
    min_bpm: float = MIN_PHYSIOLOGICAL_BPM,
    max_bpm: float = MAX_PHYSIOLOGICAL_BPM,
    on_measurement: Callable[[RppgMeasurement, np.ndarray], None] | None = None,
    on_overlay_jpeg: Callable[[bytes], None] | None = None,
    get_crop_region: Callable[[], tuple[float, float, float, float] | None] | None = None,
) -> None:
    """Continuously streams frames from an MJPEG/RTSP/file source and computes sliding-window POS rPPG."""
    import cv2

    window_s = max(3.0, min(20.0, window_ms / 1000.0))
    update_s = max(0.35, update_interval_ms / 1000.0)
    overlay_s = max(0.10, overlay_interval_ms / 1000.0)

    target = resolve_video_capture_target(stream_url)
    is_file_source = isinstance(target, str) and Path(target).exists()

    cap = _open_opencv_capture(target)
    grabber = LatestFrameGrabber(cap, stop_event) if not is_file_source else None
    mp_tracker = _MediaPipeSingleFaceTracker()
    hr_smoother = HeartRateOutlierSmoother()
    try:
        face_cascade = None
        if not mp_tracker.available and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            if Path(cascade_path).exists():
                fc = cv2.CascadeClassifier(cascade_path)
                if not fc.empty():
                    face_cascade = fc

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (5.0 <= src_fps <= 120.0):
            src_fps = 30.0

        samples: deque[tuple[float, np.ndarray, np.ndarray | None, bool, float, float]] = deque()
        face_box: tuple[float, float, float, float] | None = None
        last_rois: list[tuple[int, int, int, int]] | None = None
        last_face_seen_t = -10.0
        latest_measurement: RppgMeasurement | None = None
        latest_bvp = np.zeros(0, dtype=np.float64)

        last_update_wall = 0.0
        last_overlay_wall = 0.0
        last_frame_shape: tuple[int, int] | None = None
        frame_idx = 0
        last_seq = 0
        no_frame_timeouts = 0

        while not stop_event.is_set():
            if grabber is not None:
                seq, t_s, frame, eof = grabber.wait_latest(last_seq, timeout_s=1.0)
                if frame is None:
                    no_frame_timeouts += 1
                    if eof or no_frame_timeouts >= 12:
                        break
                    continue
                no_frame_timeouts = 0
                last_seq = seq
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                t_s = (pos_msec / 1000.0) if pos_msec > 0 and frame_idx > 0 else (frame_idx / src_fps)

            if get_crop_region is not None:
                frame = apply_normalized_crop_bgr(frame, get_crop_region())
            cur_shape = (int(frame.shape[1]), int(frame.shape[0]))
            if last_frame_shape is not None and last_frame_shape != cur_shape:
                face_box = None
                last_rois = None
            last_frame_shape = cur_shape

            now_wall = time.monotonic()

            mp_box: tuple[float, float, float, float] | None = None
            mp_rois: list[tuple[int, int, int, int]] | None = None
            if mp_tracker.available:
                if (frame_idx % 2 == 0) or (face_box is None):
                    mp_box, det_rois = mp_tracker.detect_face_and_rois(frame, t_s)
                    if mp_box is not None:
                        last_face_seen_t = t_s
                        last_rois = det_rois
                        mp_rois = det_rois
                    elif (t_s - last_face_seen_t) > 1.2:
                        face_box = None
                        last_rois = None
                else:
                    mp_rois = last_rois

            rgb, face_box, has_face, skin_r, lum, rois = extract_skin_roi_rgb(
                frame,
                face_cascade,
                face_box,
                detect_face_this_frame=(not mp_tracker.available) and ((frame_idx % 4 == 0) or (face_box is None)),
                override_face_box=mp_box,
                override_rois=mp_rois,
            )
            bg_rgb = extract_background_ref_rgb(frame, face_box)
            samples.append((t_s, rgb, bg_rgb, has_face, skin_r, lum))
            frame_idx += 1

            cutoff_t = t_s - window_s
            while len(samples) > 2 and samples[0][0] < cutoff_t:
                samples.popleft()

            span_s = (samples[-1][0] - samples[0][0]) if len(samples) >= 2 else 0.0

            if span_s >= 2.2 and len(samples) >= 25 and (now_wall - last_update_wall) >= update_s:
                last_update_wall = now_wall
                ts_arr = np.asarray([s[0] for s in samples], dtype=np.float64)
                raw_rgb_arr = np.vstack([s[1] for s in samples])
                bg_list = [s[2] for s in samples]
                rgb_arr = cancel_background_awb_drift(raw_rgb_arr, bg_list)
                face_ratio = float(sum(1 for s in samples if s[3])) / float(len(samples))
                skin_mean = float(np.mean([s[4] for s in samples]))
                lum_mean = float(np.mean([s[5] for s in samples]))

                raw_m, latest_bvp = estimate_vitals_from_rgb_trace(
                    rgb_arr,
                    ts_arr,
                    min_bpm=min_bpm,
                    max_bpm=max_bpm,
                    face_detected_ratio=face_ratio,
                    skin_pixel_ratio=skin_mean,
                    mean_luminance=lum_mean,
                    prev_bpm=hr_smoother.smoothed_bpm,
                )
                smoothed_hr = hr_smoother.update(raw_m.heart_rate_bpm, raw_m.signal_quality)
                latest_measurement = (
                    RppgMeasurement(
                        heart_rate_bpm=smoothed_hr,
                        unit=raw_m.unit,
                        signal_quality=raw_m.signal_quality,
                        snr_db=raw_m.snr_db,
                        hrv_rmssd_ms=raw_m.hrv_rmssd_ms,
                        respiration_rate_brpm=raw_m.respiration_rate_brpm,
                        face_detected_ratio=raw_m.face_detected_ratio,
                        skin_pixel_ratio=raw_m.skin_pixel_ratio,
                        mean_luminance=raw_m.mean_luminance,
                        lighting_status=raw_m.lighting_status,
                        frames_analyzed=raw_m.frames_analyzed,
                        window_duration_s=raw_m.window_duration_s,
                        effective_fps=raw_m.effective_fps,
                        algorithm=raw_m.algorithm,
                        status=raw_m.status,
                    )
                    if smoothed_hr is not None
                    else raw_m
                )
                if on_measurement is not None:
                    on_measurement(latest_measurement, latest_bvp)

            if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                canvas = _draw_rppg_hud_canvas(
                    frame,
                    face_box,
                    rois,
                    latest_bvp,
                    latest_measurement,
                    warmup_elapsed_s=span_s,
                )
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    on_overlay_jpeg(buf.tobytes())

            if is_file_source:
                stop_event.wait(1.0 / src_fps)
    finally:
        mp_tracker.close()
        if grabber is not None:
            grabber.close_and_release()
        else:
            cap.release()


def analyze_scene_window_opencv(
    stream_url: str,
    window_ms: int = 2500,
    motion_threshold: float = 0.03,
) -> dict[str, Any]:
    """Analyzes motion (MOG2 + optical flow), face count, lighting quality, and QR codes."""
    import cv2

    window_ms = max(500, min(15000, int(window_ms)))
    target = resolve_video_capture_target(stream_url)
    is_file = isinstance(target, str) and Path(target).exists()

    cap = _open_opencv_capture(target)

    try:
        face_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            fc = cv2.CascadeClassifier(cascade_path)
            if not fc.empty():
                face_cascade = fc
        mog2 = cv2.createBackgroundSubtractorMOG2(history=60, varThreshold=24, detectShadows=False)
        qr_detector = cv2.QRCodeDetector() if hasattr(cv2, "QRCodeDetector") else None

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not (5.0 <= src_fps <= 120.0):
            src_fps = 30.0

        motion_ratios: list[float] = []
        flow_magnitudes: list[float] = []
        luminances: list[float] = []
        max_faces = 0
        qr_codes: set[str] = set()
        prev_gray: np.ndarray | None = None
        resolution = "unknown"

        t0 = time.monotonic()
        idx = 0
        target_s = window_ms / 1000.0
        while idx < int(round(target_s * src_fps)) + 20:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            h, w = frame.shape[:2]
            resolution = f"{w}x{h}"
            small = cv2.resize(frame, (320, max(180, int(round(320 * h / max(w, 1))))))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            luminances.append(float(np.mean(gray)))

            fg = mog2.apply(small)
            if idx >= 2:
                motion_ratios.append(float(np.count_nonzero(fg > 127)) / float(fg.size))

            if prev_gray is not None and idx % 2 == 0:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 13, 2, 5, 1.1, 0)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                flow_magnitudes.append(float(np.mean(mag)))
            prev_gray = gray

            if idx % 5 == 0:
                if face_cascade is not None:
                    faces = face_cascade.detectMultiScale(gray, 1.15, 4, minSize=(28, 28))
                    max_faces = max(max_faces, len(faces))
                if qr_detector is not None:
                    try:
                        decoded, _, _ = qr_detector.detectAndDecode(frame)
                        if decoded:
                            qr_codes.add(decoded.strip())
                    except cv2.error:
                        pass

            idx += 1
            elapsed = (idx / src_fps) if is_file else (time.monotonic() - t0)
            if elapsed >= target_s:
                break
    finally:
        cap.release()

    mean_motion = float(np.mean(motion_ratios)) if motion_ratios else 0.0
    mean_flow = float(np.mean(flow_magnitudes)) if flow_magnitudes else 0.0
    mean_lum = float(np.mean(luminances)) if luminances else 0.0

    return {
        "frames_analyzed": idx,
        "resolution": resolution,
        "motion_detected": mean_motion >= motion_threshold,
        "motion_ratio": round(mean_motion, 4),
        "optical_flow_magnitude": round(mean_flow, 3),
        "face_count": max_faces,
        "mean_luminance": round(mean_lum, 1),
        "qr_codes": sorted(qr_codes),
    }


def generate_synthetic_pulse_video(
    target_bpm: float = 78.0,
    duration_s: float = 7.0,
    fps: float = 30.0,
    output_dir: Path | None = None,
) -> Path:
    """Synthesizes an uncompressed MJPG/AVI skin-tone test video carrying a known rPPG pulse wave.

    Uses uncompressed/high-SNR skin tone modulation (physiological RGB blood absorption weights
    R=0.32, G=1.00, B=0.52 + 2nd dicrotic harmonic + slow respiration & illumination drift) so
    the full OpenCV VideoCapture -> skin ROI -> POS -> FFT pipeline can be verified headlessly.
    """
    import cv2

    target_bpm = max(45.0, min(200.0, float(target_bpm)))
    duration_s = max(3.0, min(20.0, float(duration_s)))
    fps = max(15.0, min(60.0, float(fps)))

    base_dir = output_dir or (Path(tempfile.gettempdir()) / "ypipe_rppg_synthetic")
    base_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_dir / f"synthetic_rppg_{int(round(target_bpm))}bpm_{int(time.time() * 1000)}.avi"

    w, h = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV VideoWriter failed to create {out_path}")

    try:
        n_frames = int(round(duration_s * fps))
        f_hr = target_bpm / 60.0
        f_resp = 0.25  # 15 breaths/min

        # Base skin tone in RGB (falls squarely inside OpenCV YCrCb skin cluster Cr~150, Cb~108)
        base_r, base_g, base_b = 198.0, 152.0, 128.0
        rng = np.random.default_rng(42)

        for i in range(n_frames):
            t = i / fps
            # Physiological BVP wave (fundamental + dicrotic notch 2nd harmonic)
            pulse = math.sin(2.0 * math.pi * f_hr * t) + 0.22 * math.sin(4.0 * math.pi * f_hr * t + 0.6)
            # Specular illumination drift shared across all 3 channels (cancelled by POS!)
            illum = 1.0 + 0.025 * math.sin(2.0 * math.pi * 0.4 * t)
            resp = 0.9 * math.sin(2.0 * math.pi * f_resp * t)

            # Hemoglobin absorbs green strongly, blue moderately, red weakly (inverted reflection)
            r_val = (base_r - 1.05 * pulse - 0.3 * resp) * illum
            g_val = (base_g - 3.40 * pulse - 0.9 * resp) * illum
            b_val = (base_b - 1.75 * pulse - 0.4 * resp) * illum

            frame = np.full((h, w, 3), (28, 32, 36), dtype=np.uint8)
            skin_patch = np.empty((160, 180, 3), dtype=np.float64)
            skin_patch[:, :, 0] = b_val
            skin_patch[:, :, 1] = g_val
            skin_patch[:, :, 2] = r_val
            skin_patch += rng.normal(0.0, 0.35, size=skin_patch.shape)
            frame[40:200, 70:250] = np.clip(skin_patch, 0, 255).astype(np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    return out_path
