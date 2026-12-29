"""Live Screen Co-Pilot — Change-Triggered Sub-Screen Watcher (Pure OpenCV + Optional RapidOCR, Apache-2.0).

Watches a cropped desktop region (`Part of Screen`), webcam, or video feed with near-zero CPU
overhead using fast grayscale structural diffing (MAD + normalized correlation). Only fires
`event: screen_change` on `TelemetryStreamHub` when meaningful visual changes occur, attaching:
- Normalized change score & bounding boxes of changed regions
- Optional Apache-2.0 RapidOCR extracted text & line-level diff (`ocrDelta`)
- Compact JPEG snapshot (`snapshotBase64`) for downstream local LLM/VLM commentary.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from typing import Any, Callable

import numpy as np

from augmented_vision_mcp.biometric_sentinel import (
    LatestFrameGrabber,
    apply_normalized_crop_bgr,
)
from augmented_vision_mcp.rppg_opencv import _open_opencv_capture, resolve_video_capture_target

logger = logging.getLogger("augmented_vision_mcp.screen_copilot")


class OptionalRapidOcr:
    """Optional Apache-2.0 RapidOCR wrapper (gracefully no-ops if not installed)."""

    def __init__(self) -> None:
        self._engine: Any | None = None
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            self._engine = RapidOCR()
            logger.info("Loaded optional Apache-2.0 RapidOCR engine for Screen Co-Pilot.")
        except Exception:
            self._engine = None

    @property
    def is_ready(self) -> bool:
        return self._engine is not None

    def extract_text(self, frame_bgr: np.ndarray) -> str:
        if self._engine is None or frame_bgr is None or frame_bgr.size == 0:
            return ""
        try:
            result, _ = self._engine(frame_bgr)
            if not result:
                return ""
            lines = [str(item[1]).strip() for item in result if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1]]
            return "\n".join(lines)[:2000]
        except Exception:
            return ""


def compute_structural_change(
    prev_gray_small: np.ndarray | None,
    cur_bgr: np.ndarray,
) -> tuple[float, np.ndarray, list[tuple[int, int, int, int]]]:
    """Computes normalized visual change score in [0..1] and changed bounding boxes."""
    import cv2

    h, w = cur_bgr.shape[:2]
    sw, sh = min(320, max(64, w)), min(180, max(48, h))
    gray = cv2.cvtColor(cv2.resize(cur_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    if prev_gray_small is None or prev_gray_small.shape != gray.shape:
        return 1.0, gray, [(0, 0, w, h)]

    diff = cv2.absdiff(prev_gray_small, gray)
    _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    changed_ratio = float(np.count_nonzero(thresh)) / float(max(1, thresh.size))
    mean_diff = float(np.mean(diff)) / 255.0
    score = min(1.0, 0.65 * changed_ratio + 0.35 * min(1.0, mean_diff * 4.0))

    boxes: list[tuple[int, int, int, int]] = []
    if score >= 0.01:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sx = float(w) / float(sw)
        sy = float(h) / float(sh)
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            if cv2.contourArea(cnt) < 25:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            boxes.append((int(bx * sx), int(by * sy), int(bw * sx), int(bh * sy)))
    return round(score, 4), gray, boxes


def _compute_ocr_delta(prev_text: str, cur_text: str) -> str:
    prev_lines = {ln.strip() for ln in (prev_text or "").splitlines() if ln.strip()}
    new_lines = [ln.strip() for ln in (cur_text or "").splitlines() if ln.strip() and ln.strip() not in prev_lines]
    return "\n".join(new_lines[:15])


def _draw_copilot_hud(
    frame_bgr: np.ndarray,
    change_score: float,
    boxes: list[tuple[int, int, int, int]],
    instruction: str,
    events_emitted: int,
) -> np.ndarray:
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    for bx, by, bw, bh in boxes:
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 215, 255), 2)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 32), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    label = f"SCREEN CO-PILOT  delta:{int(change_score * 100)}%  events:{events_emitted}"
    if instruction:
        label += f"  |  {instruction[:48]}"
    cv2.putText(canvas, label[:110], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (85, 230, 245), 1, cv2.LINE_AA)
    return canvas


def run_screen_copilot_stream(
    stream_url: str,
    stop_event: threading.Event,
    monitor_id: str,
    instruction: str = "Summarize notable changes, metrics, or errors as they appear.",
    change_threshold: float = 0.05,
    min_interval_ms: int = 1500,
    overlay_interval_ms: int = 100,
    on_overlay_jpeg: Callable[[bytes, int], None] | None = None,
    on_change_event: Callable[[dict[str, Any]], None] | None = None,
    get_crop_region: Callable[[], tuple[float, float, float, float] | None] | None = None,
) -> None:
    """Continuous change-triggered screen/sub-screen co-pilot loop."""
    import cv2

    target = resolve_video_capture_target(stream_url)
    cap = _open_opencv_capture(target)
    grabber = LatestFrameGrabber(cap, stop_event)
    ocr = OptionalRapidOcr()

    min_interval_s = max(0.4, float(min_interval_ms) / 1000.0)
    overlay_s = max(0.05, float(overlay_interval_ms) / 1000.0)
    last_grab_seq = 0
    last_overlay_wall = 0.0
    last_emit_wall = 0.0
    overlay_seq = 0
    no_frame_timeouts = 0
    prev_gray: np.ndarray | None = None
    prev_ocr = ""
    last_score = 0.0
    last_boxes: list[tuple[int, int, int, int]] = []
    events_emitted = 0

    try:
        while not stop_event.is_set():
            seq, t_s, frame, eof = grabber.wait_latest(last_grab_seq, timeout_s=1.0)
            if frame is None:
                no_frame_timeouts += 1
                if eof or no_frame_timeouts >= 12:
                    break
                continue
            no_frame_timeouts = 0
            last_grab_seq = seq

            if get_crop_region is not None:
                frame = apply_normalized_crop_bgr(frame, get_crop_region())

            score, cur_gray, boxes = compute_structural_change(prev_gray, frame)
            last_score = score
            last_boxes = boxes
            now_wall = time.monotonic()

            if (prev_gray is None or score >= change_threshold) and (now_wall - last_emit_wall) >= min_interval_s:
                prev_gray = cur_gray
                last_emit_wall = now_wall
                events_emitted += 1
                ocr_text = ocr.extract_text(frame) if ocr.is_ready else ""
                ocr_delta = _compute_ocr_delta(prev_ocr, ocr_text) if ocr_text else ""
                if ocr_text:
                    prev_ocr = ocr_text

                # Compact snapshot for UI / LLM context
                h, w = frame.shape[:2]
                snap_frame = frame
                if max(h, w) > 640:
                    sc = 640.0 / float(max(h, w))
                    snap_frame = cv2.resize(frame, (max(64, int(w * sc)), max(48, int(h * sc))), interpolation=cv2.INTER_AREA)
                ok_snap, snap_buf = cv2.imencode(".jpg", snap_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                snap_b64 = base64.b64encode(snap_buf.tobytes()).decode("ascii") if ok_snap else ""

                ev = {
                    "event": "screen_change",
                    "monitorId": monitor_id,
                    "mode": "screen_copilot",
                    "seq": events_emitted,
                    "t_s": round(t_s, 2),
                    "changeScore": score,
                    "changedRegionCount": len(boxes),
                    "changedRegions": [list(b) for b in boxes],
                    "ocrEnabled": ocr.is_ready,
                    "ocrText": ocr_text,
                    "ocrDelta": ocr_delta,
                    "instruction": instruction,
                    "snapshotBase64": snap_b64,
                }
                if on_change_event is not None:
                    on_change_event(ev)

            if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                overlay_seq += 1
                canvas = _draw_copilot_hud(frame, last_score, last_boxes, instruction, events_emitted)
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    on_overlay_jpeg(buf.tobytes(), overlay_seq)
    finally:
        stop_event.set()
        grabber.close_and_release()
