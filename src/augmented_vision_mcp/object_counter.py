"""Real-Time People & Vehicle Counter with Pure-NumPy ByteTrack & Drawable Tripwire (AGPL-3.0-only).

Supports two CPU-friendly detection tiers:
1. Optional Apache-2.0 ONNX Detector (YOLOX-Nano / YOLOX-S COCO-80 via `onnxruntime`):
   Detects `person`, `car`, `truck`, `bus`, `bicycle`, `motorcycle`, `cup`, `bottle`, etc.
   Configured via `OBJECT_DETECTOR_ONNX_MODEL` or `~/.cache/realtime-vision-mcp/models/detector/yolox_nano.onnx`.
2. Zero-Weight Classic OpenCV Fallback (instant out-of-the-box, 50+ FPS CPU):
   Combines `cv2.createBackgroundSubtractorMOG2` moving-object segmentation with aspect-ratio
   classification (person vs vehicle) so live tracking and tripwire counting work immediately
   with zero model downloads.

Includes a pure-NumPy ByteTrack-style multi-object tracker with persistent IDs, directional
virtual tripwire (`IN` / `OUT`) crossing detection, per-class tallies, and `TelemetryStreamHub`
`event: object_counts` streaming.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from augmented_vision_mcp.biometric_sentinel import (
    LatestFrameGrabber,
    apply_normalized_crop_bgr,
)
from augmented_vision_mcp.rppg_opencv import _open_opencv_capture, resolve_video_capture_target

logger = logging.getLogger("augmented_vision_mcp.object_counter")

DEFAULT_DETECTOR_CACHE_DIR = Path.home() / ".cache" / "realtime-vision-mcp" / "models" / "detector"

COCO_80_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

DEFAULT_COUNT_CLASSES: frozenset[str] = frozenset({"person", "car", "truck", "bus", "bicycle", "motorcycle"})

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (80, 230, 120),
    "car": (240, 185, 45),
    "truck": (60, 165, 255),
    "bus": (90, 120, 255),
    "bicycle": (235, 110, 220),
    "motorcycle": (190, 95, 255),
    "object": (210, 210, 80),
}


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    label: str
    score: float


@dataclass
class TrackedObject:
    track_id: int
    label: str
    bbox: tuple[float, float, float, float]
    score: float
    last_seen_t: float
    hits: int = 1
    missed: int = 0
    history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=24))
    crossed_directions: set[str] = field(default_factory=set)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, area_a + area_b - inter)


def _nms_detections(dets: list[Detection], iou_thresh: float = 0.45) -> list[Detection]:
    ordered = sorted(dets, key=lambda d: -d.score)
    kept: list[Detection] = []
    for d in ordered:
        if any(k.label == d.label and _bbox_iou(k.bbox, d.bbox) > iou_thresh for k in kept):
            continue
        kept.append(d)
    return kept


class OptionalYoloxOnnxDetector:
    """Optional Apache-2.0 YOLOX ONNX detector (CPU via onnxruntime)."""

    def __init__(self, model_path: str | None = None, conf_thresh: float = 0.35) -> None:
        explicit = (model_path or os.environ.get("OBJECT_DETECTOR_ONNX_MODEL", "")).strip()
        if not explicit:
            for candidate in ("yolox_nano.onnx", "yolox_s.onnx", "yolox_tiny.onnx"):
                p = DEFAULT_DETECTOR_CACHE_DIR / candidate
                if p.exists():
                    explicit = str(p)
                    break
        self._model_path = explicit
        self.conf_thresh = float(conf_thresh)
        self._session: Any | None = None
        self._input_hw: tuple[int, int] = (416, 416)
        self._input_name: str = ""
        if self._model_path:
            self._try_load()

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    def _try_load(self) -> None:
        p = Path(self._model_path)
        if not p.exists():
            return
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self._session = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
                self._input_hw = (int(shape[2]), int(shape[3]))
            logger.info("Loaded Apache-2.0 YOLOX ONNX detector from %s (%s)", p, self._input_hw)
        except Exception as exc:
            logger.warning("Could not load YOLOX ONNX detector (%s); using OpenCV fallback.", exc)
            self._session = None

    def detect(self, frame_bgr: np.ndarray, target_classes: set[str] | None = None) -> list[Detection]:
        import cv2

        if self._session is None or frame_bgr is None or frame_bgr.size == 0:
            return []
        ih, iw = self._input_hw
        h, w = frame_bgr.shape[:2]
        r = min(ih / float(h), iw / float(w))
        nh, nw = max(1, int(round(h * r))), max(1, int(round(w * r)))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.full((ih, iw, 3), 114, dtype=np.uint8)
        padded[:nh, :nw] = resized
        blob = padded.transpose(2, 0, 1)[None, ...].astype(np.float32)

        try:
            out = self._session.run(None, {self._input_name: blob})[0]
            preds = np.asarray(out, dtype=np.float32)
            if preds.ndim == 3:
                preds = preds[0]
            if preds.ndim != 2 or preds.shape[1] < 6:
                return []

            # Decode standard YOLOX grid outputs if raw stride layout
            n_anchors = preds.shape[0]
            expected_grid = sum((ih // s) * (iw // s) for s in (8, 16, 32))
            if n_anchors == expected_grid:
                grids = []
                expanded_strides = []
                for s in (8, 16, 32):
                    gh, gw = ih // s, iw // s
                    xv, yv = np.meshgrid(np.arange(gw), np.arange(gh))
                    g = np.stack((xv, yv), axis=2).reshape(-1, 2)
                    grids.append(g)
                    expanded_strides.append(np.full((gh * gw, 1), s, dtype=np.float32))
                grid_all = np.concatenate(grids, axis=0).astype(np.float32)
                stride_all = np.concatenate(expanded_strides, axis=0)
                preds = preds.copy()
                preds[:, :2] = (preds[:, :2] + grid_all) * stride_all
                preds[:, 2:4] = np.exp(np.clip(preds[:, 2:4], -10.0, 10.0)) * stride_all

            obj_conf = preds[:, 4]
            cls_scores = preds[:, 5:]
            cls_ids = np.argmax(cls_scores, axis=1)
            scores = obj_conf * cls_scores[np.arange(len(preds)), cls_ids]
            keep = scores >= self.conf_thresh
            dets: list[Detection] = []
            for row, cid, sc in zip(preds[keep], cls_ids[keep], scores[keep]):
                label = COCO_80_CLASSES[int(cid)] if 0 <= int(cid) < len(COCO_80_CLASSES) else "object"
                if target_classes and label not in target_classes:
                    continue
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1 = max(0.0, (cx - 0.5 * bw) / r)
                y1 = max(0.0, (cy - 0.5 * bh) / r)
                x2 = min(float(w), (cx + 0.5 * bw) / r)
                y2 = min(float(h), (cy + 0.5 * bh) / r)
                if (x2 - x1) >= 8.0 and (y2 - y1) >= 8.0:
                    dets.append(Detection(bbox=(x1, y1, x2, y2), label=label, score=float(sc)))
            return _nms_detections(dets, iou_thresh=0.45)
        except Exception as exc:
            logger.debug("YOLOX ONNX inference failed: %s", exc)
            return []


class OpenCvMotionBlobDetector:
    """Zero-weight OpenCV MOG2 motion + geometry detector for instant CPU people/vehicle counting."""

    def __init__(self, min_area_ratio: float = 0.0025) -> None:
        import cv2

        self._bg = cv2.createBackgroundSubtractorMOG2(history=240, varThreshold=32, detectShadows=True)
        self._min_area_ratio = float(min_area_ratio)
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._warmup = 0

    def detect(self, frame_bgr: np.ndarray, target_classes: set[str] | None = None) -> list[Detection]:
        import cv2

        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        fg = self._bg.apply(frame_bgr)
        self._warmup += 1
        if self._warmup < 4:
            return []

        # Strip MOG2 gray shadows (127) and clean noise
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        mask = cv2.dilate(mask, self._kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(320.0, float(h * w) * self._min_area_ratio)
        dets: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bh / max(1.0, float(bw))
            # Classify moving blobs cleanly without dropping square/angled silhouettes (aspect 0.95..1.35)
            if target_classes and "person" in target_classes and "car" not in target_classes:
                label = "person"
            elif target_classes and "car" in target_classes and "person" not in target_classes:
                label = "car"
            elif aspect >= 1.05:
                label = "person"
            else:
                label = "car"

            if target_classes and label not in target_classes:
                label = next(iter(target_classes))
            conf = min(0.95, 0.55 + min(0.4, area / float(h * w) * 6.0))
            dets.append(Detection(bbox=(float(x), float(y), float(x + bw), float(y + bh)), label=label, score=conf))
        return _nms_detections(dets, iou_thresh=0.45)


def _line_side(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)


def _segments_intersect(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> bool:
    def ccw(p1x: float, p1y: float, p2x: float, p2y: float, p3x: float, p3y: float) -> bool:
        return (p3y - p1y) * (p2x - p1x) > (p2y - p1y) * (p3x - p1x)
    return (
        ccw(ax, ay, cx, cy, dx, dy) != ccw(bx, by, cx, cy, dx, dy)
        and ccw(ax, ay, bx, by, cx, cy) != ccw(ax, ay, bx, by, dx, dy)
    )


class SimpleByteTracker:
    """Pure-NumPy ByteTrack-style multi-object tracker with persistent IDs & tripwire counting."""

    def __init__(
        self,
        max_coast_s: float = 1.4,
        iou_thresh: float = 0.25,
        tripwire: tuple[float, float, float, float] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.max_coast_s = float(max_coast_s)
        self.iou_thresh = float(iou_thresh)
        self._next_id = 1
        self._tracks: dict[int, TrackedObject] = {}
        self._tripwire = tripwire  # normalized (x1, y1, x2, y2) in [0..1]
        self._unique_seen_by_class: dict[str, set[int]] = {}
        self._tripwire_in_by_class: dict[str, int] = {}
        self._tripwire_out_by_class: dict[str, int] = {}
        self._recent_crossings: deque[dict[str, Any]] = deque(maxlen=40)

    def set_tripwire(self, line: tuple[float, float, float, float] | None) -> None:
        with self._lock:
            self._tripwire = line
            for tr in self._tracks.values():
                tr.crossed_directions.clear()

    def get_tripwire(self) -> tuple[float, float, float, float] | None:
        with self._lock:
            return self._tripwire

    def update(
        self,
        detections: list[Detection],
        t_s: float,
        frame_w: int,
        frame_h: int,
    ) -> dict[str, Any]:
        with self._lock:
            unmatched_dets = list(range(len(detections)))
            matched_track_ids: set[int] = set()

            # Stage 1: IoU + center-distance matching for active tracks
            track_list = list(self._tracks.values())
            pairs: list[tuple[float, int, int]] = []
            diag = max(1.0, math.hypot(frame_w, frame_h))
            for tr in track_list:
                tcx, tcy = tr.center
                for d_idx in unmatched_dets:
                    det = detections[d_idx]
                    iou = _bbox_iou(tr.bbox, det.bbox)
                    dcx = 0.5 * (det.bbox[0] + det.bbox[2])
                    dcy = 0.5 * (det.bbox[1] + det.bbox[3])
                    dist_norm = math.hypot(dcx - tcx, dcy - tcy) / diag
                    if iou >= self.iou_thresh or dist_norm <= 0.16:
                        score = iou * 2.0 + max(0.0, 0.30 - dist_norm)
                        if det.label == tr.label:
                            score += 0.25
                        pairs.append((score, tr.track_id, d_idx))

            pairs.sort(key=lambda item: -item[0])
            used_dets: set[int] = set()
            new_crossings: list[dict[str, Any]] = []

            for _, tid, d_idx in pairs:
                if tid in matched_track_ids or d_idx in used_dets:
                    continue
                matched_track_ids.add(tid)
                used_dets.add(d_idx)
                tr = self._tracks[tid]
                prev_center = tr.center
                det = detections[d_idx]
                tr.bbox = det.bbox
                tr.score = det.score
                tr.last_seen_t = t_s
                tr.hits += 1
                tr.missed = 0
                if det.label != "object":
                    tr.label = det.label
                cur_center = tr.center
                tr.history.append(cur_center)
                if tr.hits >= 2:
                    self._unique_seen_by_class.setdefault(tr.label, set()).add(tr.track_id)

                if self._tripwire is not None and tr.hits >= 2:
                    lx1 = self._tripwire[0] * frame_w
                    ly1 = self._tripwire[1] * frame_h
                    lx2 = self._tripwire[2] * frame_w
                    ly2 = self._tripwire[3] * frame_h
                    if _segments_intersect(
                        prev_center[0], prev_center[1], cur_center[0], cur_center[1],
                        lx1, ly1, lx2, ly2,
                    ):
                        s_prev = _line_side(prev_center[0], prev_center[1], lx1, ly1, lx2, ly2)
                        s_cur = _line_side(cur_center[0], cur_center[1], lx1, ly1, lx2, ly2)
                        direction = "in" if s_prev < s_cur else "out"
                        if direction not in tr.crossed_directions:
                            tr.crossed_directions.add(direction)
                            if direction == "in":
                                self._tripwire_in_by_class[tr.label] = self._tripwire_in_by_class.get(tr.label, 0) + 1
                            else:
                                self._tripwire_out_by_class[tr.label] = self._tripwire_out_by_class.get(tr.label, 0) + 1
                            ev = {
                                "trackId": tr.track_id,
                                "label": tr.label,
                                "direction": direction,
                                "t_s": round(t_s, 2),
                            }
                            self._recent_crossings.append(ev)
                            new_crossings.append(ev)

            # Spawn new tracks for unmatched detections
            for d_idx, det in enumerate(detections):
                if d_idx in used_dets:
                    continue
                tid = self._next_id
                self._next_id += 1
                tr = TrackedObject(
                    track_id=tid,
                    label=det.label,
                    bbox=det.bbox,
                    score=det.score,
                    last_seen_t=t_s,
                    hits=1,
                )
                tr.history.append(tr.center)
                self._tracks[tid] = tr

            # Expire stale tracks
            expired = [
                tid
                for tid, tr in self._tracks.items()
                if tid not in matched_track_ids and (t_s - tr.last_seen_t) > self.max_coast_s
            ]
            for tid in expired:
                del self._tracks[tid]

            active_tracks = [tr for tr in self._tracks.values() if tr.hits >= 2 or (t_s - tr.last_seen_t) < 0.2]
            active_by_class: dict[str, int] = {}
            for tr in active_tracks:
                active_by_class[tr.label] = active_by_class.get(tr.label, 0) + 1

            total_unique_by_class = {k: len(v) for k, v in self._unique_seen_by_class.items()}
            in_total = sum(self._tripwire_in_by_class.values())
            out_total = sum(self._tripwire_out_by_class.values())

            return {
                "activeCount": len(active_tracks),
                "activeByClass": active_by_class,
                "totalUniqueSeen": sum(total_unique_by_class.values()),
                "totalUniqueByClass": total_unique_by_class,
                "tripwire": (
                    {
                        "x1": round(self._tripwire[0], 4),
                        "y1": round(self._tripwire[1], 4),
                        "x2": round(self._tripwire[2], 4),
                        "y2": round(self._tripwire[3], 4),
                    }
                    if self._tripwire is not None
                    else None
                ),
                "tripwireIn": in_total,
                "tripwireOut": out_total,
                "tripwireInByClass": dict(self._tripwire_in_by_class),
                "tripwireOutByClass": dict(self._tripwire_out_by_class),
                "newCrossings": new_crossings,
                "tracks": [
                    {
                        "trackId": tr.track_id,
                        "label": tr.label,
                        "score": round(tr.score, 2),
                        "bbox": [round(v, 1) for v in tr.bbox],
                    }
                    for tr in active_tracks
                ],
                "_activeTrackObjects": active_tracks,
            }


def _draw_counter_hud(
    frame_bgr: np.ndarray,
    snapshot: dict[str, Any],
    backend_name: str,
) -> np.ndarray:
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    tracks: list[TrackedObject] = snapshot.get("_activeTrackObjects") or []

    # Draw tripwire line if configured
    tw = snapshot.get("tripwire")
    if isinstance(tw, dict):
        p1 = (int(round(tw["x1"] * w)), int(round(tw["y1"] * h)))
        p2 = (int(round(tw["x2"] * w)), int(round(tw["y2"] * h)))
        cv2.line(canvas, p1, p2, (0, 225, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, p1, 5, (0, 225, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 5, (0, 225, 255), -1, cv2.LINE_AA)
        mid = ((p1[0] + p2[0]) // 2, max(24, (p1[1] + p2[1]) // 2 - 10))
        cv2.putText(
            canvas,
            f"TRIPWIRE  IN:{snapshot.get('tripwireIn', 0)}  OUT:{snapshot.get('tripwireOut', 0)}",
            mid,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 225, 255),
            2,
            cv2.LINE_AA,
        )

    for tr in tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
        col = CLASS_COLORS_BGR.get(tr.label, (80, 220, 240))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        tag = f"{tr.label} #{tr.track_id}"
        cv2.putText(canvas, tag, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)
        pts = list(tr.history)
        for i in range(1, len(pts)):
            cv2.line(
                canvas,
                (int(pts[i - 1][0]), int(pts[i - 1][1])),
                (int(pts[i][0]), int(pts[i][1])),
                col,
                2,
                cv2.LINE_AA,
            )

    # Top status banner
    by_cls = snapshot.get("totalUniqueByClass") or {}
    parts = [f"{k.title()}: {v}" for k, v in sorted(by_cls.items())]
    summary_txt = " | ".join(parts) if parts else f"Active: {snapshot.get('activeCount', 0)}"
    if tw is not None:
        summary_txt += f"  |  IN: {snapshot.get('tripwireIn', 0)}  OUT: {snapshot.get('tripwireOut', 0)}"
    banner = f"COUNTER [{backend_name}]  {summary_txt}"
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 34), (16, 20, 28), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
    cv2.putText(canvas, banner[:110], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 235, 245), 1, cv2.LINE_AA)
    return canvas


def run_object_counter_stream(
    stream_url: str,
    stop_event: threading.Event,
    tracker: SimpleByteTracker,
    target_classes: set[str] | None = None,
    detector_model_path: str | None = None,
    overlay_interval_ms: int = 50,
    on_frame_bgr: Callable[[np.ndarray], None] | None = None,
    on_overlay_jpeg: Callable[[bytes, int], None] | None = None,
    on_count_event: Callable[[dict[str, Any]], None] | None = None,
    get_crop_region: Callable[[], tuple[float, float, float, float] | None] | None = None,
) -> None:
    """Continuous real-time people/vehicle counting & tripwire stream loop."""
    import cv2

    target = resolve_video_capture_target(stream_url)
    cap = _open_opencv_capture(target)
    grabber = LatestFrameGrabber(cap, stop_event)

    onnx_det = OptionalYoloxOnnxDetector(model_path=detector_model_path)
    motion_det = OpenCvMotionBlobDetector()
    backend_name = "yolox_onnx" if onnx_det.is_ready else "opencv_mog2"

    overlay_s = max(0.035, float(overlay_interval_ms) / 1000.0)
    last_grab_seq = 0
    last_overlay_wall = 0.0
    last_emit_wall = 0.0
    overlay_seq = 0
    no_frame_timeouts = 0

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
            h, w = frame.shape[:2]

            dets = (
                onnx_det.detect(frame, target_classes=target_classes)
                if onnx_det.is_ready
                else motion_det.detect(frame, target_classes=target_classes)
            )
            snap = tracker.update(dets, t_s=t_s, frame_w=w, frame_h=h)
            canvas = _draw_counter_hud(frame, snap, backend_name)

            if on_frame_bgr is not None:
                on_frame_bgr(canvas)

            now_wall = time.monotonic()
            if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                overlay_seq += 1
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    on_overlay_jpeg(buf.tobytes(), overlay_seq)

            if on_count_event is not None and (snap.get("newCrossings") or (now_wall - last_emit_wall) >= 1.0):
                last_emit_wall = now_wall
                public_snap = {k: v for k, v in snap.items() if not k.startswith("_")}
                public_snap["mode"] = "object_counter"
                public_snap["backend"] = backend_name
                on_count_event(public_snap)
    finally:
        stop_event.set()
        grabber.close_and_release()
