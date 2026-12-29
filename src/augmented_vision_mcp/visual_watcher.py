"""Live "Watch For Anything" Open-Vocabulary Visual Watcher (Apache-2.0, CPU).

Lets the user type any plain-English condition — e.g.:
- "delivery van" / "person enters room" / "coffee mug" / "red error alert"
and specify an `action_prompt` (e.g. "Draft an email to reception saying a delivery van arrived").

Two-stage CPU pipeline:
1. Fast candidate extraction via Apache-2.0 YOLOX ONNX (if installed) or OpenCV MOG2 motion
   blobs + optional RapidOCR text matching + color-cue matching.
2. Semantic query matcher mapping natural-language phrases & synonyms to detected classes,
   OCR text, or motion/color cues (with multi-frame confirmation debounce + cooldown).

When confirmed, emits a CNCF CloudEvents v1.0 `event: visual_trigger` (and `event: alert`)
with a JPEG proof snapshot (`snapshotBase64`), `actionPrompt`, and `autoRunPrompt` flag so
YPipe's Chat UI can automatically inject a new prompt turn (or offer 1-click confirmation).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import logging
import re
import threading
import time
from typing import Any, Callable

import numpy as np

from augmented_vision_mcp.biometric_sentinel import (
    LatestFrameGrabber,
    _ensure_mediapipe_model,
    apply_normalized_crop_bgr,
)
from augmented_vision_mcp.object_counter import (
    COCO_80_CLASSES,
    Detection,
    OpenCvMotionBlobDetector,
    OptionalYoloxOnnxDetector,
)
from augmented_vision_mcp.rppg_opencv import _open_opencv_capture, resolve_video_capture_target
from augmented_vision_mcp.screen_copilot import OptionalRapidOcr

logger = logging.getLogger("augmented_vision_mcp.visual_watcher")

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_HAND_QUERY_KEYWORDS: frozenset[str] = frozenset(
    {"hand", "hands", "wave", "waving", "palm", "finger", "fingers", "thumb", "thumbs", "peace", "fist"}
)


def query_wants_hand_detection(watch_query: str) -> bool:
    tokens = set(re.findall(r"[a-z]+", (watch_query or "").lower()))
    return bool(tokens & _HAND_QUERY_KEYWORDS)


def _create_hand_landmarker(max_hands: int = 2) -> tuple[Any | None, Any | None]:
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = _ensure_mediapipe_model("hand_landmarker.task", HAND_LANDMARKER_URL)
        if model_path is None:
            return None, None
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max(1, min(4, int(max_hands))),
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
        )
        return vision.HandLandmarker.create_from_options(opts), mp
    except Exception as exc:
        logger.warning("MediaPipe HandLandmarker unavailable: %s", exc)
        return None, None


def _detect_hands_in_frame(frame_bgr: np.ndarray, hand_landmarker: Any | None, mp_mod: Any | None) -> list[Detection]:
    import cv2

    if hand_landmarker is None or mp_mod is None or frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
    res = hand_landmarker.detect(mp_img)
    if not res or not res.hand_landmarks:
        return []

    dets: list[Detection] = []
    for idx, lms in enumerate(res.hand_landmarks):
        xs = [float(lm.x) * w for lm in lms]
        ys = [float(lm.y) * h for lm in lms]
        if not xs or not ys:
            continue
        pad = 12.0
        x1 = max(0.0, min(xs) - pad)
        y1 = max(0.0, min(ys) - pad)
        x2 = min(float(w), max(xs) + pad)
        y2 = min(float(h), max(ys) + pad)
        score = 0.92
        if res.handedness and idx < len(res.handedness) and res.handedness[idx]:
            score = float(getattr(res.handedness[idx][0], "score", 0.92) or 0.92)
        dets.append(Detection(bbox=(x1, y1, x2, y2), label="hand", score=score))
    return dets

# Natural-language synonym map -> canonical COCO / detector classes
_QUERY_SYNONYMS: dict[str, set[str]] = {
    "delivery": {"truck", "car", "bus"},
    "van": {"truck", "car", "bus"},
    "truck": {"truck", "car"},
    "vehicle": {"car", "truck", "bus", "motorcycle"},
    "car": {"car", "truck"},
    "bike": {"bicycle", "motorcycle"},
    "bicycle": {"bicycle"},
    "cyclist": {"bicycle", "person"},
    "someone": {"person"},
    "somebody": {"person"},
    "human": {"person"},
    "visitor": {"person"},
    "intruder": {"person"},
    "people": {"person"},
    "person": {"person"},
    "mug": {"cup"},
    "coffee": {"cup"},
    "cup": {"cup", "wine glass"},
    "bottle": {"bottle"},
    "phone": {"cell phone"},
    "laptop": {"laptop"},
    "dog": {"dog"},
    "cat": {"cat"},
    "pet": {"dog", "cat", "bird"},
    "package": {"suitcase", "backpack", "handbag", "object"},
    "parcel": {"suitcase", "backpack", "object"},
    "box": {"suitcase", "object"},
    "hand": {"hand"},
    "hands": {"hand"},
    "wave": {"hand"},
    "waving": {"hand"},
    "palm": {"hand"},
    "finger": {"hand"},
    "fingers": {"hand"},
    "thumb": {"hand"},
    "thumbs": {"hand"},
    "fist": {"hand"},
}


@dataclass
class VisualWatchRule:
    watch_query: str
    action_prompt: str = ""
    auto_run_prompt: bool = False
    cooldown_s: float = 30.0
    confirm_frames: int = 3
    min_confidence: float = 0.40


def resolve_query_target_classes(watch_query: str) -> set[str]:
    """Maps a natural-language watch query to matching COCO/detector class labels."""
    tokens = re.findall(r"[a-z0-9]+", (watch_query or "").lower())
    matched: set[str] = set()
    coco_set = set(COCO_80_CLASSES)
    for tok in tokens:
        if tok in coco_set:
            matched.add(tok)
        if tok in _QUERY_SYNONYMS:
            matched.update(_QUERY_SYNONYMS[tok])
    # Also check multi-word COCO classes like "cell phone", "stop sign"
    q_low = (watch_query or "").lower()
    for cls_name in COCO_80_CLASSES:
        if " " in cls_name and cls_name in q_low:
            matched.add(cls_name)
    return matched


def evaluate_watch_match(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    watch_query: str,
    target_classes: set[str],
    ocr_text: str = "",
    min_confidence: float = 0.40,
) -> tuple[bool, float, str, list[Detection]]:
    """Evaluates whether the current frame matches `watch_query`."""
    q_low = (watch_query or "").strip().lower()
    if not q_low:
        return False, 0.0, "", []

    # 1. Direct detector class match
    matching_dets: list[Detection] = []
    for d in detections:
        if d.score < min_confidence:
            continue
        if target_classes and d.label in target_classes:
            matching_dets.append(d)
        elif not target_classes and d.label != "":
            # Motion fallback when user asks for an open-vocab object without YOLOX loaded
            matching_dets.append(d)

    if matching_dets:
        best = max(matching_dets, key=lambda d: d.score)
        return True, float(best.score), f"Detected {best.label} ({len(matching_dets)} match)", matching_dets

    # 2. OCR keyword match (great for screen alerts like "error", "failed", "alert", "offline")
    if ocr_text:
        ocr_low = ocr_text.lower()
        keywords = [t for t in re.findall(r"[a-z0-9]{3,}", q_low) if t not in ("when", "alert", "tell", "shows", "show", "watch", "for", "the", "that")]
        hits = [kw for kw in keywords if kw in ocr_low]
        if hits:
            return True, 0.85, f"Matched on-screen text: {', '.join(hits[:4])}", []

    # 3. Red-alert color cue fallback when query mentions "red" + ("alert"|"error"|"light")
    if "red" in q_low and any(w in q_low for w in ("alert", "error", "light", "warning", "led")):
        b, g, r = frame_bgr[:, :, 0], frame_bgr[:, :, 1], frame_bgr[:, :, 2]
        red_mask = (r > 180) & (g < 85) & (b < 85)
        red_ratio = float(np.count_nonzero(red_mask)) / float(max(1, red_mask.size))
        if red_ratio >= 0.015:
            return True, min(0.95, 0.55 + red_ratio * 10.0), f"Red alert cue ({int(red_ratio * 100)}% area)", []

    return False, 0.0, "", []


def _draw_watcher_hud(
    frame_bgr: np.ndarray,
    rule: VisualWatchRule,
    matched_dets: list[Detection],
    streak: int,
    triggers_fired: int,
    last_reason: str,
) -> np.ndarray:
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    for d in matched_dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 220, 255), 2)
        cv2.putText(canvas, f"MATCH: {d.label} {int(d.score * 100)}%", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 220, 255), 2, cv2.LINE_AA)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 34), (18, 22, 32), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
    status = f"WATCHING: '{rule.watch_query[:36]}'  |  streak:{streak}/{rule.confirm_frames}  |  triggers:{triggers_fired}"
    cv2.putText(canvas, status[:112], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 235, 245), 1, cv2.LINE_AA)
    if last_reason:
        cv2.putText(canvas, last_reason[:96], (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 245, 160), 1, cv2.LINE_AA)
    return canvas


def run_visual_watcher_stream(
    stream_url: str,
    stop_event: threading.Event,
    monitor_id: str,
    rule: VisualWatchRule,
    detector_model_path: str | None = None,
    overlay_interval_ms: int = 75,
    on_overlay_jpeg: Callable[[bytes, int], None] | None = None,
    on_trigger_event: Callable[[dict[str, Any]], None] | None = None,
    get_crop_region: Callable[[], tuple[float, float, float, float] | None] | None = None,
) -> None:
    """Continuous open-vocabulary visual watcher loop with debounce + cooldown."""
    import cv2

    target = resolve_video_capture_target(stream_url)
    cap = _open_opencv_capture(target)
    grabber = LatestFrameGrabber(cap, stop_event)

    onnx_det = OptionalYoloxOnnxDetector(model_path=detector_model_path, conf_thresh=rule.min_confidence)
    motion_det = OpenCvMotionBlobDetector()
    ocr = OptionalRapidOcr()
    wants_hand = query_wants_hand_detection(rule.watch_query)
    hand_landmarker, hand_mp = _create_hand_landmarker(max_hands=2) if wants_hand else (None, None)
    target_classes = resolve_query_target_classes(rule.watch_query)
    backend_name = (
        "mediapipe_hand"
        if (wants_hand and hand_landmarker is not None)
        else ("yolox_onnx" if onnx_det.is_ready else "opencv_motion_semantic")
    )

    overlay_s = max(0.04, float(overlay_interval_ms) / 1000.0)
    last_grab_seq = 0
    last_overlay_wall = 0.0
    last_ocr_wall = 0.0
    last_trigger_wall = -1e9
    overlay_seq = 0
    no_frame_timeouts = 0
    confirm_streak = 0
    triggers_fired = 0
    last_reason = ""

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

            if wants_hand and hand_landmarker is not None:
                dets = _detect_hands_in_frame(frame, hand_landmarker, hand_mp)
            else:
                dets = (
                    onnx_det.detect(frame, target_classes=target_classes or None)
                    if onnx_det.is_ready
                    else motion_det.detect(frame, target_classes=target_classes or None)
                )

            now_wall = time.monotonic()
            ocr_text = ""
            if ocr.is_ready and (now_wall - last_ocr_wall) >= 1.5:
                last_ocr_wall = now_wall
                ocr_text = ocr.extract_text(frame)

            matched, conf, reason, matched_dets = evaluate_watch_match(
                frame_bgr=frame,
                detections=dets,
                watch_query=rule.watch_query,
                target_classes=target_classes,
                ocr_text=ocr_text,
                min_confidence=rule.min_confidence,
            )

            if matched:
                confirm_streak += 1
                last_reason = reason
            else:
                confirm_streak = 0

            if (
                confirm_streak >= max(1, int(rule.confirm_frames))
                and (now_wall - last_trigger_wall) >= max(2.0, float(rule.cooldown_s))
            ):
                last_trigger_wall = now_wall
                confirm_streak = 0
                triggers_fired += 1

                h, w = frame.shape[:2]
                snap_frame = frame
                if max(h, w) > 640:
                    sc = 640.0 / float(max(h, w))
                    snap_frame = cv2.resize(frame, (max(64, int(w * sc)), max(48, int(h * sc))), interpolation=cv2.INTER_AREA)
                ok_snap, snap_buf = cv2.imencode(".jpg", snap_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                snap_b64 = base64.b64encode(snap_buf.tobytes()).decode("ascii") if ok_snap else ""

                default_prompt = (
                    rule.action_prompt.strip()
                    if rule.action_prompt.strip()
                    else f"Visual alert triggered for '{rule.watch_query}': {reason}. Please advise or take the requested action."
                )
                trigger_ev = {
                    "event": "visual_trigger",
                    "monitorId": monitor_id,
                    "mode": "visual_watcher",
                    "backend": backend_name,
                    "triggerSeq": triggers_fired,
                    "watchQuery": rule.watch_query,
                    "confidence": round(conf, 3),
                    "reason": reason,
                    "actionPrompt": default_prompt,
                    "autoRunPrompt": bool(rule.auto_run_prompt),
                    "matchedBoxes": [
                        {"label": d.label, "score": round(d.score, 2), "bbox": [round(v, 1) for v in d.bbox]}
                        for d in matched_dets[:6]
                    ],
                    "snapshotBase64": snap_b64,
                    "t_s": round(t_s, 2),
                }
                if on_trigger_event is not None:
                    on_trigger_event(trigger_ev)

            if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                overlay_seq += 1
                canvas = _draw_watcher_hud(frame, rule, matched_dets, confirm_streak, triggers_fired, last_reason)
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    on_overlay_jpeg(buf.tobytes(), overlay_seq)
    finally:
        stop_event.set()
        grabber.close_and_release()
        if hand_landmarker is not None:
            try:
                hand_landmarker.close()
            except Exception:
                pass
