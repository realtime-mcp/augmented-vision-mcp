"""OpenCV + MediaPipe Multi-Person Biometric, Stress, Blink/Fatigue & Posture Sentinel.

Combines three continuous physiological & ergonomic channels per tracked participant
across webcam feeds or shared multi-person meeting windows (Zoom / Teams / Meet / screen share):
1. Cardiovascular / Autonomic rPPG (OpenCV POS + green-channel forehead & malar skin ROIs):
   Heart rate (BPM), beat-to-beat HRV (RMSSD ms), respiration rate (brpm), and optical SQI.
2. Ocular Fatigue & Cognitive Strain (MediaPipe 478-landmark 6-point Eye Aspect Ratio + blendshapes):
   Real-time EAR, blink frequency (blinks/min), PERCLOS (% eye-closure drowsiness), brow-furrow / jaw tension.
3. Ergonomic Posture & Slouch Timer (MediaPipe 33-landmark Pose ear-shoulder-nose geometry):
   Auto-calibrated craniovertebral head-drop ratio, shoulder tilt angle (deg), posture state, and
   continuous/cumulative slouch duration.
4. Flicker-Free Multi-Person Spatial Tracker & Live Tagging:
   - MediaPipe VIDEO running mode + tile-crop refinement for small meeting-grid faces
   - Probationary confirmation (3-frame hit streak) eliminating 1-frame false-positive flashes
   - Global highest-affinity 1:1 track assignment with size/radius guards (zero neighbor stealing)
   - Deadband bounding-box stabilization + 2.2s coasting hold + 15s tile re-identification memory
   - State hysteresis deadbands on stress, fatigue, and posture badges
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable
from urllib import request as urllib_request

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

try:
    import cv2 as _eager_cv2
except ImportError:
    _eager_cv2 = None

from augmented_vision_mcp.rppg_opencv import (
    HeartRateOutlierSmoother,
    LatestFrameGrabber,
    MAX_PHYSIOLOGICAL_BPM,
    MIN_PHYSIOLOGICAL_BPM,
    RppgMeasurement,
    _clip_rect,
    _open_opencv_capture,
    apply_normalized_crop_bgr,
    cancel_background_awb_drift,
    estimate_vitals_from_rgb_trace,
    extract_background_ref_rgb,
    resolve_video_capture_target,
)
from augmented_vision_mcp.voice_stress import (
    PersonVoiceProfile,
    analyze_pcm16_voice_chunk,
    attribute_voice_to_active_speaker,
)

logger = logging.getLogger("augmented_vision_mcp.sentinel")

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# MediaPipe 478-point FaceMesh 6-point Eye Aspect Ratio indices (Soukupova & Cech 2016)
LEFT_EYE_EAR_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_IDX = (362, 385, 387, 263, 373, 380)
# Strict inner hair-free forehead & malar skin core (avoids top/temple hairline 10/21/251 border jitter!)
FOREHEAD_LANDMARK_IDX = (151, 9, 107, 336, 108, 337, 69, 299)
LEFT_CHEEK_LANDMARK_IDX = (50, 101, 118, 119, 205, 187)
RIGHT_CHEEK_LANDMARK_IDX = (280, 330, 347, 348, 425, 411)
LEFT_IRIS_CENTER_IDX = 468
RIGHT_IRIS_CENTER_IDX = 473

TRACK_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (110, 235, 95),   # Emerald
    (255, 195, 55),   # Cyan-Blue
    (95, 180, 255),   # Amber-Orange
    (235, 130, 255),  # Magenta
    (140, 240, 245),  # Yellow-Teal
    (255, 145, 145),  # Soft Indigo
)

# Visibility coasting vs re-identification retention windows
TRACK_VISIBLE_COAST_S = 3.5
TRACK_REID_RETENTION_S = 600.0  # Keep dormant tracks for 10 min so stepping out & returning reclaims P1
CANDIDATE_CONFIRM_HITS = 5
CANDIDATE_EXPIRE_S = 1.8


def _ensure_mediapipe_model(filename: str, url: str) -> Path | None:
    """Resolves or downloads a MediaPipe .task bundle into a persistent cache directory."""
    cache_candidates = [
        Path(os.environ.get("YPIPE_MEDIAPIPE_CACHE_DIR", "")) if os.environ.get("YPIPE_MEDIAPIPE_CACHE_DIR") else None,
        Path(tempfile.gettempdir()) / "ypipe_mediapipe_models",
        Path(__file__).resolve().parent.parent.parent / ".cache" / "mediapipe",
    ]
    for candidate in cache_candidates:
        if candidate is not None and (candidate / filename).exists() and (candidate / filename).stat().st_size > 100_000:
            return candidate / filename

    target_dir = Path(tempfile.gettempdir()) / "ypipe_mediapipe_models"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / filename
    tmp_file = target_dir / f".{filename}.{os.getpid()}.part"
    try:
        opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        req = urllib_request.Request(url, method="GET")
        with opener.open(req, timeout=12.0) as resp:
            data = resp.read()
        if len(data) > 100_000:
            tmp_file.write_bytes(data)
            tmp_file.replace(target_file)
            return target_file
    except Exception as exc:
        logger.warning("MediaPipe model download skipped for %s (falling back to OpenCV Haar): %s", filename, exc)
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass
    return None


def _compute_6pt_ear_pts(pts: list[tuple[float, float]]) -> float:
    """Computes Soukupova & Cech 6-point Eye Aspect Ratio (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)."""
    v1 = math.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
    v2 = math.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
    horiz = math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1])
    if horiz < 1e-3:
        return 0.28
    return float((v1 + v2) / (2.0 * horiz))


def _spatial_position_hint(cx_norm: float, cy_norm: float, total_people: int) -> str:
    """Human-readable frame position hint so users and LLMs immediately know which tile a P-tag refers to."""
    if total_people <= 1:
        return "center"
    horiz = "left" if cx_norm < 0.38 else ("right" if cx_norm > 0.62 else "center")
    vert = "top" if cy_norm < 0.38 else ("bottom" if cy_norm > 0.65 else "middle")
    if vert == "middle":
        return horiz
    if horiz == "center":
        return vert
    return f"{vert}-{horiz}"


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(1.0, aw * ah + bw * bh - inter)
    return inter / union


@dataclass
class DetectedPersonObservation:
    """Single-frame facial, ocular, skin-ROI, and upper-body pose observation."""

    bbox: tuple[float, float, float, float]  # (x, y, w, h) in pixels
    rois: list[tuple[int, int, int, int]]
    rgb_mean: np.ndarray
    skin_ratio: float
    luminance: float
    ear: float | None = None
    blink_blendshape: float | None = None
    brow_tension: float = 0.0
    jaw_tension: float = 0.0
    confusion_score: float = 0.0
    mouth_mar: float | None = None
    gaze_x: float = 0.0  # -1.0 (looking left) .. +1.0 (looking right)
    gaze_y: float = 0.0  # -1.0 (looking up) .. +1.0 (looking down)
    inter_ocular_norm: float | None = None
    iris_points: list[tuple[int, int]] = field(default_factory=list)
    face_pitch_ratio: float | None = None
    shoulder_tilt_deg: float | None = None
    neck_extension_ratio: float | None = None
    shoulder_points: tuple[tuple[int, int], tuple[int, int]] | None = None
    ear_points: tuple[tuple[int, int], tuple[int, int]] | None = None
    nose_point: tuple[int, int] | None = None
    eye_contours: list[list[tuple[int, int]]] = field(default_factory=list)
    reid_signature: np.ndarray | None = None
    face_landmarks_5: list[tuple[float, float]] | None = None


@dataclass
class _ProbationaryCandidate:
    bbox: tuple[float, float, float, float]
    hits: int
    first_t: float
    last_t: float
    last_obs: DetectedPersonObservation


@dataclass
class TrackedPersonState:
    """Temporal state, sliding-window buffers, and smoothed biometric scores for one tracked person."""

    track_id: str  # Stable ID: P1, P2, ...
    custom_tag: str | None = None
    color_idx: int = 0
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 64.0, 64.0)
    render_bbox: tuple[int, int, int, int] = (0, 0, 64, 64)
    last_seen_t: float = 0.0
    first_seen_t: float = 0.0
    total_hits: int = 1
    position_hint: str = "center"

    # rPPG sliding window: (t_s, rgb_vec, bg_rgb_or_none, skin_ratio, luminance)
    rppg_samples: deque[tuple[float, np.ndarray, np.ndarray | None, float, float]] = field(default_factory=deque)
    hr_smoother: HeartRateOutlierSmoother = field(default_factory=HeartRateOutlierSmoother)
    reid_signature: np.ndarray | None = None
    bpm_history: deque[float] = field(default_factory=lambda: deque(maxlen=45))
    stress_history: deque[float] = field(default_factory=lambda: deque(maxlen=48))
    gaze_history: deque[float] = field(default_factory=lambda: deque(maxlen=48))
    voice_history: deque[float] = field(default_factory=lambda: deque(maxlen=48))
    eye_history: deque[float] = field(default_factory=lambda: deque(maxlen=48))
    posture_history: deque[float] = field(default_factory=lambda: deque(maxlen=48))
    last_history_sample_t: float = -1e9
    recent_raw_bpms: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    all_session_bpms: list[float] = field(default_factory=list)
    all_session_stress: list[float] = field(default_factory=list)
    latest_landmarks_5: list[tuple[float, float]] | None = None
    face_embedding: list[float] | None = None
    recognized_profile_id: str | None = None
    recognition_confidence: float | None = None
    last_face_rec_t: float = -1e9
    peak_stress_score: float = 0.0
    peak_stress_t: float = 0.0
    latest_bvp: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    latest_rppg: RppgMeasurement | None = None
    last_valid_bpm: float | None = None
    baseline_bpm: float | None = None
    last_unique_rgb: np.ndarray | None = None
    last_unique_rgb_t: float = 0.0
    feed_status: str = "live"  # "live" | "lagging" | "video_frozen"

    # Gaze / Attention, Lip-Speech, Yawn, Affect & Distance
    smoothed_gaze_x: float = 0.0
    smoothed_gaze_y: float = 0.0
    gaze_direction: str = "on_screen"
    on_screen_frames: int = 0
    observed_frames: int = 0
    mar_window: deque[tuple[float, float]] = field(default_factory=deque)  # (t_s, mar)
    lip_activity_score: float = 0.0
    is_speaking: bool = False
    speaking_frames: int = 0
    yawn_open_since_t: float | None = None
    last_yawn_counted_t: float = -10.0
    yawn_count: int = 0
    total_blinks_session: int = 0
    affect_state: str = "relaxed"
    distance_status: str = "optimal"
    voice_profile: PersonVoiceProfile = field(default_factory=PersonVoiceProfile)

    # Ocular / Blink / PERCLOS sliding window (60s)
    ear_samples: deque[tuple[float, float, bool]] = field(default_factory=deque)
    blink_timestamps: deque[float] = field(default_factory=deque)
    eye_currently_closed: bool = False
    eye_closed_since_t: float = 0.0
    smoothed_ear: float = 0.29
    smoothed_tension: float = 0.0
    blink_rate_per_min: float = 15.0
    perclos_pct: float = 0.0

    # Posture & slouch tracking with debounce
    baseline_neck_ratio: float | None = None
    neck_calibration_samples: list[float] = field(default_factory=list)
    baseline_pitch_ratio: float | None = None
    pitch_calibration_samples: list[float] = field(default_factory=list)
    smoothed_neck_ratio: float | None = None
    smoothed_shoulder_tilt_deg: float = 0.0
    posture_angle_deg: float = 86.0
    posture_state: str = "upright"
    raw_slouch_streak_since_t: float | None = None
    raw_upright_streak_since_t: float | None = None
    currently_slouching: bool = False
    slouch_started_t: float | None = None
    cumulative_slouch_s: float = 0.0
    last_posture_t: float | None = None

    # Composite Stress & Fatigue (0..100) with hysteresis
    stress_score: float = 22.0
    stress_state: str = "calm"
    fatigue_score: float = 12.0
    fatigue_state: str = "alert"

    # Latest visual landmarks for HUD rendering
    latest_rois: list[tuple[int, int, int, int]] = field(default_factory=list)
    latest_shoulders: tuple[tuple[int, int], tuple[int, int]] | None = None
    latest_nose: tuple[int, int] | None = None
    latest_eye_contours: list[list[tuple[int, int]]] = field(default_factory=list)
    latest_iris_points: list[tuple[int, int]] = field(default_factory=list)

    def is_visible(self, now_t: float) -> bool:
        return (now_t - self.last_seen_t) <= TRACK_VISIBLE_COAST_S

    def display_name(self, total_people: int = 1) -> str:
        if self.custom_tag and self.custom_tag.strip():
            return self.custom_tag.strip()
        if total_people == 1 and self.track_id == "P1":
            return "You"
        return self.track_id

    def active_slouch_seconds(self, now_t: float) -> float:
        ongoing = (
            (now_t - self.slouch_started_t)
            if (self.currently_slouching and self.slouch_started_t is not None)
            else 0.0
        )
        return max(0.0, self.cumulative_slouch_s + max(0.0, ongoing))

    def attention_pct(self) -> float:
        if self.observed_frames <= 0:
            return 100.0
        return round(100.0 * float(self.on_screen_frames) / float(self.observed_frames), 1)

    def speaking_pct(self) -> float:
        if self.observed_frames <= 0:
            return 0.0
        return round(100.0 * float(self.speaking_frames) / float(self.observed_frames), 1)

    def to_biometric_dict(self, now_t: float, total_people: int = 1) -> dict[str, Any]:
        raw_bpm = self.latest_rppg.heart_rate_bpm if self.latest_rppg else None
        bpm = self.last_valid_bpm if self.last_valid_bpm is not None else raw_bpm
        hrv = self.latest_rppg.hrv_rmssd_ms if self.latest_rppg else None
        resp = self.latest_rppg.respiration_rate_brpm if self.latest_rppg else None
        sqi = self.latest_rppg.signal_quality if self.latest_rppg else 0.0
        slouch_s = self.active_slouch_seconds(now_t)
        voice_dict = self.voice_profile.to_dict(now_t)
        out = {
            "track_id": self.track_id,
            "tag": self.display_name(total_people),
            "custom_tag": self.custom_tag,
            "position_hint": self.position_hint,
            "feed_status": self.feed_status,
            "heart_rate_bpm": round(bpm, 1) if bpm is not None else None,
            "hrv_rmssd_ms": round(hrv, 1) if hrv is not None else None,
            "respiration_rate_brpm": round(resp, 1) if resp is not None else None,
            "signal_quality": round(sqi, 3),
            "eye_aspect_ratio": round(self.smoothed_ear, 3),
            "blink_rate_per_min": round(self.blink_rate_per_min, 1),
            "perclos_pct": round(self.perclos_pct, 1),
            "yawn_count": self.yawn_count,
            "gaze_direction": self.gaze_direction,
            "attention_pct": self.attention_pct(),
            "is_speaking": self.is_speaking,
            "lip_activity_score": round(self.lip_activity_score, 2),
            "speaking_pct": self.speaking_pct(),
            "affect_state": self.affect_state,
            "distance_status": self.distance_status,
            "posture_state": self.posture_state,
            "posture_angle_deg": round(self.posture_angle_deg, 1),
            "shoulder_tilt_deg": round(self.smoothed_shoulder_tilt_deg, 1),
            "slouch_duration_s": round(slouch_s, 1),
            "slouch_duration_min": round(slouch_s / 60.0, 2),
            "stress_score": round(self.stress_score, 1),
            "stress_state": self.stress_state,
            "fatigue_score": round(self.fatigue_score, 1),
            "fatigue_state": self.fatigue_state,
            "bpmHistory": list(self.bpm_history),
            "stressHistory": list(self.stress_history),
            "gazeHistory": list(self.gaze_history),
            "voiceHistory": list(self.voice_history),
            "eyeHistory": list(self.eye_history),
            "postureHistory": list(self.posture_history),
            "bvpWaveform": [round(float(x), 3) for x in self.latest_bvp[-60:]] if len(self.latest_bvp) > 0 else [],
            "recognized_profile_id": self.recognized_profile_id,
            "recognition_confidence": self.recognition_confidence,
        }
        if self.face_embedding is not None:
            out["face_embedding"] = self.face_embedding
        out.update(voice_dict)
        return out


def _extract_skin_rgb_from_rois(
    frame_bgr: np.ndarray,
    roi_rects: list[tuple[int, int, int, int]],
) -> tuple[np.ndarray, float, float]:
    """Computes YCrCb skin-masked mean [R, G, B], skin pixel ratio, and luminance across ROIs."""
    import cv2

    bgr_means: list[np.ndarray] = []
    total_pixels = 0
    skin_pixels = 0
    lum_values: list[float] = []

    for rx, ry, rw, rh in roi_rects:
        if rw <= 1 or rh <= 1:
            continue
        patch = frame_bgr[ry : ry + rh, rx : rx + rw]
        ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        lum_values.append(float(np.mean(y_ch)))
        mask = (y_ch > 28) & (y_ch < 248) & (cr_ch >= 128) & (cr_ch <= 182) & (cb_ch >= 74) & (cb_ch <= 134)
        n_pix = patch.shape[0] * patch.shape[1]
        n_skin = int(np.count_nonzero(mask))
        total_pixels += n_pix
        skin_pixels += n_skin
        selected = patch[mask] if n_skin >= max(10, int(0.14 * n_pix)) else patch.reshape(-1, 3)
        bgr_means.append(np.mean(selected.astype(np.float64), axis=0))

    if not bgr_means:
        mean_bgr = np.mean(frame_bgr.reshape(-1, 3).astype(np.float64), axis=0)
        return np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64), 0.35, float(np.mean(mean_bgr))

    mean_bgr = np.mean(np.vstack(bgr_means), axis=0)
    mean_lum = float(np.mean(lum_values)) if lum_values else float(np.mean(mean_bgr))
    skin_ratio = float(skin_pixels) / float(max(total_pixels, 1))
    return np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float64), skin_ratio, mean_lum


def _rect_from_pixel_pts(
    pts: list[tuple[float, float]],
    w_img: int,
    h_img: int,
    pad: float = 0.08,
) -> tuple[int, int, int, int]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    pw = max(2.0, (x1 - x0) * pad)
    ph = max(2.0, (y1 - y0) * pad)
    return _clip_rect(x0 - pw, y0 - ph, (x1 - x0) + 2 * pw, (y1 - y0) + 2 * ph, w_img, h_img)


def _observation_from_mediapipe_face(
    frame_bgr: np.ndarray,
    lms: Any,
    blendshapes: Any | None,
    w_img: int,
    h_img: int,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    crop_w: float | None = None,
    crop_h: float | None = None,
) -> DetectedPersonObservation:
    cw = crop_w if crop_w is not None else float(w_img)
    ch = crop_h if crop_h is not None else float(h_img)

    px_pts = [(offset_x + pt.x * cw, offset_y + pt.y * ch) for pt in lms]
    xs = [p[0] for p in px_pts]
    ys = [p[1] for p in px_pts]
    fx0, fx1 = max(0.0, min(xs)), min(float(w_img), max(xs))
    fy0, fy1 = max(0.0, min(ys)), min(float(h_img), max(ys))
    fw, fh = max(12.0, fx1 - fx0), max(12.0, fy1 - fy0)

    forehead_roi = _rect_from_pixel_pts([px_pts[i] for i in FOREHEAD_LANDMARK_IDX], w_img, h_img, pad=0.0)
    l_cheek_roi = _rect_from_pixel_pts([px_pts[i] for i in LEFT_CHEEK_LANDMARK_IDX], w_img, h_img, pad=0.02)
    r_cheek_roi = _rect_from_pixel_pts([px_pts[i] for i in RIGHT_CHEEK_LANDMARK_IDX], w_img, h_img, pad=0.02)
    rois = [forehead_roi, l_cheek_roi, r_cheek_roi]
    rgb_mean, skin_r, lum = _extract_skin_rgb_from_rois(frame_bgr, rois)

    l_eye_pts = [px_pts[i] for i in LEFT_EYE_EAR_IDX]
    r_eye_pts = [px_pts[i] for i in RIGHT_EYE_EAR_IDX]
    mean_ear = 0.5 * (_compute_6pt_ear_pts(l_eye_pts) + _compute_6pt_ear_pts(r_eye_pts))

    eye_contours = [
        [(int(round(x)), int(round(y))) for x, y in l_eye_pts],
        [(int(round(x)), int(round(y))) for x, y in r_eye_pts],
    ]

    # Inner Mouth Aspect Ratio (MAR) for speaking articulation & yawn detection
    mouth_v = math.hypot(px_pts[13][0] - px_pts[14][0], px_pts[13][1] - px_pts[14][1])
    mouth_h = max(4.0, math.hypot(px_pts[78][0] - px_pts[308][0], px_pts[78][1] - px_pts[308][1]))
    mouth_mar = float(mouth_v / mouth_h)

    # 3D Iris Gaze + Head Yaw/Pitch estimation ("where someone looks")
    iris_points: list[tuple[int, int]] = []
    iris_gx = 0.0
    iris_gy = 0.0
    if len(px_pts) > RIGHT_IRIS_CENTER_IDX:
        lx_iris, ly_iris = px_pts[LEFT_IRIS_CENTER_IDX]
        rx_iris, ry_iris = px_pts[RIGHT_IRIS_CENTER_IDX]
        iris_points = [(int(round(lx_iris)), int(round(ly_iris))), (int(round(rx_iris)), int(round(ry_iris)))]

        l_span_x = max(3.0, abs(px_pts[133][0] - px_pts[33][0]))
        r_span_x = max(3.0, abs(px_pts[263][0] - px_pts[362][0]))
        l_rel_x = ((lx_iris - min(px_pts[33][0], px_pts[133][0])) / l_span_x) - 0.5
        r_rel_x = ((rx_iris - min(px_pts[362][0], px_pts[263][0])) / r_span_x) - 0.5
        iris_gx = float(np.clip((l_rel_x + r_rel_x) * 2.2, -1.0, 1.0))

        l_mid_y = 0.5 * (px_pts[33][1] + px_pts[133][1])
        r_mid_y = 0.5 * (px_pts[362][1] + px_pts[263][1])
        avg_span_x = 0.5 * (l_span_x + r_span_x)
        iris_gy = float(np.clip((((ly_iris - l_mid_y) + (ry_iris - r_mid_y)) / max(4.0, avg_span_x)) * 2.4, -1.0, 1.0))

    blink_bs: float | None = None
    brow_tension = 0.0
    jaw_tension = 0.0
    confusion_score = 0.0
    bs_gx = 0.0
    bs_gy = 0.0
    if blendshapes:
        bs_map = {b.category_name: float(b.score) for b in blendshapes}
        if "eyeBlinkLeft" in bs_map and "eyeBlinkRight" in bs_map:
            blink_bs = 0.5 * (bs_map["eyeBlinkLeft"] + bs_map["eyeBlinkRight"])
        brow_down = 0.5 * (bs_map.get("browDownLeft", 0.0) + bs_map.get("browDownRight", 0.0))
        brow_inner = bs_map.get("browInnerUp", 0.0)
        squint = 0.5 * (bs_map.get("eyeSquintLeft", 0.0) + bs_map.get("eyeSquintRight", 0.0))
        mouth_press = 0.5 * (bs_map.get("mouthPressLeft", 0.0) + bs_map.get("mouthPressRight", 0.0))
        brow_tension = brow_down
        jaw_tension = max(bs_map.get("jawClench", 0.0), mouth_press)
        confusion_score = min(1.0, 0.9 * brow_down + 0.5 * brow_inner + 0.5 * squint + 0.4 * mouth_press)
        if "jawOpen" in bs_map:
            mouth_mar = 0.65 * mouth_mar + 0.35 * bs_map["jawOpen"]

        look_right = 0.5 * (bs_map.get("eyeLookInLeft", 0.0) + bs_map.get("eyeLookOutRight", 0.0))
        look_left = 0.5 * (bs_map.get("eyeLookOutLeft", 0.0) + bs_map.get("eyeLookInRight", 0.0))
        look_down = 0.5 * (bs_map.get("eyeLookDownLeft", 0.0) + bs_map.get("eyeLookDownRight", 0.0))
        look_up = 0.5 * (bs_map.get("eyeLookUpLeft", 0.0) + bs_map.get("eyeLookUpRight", 0.0))
        bs_gx = float(np.clip((look_right - look_left) * 1.45, -1.0, 1.0))
        bs_gy = float(np.clip((look_down - look_up) * 1.45, -1.0, 1.0))

    eye_mid_x = 0.5 * (px_pts[33][0] + px_pts[263][0])
    eye_mid_y = 0.5 * (px_pts[33][1] + px_pts[263][1])
    inter_ocular = max(6.0, math.hypot(px_pts[263][0] - px_pts[33][0], px_pts[263][1] - px_pts[33][1]))
    head_yaw = float(np.clip((px_pts[1][0] - eye_mid_x) / (0.55 * inter_ocular), -1.0, 1.0))

    nose_pt = (int(round(px_pts[1][0])), int(round(px_pts[1][1])))
    chin_y = px_pts[152][1]
    face_v_span = max(8.0, chin_y - eye_mid_y)
    face_pitch_ratio = float((chin_y - px_pts[1][1]) / face_v_span)
    head_pitch_down = float(np.clip((0.54 - face_pitch_ratio) * 3.0, -1.0, 1.0))

    gaze_x = float(np.clip(0.45 * iris_gx + 0.35 * bs_gx + 0.45 * head_yaw, -1.0, 1.0))
    gaze_y = float(np.clip(0.40 * iris_gy + 0.35 * bs_gy + 0.45 * head_pitch_down, -1.0, 1.0))

    # Scale-invariant facial geometry + chromatic skin signature for session-long re-identification
    rgb_sum = float(np.sum(rgb_mean)) + 1e-6
    reid_sig = np.array(
        [
            float(inter_ocular / face_v_span),
            float(abs(px_pts[1][1] - eye_mid_y) / face_v_span),
            float(mouth_h / inter_ocular),
            float(fw / max(fh, 1.0)),
            float(rgb_mean[0] / rgb_sum),
            float(rgb_mean[1] / rgb_sum),
        ],
        dtype=np.float64,
    )

    # 5-point landmarks for OpenCV SFace alignCrop: right_eye, left_eye, nose_tip, right_mouth, left_mouth
    re_x = 0.5 * (px_pts[33][0] + px_pts[133][0])
    re_y = 0.5 * (px_pts[33][1] + px_pts[133][1])
    le_x = 0.5 * (px_pts[362][0] + px_pts[263][0])
    le_y = 0.5 * (px_pts[362][1] + px_pts[263][1])
    landmarks_5 = [
        (float(re_x), float(re_y)),
        (float(le_x), float(le_y)),
        (float(px_pts[1][0]), float(px_pts[1][1])),
        (float(px_pts[61][0]), float(px_pts[61][1])),
        (float(px_pts[291][0]), float(px_pts[291][1])),
    ]

    return DetectedPersonObservation(
        bbox=(fx0, fy0, fw, fh),
        rois=rois,
        rgb_mean=rgb_mean,
        skin_ratio=skin_r,
        luminance=lum,
        ear=mean_ear,
        blink_blendshape=blink_bs,
        brow_tension=brow_tension,
        jaw_tension=jaw_tension,
        confusion_score=confusion_score,
        mouth_mar=mouth_mar,
        gaze_x=gaze_x,
        gaze_y=gaze_y,
        inter_ocular_norm=float(inter_ocular / max(float(w_img), 1.0)),
        iris_points=iris_points,
        face_pitch_ratio=face_pitch_ratio,
        nose_point=nose_pt,
        eye_contours=eye_contours,
        reid_signature=reid_sig,
        face_landmarks_5=landmarks_5,
    )


class MultiPersonBiometricDetector:
    """MediaPipe VIDEO-mode multi-person FaceLandmarker + PoseLandmarker with small-tile crop supplement."""

    def __init__(self, max_people: int = 6) -> None:
        import cv2

        self.max_people = max(1, min(8, int(max_people)))
        self._face_video_landmarker: Any | None = None
        self._face_crop_landmarker: Any | None = None
        self._pose_video_landmarker: Any | None = None
        self._mp_module: Any | None = None
        self._last_ts_ms: int = 0

        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            face_model = _ensure_mediapipe_model("face_landmarker.task", FACE_LANDMARKER_URL)
            pose_model = _ensure_mediapipe_model("pose_landmarker_lite.task", POSE_LANDMARKER_URL)
            if face_model is not None:
                self._face_video_landmarker = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(face_model)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_faces=self.max_people,
                        min_face_detection_confidence=0.35,
                        min_face_presence_confidence=0.35,
                        min_tracking_confidence=0.35,
                        output_face_blendshapes=True,
                    )
                )
                # Dedicated single-face IMAGE landmarker to refine small gallery tiles discovered by Haar cascade
                self._face_crop_landmarker = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(face_model)),
                        running_mode=vision.RunningMode.IMAGE,
                        num_faces=1,
                        min_face_detection_confidence=0.32,
                        min_face_presence_confidence=0.32,
                        output_face_blendshapes=True,
                    )
                )
            if pose_model is not None:
                self._pose_video_landmarker = vision.PoseLandmarker.create_from_options(
                    vision.PoseLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(pose_model)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_poses=self.max_people,
                        min_pose_detection_confidence=0.40,
                        min_pose_presence_confidence=0.40,
                        min_tracking_confidence=0.40,
                    )
                )
            if self._face_video_landmarker is not None:
                self._mp_module = mp
        except Exception as exc:
            logger.warning("MediaPipe initialization unavailable, using OpenCV cascade fallback: %s", exc)

        self._face_cascade: Any | None = None
        self._eye_cascade: Any | None = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            f_xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            e_xml = Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml"
            if f_xml.exists():
                fc = cv2.CascadeClassifier(str(f_xml))
                if not fc.empty():
                    self._face_cascade = fc
            if e_xml.exists():
                ec = cv2.CascadeClassifier(str(e_xml))
                if not ec.empty():
                    self._eye_cascade = ec

    @property
    def backend_name(self) -> str:
        if self._face_video_landmarker is not None and self._pose_video_landmarker is not None:
            return "MediaPipe VIDEO Face+Pose + Tile Refinement + POS rPPG"
        if self._face_video_landmarker is not None:
            return "MediaPipe VIDEO Face + POS rPPG"
        return "OpenCV Cascade + POS rPPG"

    def close(self) -> None:
        for obj in (self._face_video_landmarker, self._face_crop_landmarker, self._pose_video_landmarker):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

    def _next_monotonic_ts_ms(self, t_s: float) -> int:
        candidate = max(1, int(round(t_s * 1000.0)))
        if candidate <= self._last_ts_ms:
            candidate = self._last_ts_ms + 1
        self._last_ts_ms = candidate
        return candidate

    def detect(
        self,
        frame_bgr: np.ndarray,
        t_s: float,
        run_pose: bool = True,
        run_tile_supplement: bool = True,
    ) -> list[DetectedPersonObservation]:
        import cv2

        h_img, w_img = frame_bgr.shape[:2]
        ts_ms = self._next_monotonic_ts_ms(t_s)
        observations: list[DetectedPersonObservation] = []

        if self._face_video_landmarker is not None and self._mp_module is not None:
            rgb_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = self._mp_module.Image(
                image_format=self._mp_module.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_img),
            )
            face_res = self._face_video_landmarker.detect_for_video(mp_image, ts_ms)

            for idx, lms in enumerate(face_res.face_landmarks or []):
                bs = (
                    face_res.face_blendshapes[idx]
                    if (face_res.face_blendshapes and idx < len(face_res.face_blendshapes))
                    else None
                )
                observations.append(_observation_from_mediapipe_face(frame_bgr, lms, bs, w_img, h_img))

            # Supplement smaller meeting-grid tiles missed by full-frame BlazeFace short-range detector
            if (
                run_tile_supplement
                and self._face_cascade is not None
                and len(observations) < self.max_people
                and w_img >= 480
            ):
                scale = min(1.0, 720.0 / float(max(w_img, 1)))
                small = (
                    cv2.resize(frame_bgr, (max(32, int(w_img * scale)), max(32, int(h_img * scale))))
                    if scale < 1.0
                    else frame_bgr
                )
                gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
                haar_faces = self._face_cascade.detectMultiScale(
                    gray, scaleFactor=1.12, minNeighbors=5, minSize=(30, 30)
                )
                inv = 1.0 / scale
                sorted_haar = sorted(haar_faces, key=lambda b: int(b[2]) * int(b[3]), reverse=True)
                for hfx, hfy, hfw, hfh in sorted_haar:
                    if len(observations) >= self.max_people:
                        break
                    cand_box = (hfx * inv, hfy * inv, hfw * inv, hfh * inv)
                    if any(_box_iou(cand_box, existing.bbox) >= 0.22 for existing in observations):
                        continue

                    # Pad tile crop and refine with single-face FaceLandmarker
                    pad_x, pad_y = 0.45 * cand_box[2], 0.45 * cand_box[3]
                    cx0 = max(0, int(round(cand_box[0] - pad_x)))
                    cy0 = max(0, int(round(cand_box[1] - pad_y)))
                    cx1 = min(w_img, int(round(cand_box[0] + cand_box[2] + pad_x)))
                    cy1 = min(h_img, int(round(cand_box[1] + cand_box[3] + pad_y)))
                    if (cx1 - cx0) < 36 or (cy1 - cy0) < 36:
                        continue

                    refined_obs: DetectedPersonObservation | None = None
                    if self._face_crop_landmarker is not None:
                        crop_rgb = np.ascontiguousarray(rgb_img[cy0:cy1, cx0:cx1])
                        crop_mp = self._mp_module.Image(
                            image_format=self._mp_module.ImageFormat.SRGB,
                            data=crop_rgb,
                        )
                        crop_res = self._face_crop_landmarker.detect(crop_mp)
                        if crop_res.face_landmarks:
                            cbs = crop_res.face_blendshapes[0] if crop_res.face_blendshapes else None
                            refined_obs = _observation_from_mediapipe_face(
                                frame_bgr,
                                crop_res.face_landmarks[0],
                                cbs,
                                w_img,
                                h_img,
                                offset_x=float(cx0),
                                offset_y=float(cy0),
                                crop_w=float(cx1 - cx0),
                                crop_h=float(cy1 - cy0),
                            )

                    if refined_obs is None:
                        rx, ry, rw, rh = cand_box
                        rois = [
                            _clip_rect(rx + 0.25 * rw, ry + 0.09 * rh, 0.50 * rw, 0.19 * rh, w_img, h_img),
                            _clip_rect(rx + 0.16 * rw, ry + 0.52 * rh, 0.22 * rw, 0.20 * rh, w_img, h_img),
                            _clip_rect(rx + 0.62 * rw, ry + 0.52 * rh, 0.22 * rw, 0.20 * rh, w_img, h_img),
                        ]
                        rgb_m, skin_r, lum = _extract_skin_rgb_from_rois(frame_bgr, rois)
                        if skin_r < 0.22:
                            continue
                        refined_obs = DetectedPersonObservation(
                            bbox=cand_box,
                            rois=rois,
                            rgb_mean=rgb_m,
                            skin_ratio=skin_r,
                            luminance=lum,
                            ear=0.28,
                        )

                    if all(_box_iou(refined_obs.bbox, ex.bbox) < 0.25 for ex in observations):
                        observations.append(refined_obs)

            # Associate upper-body poses to detected faces
            if run_pose and self._pose_video_landmarker is not None and observations:
                try:
                    pose_res = self._pose_video_landmarker.detect_for_video(mp_image, ts_ms)
                    pose_list = list(pose_res.pose_landmarks or [])
                except Exception:
                    pose_list = []

                for obs in observations:
                    fx0, fy0, fw, fh = obs.bbox
                    fcx, fcy = fx0 + 0.5 * fw, fy0 + 0.5 * fh
                    best_pose = None
                    best_dist = float("inf")
                    for plms in pose_list:
                        if len(plms) < 13:
                            continue
                        px, py = plms[0].x * w_img, plms[0].y * h_img
                        d = math.hypot(px - fcx, py - fcy)
                        if d <= max(fw, fh) * 1.25 and d < best_dist:
                            best_dist = d
                            best_pose = plms

                    if best_pose is not None:
                        ls, rs = best_pose[11], best_pose[12]
                        le, re = best_pose[7], best_pose[8]
                        ls_vis = getattr(ls, "visibility", 1.0) or 1.0
                        rs_vis = getattr(rs, "visibility", 1.0) or 1.0
                        if ls_vis >= 0.28 and rs_vis >= 0.28:
                            lsx, lsy = ls.x * w_img, ls.y * h_img
                            rsx, rsy = rs.x * w_img, rs.y * h_img
                            sh_span = math.hypot(lsx - rsx, lsy - rsy)
                            if sh_span >= 24.0:
                                tilt_deg = math.degrees(math.atan2(abs(lsy - rsy), max(1e-3, abs(lsx - rsx))))
                                sh_mid_y = 0.5 * (lsy + rsy)
                                ear_mid_y = 0.5 * (le.y + re.y) * h_img
                                anchor_y = 0.6 * (best_pose[0].y * h_img) + 0.4 * ear_mid_y
                                obs.shoulder_tilt_deg = float(tilt_deg)
                                obs.neck_extension_ratio = float((sh_mid_y - anchor_y) / sh_span)
                                obs.shoulder_points = (
                                    (int(round(lsx)), int(round(lsy))),
                                    (int(round(rsx)), int(round(rsy))),
                                )
                                obs.ear_points = (
                                    (int(round(le.x * w_img)), int(round(le.y * h_img))),
                                    (int(round(re.x * w_img)), int(round(re.y * h_img))),
                                )

            if observations:
                return observations

        # Pure OpenCV multi-face Haar cascade fallback
        if self._face_cascade is not None:
            scale = min(1.0, 640.0 / float(max(w_img, 1)))
            small = (
                cv2.resize(frame_bgr, (max(32, int(w_img * scale)), max(32, int(h_img * scale))))
                if scale < 1.0
                else frame_bgr
            )
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(34, 34))
            inv = 1.0 / scale
            sorted_faces = sorted(faces, key=lambda b: int(b[2]) * int(b[3]), reverse=True)[: self.max_people]
            for fx, fy, fw, fh in sorted_faces:
                rx, ry, rw, rh = fx * inv, fy * inv, fw * inv, fh * inv
                rois = [
                    _clip_rect(rx + 0.25 * rw, ry + 0.09 * rh, 0.50 * rw, 0.19 * rh, w_img, h_img),
                    _clip_rect(rx + 0.16 * rw, ry + 0.52 * rh, 0.22 * rw, 0.20 * rh, w_img, h_img),
                    _clip_rect(rx + 0.62 * rw, ry + 0.52 * rh, 0.22 * rw, 0.20 * rh, w_img, h_img),
                ]
                rgb_mean, skin_r, lum = _extract_skin_rgb_from_rois(frame_bgr, rois)
                ear_est: float | None = None
                if self._eye_cascade is not None:
                    ux, uy, uw, uh = _clip_rect(rx, ry, rw, 0.60 * rh, w_img, h_img)
                    face_gray = cv2.cvtColor(frame_bgr[uy : uy + uh, ux : ux + uw], cv2.COLOR_BGR2GRAY)
                    eyes = self._eye_cascade.detectMultiScale(face_gray, 1.12, 3, minSize=(12, 8))
                    ear_est = 0.29 if len(eyes) >= 1 else 0.16
                observations.append(
                    DetectedPersonObservation(
                        bbox=(rx, ry, rw, rh),
                        rois=rois,
                        rgb_mean=rgb_mean,
                        skin_ratio=skin_r,
                        luminance=lum,
                        ear=ear_est,
                    )
                )
            if observations:
                return observations

        # Synthetic / close-up skin fallback when no face geometry is present
        fallback_roi = [_clip_rect(0.275 * w_img, 0.225 * h_img, 0.45 * w_img, 0.55 * h_img, w_img, h_img)]
        rgb_mean, skin_r, lum = _extract_skin_rgb_from_rois(frame_bgr, fallback_roi)
        if skin_r >= 0.20:
            fx, fy, fw, fh = fallback_roi[0]
            observations.append(
                DetectedPersonObservation(
                    bbox=(float(fx), float(fy), float(fw), float(fh)),
                    rois=fallback_roi,
                    rgb_mean=rgb_mean,
                    skin_ratio=max(skin_r, 0.35),
                    luminance=lum,
                    ear=0.28,
                )
            )
        return observations


def _track_observation_affinity(
    track_box: tuple[float, float, float, float],
    obs_box: tuple[float, float, float, float],
) -> float:
    """Computes strict spatial + scale affinity between an existing track and a detection.

    Prevents an un-detected participant's track from jumping onto an adjacent meeting tile.
    """
    tx, ty, tw, th = track_box
    ox, oy, ow, oh = obs_box

    t_area = max(1.0, tw * th)
    o_area = max(1.0, ow * oh)
    area_ratio = o_area / t_area
    if area_ratio < 0.22 or area_ratio > 4.5:
        return -1.0

    iou = _box_iou(track_box, obs_box)
    tcx, tcy = tx + 0.5 * tw, ty + 0.5 * th
    ocx, ocy = ox + 0.5 * ow, oy + 0.5 * oh
    center_dist = math.hypot(tcx - ocx, tcy - ocy)
    ref_size = max(24.0, 0.5 * (max(tw, th) + max(ow, oh)))
    rel_dist = center_dist / ref_size

    # Allow moderate head/chair movement (up to 2.2 face-widths) while strongly preferring close overlap
    if iou < 0.05 and rel_dist > 2.2:
        return -1.0

    scale_sim = min(t_area, o_area) / max(t_area, o_area)
    return 0.55 * iou + 0.30 * max(0.0, 1.0 - rel_dist / 2.3) + 0.15 * scale_sim


def _stabilize_bbox(
    prev_box: tuple[float, float, float, float],
    prev_render: tuple[int, int, int, int],
    obs_box: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], tuple[int, int, int, int]]:
    """Deadband + velocity-adaptive EMA filter eliminating 1-3px bounding-box flicker."""
    px, py, pw, ph = prev_box
    ox, oy, ow, oh = obs_box
    ref_w, ref_h = max(pw, 16.0), max(ph, 16.0)
    rel_motion = max(
        abs(ox - px) / ref_w,
        abs(oy - py) / ref_h,
        abs(ow - pw) / ref_w,
        abs(oh - ph) / ref_h,
    )

    if rel_motion < 0.030:
        alpha = 0.07  # Sit rock-solid on stationary meeting tiles / sitting users
    elif rel_motion < 0.10:
        alpha = 0.25
    else:
        alpha = 0.55  # Track real head/body movement responsively

    nx = alpha * ox + (1.0 - alpha) * px
    ny = alpha * oy + (1.0 - alpha) * py
    nw = alpha * ow + (1.0 - alpha) * pw
    nh = alpha * oh + (1.0 - alpha) * ph
    new_float = (nx, ny, nw, nh)

    # Pixel-level integer deadband (only move drawn pixels when shifted >= 3 px)
    rx, ry, rw, rh = prev_render
    if (
        abs(nx - rx) < 2.6
        and abs(ny - ry) < 2.6
        and abs(nw - rw) < 3.2
        and abs(nh - rh) < 3.2
    ):
        return new_float, prev_render

    new_render = (int(round(nx)), int(round(ny)), int(round(nw)), int(round(nh)))
    return new_float, new_render


def _stabilize_rois(
    prev_rois: list[tuple[int, int, int, int]],
    new_rois: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Deadband-locks skin ROI rectangles so 8 Hz landmark micro-jitter never shifts across hair/eyebrow borders."""
    if not prev_rois or len(prev_rois) != len(new_rois):
        return list(new_rois)
    out: list[tuple[int, int, int, int]] = []
    for (px, py, pw, ph), (nx, ny, nw, nh) in zip(prev_rois, new_rois):
        if abs(nx - px) <= 2 and abs(ny - py) <= 2 and abs(nw - pw) <= 3 and abs(nh - ph) <= 3:
            out.append((px, py, pw, ph))
        else:
            out.append(
                (
                    int(round(0.35 * nx + 0.65 * px)),
                    int(round(0.35 * ny + 0.65 * py)),
                    max(2, int(round(0.35 * nw + 0.65 * pw))),
                    max(2, int(round(0.35 * nh + 0.65 * ph))),
                )
            )
    return out


class MultiPersonSentinelTracker:
    """Maintains flicker-free multi-person identities (P1, P2, ...), live custom tags, and biometric states."""

    def __init__(
        self,
        window_s: float = 10.0,
        max_people: int = 6,
        face_profile_store: Any | None = None,
        profile_namespace: str = "default",
    ) -> None:
        self.window_s = max(3.0, min(20.0, float(window_s)))
        self.max_people = max_people
        self._face_profile_store = face_profile_store
        self._profile_namespace = profile_namespace or "default"
        self._tracks: dict[str, TrackedPersonState] = {}
        self._candidates: list[_ProbationaryCandidate] = []
        self._next_id = 1
        self._custom_tags: dict[str, str] = {}
        self._focused_track_id: str | None = None
        self._last_frame_shape: tuple[int, int] | None = None
        self._latest_frame_bgr: np.ndarray | None = None
        self._lock = threading.Lock()

    def get_track_snapshot_for_enrollment(self, person_id_or_tag: str) -> dict[str, Any] | None:
        """Returns track geometry, 5-point landmarks, latest frame, and calibrated baselines for opt-in enrollment."""
        with self._lock:
            tid = self._resolve_track_id_unlocked(person_id_or_tag)
            if tid is None or tid not in self._tracks:
                return None
            tr = self._tracks[tid]
            baselines: dict[str, float] = {}
            if tr.baseline_bpm is not None:
                baselines["baseline_bpm"] = float(tr.baseline_bpm)
            elif tr.last_valid_bpm is not None:
                baselines["baseline_bpm"] = float(tr.last_valid_bpm)
            if tr.smoothed_ear > 0.05:
                baselines["baseline_ear"] = float(tr.smoothed_ear)
            if tr.baseline_neck_ratio is not None:
                baselines["baseline_neck_ratio"] = float(tr.baseline_neck_ratio)
            if tr.baseline_pitch_ratio is not None:
                baselines["baseline_pitch_ratio"] = float(tr.baseline_pitch_ratio)
            if tr.voice_profile.baseline_f0_hz is not None:
                baselines["voice_baseline_f0_hz"] = float(tr.voice_profile.baseline_f0_hz)
            return {
                "track_id": tr.track_id,
                "bbox": tr.bbox,
                "landmarks_5": list(tr.latest_landmarks_5) if tr.latest_landmarks_5 else None,
                "frame_bgr": self._latest_frame_bgr.copy() if self._latest_frame_bgr is not None else None,
                "existing_embedding": list(tr.face_embedding) if tr.face_embedding is not None else None,
                "baselines": baselines,
            }

    def mark_track_enrolled(
        self,
        track_id: str,
        name: str,
        profile_id: str,
        embedding: list[float] | None = None,
        confidence: float = 1.0,
    ) -> None:
        with self._lock:
            self._custom_tags[track_id] = name
            tr = self._tracks.get(track_id)
            if tr is not None:
                tr.custom_tag = name
                tr.recognized_profile_id = profile_id
                tr.recognition_confidence = round(float(confidence), 4)
                if embedding is not None:
                    tr.face_embedding = list(embedding)

    def _apply_restored_baselines_unlocked(self, tr: TrackedPersonState, baselines: dict[str, float]) -> None:
        if not baselines:
            return
        if tr.baseline_bpm is None and "baseline_bpm" in baselines:
            tr.baseline_bpm = float(baselines["baseline_bpm"])
        if tr.baseline_neck_ratio is None and "baseline_neck_ratio" in baselines:
            tr.baseline_neck_ratio = float(baselines["baseline_neck_ratio"])
        if tr.baseline_pitch_ratio is None and "baseline_pitch_ratio" in baselines:
            tr.baseline_pitch_ratio = float(baselines["baseline_pitch_ratio"])
        if tr.voice_profile.baseline_f0_hz is None and "voice_baseline_f0_hz" in baselines:
            tr.voice_profile.baseline_f0_hz = float(baselines["voice_baseline_f0_hz"])

    def try_recognize_tracks_on_frame(self, frame_bgr: np.ndarray, t_s: float) -> None:
        """Runs opt-in SFace recognition once per newly detected track (or every 5s until matched)."""
        if self._face_profile_store is None or frame_bgr is None or frame_bgr.size == 0:
            return
        from augmented_vision_mcp.face_recognition import is_face_recognition_enabled

        if not is_face_recognition_enabled():
            return
        candidates_to_check: list[tuple[str, tuple[float, float, float, float], list[tuple[float, float]] | None]] = []
        with self._lock:
            self._latest_frame_bgr = frame_bgr
            for tr in self._visible_tracks_unlocked(t_s):
                if tr.recognized_profile_id is not None:
                    continue
                if (t_s - tr.last_face_rec_t) < 5.0:
                    continue
                tr.last_face_rec_t = t_s
                candidates_to_check.append((tr.track_id, tr.bbox, tr.latest_landmarks_5))

        for tid, bbox, lms5 in candidates_to_check:
            emb = self._face_profile_store.compute_embedding(frame_bgr, bbox, lms5)
            if emb is None:
                continue
            emb_list = [round(float(x), 6) for x in emb.tolist()]
            match = self._face_profile_store.match(emb, namespace=self._profile_namespace)
            with self._lock:
                tr = self._tracks.get(tid)
                if tr is None:
                    continue
                tr.face_embedding = emb_list
                if match is not None:
                    tr.recognized_profile_id = match.profile.profile_id
                    tr.recognition_confidence = match.confidence
                    if not tr.custom_tag:
                        tr.custom_tag = match.profile.name
                        self._custom_tags[tid] = match.profile.name
                    self._apply_restored_baselines_unlocked(tr, match.profile.baselines)

    def set_tag(self, person_id_or_tag: str, new_tag: str) -> str | None:
        key = (person_id_or_tag or "").strip()
        cleaned_tag = (new_tag or "").strip()
        if not key:
            return None
        with self._lock:
            matched_id = self._resolve_track_id_unlocked(key)
            if matched_id is None and key.upper().startswith("P") and key[1:].isdigit():
                matched_id = key.upper()
            if matched_id is None:
                return None
            if cleaned_tag:
                self._custom_tags[matched_id] = cleaned_tag
            else:
                self._custom_tags.pop(matched_id, None)
            if matched_id in self._tracks:
                self._tracks[matched_id].custom_tag = self._custom_tags.get(matched_id)
            return matched_id

    def apply_external_tags(self, tags: dict[str, str], focused_track_id: str | None = None) -> None:
        with self._lock:
            for k, v in tags.items():
                tid = k.strip().upper() if k.strip().upper().startswith("P") and k.strip()[1:].isdigit() else k.strip()
                resolved = self._resolve_track_id_unlocked(tid) or tid
                if isinstance(v, str) and v.strip():
                    self._custom_tags[resolved] = v.strip()
                    if resolved in self._tracks:
                        self._tracks[resolved].custom_tag = v.strip()
            if focused_track_id and focused_track_id.strip():
                resolved_focus = self._resolve_track_id_unlocked(focused_track_id.strip())
                if resolved_focus:
                    self._focused_track_id = resolved_focus

    def _visible_tracks_unlocked(self, now_t: float) -> list[TrackedPersonState]:
        vis = [t for t in self._tracks.values() if t.is_visible(now_t)]
        return sorted(vis, key=lambda t: int(t.track_id[1:]) if t.track_id[1:].isdigit() else 99)

    def _resolve_track_id_unlocked(self, query: str | None, now_t: float | None = None) -> str | None:
        pool = (
            self._visible_tracks_unlocked(now_t)
            if now_t is not None
            else list(self._tracks.values())
        )
        if not pool:
            pool = list(self._tracks.values())
        if not pool:
            return None

        if not query or query.strip().lower() in ("", "primary", "me", "you", "self", "user", "default", "focused"):
            if self._focused_track_id and any(t.track_id == self._focused_track_id for t in pool):
                return self._focused_track_id
            return max(pool, key=lambda t: t.bbox[2] * t.bbox[3]).track_id

        q = query.strip().lower()
        for tr in pool:
            if tr.track_id.lower() == q:
                return tr.track_id
            if tr.custom_tag and tr.custom_tag.strip().lower() == q:
                return tr.track_id
            if tr.position_hint.lower() == q:
                return tr.track_id
        for tr in pool:
            if tr.custom_tag and q in tr.custom_tag.strip().lower():
                return tr.track_id
            if q in tr.position_hint.lower().split("-"):
                return tr.track_id
        if q == "left":
            return min(pool, key=lambda t: t.bbox[0]).track_id
        if q == "right":
            return max(pool, key=lambda t: t.bbox[0] + t.bbox[2]).track_id
        if q == "top":
            return min(pool, key=lambda t: t.bbox[1]).track_id
        if q == "bottom":
            return max(pool, key=lambda t: t.bbox[1] + t.bbox[3]).track_id
        return None

    def snapshot_for_person(self, now_t: float, person_tag: str | None = None) -> dict[str, Any]:
        with self._lock:
            active = self._visible_tracks_unlocked(now_t)
            total = len(active)
            all_dicts = [tr.to_biometric_dict(now_t, total) for tr in active]
            target_id = self._resolve_track_id_unlocked(person_tag, now_t=now_t)
            primary = next((d for d in all_dicts if d["track_id"] == target_id), all_dicts[0] if all_dicts else None)
            return {
                "participantCount": total,
                "focusedTrackId": target_id,
                "primary": primary,
                "participants": all_dicts,
            }

    def fast_sample_live_frame(self, frame_bgr: np.ndarray, t_s: float, recompute_vitals: bool) -> list[TrackedPersonState]:
        """Samples full-FPS (15-30 Hz) skin ROI & background RGB on active tracks in <0.5 ms without waiting for MediaPipe."""
        h_f, w_f = frame_bgr.shape[:2]
        bg_rgb = extract_background_ref_rgb(frame_bgr, None)
        with self._lock:
            # If the user just marked/cleared a crop region and frame dimensions changed,
            # skip sampling stale pixel ROIs until async MediaPipe re-anchors tracks to the new geometry.
            if self._last_frame_shape is not None and self._last_frame_shape != (int(w_f), int(h_f)):
                return []
            visible = self._visible_tracks_unlocked(t_s)
            for tr in visible:
                if not tr.latest_rois:
                    continue
                rgb_mean, skin_r, lum = _extract_skin_rgb_from_rois(frame_bgr, tr.latest_rois)
                self._append_rppg_sample_unlocked(tr, rgb_mean, bg_rgb, skin_r, lum, t_s, recompute_vitals)
            return visible

    def update_frame(
        self,
        observations: list[DetectedPersonObservation],
        t_s: float,
        frame_w: int,
        frame_h: int,
        recompute_vitals: bool,
        append_rppg: bool = True,
        bg_rgb: np.ndarray | None = None,
    ) -> list[TrackedPersonState]:
        # Deduplicate overlapping detections in the same frame (NMS IoU > 0.40)
        sorted_by_area = sorted(observations, key=lambda o: o.bbox[2] * o.bbox[3], reverse=True)
        deduped_obs: list[DetectedPersonObservation] = []
        for obs in sorted_by_area:
            if all(_box_iou(obs.bbox, kept.bbox) < 0.40 for kept in deduped_obs):
                deduped_obs.append(obs)
        # Deterministic spatial order (top-to-bottom row band, then left-to-right) for initial ID numbering
        ordered_obs = sorted(deduped_obs, key=lambda o: (round((o.bbox[1] / max(frame_h, 1)) * 3), o.bbox[0]))

        with self._lock:
            frame_shape = (int(frame_w), int(frame_h))
            geometry_changed = self._last_frame_shape is not None and self._last_frame_shape != frame_shape
            self._last_frame_shape = frame_shape
            if geometry_changed:
                self._candidates.clear()

            # Prune tracks unseen for > 15s (long tile re-identification memory prevents P1/P2 renumbering!)
            expired_ids = [tid for tid, tr in self._tracks.items() if (t_s - tr.last_seen_t) > TRACK_REID_RETENTION_S]
            for tid in expired_ids:
                del self._tracks[tid]
            self._candidates = [c for c in self._candidates if (t_s - c.last_t) <= CANDIDATE_EXPIRE_S]

            # 1. Global highest-affinity 1:1 matching against all remembered tracks
            #    (spatial overlap for visible tracks + appearance/geometry re-ID for returning/cropped tracks)
            pair_scores: list[tuple[float, str, int]] = []
            for tid, tr in self._tracks.items():
                is_vis = tr.is_visible(t_s)
                freshness_bonus = 0.08 if is_vis else 0.0
                for o_idx, obs in enumerate(ordered_obs):
                    aff = 0.0 if geometry_changed else _track_observation_affinity(tr.bbox, obs.bbox)
                    if not is_vis or geometry_changed:
                        # Returning person or crop-region shift: match via scale-invariant facial signature!
                        if tr.reid_signature is not None and obs.reid_signature is not None:
                            sig_dist = float(np.mean(np.abs(tr.reid_signature - obs.reid_signature)))
                            sig_sim = max(0.0, 1.0 - sig_dist * 3.2)
                            min_sim = 0.36 if geometry_changed else 0.42
                            if sig_sim >= min_sim:
                                aff = max(aff, 0.25 + 0.65 * sig_sim)
                        elif len(self._tracks) == 1 and len(ordered_obs) == 1:
                            # Single-user stream: sole tracked person always reclaims P1
                            aff = max(aff, 0.55)
                    if aff > 0.16:
                        pair_scores.append((aff + freshness_bonus, tid, o_idx))

            pair_scores.sort(key=lambda item: item[0], reverse=True)
            matched_tids: set[str] = set()
            matched_obs_indices: set[int] = set()
            assignments: list[tuple[str, DetectedPersonObservation]] = []

            for _, tid, o_idx in pair_scores:
                if tid in matched_tids or o_idx in matched_obs_indices:
                    continue
                matched_tids.add(tid)
                matched_obs_indices.add(o_idx)
                assignments.append((tid, ordered_obs[o_idx]))

            # 1b. Secondary appearance / sole-person fallback for any still-unmatched observation
            #     so fast head movement, leaning, or meeting tile jumps reclaim the existing person ID
            #     instead of minting duplicate P2/P3 IDs.
            unmatched_tids = [tid for tid in self._tracks if tid not in matched_tids]
            unmatched_obs = [idx for idx in range(len(ordered_obs)) if idx not in matched_obs_indices]
            if unmatched_tids and unmatched_obs:
                fallback_pairs: list[tuple[float, str, int]] = []
                for tid in unmatched_tids:
                    tr = self._tracks[tid]
                    for o_idx in unmatched_obs:
                        obs = ordered_obs[o_idx]
                        score = -1.0
                        if tr.reid_signature is not None and obs.reid_signature is not None:
                            sig_dist = float(np.mean(np.abs(tr.reid_signature - obs.reid_signature)))
                            sig_sim = max(0.0, 1.0 - sig_dist * 3.0)
                            if sig_sim >= 0.32:
                                score = 0.30 + 0.70 * sig_sim
                        elif len(self._tracks) == 1 and len(ordered_obs) == 1:
                            score = 0.55
                        if score > 0.0:
                            fallback_pairs.append((score, tid, o_idx))
                fallback_pairs.sort(key=lambda item: item[0], reverse=True)
                for _, tid, o_idx in fallback_pairs:
                    if tid in matched_tids or o_idx in matched_obs_indices:
                        continue
                    matched_tids.add(tid)
                    matched_obs_indices.add(o_idx)
                    assignments.append((tid, ordered_obs[o_idx]))

            # 2. Unmatched observations go through probationary candidate confirmation (eliminates 1-frame flicker!)
            bootstrap_instant = (len(self._tracks) == 0 and len(self._candidates) == 0) or geometry_changed
            for o_idx, obs in enumerate(ordered_obs):
                if o_idx in matched_obs_indices:
                    continue

                if bootstrap_instant and len(self._tracks) < self.max_people:
                    tid = self._promote_new_track_unlocked(obs, t_s)
                    assignments.append((tid, obs))
                    matched_tids.add(tid)
                    continue

                best_cand: _ProbationaryCandidate | None = None
                best_c_aff = 0.18
                for cand in self._candidates:
                    aff = _track_observation_affinity(cand.bbox, obs.bbox)
                    if aff > best_c_aff:
                        best_c_aff = aff
                        best_cand = cand

                if best_cand is not None:
                    best_cand.hits += 1
                    best_cand.last_t = t_s
                    best_cand.bbox = tuple(
                        0.5 * obs.bbox[k] + 0.5 * best_cand.bbox[k] for k in range(4)
                    )  # type: ignore[assignment]
                    best_cand.last_obs = obs
                    if (
                        best_cand.hits >= CANDIDATE_CONFIRM_HITS
                        and len(self._visible_tracks_unlocked(t_s)) < self.max_people
                    ):
                        self._candidates.remove(best_cand)
                        tid = self._promote_new_track_unlocked(obs, t_s, initial_box=best_cand.bbox)
                        assignments.append((tid, obs))
                        matched_tids.add(tid)
                else:
                    self._candidates.append(
                        _ProbationaryCandidate(
                            bbox=obs.bbox,
                            hits=1,
                            first_t=t_s,
                            last_t=t_s,
                            last_obs=obs,
                        )
                    )

            # When a crop region changes geometry, immediately retire out-of-crop tracks to dormant re-ID memory
            # so faces outside the marked region do not ghost across the newly cropped HUD.
            if geometry_changed:
                for tid, tr in self._tracks.items():
                    if tid not in matched_tids:
                        tr.last_seen_t = min(tr.last_seen_t, t_s - TRACK_VISIBLE_COAST_S - 0.1)

            # 3. Update matched tracks with deadband-stabilized boxes and signal pipelines
            visible_now_count = max(1, len(self._visible_tracks_unlocked(t_s)))
            for tid, obs in assignments:
                tr = self._tracks[tid]
                if geometry_changed:
                    tr.bbox = obs.bbox
                    tr.render_bbox = (
                        int(round(obs.bbox[0])),
                        int(round(obs.bbox[1])),
                        max(8, int(round(obs.bbox[2]))),
                        max(8, int(round(obs.bbox[3]))),
                    )
                    tr.latest_rois = list(obs.rois)
                else:
                    tr.bbox, tr.render_bbox = _stabilize_bbox(tr.bbox, tr.render_bbox, obs.bbox)
                    tr.latest_rois = _stabilize_rois(tr.latest_rois, obs.rois)
                tr.last_seen_t = t_s
                tr.total_hits += 1
                cx_norm = (tr.bbox[0] + 0.5 * tr.bbox[2]) / max(float(frame_w), 1.0)
                cy_norm = (tr.bbox[1] + 0.5 * tr.bbox[3]) / max(float(frame_h), 1.0)
                tr.position_hint = _spatial_position_hint(cx_norm, cy_norm, visible_now_count)
                tr.latest_shoulders = obs.shoulder_points
                tr.latest_nose = obs.nose_point
                tr.latest_eye_contours = obs.eye_contours
                tr.latest_iris_points = obs.iris_points
                if obs.face_landmarks_5 is not None:
                    tr.latest_landmarks_5 = obs.face_landmarks_5
                if obs.reid_signature is not None:
                    tr.reid_signature = (
                        obs.reid_signature.copy()
                        if tr.reid_signature is None
                        else (0.12 * obs.reid_signature + 0.88 * tr.reid_signature)
                    )

                if append_rppg:
                    self._append_rppg_sample_unlocked(
                        tr, obs.rgb_mean, bg_rgb, obs.skin_ratio, obs.luminance, t_s, recompute_vitals
                    )
                elif recompute_vitals:
                    self._recompute_person_rppg_unlocked(tr)
                self._update_person_ocular(tr, obs, t_s)
                self._update_person_gaze_lips_and_affect(tr, obs, t_s, visible_now_count)
                self._update_person_posture(tr, obs, t_s)
                self._update_person_stress_and_fatigue(tr, t_s)

            return self._visible_tracks_unlocked(t_s)

    def _promote_new_track_unlocked(
        self,
        obs: DetectedPersonObservation,
        t_s: float,
        initial_box: tuple[float, float, float, float] | None = None,
    ) -> str:
        box = initial_box if initial_box is not None else obs.bbox
        new_id = f"P{self._next_id}"
        self._next_id += 1
        r_box = (int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3])))
        tr = TrackedPersonState(
            track_id=new_id,
            custom_tag=self._custom_tags.get(new_id),
            color_idx=(int(new_id[1:]) - 1) % len(TRACK_COLORS_BGR),
            bbox=box,
            render_bbox=r_box,
            last_seen_t=t_s,
            first_seen_t=t_s,
        )
        self._tracks[new_id] = tr
        return new_id

    def _append_rppg_sample_unlocked(
        self,
        tr: TrackedPersonState,
        rgb_mean: np.ndarray,
        bg_rgb: np.ndarray | None,
        skin_ratio: float,
        luminance: float,
        t_s: float,
        recompute_vitals: bool,
    ) -> None:
        # Per-participant frozen-video detector for lagging remote meeting tiles (Zoom / Teams / Meet)
        if tr.last_unique_rgb is not None:
            rgb_delta = float(np.max(np.abs(rgb_mean - tr.last_unique_rgb)))
            if rgb_delta >= 0.015:
                tr.last_unique_rgb = rgb_mean
                tr.last_unique_rgb_t = t_s
                tr.feed_status = "live"
            else:
                frozen_dur = t_s - tr.last_unique_rgb_t
                if frozen_dur >= 1.2:
                    tr.feed_status = "video_frozen"
                elif frozen_dur >= 0.45:
                    tr.feed_status = "lagging"
        else:
            tr.last_unique_rgb = rgb_mean
            tr.last_unique_rgb_t = t_s
            tr.feed_status = "live"

        # Skip appending duplicate frozen tile pixels when a remote meeting participant's video is stalled
        if tr.feed_status != "video_frozen":
            tr.rppg_samples.append((t_s, rgb_mean, bg_rgb, skin_ratio, luminance))
            cutoff = t_s - self.window_s
            while len(tr.rppg_samples) > 2 and tr.rppg_samples[0][0] < cutoff:
                tr.rppg_samples.popleft()

        if recompute_vitals:
            self._recompute_person_rppg_unlocked(tr)

    def _recompute_person_rppg_unlocked(self, tr: TrackedPersonState) -> None:
        if tr.feed_status == "video_frozen" or len(tr.rppg_samples) < 16:
            return
        span_s = tr.rppg_samples[-1][0] - tr.rppg_samples[0][0]
        if span_s < 2.2:
            return

        ts_arr = np.asarray([s[0] for s in tr.rppg_samples], dtype=np.float64)
        raw_rgb_arr = np.vstack([s[1] for s in tr.rppg_samples])
        bg_list = [s[2] for s in tr.rppg_samples]
        rgb_arr = cancel_background_awb_drift(raw_rgb_arr, bg_list)
        skin_mean = float(np.mean([s[3] for s in tr.rppg_samples]))
        lum_mean = float(np.mean([s[4] for s in tr.rppg_samples]))

        measurement, bvp = estimate_vitals_from_rgb_trace(
            rgb_arr,
            ts_arr,
            min_bpm=MIN_PHYSIOLOGICAL_BPM,
            max_bpm=MAX_PHYSIOLOGICAL_BPM,
            face_detected_ratio=1.0,
            skin_pixel_ratio=skin_mean,
            mean_luminance=lum_mean,
            prev_bpm=tr.last_valid_bpm,
        )
        tr.latest_rppg = measurement
        tr.latest_bvp = bvp
        smoothed_bpm = tr.hr_smoother.update(measurement.heart_rate_bpm, measurement.signal_quality)
        if smoothed_bpm is not None:
            tr.last_valid_bpm = smoothed_bpm
            tr.bpm_history.append(round(smoothed_bpm, 1))
            tr.all_session_bpms.append(round(smoothed_bpm, 1))
            if tr.baseline_bpm is None and measurement.signal_quality >= 0.25:
                tr.baseline_bpm = smoothed_bpm
            elif tr.baseline_bpm is not None and measurement.signal_quality >= 0.35:
                tr.baseline_bpm = 0.985 * tr.baseline_bpm + 0.015 * min(
                    smoothed_bpm, tr.baseline_bpm + 6.0
                )

    def _update_person_ocular(self, tr: TrackedPersonState, obs: DetectedPersonObservation, t_s: float) -> None:
        if obs.ear is None:
            return
        ear = float(obs.ear)
        tr.smoothed_ear = 0.45 * ear + 0.55 * tr.smoothed_ear
        tension_now = min(1.0, 1.3 * obs.brow_tension + 1.1 * obs.jaw_tension)
        tr.smoothed_tension = 0.25 * tension_now + 0.75 * tr.smoothed_tension

        is_closed = (ear < 0.205) or (obs.blink_blendshape is not None and obs.blink_blendshape > 0.50)
        if is_closed and not tr.eye_currently_closed:
            tr.eye_currently_closed = True
            tr.eye_closed_since_t = t_s
        elif not is_closed and tr.eye_currently_closed:
            closed_dur = t_s - tr.eye_closed_since_t
            tr.eye_currently_closed = False
            if 0.03 <= closed_dur <= 0.85:
                tr.blink_timestamps.append(t_s)
                tr.total_blinks_session += 1

        tr.ear_samples.append((t_s, ear, is_closed))
        cutoff_60 = t_s - 60.0
        while tr.ear_samples and tr.ear_samples[0][0] < cutoff_60:
            tr.ear_samples.popleft()
        while tr.blink_timestamps and tr.blink_timestamps[0] < cutoff_60:
            tr.blink_timestamps.popleft()

        if len(tr.ear_samples) >= 8:
            closed_count = sum(1 for _, _, c in tr.ear_samples if c)
            tr.perclos_pct = 100.0 * float(closed_count) / float(len(tr.ear_samples))
            obs_span = max(6.0, min(60.0, t_s - tr.ear_samples[0][0]))
            raw_rate = float(len(tr.blink_timestamps)) * (60.0 / obs_span)
            tr.blink_rate_per_min = 0.80 * tr.blink_rate_per_min + 0.20 * min(55.0, raw_rate)

    def _update_person_gaze_lips_and_affect(
        self,
        tr: TrackedPersonState,
        obs: DetectedPersonObservation,
        t_s: float,
        total_people: int,
    ) -> None:
        tr.observed_frames += 1

        # 1. Gaze direction & on-screen attention %
        tr.smoothed_gaze_x = 0.35 * obs.gaze_x + 0.65 * tr.smoothed_gaze_x
        tr.smoothed_gaze_y = 0.35 * obs.gaze_y + 0.65 * tr.smoothed_gaze_y
        gx, gy = tr.smoothed_gaze_x, tr.smoothed_gaze_y
        if abs(gx) <= 0.28 and abs(gy) <= 0.26:
            tr.gaze_direction = "on_screen"
            tr.on_screen_frames += 1
        elif abs(gx) >= abs(gy):
            tr.gaze_direction = "looking_right" if gx > 0 else "looking_left"
        else:
            tr.gaze_direction = "looking_down" if gy > 0 else "looking_up"

        # 2. Screen-distance ergonomics (meaningful on single-person webcam)
        if total_people == 1 and obs.inter_ocular_norm is not None:
            if obs.inter_ocular_norm > 0.235:
                tr.distance_status = "too_close"
            elif obs.inter_ocular_norm < 0.052:
                tr.distance_status = "far"
            else:
                tr.distance_status = "optimal"
        else:
            tr.distance_status = "optimal"

        # 3. Cognitive micro-expression affect (confusion / concentration / jaw tension)
        if obs.confusion_score >= 0.44 and obs.brow_tension >= 0.25:
            tr.affect_state = "confused_or_frustrated"
        elif obs.jaw_tension >= 0.36:
            tr.affect_state = "tense"
        elif obs.confusion_score >= 0.24:
            tr.affect_state = "concentrating"
        else:
            tr.affect_state = "relaxed"

        # 4. Inner Lip MAR -> Yawn detector vs Syllabic Visual Lip-Speech Activity (AV-ASD)
        if obs.mouth_mar is not None:
            mar = float(obs.mouth_mar)
            if mar >= 0.50:
                if tr.yawn_open_since_t is None:
                    tr.yawn_open_since_t = t_s
                elif (t_s - tr.yawn_open_since_t) >= 1.25 and (t_s - tr.last_yawn_counted_t) >= 4.0:
                    tr.yawn_count += 1
                    tr.last_yawn_counted_t = t_s
                tr.lip_activity_score *= 0.65
            else:
                if tr.yawn_open_since_t is not None:
                    # Clear wide-open yawn samples so closing mouth after a yawn never mimics speech
                    tr.mar_window.clear()
                    tr.yawn_open_since_t = None
                tr.mar_window.append((t_s, mar))
                cutoff_lip = t_s - 1.15
                while tr.mar_window and tr.mar_window[0][0] < cutoff_lip:
                    tr.mar_window.popleft()

                if len(tr.mar_window) >= 5:
                    mars = np.asarray([m for _, m in tr.mar_window], dtype=np.float64)
                    std_mar = float(np.std(mars))
                    diffs = np.diff(mars)
                    # Require actual syllabic sign reversals (open-close-open cycles), rejecting monotonic steps
                    sig_diffs = diffs[np.abs(diffs) >= 0.010]
                    reversals = (
                        int(np.sum(sig_diffs[:-1] * sig_diffs[1:] < 0))
                        if len(sig_diffs) >= 2
                        else 0
                    )
                    if reversals >= 1:
                        raw_lip = min(1.0, (std_mar / 0.036) * min(1.0, 0.35 + 0.35 * reversals))
                    else:
                        raw_lip = 0.0
                    tr.lip_activity_score = 0.45 * raw_lip + 0.55 * tr.lip_activity_score
                else:
                    tr.lip_activity_score *= 0.70

            tr.is_speaking = tr.lip_activity_score >= 0.22
            if tr.is_speaking:
                tr.speaking_frames += 1

    def ingest_audio_pcm16(self, pcm_bytes: bytes, now_t: float, sample_rate: int = 16000) -> dict[str, Any] | None:
        """Analyzes a 16 kHz PCM16 voice chunk and attributes vocal stress to the lip-matched active speaker."""
        feat = analyze_pcm16_voice_chunk(pcm_bytes, sample_rate=sample_rate)
        if not feat.is_voiced:
            return None
        with self._lock:
            visible = self._visible_tracks_unlocked(now_t)
            lip_map = {tr.track_id: tr.lip_activity_score for tr in visible}
            speaker_tid, mode = attribute_voice_to_active_speaker(lip_map)
            if speaker_tid is not None and speaker_tid in self._tracks:
                tr = self._tracks[speaker_tid]
                tr.voice_profile.update_with_chunk(feat, now_t)
                return {
                    "speakerTrackId": speaker_tid,
                    "speakerTag": tr.display_name(len(visible)),
                    "attributionMode": mode,
                    "f0Hz": feat.f0_hz,
                    "voiceState": tr.voice_profile.voice_state,
                    "voiceStressScore": round(tr.voice_profile.voice_stress_score, 1),
                }
            return {
                "speakerTrackId": None,
                "attributionMode": mode,
                "f0Hz": feat.f0_hz,
            }

    def build_session_summary(self, now_t: float) -> dict[str, Any]:
        """Builds a complete end-of-stream session recap across all tracked participants."""
        with self._lock:
            tracks = sorted(
                self._tracks.values(),
                key=lambda t: int(t.track_id[1:]) if t.track_id[1:].isdigit() else 99,
            )
            total = len(tracks)
            participants_summary: list[dict[str, Any]] = []
            for tr in tracks:
                dur_s = max(0.0, tr.last_seen_t - tr.first_seen_t)
                avg_bpm = round(float(np.mean(tr.all_session_bpms)), 1) if tr.all_session_bpms else tr.last_valid_bpm
                min_bpm = round(float(np.min(tr.all_session_bpms)), 1) if tr.all_session_bpms else tr.last_valid_bpm
                max_bpm = round(float(np.max(tr.all_session_bpms)), 1) if tr.all_session_bpms else tr.last_valid_bpm
                avg_stress = (
                    round(float(np.mean(tr.all_session_stress)), 1)
                    if tr.all_session_stress
                    else round(tr.stress_score, 1)
                )
                peak_stress = round(max(tr.peak_stress_score, tr.stress_score), 1)
                att_pct = tr.attention_pct()
                spk_pct = tr.speaking_pct()
                slouch_min = round(tr.active_slouch_seconds(now_t) / 60.0, 2)
                vd = tr.voice_profile.to_dict(now_t)
                v_score = vd.get("voice_stress_score")
                participants_summary.append(
                    {
                        "track_id": tr.track_id,
                        "tag": tr.display_name(total),
                        "position_hint": tr.position_hint,
                        "duration_s": round(dur_s, 1),
                        "avg_heart_rate_bpm": round(avg_bpm, 1) if avg_bpm is not None else None,
                        "min_heart_rate_bpm": round(min_bpm, 1) if min_bpm is not None else None,
                        "max_heart_rate_bpm": round(max_bpm, 1) if max_bpm is not None else None,
                        "peak_heart_rate_bpm": round(max_bpm, 1) if max_bpm is not None else None,
                        "avg_stress_score": avg_stress,
                        "peak_stress_score": peak_stress,
                        "peak_stress_at_s": round(tr.peak_stress_t, 1),
                        "final_stress_state": tr.stress_state,
                        "attention_pct": att_pct,
                        "attention_on_screen_pct": att_pct,
                        "dominant_gaze": tr.gaze_direction,
                        "speaking_pct": spk_pct,
                        "slouch_duration_min": slouch_min,
                        "total_blinks": tr.total_blinks_session,
                        "total_yawns": tr.yawn_count,
                        "yawn_count": tr.yawn_count,
                        "final_posture_state": tr.posture_state,
                        "dominant_affect": tr.affect_state,
                        "final_affect_state": tr.affect_state,
                        "voice_state": vd.get("voice_state"),
                        "voice_baseline_f0_hz": vd.get("voice_baseline_f0_hz"),
                        "voice_stress_score": v_score,
                        "avg_voice_stress_score": v_score,
                        "peak_voice_stress_score": v_score,
                        "voice_pitch_shift_pct": vd.get("voice_pitch_shift_pct"),
                        "voice_attributed_chunks": tr.voice_profile.voiced_chunks_attributed,
                        "bpmHistory": list(tr.bpm_history),
                        "stressHistory": list(tr.stress_history),
                        "recognized_profile_id": tr.recognized_profile_id,
                    }
                )
            return {
                "sessionDurationSeconds": round(now_t, 1),
                "participantCount": total,
                "participants": participants_summary,
            }

    def _update_person_posture(self, tr: TrackedPersonState, obs: DetectedPersonObservation, t_s: float) -> None:
        tr.last_posture_t = t_s

        if obs.shoulder_tilt_deg is not None:
            tr.smoothed_shoulder_tilt_deg = 0.25 * obs.shoulder_tilt_deg + 0.75 * tr.smoothed_shoulder_tilt_deg

        raw_slouch = False
        angle_est = tr.posture_angle_deg

        if obs.neck_extension_ratio is not None and obs.neck_extension_ratio > 0.05:
            if tr.baseline_neck_ratio is None:
                tr.neck_calibration_samples.append(obs.neck_extension_ratio)
                if len(tr.neck_calibration_samples) >= 12:
                    tr.baseline_neck_ratio = float(np.percentile(tr.neck_calibration_samples, 75))
            tr.smoothed_neck_ratio = (
                obs.neck_extension_ratio
                if tr.smoothed_neck_ratio is None
                else (0.30 * obs.neck_extension_ratio + 0.70 * tr.smoothed_neck_ratio)
            )
            ref_neck = tr.baseline_neck_ratio or max(0.46, tr.smoothed_neck_ratio)
            rel_neck = tr.smoothed_neck_ratio / max(ref_neck, 0.15)
            angle_est = max(
                48.0,
                min(90.0, 88.0 - max(0.0, 1.0 - rel_neck) * 105.0 - 0.55 * tr.smoothed_shoulder_tilt_deg),
            )
            thresh = 0.87 if tr.currently_slouching else 0.83
            tilt_thresh = 9.5 if tr.currently_slouching else 12.0
            raw_slouch = (rel_neck < thresh) or (tr.smoothed_shoulder_tilt_deg > tilt_thresh)
        elif obs.face_pitch_ratio is not None:
            if tr.baseline_pitch_ratio is None:
                tr.pitch_calibration_samples.append(obs.face_pitch_ratio)
                if len(tr.pitch_calibration_samples) >= 12:
                    tr.baseline_pitch_ratio = float(np.percentile(tr.pitch_calibration_samples, 75))
            ref_pitch = tr.baseline_pitch_ratio or max(0.54, obs.face_pitch_ratio)
            rel_pitch = obs.face_pitch_ratio / max(ref_pitch, 0.20)
            angle_est = max(52.0, min(90.0, 87.0 - max(0.0, 1.0 - rel_pitch) * 95.0))
            thresh = 0.86 if tr.currently_slouching else 0.82
            raw_slouch = rel_pitch < thresh

        tr.posture_angle_deg = 0.30 * angle_est + 0.70 * tr.posture_angle_deg

        # Temporal debounce (0.65s) so posture state never flickers on brief head nods
        if raw_slouch:
            tr.raw_upright_streak_since_t = None
            if tr.raw_slouch_streak_since_t is None:
                tr.raw_slouch_streak_since_t = t_s
            if not tr.currently_slouching and (t_s - tr.raw_slouch_streak_since_t) >= 0.65:
                tr.currently_slouching = True
                tr.slouch_started_t = tr.raw_slouch_streak_since_t
            if tr.currently_slouching:
                tr.posture_state = (
                    "leaning"
                    if tr.smoothed_shoulder_tilt_deg > 11.5 and tr.posture_angle_deg > 73.0
                    else "slouching"
                )
        else:
            tr.raw_slouch_streak_since_t = None
            if tr.raw_upright_streak_since_t is None:
                tr.raw_upright_streak_since_t = t_s
            if tr.currently_slouching and (t_s - tr.raw_upright_streak_since_t) >= 0.65:
                if tr.slouch_started_t is not None:
                    tr.cumulative_slouch_s += max(0.0, t_s - tr.slouch_started_t)
                tr.currently_slouching = False
                tr.slouch_started_t = None
                tr.posture_state = "upright"

    def _update_person_stress_and_fatigue(self, tr: TrackedPersonState, now_t: float) -> None:
        perclos_component = min(62.0, tr.perclos_pct * 3.1)
        low_ear_component = max(0.0, (0.245 - tr.smoothed_ear) * 240.0)
        blink_fatigue = 0.0
        if tr.blink_rate_per_min < 7.0:
            blink_fatigue = (7.0 - tr.blink_rate_per_min) * 2.5
        elif tr.blink_rate_per_min > 26.0:
            blink_fatigue = min(18.0, (tr.blink_rate_per_min - 26.0) * 1.1)
        yawn_fatigue = min(24.0, tr.yawn_count * 8.0)
        slouch_min = tr.active_slouch_seconds(now_t) / 60.0
        posture_fatigue = min(18.0, slouch_min * 0.45)

        raw_fatigue = max(
            4.0,
            min(100.0, 8.0 + perclos_component + low_ear_component + blink_fatigue + yawn_fatigue + posture_fatigue),
        )
        tr.fatigue_score = 0.22 * raw_fatigue + 0.78 * tr.fatigue_score

        # Hysteresis bands for fatigue_state
        f_prev = tr.fatigue_state
        if tr.perclos_pct >= 18.0 or tr.fatigue_score >= (69.0 if f_prev == "drowsy" else 74.0):
            tr.fatigue_state = "drowsy"
        elif tr.fatigue_score >= (43.0 if f_prev in ("fatigued", "drowsy") else 48.0):
            tr.fatigue_state = "fatigued"
        elif tr.blink_rate_per_min < 7.2 or tr.fatigue_score >= (25.0 if f_prev != "alert" else 30.0):
            tr.fatigue_state = "mild_eye_strain"
        else:
            tr.fatigue_state = "alert"

        bpm = tr.last_valid_bpm if tr.last_valid_bpm is not None else (tr.latest_rppg.heart_rate_bpm if tr.latest_rppg else None)
        hrv = tr.latest_rppg.hrv_rmssd_ms if tr.latest_rppg else None
        ref_bpm = tr.baseline_bpm or 72.0

        hr_component = 14.0
        if bpm is not None:
            delta_bpm = max(0.0, bpm - min(ref_bpm, 76.0))
            abs_excess = max(0.0, bpm - 82.0)
            hr_component = min(46.0, 10.0 + delta_bpm * 1.35 + abs_excess * 0.85)

        hrv_component = 0.0
        if hrv is not None:
            if hrv < 32.0:
                hrv_component = min(26.0, (32.0 - hrv) * 1.15)
            elif hrv > 52.0:
                hrv_component = -6.0

        tension_component = min(22.0, tr.smoothed_tension * 34.0)
        blink_stress = 8.0 if (tr.blink_rate_per_min < 6.0 or tr.blink_rate_per_min > 28.0) else 0.0
        posture_stress = (9.0 if tr.posture_state != "upright" else 0.0) + min(12.0, slouch_min * 0.35)

        visual_cardiac_stress = max(
            6.0,
            min(100.0, hr_component + hrv_component + tension_component + blink_stress + posture_stress),
        )
        # Fuse Lip-Attributed Personal-Baseline Voice Stress when recently active (<6s)
        if tr.voice_profile.voiced_chunks_attributed > 0 and (now_t - tr.voice_profile.last_voiced_t) <= 6.0:
            raw_stress = 0.74 * visual_cardiac_stress + 0.26 * tr.voice_profile.voice_stress_score
        else:
            raw_stress = visual_cardiac_stress

        tr.stress_score = 0.20 * raw_stress + 0.80 * tr.stress_score
        tr.all_session_stress.append(round(tr.stress_score, 1))
        if tr.stress_score > tr.peak_stress_score:
            tr.peak_stress_score = tr.stress_score
            tr.peak_stress_t = now_t

        # Record per-person time-series ring buffers (~0.65s cadence) so multi-person charts stay strictly separated
        if (now_t - tr.last_history_sample_t) >= 0.65 or len(tr.stress_history) == 0:
            tr.last_history_sample_t = now_t
            tr.stress_history.append(round(tr.stress_score, 1))
            tr.gaze_history.append(round(tr.attention_pct(), 1))
            vd_now = tr.voice_profile.to_dict(now_t)
            v_val = vd_now.get("voice_stress_score")
            tr.voice_history.append(round(float(v_val) if v_val is not None else (tr.lip_activity_score * 100.0), 1))
            tr.eye_history.append(round(tr.smoothed_ear * 100.0, 1))
            tr.posture_history.append(round(tr.posture_angle_deg, 1))

        # Hysteresis (+/- 3.5 pts) so stress badge color never flickers on boundary values
        s_prev = tr.stress_state
        if tr.stress_score >= (67.0 if s_prev == "stressed" else 72.0):
            tr.stress_state = "stressed"
        elif tr.stress_score >= (47.0 if s_prev in ("elevated", "stressed") else 52.0):
            tr.stress_state = "elevated"
        elif tr.stress_score >= (27.0 if s_prev != "calm" else 32.0):
            tr.stress_state = "focused"
        else:
            tr.stress_state = "calm"


def _stress_badge_bgr(stress_state: str, fatigue_state: str) -> tuple[int, int, int]:
    if stress_state == "stressed" or fatigue_state == "drowsy":
        return (65, 70, 240)
    if stress_state == "elevated" or fatigue_state == "fatigued":
        return (45, 175, 250)
    return (95, 220, 95)


def draw_sentinel_hud_canvas(
    frame_bgr: np.ndarray,
    tracks: list[TrackedPersonState],
    now_t: float,
    focused_track_id: str | None = None,
) -> np.ndarray:
    """Draws stabilized multi-person tagged boxes, eye/posture vectors, stress badges, and bottom HUD."""
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    total = len(tracks)

    primary: TrackedPersonState | None = None
    if tracks:
        primary = next((t for t in tracks if t.track_id == focused_track_id), None)
        if primary is None:
            primary = max(tracks, key=lambda t: t.bbox[2] * t.bbox[3])

    for tr in tracks:
        color = TRACK_COLORS_BGR[tr.color_idx % len(TRACK_COLORS_BGR)]
        status_bgr = _stress_badge_bgr(tr.stress_state, tr.fatigue_state)
        raw_fx, raw_fy, raw_fw, raw_fh = tr.render_bbox
        # Skip stale boxes whose center falls outside current frame bounds during a crop transition
        if raw_fx + raw_fw * 0.5 < 0 or raw_fx + raw_fw * 0.5 > w or raw_fy + raw_fh * 0.5 < 0 or raw_fy + raw_fh * 0.5 > h:
            continue
        fx = max(0, min(w - 2, raw_fx))
        fy = max(0, min(h - 2, raw_fy))
        fw = max(2, min(w - fx, raw_fw))
        fh = max(2, min(h - fy, raw_fh))
        is_focus = primary is not None and tr.track_id == primary.track_id
        freshly_seen = (now_t - tr.last_seen_t) <= 0.30

        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), color, 3 if is_focus else 2)

        # Only render fine inner landmarks when freshly observed on this frame (prevents floating lines while coasting)
        if freshly_seen:
            for rx, ry, rw, rh in tr.latest_rois[:1]:
                cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), (75, 235, 120), 1)
            for eye_pts in tr.latest_eye_contours:
                if len(eye_pts) >= 4:
                    pts = np.asarray(eye_pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(canvas, [pts], isClosed=True, color=(255, 230, 80), thickness=1, lineType=cv2.LINE_AA)
            # Draw 3D iris centers + live Gaze Vector Arrow ("where someone looks")
            for ix, iy in tr.latest_iris_points:
                cv2.circle(canvas, (ix, iy), 2, (255, 240, 60), -1, lineType=cv2.LINE_AA)
            if tr.latest_iris_points:
                mid_ex = int(round(np.mean([p[0] for p in tr.latest_iris_points])))
                mid_ey = int(round(np.mean([p[1] for p in tr.latest_iris_points])))
                arrow_len = max(22.0, 0.24 * fw)
                end_gx = int(round(mid_ex + tr.smoothed_gaze_x * arrow_len))
                end_gy = int(round(mid_ey + tr.smoothed_gaze_y * arrow_len))
                gaze_col = (120, 250, 120) if tr.gaze_direction == "on_screen" else (55, 195, 255)
                cv2.arrowedLine(
                    canvas,
                    (mid_ex, mid_ey),
                    (end_gx, end_gy),
                    gaze_col,
                    2,
                    line_type=cv2.LINE_AA,
                    tipLength=0.28,
                )
            if tr.latest_shoulders is not None:
                p_ls, p_rs = tr.latest_shoulders
                posture_col = (85, 235, 120) if tr.posture_state == "upright" else (60, 140, 250)
                cv2.line(canvas, p_ls, p_rs, posture_col, 2, lineType=cv2.LINE_AA)

        # Individual Stress Progress Bar anchored along bottom edge of EVERY person's bounding box
        bar_h = max(5, min(8, int(round(fh * 0.045))))
        bar_y0 = min(h - bar_h - 1, max(0, fy + fh - bar_h))
        bar_x0 = max(0, fx)
        bar_x1 = min(w - 1, fx + fw)
        if bar_x1 > bar_x0 + 10:
            cv2.rectangle(canvas, (bar_x0, bar_y0), (bar_x1, bar_y0 + bar_h), (26, 30, 36), -1)
            fill_frac = max(0.06, min(1.0, float(tr.stress_score) / 100.0))
            fill_x1 = bar_x0 + max(3, int(round((bar_x1 - bar_x0) * fill_frac)))
            cv2.rectangle(canvas, (bar_x0, bar_y0), (fill_x1, bar_y0 + bar_h), status_bgr, -1)

        name = tr.display_name(total)
        tag_prefix = f"{tr.track_id}:{name}" if name != tr.track_id else tr.track_id
        disp_bpm = (
            tr.last_valid_bpm
            if tr.last_valid_bpm is not None
            else (tr.latest_rppg.heart_rate_bpm if tr.latest_rppg else None)
        )
        bpm_txt = f"{disp_bpm:.0f} BPM" if disp_bpm is not None else "HR..."
        if tr.feed_status == "video_frozen":
            bpm_txt = f"{bpm_txt} [FROZEN]"
        elif tr.feed_status == "lagging":
            bpm_txt = f"{bpm_txt} [LAG]"
        speak_txt = " | SPEAKING" if tr.is_speaking else ""
        label = f"{tag_prefix} | {bpm_txt} | {tr.stress_state.upper()} ({tr.stress_score:.0f}){speak_txt}"

        font_scale = max(0.38, min(0.54, w / 1150.0))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ly = max(th + 8, fy - 4)
        cv2.rectangle(canvas, (fx, ly - th - 7), (min(w - 2, fx + tw + 12), ly + 3), status_bgr, -1)
        cv2.putText(
            canvas,
            label,
            (fx + 6, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    hud_h = max(56, int(0.16 * h))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, h - hud_h), (w, h), (16, 20, 26), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)

    if primary is not None:
        p_name = primary.display_name(total)
        p_bpm = (
            primary.last_valid_bpm
            if primary.last_valid_bpm is not None
            else (primary.latest_rppg.heart_rate_bpm if primary.latest_rppg else None)
        )
        bpm_str = (
            f"{p_bpm:.1f} BPM"
            if p_bpm is not None
            else f"warmup ({now_t - primary.first_seen_t:.1f}s)"
        )
        slouch_s = primary.active_slouch_seconds(now_t)
        posture_str = (
            f"{primary.posture_state.upper()} ({slouch_s / 60.0:.1f}m)"
            if slouch_s >= 15.0 or primary.posture_state != "upright"
            else "UPRIGHT"
        )
        gaze_txt = primary.gaze_direction.replace("looking_", "look ").replace("_", " ")
        voice_txt = primary.voice_profile.voice_state
        if w < 520:
            line1 = f"[{primary.track_id} {p_name}] {bpm_str} | STRESS {primary.stress_score:.0f}/100"
            line2 = f"Gaze: {gaze_txt} ({primary.attention_pct():.0f}%) | {posture_str} | {voice_txt}"
        else:
            line1 = (
                f"[{primary.track_id} {p_name}] HR: {bpm_str} | "
                f"STRESS: {primary.stress_state.upper()} ({primary.stress_score:.0f}/100) | GAZE: {gaze_txt} ({primary.attention_pct():.0f}%)"
            )
            line2 = (
                f"Blinks: {primary.blink_rate_per_min:.0f}/m | Yawns: {primary.yawn_count} | "
                f"Posture: {posture_str} | Affect: {primary.affect_state} | Voice: {voice_txt}"
            )
        hdr_col = _stress_badge_bgr(primary.stress_state, primary.fatigue_state)
    else:
        line1 = "BIOMETRIC & FOCUS SENTINEL: scanning..." if w < 520 else "BIOMETRIC & FOCUS SENTINEL: scanning for faces..."
        line2 = "Mark screen region or show face" if w < 520 else "Select webcam or shared meeting screen/window"
        hdr_col = (180, 200, 220)

    s1 = max(0.36, min(0.60, w / 950.0))
    s2 = max(0.32, min(0.46, w / 1100.0))
    cv2.putText(canvas, line1, (12, h - hud_h + int(0.44 * hud_h)), cv2.FONT_HERSHEY_SIMPLEX, s1, hdr_col, 2, cv2.LINE_AA)
    cv2.putText(
        canvas, line2, (12, h - hud_h + int(0.82 * hud_h)), cv2.FONT_HERSHEY_SIMPLEX, s2, (215, 225, 235), 1, cv2.LINE_AA
    )
    return canvas


def build_coaching_assessment(person_bio: dict[str, Any]) -> dict[str, Any]:
    """Synthesizes structured stress, fatigue, and posture verdicts + proactive AI coach guidance."""
    tag = person_bio.get("tag") or person_bio.get("track_id") or "User"
    bpm = person_bio.get("heart_rate_bpm")
    hrv = person_bio.get("hrv_rmssd_ms")
    stress_score = float(person_bio.get("stress_score") or 0.0)
    stress_state = str(person_bio.get("stress_state") or "calm")
    fatigue_score = float(person_bio.get("fatigue_score") or 0.0)
    fatigue_state = str(person_bio.get("fatigue_state") or "alert")
    posture_state = str(person_bio.get("posture_state") or "upright")
    slouch_min = float(person_bio.get("slouch_duration_min") or 0.0)
    blink_rate = float(person_bio.get("blink_rate_per_min") or 15.0)
    perclos = float(person_bio.get("perclos_pct") or 0.0)

    is_stressed = stress_score >= 65.0 or stress_state == "stressed"
    is_fatigued = fatigue_score >= 48.0 or perclos >= 15.0 or fatigue_state in ("fatigued", "drowsy")
    is_slouching = posture_state != "upright" or slouch_min >= 15.0

    findings: list[str] = []
    actions: list[str] = []

    if is_stressed:
        hr_detail = (
            f"HR {bpm} BPM" + (f" with suppressed HRV ({hrv} ms)" if hrv is not None else "")
            if bpm
            else "elevated autonomic tension"
        )
        findings.append(f"{tag} shows elevated physiological stress ({stress_score:.0f}/100, {hr_detail}).")
        actions.append(
            "Step away for a 5-minute walk and take 4 slow physiological sighs before diving into complex debugging."
        )
    elif stress_score >= 50.0:
        findings.append(f"{tag} is under moderate-to-high cognitive load ({stress_score:.0f}/100).")

    if is_slouching:
        dur_txt = f" for {slouch_min:.1f} minutes" if slouch_min >= 0.5 else ""
        findings.append(f"Posture is {posture_state}{dur_txt} (neck alignment {person_bio.get('posture_angle_deg')} deg).")
        actions.append("Reset posture: stand up, roll shoulders back, and raise screen eye-level.")

    if is_fatigued:
        findings.append(
            f"Ocular fatigue detected ({fatigue_state}, PERCLOS {perclos:.1f}%, blink rate {blink_rate:.1f}/min)."
        )
        actions.append("Apply the 20-20-20 eye reset (look 20 feet away for 20 seconds) and hydrate.")
    elif blink_rate < 7.5:
        findings.append(f"Screen-stare tunnel vision detected (low blink rate {blink_rate:.1f}/min).")
        actions.append("Consciously blink and relax eye focus for 15 seconds.")

    if not findings:
        findings.append(
            f"{tag} looks calm, alert, and upright (stress {stress_score:.0f}/100, HR {bpm or 'acquiring'} BPM)."
        )
        actions.append("Biometrics are in an optimal flow zone — clear to proceed at full depth.")

    overall_alert = (
        "break_recommended"
        if (is_stressed or (is_fatigued and is_slouching) or slouch_min >= 35.0)
        else ("gentle_posture_or_eye_nudge" if (is_slouching or is_fatigued) else "optimal_flow")
    )

    return {
        "subject": tag,
        "track_id": person_bio.get("track_id"),
        "overall_status": overall_alert,
        "is_stressed": is_stressed,
        "is_fatigued": is_fatigued,
        "is_slouching": is_slouching,
        "stress_score": stress_score,
        "stress_state": stress_state,
        "fatigue_score": fatigue_score,
        "fatigue_state": fatigue_state,
        "posture_state": posture_state,
        "slouch_duration_min": slouch_min,
        "heart_rate_bpm": bpm,
        "hrv_rmssd_ms": hrv,
        "findings": findings,
        "coaching_recommendation": " ".join(actions),
    }


def run_biometric_focus_sentinel_stream(
    stream_url: str,
    stop_event: threading.Event,
    tracker: MultiPersonSentinelTracker,
    max_people: int = 6,
    update_interval_ms: int = 750,
    overlay_interval_ms: int = 70,
    on_telemetry: Callable[[dict[str, Any]], None] | None = None,
    on_overlay_jpeg: Callable[[bytes, int], None] | None = None,
    poll_external_tags: Callable[[], tuple[dict[str, str], str | None] | None] | None = None,
    poll_external_audio_pcm16: Callable[[], list[bytes]] | None = None,
    get_crop_region: Callable[[], tuple[float, float, float, float] | None] | None = None,
) -> None:
    """Runs the decoupled zero-backlog OpenCV + MediaPipe multi-person Biometric & Focus Sentinel.

    For live streams:
    - Fast main loop (15-25 fps, 0 ms lag) drains LatestFrameGrabber, samples full-FPS skin & background
      RGB on active tracks, and pushes smooth real-time annotated HUD frames in strict monotonic order.
    - Async MediaPipe worker thread processes only the newest frame slot (0 queue buildup) to update
      478-landmark FaceMesh EAR/blinks/ROIs and 33-landmark Pose posture vectors without blocking video.
    """
    import cv2

    update_s = max(0.35, update_interval_ms / 1000.0)
    overlay_s = max(0.055, overlay_interval_ms / 1000.0)

    target = resolve_video_capture_target(stream_url)
    is_file_source = isinstance(target, str) and Path(target).exists()

    detector = MultiPersonBiometricDetector(max_people=max_people)
    cap = _open_opencv_capture(target)

    if is_file_source:
        try:
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
            if not (5.0 <= src_fps <= 120.0):
                src_fps = 20.0
            last_update_wall = 0.0
            last_overlay_wall = 0.0
            frame_idx = 0
            overlay_seq = 0

            while not stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if get_crop_region is not None:
                    frame = apply_normalized_crop_bgr(frame, get_crop_region())
                now_wall = time.monotonic()
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                t_s = (pos_msec / 1000.0) if pos_msec > 0 and frame_idx > 0 else (frame_idx / src_fps)

                h_img, w_img = frame.shape[:2]
                recompute_vitals = (now_wall - last_update_wall) >= update_s
                bg_rgb = extract_background_ref_rgb(frame, None)
                observations = detector.detect(
                    frame,
                    t_s=t_s,
                    run_pose=(frame_idx % 2 == 0),
                    run_tile_supplement=(frame_idx % 2 == 0),
                )
                tracks = tracker.update_frame(
                    observations=observations,
                    t_s=t_s,
                    frame_w=w_img,
                    frame_h=h_img,
                    recompute_vitals=recompute_vitals,
                    append_rppg=True,
                    bg_rgb=bg_rgb,
                )
                tracker.try_recognize_tracks_on_frame(frame, t_s)
                frame_idx += 1

                if recompute_vitals:
                    last_update_wall = now_wall
                    snap = tracker.snapshot_for_person(t_s, None)
                    snap["detectorBackend"] = detector.backend_name
                    if on_telemetry is not None:
                        on_telemetry(snap)

                if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                    last_overlay_wall = now_wall
                    overlay_seq += 1
                    snap_focus = tracker.snapshot_for_person(t_s, None).get("focusedTrackId")
                    canvas = draw_sentinel_hud_canvas(frame, tracks, t_s, focused_track_id=snap_focus)
                    ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                    if ok_enc:
                        on_overlay_jpeg(buf.tobytes(), overlay_seq)

                stop_event.wait(1.0 / src_fps)
        finally:
            cap.release()
            detector.close()
        return

    # Live stream decoupled zero-lag pipeline
    grabber = LatestFrameGrabber(cap, stop_event)
    infer_cond = threading.Condition()
    infer_slot: dict[str, Any] = {"seq": 0, "t_s": 0.0, "frame": None}

    def async_mediapipe_worker() -> None:
        last_inf_seq = 0
        inf_count = 0
        while not stop_event.is_set():
            with infer_cond:
                if infer_slot["seq"] == last_inf_seq and not stop_event.is_set():
                    infer_cond.wait(timeout=0.5)
                if stop_event.is_set():
                    break
                cur_seq = int(infer_slot["seq"])
                if cur_seq == last_inf_seq or infer_slot["frame"] is None:
                    continue
                inf_frame = infer_slot["frame"]
                inf_t_s = float(infer_slot["t_s"])
                last_inf_seq = cur_seq

            try:
                h_i, w_i = inf_frame.shape[:2]
                bg_rgb = extract_background_ref_rgb(inf_frame, None)
                obs = detector.detect(
                    inf_frame,
                    t_s=inf_t_s,
                    run_pose=(inf_count % 2 == 0),
                    run_tile_supplement=(inf_count % 2 == 0),
                )
                # Append initial rPPG sample only when bootstrapping brand-new tracks without ROIs yet
                has_existing_tracks = tracker.snapshot_for_person(inf_t_s, None).get("participantCount", 0) > 0
                tracker.update_frame(
                    observations=obs,
                    t_s=inf_t_s,
                    frame_w=w_i,
                    frame_h=h_i,
                    recompute_vitals=False,
                    append_rppg=(not has_existing_tracks),
                    bg_rgb=bg_rgb,
                )
                tracker.try_recognize_tracks_on_frame(inf_frame, inf_t_s)
                inf_count += 1
            except Exception as exc:
                logger.debug("Async MediaPipe inference step warning: %s", exc)

    mp_thread = threading.Thread(target=async_mediapipe_worker, name="sentinel-async-mediapipe", daemon=True)
    mp_thread.start()

    try:
        last_grab_seq = 0
        last_update_wall = 0.0
        last_overlay_wall = 0.0
        last_tag_poll_wall = 0.0
        last_audio_poll_wall = 0.0
        overlay_seq = 0
        no_frame_timeouts = 0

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
            now_wall = time.monotonic()

            # Hand latest frame to async MediaPipe thread without blocking live video!
            with infer_cond:
                infer_slot["seq"] = seq
                infer_slot["t_s"] = t_s
                infer_slot["frame"] = frame
                infer_cond.notify()

            if poll_external_tags is not None and (now_wall - last_tag_poll_wall) >= 0.8:
                last_tag_poll_wall = now_wall
                ext = poll_external_tags()
                if ext is not None:
                    ext_tags, ext_focus = ext
                    tracker.apply_external_tags(ext_tags, ext_focus)

            if poll_external_audio_pcm16 is not None and (now_wall - last_audio_poll_wall) >= 0.35:
                last_audio_poll_wall = now_wall
                for pcm_chunk in poll_external_audio_pcm16():
                    tracker.ingest_audio_pcm16(pcm_chunk, t_s)

            recompute_vitals = (now_wall - last_update_wall) >= update_s
            tracks = tracker.fast_sample_live_frame(frame, t_s, recompute_vitals=recompute_vitals)

            if recompute_vitals:
                last_update_wall = now_wall
                snap = tracker.snapshot_for_person(t_s, None)
                snap["detectorBackend"] = detector.backend_name
                if on_telemetry is not None:
                    on_telemetry(snap)

            if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                overlay_seq += 1
                snap_focus = tracker.snapshot_for_person(t_s, None).get("focusedTrackId")
                canvas = draw_sentinel_hud_canvas(frame, tracks, t_s, focused_track_id=snap_focus)
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                if ok_enc:
                    on_overlay_jpeg(buf.tobytes(), overlay_seq)
    finally:
        stop_event.set()
        with infer_cond:
            infer_cond.notify_all()
        mp_thread.join(timeout=1.5)
        grabber.close_and_release()
        detector.close()
