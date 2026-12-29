"""Additive-Layer Multi-Feed VideoSessionPipeline for augmented-vision-mcp (AGPL-3.0-only).

Decodes each video feed (Webcam, Screen, Part of Screen, CCTV RTSP, or video file) **once**
per frame, shares MediaPipe/detector perception across all active layers, composites one
clean `overlay.mjpg`, and fans out typed SSE/NDJSON/CloudEvents via TelemetryStreamHub.

Supported additive vision layers:
- `biometrics`: Multi-person rPPG heart rate, HRV, stress, blinks, gaze, posture
- `lip_reading`: Aligned 88x88 mouth ROI + CTC ONNX VSR (opt-in) -> `lip_candidates` SSE
- `object_counter`: YOLOX ONNX / OpenCV MOG2 + ByteTrack + drawable `IN/OUT` tripwire
- `screen_copilot`: Structural change detection + RapidOCR -> `screen_change` SSE
- `visual_watcher`: Natural-language open-vocab + MediaPipe HandLandmarker -> `visual_trigger`
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import secrets
import threading
import time
from typing import Any
from urllib import request as urllib_request

import numpy as np

from augmented_vision_mcp.avatar_head import AvatarHeadLayer, extract_pose_and_blendshapes
from augmented_vision_mcp.biometric_sentinel import (
    FACE_LANDMARKER_URL,
    LatestFrameGrabber,
    MultiPersonSentinelTracker,
    _ensure_mediapipe_model,
    _observation_from_mediapipe_face,
    apply_normalized_crop_bgr,
    draw_sentinel_hud_canvas,
)
from augmented_vision_mcp.face_puppet import FacePuppetEngine
from augmented_vision_mcp.face_recognition import (
    get_face_profile_store,
    is_face_recognition_enabled,
)
from augmented_vision_mcp.rppg_opencv import (
    _open_opencv_capture,
    extract_background_ref_rgb,
    resolve_video_capture_target,
)
from augmented_vision_mcp.lip_reading import (
    LipReadingLatticeDecoder,
    _draw_lip_hud,
    extract_mouth_observation_from_landmarks,
)
from augmented_vision_mcp.object_counter import (
    DEFAULT_COUNT_CLASSES,
    OpenCvMotionBlobDetector,
    OptionalYoloxOnnxDetector,
    SimpleByteTracker,
    _draw_counter_hud,
)
from augmented_vision_mcp.screen_copilot import (
    OptionalRapidOcr,
    _compute_ocr_delta,
    _draw_copilot_hud,
    compute_structural_change,
)
from augmented_vision_mcp.studio_layers import (
    AirDrawingLayer,
    Mp4StreamRecorder,
    PrivacyShieldLayer,
    RocketLauncherLayer,
    StyleFilterLayer,
    apply_mandatory_ai_watermark,
    get_recording_directory,
)
from augmented_vision_mcp.telemetry_stream import TelemetryStreamHub
from augmented_vision_mcp.virtual_camera import UnityCaptureCameraWriter, V4l2LoopbackCameraWriter
from augmented_vision_mcp.visual_watcher import (
    VisualWatchRule,
    _create_hand_landmarker,
    _detect_hands_in_frame,
    _draw_watcher_hud,
    evaluate_watch_match,
    query_wants_hand_detection,
    resolve_query_target_classes,
)

logger = logging.getLogger("augmented_vision_mcp.pipeline")

ANALYTICS_LAYERS: frozenset[str] = frozenset(
    {"biometrics", "lip_reading", "object_counter", "screen_copilot", "visual_watcher"}
)
STUDIO_LAYERS: frozenset[str] = frozenset(
    {"avatar_head", "face_puppet", "air_drawing", "rocket_launcher", "privacy_shield", "style_filter"}
)
SUPPORTED_VISION_LAYERS: frozenset[str] = ANALYTICS_LAYERS | STUDIO_LAYERS
WATERMARK_TRIGGERING_LAYERS: frozenset[str] = STUDIO_LAYERS


def _create_video_face_landmarker(max_people: int = 4) -> tuple[Any | None, Any | None]:
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = _ensure_mediapipe_model("face_landmarker.task", FACE_LANDMARKER_URL)
        if model_path is None:
            return None, None
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max(1, min(6, int(max_people))),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        return vision.FaceLandmarker.create_from_options(opts), mp
    except Exception as exc:
        logger.warning("FaceLandmarker unavailable in VideoSessionPipeline: %s", exc)
        return None, None


@dataclass
class VisionFeedSession:
    feed_id: str
    stream_url: str
    label: str
    stop_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    layers: dict[str, dict[str, Any]] = field(default_factory=dict)
    crop_region: tuple[float, float, float, float] | None = None
    mirror_override: bool | None = None
    endpoints: dict[str, str] | None = None
    local_viewer: Any | None = None
    virtual_cam: V4l2LoopbackCameraWriter | UnityCaptureCameraWriter | None = None
    recorder: Mp4StreamRecorder | None = None
    writer_epoch: int = 1
    started_at: float = field(default_factory=time.time)

    # Analytics layer runtimes (initialized lazily when layer is added)
    biometric_tracker: MultiPersonSentinelTracker | None = None
    lip_decoder: LipReadingLatticeDecoder | None = None
    committed_lip_utterances: list[dict[str, Any]] = field(default_factory=list)
    counter_tracker: SimpleByteTracker | None = None
    counter_classes: set[str] = field(default_factory=lambda: set(DEFAULT_COUNT_CLASSES))
    watcher_rule: VisualWatchRule | None = None
    watcher_streak: int = 0
    watcher_last_trigger_wall: float = -1e9
    watcher_triggers_fired: int = 0
    copilot_prev_gray: np.ndarray | None = None
    copilot_prev_ocr: str = ""
    copilot_last_emit_wall: float = 0.0
    copilot_events: int = 0
    person_tags: dict[str, str] = field(default_factory=dict)

    # Studio & AR layer runtimes (initialized lazily when layer is added)
    face_puppet: FacePuppetEngine | None = None
    avatar_head: AvatarHeadLayer | None = None
    air_drawing: AirDrawingLayer | None = None
    rocket_launcher: RocketLauncherLayer | None = None
    privacy_shield: PrivacyShieldLayer | None = None
    style_filter: StyleFilterLayer | None = None

    latest_snapshot: dict[str, Any] = field(default_factory=dict)

    def active_layer_names(self) -> list[str]:
        with self.lock:
            return list(self.layers.keys())

    def add_layer(self, layer_name: str, config: dict[str, Any] | None = None) -> dict[str, Any]:
        lname = (layer_name or "").strip().lower()
        if lname not in SUPPORTED_VISION_LAYERS:
            raise ValueError(f"Unsupported vision layer '{layer_name}'. Valid: {sorted(SUPPORTED_VISION_LAYERS)}")
        cfg = dict(config or {})
        with self.lock:
            self.layers[lname] = cfg
            if lname == "biometrics":
                if self.biometric_tracker is None:
                    win_s = float(cfg.get("window_s", 10.0))
                    f_store = get_face_profile_store() if is_face_recognition_enabled() else None
                    self.biometric_tracker = MultiPersonSentinelTracker(
                        window_s=win_s,
                        max_people=6,
                        face_profile_store=f_store,
                        profile_namespace=str(cfg.get("profile_namespace") or "default"),
                    )
                    for tid, tname in self.person_tags.items():
                        self.biometric_tracker.set_tag(tid, tname)
            elif lname == "lip_reading":
                if self.lip_decoder is None:
                    self.lip_decoder = LipReadingLatticeDecoder(
                        monitor_id=self.feed_id,
                        vocabulary=cfg.get("vocabulary") or [],
                        cooldown_ms=int(cfg.get("cooldown_ms", 350)),
                    )
                elif cfg.get("vocabulary"):
                    self.lip_decoder.set_vocabulary(cfg["vocabulary"])
            elif lname == "object_counter":
                tw = cfg.get("tripwire")
                parsed_tw = None
                if isinstance(tw, dict) and all(k in tw for k in ("x1", "y1", "x2", "y2")):
                    parsed_tw = (float(tw["x1"]), float(tw["y1"]), float(tw["x2"]), float(tw["y2"]))
                if self.counter_tracker is None:
                    self.counter_tracker = SimpleByteTracker(tripwire=parsed_tw)
                elif parsed_tw is not None:
                    self.counter_tracker.set_tripwire(parsed_tw)
                if cfg.get("classes"):
                    self.counter_classes = {str(c).strip().lower() for c in cfg["classes"] if str(c or "").strip()}
            elif lname == "visual_watcher":
                self.watcher_rule = VisualWatchRule(
                    watch_query=str(cfg.get("watch_query") or "person"),
                    action_prompt=str(cfg.get("action_prompt") or ""),
                    auto_run_prompt=bool(cfg.get("auto_run_prompt", False)),
                    cooldown_s=float(cfg.get("cooldown_s", 30.0)),
                    confirm_frames=int(cfg.get("confirm_frames", 3)),
                    min_confidence=float(cfg.get("min_confidence", 0.40)),
                )
                self.watcher_streak = 0
            elif lname == "screen_copilot":
                self.copilot_prev_gray = None
                self.copilot_prev_ocr = ""
            elif lname == "face_puppet":
                self.face_puppet = FacePuppetEngine(
                    target_image_path=cfg.get("target_image_path"),
                    target_image_base64=cfg.get("target_image_base64"),
                    blend_mode=str(cfg.get("blend_mode") or "seamless"),
                    region=str(cfg.get("region") or "full_face"),
                )
            elif lname == "avatar_head":
                self.avatar_head = AvatarHeadLayer(cfg)
            elif lname == "air_drawing":
                self.air_drawing = AirDrawingLayer(thickness=int(cfg.get("thickness", 5)))
            elif lname == "rocket_launcher":
                if self.rocket_launcher is None:
                    self.rocket_launcher = RocketLauncherLayer(cfg)
                elif cfg:
                    self.rocket_launcher.configure(cfg)
            elif lname == "privacy_shield":
                self.privacy_shield = PrivacyShieldLayer(
                    mode=str(cfg.get("mode") or "all_faces"),
                    coast_s=float(cfg.get("coast_s", 0.55)),
                    dilation=float(cfg.get("dilation", 0.15)),
                )
            elif lname == "style_filter":
                self.style_filter = StyleFilterLayer(style=str(cfg.get("style") or "comic"))
        return {"feedId": self.feed_id, "layer": lname, "activeLayers": self.active_layer_names(), "config": cfg}

    def record_lip_utterance(self, ev: dict[str, Any]) -> None:
        if not ev or not ev.get("isFinal"):
            return
        hyps = ev.get("hypotheses") if isinstance(ev.get("hypotheses"), list) else []
        top1 = ""
        if hyps and isinstance(hyps[0], dict):
            top1 = str(hyps[0].get("text") or "").strip()
        if not top1:
            top1 = str(ev.get("top1Text") or "").strip()
        if not top1:
            return
        with self.lock:
            self.committed_lip_utterances.append(
                {
                    "utteranceId": ev.get("utteranceId"),
                    "trackId": ev.get("trackId") or "P1",
                    "personLabel": ev.get("personLabel") or ev.get("trackId") or "P1",
                    "text": top1,
                    "t_s": ev.get("t_s"),
                    "durationSec": ev.get("durationSec"),
                }
            )

    def get_lip_transcript_summary(self) -> dict[str, Any]:
        with self.lock:
            utts = list(self.committed_lip_utterances)
        return {
            "completeTranscript": " ".join(u["text"] for u in utts if u.get("text")),
            "utteranceCount": len(utts),
            "utterances": utts,
        }

    def remove_layer(self, layer_name: str) -> dict[str, Any]:
        lname = (layer_name or "").strip().lower()
        with self.lock:
            removed = self.layers.pop(lname, None) is not None
        out: dict[str, Any] = {
            "feedId": self.feed_id,
            "layer": lname,
            "removed": removed,
            "activeLayers": self.active_layer_names(),
        }
        if lname == "lip_reading":
            out.update(self.get_lip_transcript_summary())
        return out

    def configure_layer(self, layer_name: str, patch: dict[str, Any]) -> dict[str, Any]:
        lname = (layer_name or "").strip().lower()
        cfg = dict(patch or {})
        with self.lock:
            if "mirror" in cfg and isinstance(cfg["mirror"], bool):
                self.mirror_override = bool(cfg["mirror"])
            if "crop_region" in cfg:
                cr = cfg["crop_region"]
                if cr is None or cfg.get("reset"):
                    self.crop_region = None
                elif isinstance(cr, dict):
                    cx = max(0.0, min(0.95, float(cr.get("x", 0.0))))
                    cy = max(0.0, min(0.95, float(cr.get("y", 0.0))))
                    cw = max(0.05, min(1.0 - cx, float(cr.get("width", 1.0))))
                    ch = max(0.05, min(1.0 - cy, float(cr.get("height", 1.0))))
                    self.crop_region = None if (cx <= 0.001 and cy <= 0.001 and cw >= 0.999 and ch >= 0.999) else (cx, cy, cw, ch)
            if lname in self.layers:
                self.layers[lname].update(cfg)
            if lname == "object_counter" and self.counter_tracker is not None:
                if cfg.get("clear_tripwire"):
                    self.counter_tracker.set_tripwire(None)
                elif isinstance(cfg.get("tripwire"), dict):
                    tw = cfg["tripwire"]
                    self.counter_tracker.set_tripwire((float(tw["x1"]), float(tw["y1"]), float(tw["x2"]), float(tw["y2"])))
            if lname == "lip_reading" and self.lip_decoder is not None and isinstance(cfg.get("vocabulary"), list):
                self.lip_decoder.set_vocabulary(cfg["vocabulary"])
            if lname == "biometrics" and cfg.get("track_id") and cfg.get("name"):
                self.person_tags[str(cfg["track_id"])] = str(cfg["name"])
                if self.biometric_tracker is not None:
                    self.biometric_tracker.set_tag(str(cfg["track_id"]), str(cfg["name"]))
            if lname == "visual_watcher" and self.watcher_rule is not None:
                if cfg.get("watch_query"):
                    self.watcher_rule.watch_query = str(cfg["watch_query"])
                if "action_prompt" in cfg:
                    self.watcher_rule.action_prompt = str(cfg["action_prompt"] or "")
                if "auto_run_prompt" in cfg:
                    self.watcher_rule.auto_run_prompt = bool(cfg["auto_run_prompt"])
            detail: dict[str, Any] = {}
            if lname == "face_puppet" and self.face_puppet is not None:
                detail = self.face_puppet.set_target_image(
                    target_image_path=cfg.get("target_image_path"),
                    target_image_base64=cfg.get("target_image_base64"),
                    blend_mode=cfg.get("blend_mode"),
                    region=cfg.get("region"),
                )
            elif lname == "avatar_head" and self.avatar_head is not None:
                detail = self.avatar_head.configure(cfg)
            elif lname == "air_drawing" and self.air_drawing is not None:
                if cfg.get("clear"):
                    self.air_drawing.clear()
            elif lname == "rocket_launcher" and self.rocket_launcher is not None:
                detail = self.rocket_launcher.configure(cfg)
            elif lname == "privacy_shield" and self.privacy_shield is not None:
                if cfg.get("mode") in ("all_faces", "except_primary", "pixelate"):
                    self.privacy_shield.mode = str(cfg["mode"])
            elif lname == "style_filter" and self.style_filter is not None:
                if cfg.get("style") in ("comic", "sketch", "cyberpunk"):
                    self.style_filter.style = str(cfg["style"])
        out: dict[str, Any] = {
            "feedId": self.feed_id,
            "layer": lname,
            "activeLayers": self.active_layer_names(),
            "cropRegion": self.crop_region,
        }
        if detail:
            out["detail"] = detail
        return out

    def start_recording(self, output_path: str | None = None, width: int = 640, height: int = 480) -> dict[str, Any]:
        with self.lock:
            if self.recorder is not None and self.recorder.is_recording:
                return {
                    "recording": True,
                    "outputPath": str(self.recorder.output_path),
                    "recordingDirectory": str(self.recorder.output_path.parent),
                }
            if output_path and output_path.strip():
                candidate = Path(output_path).expanduser()
                if candidate.is_dir() or str(output_path).endswith(("/", "\\")):
                    candidate.mkdir(parents=True, exist_ok=True)
                    dest = candidate / f"{self.feed_id}_{int(time.time())}.mp4"
                else:
                    dest = candidate
            else:
                dest = get_recording_directory() / f"{self.feed_id}_{int(time.time())}.mp4"
            audio_url = None
            if isinstance(self.endpoints, dict):
                audio_url = self.endpoints.get("audioPullUrl") or self.endpoints.get("audioUrl")
            rec = Mp4StreamRecorder(dest, width=width, height=height, fps=25, audio_pull_url=audio_url)
            ok = rec.start()
            if ok:
                self.recorder = rec
            return {
                "recording": ok,
                "outputPath": str(dest),
                "recordingDirectory": str(dest.parent),
                "audioCaptureEnabled": bool(audio_url),
                "error": rec._error,
            }

    def stop_recording(self) -> dict[str, Any]:
        with self.lock:
            rec = self.recorder
            self.recorder = None
        if rec is None:
            return {"recording": False, "message": "No active recording on this feed."}
        return {"recording": False, **rec.stop()}

    def applet_hints(self, stream_hub: TelemetryStreamHub | None) -> list[dict[str, Any]]:
        hints: list[dict[str, Any]] = []
        if stream_hub is None:
            return hints
        sse_url = stream_hub.endpoints(self.feed_id)["sseUrl"]
        active = self.active_layer_names()
        if "lip_reading" in active:
            hints.append(
                {
                    "integrationId": "augmented-vision-mcp",
                    "appletId": "lip-decoder",
                    "slot": "video_footer",
                    "monitorId": self.feed_id,
                    "upstreamSseUrl": sse_url,
                }
            )
        if "screen_copilot" in active:
            hints.append(
                {
                    "integrationId": "augmented-vision-mcp",
                    "appletId": "screen-copilot",
                    "slot": "video_footer",
                    "monitorId": self.feed_id,
                    "upstreamSseUrl": sse_url,
                }
            )
        return hints


def run_vision_pipeline_session(
    session: VisionFeedSession,
    stream_hub: TelemetryStreamHub | None,
    overlay_interval_ms: int = 65,
) -> None:
    """Single-decode multi-layer real-time processing loop for one VisionFeedSession."""
    import cv2

    target = resolve_video_capture_target(session.stream_url)
    cap = _open_opencv_capture(target)
    grabber = LatestFrameGrabber(cap, session.stop_event)

    face_landmarker: Any | None = None
    face_mp: Any | None = None
    hand_landmarker: Any | None = None
    hand_mp: Any | None = None
    onnx_det = OptionalYoloxOnnxDetector()
    motion_det = OpenCvMotionBlobDetector()
    ocr = OptionalRapidOcr()

    opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
    overlay_s = max(0.04, float(overlay_interval_ms) / 1000.0)
    last_grab_seq = 0
    last_overlay_wall = 0.0
    last_telem_wall = 0.0
    last_rppg_eval_wall = 0.0
    last_watcher_ocr_wall = 0.0
    last_tags_poll_wall = 0.0
    last_audio_poll_wall = 0.0
    overlay_seq = 0
    last_ts_ms = -1
    no_frame_timeouts = 0
    latest_lip_event: dict[str, Any] | None = None
    latest_t_s = 0.0

    def poll_tags() -> None:
        if session.endpoints is None or "tagsUrl" not in session.endpoints or session.stop_event.is_set():
            return
        try:
            req = urllib_request.Request(session.endpoints["tagsUrl"], method="GET")
            with opener.open(req, timeout=0.9) as resp:
                if resp.status == 410:
                    session.stop_event.set()
                    return
                body = json.loads(resp.read().decode("utf-8"))
                if not isinstance(body, dict):
                    return
                if "cropRegion" in body:
                    raw_crop = body.get("cropRegion")
                    with session.lock:
                        if raw_crop is None:
                            session.crop_region = None
                        elif isinstance(raw_crop, dict):
                            try:
                                cx = max(0.0, min(0.95, float(raw_crop.get("x", 0.0))))
                                cy = max(0.0, min(0.95, float(raw_crop.get("y", 0.0))))
                                cw = max(0.05, min(1.0 - cx, float(raw_crop.get("width", 1.0))))
                                ch = max(0.05, min(1.0 - cy, float(raw_crop.get("height", 1.0))))
                                session.crop_region = (
                                    None if (cx <= 0.001 and cy <= 0.001 and cw >= 0.999 and ch >= 0.999) else (cx, cy, cw, ch)
                                )
                            except (TypeError, ValueError):
                                pass
                raw_tags = body.get("tags")
                focus_id = body.get("focusedTrackId")
                clean_tags = {str(k): str(v) for k, v in (raw_tags or {}).items() if v} if isinstance(raw_tags, dict) else {}
                if clean_tags:
                    with session.lock:
                        session.person_tags.update(clean_tags)
                if session.biometric_tracker is not None and (clean_tags or focus_id):
                    session.biometric_tracker.apply_external_tags(clean_tags, str(focus_id) if focus_id else None)
        except Exception:
            pass

    def poll_audio_pcm16(cur_t_s: float) -> None:
        if (
            session.endpoints is None
            or "audioUrl" not in session.endpoints
            or session.biometric_tracker is None
            or session.stop_event.is_set()
        ):
            return
        try:
            req = urllib_request.Request(session.endpoints["audioUrl"], method="GET")
            with opener.open(req, timeout=0.9) as resp:
                if resp.status == 410:
                    session.stop_event.set()
                    return
                if resp.status == 204:
                    return
                raw_pcm = resp.read()
                if not raw_pcm:
                    return
                step = 12800
                for idx in range(0, len(raw_pcm), step):
                    if (len(raw_pcm) - idx) >= 3200:
                        session.biometric_tracker.ingest_audio_pcm16(raw_pcm[idx : idx + step], now_t=cur_t_s)
        except Exception:
            pass

    def push_telemetry(payload: dict[str, Any]) -> None:
        session.latest_snapshot = payload
        if session.endpoints is None or session.stop_event.is_set():
            return
        try:
            req = urllib_request.Request(
                session.endpoints["telemetryPushUrl"],
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=1.5) as resp:
                if resp.status == 410:
                    session.stop_event.set()
        except Exception:
            pass

    def push_overlay(jpeg_bytes: bytes, seq_num: int) -> None:
        if stream_hub is not None:
            stream_hub.publish_video_frame(session.feed_id, jpeg_bytes)
        if session.endpoints is None or session.stop_event.is_set():
            return
        try:
            req = urllib_request.Request(
                session.endpoints["overlayPushUrl"],
                data=jpeg_bytes,
                headers={
                    "Content-Type": "image/jpeg",
                    "X-Writer-Epoch": str(session.writer_epoch),
                    "X-Frame-Seq": str(seq_num),
                },
                method="POST",
            )
            with opener.open(req, timeout=1.5) as resp:
                if resp.status in (409, 410):
                    session.stop_event.set()
        except Exception:
            pass

    try:
        # Initial telemetry push so frontend switches to overlay.mjpg immediately
        push_telemetry(
            {
                "monitorId": session.feed_id,
                "mode": "vision_pipeline",
                "status": "streaming",
                "activeLayers": session.active_layer_names(),
                "outboundStream": stream_hub.endpoints(session.feed_id) if stream_hub else None,
                "appletHints": session.applet_hints(stream_hub),
            }
        )

        while not session.stop_event.is_set():
            seq, t_s, frame, eof = grabber.wait_latest(last_grab_seq, timeout_s=1.0)
            if frame is None:
                no_frame_timeouts += 1
                if eof or no_frame_timeouts >= 12:
                    break
                continue
            no_frame_timeouts = 0
            last_grab_seq = seq

            now_wall = time.monotonic()
            if (now_wall - last_tags_poll_wall) >= 0.55:
                last_tags_poll_wall = now_wall
                poll_tags()

            with session.lock:
                active = dict(session.layers)
                crop = session.crop_region
                rec = session.recorder
                mirror_override = session.mirror_override
            if crop is not None:
                frame = apply_normalized_crop_bgr(frame, crop)

            # Mirror webcam frames horizontally BEFORE MediaPipe & AR rendering for interactive hand/face
            # studio layers so right-hand movements match the screen naturally while HUD text stays readable.
            is_webcam_like = not session.stream_url.lower().startswith("rtsp://")
            wants_mirror = (
                mirror_override
                if mirror_override is not None
                else (
                    is_webcam_like
                    and bool({"rocket_launcher", "air_drawing", "avatar_head", "face_puppet"} & set(active.keys()))
                )
            )
            if wants_mirror:
                frame = cv2.flip(frame, 1)

            h, w = frame.shape[:2]
            canvas = frame.copy()
            telem_delta: dict[str, Any] = {}

            # Shared FaceLandmarker when any face-dependent analytics or studio layer is active
            face_lms_list: list[Any] = []
            face_bs_list: list[Any | None] = []
            first_pose: dict[str, Any] | None = None
            latest_t_s = t_s
            need_face = bool({"biometrics", "lip_reading", "avatar_head", "face_puppet", "privacy_shield"} & set(active.keys()))
            if need_face:
                if face_landmarker is None:
                    face_landmarker, face_mp = _create_video_face_landmarker(max_people=4)
                if face_landmarker is not None and face_mp is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = face_mp.Image(image_format=face_mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = max(last_ts_ms + 1, int(round(t_s * 1000.0)))
                    last_ts_ms = ts_ms
                    res = face_landmarker.detect_for_video(mp_img, ts_ms)
                    if res and res.face_landmarks:
                        raw_bs = list(res.face_blendshapes) if getattr(res, "face_blendshapes", None) else []
                        raw_mats = (
                            list(res.facial_transformation_matrixes)
                            if getattr(res, "facial_transformation_matrixes", None)
                            else []
                        )
                        paired = [
                            (
                                lms,
                                raw_bs[i] if i < len(raw_bs) else None,
                                raw_mats[i] if i < len(raw_mats) else None,
                            )
                            for i, lms in enumerate(res.face_landmarks)
                        ]
                        paired.sort(key=lambda pair: float(pair[0][1].x))
                        face_lms_list = [p[0] for p in paired]
                        face_bs_list = [p[1] for p in paired]
                        if "avatar_head" in active and face_lms_list:
                            first_pose = extract_pose_and_blendshapes(
                                face_lms_list[0], paired[0][2], face_bs_list[0], w, h
                            )

            # Studio pixel-manipulation layers (applied before analytics HUDs so HUDs stay crisp)
            if "style_filter" in active and session.style_filter is not None:
                canvas = session.style_filter.apply_to_frame(canvas)

            if "privacy_shield" in active and session.privacy_shield is not None:
                canvas = session.privacy_shield.apply_to_frame(canvas, face_lms_list)

            if "face_puppet" in active and session.face_puppet is not None:
                canvas, _ = session.face_puppet.apply_to_frame(canvas, face_lms_list)

            avatar_telem: dict[str, Any] | None = None
            if "avatar_head" in active and session.avatar_head is not None:
                canvas, avatar_telem = session.avatar_head.render_on_frame(canvas, first_pose)
                if avatar_telem and stream_hub is not None:
                    stream_hub.publish(session.feed_id, "avatar_pose", avatar_telem)

            # Shared HandLandmarker for air_drawing / rocket_launcher (and visual_watcher hand queries)
            need_studio_hands = bool({"air_drawing", "rocket_launcher"} & set(active.keys()))
            studio_hand_lms: list[Any] = []
            if need_studio_hands:
                if hand_landmarker is None:
                    hand_landmarker, hand_mp = _create_hand_landmarker(max_hands=8)
                if hand_landmarker is not None and hand_mp is not None:
                    rgb_h = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    hres = hand_landmarker.detect(hand_mp.Image(image_format=hand_mp.ImageFormat.SRGB, data=rgb_h))
                    if hres and hres.hand_landmarks:
                        studio_hand_lms = list(hres.hand_landmarks)

            if "air_drawing" in active and session.air_drawing is not None:
                canvas = session.air_drawing.update_and_render(canvas, studio_hand_lms)

            if "rocket_launcher" in active and session.rocket_launcher is not None:
                canvas = session.rocket_launcher.update_and_render(
                    canvas,
                    studio_hand_lms,
                    hud_y=42 if "air_drawing" in active else 10,
                )
                telem_delta["rocketLauncher"] = session.rocket_launcher.status_dict()

            # Layer: biometrics (flat-passband POS+CHROM rPPG, HRV, blinks, gaze, posture, voice stress & multi-person HUD)
            if "biometrics" in active:
                if session.biometric_tracker is None:
                    f_store = get_face_profile_store() if is_face_recognition_enabled() else None
                    session.biometric_tracker = MultiPersonSentinelTracker(
                        window_s=10.0,
                        max_people=6,
                        face_profile_store=f_store,
                    )
                if (now_wall - last_audio_poll_wall) >= 0.40:
                    last_audio_poll_wall = now_wall
                    poll_audio_pcm16(t_s)
                session.biometric_tracker._latest_frame_bgr = frame
                observations = [
                    _observation_from_mediapipe_face(
                        frame,
                        lms,
                        face_bs_list[i] if i < len(face_bs_list) else None,
                        w,
                        h,
                    )
                    for i, lms in enumerate(face_lms_list)
                ]
                bg_rgb = extract_background_ref_rgb(frame, observations[0].bbox if len(observations) == 1 else None)
                should_recompute_rppg = (now_wall - last_rppg_eval_wall) >= 0.75
                if should_recompute_rppg:
                    last_rppg_eval_wall = now_wall
                visible_tracks = session.biometric_tracker.update_frame(
                    observations=observations,
                    t_s=t_s,
                    frame_w=w,
                    frame_h=h,
                    recompute_vitals=should_recompute_rppg,
                    append_rppg=True,
                    bg_rgb=bg_rgb,
                )
                snap_bio = session.biometric_tracker.snapshot_for_person(t_s)
                primary_bio = snap_bio.get("primary") or {}
                canvas = draw_sentinel_hud_canvas(
                    canvas,
                    visible_tracks,
                    now_t=t_s,
                    focused_track_id=snap_bio.get("focusedTrackId"),
                )
                telem_delta["participants"] = snap_bio.get("participants") or []
                telem_delta["participantCount"] = int(snap_bio.get("participantCount") or 0)
                telem_delta["focusedTrackId"] = snap_bio.get("focusedTrackId")
                telem_delta["sessionSummary"] = session.biometric_tracker.build_session_summary(t_s)
                metrics_out = {
                    k: primary_bio.get(k)
                    for k in (
                        "heart_rate_bpm",
                        "hrv_rmssd_ms",
                        "respiration_rate_brpm",
                        "signal_quality",
                        "stress_score",
                        "stress_state",
                        "fatigue_score",
                        "fatigue_state",
                        "blink_rate_per_min",
                        "perclos_pct",
                        "eye_aspect_ratio",
                        "yawn_count",
                        "posture_state",
                        "posture_angle_deg",
                        "slouch_duration_min",
                        "gaze_direction",
                        "attention_pct",
                        "is_speaking",
                        "speaking_pct",
                        "affect_state",
                        "distance_status",
                        "voice_state",
                        "voice_stress_score",
                        "voice_pitch_shift_pct",
                    )
                    if k in primary_bio
                }
                metrics_out["tracked_people"] = int(snap_bio.get("participantCount") or 0)
                metrics_out["active_person"] = primary_bio.get("tag") or primary_bio.get("track_id") or "P1"
                telem_delta["metrics"] = metrics_out
                if isinstance(primary_bio.get("bpmHistory"), list):
                    telem_delta["bpmHistory"] = primary_bio["bpmHistory"]
                if isinstance(primary_bio.get("stressHistory"), list):
                    telem_delta["stressHistory"] = primary_bio["stressHistory"]
                if isinstance(primary_bio.get("bvpWaveform"), list):
                    telem_delta["bvpWaveform"] = primary_bio["bvpWaveform"]
                if isinstance(primary_bio.get("gazeHistory"), list):
                    telem_delta["gazeHistory"] = primary_bio["gazeHistory"]
                if isinstance(primary_bio.get("voiceHistory"), list):
                    telem_delta["voiceHistory"] = primary_bio["voiceHistory"]
                if isinstance(primary_bio.get("eyeHistory"), list):
                    telem_delta["eyeHistory"] = primary_bio["eyeHistory"]
                if isinstance(primary_bio.get("postureHistory"), list):
                    telem_delta["postureHistory"] = primary_bio["postureHistory"]

            # Layer: lip_reading
            if "lip_reading" in active and session.lip_decoder is not None:
                obs_list = []
                for idx, lms in enumerate(face_lms_list, start=1):
                    tid = f"P{idx}"
                    tag = session.person_tags.get(tid, tid)
                    obs = extract_mouth_observation_from_landmarks(frame, lms, track_id=tid, t_s=t_s, person_label=tag)
                    if obs is not None:
                        obs_list.append(obs)
                        ev = session.lip_decoder.update(obs)
                        if ev is not None:
                            latest_lip_event = ev
                            session.record_lip_utterance(ev)
                            if stream_hub is not None:
                                stream_hub.publish(session.feed_id, "lip_candidates", ev)
                            telem_delta["lipCandidates"] = ev
                canvas = _draw_lip_hud(canvas, obs_list, latest_lip_event)

            # Shared detector for object_counter / visual_watcher
            shared_dets = None
            if "object_counter" in active or "visual_watcher" in active:
                shared_dets = (
                    onnx_det.detect(frame) if onnx_det.is_ready else motion_det.detect(frame, target_classes=session.counter_classes)
                )

            # Layer: object_counter
            if "object_counter" in active and session.counter_tracker is not None:
                cls_filter = session.counter_classes
                dets_c = [d for d in (shared_dets or []) if not cls_filter or d.label in cls_filter]
                snap = session.counter_tracker.update(dets_c, t_s=t_s, frame_w=w, frame_h=h)
                canvas = _draw_counter_hud(canvas, snap, "yolox_onnx" if onnx_det.is_ready else "opencv_mog2")
                public_snap = {k: v for k, v in snap.items() if not k.startswith("_")}
                telem_delta["objectCounts"] = public_snap
                if snap.get("newCrossings") and stream_hub is not None:
                    stream_hub.publish(session.feed_id, "object_counts", public_snap)

            # Layer: screen_copilot
            if "screen_copilot" in active:
                cfg_sc = active["screen_copilot"]
                thresh = float(cfg_sc.get("change_threshold", 0.05))
                min_int_s = max(0.4, float(cfg_sc.get("min_interval_ms", 1500)) / 1000.0)
                instruction = str(cfg_sc.get("instruction") or "Summarize notable changes or errors.")
                score, cur_gray, boxes = compute_structural_change(session.copilot_prev_gray, frame)
                if (session.copilot_prev_gray is None or score >= thresh) and (now_wall - session.copilot_last_emit_wall) >= min_int_s:
                    session.copilot_prev_gray = cur_gray
                    session.copilot_last_emit_wall = now_wall
                    session.copilot_events += 1
                    ocr_txt = ocr.extract_text(frame) if ocr.is_ready else ""
                    ocr_delta = _compute_ocr_delta(session.copilot_prev_ocr, ocr_txt) if ocr_txt else ""
                    if ocr_txt:
                        session.copilot_prev_ocr = ocr_txt
                    ev_sc = {
                        "event": "screen_change",
                        "monitorId": session.feed_id,
                        "mode": "screen_copilot",
                        "seq": session.copilot_events,
                        "t_s": round(t_s, 2),
                        "changeScore": score,
                        "changedRegionCount": len(boxes),
                        "changedRegions": [list(b) for b in boxes],
                        "ocrEnabled": ocr.is_ready,
                        "ocrText": ocr_txt,
                        "ocrDelta": ocr_delta,
                        "instruction": instruction,
                    }
                    if stream_hub is not None:
                        stream_hub.publish(session.feed_id, "screen_change", ev_sc)
                    telem_delta["screenChange"] = ev_sc
                canvas = _draw_copilot_hud(canvas, score, boxes, instruction, session.copilot_events)

            # Layer: visual_watcher
            if "visual_watcher" in active and session.watcher_rule is not None:
                rule = session.watcher_rule
                wants_hand = query_wants_hand_detection(rule.watch_query)
                if wants_hand and hand_landmarker is None:
                    hand_landmarker, hand_mp = _create_hand_landmarker(max_hands=2)
                w_dets = _detect_hands_in_frame(frame, hand_landmarker, hand_mp) if (wants_hand and hand_landmarker is not None) else (shared_dets or [])
                t_classes = resolve_query_target_classes(rule.watch_query)
                watcher_ocr_text = ""
                if ocr.is_ready and (now_wall - last_watcher_ocr_wall) >= 1.5:
                    last_watcher_ocr_wall = now_wall
                    watcher_ocr_text = ocr.extract_text(frame)
                matched, conf, reason, m_dets = evaluate_watch_match(
                    frame_bgr=frame,
                    detections=w_dets,
                    watch_query=rule.watch_query,
                    target_classes=t_classes,
                    ocr_text=watcher_ocr_text,
                    min_confidence=rule.min_confidence,
                )
                session.watcher_streak = (session.watcher_streak + 1) if matched else 0
                if session.watcher_streak >= max(1, rule.confirm_frames) and (now_wall - session.watcher_last_trigger_wall) >= max(2.0, rule.cooldown_s):
                    session.watcher_last_trigger_wall = now_wall
                    session.watcher_streak = 0
                    session.watcher_triggers_fired += 1
                    ok_snap, snap_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    snap_b64 = base64.b64encode(snap_buf.tobytes()).decode("ascii") if ok_snap else ""
                    prompt = rule.action_prompt.strip() or f"Visual alert triggered for '{rule.watch_query}': {reason}."
                    trig = {
                        "event": "visual_trigger",
                        "monitorId": session.feed_id,
                        "mode": "visual_watcher",
                        "triggerSeq": session.watcher_triggers_fired,
                        "watchQuery": rule.watch_query,
                        "confidence": round(conf, 3),
                        "reason": reason,
                        "actionPrompt": prompt,
                        "autoRunPrompt": bool(rule.auto_run_prompt),
                        "snapshotBase64": snap_b64,
                        "t_s": round(t_s, 2),
                    }
                    if stream_hub is not None:
                        stream_hub.publish(session.feed_id, "visual_trigger", trig)
                        stream_hub.publish(session.feed_id, "alert", trig)
                    telem_delta["visualTrigger"] = trig
                canvas = _draw_watcher_hud(canvas, rule, m_dets, session.watcher_streak, session.watcher_triggers_fired, reason)

            # Stamp YPipe.com AI-Augmented watermark whenever any Studio/AR layer or MP4 recording is active
            if (WATERMARK_TRIGGERING_LAYERS & set(active.keys())) or (rec is not None and rec.is_recording):
                canvas = apply_mandatory_ai_watermark(canvas, "YPipe.com • Local AI Augmented")

            if session.virtual_cam is not None and session.virtual_cam.is_active:
                session.virtual_cam.write(canvas)

            if rec is not None and rec.is_recording:
                rec.write(canvas)

            if (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                overlay_seq += 1
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                if ok_enc:
                    push_overlay(buf.tobytes(), overlay_seq)

            if telem_delta.get("visualTrigger") or (now_wall - last_telem_wall) >= 1.0:
                last_telem_wall = now_wall
                crop_dict = (
                    {"x": crop[0], "y": crop[1], "width": crop[2], "height": crop[3]}
                    if crop is not None
                    else None
                )
                payload = {
                    "monitorId": session.feed_id,
                    "mode": "vision_pipeline",
                    "status": "streaming",
                    "label": session.label,
                    "activeLayers": session.active_layer_names(),
                    "cropRegion": crop_dict,
                    "recordingActive": bool(rec is not None and rec.is_recording),
                    "outboundStream": stream_hub.endpoints(session.feed_id) if stream_hub else None,
                    "appletHints": session.applet_hints(stream_hub),
                    **telem_delta,
                }
                if stream_hub is not None:
                    stream_hub.publish(session.feed_id, "telemetry", payload)
                push_telemetry(payload)
    finally:
        lip_summary = session.get_lip_transcript_summary() if session.lip_decoder is not None else None
        if stream_hub is not None:
            stopped_ev: dict[str, Any] = {
                "event": "session_stopped",
                "monitorId": session.feed_id,
                "mode": "vision_pipeline",
                "status": "stopped",
            }
            if lip_summary is not None:
                stopped_ev.update(lip_summary)
            stream_hub.publish(session.feed_id, "session_stopped", stopped_ev)
        if session.endpoints is not None and (session.biometric_tracker is not None or lip_summary is not None):
            try:
                stop_payload: dict[str, Any] = {
                    "monitorId": session.feed_id,
                    "mode": "vision_pipeline",
                    "status": "stopped",
                }
                if session.biometric_tracker is not None:
                    stop_payload["sessionSummary"] = session.biometric_tracker.build_session_summary(latest_t_s)
                if lip_summary is not None:
                    stop_payload.update(lip_summary)
                req = urllib_request.Request(
                    session.endpoints["telemetryPushUrl"],
                    data=json.dumps(stop_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req, timeout=1.5):
                    pass
            except Exception:
                pass
        session.stop_event.set()
        grabber.close_and_release()
        if session.recorder is not None:
            session.recorder.stop()
        if session.virtual_cam is not None:
            session.virtual_cam.stop()
        if face_landmarker is not None:
            try:
                face_landmarker.close()
            except Exception:
                pass
        if hand_landmarker is not None:
            try:
                hand_landmarker.close()
            except Exception:
                pass
        if stream_hub is not None:
            stream_hub.unregister_monitor(session.feed_id)
        if session.local_viewer is not None:
            session.local_viewer.stop()
