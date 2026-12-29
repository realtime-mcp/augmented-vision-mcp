"""Studio Layers: Air-Drawing, Privacy Auto-Shield, Style Filters, Mandatory Watermark & MP4 Recorder (AGPL-3.0-only)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import queue
import random
import shutil
import subprocess
import threading
import time
from typing import Any
from urllib import request as urllib_request

import numpy as np

logger = logging.getLogger("augmented_vision_mcp.studio_layers")

STUDIO_CONFIG_PATH = Path.home() / ".cache" / "realtime-vision-studio-mcp" / "studio_config.json"


def get_recording_directory() -> Path:
    """Returns the configured directory for saved Studio MP4 recordings (creating it if needed)."""
    env_dir = os.environ.get("YPIPE_STUDIO_RECORDINGS_DIR", "").strip()
    configured: str | None = None
    if STUDIO_CONFIG_PATH.is_file():
        try:
            data = json.loads(STUDIO_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("recordingDirectory"), str) and data["recordingDirectory"].strip():
                configured = data["recordingDirectory"].strip()
        except Exception:
            pass
    chosen = configured or env_dir or str(Path.home() / "Videos" / "YPipeStudio")
    target = Path(chosen).expanduser()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return target


def set_recording_directory(directory: str) -> dict[str, Any]:
    """Persists a new default storage folder for Studio MP4 recordings."""
    cleaned = (directory or "").strip()
    if not cleaned:
        raise ValueError("directory path must not be empty.")
    target = Path(cleaned).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    STUDIO_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if STUDIO_CONFIG_PATH.is_file():
        try:
            parsed = json.loads(STUDIO_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing = parsed
        except Exception:
            pass
    existing["recordingDirectory"] = str(target)
    STUDIO_CONFIG_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return {"recordingDirectory": str(target), "exists": target.is_dir()}


def _draw_ypipe_logo_mark(out: np.ndarray, x: int, y: int, size: int) -> None:
    """Draws the crisp YPipe vector Y+circle emblem matching YPipeBrandLogo.tsx."""
    import cv2

    # Source viewBox: x in [50..450] (w=400), y in [-30..470] (h=500)
    def pt(vx: float, vy: float) -> tuple[int, int]:
        nx = (vx - 50.0) / 400.0
        ny = (vy + 30.0) / 500.0
        return (int(round(x + nx * size)), int(round(y + ny * size)))

    cyan = (235, 200, 40)
    cx, cy = pt(250.0, 35.0)
    r = max(2, int(round((50.0 / 500.0) * size)))
    cv2.circle(out, (cx, cy), r, cyan, -1, cv2.LINE_AA)

    y_poly = np.array(
        [
            pt(180, 150),
            pt(67, 150),
            pt(210, 293),
            pt(210, 455),
            pt(290, 455),
            pt(290, 293),
            pt(433, 150),
            pt(320, 150),
            pt(250, 222),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(out, [y_poly], cyan, cv2.LINE_AA)
    cv2.polylines(out, [y_poly], True, (255, 245, 200), 1, cv2.LINE_AA)


def apply_mandatory_ai_watermark(
    frame_bgr: np.ndarray,
    text: str = "YPipe.com • Local AI Augmented",
) -> np.ndarray:
    """Stamps the branded YPipe.com logo mark + Local AI Augmented pill outside the central face/head box."""
    import cv2

    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(0.55, w / 1220.0))
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    logo_sz = max(14, int(round(th * 1.45)))
    pad_x, pad_y = 9, 6
    gap = 7
    x2 = w - 10
    y2 = h - 10
    box_h = max(logo_sz, th + baseline) + 2 * pad_y
    x1 = max(4, x2 - tw - logo_sz - gap - 2 * pad_x)
    y1 = max(4, y2 - box_h)
    overlay = out.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (12, 16, 26), -1)
    cv2.addWeighted(overlay, 0.76, out, 0.24, 0, out)
    cv2.rectangle(out, (x1, y1), (x2, y2), (235, 200, 40), 1, cv2.LINE_AA)
    logo_y = y1 + max(2, (box_h - logo_sz) // 2)
    _draw_ypipe_logo_mark(out, x1 + pad_x, logo_y, logo_sz)
    text_y = y1 + (box_h + th) // 2 - 1
    cv2.putText(out, text, (x1 + pad_x + logo_sz + gap, text_y), font, scale, (242, 248, 255), thickness, cv2.LINE_AA)
    return out


def _dist2d(a: Any, b: Any) -> float:
    return math.hypot(float(a.x) - float(b.x), float(a.y) - float(b.y))


def _finger_extended_states(lms: list[Any]) -> tuple[bool, bool, bool, bool]:
    """Orientation-invariant finger extension check (index, middle, ring, pinky) relative to wrist."""
    wrist = lms[0]
    # Tip vs PIP radial distance from wrist works even when hand is tilted or sideways
    idx_ext = _dist2d(lms[8], wrist) > _dist2d(lms[6], wrist) * 1.18 and lms[8].y < lms[5].y + 0.06
    mid_ext = _dist2d(lms[12], wrist) > _dist2d(lms[10], wrist) * 1.18
    ring_ext = _dist2d(lms[16], wrist) > _dist2d(lms[14], wrist) * 1.18
    pinky_ext = _dist2d(lms[20], wrist) > _dist2d(lms[18], wrist) * 1.18
    return idx_ext, mid_ext, ring_ext, pinky_ext


def _palm_metrics(lms: list[Any]) -> tuple[float, float, float, list[float], list[float]]:
    """Returns (palm_cx_norm, palm_cy_norm, palm_size_norm, curl_ratios[4], tip_to_palm_ratios[4])."""
    wrist = lms[0]
    palm_pts = (lms[0], lms[5], lms[9], lms[13], lms[17])
    pcx = sum(float(p.x) for p in palm_pts) / 5.0
    pcy = sum(float(p.y) for p in palm_pts) / 5.0
    palm_size = max(0.02, _dist2d(wrist, lms[9]))

    curl_ratios: list[float] = []
    tip_to_palm: list[float] = []
    for tip_i, pip_i in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip_d = _dist2d(lms[tip_i], wrist)
        pip_d = max(1e-4, _dist2d(lms[pip_i], wrist))
        curl_ratios.append(tip_d / pip_d)
        tp_d = math.hypot(float(lms[tip_i].x) - pcx, float(lms[tip_i].y) - pcy)
        tip_to_palm.append(tp_d / palm_size)
    return pcx, pcy, palm_size, curl_ratios, tip_to_palm


def _is_closed_fist(lms: list[Any]) -> bool:
    """Angle-tolerant fist detector: >=3 curled fingers with compact palm-to-tip ratio."""
    _, _, _, curls, tip_palm = _palm_metrics(lms)
    curled = sum(1 for c, tp in zip(curls, tip_palm) if c <= 1.24 or tp <= 1.05)
    avg_curl = sum(curls) / 4.0
    return curled >= 3 and avg_curl <= 1.24


def _is_open_hand(lms: list[Any]) -> bool:
    """Angle-tolerant open-hand burst detector: >=3 extended fingers spread away from palm."""
    _, _, _, curls, tip_palm = _palm_metrics(lms)
    extended = sum(1 for c, tp in zip(curls, tip_palm) if c >= 1.26 and tp >= 1.12)
    avg_curl = sum(curls) / 4.0
    return extended >= 3 and avg_curl >= 1.24


_NEON_PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("CYAN", (255, 235, 35)),
    ("MAGENTA", (230, 55, 255)),
    ("LIME", (75, 255, 110)),
    ("GOLD", (35, 215, 255)),
    ("ORANGE", (30, 130, 255)),
]


class AirDrawingLayer:
    """Neon index-finger air-drawing over live video with fingertip cursor, color cycling, and clear-hold."""

    def __init__(self, color_bgr: tuple[int, int, int] = (255, 235, 35), thickness: int = 5) -> None:
        self._color_idx = 0
        self.color_bgr = color_bgr
        self.thickness = max(2, int(thickness))
        self._strokes: list[tuple[tuple[int, int, int], deque[tuple[int, int]]]] = []
        self._active_stroke: deque[tuple[int, int]] | None = None
        self._smooth_pt: tuple[float, float] | None = None
        self._open_palm_since: float | None = None
        self._last_color_switch: float = 0.0

    def clear(self) -> None:
        self._strokes.clear()
        self._active_stroke = None
        self._smooth_pt = None

    def update_and_render(
        self,
        frame_bgr: np.ndarray,
        hand_landmarks_list: list[Any],
        hud_y: int = 10,
    ) -> np.ndarray:
        import cv2

        h, w = frame_bgr.shape[:2]
        self._last_frame_wh = (w, h)
        now = time.monotonic()
        drawing_now = False
        cursor_pt: tuple[int, int] | None = None
        gesture_label = "SHOW HAND"
        clear_progress = 0.0

        if hand_landmarks_list:
            lms = hand_landmarks_list[0]
            idx_up, mid_up, ring_up, pinky_up = _finger_extended_states(lms)
            raw_x = float(lms[8].x) * w
            raw_y = float(lms[8].y) * h
            if self._smooth_pt is None:
                self._smooth_pt = (raw_x, raw_y)
            else:
                alpha = 0.55
                self._smooth_pt = (
                    self._smooth_pt[0] * (1.0 - alpha) + raw_x * alpha,
                    self._smooth_pt[1] * (1.0 - alpha) + raw_y * alpha,
                )
            cursor_pt = (int(round(self._smooth_pt[0])), int(round(self._smooth_pt[1])))

            if idx_up and mid_up and ring_up and pinky_up:
                # Hold open palm for 0.55s to clear the neon canvas cleanly
                if self._open_palm_since is None:
                    self._open_palm_since = now
                elapsed = now - self._open_palm_since
                clear_progress = min(1.0, elapsed / 0.55)
                gesture_label = "CLEARING..."
                if elapsed >= 0.55:
                    self.clear()
                    self._open_palm_since = now + 0.4
                    gesture_label = "CLEARED!"
            else:
                self._open_palm_since = None
                if idx_up and mid_up and not ring_up and not pinky_up:
                    # Peace sign switches neon color (with 0.8s debounce)
                    gesture_label = "COLOR SWITCH"
                    if (now - self._last_color_switch) >= 0.85:
                        self._last_color_switch = now
                        self._color_idx = (self._color_idx + 1) % len(_NEON_PALETTE)
                        self.color_bgr = _NEON_PALETTE[self._color_idx][1]
                elif idx_up and not mid_up:
                    # Single index finger draws!
                    if self._active_stroke is None:
                        self._active_stroke = deque(maxlen=480)
                        self._strokes.append((self.color_bgr, self._active_stroke))
                        if len(self._strokes) > 40:
                            self._strokes.pop(0)
                    self._active_stroke.append(cursor_pt)
                    drawing_now = True
                    gesture_label = "DRAWING"
                else:
                    gesture_label = "PEN UP"
        else:
            self._open_palm_since = None
            self._smooth_pt = None

        if not drawing_now:
            self._active_stroke = None

        out = frame_bgr.copy()

        # Render glowing neon strokes (soft wide halo + crisp bright white core)
        if self._strokes:
            glow_layer = np.zeros_like(out)
            for col, stroke in self._strokes:
                pts = list(stroke)
                if len(pts) < 2:
                    continue
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(glow_layer, [arr], False, col, self.thickness + 8, cv2.LINE_AA)
                cv2.polylines(out, [arr], False, col, self.thickness + 2, cv2.LINE_AA)
                cv2.polylines(out, [arr], False, (245, 252, 255), max(1, self.thickness // 2), cv2.LINE_AA)
            glow_blur = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=6.0)
            out = cv2.addWeighted(out, 1.0, glow_blur, 0.55, 0)

        # Live fingertip cursor ring so user immediately sees where the pen is
        if cursor_pt is not None:
            ring_r = 12 if drawing_now else 9
            cv2.circle(out, cursor_pt, ring_r + 3, self.color_bgr, 2, cv2.LINE_AA)
            if drawing_now:
                cv2.circle(out, cursor_pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
            if clear_progress > 0.0:
                cv2.ellipse(
                    out,
                    cursor_pt,
                    (24, 24),
                    -90,
                    0,
                    int(360 * clear_progress),
                    (60, 120, 255),
                    3,
                    cv2.LINE_AA,
                )

        # Compact on-screen gesture guide pill at top-left
        color_name = _NEON_PALETTE[self._color_idx][0]
        hud_text = f"NEON DRAW [{gesture_label}] | 1 Finger: Draw  Peace: Color ({color_name})  Hold Palm: Clear"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.38, min(0.50, w / 1280.0))
        (tw, th), _ = cv2.getTextSize(hud_text, font, scale, 1)
        x1, y1 = 10, 10
        x2, y2 = min(w - 10, x1 + tw + 34), y1 + th + 16
        ov = out.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), (14, 18, 28), -1)
        cv2.addWeighted(ov, 0.72, out, 0.28, 0, out)
        cv2.rectangle(out, (x1, y1), (x2, y2), self.color_bgr, 1)
        cv2.circle(out, (x1 + 12, (y1 + y2) // 2), 5, self.color_bgr, -1, cv2.LINE_AA)
        cv2.putText(out, hud_text, (x1 + 24, y2 - 7), font, scale, (240, 248, 255), 1, cv2.LINE_AA)
        return out


@dataclass
class _RocketParticle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    radius: float
    color_bgr: tuple[int, int, int]
    kind: str = "spark"  # spark | smoke | firework


@dataclass
class _ShockwaveRing:
    x: float
    y: float
    radius: float
    max_radius: float
    life: float
    max_life: float
    color_bgr: tuple[int, int, int]


@dataclass
class _RocketProjectile:
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float
    born_wall: float
    scale: float = 1.0
    power: float = 0.0  # 0.0 (quick launch) .. 1.0 (full fist-hold MEGA charge)
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=10))
    exploded: bool = False


@dataclass
class _ArTarget:
    target_id: int
    kind: str  # "drone" | "crate" | "barrel"
    x: float
    y: float
    vx: float
    vy: float
    base_y: float
    bob_amp: float
    bob_freq: float
    phase: float
    radius_px: float
    yaw: float
    pitch: float
    spin_yaw: float
    born_wall: float
    points: int


@dataclass
class _FloatingHitPopup:
    x: float
    y: float
    text: str
    color_bgr: tuple[int, int, int]
    life: float
    max_life: float
    scale: float = 0.72


@dataclass
class _ConfettiPiece:
    x: float
    y: float
    vx: float
    vy: float
    angle: float
    spin: float
    sway_phase: float
    sway_amp: float
    size_w: float
    size_h: float
    life: float
    max_life: float
    color_bgr: tuple[int, int, int]


@dataclass
class _HandChargeState:
    track_id: int
    last_x: float
    last_y: float
    last_seen_wall: float
    fist_since: float | None = None
    charged_until: float = 0.0
    charge_level: float = 0.0
    charge_power: float = 0.0
    peak_charge_power: float = 0.0
    fist_baseline_curl: float = 1.0
    last_launch_wall: float = 0.0
    aim_dx: float = 0.0
    aim_dy: float = -1.0


class RocketLauncherLayer:
    """Multi-person AR Gesture Rocket Launcher: hold a fist to charge up a bigger rocket & stronger explosion,
    then open your hand to shoot fireworks, confetti, and a configurable celebration banner (default 'HAPPY 2027!')."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.speed_scale = max(0.5, min(2.5, float(cfg.get("speed", 1.0))))
        self.rocket_scale = max(0.6, min(2.2, float(cfg.get("scale", 1.0))))
        raw_banner = (
            cfg.get("banner_text")
            if "banner_text" in cfg
            else cfg.get("bannerText", cfg.get("text", cfg.get("message", "HAPPY 2027!")))
        )
        self.banner_text = str(raw_banner).strip() if raw_banner is not None else "HAPPY 2027!"
        if not self.banner_text:
            self.banner_text = "HAPPY 2027!"
        self._hand_states: dict[int, _HandChargeState] = {}
        self._next_hand_id: int = 1
        self._rockets: list[_RocketProjectile] = []
        self._particles: list[_RocketParticle] = []
        self._confetti: list[_ConfettiPiece] = []
        self._shockwaves: list[_ShockwaveRing] = []
        self._last_step_wall: float = time.monotonic()
        self.launches_count: int = 0
        self.bursts_count: int = 0
        self._last_banner_wall: float = -10.0
        self._celebration_born_wall: float = -10.0
        self._celebration_until_wall: float = -10.0
        self._celebration_power: float = 0.0
        self._flash_born_wall: float = -10.0
        self._flash_until_wall: float = -10.0
        self._flash_intensity: float = 0.0
        self._shake_until_wall: float = -10.0
        self._shake_intensity: float = 0.0
        # Interactive AR Target Game state (activated by finger-tap on textbox or configure patch)
        self.game_mode: bool = bool(cfg.get("game_mode", cfg.get("gameMode", False)))
        self.game_score: int = 0
        self.game_hits: int = 0
        self.game_combo: int = 0
        self._last_hit_wall: float = -10.0
        self._hitstop_frames: int = 0
        self._targets: list[_ArTarget] = []
        self._next_target_id: int = 1
        self._popups: list[_FloatingHitPopup] = []
        self._last_tap_toggle_wall: float = -10.0
        self._finger_in_tap_box: bool = False
        self._last_frame_wh: tuple[int, int] = (640, 480)
        self._last_banner_rect: tuple[int, int, int, int] | None = None
        self._last_tap_box_rect: tuple[int, int, int, int] | None = None

    def _set_game_mode(self, enabled: bool, now: float, w: int = 640, h: int = 480, tap_xy: tuple[float, float] | None = None) -> None:
        self.game_mode = bool(enabled)
        self._last_tap_toggle_wall = now
        if self.game_mode:
            # Stop New Year confetti & celebration banner, shake screen, and launch 3D AR targets!
            self._confetti.clear()
            self._celebration_until_wall = -10.0
            self.game_score = 0
            self.game_hits = 0
            self.game_combo = 0
            self._targets.clear()
            self._ensure_targets(w, h, now, desired=4)
            self._shake_until_wall = max(self._shake_until_wall, now + 0.32)
            self._shake_intensity = max(self._shake_intensity, 9.0)
            self._flash_born_wall = now
            self._flash_until_wall = max(self._flash_until_wall, now + 0.18)
            self._flash_intensity = max(self._flash_intensity, 0.24)
            px = tap_xy[0] if tap_xy else (w * 0.5)
            py = tap_xy[1] if tap_xy else (h * 0.24)
            self._shockwaves.append(_ShockwaveRing(px, py, 10.0, 145.0, 0.42, 0.42, (60, 245, 255)))
            self._popups.append(
                _FloatingHitPopup(w * 0.5, max(74.0, h * 0.25), "AR TARGET GAME ON!", (60, 245, 255), 1.4, 1.4, 0.92)
            )
        else:
            self._targets.clear()
            self._hitstop_frames = 0
            self._popups.append(
                _FloatingHitPopup(w * 0.5, max(74.0, h * 0.25), "CELEBRATION MODE", (45, 215, 255), 1.2, 1.2, 0.80)
            )

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        if "speed" in patch:
            self.speed_scale = max(0.5, min(2.5, float(patch["speed"])))
        if "scale" in patch:
            self.rocket_scale = max(0.6, min(2.2, float(patch["scale"])))
        for key in ("banner_text", "bannerText", "text", "message"):
            if key in patch and patch[key] is not None:
                cleaned = str(patch[key]).strip()
                if cleaned:
                    self.banner_text = cleaned[:64]
                break
        if "game_mode" in patch or "gameMode" in patch:
            desired = bool(patch.get("game_mode", patch.get("gameMode")))
            if desired != self.game_mode:
                fw, fh = self._last_frame_wh
                self._set_game_mode(desired, time.monotonic(), w=fw, h=fh)
        if patch.get("clear"):
            self._rockets.clear()
            self._particles.clear()
            self._confetti.clear()
            self._shockwaves.clear()
            self._popups.clear()
            self._targets.clear()
            self._hitstop_frames = 0
            self._celebration_until_wall = -10.0
            self._flash_until_wall = -10.0
            self._shake_until_wall = -10.0
        return self.status_dict()

    def status_dict(self) -> dict[str, Any]:
        return {
            "bannerText": self.banner_text,
            "launches": self.launches_count,
            "bursts": self.bursts_count,
            "speed": self.speed_scale,
            "scale": self.rocket_scale,
            "gameMode": self.game_mode,
            "gameScore": self.game_score,
            "gameHits": self.game_hits,
            "gameCombo": self.game_combo,
            "activeTargets": len(self._targets),
        }

    def _spawn_single_target(self, w: int, h: int, now: float, force_kind: str | None = None) -> _ArTarget:
        kind = force_kind or random.choices(["drone", "crate", "barrel"], weights=[0.42, 0.36, 0.22], k=1)[0]
        margin_x = max(54.0, w * 0.13)
        tx = random.uniform(margin_x, max(margin_x + 20.0, w - margin_x))
        # Avoid stacking right on top of an existing target
        for _ in range(6):
            if all(abs(tx - t.x) > max(55.0, w * 0.14) for t in self._targets):
                break
            tx = random.uniform(margin_x, max(margin_x + 20.0, w - margin_x))
        min_y = max(72.0, h * 0.18)
        max_y = max(min_y + 24.0, h * 0.56)
        ty = random.uniform(min_y, max_y)
        if kind == "drone":
            vx = random.choice([-1.0, 1.0]) * random.uniform(42.0, 88.0)
            radius = max(24.0, min(38.0, w * 0.056))
            bob_amp, bob_freq, pts = 16.0, random.uniform(2.6, 4.0), 150
        elif kind == "barrel":
            vx = random.choice([-1.0, 1.0]) * random.uniform(18.0, 42.0)
            radius = max(24.0, min(36.0, w * 0.052))
            bob_amp, bob_freq, pts = 8.0, random.uniform(1.6, 2.5), 200
        else:  # crate
            vx = random.choice([-1.0, 1.0]) * random.uniform(24.0, 56.0)
            radius = max(25.0, min(38.0, w * 0.056))
            bob_amp, bob_freq, pts = 10.0, random.uniform(1.8, 2.8), 100

        tid = self._next_target_id
        self._next_target_id += 1
        return _ArTarget(
            target_id=tid,
            kind=kind,
            x=tx,
            y=ty,
            vx=vx,
            vy=0.0,
            base_y=ty,
            bob_amp=bob_amp,
            bob_freq=bob_freq,
            phase=random.uniform(0.0, 2.0 * math.pi),
            radius_px=radius,
            yaw=random.uniform(-0.6, 0.6),
            pitch=random.uniform(0.18, 0.36),
            spin_yaw=random.uniform(0.7, 1.5) * random.choice([-1.0, 1.0]),
            born_wall=now,
            points=pts,
        )

    def _ensure_targets(self, w: int, h: int, now: float, desired: int = 4) -> None:
        kinds_present = {t.kind for t in self._targets}
        # Guarantee variety (at least one drone, one crate, and one explosive barrel)
        for req_kind in ("drone", "crate", "barrel"):
            if len(self._targets) < desired and req_kind not in kinds_present:
                self._targets.append(self._spawn_single_target(w, h, now, force_kind=req_kind))
                kinds_present.add(req_kind)
        while len(self._targets) < desired:
            self._targets.append(self._spawn_single_target(w, h, now))

    def _apply_blast_to_targets(
        self,
        bx: float,
        by: float,
        blast_radius: float,
        now: float,
        w: int,
        h: int,
        power: float = 0.0,
        chain_depth: int = 0,
    ) -> int:
        """Forgiving blast-radius hit test against 3D targets, triggering explosive barrel chain reactions & hitstop."""
        if not self.game_mode or not self._targets:
            return 0
        hit_targets: list[_ArTarget] = []
        remaining: list[_ArTarget] = []
        for t in self._targets:
            dist = math.hypot(t.x - bx, t.y - by)
            # Generous forgiving hit envelope so webcam jitter never feels punishing
            if dist <= (t.radius_px * 1.45 + blast_radius):
                hit_targets.append(t)
            else:
                remaining.append(t)
        if not hit_targets:
            return 0

        self._targets = remaining
        total_destroyed = len(hit_targets)
        barrels_triggered: list[_ArTarget] = []

        for t in hit_targets:
            if (now - self._last_hit_wall) <= 3.6:
                self.game_combo += 1
            else:
                self.game_combo = 1
            self._last_hit_wall = now
            self.game_hits += 1
            mult = min(5, max(1, self.game_combo))
            gained = t.points * mult
            self.game_score += gained

            if t.kind == "barrel":
                barrels_triggered.append(t)
                pop_col = (60, 120, 255)
                lbl = f"BARREL BOOM! +{gained}"
            elif t.kind == "drone":
                pop_col = (255, 235, 65)
                lbl = f"DRONE +{gained}" + (f" x{mult}" if mult > 1 else "")
            else:
                pop_col = (55, 210, 255)
                lbl = f"CRATE +{gained}" + (f" x{mult}" if mult > 1 else "")

            self._popups.append(_FloatingHitPopup(t.x, t.y - 10.0, lbl, pop_col, 1.15, 1.15, 0.72 if mult == 1 else 0.86))

            # Debris & sparks flying out of destroyed 3D target
            debris_col = (60, 95, 255) if t.kind == "barrel" else ((255, 225, 60) if t.kind == "drone" else (55, 185, 255))
            for _ in range(22 if t.kind != "barrel" else 42):
                ang = random.uniform(0.0, 2.0 * math.pi)
                spd = random.uniform(85.0, 320.0 if t.kind != "barrel" else 460.0)
                self._particles.append(
                    _RocketParticle(
                        x=t.x,
                        y=t.y,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        life=random.uniform(0.40, 0.90),
                        max_life=0.90,
                        radius=random.uniform(3.0, 7.0),
                        color_bgr=random.choice([debris_col, (245, 250, 255), (45, 175, 255)]),
                        kind="firework",
                    )
                )

        # Heavy hitstop freeze (2 frames normal hit, 3 frames for barrel/multi-hit/mega charge) + heavy screen shake!
        is_big_hit = bool(barrels_triggered) or total_destroyed >= 2 or power >= 0.45 or chain_depth > 0
        self._hitstop_frames = max(self._hitstop_frames, 3 if is_big_hit else 2)
        self._shake_until_wall = max(self._shake_until_wall, now + (0.42 if is_big_hit else 0.26))
        self._shake_intensity = max(self._shake_intensity, (12.5 if is_big_hit else 7.2))
        self._flash_born_wall = now
        self._flash_until_wall = max(self._flash_until_wall, now + (0.24 if is_big_hit else 0.14))
        self._flash_intensity = max(self._flash_intensity, (0.36 if is_big_hit else 0.18))

        # Explosive barrels trigger secondary chain-reaction blasts!
        if chain_depth < 3:
            for b in barrels_triggered:
                chain_r = max(125.0, w * 0.22)
                self._shockwaves.append(_ShockwaveRing(b.x, b.y, 14.0, chain_r * 1.15, 0.52, 0.52, (55, 115, 255)))
                self._shockwaves.append(_ShockwaveRing(b.x, b.y, 8.0, chain_r * 0.85, 0.42, 0.42, (60, 230, 255)))
                total_destroyed += self._apply_blast_to_targets(
                    b.x, b.y, chain_r, now, w, h, power=1.0, chain_depth=chain_depth + 1
                )

        return total_destroyed

    @staticmethod
    def _project_3d_box_vertices(
        cx: float,
        cy: float,
        hx: float,
        hy: float,
        hz: float,
        yaw: float,
        pitch: float,
    ) -> list[tuple[int, int]]:
        """Projects 8 corners of a 3D bounding box centered at (cx, cy) onto 2D image pixels."""
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        cpit, spit = math.cos(pitch), math.sin(pitch)
        cam_z = 260.0
        focal = 255.0
        corners = [
            (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
            (-hx, -hy, hz),  (hx, -hy, hz),  (hx, hy, hz),  (-hx, hy, hz),
        ]
        projected: list[tuple[int, int]] = []
        for vx, vy, vz in corners:
            # Rotate around Y (yaw), then X (pitch)
            rx = vx * cyaw + vz * syaw
            rz1 = -vx * syaw + vz * cyaw
            ry = vy * cpit - rz1 * spit
            rz = vy * spit + rz1 * cpit
            persp = focal / max(70.0, cam_z + rz)
            projected.append((int(round(cx + rx * persp)), int(round(cy + ry * persp))))
        return projected

    def _draw_3d_target(self, out: np.ndarray, target: _ArTarget, now: float) -> None:
        import cv2

        spawn_scale = min(1.0, max(0.15, (now - target.born_wall) / 0.25))
        r = target.radius_px * spawn_scale
        if target.kind == "drone":
            hx, hy, hz = r * 1.15, r * 0.46, r * 0.78
            edge_col = (255, 225, 45)    # Neon cyan-teal
            fill_col = (130, 95, 18)
            tag_txt = "DRONE"
        elif target.kind == "barrel":
            hx, hy, hz = r * 0.68, r * 1.05, r * 0.68
            edge_col = (60, 80, 255)     # Explosive crimson-red
            fill_col = (28, 30, 145)
            tag_txt = "TNT"
        else:  # crate
            hx, hy, hz = r * 0.88, r * 0.88, r * 0.88
            edge_col = (45, 190, 255)    # Amber-gold crate
            fill_col = (20, 88, 138)
            tag_txt = "CRATE"

        pts = self._project_3d_box_vertices(target.x, target.y, hx, hy, hz, target.yaw, target.pitch)
        # Translucent shaded front & top faces
        ov = out.copy()
        front_face = np.array([pts[0], pts[1], pts[2], pts[3]], dtype=np.int32)
        top_face = np.array([pts[0], pts[1], pts[5], pts[4]], dtype=np.int32)
        side_face = np.array([pts[1], pts[5], pts[6], pts[2]], dtype=np.int32)
        cv2.fillConvexPoly(ov, top_face, tuple(min(255, int(c * 1.25)) for c in fill_col), cv2.LINE_AA)
        cv2.fillConvexPoly(ov, side_face, tuple(int(c * 0.8) for c in fill_col), cv2.LINE_AA)
        cv2.fillConvexPoly(ov, front_face, fill_col, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.48, out, 0.52, 0, out)

        # Crisp 3D bounding-box wireframe (12 cube edges)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for a, b in edges:
            cv2.line(out, pts[a], pts[b], edge_col, 2, cv2.LINE_AA)

        # Distinct visual signature per target type
        if target.kind == "drone":
            # 4 spinning quadcopter rotor discs on top corners + glowing red scanner eye
            rotor_r = max(5, int(round(r * 0.34)))
            for corner_i in (0, 1, 4, 5):
                rx, ry = pts[corner_i]
                cv2.ellipse(out, (rx, ry - 3), (rotor_r, max(2, rotor_r // 3)), 0, 0, 360, (255, 248, 175), 1, cv2.LINE_AA)
            eye_r = max(3, int(round(r * 0.18)))
            pulse = int(170 + 85 * abs(math.sin(now * 9.0 + target.phase)))
            cv2.circle(out, (int(round(target.x)), int(round(target.y))), eye_r, (40, 40, pulse), -1, cv2.LINE_AA)
        elif target.kind == "crate":
            # Crossed wooden/tech X-braces on front face
            cv2.line(out, pts[0], pts[2], (95, 225, 255), 1, cv2.LINE_AA)
            cv2.line(out, pts[1], pts[3], (95, 225, 255), 1, cv2.LINE_AA)
        elif target.kind == "barrel":
            # Bright yellow hazard stripe across middle of explosive barrel
            mid_l = ((pts[0][0] + pts[3][0]) // 2, (pts[0][1] + pts[3][1]) // 2)
            mid_r = ((pts[1][0] + pts[2][0]) // 2, (pts[1][1] + pts[2][1]) // 2)
            cv2.line(out, mid_l, mid_r, (40, 230, 255), 4, cv2.LINE_AA)

        # Target micro-tag directly above 3D box
        top_y = min(p[1] for p in pts)
        cv2.putText(
            out,
            tag_txt,
            (int(round(target.x - 18)), max(16, top_y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            edge_col,
            1,
            cv2.LINE_AA,
        )

    def _draw_smoke_trails(self, out: np.ndarray) -> None:
        """Renders shrinking translucent smoke circles behind the last 6-10 (x, y) positions of each rocket."""
        import cv2

        if not any(len(r.trail) >= 2 for r in self._rockets):
            return
        trail_layer = out.copy()
        for r in self._rockets:
            pts = list(r.trail)
            n = len(pts)
            if n < 2:
                continue
            max_rad = 10.0 + 9.0 * r.power
            for idx, (tx, ty) in enumerate(pts):
                frac = float(idx + 1) / float(n)  # 0 (oldest, smallest) -> 1 (newest, largest)
                rad = max(2, int(round(max_rad * (0.28 + 0.72 * frac))))
                if frac > 0.72:
                    col = (95, 200, 255)    # Warm orange-gold glow near nozzle
                elif frac > 0.42:
                    col = (185, 205, 225)   # Mid warm smoke
                else:
                    col = (165, 175, 190)   # Faint trailing mist
                cv2.circle(trail_layer, (int(round(tx)), int(round(ty))), rad, col, -1, cv2.LINE_AA)
        cv2.addWeighted(trail_layer, 0.42, out, 0.58, 0, out)

    def _draw_interactive_game_textbox(
        self,
        out: np.ndarray,
        hud_y: int,
        finger_hover: bool,
    ) -> tuple[int, int, int, int]:
        """Draws the clickable/finger-tappable AR Game Mode textbox at top-right of the video."""
        import cv2

        h, w = out.shape[:2]
        if self.game_mode:
            combo_txt = f" x{self.game_combo}" if self.game_combo > 1 else ""
            label = f"AR GAME | PTS {self.game_score}{combo_txt} | TAP: EXIT"
            border = (85, 255, 130) if not finger_hover else (255, 255, 255)
            text_col = (170, 255, 200)
        else:
            label = "TAP BOX: AR TARGET GAME"
            border = (60, 235, 255) if not finger_hover else (85, 255, 130)
            text_col = (235, 248, 255)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.38, min(0.50, w / 1180.0))
        (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
        box_w = tw + 22
        box_h = th + 18
        x2 = w - 10
        x1 = max(10, x2 - box_w)
        y1 = max(10, int(hud_y))
        y2 = min(h - 10, y1 + box_h)

        ov = out.copy()
        bg_col = (20, 48, 34) if self.game_mode else (18, 24, 42)
        cv2.rectangle(ov, (x1, y1), (x2, y2), bg_col, -1)
        cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
        cv2.rectangle(out, (x1, y1), (x2, y2), border, 2 if (finger_hover or self.game_mode) else 1, cv2.LINE_AA)
        cv2.putText(out, label, (x1 + 11, y2 - 8), font, scale, text_col, 1, cv2.LINE_AA)
        return (x1, y1, x2, y2)

    def _match_or_create_hand(self, x: float, y: float, w: int, now: float, used_ids: set[int]) -> _HandChargeState:
        """Spatial nearest-neighbor tracker so multi-person hands keep charge state even when MediaPipe swaps list order."""
        max_dist = max(90.0, w * 0.24)
        best_id: int | None = None
        best_d = max_dist
        for tid, st in self._hand_states.items():
            if tid in used_ids:
                continue
            d = math.hypot(st.last_x - x, st.last_y - y)
            if d < best_d:
                best_d = d
                best_id = tid
        if best_id is not None:
            st = self._hand_states[best_id]
            st.last_x = x
            st.last_y = y
            st.last_seen_wall = now
            used_ids.add(best_id)
            return st

        tid = self._next_hand_id
        self._next_hand_id += 1
        st = _HandChargeState(track_id=tid, last_x=x, last_y=y, last_seen_wall=now)
        self._hand_states[tid] = st
        used_ids.add(tid)
        return st

    def _spawn_rocket(
        self,
        x: float,
        y: float,
        dx: float,
        dy: float,
        h: int,
        now: float,
        charge_power: float = 0.0,
    ) -> None:
        p = max(0.0, min(1.0, float(charge_power)))
        mag = math.hypot(dx, dy)
        if mag < 1e-3:
            ux, uy = 0.0, -1.0
        else:
            ux, uy = dx / mag, dy / mag
        if uy > -0.30:
            ux = ux * 0.45
            uy = -0.90
            n = math.hypot(ux, uy)
            ux, uy = ux / n, uy / n

        # Holding the fist longer launches a visibly larger, heavier-thrust rocket (up to 2.65x scale!)
        eff_scale = self.rocket_scale * (1.0 + 1.65 * p)
        base_speed = max(240.0, h * 0.56) * self.speed_scale * (1.0 + 0.18 * p)
        accel = max(400.0, h * 1.08) * self.speed_scale * (1.0 + 0.25 * p)
        self._rockets.append(
            _RocketProjectile(
                x=x,
                y=y,
                vx=ux * base_speed,
                vy=uy * base_speed,
                ax=ux * accel,
                ay=uy * accel,
                born_wall=now,
                scale=eff_scale,
                power=p,
            )
        )
        self.launches_count += 1
        self._last_banner_wall = now

        # Palm launch shockwave rings scale with charge power
        self._shockwaves.append(
            _ShockwaveRing(x, y, 14.0 + 8.0 * p, 98.0 + 88.0 * p, 0.36 + 0.12 * p, 0.36 + 0.12 * p, (255, 225, 60))
        )
        self._shockwaves.append(
            _ShockwaveRing(x, y, 8.0 + 6.0 * p, 64.0 + 62.0 * p, 0.28 + 0.10 * p, 0.28 + 0.10 * p, (60, 175, 255))
        )
        if p >= 0.50:
            self._shockwaves.append(
                _ShockwaveRing(x, y, 10.0, 140.0 + 70.0 * p, 0.44, 0.44, (235, 85, 255))
            )

        # Burst of launch ignition sparks scaled by charge power
        spark_count = int(round(22 + 34 * p))
        for _ in range(spark_count):
            ang = random.uniform(0, 2.0 * math.pi)
            spd = random.uniform(75.0, 255.0 + 160.0 * p)
            col = random.choice([(45, 180, 255), (70, 235, 255), (255, 225, 60), (245, 250, 255), (235, 95, 255)])
            self._particles.append(
                _RocketParticle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    life=random.uniform(0.28, 0.55 + 0.25 * p),
                    max_life=0.55 + 0.25 * p,
                    radius=random.uniform(2.5, 5.0 + 3.2 * p),
                    color_bgr=col,
                    kind="spark",
                )
            )

    def _spawn_firework_explosion(
        self,
        x: float,
        y: float,
        w: int,
        h: int,
        now: float,
        power: float = 0.0,
    ) -> None:
        p = max(0.0, min(1.0, float(power)))
        self.bursts_count += 1
        if not self.game_mode:
            self._celebration_born_wall = now
            self._celebration_until_wall = now + 3.8 + 1.4 * p
            self._celebration_power = max(self._celebration_power * 0.5, p)
        else:
            # In AR Target Game mode, evaluate forgiving blast radius against all active 3D targets!
            blast_r = 34.0 + 54.0 * p
            self._apply_blast_to_targets(x, y, blast_r, now, w, h, power=p)

        # Screen flash & subtle impact camera-shake grow dramatically with fist hold charge
        flash_dur = 0.16 + 0.20 * p
        self._flash_born_wall = now
        self._flash_until_wall = max(self._flash_until_wall, now + flash_dur)
        self._flash_intensity = max(self._flash_intensity, 0.14 + 0.42 * p)
        if p >= 0.20 or self.game_mode:
            self._shake_until_wall = max(self._shake_until_wall, now + 0.22 + 0.24 * p)
            self._shake_intensity = max(self._shake_intensity, 3.0 + 8.5 * p)
        if p >= 0.55:
            self._hitstop_frames = max(self._hitstop_frames, 2)

        self._shockwaves.append(
            _ShockwaveRing(x, y, 12.0 + 10.0 * p, 130.0 + 165.0 * p, 0.45 + 0.18 * p, 0.45 + 0.18 * p, (70, 225, 255))
        )
        self._shockwaves.append(
            _ShockwaveRing(x, y, 6.0 + 6.0 * p, 88.0 + 125.0 * p, 0.35 + 0.14 * p, 0.35 + 0.14 * p, (235, 85, 255))
        )
        if p >= 0.35:
            self._shockwaves.append(
                _ShockwaveRing(x, y, 16.0, 190.0 + 110.0 * p, 0.56, 0.56, (50, 210, 255))
            )
        if p >= 0.70:
            self._shockwaves.append(
                _ShockwaveRing(x, y, 8.0, 250.0 + 80.0 * p, 0.64, 0.64, (245, 250, 255))
            )

        palette = [
            (45, 215, 255),   # Gold
            (255, 230, 50),   # Cyan
            (235, 75, 255),   # Magenta
            (85, 255, 130),   # Neon Lime
            (75, 125, 255),   # Coral Red
            (245, 250, 255),  # Star White
        ]
        firework_count = int(round(38 + 98 * p))
        for _ in range(firework_count):
            ang = random.uniform(0, 2.0 * math.pi)
            spd = random.uniform(90.0, 330.0 + 230.0 * p)
            life_max = 0.95 + 0.45 * p
            self._particles.append(
                _RocketParticle(
                    x=x,
                    y=y,
                    vx=math.cos(ang) * spd,
                    vy=math.sin(ang) * spd,
                    life=random.uniform(0.50, life_max),
                    max_life=life_max,
                    radius=random.uniform(2.5 + 1.0 * p, 5.5 + 3.8 * p),
                    color_bgr=random.choice(palette),
                    kind="firework",
                )
            )

        # Secondary starburst clusters flanking high-power explosions
        if p >= 0.40:
            clusters = 2 if p < 0.75 else 4
            for k in range(clusters):
                c_ang = (2.0 * math.pi * k / clusters) + random.uniform(-0.3, 0.3)
                c_dist = 42.0 + 55.0 * p
                sx = max(24.0, min(w - 24.0, x + math.cos(c_ang) * c_dist))
                sy = max(24.0, min(h - 24.0, y + math.sin(c_ang) * c_dist))
                c_col = random.choice(palette)
                self._shockwaves.append(_ShockwaveRing(sx, sy, 6.0, 75.0 + 55.0 * p, 0.42, 0.42, c_col))
                for _ in range(18):
                    ang = random.uniform(0, 2.0 * math.pi)
                    spd = random.uniform(60.0, 210.0 + 90.0 * p)
                    self._particles.append(
                        _RocketParticle(
                            x=sx,
                            y=sy,
                            vx=math.cos(ang) * spd,
                            vy=math.sin(ang) * spd,
                            life=random.uniform(0.45, 1.05),
                            max_life=1.05,
                            radius=random.uniform(2.5, 5.5 + 2.0 * p),
                            color_bgr=c_col,
                            kind="firework",
                        )
                    )

        # Shower of colorful tumbling confetti only in Celebration Mode (stopped when AR Target Game is active!)
        if not self.game_mode:
            confetti_count = int(round(65 + 125 * p))
            burst_share = int(confetti_count * 0.48)
            for i in range(confetti_count):
                if i < burst_share:
                    ang = random.uniform(0, 2.0 * math.pi)
                    spd = random.uniform(55.0, 220.0 + 130.0 * p)
                    cx, cy = x, y
                    vx, vy = math.cos(ang) * spd, math.sin(ang) * spd - (40.0 + 45.0 * p)
                else:
                    cx = random.uniform(16.0, max(32.0, w - 16.0))
                    cy = random.uniform(8.0, max(24.0, h * 0.30))
                    vx = random.uniform(-45.0, 45.0)
                    vy = random.uniform(25.0, 105.0)
                life = random.uniform(2.2, 3.8 + 1.4 * p)
                size_boost = 1.0 + 0.38 * p
                self._confetti.append(
                    _ConfettiPiece(
                        x=cx,
                        y=cy,
                        vx=vx,
                        vy=vy,
                        angle=random.uniform(0, 2.0 * math.pi),
                        spin=random.uniform(-9.0, 9.0),
                        sway_phase=random.uniform(0, 2.0 * math.pi),
                        sway_amp=random.uniform(28.0, 72.0),
                        size_w=random.uniform(5.0, 10.5) * size_boost,
                        size_h=random.uniform(3.0, 6.0) * size_boost,
                        life=life,
                        max_life=life,
                        color_bgr=random.choice(palette),
                    )
                )

    def _draw_celebration_banner(self, out: np.ndarray, now: float) -> None:
        """Draws a glowing animated 'HAPPY 2027!' celebration overlay with golden sparkles."""
        import cv2

        if self.game_mode or now > self._celebration_until_wall:
            self._last_banner_rect = None
            return
        h, w = out.shape[:2]
        age = max(0.0, now - self._celebration_born_wall)
        rem = max(0.0, self._celebration_until_wall - now)
        # Elastic pop-in over first 0.25s, gentle fade-out in final 0.55s
        pop = 1.0 + 0.22 * math.exp(-age * 7.5) * math.cos(age * 16.0) if age < 0.55 else 1.0
        alpha = min(1.0, age / 0.14) * min(1.0, rem / 0.55)
        if alpha <= 0.03:
            return

        text = self.banner_text
        font = cv2.FONT_HERSHEY_DUPLEX
        power_boost = 1.0 + 0.30 * max(0.0, min(1.0, self._celebration_power))
        base_scale = max(0.85, min(2.65, (w / 520.0) * pop * power_boost))
        # Auto-shrink slightly if the user configures a long custom message so it never clips off-screen
        thickness = max(2, int(round(base_scale * 2.1)))
        (tw, th), _ = cv2.getTextSize(text, font, base_scale, thickness)
        if tw > (w - 48) and tw > 0:
            shrink = max(0.45, (w - 48) / float(tw))
            base_scale *= shrink
            thickness = max(2, int(round(base_scale * 2.0)))
            (tw, th), _ = cv2.getTextSize(text, font, base_scale, thickness)
        tx = max(12, (w - tw) // 2)
        ty = max(th + 54, int(h * 0.26))

        layer = out.copy()
        # Dark glow pill behind letters for crisp legibility on any camera background
        pad_x, pad_y = 22, 16
        rx1 = max(6, tx - pad_x)
        ry1 = max(44, ty - th - pad_y)
        rx2 = min(w - 6, tx + tw + pad_x)
        ry2 = min(h - 10, ty + pad_y)
        self._last_banner_rect = (rx1, ry1, rx2, ry2)
        border_col = (235, 95, 255) if self._celebration_power >= 0.70 else (45, 215, 255)
        cv2.rectangle(layer, (rx1, ry1), (rx2, ry2), (16, 14, 34), -1)
        cv2.rectangle(layer, (rx1, ry1), (rx2, ry2), border_col, 2 + (1 if self._celebration_power >= 0.55 else 0), cv2.LINE_AA)

        # Drop shadow + outer neon gold/cyan glow + bright white-gold core
        cv2.putText(layer, text, (tx + 3, ty + 3), font, base_scale, (10, 10, 20), thickness + 5, cv2.LINE_AA)
        cv2.putText(layer, text, (tx, ty), font, base_scale, border_col, thickness + 3, cv2.LINE_AA)
        cv2.putText(layer, text, (tx, ty), font, base_scale, (185, 248, 255), thickness, cv2.LINE_AA)

        # Twinkling 4-point star sparkles around the banner (scales with charge intensity!)
        num_stars = int(round(6 + 8 * max(0.0, min(1.0, self._celebration_power))))
        for k in range(num_stars):
            ang = now * 2.4 + k * (2.0 * math.pi / max(1, num_stars))
            sx = int(round((rx1 + rx2) * 0.5 + math.cos(ang) * ((rx2 - rx1) * 0.54)))
            sy = int(round((ry1 + ry2) * 0.5 + math.sin(ang) * ((ry2 - ry1) * 0.68)))
            sr = int(4 + (4 + 4 * self._celebration_power) * abs(math.sin(now * 8.0 + k)))
            scol = (60, 230, 255) if (k % 2 == 0) else (255, 235, 80)
            cv2.line(layer, (sx - sr, sy), (sx + sr, sy), scol, 2, cv2.LINE_AA)
            cv2.line(layer, (sx, sy - sr), (sx, sy + sr), scol, 2, cv2.LINE_AA)

        cv2.addWeighted(layer, 0.88 * alpha, out, 1.0 - 0.88 * alpha, 0, out)

    def _draw_rocket(self, out: np.ndarray, rocket: _RocketProjectile, now: float) -> None:
        import cv2

        angle = math.atan2(rocket.vy, rocket.vx)
        ca = math.cos(angle)
        sa = math.sin(angle)
        s = max(0.6, rocket.scale)

        def to_world(pts_local: list[tuple[float, float]]) -> np.ndarray:
            arr = []
            for lx, ly in pts_local:
                wx = rocket.x + (lx * ca - ly * sa) * s
                wy = rocket.y + (lx * sa + ly * ca) * s
                arr.append([int(round(wx)), int(round(wy))])
            return np.array(arr, dtype=np.int32)

        flicker = 1.0 + 0.28 * math.sin(now * 62.0 + rocket.born_wall * 13.0)
        outer_flame = to_world([(-18, -7), (-46 * flicker, 0), (-18, 7)])
        inner_flame = to_world([(-18, -4), (-32 * flicker, 0), (-18, 4)])
        cv2.fillConvexPoly(out, outer_flame, (25, 120, 255), cv2.LINE_AA)
        cv2.fillConvexPoly(out, inner_flame, (145, 245, 255), cv2.LINE_AA)

        fin_top = to_world([(-19, -8), (-26, -18), (-8, -8)])
        fin_bot = to_world([(-19, 8), (-26, 18), (-8, 8)])
        cv2.fillConvexPoly(out, fin_top, (45, 75, 245), cv2.LINE_AA)
        cv2.fillConvexPoly(out, fin_bot, (45, 75, 245), cv2.LINE_AA)

        body = to_world([(-19, -9), (12, -9), (20, -5), (20, 5), (12, 9), (-19, 9)])
        cv2.fillConvexPoly(out, body, (238, 244, 252), cv2.LINE_AA)
        cv2.polylines(out, [body], True, (75, 95, 125), 1, cv2.LINE_AA)

        stripe = to_world([(-11, -9), (-4, -9), (-4, 9), (-11, 9)])
        cv2.fillConvexPoly(out, stripe, (245, 215, 45), cv2.LINE_AA)

        nose = to_world([(14, -9), (34, 0), (14, 9)])
        cv2.fillConvexPoly(out, nose, (45, 85, 255), cv2.LINE_AA)

        win_cx = int(round(rocket.x + (5.0 * ca) * s))
        win_cy = int(round(rocket.y + (5.0 * sa) * s))
        cv2.circle(out, (win_cx, win_cy), max(3, int(round(5 * s))), (255, 220, 60), -1, cv2.LINE_AA)
        cv2.circle(out, (win_cx, win_cy), max(3, int(round(5 * s))), (65, 85, 120), 1, cv2.LINE_AA)

    def update_and_render(
        self,
        frame_bgr: np.ndarray,
        hand_landmarks_list: list[Any],
        hud_y: int = 10,
    ) -> np.ndarray:
        import cv2

        h, w = frame_bgr.shape[:2]
        self._last_frame_wh = (w, h)
        now = time.monotonic()
        dt = max(0.008, min(0.10, now - self._last_step_wall))
        self._last_step_wall = now
        # Hitstop freeze: pause target & explosion stepping for 2-3 frames on big hits so impacts feel heavy!
        in_hitstop = self._hitstop_frames > 0
        if in_hitstop:
            self._hitstop_frames -= 1
            sim_dt = 0.0
        else:
            sim_dt = dt
        out = frame_bgr.copy()

        hud_state = "DESTROY 3D TARGETS!" if self.game_mode else "MAKE FIST TO CHARGE"
        hud_accent = (85, 255, 130) if self.game_mode else (245, 215, 45)

        # Check finger-tap on either the interactive AR Game textbox OR the active celebration banner textbox!
        finger_hover = False
        any_charged = any(now <= s.charged_until for s in self._hand_states.values())
        for lms in hand_landmarks_list[:8]:
            idx_up, mid_up, _, _ = _finger_extended_states(lms)
            if idx_up and not _is_closed_fist(lms):
                fx = float(lms[8].x) * w
                fy = float(lms[8].y) * h
                tapped_box = False
                if self._last_tap_box_rect is not None:
                    bx1, by1, bx2, by2 = self._last_tap_box_rect
                    if (bx1 - 14) <= fx <= (bx2 + 14) and (by1 - 14) <= fy <= (by2 + 14):
                        finger_hover = True
                        tapped_box = True
                if (not tapped_box) and (not self.game_mode) and (self._last_banner_rect is not None):
                    rx1, ry1, rx2, ry2 = self._last_banner_rect
                    if rx1 <= fx <= rx2 and ry1 <= fy <= ry2:
                        finger_hover = True
                        tapped_box = True
                if tapped_box and (not mid_up or not any_charged):
                    cv2.circle(out, (int(round(fx)), int(round(fy))), 14, (85, 255, 130), 2, cv2.LINE_AA)
                    if (not self._finger_in_tap_box) and (now - self._last_tap_toggle_wall) >= 0.75:
                        self._set_game_mode(not self.game_mode, now, w=w, h=h, tap_xy=(fx, fy))
                        break
        self._finger_in_tap_box = finger_hover

        used_ids: set[int] = set()
        for lms in hand_landmarks_list[:8]:
            pcx_n, pcy_n, _, curls, _ = _palm_metrics(lms)
            palm_x = pcx_n * w
            palm_y = pcy_n * h
            avg_curl = sum(curls) / 4.0
            aim_dx = (float(lms[9].x) - float(lms[0].x)) * w
            aim_dy = (float(lms[9].y) - float(lms[0].y)) * h

            st = self._match_or_create_hand(palm_x, palm_y, w, now, used_ids)
            fist = _is_closed_fist(lms)
            open_hand = _is_open_hand(lms)

            if fist:
                if st.fist_since is None:
                    st.fist_since = now
                    st.fist_baseline_curl = avg_curl
                    st.peak_charge_power = 0.0
                else:
                    st.fist_baseline_curl = min(st.fist_baseline_curl, avg_curl)
                held = now - st.fist_since
                st.charge_level = min(1.0, max(0.25, held / 0.25))
                # Progressive mega-charge ramps smoothly from 0.0 -> 1.0 over ~2.7s fist hold!
                st.charge_power = min(1.0, max(0.0, (held - 0.12) / 2.65))
                st.peak_charge_power = max(st.peak_charge_power, st.charge_power)
                if held >= 0.05:
                    st.charged_until = now + 1.50
                    st.aim_dx = aim_dx
                    st.aim_dy = aim_dy

                # Glowing energy charge aura around EVERY person's closed fist — grows & shifts color as charge rises!
                p = st.charge_power
                cx, cy = int(round(palm_x)), int(round(palm_y))
                base_r = int(26 + 38 * p)
                pulse_r = int(base_r + (4 + 6 * p) * math.sin(now * (22.0 + 14.0 * p)))
                if p < 0.35:
                    col = (245, 215, 45)      # Electric Cyan
                elif p < 0.75:
                    col = (45, 195, 255)      # Blazing Gold-Orange
                else:
                    col = (235, 85, 255)      # Supernova Magenta
                cv2.circle(out, (cx, cy), pulse_r, col, 2 + (1 if p >= 0.55 else 0), cv2.LINE_AA)
                arc_deg = int(360 * (0.20 + 0.80 * p))
                cv2.ellipse(
                    out,
                    (cx, cy),
                    (pulse_r + 7, pulse_r + 7),
                    -90,
                    0,
                    arc_deg,
                    (60, 245, 255) if p < 0.75 else (255, 240, 140),
                    3 + (1 if p >= 0.70 else 0),
                    cv2.LINE_AA,
                )
                orb_count = int(round(3 + 5 * p))
                for k in range(orb_count):
                    a = now * (7.5 + 6.5 * p) + k * (2.0 * math.pi / orb_count)
                    sx = int(round(cx + math.cos(a) * (pulse_r + 10 + 4 * p)))
                    sy = int(round(cy + math.sin(a) * (pulse_r + 10 + 4 * p)))
                    cv2.circle(out, (sx, sy), int(3 + 2.5 * p), (150, 250, 255) if p < 0.75 else (255, 255, 255), -1, cv2.LINE_AA)

                size_mult = 1.0 + 1.65 * p
                charge_lbl = f"MEGA {size_mult:.1f}x!" if p >= 0.75 else f"CHARGE {size_mult:.1f}x"
                cv2.putText(
                    out,
                    charge_lbl,
                    (max(6, cx - 44), max(22, cy - pulse_r - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46 + 0.14 * p,
                    col,
                    2,
                    cv2.LINE_AA,
                )

                hud_state = f"CHARGING {int(round(p * 100))}% ({size_mult:.1f}x) — OPEN HAND!" if p > 0.08 else "ARMED! HOLD FIST FOR BIGGER ROCKET"
                hud_accent = col
            else:
                st.fist_since = None
                burst_delta = (avg_curl - st.fist_baseline_curl) >= 0.24
                if (open_hand or burst_delta) and now <= st.charged_until and (now - st.last_launch_wall) >= 0.38:
                    launch_power = st.peak_charge_power
                    st.charged_until = 0.0
                    st.charge_level = 0.0
                    st.charge_power = 0.0
                    st.peak_charge_power = 0.0
                    st.last_launch_wall = now
                    self._spawn_rocket(
                        palm_x,
                        palm_y,
                        aim_dx or st.aim_dx,
                        aim_dy or st.aim_dy,
                        h,
                        now,
                        charge_power=launch_power,
                    )
                    hud_state = f"MEGA ROCKET ({1.0 + 1.65 * launch_power:.1f}x)!" if launch_power >= 0.60 else "ROCKET LAUNCHED!"
                    hud_accent = (235, 95, 255) if launch_power >= 0.60 else (55, 160, 255)
                elif now <= st.charged_until:
                    hud_state = "OPEN HAND WIDE TO LAUNCH!"
                    hud_accent = (60, 245, 255)
                else:
                    st.charge_power = 0.0
                    st.peak_charge_power = 0.0

        # Prune stale hands only after coasting + charge expiry
        for tid in list(self._hand_states.keys()):
            st = self._hand_states[tid]
            if (now - st.last_seen_wall) > 0.75 and now > st.charged_until:
                del self._hand_states[tid]

        # Step & render 3D bounding-box targets (drones, crates, explosive barrels) in AR Target Game Mode
        if self.game_mode:
            if not in_hitstop and len(self._targets) < 4:
                self._ensure_targets(w, h, now, desired=4)
            margin_x = max(46.0, w * 0.09)
            for t in self._targets:
                if sim_dt > 0.0:
                    t.x += t.vx * sim_dt
                    if t.x < margin_x:
                        t.x = margin_x
                        t.vx = abs(t.vx)
                    elif t.x > (w - margin_x):
                        t.x = w - margin_x
                        t.vx = -abs(t.vx)
                    t.y = t.base_y + math.sin(now * t.bob_freq + t.phase) * t.bob_amp
                    t.yaw += t.spin_yaw * sim_dt
                self._draw_3d_target(out, t, now)

        # Step active rockets + store smoke trail history + forgiving target blast checks
        alive_rockets: list[_RocketProjectile] = []
        for r in self._rockets:
            if sim_dt > 0.0:
                r.vx += r.ax * sim_dt
                r.vy += r.ay * sim_dt
                r.x += r.vx * sim_dt
                r.y += r.vy * sim_dt
            speed = max(1.0, math.hypot(r.vx, r.vy))
            bx = r.x - (r.vx / speed) * 22.0 * r.scale
            by = r.y - (r.vy / speed) * 22.0 * r.scale
            if sim_dt > 0.0 or len(r.trail) == 0:
                r.trail.append((bx, by))

            if sim_dt > 0.0:
                exhaust_cnt = int(round(2 + 3 * r.power))
                spread = 4.0 + 7.0 * r.power
                for _ in range(exhaust_cnt):
                    self._particles.append(
                        _RocketParticle(
                            x=bx + random.uniform(-spread, spread),
                            y=by + random.uniform(-spread, spread),
                            vx=-r.vx * 0.14 + random.uniform(-35 - 25 * r.power, 35 + 25 * r.power),
                            vy=-r.vy * 0.14 + random.uniform(-35 - 25 * r.power, 35 + 25 * r.power),
                            life=random.uniform(0.22, 0.45 + 0.18 * r.power),
                            max_life=0.45 + 0.18 * r.power,
                            radius=random.uniform(3.0 + 1.5 * r.power, 7.0 + 5.0 * r.power),
                            color_bgr=random.choice([(35, 145, 255), (90, 235, 255), (195, 210, 225), (235, 110, 255)]),
                            kind="smoke" if random.random() < 0.45 else "spark",
                        )
                    )

            hit_any_target = False
            if self.game_mode and sim_dt > 0.0:
                direct_envelope = 22.0 + 26.0 * r.power
                for t in self._targets:
                    if math.hypot(r.x - t.x, r.y - t.y) <= (t.radius_px * 1.45 + direct_envelope):
                        hit_any_target = True
                        break

            near_edge = r.y < max(42, h * 0.14) or r.x < 32 or r.x > (w - 32) or r.y > (h - 24)
            expired = (now - r.born_wall) > 1.35
            if hit_any_target or (sim_dt > 0.0 and (near_edge or expired)):
                self._spawn_firework_explosion(
                    max(30.0, min(w - 30.0, r.x)),
                    max(36.0, min(h - 30.0, r.y)),
                    w,
                    h,
                    now,
                    power=r.power,
                )
            else:
                alive_rockets.append(r)
        self._rockets = alive_rockets

        # Render translucent shrinking smoke trail circles behind each rocket
        self._draw_smoke_trails(out)

        # Step & render shockwaves (frozen during hitstop frames!)
        alive_waves: list[_ShockwaveRing] = []
        for sw in self._shockwaves:
            sw.life -= sim_dt
            if sw.life <= 0:
                continue
            prog = 1.0 - (sw.life / max(1e-3, sw.max_life))
            cur_r = int(round(sw.radius + (sw.max_radius - sw.radius) * prog))
            thick = max(1, int(round(4 * (1.0 - prog))))
            cv2.circle(out, (int(round(sw.x)), int(round(sw.y))), cur_r, sw.color_bgr, thick, cv2.LINE_AA)
            alive_waves.append(sw)
        self._shockwaves = alive_waves

        # Step & render sparks/fireworks (frozen during hitstop frames!)
        alive_parts: list[_RocketParticle] = []
        for p in self._particles:
            p.life -= sim_dt
            if p.life <= 0:
                continue
            p.x += p.vx * sim_dt
            p.y += p.vy * sim_dt
            if p.kind == "firework":
                p.vy += 220.0 * sim_dt
                if sim_dt > 0.0:
                    p.vx *= 0.97
            elif p.kind == "smoke" and sim_dt > 0.0:
                p.vx *= 0.94
                p.vy *= 0.94
            frac = max(0.0, min(1.0, p.life / max(1e-3, p.max_life)))
            rad = max(1, int(round(p.radius * (1.3 - 0.5 * frac if p.kind == "smoke" else frac))))
            col = tuple(int(c * (0.35 + 0.65 * frac)) for c in p.color_bgr)
            cv2.circle(out, (int(round(p.x)), int(round(p.y))), rad, col, -1, cv2.LINE_AA)
            alive_parts.append(p)
        self._particles = alive_parts[-750:]

        # Step & render tumbling festive confetti pieces (Celebration Mode only)
        alive_confetti: list[_ConfettiPiece] = []
        for c in self._confetti:
            c.life -= sim_dt
            if c.life <= 0 or c.y > (h + 18):
                continue
            if sim_dt > 0.0:
                c.vy = min(175.0, c.vy + 115.0 * sim_dt)
                c.vx *= 0.96
                c.angle += c.spin * sim_dt
                sway_vx = math.sin(now * 5.2 + c.sway_phase) * c.sway_amp
                c.x += (c.vx + sway_vx) * sim_dt
                c.y += c.vy * sim_dt

            ca = math.cos(c.angle)
            sa = math.sin(c.angle)
            tumble = max(0.28, abs(math.cos(c.angle * 1.4)))
            hw = c.size_w * 0.5
            hh = c.size_h * 0.5 * tumble
            pts = np.array(
                [
                    [int(round(c.x + (-hw * ca - -hh * sa))), int(round(c.y + (-hw * sa + -hh * ca)))],
                    [int(round(c.x + (hw * ca - -hh * sa))), int(round(c.y + (hw * sa + -hh * ca)))],
                    [int(round(c.x + (hw * ca - hh * sa))), int(round(c.y + (hw * sa + hh * ca)))],
                    [int(round(c.x + (-hw * ca - hh * sa))), int(round(c.y + (-hw * sa + hh * ca)))],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(out, pts, c.color_bgr, cv2.LINE_AA)
            alive_confetti.append(c)
        self._confetti = alive_confetti[-520:]

        # Draw rockets on top of particles/confetti
        for r in self._rockets:
            self._draw_rocket(out, r, now)

        # Render floating hit score / mode popups
        alive_popups: list[_FloatingHitPopup] = []
        for pop in self._popups:
            pop.life -= dt
            if pop.life <= 0:
                continue
            pop.y -= 36.0 * dt
            (ptw, _), _ = cv2.getTextSize(pop.text, cv2.FONT_HERSHEY_DUPLEX, pop.scale, 2)
            px = max(10, min(w - ptw - 10, int(round(pop.x - ptw * 0.5))))
            py = max(28, min(h - 16, int(round(pop.y))))
            cv2.putText(out, pop.text, (px + 2, py + 2), cv2.FONT_HERSHEY_DUPLEX, pop.scale, (10, 12, 20), 4, cv2.LINE_AA)
            cv2.putText(out, pop.text, (px, py), cv2.FONT_HERSHEY_DUPLEX, pop.scale, pop.color_bgr, 2, cv2.LINE_AA)
            alive_popups.append(pop)
        self._popups = alive_popups[-16:]

        # Brief golden-white blast flash & impact camera shake for charged explosions
        if now < self._flash_until_wall:
            rem_frac = max(0.0, (self._flash_until_wall - now) / max(0.05, self._flash_until_wall - self._flash_born_wall))
            flash_a = max(0.0, min(0.55, self._flash_intensity * rem_frac))
            if flash_a > 0.02:
                flash_img = np.full_like(out, (190, 235, 255))
                cv2.addWeighted(flash_img, flash_a, out, 1.0 - flash_a, 0, out)
        else:
            self._flash_intensity = 0.0

        if now < self._shake_until_wall and self._shake_intensity > 0.5:
            amp = self._shake_intensity * max(0.15, (self._shake_until_wall - now) / 0.45)
            dx_sh = int(round(random.uniform(-amp, amp)))
            dy_sh = int(round(random.uniform(-amp, amp)))
            if dx_sh != 0 or dy_sh != 0:
                m_shift = np.float32([[1, 0, dx_sh], [0, 1, dy_sh]])
                out = cv2.warpAffine(out, m_shift, (w, h), borderMode=cv2.BORDER_REPLICATE)
        else:
            self._shake_intensity = 0.0

        # Draw animated configurable celebration banner when rockets burst
        self._draw_celebration_banner(out, now)

        # Draw interactive finger-tappable AR Target Game textbox at top-right
        self._last_tap_box_rect = self._draw_interactive_game_textbox(out, hud_y, finger_hover)

        if (now - self._last_banner_wall) < 1.0:
            hud_state = "ROCKET LAUNCHED!"
            hud_accent = (55, 160, 255)

        # Compact on-screen gesture HUD pill
        hands_cnt = len(hand_landmarks_list)
        hud_text = (
            f"ROCKET LAUNCHER [{hud_state}] | Multi-Person ({hands_cnt} hands) | "
            f"Fist -> Open Hand | Launches: {self.launches_count}"
        )
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.36, min(0.48, w / 1280.0))
        (tw, th), _ = cv2.getTextSize(hud_text, font, scale, 1)
        x1, y1 = 10, max(10, int(hud_y))
        x2, y2 = min(w - 10, x1 + tw + 24), y1 + th + 16
        ov = out.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), (14, 18, 28), -1)
        cv2.addWeighted(ov, 0.72, out, 0.28, 0, out)
        cv2.rectangle(out, (x1, y1), (x2, y2), hud_accent, 1)
        cv2.putText(out, hud_text, (x1 + 12, y2 - 7), font, scale, (240, 248, 255), 1, cv2.LINE_AA)
        return out


@dataclass
class _CoastedBox:
    x1: int
    y1: int
    x2: int
    y2: int
    last_seen_wall: float


class PrivacyShieldLayer:
    """Zero-leak face/region privacy blur with +15% dilation and 0.5s temporal coasting."""

    def __init__(self, mode: str = "all_faces", coast_s: float = 0.55, dilation: float = 0.15) -> None:
        self.mode = mode if mode in ("all_faces", "except_primary", "pixelate") else "all_faces"
        self.coast_s = max(0.1, float(coast_s))
        self.dilation = max(0.05, float(dilation))
        self._coasted: list[_CoastedBox] = []

    def apply_to_frame(self, frame_bgr: np.ndarray, face_landmarks_list: list[Any]) -> np.ndarray:
        import cv2

        h, w = frame_bgr.shape[:2]
        self._last_frame_wh = (w, h)
        now = time.monotonic()

        new_boxes: list[_CoastedBox] = []
        # Sort left-to-right; in `except_primary` mode skip the largest foreground face
        faces_with_area = []
        for lms in face_landmarks_list:
            xs = [float(lm.x) * w for lm in lms]
            ys = [float(lm.y) * h for lm in lms]
            bw = max(1.0, max(xs) - min(xs))
            bh = max(1.0, max(ys) - min(ys))
            faces_with_area.append((bw * bh, min(xs), min(ys), max(xs), max(ys)))
        faces_with_area.sort(key=lambda item: -item[0])

        start_idx = 1 if (self.mode == "except_primary" and len(faces_with_area) >= 1) else 0
        for _, x0, y0, x1, y1 in faces_with_area[start_idx:]:
            pad_x = (x1 - x0) * self.dilation
            pad_y = (y1 - y0) * self.dilation
            new_boxes.append(
                _CoastedBox(
                    x1=max(0, int(x0 - pad_x)),
                    y1=max(0, int(y0 - pad_y)),
                    x2=min(w, int(x1 + pad_x)),
                    y2=min(h, int(y1 + pad_y)),
                    last_seen_wall=now,
                )
            )

        if new_boxes:
            self._coasted = new_boxes
        else:
            # Temporal coasting prevents 1-frame unblurred face leaks during brief detector dropouts
            self._coasted = [b for b in self._coasted if (now - b.last_seen_wall) <= self.coast_s]

        if not self._coasted:
            return frame_bgr

        out = frame_bgr.copy()
        for b in self._coasted:
            roi = out[b.y1 : b.y2, b.x1 : b.x2]
            if roi.size == 0:
                continue
            if self.mode == "pixelate":
                rh, rw = roi.shape[:2]
                small = cv2.resize(roi, (max(4, rw // 14), max(4, rh // 14)), interpolation=cv2.INTER_LINEAR)
                out[b.y1 : b.y2, b.x1 : b.x2] = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)
            else:
                k = max(15, (min(roi.shape[0], roi.shape[1]) // 3) | 1)
                out[b.y1 : b.y2, b.x1 : b.x2] = cv2.GaussianBlur(roi, (k, k), 0)
        return out


class StyleFilterLayer:
    """Pure OpenCV real-time artistic stylization ('comic' | 'sketch' | 'cyberpunk')."""

    def __init__(self, style: str = "comic") -> None:
        self.style = style if style in ("comic", "sketch", "cyberpunk") else "comic"

    def apply_to_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        import cv2

        if self.style == "sketch":
            _, color_sketch = cv2.pencilSketch(frame_bgr, sigma_s=50, sigma_r=0.08, shade_factor=0.04)
            return color_sketch
        if self.style == "cyberpunk":
            edges = cv2.Canny(cv2.GaussianBlur(frame_bgr, (5, 5), 0), 65, 160)
            neon = np.zeros_like(frame_bgr)
            neon[edges > 0] = (245, 210, 35)
            dark = (frame_bgr.astype(np.float32) * 0.65).astype(np.uint8)
            return cv2.add(dark, neon)
        # Default: comic
        return cv2.stylization(frame_bgr, sigma_s=50, sigma_r=0.35)


class Mp4StreamRecorder:
    """Non-blocking H.264 + AAC MP4 recorder with live Coordinator PCM audio capture and YPipe provenance metadata."""

    AUDIO_SAMPLE_RATE = 16000
    AUDIO_BYTES_PER_SEC = AUDIO_SAMPLE_RATE * 2  # 16 kHz mono Int16 (s16le)

    def __init__(
        self,
        output_path: str | Path,
        width: int = 640,
        height: int = 480,
        fps: int = 25,
        audio_pull_url: str | None = None,
    ) -> None:
        self.output_path = Path(output_path).expanduser()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = max(160, int(width) - (int(width) % 2))
        self.height = max(120, int(height) - (int(height) % 2))
        self.fps = max(5, min(60, int(fps)))
        self.audio_pull_url = (audio_pull_url or "").strip() or None
        self._video_tmp_path = self.output_path.with_suffix(".video.tmp.mp4")
        self._audio_tmp_path = self.output_path.with_suffix(".audio.tmp.pcm")
        self._proc: subprocess.Popen[bytes] | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._audio_thread: threading.Thread | None = None
        self._audio_lock = threading.Lock()
        self._audio_file: Any | None = None
        self._audio_bytes_written = 0
        self._audio_real_chunks = 0
        self._start_wall = 0.0
        self._frames = 0
        self._error: str | None = None
        self._ffmpeg_bin: str | None = None

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._stop.is_set()

    def start(self) -> bool:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self._error = "ffmpeg not found on PATH (required for MP4 recording)."
            return False
        self._ffmpeg_bin = ffmpeg_bin
        self._start_wall = time.monotonic()
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-metadata",
            "comment=YPipe.com — Local AI Augmented Video",
            str(self._video_tmp_path),
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._error = str(exc)
            return False
        self._thread = threading.Thread(target=self._loop, name="studio-mp4-recorder", daemon=True)
        self._thread.start()
        if self.audio_pull_url:
            try:
                self._audio_file = open(self._audio_tmp_path, "wb")
                self._audio_thread = threading.Thread(target=self._audio_loop, name="studio-mp4-audio", daemon=True)
                self._audio_thread.start()
            except Exception as exc:
                logger.warning("Audio capture init failed (recording video-only): %s", exc)
        return True

    def write(self, frame_bgr: np.ndarray) -> None:
        if not self.is_recording or frame_bgr is None or frame_bgr.size == 0:
            return
        try:
            self._queue.put_nowait(frame_bgr.copy())
        except queue.Full:
            pass

    def write_audio_pcm(self, pcm16_bytes: bytes) -> None:
        """Directly feeds 16 kHz mono s16le PCM audio bytes (used by tests or local audio bridges)."""
        if not pcm16_bytes or self._stop.is_set():
            return
        with self._audio_lock:
            if self._audio_file is None:
                try:
                    self._audio_file = open(self._audio_tmp_path, "wb")
                except OSError:
                    return
            try:
                self._audio_file.write(pcm16_bytes)
                self._audio_bytes_written += len(pcm16_bytes)
                self._audio_real_chunks += 1
            except OSError:
                pass

    def _audio_loop(self) -> None:
        """Polls Coordinator's /audio endpoint while recording and writes time-aligned 16 kHz s16le PCM."""
        opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        url = self.audio_pull_url
        if not url:
            return
        while not self._stop.is_set():
            try:
                req = urllib_request.Request(url, method="GET")
                with opener.open(req, timeout=1.0) as resp:
                    if resp.status == 200:
                        chunk = resp.read()
                        if chunk:
                            elapsed_s = max(0.0, time.monotonic() - self._start_wall)
                            expected_bytes = int(elapsed_s * self.AUDIO_BYTES_PER_SEC)
                            expected_bytes -= expected_bytes % 2
                            with self._audio_lock:
                                if self._audio_file is not None:
                                    # Pad leading silence if mic audio started after video recording began
                                    gap = expected_bytes - (self._audio_bytes_written + len(chunk))
                                    if gap > self.AUDIO_BYTES_PER_SEC // 4:
                                        pad = min(gap, self.AUDIO_BYTES_PER_SEC * 10)
                                        pad -= pad % 2
                                        if pad > 0:
                                            self._audio_file.write(b"\x00" * pad)
                                            self._audio_bytes_written += pad
                                    self._audio_file.write(chunk)
                                    self._audio_bytes_written += len(chunk)
                                    self._audio_real_chunks += 1
                    elif resp.status == 410:
                        break
            except Exception:
                pass
            self._stop.wait(0.14)

    def _loop(self) -> None:
        import cv2

        while not self._stop.is_set() or not self._queue.empty():
            try:
                frame = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if frame is None:
                break
            proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                break
            try:
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
                self._frames += 1
            except Exception as exc:
                self._error = str(exc)
                break

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._audio_thread is not None:
            self._audio_thread.join(timeout=2.0)
        with self._audio_lock:
            if self._audio_file is not None:
                try:
                    self._audio_file.flush()
                    self._audio_file.close()
                except Exception:
                    pass
                self._audio_file = None

        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass

        audio_included = False
        if self._video_tmp_path.is_file():
            has_audio = self._audio_real_chunks > 0 and self._audio_tmp_path.is_file() and self._audio_tmp_path.stat().st_size >= 640
            if has_audio and self._ffmpeg_bin:
                mux_cmd = [
                    self._ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(self._video_tmp_path),
                    "-f",
                    "s16le",
                    "-ar",
                    str(self.AUDIO_SAMPLE_RATE),
                    "-ac",
                    "1",
                    "-i",
                    str(self._audio_tmp_path),
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    "-metadata",
                    "comment=YPipe.com — Local AI Augmented Video",
                    str(self.output_path),
                ]
                try:
                    mux_res = subprocess.run(mux_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                    if mux_res.returncode == 0 and self.output_path.is_file():
                        audio_included = True
                except Exception as exc:
                    logger.warning("Audio mux failed, falling back to video-only MP4: %s", exc)
            if not audio_included:
                try:
                    self._video_tmp_path.replace(self.output_path)
                except OSError as exc:
                    self._error = str(exc)

        for tmp in (self._video_tmp_path, self._audio_tmp_path):
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

        return {
            "outputPath": str(self.output_path),
            "framesRecorded": self._frames,
            "audioIncluded": audio_included,
            "audioBytes": self._audio_bytes_written,
            "exists": self.output_path.is_file(),
            "bytes": self.output_path.stat().st_size if self.output_path.is_file() else 0,
            "error": self._error,
        }
