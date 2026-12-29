"""Real-Time Photo Face-Swap & Puppeteering Layer (Pure OpenCV + MediaPipe, Apache-2.0).

Supports both full-face portrait puppeteering (`region="full_face"`) and targeted
upper-face / eye-region blending (`region="upper_face_glasses_free"`) so users can blend
a glasses-free reference portrait over their eye area at 25–30+ FPS on CPU.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
import threading
from typing import Any

import numpy as np

from augmented_vision_mcp.biometric_sentinel import (
    FACE_LANDMARKER_URL,
    _ensure_mediapipe_model as ensure_mediapipe_model,
)

logger = logging.getLogger("augmented_vision_mcp.face_puppet")

PUPPET_LANDMARK_INDICES: tuple[int, ...] = (
    # Face oval (36 points)
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    # Left brow & eye
    70, 63, 105, 66, 107, 33, 160, 158, 133, 153, 144,
    # Right brow & eye
    336, 296, 334, 293, 300, 362, 385, 387, 263, 373, 380,
    # Nose
    168, 6, 197, 195, 5, 4, 1, 98, 327,
    # Outer & inner lips
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146, 78, 13, 308, 14,
)

_OVAL_COUNT = 36
# Indices within PUPPET_LANDMARK_INDICES covering brows + eyes + upper nose bridge
_UPPER_FACE_SUBSET = list(range(36, 61))


def build_default_demo_portrait(size: int = 384) -> np.ndarray:
    import cv2

    img = np.full((size, size, 3), (38, 44, 58), dtype=np.uint8)
    cx, cy = size // 2, int(size * 0.50)
    cv2.ellipse(img, (cx, cy), (int(size * 0.28), int(size * 0.36)), 0, 0, 360, (175, 205, 238), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, int(size * 0.25)), (int(size * 0.29), int(size * 0.16)), 0, 180, 360, (48, 36, 28), -1, cv2.LINE_AA)
    ex_off, ey = int(size * 0.105), int(size * 0.44)
    for sx in (-1, 1):
        cv2.ellipse(img, (cx + sx * ex_off, ey), (int(size * 0.052), int(size * 0.028)), 0, 0, 360, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + sx * ex_off, ey), int(size * 0.022), (72, 118, 168), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + sx * ex_off, ey), int(size * 0.011), (20, 20, 20), -1, cv2.LINE_AA)
        cv2.line(img, (cx + sx * int(size * 0.05), int(size * 0.38)), (cx + sx * int(size * 0.16), int(size * 0.385)), (48, 36, 28), max(2, size // 80), cv2.LINE_AA)
    cv2.line(img, (cx, int(size * 0.45)), (cx - 4, int(size * 0.56)), (145, 175, 210), 3, cv2.LINE_AA)
    cv2.ellipse(img, (cx, int(size * 0.66)), (int(size * 0.085), int(size * 0.03)), 0, 0, 360, (118, 122, 204), -1, cv2.LINE_AA)
    return img


def _load_target_image_bgr(target_image_path: str | None = None, target_image_base64: str | None = None) -> tuple[np.ndarray | None, str]:
    import cv2

    if target_image_base64 and target_image_base64.strip():
        raw = target_image_base64.strip()
        if "," in raw and raw.lower().startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return img, "base64"
        except Exception as exc:
            logger.warning("Could not decode target_image_base64: %s", exc)
    if target_image_path and target_image_path.strip():
        p = Path(target_image_path.strip()).expanduser()
        if p.exists() and p.is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                return img, str(p)
    return None, "none"


def _compute_delaunay_triangles(points: np.ndarray, width: int, height: int) -> list[tuple[int, int, int]]:
    import cv2

    subdiv = cv2.Subdiv2D((0, 0, max(2, int(width)), max(2, int(height))))
    clamped = np.column_stack([np.clip(points[:, 0], 0.0, float(width - 1)), np.clip(points[:, 1], 0.0, float(height - 1))])
    for x, y in clamped:
        subdiv.insert((float(x), float(y)))
    triangles: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for t in subdiv.getTriangleList():
        pts = [(t[0], t[1]), (t[2], t[3]), (t[4], t[5])]
        if any(not (0 <= px < width and 0 <= py < height) for px, py in pts):
            continue
        idxs: list[int] = []
        ok = True
        for px, py in pts:
            dists = np.hypot(clamped[:, 0] - px, clamped[:, 1] - py)
            best = int(np.argmin(dists))
            if float(dists[best]) > 3.5:
                ok = False
                break
            idxs.append(best)
        if not ok or len(set(idxs)) != 3:
            continue
        key = tuple(sorted(idxs))
        if key not in seen:
            seen.add(key)
            triangles.append((idxs[0], idxs[1], idxs[2]))
    return triangles


def _warp_triangle(src_img: np.ndarray, dst_img: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> None:
    import cv2

    r_src = cv2.boundingRect(np.float32([t_src]))
    r_dst = cv2.boundingRect(np.float32([t_dst]))
    if r_src[2] <= 0 or r_src[3] <= 0 or r_dst[2] <= 0 or r_dst[3] <= 0:
        return
    sh, sw = src_img.shape[:2]
    dh, dw = dst_img.shape[:2]
    if r_src[0] < 0 or r_src[1] < 0 or r_src[0] + r_src[2] > sw or r_src[1] + r_src[3] > sh:
        return
    if r_dst[0] < 0 or r_dst[1] < 0 or r_dst[0] + r_dst[2] > dw or r_dst[1] + r_dst[3] > dh:
        return
    src_tri = np.float32([(t_src[i][0] - r_src[0], t_src[i][1] - r_src[1]) for i in range(3)])
    dst_tri = np.float32([(t_dst[i][0] - r_dst[0], t_dst[i][1] - r_dst[1]) for i in range(3)])
    warped = cv2.warpAffine(
        src_img[r_src[1] : r_src[1] + r_src[3], r_src[0] : r_src[0] + r_src[2]],
        cv2.getAffineTransform(src_tri, dst_tri),
        (r_dst[2], r_dst[3]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    mask = np.zeros((r_dst[3], r_dst[2], 3), dtype=np.float32)
    cv2.fillConvexPoly(mask, np.int32(dst_tri), (1.0, 1.0, 1.0), 16, 0)
    roi = dst_img[r_dst[1] : r_dst[1] + r_dst[3], r_dst[0] : r_dst[0] + r_dst[2]]
    dst_img[r_dst[1] : r_dst[1] + r_dst[3], r_dst[0] : r_dst[0] + r_dst[2]] = (
        roi.astype(np.float32) * (1.0 - mask) + warped.astype(np.float32) * mask
    ).astype(np.uint8)


def _extract_subset_points(landmarks: Any, width: int, height: int) -> np.ndarray | None:
    if not landmarks or len(landmarks) < 420:
        return None
    return np.array(
        [(float(landmarks[idx].x) * width, float(landmarks[idx].y) * height) for idx in PUPPET_LANDMARK_INDICES],
        dtype=np.float32,
    )


class FacePuppetEngine:
    """Thread-safe real-time photo face-swap & glasses-free eye-region puppeteering engine."""

    def __init__(
        self,
        target_image_path: str | None = None,
        target_image_base64: str | None = None,
        blend_mode: str = "seamless",
        region: str = "full_face",
    ) -> None:
        self._lock = threading.Lock()
        self.blend_mode = blend_mode if blend_mode in ("seamless", "alpha") else "seamless"
        self.region = region if region in ("full_face", "upper_face_glasses_free") else "full_face"
        self._src_img: np.ndarray | None = None
        self._src_pts: np.ndarray | None = None
        self._triangles: list[tuple[int, int, int]] = []
        self._target_label: str = "builtin_demo_avatar"
        self._has_face_mesh: bool = False
        self.set_target_image(target_image_path=target_image_path, target_image_base64=target_image_base64)

    @property
    def target_label(self) -> str:
        with self._lock:
            return self._target_label

    @property
    def has_face_mesh(self) -> bool:
        with self._lock:
            return self._has_face_mesh

    def set_target_image(
        self,
        target_image_path: str | None = None,
        target_image_base64: str | None = None,
        blend_mode: str | None = None,
        region: str | None = None,
    ) -> dict[str, Any]:
        import cv2

        img, label = _load_target_image_bgr(target_image_path, target_image_base64)
        used_fallback = False
        if img is None:
            img = build_default_demo_portrait(384)
            label = "builtin_demo_avatar"
            used_fallback = True

        h, w = img.shape[:2]
        if max(h, w) > 768:
            sc = 768.0 / float(max(h, w))
            img = cv2.resize(img, (max(64, int(w * sc)), max(64, int(h * sc))), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]

        src_pts: np.ndarray | None = None
        triangles: list[tuple[int, int, int]] = []
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            model_path = ensure_mediapipe_model("face_landmarker.task", FACE_LANDMARKER_URL)
            if model_path is not None:
                opts = vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(model_path)),
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1,
                )
                lm = vision.FaceLandmarker.create_from_options(opts)
                try:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if res and res.face_landmarks:
                        src_pts = _extract_subset_points(res.face_landmarks[0], w, h)
                        if src_pts is not None:
                            triangles = _compute_delaunay_triangles(src_pts, w, h)
                finally:
                    lm.close()
        except Exception as exc:
            logger.warning("Target portrait landmarking skipped: %s", exc)

        with self._lock:
            self._src_img = img
            self._src_pts = src_pts
            self._triangles = triangles
            self._target_label = label
            self._has_face_mesh = src_pts is not None and len(triangles) >= 12
            if blend_mode in ("seamless", "alpha"):
                self.blend_mode = blend_mode
            if region in ("full_face", "upper_face_glasses_free"):
                self.region = region
            return {
                "targetLabel": self._target_label,
                "blendMode": self.blend_mode,
                "region": self.region,
                "usedDefaultAvatar": used_fallback,
                "faceMeshDetected": self._has_face_mesh,
                "triangleCount": len(self._triangles),
            }

    def apply_to_frame(self, frame_bgr: np.ndarray, face_landmarks_list: list[Any]) -> tuple[np.ndarray, int]:
        import cv2

        if frame_bgr is None or frame_bgr.size == 0 or not face_landmarks_list:
            return frame_bgr, 0
        with self._lock:
            src_img = self._src_img
            src_pts = self._src_pts
            triangles = list(self._triangles)
            blend_mode = self.blend_mode
            region = self.region
            has_mesh = self._has_face_mesh

        if src_img is None:
            return frame_bgr, 0

        out = frame_bgr.copy()
        h, w = out.shape[:2]
        swapped = 0
        for lms in face_landmarks_list:
            dst_pts = _extract_subset_points(lms, w, h)
            if dst_pts is None:
                continue
            if has_mesh and src_pts is not None and triangles:
                warped = out.copy()
                for i0, i1, i2 in triangles:
                    _warp_triangle(
                        src_img,
                        warped,
                        np.array([src_pts[i0], src_pts[i1], src_pts[i2]], dtype=np.float32),
                        np.array([dst_pts[i0], dst_pts[i1], dst_pts[i2]], dtype=np.float32),
                    )
                mask_pts = dst_pts[_UPPER_FACE_SUBSET] if region == "upper_face_glasses_free" else dst_pts[:_OVAL_COUNT]
                hull = cv2.convexHull(np.int32(np.round(mask_pts)))
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(mask, hull, 255)
                x, y, bw, bh = cv2.boundingRect(hull)
                if bw < 16 or bh < 16:
                    continue
                if blend_mode == "seamless" and x > 2 and y > 2 and (x + bw) < (w - 2) and (y + bh) < (h - 2):
                    try:
                        out = cv2.seamlessClone(warped, out, mask, (x + bw // 2, y + bh // 2), cv2.NORMAL_CLONE)
                        swapped += 1
                        continue
                    except Exception:
                        pass
                k = max(5, (min(bw, bh) // 10) | 1)
                soft = cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32)[:, :, None] / 255.0
                out = (out.astype(np.float32) * (1.0 - soft) + warped.astype(np.float32) * soft).astype(np.uint8)
                swapped += 1
            else:
                # Fallback feathered-ellipse overlay when target portrait has no detectable human mesh (e.g. stylized avatar/cartoon)
                oval_pts = np.int32(np.round(dst_pts[:_OVAL_COUNT]))
                x, y, bw, bh = cv2.boundingRect(oval_pts)
                if bw < 16 or bh < 16:
                    continue
                pad_x = int(bw * 0.15)
                pad_y = int(bh * 0.18)
                x0 = max(0, x - pad_x)
                y0 = max(0, y - pad_y)
                x1 = min(w, x + bw + pad_x)
                y1 = min(h, y + bh + pad_y)
                if x1 <= x0 + 8 or y1 <= y0 + 8:
                    continue
                resized = cv2.resize(src_img, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
                ellipse_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.ellipse(
                    ellipse_mask,
                    ((x1 - x0) // 2, (y1 - y0) // 2),
                    (max(4, (x1 - x0) // 2 - 2), max(4, (y1 - y0) // 2 - 2)),
                    0,
                    0,
                    360,
                    255,
                    -1,
                )
                k = max(5, (min(x1 - x0, y1 - y0) // 12) | 1)
                soft = cv2.GaussianBlur(ellipse_mask, (k, k), 0).astype(np.float32)[:, :, None] / 255.0
                roi = out[y0:y1, x0:x1].astype(np.float32)
                out[y0:y1, x0:x1] = (roi * (1.0 - soft) + resized.astype(np.float32) * soft).astype(np.uint8)
                swapped += 1
        return out, swapped
