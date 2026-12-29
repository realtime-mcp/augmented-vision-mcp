"""3D Stylized Avatar Head Layer (`avatar_head`) for realtime-vision-studio-mcp (AGPL-3.0-only).

AMD Ryzen CPU/APU-friendly (zero CUDA required) real-time 3D stylized head overlay:
- Driven by MediaPipe FaceLandmarker 4x4 facial transformation matrix (position, yaw/pitch/roll,
  scale) and 52 ARKit-style facial blendshapes (`jawOpen`, `eyeBlinkLeft/Right`,
  `mouthSmileLeft/Right`, `browInnerUp`, etc.) with configurable exponential temporal smoothing.
- Loads standard `.GLB` / `.VRM` head meshes (including morph-target blendshape deltas) via a
  zero-dependency binary glTF parser, OR renders a crisp built-in procedural 3D faceted RPG
  head mesh out of the box when no `modelPath` is supplied.
- Modes:
  - `"face_overlay"`: Tracks user's face position/scale (+12% oversize to cover real face on turns),
    alpha-composited over live video.
  - `"floating_chatbot"`: Pinned companion mirroring head rotation and expressions only.
- Background: `"transparent"` (composited over live feed) or `"pure_black"` (`#000000`, ready
  for future Pepper's Ghost hologram outputs).
- Decoupled extension hooks (reserved for hologram phase): `layout="single"` (future
  `"peppers_ghost_4way"`), `shader="lit" | "hologram_cyan"`, plus lightweight SSE pose/blendshape
  telemetry (`event: avatar_pose`) on TelemetryStreamHub.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import struct
import threading
from typing import Any

import numpy as np

logger = logging.getLogger("augmented_vision_mcp.avatar_head")


@dataclass
class HeadMeshAsset:
    """CPU-friendly 3D triangle mesh with optional ARKit morph targets."""

    vertices: np.ndarray  # (N, 3) float32 normalized to unit head radius ~1.0
    triangles: np.ndarray  # (M, 3) int32
    face_colors: np.ndarray  # (M, 3) float32 BGR in [0..255]
    morph_deltas: dict[str, np.ndarray] = field(default_factory=dict)  # blendshape_name -> (N, 3) float32
    source_label: str = "procedural_rpg_head"


def _read_glb_accessor(gltf: dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray | None:
    accessors = gltf.get("accessors") or []
    views = gltf.get("bufferViews") or []
    if not (0 <= acc_idx < len(accessors)):
        return None
    acc = accessors[acc_idx]
    bv_idx = acc.get("bufferView")
    if bv_idx is None or not (0 <= int(bv_idx) < len(views)):
        return None
    bv = views[int(bv_idx)]
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    dtype = comp_map.get(int(acc.get("componentType", 0)))
    ncomp = type_cnt.get(str(acc.get("type", "")))
    if dtype is None or ncomp is None:
        return None
    count = int(acc.get("count", 0))
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or 0)
    elem_bytes = np.dtype(dtype).itemsize * ncomp
    if stride and stride != elem_bytes:
        rows = [
            np.frombuffer(bin_chunk, dtype=dtype, count=ncomp, offset=offset + i * stride)
            for i in range(count)
        ]
        arr = np.vstack(rows) if rows else np.zeros((0, ncomp), dtype=dtype)
    else:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=offset)
        if ncomp > 1:
            arr = arr.reshape((count, ncomp))
    return arr.copy()


def load_glb_or_vrm_head_mesh(model_path: str, max_triangles: int = 2400) -> HeadMeshAsset | None:
    """Parses a binary glTF 2.0 (.glb / .vrm) head mesh with optional ARKit morph targets."""
    p = Path(model_path).expanduser()
    if not p.is_file():
        logger.warning("GLB/VRM model not found: %s", p)
        return None
    raw = p.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        logger.warning("File is not a valid binary glTF (.glb/.vrm): %s", p)
        return None

    json_chunk: bytes | None = None
    bin_chunk: bytes = b""
    pos = 12
    while pos + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, pos)
        pos += 8
        chunk_data = raw[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            json_chunk = chunk_data
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data
    if not json_chunk:
        return None

    try:
        gltf = json.loads(json_chunk.decode("utf-8"))
        meshes = gltf.get("meshes") or []
        if not meshes:
            return None
        mesh0 = meshes[0]
        prims = mesh0.get("primitives") or []
        if not prims:
            return None
        prim = prims[0]
        attrs = prim.get("attributes") or {}
        if "POSITION" not in attrs:
            return None

        verts = _read_glb_accessor(gltf, bin_chunk, int(attrs["POSITION"]))
        if verts is None or verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
            return None
        verts = verts.astype(np.float32)

        if "indices" in prim:
            idx_arr = _read_glb_accessor(gltf, bin_chunk, int(prim["indices"]))
            if idx_arr is None or idx_arr.size < 3:
                return None
            tris = idx_arr.reshape(-1, 3).astype(np.int32)
        else:
            n3 = (len(verts) // 3) * 3
            tris = np.arange(n3, dtype=np.int32).reshape(-1, 3)

        # Normalize vertex coordinates around center with radius ~1.0
        center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
        extent = max(1e-4, float(np.max(verts.max(axis=0) - verts.min(axis=0))) * 0.5)
        verts = (verts - center) / extent

        # Decimate triangle list uniformly if very dense for fast CPU rendering
        if len(tris) > max_triangles:
            step = max(1, len(tris) // max_triangles)
            tris = tris[::step][:max_triangles]

        # Extract morph target names (standard glTF extras.targetNames)
        morph_deltas: dict[str, np.ndarray] = {}
        target_names = (mesh0.get("extras") or {}).get("targetNames") or []
        for t_idx, target in enumerate(prim.get("targets") or []):
            if "POSITION" not in target:
                continue
            delta = _read_glb_accessor(gltf, bin_chunk, int(target["POSITION"]))
            if delta is not None and delta.shape == verts.shape:
                name = str(target_names[t_idx]) if t_idx < len(target_names) else f"morph_{t_idx}"
                morph_deltas[name] = (delta.astype(np.float32) / extent)

        # Base material color (BGR)
        base_bgr = np.array([218.0, 200.0, 185.0], dtype=np.float32)
        mat_idx = prim.get("material")
        mats = gltf.get("materials") or []
        if mat_idx is not None and 0 <= int(mat_idx) < len(mats):
            pbr = mats[int(mat_idx)].get("pbrMetallicRoughness") or {}
            bcf = pbr.get("baseColorFactor")
            if isinstance(bcf, list) and len(bcf) >= 3:
                base_bgr = np.array([float(bcf[2]) * 255.0, float(bcf[1]) * 255.0, float(bcf[0]) * 255.0], dtype=np.float32)

        face_colors = np.tile(base_bgr, (len(tris), 1))
        logger.info("Loaded 3D GLB/VRM head mesh %s (%d verts, %d tris, %d morphs)", p.name, len(verts), len(tris), len(morph_deltas))
        return HeadMeshAsset(
            vertices=verts,
            triangles=tris,
            face_colors=face_colors,
            morph_deltas=morph_deltas,
            source_label=p.name,
        )
    except Exception as exc:
        logger.warning("Failed to parse GLB/VRM mesh %s: %s", p, exc)
        return None


def build_procedural_stylized_head_mesh() -> HeadMeshAsset:
    """Creates a crisp low-poly stylized 3D RPG/chatbot head mesh with ARKit blendshape morphs."""
    # Sculpted UV-sphere head base (14 lat x 18 lon = ~460 crisp triangles)
    n_lat, n_lon = 14, 18
    verts_list: list[list[float]] = []
    for i in range(n_lat + 1):
        v = i / float(n_lat)
        phi = v * math.pi  # 0 (top) .. pi (chin)
        y = math.cos(phi)
        r_ring = math.sin(phi)
        # Sculpt tapered anime/RPG jawline & cheeks
        jaw_taper = 0.72 + 0.28 * (1.0 - max(0.0, -y))
        x_scale = 0.80 * jaw_taper
        z_scale = 0.90 * (0.85 + 0.15 * max(0.0, y))
        for j in range(n_lon):
            theta = (j / float(n_lon)) * 2.0 * math.pi
            x = r_ring * math.sin(theta) * x_scale
            z = r_ring * math.cos(theta) * z_scale
            # Slight nose bridge protrusion on front (+z)
            if z > 0.55 and -0.18 <= y <= 0.24 and abs(x) < 0.16:
                z += 0.14 * (1.0 - abs(x) / 0.16)
            verts_list.append([x, y * 1.08, z])

    verts = np.asarray(verts_list, dtype=np.float32)
    tris_list: list[list[int]] = []
    colors_list: list[list[float]] = []

    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = (i + 1) * n_lon + j
            c = (i + 1) * n_lon + jn
            d = i * n_lon + jn
            for tri in ([a, b, c], [a, c, d]):
                tris_list.append(tri)
                centroid = verts[tri].mean(axis=0)
                cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])
                # Stylized hair cap (deep indigo/slate), eyes (glowing cyan), lips, warm porcelain skin (BGR)
                if cy > 0.42 or cz < -0.12:
                    col = [95.0, 62.0, 54.0]  # Stylized RPG dark hair
                elif cz > 0.52 and 0.08 <= cy <= 0.28 and 0.16 <= abs(cx) <= 0.46:
                    col = [245.0, 220.0, 65.0]  # Glowing RPG cyan eyes
                elif cz > 0.58 and 0.30 <= cy <= 0.40 and 0.12 <= abs(cx) <= 0.48:
                    col = [85.0, 58.0, 48.0]  # Expressive eyebrows
                elif cz > 0.55 and -0.52 <= cy <= -0.32 and abs(cx) <= 0.30:
                    col = [120.0, 115.0, 205.0]  # Mouth / lips
                else:
                    col = [192.0, 212.0, 238.0]  # Warm stylized face shading
                colors_list.append(col)

    tris = np.asarray(tris_list, dtype=np.int32)
    face_colors = np.asarray(colors_list, dtype=np.float32)

    # Analytical ARKit blendshape morph deltas so jaw, blinks, smile, and brows animate smoothly!
    n_v = len(verts)
    jaw_delta = np.zeros((n_v, 3), dtype=np.float32)
    smile_l = np.zeros((n_v, 3), dtype=np.float32)
    smile_r = np.zeros((n_v, 3), dtype=np.float32)
    blink_l = np.zeros((n_v, 3), dtype=np.float32)
    blink_r = np.zeros((n_v, 3), dtype=np.float32)
    brow_up = np.zeros((n_v, 3), dtype=np.float32)

    for idx, (vx, vy, vz) in enumerate(verts):
        if vz > 0.25 and vy < -0.22:
            weight = min(1.0, (-0.22 - vy) / 0.75)
            jaw_delta[idx] = [0.0, -0.32 * weight, -0.06 * weight]
        if vz > 0.40 and -0.55 <= vy <= -0.22:
            if vx < -0.08:
                smile_l[idx] = [-0.08, 0.14, 0.04]
            elif vx > 0.08:
                smile_r[idx] = [0.08, 0.14, 0.04]
        if vz > 0.45 and 0.14 <= vy <= 0.30:
            if -0.48 <= vx <= -0.14:
                blink_l[idx] = [0.0, -0.10, 0.02]
            elif 0.14 <= vx <= 0.48:
                blink_r[idx] = [0.0, -0.10, 0.02]
        if vz > 0.42 and 0.28 <= vy <= 0.45 and abs(vx) <= 0.48:
            brow_up[idx] = [0.0, 0.12, 0.03]

    return HeadMeshAsset(
        vertices=verts,
        triangles=tris,
        face_colors=face_colors,
        morph_deltas={
            "jawOpen": jaw_delta,
            "mouthSmileLeft": smile_l,
            "mouthSmileRight": smile_r,
            "eyeBlinkLeft": blink_l,
            "eyeBlinkRight": blink_r,
            "browInnerUp": brow_up,
        },
        source_label="procedural_rpg_head",
    )


def _rotation_matrix_from_euler(pitch: float, yaw: float, roll: float) -> np.ndarray:
    cx, sx = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cz, sz = math.cos(roll), math.sin(roll)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (rz @ ry @ rx).astype(np.float32)


def extract_pose_and_blendshapes(
    face_landmarks: Any,
    transform_matrix: Any | None = None,
    blendshapes: Any | None = None,
    frame_w: int = 640,
    frame_h: int = 480,
) -> dict[str, Any]:
    """Extracts head center, scale, 3x3 rotation (or Euler angles), and ARKit blendshape dict."""
    xs = [float(lm.x) * frame_w for lm in face_landmarks]
    ys = [float(lm.y) * frame_h for lm in face_landmarks]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    face_w = max(24.0, max(xs) - min(xs))
    face_h = max(24.0, max(ys) - min(ys))
    radius_px = 0.56 * max(face_w, face_h)

    yaw, pitch, roll = 0.0, 0.0, 0.0
    if transform_matrix is not None:
        try:
            mat = np.asarray(transform_matrix, dtype=np.float32).reshape(4, 4)
            r = mat[:3, :3]
            sy = math.hypot(float(r[0, 0]), float(r[1, 0]))
            pitch = math.atan2(-float(r[2, 0]), sy)
            yaw = math.atan2(float(r[0, 2]), float(r[2, 2]))
            roll = math.atan2(float(r[1, 0]), float(r[0, 0]))
        except Exception:
            pass
    else:
        # Geometric fallback yaw/pitch/roll from eye/nose landmarks
        eye_l = face_landmarks[33]
        eye_r = face_landmarks[263]
        nose = face_landmarks[1]
        roll = math.atan2((eye_r.y - eye_l.y) * frame_h, max(1.0, (eye_r.x - eye_l.x) * frame_w))
        eye_mid_x = 0.5 * (eye_l.x + eye_r.x)
        eye_mid_y = 0.5 * (eye_l.y + eye_r.y)
        yaw = float(np.clip((nose.x - eye_mid_x) * 4.2, -1.1, 1.1))
        pitch = float(np.clip((nose.y - eye_mid_y - 0.04) * 3.2, -0.8, 0.8))

    bs_map: dict[str, float] = {}
    if blendshapes:
        for cat in blendshapes:
            name = getattr(cat, "category_name", None)
            score = getattr(cat, "score", None)
            if name and score is not None:
                bs_map[str(name)] = float(score)

    return {
        "cx": float(cx),
        "cy": float(cy),
        "radiusPx": float(radius_px),
        "yaw": float(yaw),
        "pitch": float(pitch),
        "roll": float(roll),
        "blendshapes": bs_map,
    }


class AvatarHeadLayer:
    """Stateful real-time 3D stylized head overlay & floating chatbot renderer."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self._lock = threading.Lock()
        self.mode: str = "face_overlay"  # "face_overlay" | "floating_chatbot"
        self.background: str = "transparent"  # "transparent" | "pure_black"
        self.shader: str = "lit"  # "lit" | "hologram_cyan"
        self.layout: str = "single"  # "single" (future: "peppers_ghost_4way")
        self.mood: str = "neutral"  # "neutral" | "happy" | "surprised" | "focused"
        self.scale: float = 1.14  # +14% oversize to cleanly cover real face on turns
        self.smooth_factor: float = 0.38
        self.offset: tuple[float, float] = (0.0, 0.0)
        self._speak_until_s: float = 0.0

        self._mesh: HeadMeshAsset = build_procedural_stylized_head_mesh()
        self._smoothed_pose: dict[str, float] | None = None
        self._smoothed_bs: dict[str, float] = {}
        self._last_pose_telemetry: dict[str, Any] = {}

        if config:
            self.configure(config)

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if patch.get("modelPath"):
                loaded = load_glb_or_vrm_head_mesh(str(patch["modelPath"]))
                if loaded is not None:
                    self._mesh = loaded
            if patch.get("mode") in ("face_overlay", "floating_chatbot"):
                self.mode = str(patch["mode"])
            if patch.get("background") in ("transparent", "pure_black"):
                self.background = str(patch["background"])
            if patch.get("shader") in ("lit", "hologram_cyan"):
                self.shader = str(patch["shader"])
            if patch.get("layout") in ("single", "peppers_ghost_4way"):
                self.layout = str(patch["layout"])
            if patch.get("mood") in ("neutral", "happy", "surprised", "focused"):
                self.mood = str(patch["mood"])
            if patch.get("scale") is not None:
                self.scale = max(0.4, min(2.5, float(patch["scale"])))
            if patch.get("smoothFactor") is not None:
                self.smooth_factor = max(0.05, min(0.95, float(patch["smoothFactor"])))
            if isinstance(patch.get("offset"), (list, tuple)) and len(patch["offset"]) == 2:
                self.offset = (float(patch["offset"][0]), float(patch["offset"][1]))
            if patch.get("speakTrigger"):
                import time

                self._speak_until_s = time.monotonic() + float(patch.get("speakDurationSec", 2.0))
            return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "model": self._mesh.source_label,
            "mode": self.mode,
            "background": self.background,
            "shader": self.shader,
            "layout": self.layout,
            "mood": self.mood,
            "scale": self.scale,
            "smoothFactor": self.smooth_factor,
            "triangleCount": int(len(self._mesh.triangles)),
        }

    def render_on_frame(
        self,
        frame_bgr: np.ndarray,
        pose_data: dict[str, Any] | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        import cv2
        import time

        h, w = frame_bgr.shape[:2]
        with self._lock:
            mode = self.mode
            background = self.background
            shader = self.shader
            layout = self.layout
            mood = self.mood
            scale = self.scale
            alpha = self.smooth_factor
            off_x, off_y = self.offset
            mesh = self._mesh
            speak_active = time.monotonic() < self._speak_until_s

        canvas = np.zeros_like(frame_bgr) if background == "pure_black" else frame_bgr.copy()

        # Default resting pose when no face detected (still renders in floating_chatbot mode)
        raw_pose = pose_data or {
            "cx": w * 0.80 if mode == "floating_chatbot" else w * 0.5,
            "cy": h * 0.30 if mode == "floating_chatbot" else h * 0.5,
            "radiusPx": min(w, h) * 0.16,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "blendshapes": {},
        }
        if pose_data is None and mode == "face_overlay":
            return canvas, self._last_pose_telemetry

        # Exponential temporal smoothing to eliminate jitter
        if self._smoothed_pose is None:
            self._smoothed_pose = {k: float(raw_pose[k]) for k in ("cx", "cy", "radiusPx", "yaw", "pitch", "roll")}
        else:
            for k in ("cx", "cy", "radiusPx", "yaw", "pitch", "roll"):
                self._smoothed_pose[k] = (1.0 - alpha) * self._smoothed_pose[k] + alpha * float(raw_pose[k])

        bs_in = raw_pose.get("blendshapes") or {}
        for k, v in bs_in.items():
            prev_v = self._smoothed_bs.get(k, float(v))
            self._smoothed_bs[k] = (1.0 - alpha) * prev_v + alpha * float(v)

        # Apply optional LLM mood / speakTrigger expression overrides
        effective_bs = dict(self._smoothed_bs)
        if mood == "happy":
            effective_bs["mouthSmileLeft"] = max(effective_bs.get("mouthSmileLeft", 0.0), 0.75)
            effective_bs["mouthSmileRight"] = max(effective_bs.get("mouthSmileRight", 0.0), 0.75)
        elif mood == "surprised":
            effective_bs["browInnerUp"] = max(effective_bs.get("browInnerUp", 0.0), 0.85)
            effective_bs["jawOpen"] = max(effective_bs.get("jawOpen", 0.0), 0.55)
        if speak_active:
            osc = 0.35 + 0.35 * abs(math.sin(time.monotonic() * 11.0))
            effective_bs["jawOpen"] = max(effective_bs.get("jawOpen", 0.0), osc)

        # Apply morph-target deformations
        deformed = mesh.vertices.copy()
        for bs_name, delta in mesh.morph_deltas.items():
            weight = float(effective_bs.get(bs_name, 0.0))
            if weight > 0.02:
                deformed += delta * min(1.2, weight)

        # Rotate 3D head mesh
        rot = _rotation_matrix_from_euler(
            pitch=self._smoothed_pose["pitch"],
            yaw=-self._smoothed_pose["yaw"],
            roll=self._smoothed_pose["roll"],
        )
        v_rot = deformed @ rot.T

        # Position in viewport (face_overlay tracks face; floating_chatbot pins to corner/offset)
        if mode == "floating_chatbot":
            center_x = w * (0.80 + off_x)
            center_y = h * (0.28 + off_y)
            rad = min(w, h) * 0.17 * scale
        else:
            center_x = self._smoothed_pose["cx"] + off_x * w
            center_y = self._smoothed_pose["cy"] + off_y * h
            rad = self._smoothed_pose["radiusPx"] * scale

        # Perspective projection (camera at z = +4.2)
        z_cam = 4.2
        persp = z_cam / np.maximum(0.8, z_cam - v_rot[:, 2])
        proj_x = center_x + v_rot[:, 0] * rad * persp
        proj_y = center_y - v_rot[:, 1] * rad * persp

        # Vectorized face normals, backface culling, directional + rim lighting
        tris = mesh.triangles
        v0 = v_rot[tris[:, 0]]
        v1 = v_rot[tris[:, 1]]
        v2 = v_rot[tris[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        n_len = np.maximum(1e-6, np.linalg.norm(normals, axis=1, keepdims=True))
        normals = normals / n_len

        front_mask = normals[:, 2] > -0.05
        front_idx = np.nonzero(front_mask)[0]
        if front_idx.size > 0:
            z_depth = (v0[front_idx, 2] + v1[front_idx, 2] + v2[front_idx, 2]) / 3.0
            order = front_idx[np.argsort(z_depth)]  # Painter's algorithm back-to-front

            key_light = np.array([0.35, 0.45, 0.82], dtype=np.float32)
            key_light /= float(np.linalg.norm(key_light))
            rim_bgr = np.array([255.0, 210.0, 60.0], dtype=np.float32) if shader == "hologram_cyan" else np.array([245.0, 225.0, 140.0], dtype=np.float32)

            head_layer = canvas.copy() if shader == "hologram_cyan" else canvas
            for ti in order:
                n = normals[ti]
                ndotl = max(0.0, float(np.dot(n, key_light)))
                rim = max(0.0, 1.0 - max(0.0, float(n[2]))) ** 2.2
                if shader == "hologram_cyan":
                    col = np.array([220.0, 190.0, 35.0], dtype=np.float32) * (0.35 + 0.65 * ndotl) + rim_bgr * (0.65 * rim)
                else:
                    col = mesh.face_colors[ti] * (0.34 + 0.66 * ndotl) + rim_bgr * (0.35 * rim)
                bgr = tuple(int(max(0, min(255, c))) for c in col)
                pts = np.array(
                    [
                        [int(proj_x[tris[ti, 0]]), int(proj_y[tris[ti, 0]])],
                        [int(proj_x[tris[ti, 1]]), int(proj_y[tris[ti, 1]])],
                        [int(proj_x[tris[ti, 2]]), int(proj_y[tris[ti, 2]])],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(head_layer, pts, bgr, cv2.LINE_AA)

            if shader == "hologram_cyan":
                # Subtle scanlines & translucent hologram composite
                head_layer[::3, :] = (head_layer[::3, :].astype(np.float32) * 0.72).astype(np.uint8)
                cv2.addWeighted(head_layer, 0.78, canvas, 0.22, 0, canvas)

        telem = {
            "event": "avatar_pose",
            "mode": mode,
            "background": background,
            "shader": shader,
            "layout": layout,
            "yaw": round(self._smoothed_pose["yaw"], 3),
            "pitch": round(self._smoothed_pose["pitch"], 3),
            "roll": round(self._smoothed_pose["roll"], 3),
            "blendshapes": {
                k: round(float(effective_bs.get(k, 0.0)), 3)
                for k in ("jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmileLeft", "mouthSmileRight", "browInnerUp")
            },
        }
        self._last_pose_telemetry = telem
        return canvas, telem
