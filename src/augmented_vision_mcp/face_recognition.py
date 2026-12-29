"""Opt-in Hybrid Facial Recognition & Personal Baseline Profile Store (OpenCV SFace).

Privacy & GDPR Art. 9 defaults:
- Strictly opt-in (`ENABLE_FACE_RECOGNITION=false` by default).
- Stores ONLY 128-D normalized mathematical face embeddings (never raw images)
  plus calibrated wellness baselines (resting BPM, neutral EAR, upright posture
  ratios, calm voice F0) in namespace-scoped local JSON stores.
- Reuses the 5 facial landmarks already extracted by MediaPipe FaceLandmarker
  for `cv2.FaceRecognizerSF.alignCrop` (zero extra face-detector download).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
from typing import Any, Callable
from urllib import request as urllib_request

import numpy as np

logger = logging.getLogger("augmented_vision_mcp.face_recognition")

SFACE_MODEL_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
# Official OpenCV Zoo SFace cosine similarity threshold
DEFAULT_SFACE_COSINE_THRESHOLD = 0.363


def is_face_recognition_enabled() -> bool:
    """Returns True only when ENABLE_FACE_RECOGNITION is explicitly opted in."""
    raw = os.environ.get("ENABLE_FACE_RECOGNITION", "false").strip().lower()
    return raw in ("1", "true", "yes", "on")


def sanitize_profile_namespace(namespace: str | None) -> str:
    cleaned = (namespace or "default").strip()
    if not cleaned:
        return "default"
    safe = re.sub(r"[^a-zA-Z0-9._-]", "_", cleaned)[:64]
    return safe or "default"


def resolve_profile_store_dir() -> Path:
    configured = os.environ.get("VISION_PROFILE_STORE_DIR", "").strip()
    if configured:
        return Path(configured)
    cache_dir = os.environ.get("YPIPE_MEDIAPIPE_CACHE_DIR", "").strip()
    if cache_dir:
        return Path(cache_dir) / "face_profiles"
    return Path(tempfile.gettempdir()) / "ypipe_vision_profiles"


def _ensure_sface_model() -> Path | None:
    explicit = os.environ.get("VISION_SFACE_MODEL_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        if p.exists() and p.stat().st_size > 100_000:
            return p
        logger.warning("VISION_SFACE_MODEL_PATH=%s not found or invalid.", explicit)
        return None

    cache_candidates = [
        Path(os.environ["YPIPE_MEDIAPIPE_CACHE_DIR"])
        if os.environ.get("YPIPE_MEDIAPIPE_CACHE_DIR", "").strip()
        else None,
        Path(tempfile.gettempdir()) / "ypipe_mediapipe_models",
    ]
    for base in cache_candidates:
        if base is None:
            continue
        try:
            base.mkdir(parents=True, exist_ok=True)
            target = base / SFACE_MODEL_FILENAME
            if target.exists() and target.stat().st_size > 1_000_000:
                return target
            tmp = target.with_suffix(".onnx.tmp")
            logger.info("Downloading OpenCV Zoo SFace model to %s ...", target)
            req = urllib_request.Request(
                SFACE_MODEL_URL,
                headers={"User-Agent": "realtime-vision-mcp/0.1"},
            )
            with urllib_request.urlopen(req, timeout=45.0) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            if tmp.exists() and tmp.stat().st_size > 1_000_000:
                tmp.replace(target)
                return target
        except Exception as exc:
            logger.warning("Could not fetch SFace model into %s (offline?): %s", base, exc)
    return None


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr
    return arr / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    va = _l2_normalize(a)
    vb = _l2_normalize(b)
    if va.shape != vb.shape or va.size == 0:
        return 0.0
    return float(np.dot(va, vb))


class OpenCvSFaceEmbedder:
    """Computes 128-D face embeddings via OpenCV's built-in `cv2.FaceRecognizerSF`."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._model_path = model_path
        self._recognizer: Any | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_loaded(self) -> Any | None:
        if self._recognizer is not None:
            return self._recognizer
        with self._lock:
            if self._recognizer is not None:
                return self._recognizer
            try:
                import cv2

                if not hasattr(cv2, "FaceRecognizerSF"):
                    self._load_error = "Installed OpenCV build does not expose cv2.FaceRecognizerSF."
                    return None
                path = self._model_path or _ensure_sface_model()
                if path is None or not path.exists():
                    self._load_error = (
                        "SFace ONNX model unavailable (set VISION_SFACE_MODEL_PATH for offline use)."
                    )
                    return None
                self._recognizer = cv2.FaceRecognizerSF.create(str(path), "")
                self._load_error = None
                return self._recognizer
            except Exception as exc:
                self._load_error = f"Failed to initialize SFace recognizer: {exc}"
                logger.warning("%s", self._load_error)
                return None

    def compute_embedding(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        landmarks_5: list[tuple[float, float]] | None = None,
    ) -> np.ndarray | None:
        """Aligns face using 5 MediaPipe landmarks and returns L2-normalized 128-D embedding."""
        recognizer = self._ensure_loaded()
        if recognizer is None or frame_bgr is None or frame_bgr.size == 0:
            return None

        import cv2

        h_img, w_img = frame_bgr.shape[:2]
        fx, fy, fw, fh = bbox
        fx = max(0.0, min(float(w_img - 2), float(fx)))
        fy = max(0.0, min(float(h_img - 2), float(fy)))
        fw = max(8.0, min(float(w_img) - fx, float(fw)))
        fh = max(8.0, min(float(h_img) - fy, float(fh)))

        try:
            if landmarks_5 is not None and len(landmarks_5) == 5:
                # OpenCV FaceRecognizerSF expects 15 floats:
                # [x, y, w, h, re_x, re_y, le_x, le_y, nt_x, nt_y, rm_x, rm_y, lm_x, lm_y, score]
                face_row = np.array(
                    [
                        fx,
                        fy,
                        fw,
                        fh,
                        float(landmarks_5[0][0]),
                        float(landmarks_5[0][1]),
                        float(landmarks_5[1][0]),
                        float(landmarks_5[1][1]),
                        float(landmarks_5[2][0]),
                        float(landmarks_5[2][1]),
                        float(landmarks_5[3][0]),
                        float(landmarks_5[3][1]),
                        float(landmarks_5[4][0]),
                        float(landmarks_5[4][1]),
                        1.0,
                    ],
                    dtype=np.float32,
                )
                aligned = recognizer.alignCrop(frame_bgr, face_row)
            else:
                crop = frame_bgr[int(fy) : int(fy + fh), int(fx) : int(fx + fw)]
                if crop.size == 0:
                    return None
                aligned = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)

            feat = recognizer.feature(aligned)
            if feat is None or feat.size == 0:
                return None
            return _l2_normalize(feat)
        except Exception as exc:
            logger.debug("SFace embedding extraction failed: %s", exc)
            return None


@dataclass
class FaceProfileRecord:
    profile_id: str
    name: str
    namespace: str
    embedding: list[float]
    baselines: dict[str, float] = field(default_factory=dict)
    enrolled_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    session_count: int = 1

    def to_summary_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "profileId": self.profile_id,
            "name": self.name,
            "namespace": self.namespace,
            "baselines": dict(self.baselines),
            "enrolledAt": self.enrolled_at,
            "updatedAt": self.updated_at,
            "sessionCount": self.session_count,
            "embeddingDim": len(self.embedding),
        }
        if include_embedding:
            out["embedding"] = list(self.embedding)
        return out


@dataclass
class FaceMatchResult:
    profile: FaceProfileRecord
    confidence: float


class FaceProfileStore:
    """Namespace-scoped local JSON store for opt-in 128-D embeddings & personal baselines."""

    def __init__(
        self,
        store_dir: Path | None = None,
        embedder: Callable[..., np.ndarray | None] | OpenCvSFaceEmbedder | None = None,
    ) -> None:
        self._store_dir = store_dir or resolve_profile_store_dir()
        self._embedder = embedder or OpenCvSFaceEmbedder()
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, FaceProfileRecord]] = {}

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    @property
    def load_error(self) -> str | None:
        if isinstance(self._embedder, OpenCvSFaceEmbedder):
            return self._embedder.load_error
        return None

    def compute_embedding(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        landmarks_5: list[tuple[float, float]] | None = None,
    ) -> np.ndarray | None:
        if isinstance(self._embedder, OpenCvSFaceEmbedder):
            return self._embedder.compute_embedding(frame_bgr, bbox, landmarks_5)
        return self._embedder(frame_bgr, bbox, landmarks_5)

    def _namespace_file(self, namespace: str) -> Path:
        safe_ns = sanitize_profile_namespace(namespace)
        return self._store_dir / f"{safe_ns}.json"

    def _load_namespace_unlocked(self, namespace: str) -> dict[str, FaceProfileRecord]:
        safe_ns = sanitize_profile_namespace(namespace)
        if safe_ns in self._cache:
            return self._cache[safe_ns]
        path = self._namespace_file(safe_ns)
        records: dict[str, FaceProfileRecord] = {}
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                for item in raw.get("profiles", []):
                    pid = str(item.get("profileId") or "").strip()
                    name = str(item.get("name") or "").strip()
                    emb = item.get("embedding")
                    if not pid or not name or not isinstance(emb, list) or not emb:
                        continue
                    baselines_raw = item.get("baselines") or {}
                    clean_baselines = {
                        str(k): float(v)
                        for k, v in baselines_raw.items()
                        if isinstance(v, (int, float))
                    }
                    records[pid] = FaceProfileRecord(
                        profile_id=pid,
                        name=name,
                        namespace=safe_ns,
                        embedding=[float(x) for x in emb],
                        baselines=clean_baselines,
                        enrolled_at=str(item.get("enrolledAt") or datetime.now(timezone.utc).isoformat()),
                        updated_at=str(item.get("updatedAt") or datetime.now(timezone.utc).isoformat()),
                        session_count=int(item.get("sessionCount") or 1),
                    )
            except Exception as exc:
                logger.warning("Failed reading face profile store %s: %s", path, exc)
        self._cache[safe_ns] = records
        return records

    def _save_namespace_unlocked(self, namespace: str) -> None:
        safe_ns = sanitize_profile_namespace(namespace)
        records = self._cache.get(safe_ns, {})
        self._store_dir.mkdir(parents=True, exist_ok=True)
        path = self._namespace_file(safe_ns)
        payload = {
            "schemaVersion": 1,
            "namespace": safe_ns,
            "notice": "Opt-in mathematical face embeddings & wellness baselines only. Zero raw images stored.",
            "profiles": [rec.to_summary_dict(include_embedding=True) for rec in records.values()],
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)

    def enroll(
        self,
        name: str,
        embedding: np.ndarray,
        baselines: dict[str, float] | None = None,
        namespace: str = "default",
    ) -> FaceProfileRecord:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Profile name cannot be empty.")
        norm_emb = _l2_normalize(embedding)
        if norm_emb.size == 0:
            raise ValueError("Face embedding cannot be empty.")

        safe_ns = sanitize_profile_namespace(namespace)
        now_iso = datetime.now(timezone.utc).isoformat()
        clean_baselines = {
            str(k): round(float(v), 4)
            for k, v in (baselines or {}).items()
            if v is not None and isinstance(v, (int, float)) and np.isfinite(float(v))
        }

        with self._lock:
            records = self._load_namespace_unlocked(safe_ns)
            existing = next(
                (r for r in records.values() if r.name.lower() == cleaned_name.lower()),
                None,
            )
            if existing is not None:
                # Blend normalized embedding gently for robustness across angles/lighting
                blended = _l2_normalize(0.65 * np.asarray(existing.embedding, dtype=np.float32) + 0.35 * norm_emb)
                existing.name = cleaned_name
                existing.embedding = [round(float(x), 6) for x in blended.tolist()]
                existing.baselines.update(clean_baselines)
                existing.updated_at = now_iso
                existing.session_count += 1
                record = existing
            else:
                pid = f"prof_{secrets.token_hex(8)}"
                record = FaceProfileRecord(
                    profile_id=pid,
                    name=cleaned_name,
                    namespace=safe_ns,
                    embedding=[round(float(x), 6) for x in norm_emb.tolist()],
                    baselines=clean_baselines,
                    enrolled_at=now_iso,
                    updated_at=now_iso,
                    session_count=1,
                )
                records[pid] = record
            self._save_namespace_unlocked(safe_ns)
            return record

    def match(
        self,
        embedding: np.ndarray,
        namespace: str = "default",
        threshold: float = DEFAULT_SFACE_COSINE_THRESHOLD,
    ) -> FaceMatchResult | None:
        norm_emb = _l2_normalize(embedding)
        if norm_emb.size == 0:
            return None
        safe_ns = sanitize_profile_namespace(namespace)
        with self._lock:
            records = self._load_namespace_unlocked(safe_ns)
            best_rec: FaceProfileRecord | None = None
            best_sim = -1.0
            for rec in records.values():
                sim = cosine_similarity(norm_emb, np.asarray(rec.embedding, dtype=np.float32))
                if sim > best_sim:
                    best_sim = sim
                    best_rec = rec
            if best_rec is not None and best_sim >= float(threshold):
                return FaceMatchResult(profile=best_rec, confidence=round(best_sim, 4))
            return None

    def list_profiles(
        self,
        namespace: str = "default",
        include_embeddings: bool = False,
    ) -> list[dict[str, Any]]:
        safe_ns = sanitize_profile_namespace(namespace)
        with self._lock:
            records = self._load_namespace_unlocked(safe_ns)
            return [rec.to_summary_dict(include_embedding=include_embeddings) for rec in records.values()]

    def forget(self, name_or_id: str, namespace: str = "default") -> dict[str, Any]:
        query = (name_or_id or "").strip().lower()
        if not query:
            return {"deleted": False, "reason": "empty_identifier"}
        safe_ns = sanitize_profile_namespace(namespace)
        with self._lock:
            records = self._load_namespace_unlocked(safe_ns)
            target_pid: str | None = None
            for pid, rec in records.items():
                if pid.lower() == query or rec.name.lower() == query:
                    target_pid = pid
                    break
            if target_pid is None:
                return {"deleted": False, "namespace": safe_ns, "requested": name_or_id}
            removed = records.pop(target_pid)
            self._save_namespace_unlocked(safe_ns)
            return {
                "deleted": True,
                "namespace": safe_ns,
                "profileId": removed.profile_id,
                "name": removed.name,
            }


_global_profile_store: FaceProfileStore | None = None
_global_profile_store_lock = threading.Lock()


def get_face_profile_store() -> FaceProfileStore:
    global _global_profile_store
    with _global_profile_store_lock:
        if _global_profile_store is None:
            _global_profile_store = FaceProfileStore()
        return _global_profile_store
