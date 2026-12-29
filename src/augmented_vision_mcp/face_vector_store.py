"""On-Premise SQLite Vector Database for Opt-In Facial Recognition & Cross-Camera Re-ID (AGPL-3.0-only).

Stores normalized 128-D (SFace) or geometric face embeddings per tenant `profile_namespace`
with sub-millisecond vectorized NumPy cosine similarity search, cross-camera CCTV sighting
history (`record_sighting` / `query_sightings`), and 1-click GDPR deletion (`forget_profile`).

Zero external database server required; strictly local and opt-in.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any
import uuid

import numpy as np

DEFAULT_VECTOR_DB_PATH = Path.home() / ".cache" / "augmented-vision-mcp" / "face_vectors.sqlite3"


def _normalize_vec(vec: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr
    return (arr / norm).astype(np.float32)


class FaceVectorStore:
    """Thread-safe local SQLite + NumPy vectorized face embedding & cross-camera sighting store."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        env_path = os.environ.get("AUGMENTED_VISION_FACE_VECTOR_DB", "").strip()
        resolved = Path(db_path) if db_path is not None else (Path(env_path) if env_path else DEFAULT_VECTOR_DB_PATH)
        self.db_path = resolved.expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS face_profiles (
                    profile_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    name TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    baseline_json TEXT NOT NULL DEFAULT '{}',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_face_profiles_ns ON face_profiles(namespace);

                CREATE TABLE IF NOT EXISTS camera_sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    profile_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    feed_id TEXT NOT NULL,
                    feed_label TEXT NOT NULL DEFAULT '',
                    similarity REAL NOT NULL,
                    seen_at TEXT NOT NULL,
                    seen_epoch REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sightings_ns_time ON camera_sightings(namespace, seen_epoch DESC);
                """
            )

    def enroll(
        self,
        *,
        namespace: str,
        name: str,
        embedding: np.ndarray | list[float],
        baseline: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        profile_id: str | None = None,
    ) -> dict[str, Any]:
        ns = (namespace or "default").strip() or "default"
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("name is required for face enrollment.")
        norm_vec = _normalize_vec(embedding)
        if norm_vec.size == 0:
            raise ValueError("embedding must be non-empty.")

        pid = (profile_id or "").strip() or f"prof_{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT profile_id, created_at FROM face_profiles WHERE namespace = ? AND lower(name) = lower(?)",
                (ns, clean_name),
            ).fetchone()
            if existing is not None and not profile_id:
                pid = str(existing["profile_id"])
                created_at = str(existing["created_at"])
            else:
                created_at = now_iso

            conn.execute(
                """
                INSERT OR REPLACE INTO face_profiles
                (profile_id, namespace, name, embedding_dim, embedding_blob, baseline_json, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    ns,
                    clean_name,
                    int(norm_vec.size),
                    norm_vec.tobytes(),
                    json.dumps(baseline or {}),
                    json.dumps(metadata or {}),
                    created_at,
                    now_iso,
                ),
            )
            conn.commit()
        return {
            "profileId": pid,
            "namespace": ns,
            "name": clean_name,
            "embeddingDim": int(norm_vec.size),
            "baseline": baseline or {},
            "metadata": metadata or {},
            "updatedAt": now_iso,
        }

    def match(
        self,
        *,
        namespace: str,
        embedding: np.ndarray | list[float],
        min_similarity: float = 0.62,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        ns = (namespace or "default").strip() or "default"
        query = _normalize_vec(embedding)
        if query.size == 0:
            return []

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT profile_id, name, embedding_dim, embedding_blob, baseline_json, metadata_json "
                "FROM face_profiles WHERE namespace = ? AND embedding_dim = ?",
                (ns, int(query.size)),
            ).fetchall()

        if not rows:
            return []

        mat = np.vstack([np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in rows])
        sims = mat @ query
        order = np.argsort(-sims)[: max(1, int(top_k))]
        hits: list[dict[str, Any]] = []
        for idx in order:
            sim = float(sims[int(idx)])
            if sim < min_similarity:
                continue
            r = rows[int(idx)]
            hits.append(
                {
                    "profileId": str(r["profile_id"]),
                    "name": str(r["name"]),
                    "similarity": round(sim, 4),
                    "baseline": json.loads(r["baseline_json"] or "{}"),
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                }
            )
        return hits

    def list_profiles(self, namespace: str) -> list[dict[str, Any]]:
        ns = (namespace or "default").strip() or "default"
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT profile_id, name, embedding_dim, baseline_json, metadata_json, created_at, updated_at "
                "FROM face_profiles WHERE namespace = ? ORDER BY updated_at DESC",
                (ns,),
            ).fetchall()
        return [
            {
                "profileId": str(r["profile_id"]),
                "name": str(r["name"]),
                "embeddingDim": int(r["embedding_dim"]),
                "baseline": json.loads(r["baseline_json"] or "{}"),
                "metadata": json.loads(r["metadata_json"] or "{}"),
                "createdAt": str(r["created_at"]),
                "updatedAt": str(r["updated_at"]),
            }
            for r in rows
        ]

    def forget_profile(
        self,
        *,
        namespace: str,
        profile_id: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        ns = (namespace or "default").strip() or "default"
        with self._lock, self._connect() as conn:
            if profile_id and profile_id.strip():
                pid = profile_id.strip()
                cur = conn.execute(
                    "DELETE FROM face_profiles WHERE namespace = ? AND profile_id = ?",
                    (ns, pid),
                )
                conn.execute(
                    "DELETE FROM camera_sightings WHERE namespace = ? AND profile_id = ?",
                    (ns, pid),
                )
            elif name and name.strip():
                nm = name.strip()
                cur = conn.execute(
                    "DELETE FROM face_profiles WHERE namespace = ? AND lower(name) = lower(?)",
                    (ns, nm),
                )
                conn.execute(
                    "DELETE FROM camera_sightings WHERE namespace = ? AND lower(name) = lower(?)",
                    (ns, nm),
                )
            else:
                return {"deleted": 0, "error": "Provide profile_id or name."}
            conn.commit()
            return {"deleted": int(cur.rowcount)}

    def record_sighting(
        self,
        *,
        namespace: str,
        profile_id: str,
        name: str,
        feed_id: str,
        feed_label: str = "",
        similarity: float = 0.0,
    ) -> dict[str, Any]:
        ns = (namespace or "default").strip() or "default"
        now_iso = datetime.now(timezone.utc).isoformat()
        now_ep = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO camera_sightings
                (namespace, profile_id, name, feed_id, feed_label, similarity, seen_at, seen_epoch)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ns, profile_id, name, feed_id, feed_label, float(similarity), now_iso, now_ep),
            )
            conn.commit()
        return {
            "profileId": profile_id,
            "name": name,
            "feedId": feed_id,
            "feedLabel": feed_label,
            "similarity": round(float(similarity), 4),
            "seenAt": now_iso,
        }

    def query_sightings(
        self,
        *,
        namespace: str,
        name: str | None = None,
        feed_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        ns = (namespace or "default").strip() or "default"
        clauses = ["namespace = ?"]
        params: list[Any] = [ns]
        if name and name.strip():
            clauses.append("lower(name) = lower(?)")
            params.append(name.strip())
        if feed_id and feed_id.strip():
            clauses.append("feed_id = ?")
            params.append(feed_id.strip())
        params.append(max(1, min(500, int(limit))))
        sql = (
            "SELECT profile_id, name, feed_id, feed_label, similarity, seen_at "
            f"FROM camera_sightings WHERE {' AND '.join(clauses)} "
            "ORDER BY seen_epoch DESC LIMIT ?"
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "profileId": str(r["profile_id"]),
                "name": str(r["name"]),
                "feedId": str(r["feed_id"]),
                "feedLabel": str(r["feed_label"]),
                "similarity": round(float(r["similarity"]), 4),
                "seenAt": str(r["seen_at"]),
            }
            for r in rows
        ]
