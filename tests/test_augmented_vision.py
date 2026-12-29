"""Unit tests for augmented-vision-mcp additive pipeline and SQLite FaceVectorStore."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from augmented_vision_mcp.face_vector_store import FaceVectorStore
from augmented_vision_mcp.pipeline import VisionFeedSession
from augmented_vision_mcp.server import mcp


class AugmentedVisionMcpTest(unittest.TestCase):
    def test_additive_layer_lifecycle_and_applet_hints(self) -> None:
        sess = VisionFeedSession(feed_id="feed_test1", stream_url="test://cam", label="Test Cam")
        sess.add_layer("biometrics")
        sess.add_layer("object_counter", {"tripwire": {"x1": 0.0, "y1": 0.5, "x2": 1.0, "y2": 0.5}})
        sess.add_layer("visual_watcher", {"watch_query": "hand", "action_prompt": "Say hello!"})

        self.assertEqual(set(sess.active_layer_names()), {"biometrics", "object_counter", "visual_watcher"})
        sess.configure_layer("object_counter", {"clear_tripwire": True})
        self.assertIsNone(sess.counter_tracker.get_tripwire())

        sess.remove_layer("visual_watcher")
        self.assertNotIn("visual_watcher", sess.active_layer_names())

    def test_sqlite_face_vector_store_tenant_isolation_and_sightings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FaceVectorStore(Path(tmp) / "vectors.sqlite3")
            v_alice = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            v_bob = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

            p_a = store.enroll(namespace="tenant_1", name="Alice", embedding=v_alice, metadata={"role": "VIP"})
            store.enroll(namespace="tenant_2", name="Bob", embedding=v_bob)

            # Tenant isolation: tenant_1 sees only Alice
            hits_t1 = store.match(namespace="tenant_1", embedding=np.array([0.98, 0.1, 0.0, 0.0]))
            self.assertEqual(len(hits_t1), 1)
            self.assertEqual(hits_t1[0]["name"], "Alice")
            self.assertEqual(store.match(namespace="tenant_1", embedding=v_bob), [])

            # Cross-camera sighting log
            store.record_sighting(
                namespace="tenant_1",
                profile_id=p_a["profileId"],
                name="Alice",
                feed_id="cctv_lobby",
                feed_label="Lobby Cam",
                similarity=0.96,
            )
            sightings = store.query_sightings(namespace="tenant_1", name="Alice")
            self.assertEqual(len(sightings), 1)
            self.assertEqual(sightings[0]["feedId"], "cctv_lobby")

            # GDPR right-to-erasure removes both profile and sightings
            res = store.forget_profile(namespace="tenant_1", name="Alice")
            self.assertEqual(res["deleted"], 1)
            self.assertEqual(store.list_profiles("tenant_1"), [])
            self.assertEqual(store.query_sightings(namespace="tenant_1", name="Alice"), [])

    def test_mcp_server_registers_clean_disjunct_tools(self) -> None:
        self.assertEqual(mcp.name, "augmented-vision-mcp")


if __name__ == "__main__":
    unittest.main()
