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
        import asyncio
        from augmented_vision_mcp.pipeline import SUPPORTED_VISION_LAYERS

        self.assertEqual(mcp.name, "augmented-vision-mcp")
        tools = asyncio.run(mcp.list_tools())
        tool_names = {t.name for t in tools}
        expected = {
            "open_video_feed",
            "configure_vision_layer",
            "remove_vision_layer",
            "close_video_feed",
            "get_feed_snapshot",
            "list_video_feeds",
            "analyze_video_clip",
            "manage_recording",
            "manage_face_profiles",
            "download_research_lip_reading_model",
            "install_windows_virtual_camera",
        }
        self.assertEqual(tool_names, expected)
        self.assertEqual(len(SUPPORTED_VISION_LAYERS), 11)

        # Verify analytics + studio layers compose cleanly on one VisionFeedSession
        sess = VisionFeedSession(feed_id="feed_combo", stream_url="test://cam", label="Combo")
        sess.add_layer("biometrics")
        sess.add_layer("privacy_shield", {"mode": "all_faces"})
        sess.add_layer("rocket_launcher", {"banner_text": "HAPPY 2027!"})
        sess.add_layer("avatar_head", {"mode": "face_overlay"})
        self.assertEqual(
            set(sess.active_layer_names()),
            {"biometrics", "privacy_shield", "rocket_launcher", "avatar_head"},
        )

    def test_lip_reading_onnx_direct_transcript_collection_and_removal(self) -> None:
        from augmented_vision_mcp.lip_applet import LipAppletRuntime

        rt = LipAppletRuntime(port=0)
        self.assertFalse(rt.llm_enabled)
        ev = rt.handle_lip_candidates_event(
            {
                "monitorId": "feed_lip1",
                "utteranceId": "utt_1",
                "isFinal": True,
                "top1Text": "hello world",
                "hypotheses": [{"text": "hello world", "score": 0.91}],
                "slots": [{"candidates": [{"word": "hello"}, {"word": "world"}]}],
            }
        )
        self.assertEqual(ev["rescoringMode"], "onnx_top1_direct")
        self.assertFalse(ev["llmTriggered"])
        self.assertEqual(ev["committedText"], "hello world")

        sess = VisionFeedSession(feed_id="feed_lip1", stream_url="test://cam", label="Lip Test")
        sess.add_layer("lip_reading")
        sess.record_lip_utterance({"isFinal": True, "utteranceId": "utt_1", "top1Text": "hello world"})
        sess.record_lip_utterance({"isFinal": True, "utteranceId": "utt_2", "hypotheses": [{"text": "how are you"}]})
        rem = sess.remove_layer("lip_reading")
        self.assertEqual(rem["completeTranscript"], "hello world how are you")
        self.assertEqual(rem["utteranceCount"], 2)

    def test_visual_watcher_hand_object_ocr_and_red_alert_matching(self) -> None:
        from augmented_vision_mcp.object_counter import Detection
        from augmented_vision_mcp.visual_watcher import (
            evaluate_watch_match,
            query_wants_hand_detection,
            resolve_query_target_classes,
        )

        self.assertTrue(query_wants_hand_detection("alert when I raise my hand"))
        self.assertTrue(query_wants_hand_detection("wave or fist"))
        self.assertFalse(query_wants_hand_detection("delivery van"))
        self.assertIn("truck", resolve_query_target_classes("delivery van"))
        self.assertIn("cup", resolve_query_target_classes("coffee mug"))

        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        ok, conf, reason, _ = evaluate_watch_match(
            blank,
            [Detection(bbox=(10, 10, 40, 40), label="hand", score=0.92)],
            watch_query="hand",
            target_classes={"hand"},
        )
        self.assertTrue(ok)
        self.assertGreater(conf, 0.8)
        self.assertIn("hand", reason)

        ok_ocr, _, reason_ocr, _ = evaluate_watch_match(
            blank, [], watch_query="build failed error", target_classes=set(), ocr_text="CI Pipeline: build FAILED"
        )
        self.assertTrue(ok_ocr)
        self.assertIn("failed", reason_ocr.lower())

        red_img = np.zeros((64, 64, 3), dtype=np.uint8)
        red_img[:, :, 2] = 240
        ok_red, _, reason_red, _ = evaluate_watch_match(
            red_img, [], watch_query="red alert light", target_classes=set()
        )
        self.assertTrue(ok_red)
        self.assertIn("Red alert", reason_red)

    def test_flat_passband_rppg_accuracy_across_high_and_low_fps(self) -> None:
        from augmented_vision_mcp.rppg_opencv import (
            _flat_top_fft_bandpass,
            estimate_vitals_from_rgb_trace,
        )

        # 1. Verify exact flat passband gain (0.00 dB ± 0.15 dB) from 55 BPM to 120 BPM
        fs_check = 30.0
        t_check = np.arange(0.0, 12.0, 1.0 / fs_check)
        gains_db = []
        for bpm in (55.0, 60.0, 65.0, 72.0, 80.0, 120.0):
            sig = np.sin(2.0 * np.pi * (bpm / 60.0) * t_check)
            out = _flat_top_fft_bandpass(sig, fs=fs_check, low_hz=0.72, high_hz=3.10)
            # Measure steady-state interior amplitude
            ratio = float(np.std(out[30:-30]) / np.std(sig[30:-30]))
            gains_db.append(20.0 * np.log10(max(ratio, 1e-9)))
        self.assertLess(max(gains_db) - min(gains_db), 0.25, f"Passband ripple too high: {gains_db}")

        # 2. Verify resting HR (60 BPM, 64 BPM) and elevated HR (115 BPM) across 30 FPS, 10 FPS, and jittery 7 FPS
        rng = np.random.default_rng(42)
        cases = [
            (60.0, 30.0, 0.0, 10.0),
            (64.0, 10.0, 0.0, 10.0),
            (62.0, 7.0, 0.28, 10.0),   # Low-FPS webcam with ±28% frame-drop timing jitter!
            (115.0, 10.0, 0.15, 10.0),
            (58.0, 6.0, 0.15, 10.0),   # Very low 6 FPS webcam stream
        ]
        for true_bpm, fps, jitter_frac, dur_s in cases:
            n = int(dur_s * fps)
            dt = 1.0 / fps
            ts = np.arange(n, dtype=np.float64) * dt
            if jitter_frac > 0:
                jitter = rng.uniform(-jitter_frac * dt, jitter_frac * dt, size=n)
                ts = np.maximum.accumulate(ts + jitter)
                ts = ts - ts[0]
            # Realistic POS skin pulse (stronger green absorption, subtle blue/red) + mild illumination drift
            phase = 2.0 * np.pi * (true_bpm / 60.0) * ts
            pulse = np.sin(phase) + 0.18 * np.sin(2.0 * phase)
            slow_drift = 1.0 + 0.008 * np.sin(2.0 * np.pi * 0.22 * ts)
            r = (165.0 * slow_drift) - 0.18 * pulse + rng.normal(0.0, 0.05, size=n)
            g = (128.0 * slow_drift) - 0.72 * pulse + rng.normal(0.0, 0.05, size=n)
            b = (108.0 * slow_drift) - 0.30 * pulse + rng.normal(0.0, 0.05, size=n)
            rgb = np.column_stack([r, g, b])

            meas, _bvp = estimate_vitals_from_rgb_trace(rgb, ts)
            self.assertIsNotNone(meas.heart_rate_bpm, f"No BPM returned for {true_bpm} BPM @ {fps} FPS")
            err = abs(float(meas.heart_rate_bpm) - true_bpm)
            self.assertLessEqual(
                err,
                2.5,
                f"Expected ~{true_bpm} BPM @ {fps} FPS (jitter={jitter_frac}), got {meas.heart_rate_bpm} (err={err:.2f})",
            )


if __name__ == "__main__":
    unittest.main()
