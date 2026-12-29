"""Unit tests for realtime-vision-studio-mcp: 3D Avatar Head, Face Puppet, Air-Drawing,
Privacy Auto-Shield, Mandatory Watermark, MP4 Recorder, and Bundled MIT UnityCaptureFilter64.dll."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from augmented_vision_mcp.avatar_head import (
    AvatarHeadLayer,
    build_procedural_stylized_head_mesh,
    load_glb_or_vrm_head_mesh,
)
from augmented_vision_mcp.face_puppet import FacePuppetEngine
from augmented_vision_mcp.pipeline import VisionFeedSession
from augmented_vision_mcp.studio_layers import (
    AirDrawingLayer,
    Mp4StreamRecorder,
    PrivacyShieldLayer,
    RocketLauncherLayer,
    StyleFilterLayer,
    apply_mandatory_ai_watermark,
)
from augmented_vision_mcp.virtual_camera import (
    UNITY_CAPTURE_HEADER_STRUCT,
    get_bundled_unity_capture_dll_path,
    pack_unity_capture_header,
)


def _write_minimal_test_glb(path: Path) -> None:
    """Writes a minimal valid binary glTF 2.0 (.glb) single-triangle head mesh for loader verification."""
    verts = np.array([[0.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint16)
    bin_body = verts.tobytes() + indices.tobytes()
    while len(bin_body) % 4 != 0:
        bin_body += b"\x00"

    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_body)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(verts.tobytes())},
            {"buffer": 0, "byteOffset": len(verts.tobytes()), "byteLength": len(indices.tobytes())},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_body)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    c1 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    c2 = struct.pack("<II", len(bin_body), 0x004E4942) + bin_body
    path.write_bytes(header + c1 + c2)


class StudioMcpSuiteTest(unittest.TestCase):
    def test_avatar_head_procedural_glb_modes_backgrounds_and_hologram_hooks(self) -> None:
        mesh = build_procedural_stylized_head_mesh()
        self.assertGreater(len(mesh.triangles), 200)
        self.assertIn("jawOpen", mesh.morph_deltas)

        layer = AvatarHeadLayer({"mode": "face_overlay", "background": "transparent", "scale": 1.15})
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        pose = {
            "cx": 160.0,
            "cy": 120.0,
            "radiusPx": 55.0,
            "yaw": 0.25,
            "pitch": -0.1,
            "roll": 0.05,
            "blendshapes": {"jawOpen": 0.7, "mouthSmileLeft": 0.5, "eyeBlinkLeft": 0.8},
        }
        out_overlay, telem = layer.render_on_frame(frame, pose)
        self.assertEqual(out_overlay.shape, frame.shape)
        self.assertGreater(float(np.abs(out_overlay.astype(float) - frame.astype(float)).mean()), 1.0)
        self.assertEqual(telem["mode"], "face_overlay")
        self.assertEqual(telem["layout"], "single")

        # Switch to floating_chatbot + pure_black + hologram_cyan (Pepper's Ghost readiness hook)
        layer.configure({"mode": "floating_chatbot", "background": "pure_black", "shader": "hologram_cyan", "mood": "happy"})
        out_holo, telem_holo = layer.render_on_frame(frame, None)
        self.assertEqual(telem_holo["background"], "pure_black")
        self.assertEqual(telem_holo["shader"], "hologram_cyan")
        # Top-left corner outside floating head must be pure #000000 black
        self.assertEqual(tuple(int(x) for x in out_holo[2, 2]), (0, 0, 0))

        # Verify custom .GLB binary glTF parser
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = Path(tmp) / "head.glb"
            _write_minimal_test_glb(glb_path)
            loaded = load_glb_or_vrm_head_mesh(str(glb_path))
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded.triangles), 1)

    def test_studio_layers_watermark_privacy_air_drawing_and_unity_capture_dll(self) -> None:
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        wm = apply_mandatory_ai_watermark(frame)
        self.assertGreater(float(np.abs(wm.astype(float) - frame.astype(float)).sum()), 100.0)

        # Style filters
        for style in ("comic", "sketch", "cyberpunk"):
            styled = StyleFilterLayer(style=style).apply_to_frame(frame)
            self.assertEqual(styled.shape, frame.shape)

        # Air drawing & privacy shield smoke
        air = AirDrawingLayer()
        self.assertEqual(air.update_and_render(frame, []).shape, frame.shape)
        priv = PrivacyShieldLayer(mode="all_faces")
        self.assertEqual(priv.apply_to_frame(frame, []).shape, frame.shape)

        # FacePuppet engine smoke
        fp = FacePuppetEngine(region="upper_face_glasses_free")
        self.assertEqual(fp.region, "upper_face_glasses_free")

        # Studio session additive layer lifecycle
        sess = VisionFeedSession(feed_id="studio_t1", stream_url="test://cam", label="Studio Test")
        sess.add_layer("avatar_head", {"mode": "floating_chatbot", "background": "pure_black"})
        sess.add_layer("air_drawing")
        self.assertEqual(set(sess.active_layer_names()), {"avatar_head", "air_drawing"})
        sess.remove_layer("air_drawing")
        self.assertEqual(sess.active_layer_names(), ["avatar_head"])

        # Bundled MIT UnityCaptureFilter64.dll + 32-byte SharedMemHeader
        dll = get_bundled_unity_capture_dll_path()
        self.assertIsNotNone(dll)
        assert dll is not None
        self.assertEqual(dll.read_bytes()[:2], b"MZ")
        self.assertEqual(len(pack_unity_capture_header(1024 * 1024, 640, 480)), 32)

        # MP4 recorder with synchronized PCM -> AAC audio mux smoke test
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "test_out_av.mp4"
            rec = Mp4StreamRecorder(mp4, width=320, height=240, fps=10)
            if rec.start():
                # Feed 0.5s of 440Hz sine wave at 16kHz Int16 mono + 5 video frames
                t = np.arange(8000, dtype=np.float32) / 16000.0
                pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype("<i2").tobytes()
                rec.write_audio_pcm(pcm)
                for _ in range(5):
                    rec.write(wm)
                res = rec.stop()
                self.assertTrue(res["exists"])
                self.assertGreater(res["bytes"], 100)
                self.assertTrue(res["audioIncluded"])

    def test_fist_to_open_hand_rocket_launcher_and_neon_air_drawing_gestures(self) -> None:
        from types import SimpleNamespace
        import time

        def make_hand(pose: str) -> list[SimpleNamespace]:
            # 21 MediaPipe landmarks in normalized [0..1] coordinates
            pts = [SimpleNamespace(x=0.5, y=0.75) for _ in range(21)]
            pts[0] = SimpleNamespace(x=0.5, y=0.82)  # wrist
            for mcp_i, mx in ((5, 0.44), (9, 0.50), (13, 0.55), (17, 0.60)):
                pts[mcp_i] = SimpleNamespace(x=mx, y=0.66)
            if pose == "fist":
                for tip_i, pip_i, mx in ((8, 6, 0.44), (12, 10, 0.50), (16, 14, 0.55), (20, 18, 0.60)):
                    pts[pip_i] = SimpleNamespace(x=mx, y=0.60)
                    pts[tip_i] = SimpleNamespace(x=mx, y=0.67)  # curled back toward wrist
            elif pose == "open":
                for tip_i, pip_i, mx in ((8, 6, 0.40), (12, 10, 0.49), (16, 14, 0.56), (20, 18, 0.64)):
                    pts[pip_i] = SimpleNamespace(x=mx, y=0.55)
                    pts[tip_i] = SimpleNamespace(x=mx, y=0.38)  # extended far from wrist
            elif pose == "index_only":
                pts[6] = SimpleNamespace(x=0.44, y=0.56)
                pts[8] = SimpleNamespace(x=0.44, y=0.38)
                for tip_i, pip_i, mx in ((12, 10, 0.50), (16, 14, 0.55), (20, 18, 0.60)):
                    pts[pip_i] = SimpleNamespace(x=mx, y=0.60)
                    pts[tip_i] = SimpleNamespace(x=mx, y=0.68)
            return pts

        # Multi-person rocket launch: Person A (left) and Person B (right) charge fists & burst open!
        def make_hand_at(pose: str, offset_x: float) -> list[SimpleNamespace]:
            pts = make_hand(pose)
            return [SimpleNamespace(x=max(0.05, min(0.95, p.x + offset_x)), y=p.y) for p in pts]

        frame = np.full((360, 480, 3), 30, dtype=np.uint8)
        launcher = RocketLauncherLayer()

        # Frame 1-2: both people hold fists (even if MediaPipe swaps list order on frame 2!)
        launcher.update_and_render(frame, [make_hand_at("fist", -0.22), make_hand_at("fist", 0.22)])
        time.sleep(0.08)
        charged = launcher.update_and_render(frame, [make_hand_at("fist", 0.22), make_hand_at("fist", -0.22)])
        self.assertEqual(launcher.launches_count, 0)
        self.assertGreater(float(np.abs(charged.astype(float) - frame.astype(float)).mean()), 0.5)

        # Pop BOTH hands open (swapped order again) -> launches 2 rockets simultaneously!
        launched = launcher.update_and_render(frame, [make_hand_at("open", -0.22), make_hand_at("open", 0.22)])
        self.assertEqual(launcher.launches_count, 2)
        self.assertEqual(len(launcher._rockets), 2)
        self.assertGreater(float(np.abs(launched.astype(float) - frame.astype(float)).mean()), 1.0)

        # Step forward until rockets reach top edge & burst into HAPPY 2027 + confetti!
        burst_frame = launched
        for _ in range(35):
            time.sleep(0.03)
            burst_frame = launcher.update_and_render(frame, [])
            if launcher.bursts_count >= 1:
                break
        self.assertGreaterEqual(launcher.bursts_count, 1)
        self.assertGreaterEqual(len(launcher._confetti), 40)
        self.assertEqual(launcher.banner_text, "HAPPY 2027!")
        self.assertGreater(float(np.abs(burst_frame.astype(float) - frame.astype(float)).mean()), 2.0)

        # Configurable banner text + fist-hold progressive charging -> bigger rocket & more intense explosion!
        quick_launcher = RocketLauncherLayer()
        quick_launcher.update_and_render(frame, [make_hand("fist")])
        time.sleep(0.07)
        quick_launcher.update_and_render(frame, [make_hand("fist")])
        quick_launcher.update_and_render(frame, [make_hand("open")])
        quick_rocket_scale = quick_launcher._rockets[0].scale
        quick_rocket_power = quick_launcher._rockets[0].power

        mega_launcher = RocketLauncherLayer({"banner_text": "GO YPIPE 2027!"})
        self.assertEqual(mega_launcher.banner_text, "GO YPIPE 2027!")
        mega_launcher.configure({"banner_text": "HAPPY BIRTHDAY TIM!"})
        self.assertEqual(mega_launcher.banner_text, "HAPPY BIRTHDAY TIM!")
        mega_launcher.update_and_render(frame, [make_hand("fist")])
        time.sleep(0.85)
        mega_launcher.update_and_render(frame, [make_hand("fist")])
        mega_launcher.update_and_render(frame, [make_hand("open")])
        mega_rocket_scale = mega_launcher._rockets[0].scale
        mega_rocket_power = mega_launcher._rockets[0].power

        self.assertGreater(mega_rocket_power, quick_rocket_power + 0.15)
        self.assertGreater(mega_rocket_scale, quick_rocket_scale * 1.25)

        # Compare explosion intensity (particles + confetti count) between quick vs mega charge
        quick_launcher._spawn_firework_explosion(240.0, 80.0, 480, 360, time.monotonic(), power=0.0)
        mega_launcher._spawn_firework_explosion(240.0, 80.0, 480, 360, time.monotonic(), power=1.0)
        self.assertGreater(len(mega_launcher._confetti), len(quick_launcher._confetti) + 60)
        self.assertGreater(len(mega_launcher._particles), len(quick_launcher._particles) + 60)

        # Finger-tap on the textbox activates AR Target Game: stops New Year confetti, shakes screen,
        # spawns 3D targets (drone/crate/barrel), records rocket smoke trail, triggers blast + barrel chain + hitstop!
        game_launcher = RocketLauncherLayer()
        # Trigger celebration confetti first, then tap right inside the interactive AR Game textbox!
        game_launcher._spawn_firework_explosion(240.0, 90.0, 480, 360, time.monotonic(), power=0.3)
        game_launcher.update_and_render(frame, [])
        self.assertGreater(len(game_launcher._confetti), 20)
        self.assertIsNotNone(game_launcher._last_tap_box_rect)
        bx1, by1, bx2, by2 = game_launcher._last_tap_box_rect  # type: ignore[misc]
        tap_hand = make_hand("index_only")
        tap_hand[8] = SimpleNamespace(x=((bx1 + bx2) * 0.5) / 480.0, y=((by1 + by2) * 0.5) / 360.0)
        game_launcher.update_and_render(frame, [tap_hand])
        self.assertTrue(game_launcher.game_mode)
        self.assertEqual(len(game_launcher._confetti), 0)  # Confetti stopped!
        self.assertGreater(game_launcher._shake_intensity, 5.0)  # Screen shake activated!
        self.assertEqual(len(game_launcher._targets), 4)
        self.assertEqual({t.kind for t in game_launcher._targets}, {"drone", "crate", "barrel"})

        # Launch a rocket & verify smoke trail stores (x, y) history
        game_launcher._spawn_rocket(240.0, 280.0, 0.0, -1.0, 360, time.monotonic(), charge_power=0.6)
        for _ in range(4):
            time.sleep(0.02)
            game_launcher.update_and_render(frame, [])
        if game_launcher._rockets:
            self.assertGreaterEqual(len(game_launcher._rockets[0].trail), 2)

        # Forgiving blast radius hits explosive barrel -> chain reaction + score + 2-3 frame hitstop freeze!
        barrel = next(t for t in game_launcher._targets if t.kind == "barrel")
        # Place another crate right next to the barrel to verify chain detonation
        crate = next(t for t in game_launcher._targets if t.kind == "crate")
        crate.x, crate.y = barrel.x + 40.0, barrel.y
        destroyed = game_launcher._apply_blast_to_targets(
            barrel.x + 18.0, barrel.y + 12.0, 40.0, time.monotonic(), 480, 360, power=0.5
        )
        self.assertGreaterEqual(destroyed, 2)
        self.assertGreater(game_launcher.game_score, 0)
        self.assertGreaterEqual(game_launcher._hitstop_frames, 2)
        self.assertEqual(len(game_launcher._confetti), 0)  # Still no New Year confetti in Game Mode!

        # Neon air drawing draws with 1 index finger
        air = AirDrawingLayer()
        h1 = make_hand("index_only")
        h2 = make_hand("index_only")
        h2[8] = SimpleNamespace(x=0.62, y=0.38)
        air.update_and_render(frame, [h1])
        drawn = air.update_and_render(frame, [h2])
        self.assertGreater(len(air._strokes), 0)
        self.assertGreater(float(np.abs(drawn.astype(float) - frame.astype(float)).mean()), 1.0)


if __name__ == "__main__":
    unittest.main()
