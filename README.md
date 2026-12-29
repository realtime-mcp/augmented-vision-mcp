# Augmented Vision MCP — 100% Local Real-Time Computer Vision, Biometrics & AR Studio MCP Server

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-06b6d4.svg)](https://modelcontextprotocol.io/)
[![Powered by YPipe](https://img.shields.io/badge/Best%20with-YPipe-10b981.svg)](https://ypipe.com)

> **100% local, privacy-first real-time computer vision & AR video studio MCP server (OpenCV + MediaPipe) for [YPipe](https://ypipe.com), Claude Desktop, and Cursor.**
> Run contactless rPPG heart rate & stress HUDs, silent lip reading (opt-in research prototype), people/vehicle tripwire counting, Screen Co-Pilot, open-vocabulary visual alerts, 3D avatar head overlays, live photo face-swap puppeteering, neon air-drawing, multi-person gesture rocket launchers, zero-leak privacy face blur, H.264/AAC MP4 recording, and Virtual Webcam output — all on your own CPU with zero cloud video uploads.

---

## Research Prototype, Privacy & Regulatory Compliance

> **IMPORTANT — READ BEFORE USE**
>
> - **Research & Educational Prototype:** `augmented-vision-mcp` is a **research prototype** demonstrating what is possible with 100% local, on-device real-time computer vision and Model Context Protocol (MCP) Apps. It is **not a certified medical device** and must not be used for clinical diagnosis, patient monitoring, or safety-critical decisions.
> - **100% Local In-Memory Processing:** All video and audio frames are processed strictly in local RAM. No video, audio, or biometric data is ever uploaded to any cloud server, and nothing is written to disk unless you explicitly start MP4 recording (`manage_recording`) or explicitly enroll a face profile (`manage_face_profiles`).
> - **GDPR Art. 9 (Biometric Data & Informed Consent):** Always obtain explicit, informed consent from every visible individual before enabling biometrics, facial recognition, or lip reading. Opt-in SQLite face profiles are tenant-isolated and support 1-click right-to-erasure via `manage_face_profiles(action="forget")`.
> - **EU AI Act Art. 5(1)(f) Compliance:** Do **not** use biometric stress, affect, or fatigue estimation for workplace or educational emotion monitoring.
> - **Zero Restricted Model Weights Bundled:** This repository contains **zero** neural model weights. Standard OpenCV/MediaPipe/SFace models are Apache-2.0. The optional Auto-AVSR LRS3 INT8 ONNX lip-reading model (`lipread_ctc.int8.onnx`, 203 MB) is **never bundled and never auto-downloaded** — it requires explicit user confirmation (`accept_non_commercial_research_only=true`) that it is strictly for **non-commercial research use only**.

---

## Why Augmented Vision MCP?

Most vision integrations send screenshots to cloud APIs at 0.2 FPS. **`augmented-vision-mcp`** decodes each live video feed **once** locally in Python (OpenCV + MediaPipe), shares face/hand/object perception across **11 composable additive layers**, renders a real-time annotated HUD, and streams structured telemetry over **SSE / NDJSON / CNCF CloudEvents v1.0** to reactive **MCP Apps & Applets**.

### 11 Composable Additive Layers (Single-Decode Shared Pipeline)

Stack any combination of **Analytics** and **Studio / AR** layers on the same live feed (Webcam, Screen, `Part of Screen` crop, CCTV `rtsp://`, or local MP4) — and optionally record H.264/AAC MP4 or stream to a Virtual Webcam (`v4l2loopback` on Linux / MIT `UnityCapture` on Windows):

| Layer | Category | Capabilities |
|---|---|---|
| `biometrics` | Analytics | Multi-person contactless rPPG heart rate (BPM), HRV, respiration, blink fatigue, gaze, posture, voice stress & live HUD. |
| `lip_reading` | Analytics | Aligned 88×88 mouth ROI + viseme lattice or opt-in research-only ONNX VSR streaming live transcripts to the `lip-decoder` Applet (returns full transcript on stop). |
| `object_counter` | Analytics | Apache-2.0 YOLOX ONNX / OpenCV MOG2 + ByteTrack persistent IDs and directional `IN / OUT` virtual tripwire. |
| `screen_copilot` | Analytics | Near-zero-CPU OpenCV structural change detection + RapidOCR deltas streaming to the `screen-copilot` Applet. |
| `visual_watcher` | Analytics | Natural-language visual trigger alerts: built-in MediaPipe hands/gestures (`hand`, `wave`, `palm`, `fist`, `peace`, `thumb`), 80 COCO objects (`person`, `car`, `truck`, `dog`, `cup`, `phone`, `laptop`, etc.), RapidOCR on-screen text (`error`, `failed`, `offline`), and OpenCV color cues (`red alert`). |
| `avatar_head` | Studio / AR | Real-time 3D stylized avatar head overlay (`face_overlay` / `floating_chatbot`) driven by live head pose & blendshapes. |
| `face_puppet` | Studio / AR | Live CPU photo face-swap puppeteering onto any portrait image. |
| `air_drawing` | Studio / AR | Neon fingertip whiteboard (1 index finger draws, peace sign cycles color, open palm erases). |
| `rocket_launcher` | Studio / AR | Multi-person fist-to-open-hand AR rocket launcher with progressive charge scaling, confetti bursts & custom banner text. |
| `privacy_shield` | Studio / AR | Zero-leak real-time face blur/pixelation (`all_faces`, `except_primary`, `pixelate`) with temporal coasting. |
| `style_filter` | Studio / AR | Real-time `comic`, `sketch`, or `cyberpunk` video stylization. |

---

## 10 Unified MCP Tools

| Tool | Purpose |
|---|---|
| `open_video_feed` | Open a live feed (Webcam / Screen / Part of Screen / CCTV RTSP / Video File) or attach additional layers to an existing feed + optional Virtual Webcam target. |
| `configure_vision_layer` | Update any active layer or sub-screen `crop_region` live without restarting (`tripwire`, `vocabulary`, `watch_query`, `target_image_path`, `banner_text`, `mode`, `style`, etc.). |
| `remove_vision_layer` | Remove any active layer (returns `completeTranscript` & `utterances` when removing `lip_reading`). |
| `close_video_feed` | Stop and close a feed (or all feeds); returns `completeTranscript` if `lip_reading` was active. |
| `get_feed_snapshot` | Return the latest structured telemetry snapshot (biometrics, counts, lip transcript, alerts, active layers). |
| `list_video_feeds` | List open feeds, active layers, SSE/NDJSON/MJPEG stream URLs, and available virtual webcam devices. |
| `analyze_video_clip` | One-shot batch analysis on a recorded video file (`biometrics`, `lip_reading`, `scene`). |
| `manage_recording` | H.264/AAC MP4 recording (`action="start" \| "stop" \| "info" \| "set_dir"`). |
| `manage_face_profiles` | Opt-in on-premise SQLite Vector DB face profiles & cross-camera sightings (`action="enroll" \| "list" \| "forget"`, GDPR Art. 9). |
| `download_research_lip_reading_model` | Explicit non-commercial research-only confirmation gate for the optional 203 MB Auto-AVSR ONNX model. |

---

## Quick Start

### 1. Best Experience: [YPipe](https://ypipe.com) (Native Inline HUD, Part-of-Screen Crop & Live Applets)
Import `augmented-vision-mcp.mcpblueprint.ypipe` directly in YPipe to get:
- Native inline live video HUD in chat with drag-to-crop **Part of Screen** selection
- Live browser-bound **Applets** (`lip-decoder`, `screen-copilot`) in the `VIDEO_FOOTER` slot
- 5 built-in starter suggestions (`Live Biometrics & Stress HUD`, `Live Lip Reading`, `Live Screen Co-Pilot`, `Live Photo Face-Swap Puppeteering`, `Gesture Rocket Launcher`)

### 2. Claude Desktop, Cursor & Standalone MCP Clients
Works out of the box with `uvx` (opens a local `127.0.0.1` fallback web viewer automatically):

```json
{
  "mcpServers": {
    "augmented-vision": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/realtime-mcp/augmented-vision-mcp.git",
        "augmented-vision-mcp"
      ]
    }
  }
}
```

Or run locally from source:

```bash
uv sync
uv run augmented-vision-mcp
```

---

## License & Commercial Licensing

- **License:** **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [LICENSE](LICENSE).
  - Under AGPL-3.0, if you run a modified or network-hosted version of `augmented-vision-mcp` as a cloud/SaaS service, you must make the corresponding source code available under AGPL-3.0.
  - **Commercial Licensing:** For proprietary, closed-source, or hosted cloud/SaaS deployments without AGPL-3.0 copyleft obligations, commercial licenses are available via **[YPipe / iunera](https://ypipe.com)**.
- **Third-Party Attributions:**
  - Bundled Windows Virtual Camera filter (`src/augmented_vision_mcp/bin/win64/UnityCaptureFilter64.dll`): **MIT License** — see [LICENSE-UnityCapture.txt](src/augmented_vision_mcp/bin/win64/LICENSE-UnityCapture.txt).
  - Google MediaPipe, OpenCV, OpenCV Zoo SFace, YOLOX, RapidOCR: **Apache-2.0 License**; NumPy: **BSD-3-Clause**; MCP SDK, Pydantic, ONNX Runtime: **MIT License**.
