# Augmented Vision MCP (`realtime-mcp/augmented-vision-mcp`)

> **100% local real-time computer vision MCP server (OpenCV + MediaPipe) for YPipe, Claude & Cursor: contactless rPPG heart rate & stress HUD, live silent lip reading, people/vehicle tripwire counting, Screen Co-Pilot, CCTV & visual trigger alerts over SSE.**

Maintained by **[YPipe](https://ypipe.com)** · Part of the **[`realtime-mcp`](https://github.com/realtime-mcp)** ecosystem · **Apache-2.0 License**.

---

## Additive-Layer Multi-Feed Architecture

Open **multiple concurrent feeds** (Webcam, Screen, `Part of Screen`, CCTV `rtsp://`, or Video Files) and stack composable sensing layers onto any feed without restarting it:

- **`biometrics`** — Multi-person contactless rPPG heart rate (BPM), HRV, blink fatigue, gaze, posture, and stress HUD.
- **`lip_reading`** — Real-time mouth alignment + viseme lattice (or opt-in research-only ONNX VSR) streaming to the multi-instance `lip-decoder` steered-LLM Applet.
- **`object_counter`** — Apache-2.0 YOLOX ONNX / OpenCV MOG2 + pure-NumPy ByteTrack with persistent IDs and drawable `IN / OUT` virtual tripwire.
- **`screen_copilot`** — Near-zero-CPU OpenCV structural change detector + RapidOCR delta streaming to the `screen-copilot` Applet.
- **`visual_watcher`** — Natural-language visual alerts (objects, MediaPipe `HandLandmarker`, OCR keywords, color cues) firing CNCF CloudEvents `visual_trigger` prompts into chat.
- **On-Premise SQLite Vector DB (`FaceVectorStore`)** — Tenant-isolated opt-in facial recognition embeddings and cross-camera CCTV sighting queries with 1-click GDPR erasure (`forget_person_profile`).

## Quick Start

```bash
uv sync
uv run augmented-vision-mcp
```

For creative face-swap puppeteering, 3D Avatar Head overlays, air-drawing, privacy auto-blur, virtual webcam output, and MP4 recording, see our companion server **[`realtime-mcp/realtime-vision-studio-mcp`](https://github.com/realtime-mcp/realtime-vision-studio-mcp)**.
