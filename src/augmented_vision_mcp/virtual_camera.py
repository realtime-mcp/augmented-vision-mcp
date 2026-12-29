"""Apache-2.0 / MIT Cross-Platform Virtual Webcam Output Bridge.

Exposes any processed OpenCV BGR frame stream (Face Puppeteering, People/Car Counter,
Privacy Blur, Stress HUD) as a real OS-level webcam device:
- **Linux:** Direct `v4l2loopback` (`/dev/videoN`) pipe via `ffmpeg` (zero GPL `pyvirtualcam`).
- **Windows:** Bundled MIT-licensed `UnityCaptureFilter64.dll` (`schellingb/UnityCapture`)
  paired with a pure-Python `ctypes` shared-memory writer (`UnityCaptureCameraWriter`) matching
  `Source/shared.inl` byte-for-byte.
- **All OSes (Zero-Driver Fallback):** Every monitor also publishes processed frames to
  `TelemetryStreamHub`'s `/v1/streams/{monitorId}/video.mjpg` for OBS / VLC / browsers.
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
import platform
import queue
import shutil
import struct
import subprocess
import threading
from typing import Any

import numpy as np

logger = logging.getLogger("augmented_vision_mcp.virtual_camera")

_BUNDLED_WIN64_DIR = Path(__file__).resolve().parent / "bin" / "win64"
_BUNDLED_UNITY_CAPTURE_DLL = _BUNDLED_WIN64_DIR / "UnityCaptureFilter64.dll"

# SharedMemHeader layout from schellingb/UnityCapture Source/shared.inl (32 bytes little-endian):
# DWORD maxSize; int width; int height; int stride; int format; int resizemode; int mirrormode; int timeout;
UNITY_CAPTURE_HEADER_STRUCT = struct.Struct("<Iiiiiiii")
UNITY_CAPTURE_FORMAT_UINT8 = 0
UNITY_CAPTURE_RESIZE_LINEAR = 1
UNITY_CAPTURE_MIRROR_DISABLED = 0


def get_bundled_unity_capture_dll_path() -> Path | None:
    """Returns the path to the bundled MIT-licensed UnityCaptureFilter64.dll if present."""
    return _BUNDLED_UNITY_CAPTURE_DLL if _BUNDLED_UNITY_CAPTURE_DLL.is_file() else None


def register_windows_unity_capture_dll(uninstall: bool = False) -> dict[str, Any]:
    """Registers (or unregisters) the bundled UnityCaptureFilter64.dll on Windows via regsvr32."""
    dll = get_bundled_unity_capture_dll_path()
    if dll is None:
        return {"ok": False, "error": "Bundled UnityCaptureFilter64.dll not found in package."}
    if platform.system().lower() != "windows":
        return {
            "ok": False,
            "dllPath": str(dll),
            "error": "regsvr32 registration is only applicable on Windows.",
            "manualCommand": f'regsvr32 /s "{dll}"',
        }
    cmd = ["regsvr32", "/s", "/u", str(dll)] if uninstall else ["regsvr32", "/s", str(dll)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode == 0:
            return {
                "ok": True,
                "action": "unregistered" if uninstall else "registered",
                "dllPath": str(dll),
                "cameraLabel": "Unity Video Capture",
            }
        return {
            "ok": False,
            "dllPath": str(dll),
            "exitCode": proc.returncode,
            "error": (proc.stderr or proc.stdout or "regsvr32 failed (run elevated as Administrator).").strip(),
            "manualCommand": f'regsvr32 "{dll}"',
        }
    except Exception as exc:
        return {"ok": False, "dllPath": str(dll), "error": str(exc)}


def detect_virtual_camera_devices() -> list[dict[str, Any]]:
    """Lists available virtual camera devices on Linux (v4l2loopback) or Windows (UnityCapture)."""
    devices: list[dict[str, Any]] = []
    sys_name = platform.system().lower()
    if sys_name == "linux":
        sys_v4l = Path("/sys/devices/virtual/video4linux")
        if not sys_v4l.exists():
            return devices
        for entry in sorted(sys_v4l.iterdir()):
            dev_name = entry.name
            dev_path = f"/dev/{dev_name}"
            label = dev_name
            name_file = entry / "name"
            if name_file.exists():
                try:
                    label = name_file.read_text(encoding="utf-8", errors="replace").strip() or dev_name
                except OSError:
                    pass
            devices.append(
                {
                    "device": dev_path,
                    "label": label,
                    "backend": "v4l2loopback",
                    "writable": os.access(dev_path, os.W_OK),
                }
            )
        return devices

    if sys_name == "windows":
        dll = get_bundled_unity_capture_dll_path()
        devices.append(
            {
                "device": "unitycapture:0",
                "label": "Unity Video Capture (Bundled MIT Filter)",
                "backend": "unity_capture",
                "dllPath": str(dll) if dll else None,
                "dllBundled": dll is not None,
                "writable": dll is not None,
            }
        )
    return devices


def virtual_camera_setup_hint() -> str:
    sys_name = platform.system().lower()
    if sys_name == "linux":
        return (
            "Linux virtual webcam setup: sudo modprobe v4l2loopback video_nr=10 "
            'card_label="YPipe Virtual Camera" exclusive_caps=1 '
            "(auto-detected on start, or open videoMjpgUrl in OBS)."
        )
    if sys_name == "windows":
        dll = get_bundled_unity_capture_dll_path()
        dll_hint = f'regsvr32 "{dll}"' if dll else "regsvr32 UnityCaptureFilter64.dll"
        return (
            f"Windows native virtual webcam: bundled MIT UnityCaptureFilter64.dll is included. "
            f"Register once via install_windows_virtual_camera (or elevated `{dll_hint}`), "
            f"then select 'Unity Video Capture' in Chrome/Meet/Teams/Zoom."
        )
    return "macOS: open videoMjpgUrl in OBS Studio -> Start Virtual Camera."


def pack_unity_capture_header(
    max_size: int,
    width: int,
    height: int,
    stride: int | None = None,
    fmt: int = UNITY_CAPTURE_FORMAT_UINT8,
    resize_mode: int = UNITY_CAPTURE_RESIZE_LINEAR,
    mirror_mode: int = UNITY_CAPTURE_MIRROR_DISABLED,
    timeout_ms: int = 1000,
) -> bytes:
    """Packs the exact 32-byte UnityCapture SharedMemHeader."""
    eff_stride = stride if stride is not None else int(width)
    return UNITY_CAPTURE_HEADER_STRUCT.pack(
        int(max_size),
        int(width),
        int(height),
        int(eff_stride),
        int(fmt),
        int(resize_mode),
        int(mirror_mode),
        int(timeout_ms),
    )


class UnityCaptureCameraWriter:
    """Pure-Python Windows shared-memory writer for the bundled MIT UnityCaptureFilter64.dll."""

    def __init__(
        self,
        cap_num: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 25,
    ) -> None:
        self.cap_num = max(0, min(70, int(cap_num)))
        self.device_path = f"unitycapture:{self.cap_num}"
        self.width = max(160, int(width) - (int(width) % 2))
        self.height = max(120, int(height) - (int(height) % 2))
        self.fps = max(5, min(60, int(fps)))
        self._stop = threading.Event()
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=2)
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._frames_written = 0
        self._active = False

        # Win32 handles (opened lazily once a receiver like Chrome/Meet/Teams opens the filter)
        self._h_mutex: int = 0
        self._h_want: int = 0
        self._h_sent: int = 0
        self._h_map: int = 0
        self._p_buf: int = 0

    @property
    def is_active(self) -> bool:
        return self._active and not self._stop.is_set()

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> bool:
        if platform.system().lower() != "windows":
            self._error = "UnityCapture shared-memory virtual webcam is Windows-only."
            return False
        self._active = True
        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"unity-capture-{self.cap_num}",
            daemon=True,
        )
        self._thread.start()
        return True

    def _ipc_names(self) -> tuple[bytes, bytes, bytes, bytes]:
        suffix = chr(ord("0") + self.cap_num) if self.cap_num > 0 else ""
        return (
            f"UnityCapture_Mutx{suffix}".encode("ascii"),
            f"UnityCapture_Want{suffix}".encode("ascii"),
            f"UnityCapture_Sent{suffix}".encode("ascii"),
            f"UnityCapture_Data{suffix}".encode("ascii"),
        )

    def _try_open_shared_mem(self) -> bool:
        if self._p_buf:
            return True
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        SYNCHRONIZE = 0x00100000
        EVENT_MODIFY_STATE = 0x0002
        FILE_MAP_WRITE = 0x0002
        INFINITE = 0xFFFFFFFF

        name_mutx, name_want, name_sent, name_data = self._ipc_names()
        if not self._h_mutex:
            self._h_mutex = k32.OpenMutexA(SYNCHRONIZE, False, name_mutx)
            if not self._h_mutex:
                return False
        k32.WaitForSingleObject(self._h_mutex, INFINITE)
        try:
            if not self._h_want:
                self._h_want = k32.CreateEventA(None, False, False, name_want)
                if not self._h_want:
                    return False
            if not self._h_sent:
                self._h_sent = k32.OpenEventA(EVENT_MODIFY_STATE, False, name_sent)
                if not self._h_sent:
                    return False
            if not self._h_map:
                self._h_map = k32.OpenFileMappingA(FILE_MAP_WRITE, False, name_data)
                if not self._h_map:
                    return False
            k32.MapViewOfFile.restype = ctypes.c_void_p
            self._p_buf = k32.MapViewOfFile(self._h_map, FILE_MAP_WRITE, 0, 0, 0) or 0
            return bool(self._p_buf)
        finally:
            k32.ReleaseMutex(self._h_mutex)

    def write(self, frame_bgr: np.ndarray) -> None:
        if not self.is_active or frame_bgr is None or frame_bgr.size == 0:
            return
        try:
            self._queue.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame_bgr)
            except queue.Full:
                pass

    def _writer_loop(self) -> None:
        import cv2

        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        INFINITE = 0xFFFFFFFF

        while not self._stop.is_set():
            try:
                frame = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if frame is None:
                break
            if not self._try_open_shared_mem():
                continue
            try:
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
                # UnityCapture expects bottom-up RGBA rows
                rgba_flipped = np.ascontiguousarray(np.flipud(rgba), dtype=np.uint8)
                data_bytes = rgba_flipped.tobytes()
                max_size = ctypes.c_uint32.from_address(self._p_buf).value
                if max_size < len(data_bytes):
                    continue
                hdr = pack_unity_capture_header(
                    max_size=max_size,
                    width=self.width,
                    height=self.height,
                    stride=self.width,
                )
                k32.WaitForSingleObject(self._h_mutex, INFINITE)
                try:
                    ctypes.memmove(self._p_buf, hdr, len(hdr))
                    ctypes.memmove(self._p_buf + len(hdr), data_bytes, len(data_bytes))
                finally:
                    k32.ReleaseMutex(self._h_mutex)
                k32.SetEvent(self._h_sent)
                self._frames_written += 1
            except Exception as exc:
                self._error = f"UnityCapture frame write failed: {exc}"

    def status(self) -> dict[str, Any]:
        return {
            "device": self.device_path,
            "backend": "unity_capture",
            "active": self.is_active,
            "receiverConnected": bool(self._p_buf),
            "dllPath": str(get_bundled_unity_capture_dll_path() or ""),
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "framesWritten": self._frames_written,
            "error": self._error,
        }

    def stop(self) -> None:
        self._stop.set()
        self._active = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if platform.system().lower() == "windows":
            try:
                k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                if self._p_buf:
                    k32.UnmapViewOfFile(ctypes.c_void_p(self._p_buf))
                for h in (self._h_map, self._h_sent, self._h_want, self._h_mutex):
                    if h:
                        k32.CloseHandle(h)
            except Exception:
                pass
        self._p_buf = 0
        self._h_map = self._h_sent = self._h_want = self._h_mutex = 0


class V4l2LoopbackCameraWriter:
    """Non-blocking background writer piping BGR frames to a Linux v4l2loopback device via ffmpeg."""

    def __init__(
        self,
        device_path: str,
        width: int = 640,
        height: int = 480,
        fps: int = 25,
    ) -> None:
        self.device_path = (device_path or "").strip()
        self.width = max(160, int(width) - (int(width) % 2))
        self.height = max(120, int(height) - (int(height) % 2))
        self.fps = max(5, min(60, int(fps)))
        self._proc: subprocess.Popen[bytes] | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._frames_written = 0

    @property
    def is_active(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and not self._stop.is_set()

    @property
    def error(self) -> str | None:
        return self._error

    def start(self) -> bool:
        if not self.device_path:
            self._error = "No virtual_camera_device path specified."
            return False
        if platform.system().lower() != "linux":
            self._error = f"Direct v4l2loopback output is Linux-only. {virtual_camera_setup_hint()}"
            return False
        if not Path(self.device_path).exists():
            self._error = f"Device {self.device_path} does not exist. {virtual_camera_setup_hint()}"
            return False
        if not os.access(self.device_path, os.W_OK):
            self._error = f"Device {self.device_path} is not writable (check video group permissions)."
            return False
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self._error = "ffmpeg not found on PATH (required for v4l2loopback virtual camera output)."
            return False

        cmd = [
            ffmpeg_bin,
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
            "-f",
            "v4l2",
            "-pix_fmt",
            "yuv420p",
            self.device_path,
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            self._error = f"Failed to start v4l2loopback ffmpeg bridge: {exc}"
            self._proc = None
            return False

        self._thread = threading.Thread(
            target=self._writer_loop,
            name=f"v4l2-cam-{Path(self.device_path).name}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Virtual camera bridge started -> %s (%dx%d @ %dfps)",
            self.device_path,
            self.width,
            self.height,
            self.fps,
        )
        return True

    def write(self, frame_bgr: np.ndarray) -> None:
        if not self.is_active or frame_bgr is None or frame_bgr.size == 0:
            return
        try:
            self._queue.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame_bgr)
            except queue.Full:
                pass

    def _writer_loop(self) -> None:
        import cv2

        while not self._stop.is_set():
            try:
                frame = self._queue.get(timeout=0.5)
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
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
                proc.stdin.flush()
                self._frames_written += 1
            except (BrokenPipeError, OSError) as exc:
                self._error = f"Virtual camera pipe closed: {exc}"
                break

    def status(self) -> dict[str, Any]:
        return {
            "device": self.device_path or None,
            "backend": "v4l2loopback",
            "active": self.is_active,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "framesWritten": self._frames_written,
            "error": self._error,
        }

    def stop(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def create_virtual_camera_writer(
    virtual_camera_device: str = "",
    width: int = 640,
    height: int = 480,
    fps: int = 25,
) -> V4l2LoopbackCameraWriter | UnityCaptureCameraWriter | None:
    """Auto-selects the appropriate native virtual camera writer for the current OS."""
    req = (virtual_camera_device or "").strip()
    sys_name = platform.system().lower()

    if sys_name == "windows":
        cap_num = 0
        if req.lower().startswith("unitycapture:"):
            try:
                cap_num = int(req.split(":", 1)[1])
            except ValueError:
                cap_num = 0
        if not req or req.lower() == "auto" or req.lower().startswith("unitycapture"):
            writer = UnityCaptureCameraWriter(cap_num=cap_num, width=width, height=height, fps=fps)
            writer.start()
            return writer
        return None

    if sys_name == "linux":
        dev = req
        if not dev or dev.lower() == "auto":
            for item in detect_virtual_camera_devices():
                if item.get("writable") and item.get("device"):
                    dev = str(item["device"])
                    break
        if dev:
            writer_l = V4l2LoopbackCameraWriter(dev, width=width, height=height, fps=fps)
            writer_l.start()
            return writer_l
    return None
