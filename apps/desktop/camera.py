"""Single-owner cross-platform physical camera enumerator and reader."""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np


def _platform_backends() -> list[int]:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    if sys_name == "linux":
        return [cv2.CAP_V4L2, cv2.CAP_ANY]
    if sys_name == "darwin":
        return [cv2.CAP_AVFOUNDATION]
    return [cv2.CAP_ANY]


@dataclass(frozen=True)
class CameraDevice:
    index: int
    name: str
    backend: int


def _enumerate_macos_avfoundation() -> tuple[bool, list[CameraDevice]]:
    """Enumerate macOS cameras via AVCaptureDeviceDiscoverySession without triggering OpenCV TCC noise."""
    try:
        import importlib

        avf = importlib.import_module("AVFoundation")
        dev_types = [
            t
            for t in (
                getattr(avf, "AVCaptureDeviceTypeBuiltInWideAngleCamera", None),
                getattr(avf, "AVCaptureDeviceTypeExternal", None),
                getattr(avf, "AVCaptureDeviceTypeExternalUnknown", None),
                getattr(avf, "AVCaptureDeviceTypeContinuityCamera", None),
            )
            if t is not None
        ]
        if not dev_types:
            return False, []
        sess = avf.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
            dev_types, avf.AVMediaTypeVideo, avf.AVCaptureDevicePositionUnspecified
        )
        devices = list(sess.devices() or [])
        return True, [
            CameraDevice(
                index=idx,
                name=str(dev.localizedName() or f"Camera #{idx}"),
                backend=cv2.CAP_AVFOUNDATION,
            )
            for idx, dev in enumerate(devices)
        ]
    except (ImportError, AttributeError, RuntimeError, OSError):
        return False, []


def enumerate_cameras(max_probes: int = 5) -> list[CameraDevice]:
    if platform.system().lower() == "darwin":
        ok, mac_cams = _enumerate_macos_avfoundation()
        if ok:
            return mac_cams
    found: list[CameraDevice] = []
    for idx in range(max_probes):
        for backend in _platform_backends():
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
                found.append(CameraDevice(index=idx, name=f"Camera #{idx} ({w}x{h})", backend=backend))
                cap.release()
                break
            cap.release()
    return found


class SingleOwnerCamera:
    """Thread-safe single-owner camera capture that releases handles deterministically."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._read_lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._device_index: int | None = None
        self._latest_bgr: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._running = False
        self._thread: threading.Thread | None = None

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._cap is not None and self._running

    def open(
        self,
        device_index: int,
        width: int = 854,
        height: int = 480,
        fps: int = 15,
        backend: int | None = None,
    ) -> None:
        self.close()
        backends = [backend] if backend is not None else _platform_backends()
        cap: cv2.VideoCapture | None = None
        for b in backends:
            candidate = cv2.VideoCapture(device_index, b)
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()
        if cap is None:
            raise RuntimeError(f"Unable to open camera #{device_index} (busy or permission denied)")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        with self._lock:
            self._cap = cap
            self._device_index = device_index
            self._running = True
            thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread = thread
            thread.start()

    def _capture_loop(self) -> None:
        while self._running:
            with self._read_lock:
                with self._lock:
                    cap = self._cap
                if cap is None or not self._running:
                    break
                ok, frame = cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest_bgr = frame
                    self._latest_ts = time.monotonic()
            else:
                time.sleep(0.01)

    def read_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            if self._latest_bgr is None:
                return None, 0.0
            return self._latest_bgr.copy(), self._latest_ts

    def close(self) -> None:
        self._running = False
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)
        with self._read_lock, self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._latest_bgr = None
            self._device_index = None
