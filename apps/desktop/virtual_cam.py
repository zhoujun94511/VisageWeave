"""Optional OBS / Virtual Camera output bridge (Rope-Live / Deep-Live-Cam style)."""

from __future__ import annotations

import contextlib
import platform

import cv2
import numpy as np


class VirtualCameraOutput:
    """Sends processed BGR frames to a system virtual camera (e.g. OBS Virtual Camera)."""

    def __init__(self) -> None:
        self._cam = None
        self._width = 0
        self._height = 0

    @staticmethod
    def is_supported() -> bool:
        try:
            import pyvirtualcam  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def active(self) -> bool:
        return self._cam is not None

    def start(self, width: int = 854, height: int = 480, fps: int = 15, lang: str = "zh") -> tuple[bool, str]:
        self.stop()
        is_en = lang == "en"
        try:
            import pyvirtualcam
        except ImportError:
            return (
                False,
                "pyvirtualcam or OBS Virtual Camera is not installed (run: pip install pyvirtualcam)"
                if is_en
                else "未安装 pyvirtualcam 或 OBS Virtual Camera（可执行 pip install pyvirtualcam 后使用）",
            )
        try:
            self._width = max(2, int(width) & ~1)
            self._height = max(2, int(height) & ~1)
            self._cam = pyvirtualcam.Camera(width=self._width, height=self._height, fps=fps)
            return (
                True,
                f"Virtual camera started: {self._cam.device} ({self._width}x{self._height}@{fps})"
                if is_en
                else f"虚拟摄像头已开启: {self._cam.device} ({self._width}x{self._height}@{fps})",
            )
        except Exception as exc:  # noqa: BLE001 - pyvirtualcam backends raise OS/driver-specific errors
            self._cam = None
            sys_name = platform.system().lower()
            if is_en:
                hint = (
                    "(On Linux, load v4l2loopback first: sudo modprobe v4l2loopback)"
                    if sys_name == "linux"
                    else "(Please ensure OBS Virtual Camera is installed and enabled)"
                )
                return False, f"Virtual camera failed to start: {exc} {hint}"
            hint = (
                "（Linux 请先加载 v4l2loopback 内核模块：sudo modprobe v4l2loopback）"
                if sys_name == "linux"
                else "（请确认已安装并启用 OBS Virtual Camera）"
            )
            return False, f"虚拟摄像头启动失败: {exc} {hint}"

    def send(self, bgr: np.ndarray) -> None:
        if self._cam is None:
            return
        try:
            frame = bgr
            if frame.shape[1] != self._width or frame.shape[0] != self._height:
                frame = cv2.resize(frame, (self._width, self._height))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._cam.send(rgb)
        except (OSError, RuntimeError, ValueError):
            self.stop()

    def stop(self) -> None:
        if self._cam is not None:
            with contextlib.suppress(OSError, RuntimeError, AttributeError):
                self._cam.close()
            self._cam = None
