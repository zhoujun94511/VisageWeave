"""Core frame, face, and replaceable pipeline interface definitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np


@dataclass
class FramePacket:
    """Immutable-ownership frame payload moving through the real-time pipeline."""

    session_id: str
    frame_seq: int
    capture_ts_mono: float
    pixel_format: str
    width: int
    height: int
    image_bgr: np.ndarray
    rotation: int = 0
    mirrored: bool = False
    config_generation: int = 1
    pts: int | None = None


@dataclass
class DetectedFace:
    index: int
    bbox: np.ndarray  # [x1, y1, x2, y2] float32
    score: float
    kps: np.ndarray  # (5, 2) float32
    embedding: np.ndarray | None = None


@dataclass
class PipelineStats:
    decode_ms: float = 0.0
    detect_ms: float = 0.0
    swap_ms: float = 0.0
    enhance_ms: float = 0.0
    encode_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True)
class ProcessorOptions:
    """Composable frame-processor tuning options (Deep-Live-Cam / FaceFusion style)."""

    enhance_strength: float = 0.35
    color_match: bool = True
    color_match_mode: Literal["lab", "reinhard", "hist"] = "lab"
    mouth_mask: bool = False
    swap_opacity: float = 1.0
    detect_interval: int = 1
    mask_blur: float = 0.3
    face_scale: float = 1.0
    use_occluder: bool = True
    expression_restore: bool = True


@runtime_checkable
class StudioSwapEngine(Protocol):
    """Unified high-resolution / generative single-model backend for Studio offline image swap."""

    def swap_image(
        self,
        source_bgr: np.ndarray,
        target_bgr: np.ndarray,
        options: ProcessorOptions | None = None,
    ) -> np.ndarray: ...


@runtime_checkable
class CaptureSource(Protocol):
    def read_frame(self) -> FramePacket | None: ...
    def release(self) -> None: ...


@runtime_checkable
class FaceAnalyzer(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]: ...
    def extract_embedding(self, image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class FaceTracker(Protocol):
    def update(self, faces: list[DetectedFace], policy: str) -> DetectedFace | None: ...
    def reset(self) -> None: ...


@runtime_checkable
class SwapModel(Protocol):
    def swap(
        self,
        target_bgr: np.ndarray,
        target_kps: np.ndarray,
        source_embedding: np.ndarray,
    ) -> np.ndarray: ...


@runtime_checkable
class FrameProcessor(Protocol):
    def process(self, packet: FramePacket) -> FramePacket: ...


@runtime_checkable
class InferenceBackend(Protocol):
    @property
    def active_backend(self) -> str: ...


@runtime_checkable
class OutputSink(Protocol):
    def write_frame(self, packet: FramePacket) -> None: ...
    def close(self) -> None: ...
