"""Shared versioned contract schemas, state machine, and error codes for VisageWeave v1."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

PROTOCOL_VERSION = "1.0.0"


class ErrorCode(StrEnum):
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    PROTOCOL_INCOMPATIBLE = "PROTOCOL_INCOMPATIBLE"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    CAMERA_BUSY = "CAMERA_BUSY"
    SOURCE_NO_FACE = "SOURCE_NO_FACE"
    SOURCE_MULTIPLE_FACES = "SOURCE_MULTIPLE_FACES"
    SOURCE_INVALID_ASSET = "SOURCE_INVALID_ASSET"
    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"
    TARGET_INVALID_ASSET = "TARGET_INVALID_ASSET"
    TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
    JOB_NOT_FOUND = "JOB_NOT_FOUND"
    MODEL_MISSING = "MODEL_MISSING"
    BACKEND_INCOMPATIBLE = "BACKEND_INCOMPATIBLE"
    SERVER_FULL = "SERVER_FULL"
    ICE_FAILED = "ICE_FAILED"
    NETWORK_DISCONNECTED = "NETWORK_DISCONNECTED"
    WORKER_CRASHED = "WORKER_CRASHED"
    STALE_CONFIG = "STALE_CONFIG"
    MEDIA_TRACK_ENDED = "MEDIA_TRACK_ENDED"
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    CONSENT_REQUIRED = "CONSENT_REQUIRED"


class JobState(StrEnum):
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class SessionState(StrEnum):
    CREATED = "CREATED"
    NEGOTIATING = "NEGOTIATING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class QualityPreset(StrEnum):
    LOW_360P = "360p15"
    STANDARD_480P = "480p15"
    STANDARD_480P30 = "480p30"
    HD_720P = "720p24"
    HD_720P30 = "720p30"
    HD_720P60 = "720p60"


QUALITY_PRESET_SPECS: dict[QualityPreset, tuple[int, int, int]] = {
    QualityPreset.LOW_360P: (640, 360, 15),
    QualityPreset.STANDARD_480P: (854, 480, 15),
    QualityPreset.STANDARD_480P30: (854, 480, 30),
    QualityPreset.HD_720P: (1280, 720, 24),
    QualityPreset.HD_720P30: (1280, 720, 30),
    QualityPreset.HD_720P60: (1280, 720, 60),
}


class FaceBox(BaseModel):
    index: int
    bbox: list[float]  # [x1, y1, x2, y2]
    score: float
    landmarks: list[list[float]] = Field(default_factory=list)


class CapabilitiesResponse(BaseModel):
    protocol_version: str = PROTOCOL_VERSION
    min_client_protocol: str = "1.0.0"
    available_models: list[dict[str, Any]]
    active_backend: str
    available_backends: list[str]
    quality_presets: list[str]
    active_sessions: int
    max_sessions: int
    models_ready: bool
    missing_models: list[str] = Field(default_factory=list)
    ice_servers: list[dict[str, Any]] = Field(default_factory=list)
    auth_valid: bool | None = None


class SourceAssetResponse(BaseModel):
    asset_id: str
    face_count: int
    faces: list[FaceBox]
    selected_face_index: int | None = None
    ttl_seconds: int
    expires_at: float
    input_count: int = 1
    fused_count: int = 1
    skipped_count: int = 0


class CreateSessionRequest(BaseModel):
    client_protocol_version: str = PROTOCOL_VERSION
    asset_id: str
    selected_face_index: int = 0
    quality: QualityPreset = QualityPreset.STANDARD_480P30
    consent_acknowledged: bool = False
    idempotency_key: str | None = None
    target_face_policy: Literal["largest", "reject_multi", "all"] = "largest"
    enhance_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    color_match: bool = True
    color_match_mode: Literal["lab", "reinhard", "hist"] = "lab"
    mouth_mask: bool = False
    swap_opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    detect_interval: int = Field(default=1, ge=1, le=5)
    mask_blur: float = Field(default=0.3, ge=0.05, le=1.0)
    face_scale: float = Field(default=1.0, ge=0.90, le=1.10)
    use_occluder: bool = True


class CreateSessionResponse(BaseModel):
    session_id: str
    session_token: str
    state: SessionState
    config_generation: int
    quality: QualityPreset
    active_backend: str
    models_ready: bool


class OfferRequest(BaseModel):
    sdp: str
    type: Literal["offer"] = "offer"


class AnswerResponse(BaseModel):
    sdp: str
    type: Literal["answer"] = "answer"
    session_id: str
    state: SessionState


class IceCandidateRequest(BaseModel):
    candidate: str
    sdpMid: str | None = None
    sdpMLineIndex: int | None = None


class UpdateSessionConfigRequest(BaseModel):
    asset_id: str | None = None
    selected_face_index: int | None = None
    quality: QualityPreset | None = None
    paused: bool | None = None
    target_face_policy: Literal["largest", "reject_multi", "all"] | None = None
    enhance_strength: float | None = Field(default=None, ge=0.0, le=1.0)
    color_match: bool | None = None
    color_match_mode: Literal["lab", "reinhard", "hist"] | None = None
    mouth_mask: bool | None = None
    swap_opacity: float | None = Field(default=None, ge=0.0, le=1.0)
    detect_interval: int | None = Field(default=None, ge=1, le=5)
    mask_blur: float | None = Field(default=None, ge=0.05, le=1.0)
    face_scale: float | None = Field(default=None, ge=0.90, le=1.10)
    use_occluder: bool | None = None


class SessionMetrics(BaseModel):
    input_fps: float = 0.0
    output_fps: float = 0.0
    dropped_frames: int = 0
    queue_depth: int = 0
    server_process_ms: float = 0.0
    decode_ms: float = 0.0
    detect_ms: float = 0.0
    swap_ms: float = 0.0
    enhance_ms: float = 0.0
    encode_ms: float = 0.0
    bypass_frames: int = 0
    bypass_reason: str | None = None
    active_backend: str = "unknown"
    model_name: str = "inswapper_128"


class SessionStatusResponse(BaseModel):
    session_id: str
    state: SessionState
    config_generation: int
    asset_id: str
    selected_face_index: int
    quality: QualityPreset
    paused: bool
    error_code: ErrorCode | None = None
    error_message: str | None = None
    metrics: SessionMetrics = Field(default_factory=SessionMetrics)


class TargetAssetResponse(BaseModel):
    target_asset_id: str
    media_type: Literal["image", "video"]
    mime_type: str
    size_bytes: int
    ttl_seconds: int
    expires_at: float


class CreateJobRequest(BaseModel):
    client_protocol_version: str = PROTOCOL_VERSION
    source_asset_id: str
    target_asset_id: str
    selected_face_index: int = 0
    consent_acknowledged: bool = False
    idempotency_key: str | None = None
    enhance_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    color_match: bool = True
    color_match_mode: Literal["lab", "reinhard", "hist"] = "lab"
    mouth_mask: bool = False
    swap_opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    detect_interval: int = Field(default=1, ge=1, le=5)
    mask_blur: float = Field(default=0.3, ge=0.05, le=1.0)
    face_scale: float = Field(default=1.0, ge=0.90, le=1.10)
    target_face_policy: Literal["largest", "reject_multi", "all"] = "largest"
    use_occluder: bool = True


class JobStatusResponse(BaseModel):
    job_id: str
    state: JobState
    media_type: Literal["image", "video"]
    progress: float = 0.0
    processed_frames: int = 0
    total_frames: int = 0
    active_backend: str = "unknown"
    output_ready: bool = False
    output_mime: str | None = None
    error_code: ErrorCode | None = None
    error_message: str | None = None
    expires_at: float
