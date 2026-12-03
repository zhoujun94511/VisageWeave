"""In-memory tenant-isolated source asset & session store with TTL cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from contracts.schemas import ErrorCode, FaceBox, QualityPreset, SessionState


@dataclass
class SourceAssetRecord:
    asset_id: str
    owner_hash: str
    faces: list[FaceBox]
    embeddings: dict[int, np.ndarray]
    created_at: float
    expires_at: float


@dataclass
class SessionRecord:
    session_id: str
    session_token: str
    owner_hash: str
    asset_id: str
    selected_face_index: int
    quality: QualityPreset
    target_face_policy: Literal["largest", "reject_multi", "all"]
    enhance_strength: float = 0.35
    color_match: bool = True
    color_match_mode: Literal["lab", "reinhard", "hist"] = "lab"
    mouth_mask: bool = False
    swap_opacity: float = 1.0
    detect_interval: int = 1
    mask_blur: float = 0.3
    face_scale: float = 1.0
    use_occluder: bool = True
    state: SessionState = SessionState.CREATED
    config_generation: int = 1
    paused: bool = False
    error_code: ErrorCode | None = None
    error_message: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    idempotency_key: str | None = None
    event_queues: list[asyncio.Queue[dict[str, Any]]] = field(default_factory=list)


class SourceAssetStore:
    """Short-lived, TTL-enforced store for authorized source images."""

    def __init__(self, ttl_seconds: int = 1800) -> None:
        self.ttl_seconds = ttl_seconds
        self._assets: dict[str, SourceAssetRecord] = {}

    def put(
        self,
        owner_hash: str,
        _image_bgr: np.ndarray | None,
        faces: list[FaceBox],
        embeddings: dict[int, np.ndarray],
    ) -> SourceAssetRecord:
        now = time.time()
        asset_id = f"src_{secrets.token_urlsafe(12)}"
        rec = SourceAssetRecord(
            asset_id=asset_id,
            owner_hash=owner_hash,
            faces=faces,
            embeddings=embeddings,
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        self._assets[asset_id] = rec
        return rec

    def get(self, asset_id: str, owner_hash: str) -> SourceAssetRecord | None:
        rec = self._assets.get(asset_id)
        if rec is None:
            return None
        if time.time() > rec.expires_at:
            self._assets.pop(asset_id, None)
            return None
        if rec.owner_hash != owner_hash:
            return None
        return rec

    def delete(self, asset_id: str, owner_hash: str) -> bool:
        rec = self._assets.get(asset_id)
        if rec is None or rec.owner_hash != owner_hash:
            return False
        self._assets.pop(asset_id, None)
        return True

    def cleanup_expired(self) -> int:
        now = time.time()
        expired = [k for k, v in self._assets.items() if now > v.expires_at]
        for k in expired:
            self._assets.pop(k, None)
        return len(expired)


class SessionStore:
    """Tenant-isolated session state machine store."""

    def __init__(self, max_sessions: int = 4) -> None:
        self.max_sessions = max_sessions
        self._sessions: dict[str, SessionRecord] = {}
        self._idempotency: dict[tuple[str, str], str] = {}

    def active_count(self) -> int:
        return sum(
            1
            for s in self._sessions.values()
            if s.state not in (SessionState.STOPPED, SessionState.FAILED)
        )

    def get_idempotent(self, owner_hash: str, idempotency_key: str | None) -> SessionRecord | None:
        if not idempotency_key:
            return None
        existing_id = self._idempotency.get((owner_hash, idempotency_key))
        if existing_id and existing_id in self._sessions:
            return self._sessions[existing_id]
        return None

    def create(
        self,
        *,
        owner_hash: str,
        asset_id: str,
        selected_face_index: int,
        quality: QualityPreset,
        target_face_policy: Literal["largest", "reject_multi", "all"],
        enhance_strength: float = 0.35,
        color_match: bool = True,
        color_match_mode: Literal["lab", "reinhard", "hist"] = "lab",
        mouth_mask: bool = False,
        swap_opacity: float = 1.0,
        detect_interval: int = 1,
        mask_blur: float = 0.3,
        face_scale: float = 1.0,
        use_occluder: bool = True,
        idempotency_key: str | None = None,
    ) -> SessionRecord:
        if idempotency_key:
            existing_id = self._idempotency.get((owner_hash, idempotency_key))
            if existing_id and existing_id in self._sessions:
                return self._sessions[existing_id]

        session_id = f"ses_{secrets.token_urlsafe(12)}"
        session_token = secrets.token_urlsafe(24)
        rec = SessionRecord(
            session_id=session_id,
            session_token=session_token,
            owner_hash=owner_hash,
            asset_id=asset_id,
            selected_face_index=selected_face_index,
            quality=quality,
            target_face_policy=target_face_policy,
            enhance_strength=enhance_strength,
            color_match=color_match,
            color_match_mode=color_match_mode,
            mouth_mask=mouth_mask,
            swap_opacity=swap_opacity,
            detect_interval=detect_interval,
            mask_blur=mask_blur,
            face_scale=face_scale,
            use_occluder=use_occluder,
            idempotency_key=idempotency_key,
        )
        self._sessions[session_id] = rec
        if idempotency_key:
            self._idempotency[(owner_hash, idempotency_key)] = session_id
        return rec

    def get_authorized(self, session_id: str, token: str) -> SessionRecord | None:
        rec = self._sessions.get(session_id)
        if rec is None:
            return None
        if not secrets.compare_digest(rec.session_token, token):
            return None
        return rec

    def emit_event(self, session_id: str, event: dict[str, Any]) -> None:
        rec = self._sessions.get(session_id)
        if rec is None:
            return
        for q in list(rec.event_queues):
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(event)

    def cleanup_stopped(self, max_age_seconds: int = 3600, handshake_ttl_seconds: int = 120) -> list[str]:
        now = time.time()
        cutoff = now - max_age_seconds
        handshake_cutoff = now - handshake_ttl_seconds
        stale: list[str] = []
        for sid, rec in self._sessions.items():
            if rec.state in (SessionState.STOPPED, SessionState.FAILED) and rec.updated_at < cutoff:
                stale.append(sid)
            elif rec.state in (SessionState.CREATED, SessionState.NEGOTIATING) and rec.updated_at < handshake_cutoff:
                rec.state = SessionState.FAILED
                rec.error_code = ErrorCode.ICE_FAILED
                rec.error_message = "Session handshake timed out"
                rec.updated_at = now
                self.emit_event(
                    sid,
                    {
                        "type": "state",
                        "state": SessionState.FAILED.value,
                        "config_generation": rec.config_generation,
                        "error_code": ErrorCode.ICE_FAILED.value,
                        "message": rec.error_message,
                    },
                )
                stale.append(sid)
        for sid in stale:
            self._sessions.pop(sid, None)
        if stale:
            stale_set = set(stale)
            self._idempotency = {
                k: v for k, v in self._idempotency.items() if v not in stale_set
            }
        return stale
