"""Tenant-isolated target asset and bounded file-conversion job manager."""

from __future__ import annotations

import asyncio
import concurrent.futures
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np

from contracts.schemas import ErrorCode, JobState
from packages.face_core.pipeline import FacePipeline
from packages.face_core.types import ProcessorOptions
from packages.model_registry import BackendIncompatibleError, ModelMissingError


@dataclass
class TargetAssetRecord:
    target_asset_id: str
    owner_hash: str
    media_type: Literal["image", "video"]
    mime_type: str
    file_path: Path
    size_bytes: int
    created_at: float
    expires_at: float


@dataclass
class JobRecord:
    job_id: str
    owner_hash: str
    source_asset_id: str
    target_asset_id: str
    selected_face_index: int
    media_type: Literal["image", "video"]
    state: JobState = JobState.QUEUED
    progress: float = 0.0
    processed_frames: int = 0
    total_frames: int = 0
    active_backend: str = "unknown"
    output_path: Path | None = None
    output_mime: str | None = None
    error_code: ErrorCode | None = None
    error_message: str | None = None
    cancel_requested: bool = False
    target_face_policy: Literal["largest", "reject_multi", "all"] = "largest"
    processor_options: ProcessorOptions = field(default_factory=ProcessorOptions)
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 1800)
    idempotency_key: str | None = None


class TargetAssetStore:
    """Short-lived, TTL-enforced disk store for target images and videos."""

    def __init__(self, ttl_seconds: int = 1800) -> None:
        self.ttl_seconds = ttl_seconds
        self.root_dir = Path(tempfile.mkdtemp(prefix="vw_targets_"))
        self._assets: dict[str, TargetAssetRecord] = {}
        self._lock = threading.Lock()

    def put(
        self,
        *,
        owner_hash: str,
        media_type: Literal["image", "video"],
        mime_type: str,
        suffix: str,
        data: bytes,
    ) -> TargetAssetRecord:
        now = time.time()
        tid = f"tgt_{secrets.token_urlsafe(12)}"
        path = self.root_dir / f"{tid}{suffix}"
        path.write_bytes(data)
        rec = TargetAssetRecord(
            target_asset_id=tid,
            owner_hash=owner_hash,
            media_type=media_type,
            mime_type=mime_type,
            file_path=path,
            size_bytes=len(data),
            created_at=now,
            expires_at=now + self.ttl_seconds,
        )
        with self._lock:
            self._assets[tid] = rec
        return rec

    def get(
        self,
        target_asset_id: str,
        owner_hash: str,
        *,
        protected_ids: set[str] | None = None,
    ) -> TargetAssetRecord | None:
        skip = protected_ids or set()
        with self._lock:
            rec = self._assets.get(target_asset_id)
            if rec is None:
                return None
            if time.time() > rec.expires_at:
                if target_asset_id not in skip:
                    self._remove_record(target_asset_id)
                return None
            if rec.owner_hash != owner_hash:
                return None
            return rec

    def _remove_record(self, target_asset_id: str) -> None:
        rec = self._assets.pop(target_asset_id, None)
        if rec is not None:
            rec.file_path.unlink(missing_ok=True)

    def cleanup_expired(self, protected_ids: set[str] | None = None) -> int:
        now = time.time()
        skip = protected_ids or set()
        with self._lock:
            expired = [k for k, v in self._assets.items() if now > v.expires_at and k not in skip]
            for k in expired:
                self._remove_record(k)
        return len(expired)

    def shutdown(self) -> None:
        with self._lock:
            self._assets.clear()
        shutil.rmtree(self.root_dir, ignore_errors=True)


class JobManager:
    """Bounded async/thread executor for sequential image & video conversion jobs."""

    def __init__(
        self,
        *,
        max_jobs: int,
        ttl_seconds: int,
        pipeline_factory: Callable[[], FacePipeline],
        active_backend_fn: Callable[[], str],
    ) -> None:
        self.max_jobs = max(1, max_jobs)
        self.ttl_seconds = ttl_seconds
        self.pipeline_factory = pipeline_factory
        self.active_backend_fn = active_backend_fn
        self.output_dir = Path(tempfile.mkdtemp(prefix="vw_outputs_"))
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_jobs, thread_name_prefix="vw-job"
        )
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._idempotency: dict[tuple[str, str], str] = {}

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1 for j in self._jobs.values() if j.state in (JobState.QUEUED, JobState.PROCESSING)
            )

    def active_target_ids(self) -> set[str]:
        with self._lock:
            return {
                j.target_asset_id
                for j in self._jobs.values()
                if j.state in (JobState.QUEUED, JobState.PROCESSING)
            }

    def get_idempotent(self, owner_hash: str, key: str | None) -> JobRecord | None:
        if not key:
            return None
        with self._lock:
            jid = self._idempotency.get((owner_hash, key))
            if not jid:
                return None
            rec = self._jobs.get(jid)
            if rec is None:
                return None
            if time.time() > rec.expires_at and rec.state in (
                JobState.COMPLETED,
                JobState.FAILED,
                JobState.CANCELLED,
            ):
                self._remove_job_locked(jid)
                return None
            return rec

    def get(self, job_id: str, owner_hash: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec.owner_hash != owner_hash:
                return None
            if time.time() > rec.expires_at and rec.state in (
                JobState.COMPLETED,
                JobState.FAILED,
                JobState.CANCELLED,
            ):
                self._remove_job_locked(job_id)
                return None
            return rec

    def try_submit(
        self,
        *,
        owner_hash: str,
        source_asset_id: str,
        target_asset: TargetAssetRecord,
        selected_face_index: int,
        source_embedding: np.ndarray,
        target_face_policy: Literal["largest", "reject_multi", "all"] = "largest",
        processor_options: ProcessorOptions | None = None,
        idempotency_key: str | None = None,
    ) -> JobRecord | None:
        """Atomically check idempotency and max_jobs under _lock before enqueuing."""
        jid = f"job_{secrets.token_urlsafe(12)}"
        rec = JobRecord(
            job_id=jid,
            owner_hash=owner_hash,
            source_asset_id=source_asset_id,
            target_asset_id=target_asset.target_asset_id,
            selected_face_index=selected_face_index,
            media_type=target_asset.media_type,
            active_backend=self.active_backend_fn(),
            expires_at=time.time() + self.ttl_seconds,
            idempotency_key=idempotency_key,
            target_face_policy=target_face_policy,
            processor_options=processor_options or ProcessorOptions(),
        )
        with self._lock:
            if idempotency_key:
                existing_jid = self._idempotency.get((owner_hash, idempotency_key))
                if existing_jid:
                    existing = self._jobs.get(existing_jid)
                    if existing is not None and not (
                        time.time() > existing.expires_at
                        and existing.state in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED)
                    ):
                        return existing
            active = sum(
                1 for j in self._jobs.values() if j.state in (JobState.QUEUED, JobState.PROCESSING)
            )
            if active >= self.max_jobs:
                return None
            self._jobs[jid] = rec
            if idempotency_key:
                self._idempotency[(owner_hash, idempotency_key)] = jid

        try:
            loop = asyncio.get_running_loop()
            loop.run_in_executor(
                self.executor,
                self._run_job_sync,
                rec,
                target_asset.file_path,
                source_embedding.copy(),
            )
        except RuntimeError:
            with self._lock:
                self._remove_job_locked(jid)
            raise
        return rec

    def submit(
        self,
        *,
        owner_hash: str,
        source_asset_id: str,
        target_asset: TargetAssetRecord,
        selected_face_index: int,
        source_embedding: np.ndarray,
        target_face_policy: Literal["largest", "reject_multi", "all"] = "largest",
        processor_options: ProcessorOptions | None = None,
        idempotency_key: str | None = None,
    ) -> JobRecord:
        rec = self.try_submit(
            owner_hash=owner_hash,
            source_asset_id=source_asset_id,
            target_asset=target_asset,
            selected_face_index=selected_face_index,
            source_embedding=source_embedding,
            target_face_policy=target_face_policy,
            processor_options=processor_options,
            idempotency_key=idempotency_key,
        )
        if rec is None:
            raise RuntimeError("File job queue capacity reached")
        return rec

    def _run_job_sync(
        self,
        rec: JobRecord,
        target_path: Path,
        source_embedding: np.ndarray,
    ) -> None:
        with self._lock:
            if rec.cancel_requested or rec.state == JobState.CANCELLED:
                rec.state = JobState.CANCELLED
                return
            rec.state = JobState.PROCESSING
        try:
            pipeline = self.pipeline_factory()
            rec.active_backend = self.active_backend_fn()
            if rec.media_type == "image":
                self._process_image(rec, pipeline, target_path, source_embedding)
            else:
                self._process_video(rec, pipeline, target_path, source_embedding)

            with self._lock:
                if rec.cancel_requested:
                    rec.state = JobState.CANCELLED
                    if rec.output_path:
                        rec.output_path.unlink(missing_ok=True)
                        rec.output_path = None
                else:
                    rec.progress = 1.0
                    rec.state = JobState.COMPLETED
                    rec.expires_at = time.time() + self.ttl_seconds
        except ModelMissingError as exc:
            with self._lock:
                rec.state = JobState.FAILED
                rec.error_code = ErrorCode.MODEL_MISSING
                rec.error_message = str(exc)
        except BackendIncompatibleError as exc:
            with self._lock:
                rec.state = JobState.FAILED
                rec.error_code = ErrorCode.BACKEND_INCOMPATIBLE
                rec.error_message = str(exc)
        except Exception as exc:  # noqa: BLE001 - intentional worker crash boundary mapped to WORKER_CRASHED
            with self._lock:
                if rec.cancel_requested:
                    rec.state = JobState.CANCELLED
                else:
                    rec.state = JobState.FAILED
                    if rec.error_code is None:
                        rec.error_code = ErrorCode.WORKER_CRASHED
                    rec.error_message = str(exc)

    def _process_image(
        self,
        rec: JobRecord,
        pipeline: FacePipeline,
        target_path: Path,
        source_embedding: np.ndarray,
    ) -> None:
        img = cv2.imread(str(target_path))
        if img is None:
            rec.error_code = ErrorCode.TARGET_INVALID_ASSET
            raise ValueError("Cannot decode target image")
        rec.total_frames = 1
        res = pipeline.process_frame(
            img,
            source_embedding,
            target_policy=rec.target_face_policy,
            options=rec.processor_options,
        )
        out_path = self.output_dir / f"{rec.job_id}.png"
        cv2.imwrite(str(out_path), res.image_bgr)
        rec.processed_frames = 1
        rec.output_path = out_path
        rec.output_mime = "image/png"

    @staticmethod
    def _detect_video_rotation(stream: av.video.stream.VideoStream) -> int:
        raw = stream.metadata.get("rotate") or stream.metadata.get("ROTATE")
        if raw is not None:
            try:
                return int(float(raw)) % 360
            except (TypeError, ValueError):
                pass
        # FFmpeg 6/7+ stores phone orientation in DISPLAYMATRIX side data
        side_data = getattr(stream, "side_data", None)
        if isinstance(side_data, dict):
            dm = side_data.get("DISPLAYMATRIX") or side_data.get("displaymatrix")
            if isinstance(dm, (int, float)):
                return (-round(dm)) % 360
        return 0

    @staticmethod
    def _rotate_bgr(bgr: np.ndarray, rotation: int) -> np.ndarray:
        if rotation == 90:
            return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
        if rotation == 180:
            return cv2.rotate(bgr, cv2.ROTATE_180)
        if rotation == 270:
            return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return bgr

    def _process_video(
        self,
        rec: JobRecord,
        pipeline: FacePipeline,
        target_path: Path,
        source_embedding: np.ndarray,
    ) -> None:
        out_path = self.output_dir / f"{rec.job_id}.mp4"
        try:
            in_container = av.open(str(target_path))
        except av.FFmpegError as exc:
            rec.error_code = ErrorCode.TARGET_INVALID_ASSET
            raise ValueError(f"Cannot decode target video: {exc}") from exc
        out_container = None
        succeeded = False
        try:
            if not in_container.streams.video:
                rec.error_code = ErrorCode.TARGET_INVALID_ASSET
                raise ValueError("Target video contains no video stream")
            out_container = av.open(str(out_path), mode="w", options={"movflags": "faststart"})
            in_video = in_container.streams.video[0]
            raw_fps = in_video.average_rate or in_video.guessed_rate or 25
            # Normalize VFR rational rates (e.g. 206500000/6883333 -> 30/1) so MP4 mdhd timescale
            # stays well within AVFoundation / QuickTime / Web int32 limits (prevents black playback).
            from fractions import Fraction

            fps_float = max(1.0, min(120.0, float(raw_fps)))
            fps = Fraction(fps_float).limit_denominator(1001)
            total = int(in_video.frames or 0)
            if total <= 0 < float(fps) and in_container.duration:
                total = max(1, int((in_container.duration / av.time_base) * float(fps)))
            rec.total_frames = total

            rotation = self._detect_video_rotation(in_video)
            raw_w, raw_h = int(in_video.width), int(in_video.height)
            if rotation in (90, 270):
                raw_w, raw_h = raw_h, raw_w
            out_w = max(2, raw_w & ~1)
            out_h = max(2, raw_h & ~1)

            out_video = out_container.add_stream("h264", rate=fps)
            out_video.width = out_w
            out_video.height = out_h
            out_video.pix_fmt = "yuv420p"
            out_video.options = {"crf": "20", "preset": "veryfast"}

            in_audio = in_container.streams.audio[0] if in_container.streams.audio else None
            out_audio = None
            if in_audio is not None:
                try:
                    out_audio = out_container.add_stream_from_template(in_audio)
                except (av.FFmpegError, ValueError, RuntimeError):
                    # Incompatible audio codec for MP4 container (e.g. WebM Opus); continue video-only
                    out_audio = None

            expr_restorer = getattr(
                getattr(pipeline, "processor_chain", None), "expression_restorer", None
            )
            allow_video_expr = bool(getattr(expr_restorer, "is_gpu_accelerated", False))
            video_opts = (
                rec.processor_options
                if (not rec.processor_options.expression_restore or allow_video_expr)
                else ProcessorOptions(
                    enhance_strength=rec.processor_options.enhance_strength,
                    color_match=rec.processor_options.color_match,
                    color_match_mode=rec.processor_options.color_match_mode,
                    mouth_mask=rec.processor_options.mouth_mask,
                    swap_opacity=rec.processor_options.swap_opacity,
                    detect_interval=rec.processor_options.detect_interval,
                    mask_blur=rec.processor_options.mask_blur,
                    face_scale=rec.processor_options.face_scale,
                    use_occluder=rec.processor_options.use_occluder,
                    expression_restore=False,
                )
            )

            for packet in in_container.demux(
                *([in_video, in_audio] if out_audio is not None and in_audio is not None else [in_video])
            ):
                if rec.cancel_requested:
                    break
                if packet.stream == in_video:
                    for frame in packet.decode():
                        if rec.cancel_requested:
                            break
                        bgr = frame.to_ndarray(format="bgr24")
                        if rotation:
                            bgr = self._rotate_bgr(bgr, rotation)
                        res = pipeline.process_frame(
                            bgr,
                            source_embedding,
                            target_policy=rec.target_face_policy,
                            options=video_opts,
                        )
                        out_bgr = (
                            cv2.resize(res.image_bgr, (out_w, out_h))
                            if (res.image_bgr.shape[1] != out_w or res.image_bgr.shape[0] != out_h)
                            else res.image_bgr
                        )
                        new_frame = av.VideoFrame.from_ndarray(out_bgr, format="bgr24")
                        new_frame.pts = rec.processed_frames
                        for enc_pkt in out_video.encode(new_frame):
                            out_container.mux(enc_pkt)
                        rec.processed_frames += 1
                        if rec.total_frames > 0:
                            rec.progress = min(0.99, rec.processed_frames / rec.total_frames)
                elif (
                    out_audio is not None
                    and in_audio is not None
                    and packet.stream == in_audio
                    and packet.dts is not None
                ):
                    try:
                        if packet.time_base is None and in_audio.time_base is not None:
                            packet.time_base = in_audio.time_base
                        if out_audio.time_base is not None:
                            packet.rescale_ts(out_audio.time_base)
                        packet.stream = out_audio
                        out_container.mux(packet)
                    except (av.FFmpegError, ValueError, RuntimeError, TypeError):
                        out_audio = None

            if not rec.cancel_requested:
                for enc_pkt in out_video.encode():
                    out_container.mux(enc_pkt)
                succeeded = True
        finally:
            if out_container is not None:
                out_container.close()
            in_container.close()
            if not succeeded:
                out_path.unlink(missing_ok=True)

        rec.output_path = out_path
        rec.output_mime = "video/mp4"

    def cancel(self, job_id: str, owner_hash: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None or rec.owner_hash != owner_hash:
                return None
            if rec.state in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED):
                return rec
            rec.cancel_requested = True
            if rec.state == JobState.QUEUED:
                rec.state = JobState.CANCELLED
            if rec.output_path:
                rec.output_path.unlink(missing_ok=True)
                rec.output_path = None
            return rec

    def _remove_job_locked(self, job_id: str) -> None:
        rec = self._jobs.pop(job_id, None)
        if rec and rec.output_path:
            rec.output_path.unlink(missing_ok=True)
        self._idempotency = {k: v for k, v in self._idempotency.items() if v != job_id}

    def cleanup_expired(self) -> int:
        now = time.time()
        with self._lock:
            expired = [
                jid
                for jid, rec in self._jobs.items()
                if now > rec.expires_at
                and rec.state in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED)
            ]
            for jid in expired:
                self._remove_job_locked(jid)
            return len(expired)

    def shutdown(self) -> None:
        with self._lock:
            for rec in self._jobs.values():
                rec.cancel_requested = True
            self._jobs.clear()
        self.executor.shutdown(wait=False)
        shutil.rmtree(self.output_dir, ignore_errors=True)
