"""Bounded latest-frame queue and WebRTC bidirectional video track processor."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import av
import cv2
import numpy as np
from aiortc import MediaStreamTrack

from contracts.schemas import ErrorCode, SessionMetrics
from packages.face_core.pipeline import FacePipeline
from packages.face_core.types import ProcessorOptions
from packages.model_registry import BackendIncompatibleError, ModelMissingError


@dataclass
class QueuedFrame:
    seq: int
    pts: int | None
    time_base: Any
    capture_ts_mono: float
    image_bgr: np.ndarray


class BoundedLatestFrameQueue:
    """Thread/async-safe bounded queue that drops the oldest frame on overflow."""

    def __init__(self, maxsize: int = 2) -> None:
        self.maxsize = max(1, maxsize)
        self._buf: collections.deque[QueuedFrame] = collections.deque()
        self._event = asyncio.Event()
        self._closed = False
        self.dropped_frames = 0

    def push_nowait(self, item: QueuedFrame) -> None:
        if self._closed:
            return
        if len(self._buf) >= self.maxsize:
            self._buf.popleft()
            self.dropped_frames += 1
        self._buf.append(item)
        self._event.set()

    async def pop(self) -> QueuedFrame:
        while not self._buf:
            if self._closed:
                raise asyncio.CancelledError("Queue closed")
            self._event.clear()
            await self._event.wait()
        item = self._buf.popleft()
        if not self._buf:
            self._event.clear()
        return item

    def clear(self) -> None:
        self._buf.clear()
        self._event.clear()

    def close(self) -> None:
        self._closed = True
        self._buf.clear()
        self._event.set()

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def depth(self) -> int:
        return len(self._buf)


class SessionVideoProcessorTrack(MediaStreamTrack):
    """Receives incoming WebRTC video frames, runs FacePipeline, and emits swapped frames."""

    kind = "video"

    def __init__(
        self,
        session_id: str,
        remote_track: MediaStreamTrack,
        pipeline_factory: Callable[[], FacePipeline],
        executor: concurrent.futures.ThreadPoolExecutor,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        active_backend: str = "CPUExecutionProvider",
        active_backend_fn: Callable[[], str] | None = None,
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self.remote_track = remote_track
        self._pipeline_factory = pipeline_factory
        self._pipeline: FacePipeline | None = None
        self._pipeline_lock = threading.Lock()
        self._executor = executor
        self._on_event = on_event
        self._active_backend_fn = active_backend_fn or (lambda: active_backend)

        self._queue = BoundedLatestFrameQueue(maxsize=1)
        self._seq = 0
        self._stopped = False
        self._latest_raw_frame: QueuedFrame | None = None
        self._new_raw_event = asyncio.Event()
        self._infer_busy = False
        self._infer_task: asyncio.Task[None] | None = None
        self._infer_done_event = asyncio.Event()
        self._last_emitted_mono = 0.0
        self._last_emitted_pts: int | None = None

        # Atomic config snapshot protected by generation counter
        self._config_generation = 1
        self._source_embedding: np.ndarray | None = None
        self._paused = False
        self._target_policy: Literal["largest", "reject_multi", "all"] = "largest"
        self._target_fps = 30
        self._max_width = 854
        self._processor_options = ProcessorOptions(detect_interval=2)
        self._reset_generation = 0
        self._applied_reset_generation = 0
        self._last_swapped_bgr: np.ndarray | None = None
        self._last_enqueued_mono = 0.0

        # Metrics
        self._in_times: collections.deque[float] = collections.deque(maxlen=30)
        self._out_times: collections.deque[float] = collections.deque(maxlen=30)
        self._bypass_frames = 0
        self._last_bypass_reason: str | None = None
        self._last_detect_ms = 0.0
        self._last_swap_ms = 0.0
        self._last_enhance_ms = 0.0
        self._last_total_ms = 0.0

        self._reader_task = asyncio.create_task(self._read_loop())

    def update_config(
        self,
        *,
        generation: int,
        source_embedding: np.ndarray | None = None,
        paused: bool | None = None,
        target_policy: Literal["largest", "reject_multi", "all"] | None = None,
        max_width: int | None = None,
        target_fps: int | None = None,
        enhance_strength: float | None = None,
        color_match: bool | None = None,
        color_match_mode: Literal["lab", "reinhard", "hist"] | None = None,
        mouth_mask: bool | None = None,
        swap_opacity: float | None = None,
        detect_interval: int | None = None,
        mask_blur: float | None = None,
        face_scale: float | None = None,
        use_occluder: bool | None = None,
    ) -> None:
        if generation < self._config_generation:
            return
        self._config_generation = generation
        if source_embedding is not None:
            self._source_embedding = source_embedding.copy()
            # Keep previous swapped frame as 1-frame hold until new generation finishes (no raw-face flash)
        if paused is not None:
            self._paused = paused
            self._last_swapped_bgr = None
        if target_policy is not None:
            self._target_policy = target_policy
        if max_width is not None:
            self._max_width = max_width
        if target_fps is not None:
            self._target_fps = target_fps
        updates: dict[str, Any] = {}
        if enhance_strength is not None:
            updates["enhance_strength"] = enhance_strength
        if color_match is not None:
            updates["color_match"] = color_match
        if color_match_mode is not None:
            updates["color_match_mode"] = color_match_mode
        if mouth_mask is not None:
            updates["mouth_mask"] = mouth_mask
        if swap_opacity is not None:
            updates["swap_opacity"] = swap_opacity
        if detect_interval is not None:
            # In live WebRTC stream, bridge at least every 2nd frame via optical flow for 2x detector throughput
            updates["detect_interval"] = max(2, int(detect_interval))
        if mask_blur is not None:
            updates["mask_blur"] = mask_blur
        if face_scale is not None:
            updates["face_scale"] = face_scale
        if use_occluder is not None:
            updates["use_occluder"] = use_occluder
        if updates:
            self._processor_options = replace(self._processor_options, **updates)
        if (
            source_embedding is not None
            or paused is not None
            or target_policy is not None
            or max_width is not None
        ):
            self._reset_generation = getattr(self, "_reset_generation", 0) + 1

    def get_metrics(self) -> SessionMetrics:
        in_fps = self._calc_fps(self._in_times)
        out_fps = self._calc_fps(self._out_times)
        return SessionMetrics(
            input_fps=round(in_fps, 1),
            output_fps=round(out_fps, 1),
            dropped_frames=self._queue.dropped_frames,
            queue_depth=self._queue.depth,
            server_process_ms=round(self._last_total_ms, 2),
            detect_ms=round(self._last_detect_ms, 2),
            swap_ms=round(self._last_swap_ms, 2),
            enhance_ms=round(self._last_enhance_ms, 2),
            bypass_frames=self._bypass_frames,
            bypass_reason=self._last_bypass_reason,
            active_backend=self._active_backend_fn(),
            model_name=self._pipeline.swap_model_name if self._pipeline else "inswapper_128",
        )

    @staticmethod
    def _calc_fps(times: collections.deque[float]) -> float:
        if len(times) < 2:
            return 0.0
        dt = times[-1] - times[0]
        return (len(times) - 1) / dt if dt > 1e-3 else 0.0

    async def _read_loop(self) -> None:
        try:
            while not self._stopped:
                frame = await self.remote_track.recv()
                now = time.monotonic()
                self._in_times.append(now)
                if self._target_fps > 0 and (now - self._last_enqueued_mono) < (0.9 / float(self._target_fps)):
                    continue
                convert = getattr(frame, "to_ndarray", None)
                if not callable(convert):
                    continue
                bgr = convert(format="bgr24")
                if not isinstance(bgr, np.ndarray):
                    continue
                bgr_h, bgr_w = int(bgr.shape[0]), int(bgr.shape[1])
                max_side = max(bgr_h, bgr_w)
                if 0 < self._max_width < max_side:
                    scale = self._max_width / float(max_side)
                    new_w = max(2, int(bgr_w * scale) & ~1)
                    new_h = max(2, int(bgr_h * scale) & ~1)
                    bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
                self._last_enqueued_mono = now
                self._seq += 1
                qf = QueuedFrame(
                    seq=self._seq,
                    pts=frame.pts,
                    time_base=frame.time_base,
                    capture_ts_mono=now,
                    image_bgr=bgr,
                )
                self._latest_raw_frame = qf
                self._new_raw_event.set()
                self._queue.push_nowait(qf)
        except Exception as exc:  # noqa: BLE001 - aiortc/av track errors terminate ingest loop cleanly
            if not self._stopped and self._on_event:
                self._on_event(
                    {
                        "type": "error",
                        "error_code": ErrorCode.MEDIA_TRACK_ENDED.value,
                        "message": f"Remote video track ended: {exc}",
                    }
                )
        finally:
            self._new_raw_event.set()
            self._queue.close()

    def _run_swap_sync(
        self,
        image_bgr: np.ndarray,
        emb: np.ndarray,
        policy: str,
        options: ProcessorOptions,
    ):
        with self._pipeline_lock:
            pipe = self._pipeline
            if pipe is None:
                pipe = self._pipeline_factory()
                if not self._stopped:
                    self._pipeline = pipe
            reset_gen = self._reset_generation
            if reset_gen != self._applied_reset_generation:
                self._applied_reset_generation = reset_gen
                pipe.clear_live_cache()
            return pipe.process_frame(
                image_bgr, emb, target_policy=policy, options=options  # type: ignore[arg-type]
            )

    def _consume_swap_result(
        self,
        res: Any,
        gen_submitted: int,
        frame_shape: tuple[int, ...],
    ) -> np.ndarray | None:
        if self._config_generation == gen_submitted:
            self._last_detect_ms = res.stats.detect_ms
            self._last_swap_ms = res.stats.swap_ms
            self._last_enhance_ms = res.stats.enhance_ms
            self._last_total_ms = res.stats.total_ms
            if not res.swapped:
                self._bypass_frames += 1
                self._last_bypass_reason = res.bypass_reason
            else:
                self._last_bypass_reason = None
                self._last_swapped_bgr = res.image_bgr
            return res.image_bgr
        self._last_bypass_reason = "stale_generation_discarded"
        if self._last_swapped_bgr is not None and self._last_swapped_bgr.shape == frame_shape:
            return self._last_swapped_bgr
        return None

    def _handle_worker_exception(self, exc: BaseException) -> None:
        self._bypass_frames += 1
        if isinstance(exc, (ModelMissingError, BackendIncompatibleError)):
            code = (
                ErrorCode.MODEL_MISSING
                if isinstance(exc, ModelMissingError)
                else ErrorCode.BACKEND_INCOMPATIBLE
            )
            self._last_bypass_reason = f"{code.value}: {exc}"
            if self._on_event:
                self._on_event(
                    {"type": "error", "error_code": code.value, "message": str(exc)}
                )
            return
        self._last_bypass_reason = f"worker_error: {exc}"
        if self._on_event:
            self._on_event(
                {
                    "type": "error",
                    "error_code": ErrorCode.WORKER_CRASHED.value,
                    "message": str(exc),
                }
            )

    async def _inference_loop(self) -> None:
        """Continuously run FacePipeline on the latest queued frame without blocking recv()."""
        loop = asyncio.get_running_loop()
        while not self._stopped:
            try:
                queued = await self._queue.pop()
            except asyncio.CancelledError:
                break
            gen_before = self._config_generation
            emb = self._source_embedding
            paused = self._paused
            policy = self._target_policy
            options = self._processor_options
            if paused or emb is None:
                continue
            self._infer_busy = True
            try:
                res = await loop.run_in_executor(
                    self._executor,
                    self._run_swap_sync,
                    queued.image_bgr,
                    emb,
                    policy,
                    options,
                )
                self._consume_swap_result(res, gen_before, queued.image_bgr.shape)
            except Exception as exc:  # noqa: BLE001 - intentional worker crash boundary mapped to WORKER_CRASHED
                self._handle_worker_exception(exc)
            finally:
                self._infer_busy = False
                self._infer_done_event.set()

    def _build_video_frame(self, out_bgr: np.ndarray, queued: QueuedFrame) -> av.VideoFrame:
        new_frame = av.VideoFrame.from_ndarray(out_bgr, format="bgr24")
        raw_pts = queued.pts
        if raw_pts is not None:
            if self._last_emitted_pts is not None and raw_pts <= self._last_emitted_pts:
                raw_pts = self._last_emitted_pts + 1
            self._last_emitted_pts = raw_pts
            new_frame.pts = raw_pts
        new_frame.time_base = queued.time_base
        return new_frame

    async def recv(self) -> av.VideoFrame:
        if self._stopped or self._queue.is_closed:
            raise asyncio.CancelledError("Track stopped")

        if self._infer_task is None:
            self._infer_task = asyncio.create_task(self._inference_loop())

        # Wait for the next incoming frame (bounded by target frame interval so we never stall)
        frame_interval = 1.0 / float(max(10, self._target_fps or 30))
        if self._latest_raw_frame is None:
            while self._latest_raw_frame is None:
                if self._stopped or self._queue.is_closed:
                    raise asyncio.CancelledError("Track stopped")
                await self._new_raw_event.wait()
                self._new_raw_event.clear()
            queued = self._latest_raw_frame
            # Synchronously warm the first frame so frame 0 is never unswapped
            gen_before = self._config_generation
            emb = self._source_embedding
            if not self._paused and emb is not None:
                loop = asyncio.get_running_loop()
                try:
                    res = await loop.run_in_executor(
                        self._executor,
                        self._run_swap_sync,
                        queued.image_bgr,
                        emb,
                        self._target_policy,
                        self._processor_options,
                    )
                    res_bgr = self._consume_swap_result(res, gen_before, queued.image_bgr.shape)
                    out_bgr = res_bgr if res_bgr is not None else queued.image_bgr
                except Exception as exc:  # noqa: BLE001
                    self._handle_worker_exception(exc)
                    out_bgr = queued.image_bgr
            else:
                out_bgr = queued.image_bgr
            self._out_times.append(time.monotonic())
            self._last_emitted_mono = self._out_times[-1]
            return self._build_video_frame(out_bgr, queued)

        try:
            await asyncio.wait_for(self._new_raw_event.wait(), timeout=frame_interval)
        except TimeoutError:
            pass
        self._new_raw_event.clear()

        if self._stopped or self._queue.is_closed:
            raise asyncio.CancelledError("Track stopped")

        queued = self._latest_raw_frame
        assert queued is not None
        emb = self._source_embedding
        paused = self._paused
        options = self._processor_options
        out_bgr = queued.image_bgr

        if paused:
            self._last_bypass_reason = "paused"
        elif emb is None:
            self._bypass_frames += 1
            self._last_bypass_reason = "no_source_embedding"
        else:
            # Fast-path 1: 1ms optical-flow reprojection from latest cached neural swap (only if reset_gen matches)
            reprojected: np.ndarray | None = None
            pipe = self._pipeline
            if (
                pipe is not None
                and self._reset_generation == self._applied_reset_generation
                and pipe.has_live_artifact()
            ):
                reprojected = pipe.reproject_cached_swap(queued.image_bgr, options=options)
            if reprojected is not None:
                out_bgr = reprojected
            else:
                # Wait briefly for in-flight inference or run under _pipeline_lock if needed
                gen_before = self._config_generation
                loop = asyncio.get_running_loop()
                try:
                    res = await loop.run_in_executor(
                        self._executor,
                        self._run_swap_sync,
                        queued.image_bgr,
                        emb,
                        self._target_policy,
                        options,
                    )
                    res_bgr = self._consume_swap_result(res, gen_before, queued.image_bgr.shape)
                    if res_bgr is not None:
                        out_bgr = res_bgr
                except Exception as exc:  # noqa: BLE001
                    self._handle_worker_exception(exc)

        self._out_times.append(time.monotonic())
        self._last_emitted_mono = self._out_times[-1]
        return self._build_video_frame(out_bgr, queued)

    def stop(self) -> None:
        with self._pipeline_lock:
            self._stopped = True
            self._pipeline = None
        if not self._reader_task.done():
            self._reader_task.cancel()
        if self._infer_task is not None and not self._infer_task.done():
            self._infer_task.cancel()
        self._new_raw_event.set()
        self._queue.close()
        self._last_swapped_bgr = None
        super().stop()
