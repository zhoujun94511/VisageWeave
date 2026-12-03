"""Client bridge and RTP inference worker for the Go pion/webrtc/v4 Media Gateway."""

from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Literal

import av
import cv2
import httpx
import numpy as np
import websockets
from aiortc.codecs import get_decoder, get_encoder
from aiortc.jitterbuffer import JitterBuffer
from aiortc.rtcrtpparameters import RTCRtpCodecParameters
from aiortc.rtp import RtpPacket

from contracts.schemas import ErrorCode, SessionMetrics
from packages.face_core.pipeline import FacePipeline
from packages.face_core.types import ProcessorOptions

_log = logging.getLogger(__name__)


class GatewaySessionWorker:
    """Connects to Go pion's /gw/sessions/{id}/rtp WS to decode, swap, and re-encode RTP."""

    def __init__(
        self,
        session_id: str,
        ws_url: str,
        codec_mime: str,
        payload_type: int,
        pipeline_factory: Callable[[], FacePipeline],
        executor: concurrent.futures.ThreadPoolExecutor,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        active_backend_fn: Callable[[], str] | None = None,
    ) -> None:
        self.session_id = session_id
        self.ws_url = ws_url
        self.codec_mime = codec_mime
        self.payload_type = payload_type
        self._pipeline_factory = pipeline_factory
        self._pipeline: FacePipeline | None = None
        self._pipeline_lock = threading.Lock()
        self._executor = executor
        self._on_event = on_event
        self._active_backend_fn = active_backend_fn or (lambda: "CPUExecutionProvider")

        self._stopped = False
        self._config_generation = 1
        self._source_embedding: np.ndarray | None = None
        self._paused = False
        self._target_policy: Literal["largest", "reject_multi", "all"] = "largest"
        self._target_fps = 30
        self._max_width = 854
        self._processor_options = ProcessorOptions(detect_interval=1)
        self._reset_generation = 0
        self._applied_reset_generation = 0

        self._in_times: collections.deque[float] = collections.deque(maxlen=30)
        self._out_times: collections.deque[float] = collections.deque(maxlen=30)
        self._bypass_frames = 0
        self._last_bypass_reason: str | None = None
        self._last_detect_ms = 0.0
        self._last_swap_ms = 0.0
        self._last_enhance_ms = 0.0
        self._last_total_ms = 0.0
        self._infer_total_frames = 0
        self._infer_swapped_frames = 0
        self._metrics_log_ts = 0.0

        self._latest_bgr: np.ndarray | None = None
        self._new_frame_event = asyncio.Event()
        self._codec_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"gw_codec_{session_id[:6]}"
        )
        self._infer_task: asyncio.Task[None] | None = None
        self._ws_task = asyncio.create_task(self._run_ws_loop())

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
        if paused is not None:
            self._paused = paused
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
            self._reset_generation += 1

    def get_metrics(self) -> SessionMetrics:
        def _fps(ts: collections.deque[float]) -> float:
            if len(ts) < 2:
                return 0.0
            dt = ts[-1] - ts[0]
            return (len(ts) - 1) / dt if dt > 1e-3 else 0.0

        pipe = self._pipeline
        return SessionMetrics(
            input_fps=round(_fps(self._in_times), 1),
            output_fps=round(_fps(self._out_times), 1),
            dropped_frames=0,
            queue_depth=1 if self._latest_bgr is not None else 0,
            server_process_ms=round(self._last_total_ms, 2),
            detect_ms=round(self._last_detect_ms, 2),
            swap_ms=round(self._last_swap_ms, 2),
            enhance_ms=round(self._last_enhance_ms, 2),
            bypass_frames=self._bypass_frames,
            bypass_reason=self._last_bypass_reason,
            active_backend=self._active_backend_fn(),
            model_name=pipe.swap_model_name if pipe is not None else "inswapper_128",
        )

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
            if self._reset_generation != self._applied_reset_generation:
                self._applied_reset_generation = self._reset_generation
                pipe.clear_live_cache()
            return pipe.process_frame(
                image_bgr, emb, target_policy=policy, options=options  # type: ignore[arg-type]
            )

    async def _inference_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stopped:
            try:
                await self._new_frame_event.wait()
            except asyncio.CancelledError:
                break
            self._new_frame_event.clear()
            bgr = self._latest_bgr
            emb = self._source_embedding
            if bgr is None or self._paused or emb is None:
                continue
            gen_before = self._config_generation
            try:
                res = await loop.run_in_executor(
                    self._executor,
                    self._run_swap_sync,
                    bgr,
                    emb,
                    self._target_policy,
                    self._processor_options,
                )
                if self._config_generation == gen_before:
                    self._last_detect_ms = res.stats.detect_ms
                    self._last_swap_ms = res.stats.swap_ms
                    self._last_enhance_ms = res.stats.enhance_ms
                    self._last_total_ms = res.stats.total_ms
                    self._infer_total_frames += 1
                    if res.swapped:
                        self._infer_swapped_frames += 1
                        self._last_bypass_reason = None
                    else:
                        self._bypass_frames += 1
                        self._last_bypass_reason = res.bypass_reason
                    now_ts = time.monotonic()
                    if now_ts - self._metrics_log_ts >= 2.0:
                        self._metrics_log_ts = now_ts
                        m = self.get_metrics()
                        sr = (
                            self._infer_swapped_frames * 100.0 / self._infer_total_frames
                            if self._infer_total_frames > 0
                            else 0.0
                        )
                        _log.info(
                            "[VW-METRICS] platform=backend mode=webrtc model=%s accel=%s "
                            "in_fps=%.1f out_fps=%.1f swap_rate=%.1f%% total_ms=%.1f "
                            "det_ms=%.1f swap_ms=%.1f enh_ms=%.1f bypass=%d reason=%s",
                            m.model_name,
                            m.active_backend,
                            m.input_fps,
                            m.output_fps,
                            sr,
                            m.server_process_ms,
                            m.detect_ms,
                            m.swap_ms,
                            m.enhance_ms,
                            m.bypass_frames,
                            m.bypass_reason or "none",
                        )
                        self._infer_total_frames = 0
                        self._infer_swapped_frames = 0
            except Exception as exc:  # noqa: BLE001
                self._bypass_frames += 1
                self._last_bypass_reason = f"worker_error: {exc}"

    async def _run_ws_loop(self) -> None:
        codec_params = RTCRtpCodecParameters(
            mimeType=self.codec_mime,
            clockRate=90000,
            payloadType=self.payload_type,
        )
        decoder = get_decoder(codec_params)
        encoder = get_encoder(codec_params)
        jitter = JitterBuffer(capacity=16, prefetch=0, is_video=True)
        seq_out = 0
        ssrc_out = 0x56570001
        self._infer_task = asyncio.create_task(self._inference_loop())

        try:
            async with websockets.connect(self.ws_url, max_size=2 * 1024 * 1024) as ws:
                while not self._stopped:
                    raw = await ws.recv()
                    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 12:
                        continue
                    try:
                        pkt = RtpPacket.parse(bytes(raw))
                    except ValueError:
                        continue
                    _, encoded_frame = jitter.add(pkt)
                    if encoded_frame is None:
                        continue
                    def _process_encoded_frame(enc_frame: Any) -> tuple[list[bytes], int] | None:
                        nonlocal seq_out
                        frames = decoder.decode(enc_frame)
                        video_frames = [f for f in frames if isinstance(f, av.VideoFrame)]
                        if not video_frames:
                            return None
                        frame = video_frames[-1]
                        now = time.monotonic()
                        self._in_times.append(now)
                        if self._target_fps > 0 and self._out_times and (
                            now - self._out_times[-1]
                        ) < (0.85 / float(self._target_fps)):
                            return None
                        bgr = frame.to_ndarray(format="bgr24")
                        h, w = int(bgr.shape[0]), int(bgr.shape[1])
                        max_side = max(h, w)
                        if 0 < self._max_width < max_side:
                            s = self._max_width / float(max_side)
                            bgr = cv2.resize(
                                bgr,
                                (max(2, int(w * s) & ~1), max(2, int(h * s) & ~1)),
                                interpolation=cv2.INTER_AREA,
                            )
                        self._latest_bgr = bgr
                        self._new_frame_event.set()

                        out_bgr = bgr
                        pipe = self._pipeline
                        if (
                            not self._paused
                            and self._source_embedding is not None
                            and pipe is not None
                            and self._reset_generation == self._applied_reset_generation
                            and pipe.has_live_artifact()
                        ):
                            reproj = pipe.reproject_cached_swap(bgr, options=self._processor_options)
                            if reproj is not None:
                                out_bgr = reproj

                        out_frame = av.VideoFrame.from_ndarray(out_bgr, format="bgr24")
                        out_frame.pts = frame.pts
                        out_frame.time_base = frame.time_base
                        payloads, ts = encoder.encode(out_frame)
                        serialized: list[bytes] = []
                        for idx, payload in enumerate(payloads):
                            seq_out = (seq_out + 1) & 0xFFFF
                            out_pkt = RtpPacket(
                                payload_type=self.payload_type,
                                sequence_number=seq_out,
                                timestamp=ts,
                                ssrc=ssrc_out,
                                marker=1 if idx == len(payloads) - 1 else 0,
                                payload=payload,
                            )
                            serialized.append(out_pkt.serialize())
                        self._out_times.append(time.monotonic())
                        return serialized, ts

                    result = await asyncio.get_running_loop().run_in_executor(
                        self._codec_executor, _process_encoded_frame, encoded_frame
                    )
                    if result is not None:
                        serialized_pkts, _ = result
                        for raw_out in serialized_pkts:
                            await ws.send(raw_out)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            _log.debug("GatewaySessionWorker %s ended: %s", self.session_id, exc)
            if not self._stopped and self._on_event:
                self._on_event(
                    {
                        "type": "error",
                        "error_code": ErrorCode.MEDIA_TRACK_ENDED.value,
                        "message": f"Media gateway worker ended: {exc}",
                    }
                )

    def stop(self) -> None:
        with self._pipeline_lock:
            self._stopped = True
            self._pipeline = None
        self._new_frame_event.set()
        if self._infer_task is not None and not self._infer_task.done():
            self._infer_task.cancel()
        if not self._ws_task.done():
            self._ws_task.cancel()
        self._codec_executor.shutdown(wait=False)


class MediaGatewayClient:
    """HTTP signaling bridge to VisageWeave's Go pion/webrtc/v4 media gateway."""

    def __init__(self, base_url: str | None = None) -> None:
        raw = (base_url if base_url is not None else os.getenv("VISAGEWEAVE_MEDIA_GW_URL", "")).strip()
        self.base_url = raw.rstrip("/")
        self._client = httpx.AsyncClient(timeout=6.0) if self.base_url else None

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def worker_ws_url(self, session_id: str) -> str:
        ws_base = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{ws_base}/gw/sessions/{session_id}/rtp"

    async def is_healthy(self) -> bool:
        if not self._client or not self.base_url:
            return False
        try:
            resp = await self._client.get(f"{self.base_url}/healthz", timeout=1.5)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def handle_offer(
        self,
        session_id: str,
        sdp: str,
        sdp_type: str,
        ice_servers: list[dict[str, Any]],
    ) -> str:
        if not self._client or not self.base_url:
            raise RuntimeError("MediaGatewayClient is not configured")
        resp = await self._client.post(
            f"{self.base_url}/gw/sessions/{session_id}/offer",
            json={"sdp": sdp, "type": sdp_type, "ice_servers": ice_servers},
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data["sdp"])

    async def add_ice_candidate(
        self,
        session_id: str,
        candidate: str,
        sdp_mid: str | None = None,
        sdp_mline_index: int | None = None,
    ) -> bool:
        if not self._client or not self.base_url:
            return False
        resp = await self._client.post(
            f"{self.base_url}/gw/sessions/{session_id}/ice",
            json={
                "candidate": candidate,
                "sdp_mid": sdp_mid,
                "sdp_mline_index": sdp_mline_index,
            },
        )
        return resp.status_code == 200

    async def close_session(self, session_id: str) -> None:
        if not self._client or not self.base_url:
            return
        try:
            await self._client.delete(f"{self.base_url}/gw/sessions/{session_id}")
        except httpx.HTTPError:
            pass

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
