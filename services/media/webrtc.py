"""WebRTC peer connection management for bidirectional video streaming."""

from __future__ import annotations

import asyncio
import concurrent.futures
from collections.abc import Callable
from typing import Any, Literal

import aiortc.codecs.h264 as _h264_codec
import aiortc.codecs.vpx as _vpx_codec
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.sdp import candidate_from_sdp

from contracts.schemas import ErrorCode, SessionState
from packages.face_core.pipeline import FacePipeline

from .gateway_bridge import GatewaySessionWorker, MediaGatewayClient
from .hw_h264 import install_hw_h264_encoder
from .queue import SessionVideoProcessorTrack

# Boost aiortc outgoing H.264 / VP8 bitrates from conservative 0.5-1.0 Mbps defaults
# so fine facial pores, eyelashes, and eye catchlights survive WebRTC compression cleanly.
_h264_codec.MAX_FRAME_RATE = 60
_h264_codec.MIN_BITRATE = 600_000
_h264_codec.DEFAULT_BITRATE = 4_000_000
_h264_codec.MAX_BITRATE = 7_500_000
_vpx_codec.MIN_BITRATE = 600_000
_vpx_codec.DEFAULT_BITRATE = 3_200_000
_vpx_codec.MAX_BITRATE = 6_500_000
ACTIVE_H264_ENCODER = install_hw_h264_encoder()


def _extract_negotiated_video_codec(sdp: str) -> tuple[str, int]:
    """Return the primary negotiated (mime_type, payload_type) from an SDP answer."""
    pt_map: dict[int, str] = {}
    m_order: list[int] = []
    in_video = False
    for raw_line in sdp.splitlines():
        line = raw_line.strip()
        if line.startswith("m="):
            in_video = line.startswith("m=video ")
            if in_video:
                for tok in line.split()[3:]:
                    if tok.isdigit():
                        m_order.append(int(tok))
            continue
        if in_video and line.startswith("a=rtpmap:"):
            rest = line[len("a=rtpmap:") :]
            parts = rest.split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                pt = int(parts[0])
                codec_upper = parts[1].upper()
                if codec_upper.startswith("H264/"):
                    pt_map[pt] = "video/H264"
                elif codec_upper.startswith("VP8/"):
                    pt_map[pt] = "video/VP8"
    for pt in m_order:
        if pt in pt_map:
            return pt_map[pt], pt
    return "video/VP8", 96


class WebRTCSessionManager:
    """Creates and tears down RTCPeerConnections per session."""

    def __init__(
        self,
        ice_servers: list[dict[str, Any]],
        pipeline_factory: Callable[[], FacePipeline],
        max_workers: int = 2,
        active_backend: str = "CPUExecutionProvider",
        active_backend_fn: Callable[[], str] | None = None,
        media_gw_url: str | None = None,
    ) -> None:
        self.ice_servers = ice_servers
        self.pipeline_factory = pipeline_factory
        self.active_backend_fn = active_backend_fn or (lambda: active_backend)
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="vw-infer"
        )
        self._pcs: dict[str, RTCPeerConnection] = {}
        self._tracks: dict[str, SessionVideoProcessorTrack | GatewaySessionWorker] = {}
        self._pending_ice: dict[str, list[tuple[str, str | None, int | None]]] = {}
        self._offer_locks: dict[str, asyncio.Lock] = {}
        self._gw = MediaGatewayClient(media_gw_url)
        self._gw_sessions: set[str] = set()

    def _build_rtc_config(self) -> RTCConfiguration:
        servers = []
        for s in self.ice_servers:
            urls = s.get("urls")
            if isinstance(urls, (str, list)) and urls:
                servers.append(
                    RTCIceServer(
                        urls=urls,
                        username=s.get("username"),
                        credential=s.get("credential"),
                    )
                )
        return RTCConfiguration(iceServers=servers)

    async def handle_offer(
        self,
        session_id: str,
        sdp: str,
        sdp_type: str,
        initial_config: dict[str, Any],
        on_state_change: Callable[[SessionState, ErrorCode | None, str | None], None],
        on_event: Callable[[dict[str, Any]], None],
        config_provider: Callable[[], dict[str, Any]] | None = None,
    ) -> str:
        lock = self._offer_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if self._gw.enabled and await self._gw.is_healthy():
                await self.close_session(session_id, clear_pending_ice=False)
                ans_sdp = await self._gw.handle_offer(session_id, sdp, sdp_type, self.ice_servers)
                self._gw_sessions.add(session_id)
                for cand_str, mid, mline in self._pending_ice.pop(session_id, []):
                    await self._gw.add_ice_candidate(session_id, cand_str, mid, mline)
                codec_mime, payload_type = _extract_negotiated_video_codec(ans_sdp)
                worker = GatewaySessionWorker(
                    session_id=session_id,
                    ws_url=self._gw.worker_ws_url(session_id),
                    codec_mime=codec_mime,
                    payload_type=payload_type,
                    pipeline_factory=self.pipeline_factory,
                    executor=self.executor,
                    on_event=on_event,
                    active_backend_fn=self.active_backend_fn,
                )
                cfg = config_provider() if config_provider is not None else initial_config
                raw_policy = cfg.get("target_face_policy", "largest")
                target_policy: Literal["largest", "reject_multi", "all"] = (
                    raw_policy if raw_policy in ("reject_multi", "all") else "largest"
                )
                worker.update_config(
                    generation=cfg.get("config_generation", 1),
                    source_embedding=cfg.get("source_embedding"),
                    paused=cfg.get("paused", False),
                    target_policy=target_policy,
                    max_width=cfg.get("max_width"),
                    target_fps=cfg.get("target_fps"),
                    enhance_strength=cfg.get("enhance_strength"),
                    color_match=cfg.get("color_match"),
                    color_match_mode=cfg.get("color_match_mode"),
                    mouth_mask=cfg.get("mouth_mask"),
                    swap_opacity=cfg.get("swap_opacity"),
                    detect_interval=cfg.get("detect_interval", 2),
                    mask_blur=cfg.get("mask_blur"),
                    face_scale=cfg.get("face_scale"),
                    use_occluder=cfg.get("use_occluder"),
                )
                self._tracks[session_id] = worker
                on_state_change(SessionState.RUNNING, None, None)
                return ans_sdp
            # Close any prior peer connection for this session (preserve early Trickle ICE candidates)
            await self.close_session(session_id, clear_pending_ice=False)

            pc = RTCPeerConnection(configuration=self._build_rtc_config())
            self._pcs[session_id] = pc
            disconnect_task: asyncio.Task[None] | None = None

            @pc.on("connectionstatechange")
            async def _on_conn_state() -> None:
                nonlocal disconnect_task
                if self._pcs.get(session_id) is not pc:
                    return
                st = pc.connectionState
                if st == "connected":
                    if disconnect_task is not None:
                        disconnect_task.cancel()
                        disconnect_task = None
                    on_state_change(SessionState.RUNNING, None, None)
                elif st == "disconnected":
                    # Grace window for transient Wi-Fi/cellular hiccups before releasing server slot
                    if disconnect_task is None:
                        async def _grace_close() -> None:
                            await asyncio.sleep(15.0)
                            if self._pcs.get(session_id) is pc and pc.connectionState == "disconnected":
                                on_state_change(
                                    SessionState.STOPPED,
                                    ErrorCode.ICE_FAILED,
                                    "WebRTC connection disconnected",
                                )
                                await self.close_session(session_id)

                        disconnect_task = asyncio.create_task(_grace_close())
                elif st == "failed":
                    if disconnect_task is not None:
                        disconnect_task.cancel()
                        disconnect_task = None
                    on_state_change(
                        SessionState.FAILED,
                        ErrorCode.ICE_FAILED,
                        "WebRTC ICE connection failed",
                    )
                    await self.close_session(session_id)
                elif st == "closed":
                    if disconnect_task is not None:
                        disconnect_task.cancel()
                        disconnect_task = None
                    on_state_change(SessionState.STOPPED, None, None)
                    await self.close_session(session_id)

            @pc.on("track")
            def _on_track(track) -> None:
                if track.kind != "video":
                    return
                old_track = self._tracks.pop(session_id, None)
                if old_track is not None:
                    old_track.stop()
                proc_track = SessionVideoProcessorTrack(
                    session_id=session_id,
                    remote_track=track,
                    pipeline_factory=self.pipeline_factory,
                    executor=self.executor,
                    on_event=on_event,
                    active_backend_fn=self.active_backend_fn,
                )
                cfg = config_provider() if config_provider is not None else initial_config
                raw_policy = cfg.get("target_face_policy", "largest")
                target_policy: Literal["largest", "reject_multi", "all"] = (
                    raw_policy if raw_policy in ("reject_multi", "all") else "largest"
                )
                proc_track.update_config(
                    generation=cfg.get("config_generation", 1),
                    source_embedding=cfg.get("source_embedding"),
                    paused=cfg.get("paused", False),
                    target_policy=target_policy,
                    max_width=cfg.get("max_width"),
                    target_fps=cfg.get("target_fps"),
                    enhance_strength=cfg.get("enhance_strength"),
                    color_match=cfg.get("color_match"),
                    color_match_mode=cfg.get("color_match_mode"),
                    mouth_mask=cfg.get("mouth_mask"),
                    swap_opacity=cfg.get("swap_opacity"),
                    detect_interval=cfg.get("detect_interval", 1),
                    mask_blur=cfg.get("mask_blur"),
                    face_scale=cfg.get("face_scale"),
                    use_occluder=cfg.get("use_occluder"),
                )
                self._tracks[session_id] = proc_track
                pc.addTrack(proc_track)

            try:
                offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
                await pc.setRemoteDescription(offer)
                # Flush any Trickle ICE candidates that arrived before /offer completed
                pending = self._pending_ice.pop(session_id, [])
                for cand_str, mid, mline in pending:
                    try:
                        raw = cand_str.removeprefix("candidate:")
                        cand = candidate_from_sdp(raw)
                        cand.sdpMid = mid
                        cand.sdpMLineIndex = mline
                        await pc.addIceCandidate(cand)
                    except ValueError:
                        continue
                answer = await pc.createAnswer()
                await pc.setLocalDescription(answer)
                return pc.localDescription.sdp
            except Exception:
                if self._pcs.get(session_id) is pc:
                    await self.close_session(session_id)
                raise

    async def add_ice_candidate(
        self,
        session_id: str,
        candidate_str: str,
        sdp_mid: str | None,
        sdp_mline_index: int | None,
    ) -> bool:
        if not candidate_str:
            return True
        if session_id in self._gw_sessions:
            return await self._gw.add_ice_candidate(session_id, candidate_str, sdp_mid, sdp_mline_index)
        pc = self._pcs.get(session_id)
        if pc is None or pc.remoteDescription is None:
            buf = self._pending_ice.setdefault(session_id, [])
            if len(buf) < 64:
                buf.append((candidate_str, sdp_mid, sdp_mline_index))
            return True
        raw = candidate_str.removeprefix("candidate:")
        try:
            cand = candidate_from_sdp(raw)
        except ValueError:
            return False
        cand.sdpMid = sdp_mid
        cand.sdpMLineIndex = sdp_mline_index
        await pc.addIceCandidate(cand)
        return True

    def get_track(self, session_id: str) -> SessionVideoProcessorTrack | GatewaySessionWorker | None:
        return self._tracks.get(session_id)

    async def close_session(self, session_id: str, *, clear_pending_ice: bool = True) -> None:
        if clear_pending_ice:
            self._pending_ice.pop(session_id, None)
        if session_id in self._gw_sessions:
            self._gw_sessions.discard(session_id)
            await self._gw.close_session(session_id)
        track = self._tracks.pop(session_id, None)
        if track is not None:
            track.stop()
        pc = self._pcs.pop(session_id, None)
        if pc is not None:
            await pc.close()

    async def shutdown(self) -> None:
        for sid in list(self._pcs.keys()) + list(self._gw_sessions):
            await self.close_session(sid)
        await self._gw.aclose()
        self.executor.shutdown(wait=False)
