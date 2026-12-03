"""Desktop WebRTC client bridge running aiortc on a dedicated asyncio thread."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import fractions
import mimetypes
import threading
from collections.abc import Callable
from pathlib import Path

import av
import cv2
import httpx
import numpy as np
from aiortc import MediaStreamError, MediaStreamTrack, RTCPeerConnection, RTCSessionDescription

from contracts.schemas import PROTOCOL_VERSION

from .camera import SingleOwnerCamera


class _CameraVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, camera: SingleOwnerCamera, fps: int = 15) -> None:
        super().__init__()
        self._camera = camera
        self._fps = max(1, fps)
        self._pts = 0

    async def recv(self) -> av.VideoFrame:
        await asyncio.sleep(1.0 / self._fps)
        bgr, _ts = self._camera.read_latest()
        if bgr is None:
            bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, self._fps)
        self._pts += 1
        return frame


class DesktopWebRTCClient:
    """Manages server API session + bidirectional WebRTC in a background event loop."""

    def __init__(
        self,
        camera: SingleOwnerCamera,
        on_remote_frame: Callable[[np.ndarray], None],
        on_status: Callable[[str], None],
        on_error: Callable[[str], None],
        on_stopped: Callable[[], None] | None = None,
    ) -> None:
        self.camera = camera
        self.on_remote_frame = on_remote_frame
        self.on_status = on_status
        self.on_error = on_error
        self.on_stopped = on_stopped

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        self._pc: RTCPeerConnection | None = None
        self._session_id: str | None = None
        self._session_token: str | None = None
        self._server_url: str = ""
        self._recv_task: asyncio.Task | None = None
        self._epoch: int = 0
        self._pending_hot_swap: tuple[list[str], str] | None = None

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def start(
        self,
        *,
        server_url: str,
        api_token: str,
        source_image_path: str | list[str],
        quality: str,
        fps: int,
        enhance_strength: float = 0.35,
        color_match: bool = True,
        mouth_mask: bool = False,
        swap_opacity: float = 1.0,
        detect_interval: int = 1,
        color_match_mode: str = "lab",
        mask_blur: float = 0.3,
        face_scale: float = 1.0,
        target_face_policy: str = "largest",
        use_occluder: bool = True,
    ) -> None:
        self._epoch += 1
        epoch = self._epoch
        source_paths = [source_image_path] if isinstance(source_image_path, str) else list(source_image_path)[:6]
        asyncio.run_coroutine_threadsafe(
            self._start_async(
                epoch,
                server_url,
                api_token,
                source_paths,
                quality,
                fps,
                enhance_strength,
                color_match,
                mouth_mask,
                swap_opacity,
                detect_interval,
                color_match_mode,
                mask_blur,
                face_scale,
                target_face_policy,
                use_occluder,
            ),
            self._loop,
        )

    @staticmethod
    def _encode_portrait_for_upload(path: Path, max_dim: int = 1280, quality: int = 85) -> tuple[str, bytes, str]:
        img = cv2.imread(str(path))
        if img is None:
            mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
            return path.name, path.read_bytes(), mime
        h, w = img.shape[:2]
        scale = min(1.0, float(max_dim) / float(max(h, w, 1)))
        if scale < 1.0:
            img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            return f"{path.stem}.jpg", buf.tobytes(), "image/jpeg"
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        return path.name, path.read_bytes(), mime

    @classmethod
    async def _upload_sources(
        cls,
        client: httpx.AsyncClient,
        base: str,
        headers: dict[str, str],
        source_paths: list[str],
    ) -> str:
        if len(source_paths) > 1:
            files_payload: list[tuple[str, tuple[str, bytes, str]]] = []
            for p_str in source_paths[:6]:
                p = Path(p_str)
                fname, data, mime = await asyncio.to_thread(cls._encode_portrait_for_upload, p)
                files_payload.append(("files", (fname, data, mime)))
            up = await client.post(
                f"{base}/v1/source-assets/blend",
                headers=headers,
                files=files_payload,
            )
        else:
            src_p = Path(source_paths[0])
            fname, img_bytes, src_mime = await asyncio.to_thread(cls._encode_portrait_for_upload, src_p)
            up = await client.post(
                f"{base}/v1/source-assets",
                headers=headers,
                files={"file": (fname, img_bytes, src_mime)},
            )
        if up.status_code != 200:
            raise RuntimeError(f"Source upload failed: {up.text}")
        return str(up.json()["asset_id"])

    async def _start_async(
        self,
        epoch: int,
        server_url: str,
        api_token: str,
        source_paths: list[str],
        quality: str,
        fps: int,
        enhance_strength: float,
        color_match: bool,
        mouth_mask: bool,
        swap_opacity: float,
        detect_interval: int,
        color_match_mode: str,
        mask_blur: float,
        face_scale: float,
        target_face_policy: str,
        use_occluder: bool,
    ) -> None:
        pc: RTCPeerConnection | None = None
        created_sid: str | None = None
        created_stok: str | None = None
        base = server_url.rstrip("/")

        async def _cleanup_created_session() -> None:
            if created_sid and created_stok:
                with contextlib.suppress(httpx.HTTPError, OSError):
                    async with httpx.AsyncClient(timeout=5.0) as c:
                        await c.delete(
                            f"{base}/v1/sessions/{created_sid}",
                            headers={"Authorization": f"Bearer {created_stok}"},
                        )
            if self._session_id == created_sid:
                self._session_id = None
                self._session_token = None

        try:
            self._server_url = base
            headers = {"Authorization": f"Bearer {api_token}"}
            async with httpx.AsyncClient(timeout=30.0) as client:
                asset_id = await self._upload_sources(client, base, headers, source_paths)
                if epoch != self._epoch:
                    return

                ses = await client.post(
                    f"{base}/v1/sessions",
                    headers=headers,
                    json={
                        "client_protocol_version": PROTOCOL_VERSION,
                        "asset_id": asset_id,
                        "selected_face_index": 0,
                        "quality": quality,
                        "consent_acknowledged": True,
                        "target_face_policy": target_face_policy,
                        "enhance_strength": enhance_strength,
                        "color_match": color_match,
                        "mouth_mask": mouth_mask,
                        "swap_opacity": swap_opacity,
                        "detect_interval": detect_interval,
                        "color_match_mode": color_match_mode,
                        "mask_blur": mask_blur,
                        "face_scale": face_scale,
                        "use_occluder": use_occluder,
                    },
                )
                if ses.status_code != 200:
                    raise RuntimeError(f"Session create failed: {ses.text}")
                sdata = ses.json()
                sid = sdata["session_id"]
                stok = sdata["session_token"]
                created_sid = sid
                created_stok = stok
                if epoch != self._epoch:
                    await _cleanup_created_session()
                    return
                self._session_id = sid
                self._session_token = stok
                pending_hs = self._pending_hot_swap
                self._pending_hot_swap = None
                if pending_hs is not None:
                    asyncio.create_task(self._hot_swap_async(epoch, pending_hs[0], pending_hs[1]))

                # Fetch server-advertised ice_servers (STUN/TURN) for NAT traversal
                rtc_servers = []
                try:
                    cap_res = await client.get(f"{base}/v1/capabilities")
                    if cap_res.status_code == 200:
                        from aiortc import RTCConfiguration, RTCIceServer

                        for s in cap_res.json().get("ice_servers") or []:
                            urls = s.get("urls")
                            if isinstance(urls, (str, list)) and urls:
                                rtc_servers.append(
                                    RTCIceServer(
                                        urls=urls,
                                        username=s.get("username"),
                                        credential=s.get("credential"),
                                    )
                                )
                        peer = RTCPeerConnection(configuration=RTCConfiguration(iceServers=rtc_servers))
                    else:
                        peer = RTCPeerConnection()
                except (httpx.HTTPError, ValueError):
                    peer = RTCPeerConnection()
                if epoch != self._epoch:
                    await peer.close()
                    await _cleanup_created_session()
                    return
                pc = peer
                self._pc = peer

                @peer.on("track")
                def _on_track(track: MediaStreamTrack) -> None:
                    if track.kind == "video" and epoch == self._epoch:
                        self._recv_task = asyncio.create_task(self._recv_loop(track))

                @peer.on("connectionstatechange")
                def _on_conn_state() -> None:
                    if epoch != self._epoch:
                        return
                    st = peer.connectionState
                    if st in ("failed", "disconnected"):
                        self.on_error(f"WebRTC connection lost ({st})")
                        self._epoch += 1
                        asyncio.create_task(self._stop_async())

                peer.addTrack(_CameraVideoTrack(self.camera, fps=fps))
                offer = await peer.createOffer()
                await peer.setLocalDescription(offer)
                if epoch != self._epoch:
                    await peer.close()
                    await _cleanup_created_session()
                    return

                off_res = await client.post(
                    f"{base}/v1/sessions/{sid}/offer",
                    headers={"Authorization": f"Bearer {stok}"},
                    json={"sdp": peer.localDescription.sdp, "type": "offer"},
                )
                if epoch != self._epoch:
                    await peer.close()
                    await _cleanup_created_session()
                    return
                if off_res.status_code != 200:
                    raise RuntimeError(f"Offer failed: {off_res.text}")
                ans = off_res.json()
                await peer.setRemoteDescription(
                    RTCSessionDescription(sdp=ans["sdp"], type="answer")
                )
                if epoch != self._epoch:
                    await peer.close()
                    await _cleanup_created_session()
                    return
                self.on_status(f"RUNNING ({sdata['active_backend']})")
        except Exception as exc:  # noqa: BLE001 - top-level async WebRTC session fault boundary
            if pc is not None:
                await pc.close()
                if self._pc is pc:
                    self._pc = None
            await _cleanup_created_session()
            if epoch == self._epoch:
                self.on_error(str(exc))
                if self.on_stopped is not None:
                    self.on_stopped()

    async def _recv_loop(self, track: MediaStreamTrack) -> None:
        try:
            while True:
                frame = await track.recv()
                convert = getattr(frame, "to_ndarray", None)
                if not callable(convert):
                    continue
                bgr = convert(format="bgr24")
                if isinstance(bgr, np.ndarray):
                    self.on_remote_frame(bgr)
        except asyncio.CancelledError:
            raise
        except MediaStreamError:
            return

    def hot_swap_source(self, source_image_path: str | list[str], api_token: str) -> None:
        source_paths = [source_image_path] if isinstance(source_image_path, str) else list(source_image_path)[:6]
        if not self._session_id or not self._session_token or not self._server_url:
            self._pending_hot_swap = (source_paths, api_token)
            return
        epoch = self._epoch
        asyncio.run_coroutine_threadsafe(
            self._hot_swap_async(epoch, source_paths, api_token), self._loop
        )

    async def _hot_swap_async(self, epoch: int, source_paths: list[str], api_token: str) -> None:
        sid = self._session_id
        stok = self._session_token
        base = self._server_url
        if not sid or not stok or not base or not source_paths or epoch != self._epoch:
            return
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                asset_id = await self._upload_sources(
                    client, base, {"Authorization": f"Bearer {api_token}"}, source_paths
                )
                if epoch != self._epoch or sid != self._session_id:
                    return
                patch_res = await client.patch(
                    f"{base}/v1/sessions/{sid}/config",
                    headers={"Authorization": f"Bearer {stok}"},
                    json={"asset_id": asset_id, "selected_face_index": 0},
                )
                if patch_res.status_code != 200 and epoch == self._epoch:
                    self.on_error(f"Hot-swap config failed: {patch_res.text}")
        except (httpx.HTTPError, OSError, RuntimeError, ValueError, KeyError) as exc:
            if epoch == self._epoch:
                self.on_error(str(exc))

    def patch_config(self, **kwargs: object) -> None:
        if not self._session_id or not self._session_token or not self._server_url:
            return
        asyncio.run_coroutine_threadsafe(self._patch_async(dict(kwargs)), self._loop)

    async def _patch_async(self, payload: dict[str, object]) -> None:
        if not self._session_id or not self._session_token or not self._server_url:
            return
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.patch(
                    f"{self._server_url}/v1/sessions/{self._session_id}/config",
                    headers={"Authorization": f"Bearer {self._session_token}"},
                    json=payload,
                )
        except (httpx.HTTPError, OSError):
            pass

    def stop(self) -> None:
        self._epoch += 1
        self._pending_hot_swap = None
        if threading.current_thread() is self._thread:
            asyncio.create_task(self._stop_async())
            return
        fut = asyncio.run_coroutine_threadsafe(self._stop_async(), self._loop)
        with contextlib.suppress(TimeoutError, concurrent.futures.CancelledError):
            fut.result(timeout=3.0)

    async def _stop_async(self) -> None:
        if self._recv_task and not self._recv_task.done():
            self._recv_task.cancel()
        if self._pc:
            await self._pc.close()
            self._pc = None
        if self._session_id and self._session_token and self._server_url:
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    await client.delete(
                        f"{self._server_url}/v1/sessions/{self._session_id}",
                        headers={"Authorization": f"Bearer {self._session_token}"},
                    )
            except (httpx.HTTPError, OSError):
                pass
        self._session_id = None
        self._session_token = None
        self.on_status("STOPPED")
        if self.on_stopped is not None:
            self.on_stopped()

    def shutdown(self) -> None:
        self.stop()

        def _stop_loop(*_args: object) -> None:
            self._loop.stop()

        self._loop.call_soon_threadsafe(_stop_loop, ())
