"""End-to-end WebRTC bidirectional media loopback test with aiortc."""

from __future__ import annotations

import asyncio
import fractions
from pathlib import Path

import av
import httpx
import numpy as np
import pytest
from aiortc import MediaStreamError, MediaStreamTrack, RTCPeerConnection, RTCSessionDescription

from packages.face_core.pipeline import FacePipeline
from packages.model_registry import ModelRegistry
from services.api.app import create_app
from services.api.config import Settings
from tests.test_api_and_webrtc import _make_test_jpeg
from tests.test_pipeline_and_queue import FakeAnalyzer, FakeSwapper


class SyntheticVideoTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self) -> None:
        super().__init__()
        self._pts = 0

    async def recv(self) -> av.VideoFrame:
        await asyncio.sleep(0.03)
        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, 30)
        self._pts += 1
        return frame


@pytest.mark.asyncio
async def test_webrtc_bidirectional_media_loopback(tmp_path: Path, monkeypatch) -> None:
    import services.api.app as app_mod

    monkeypatch.setattr(app_mod, "ONNXFaceAnalyzer", lambda _reg: FakeAnalyzer(1))
    cfg = Settings(auth_token="rtc-token", models_dir=str(tmp_path), max_sessions=2, stun_urls="")
    reg = ModelRegistry(models_dir=tmp_path, preferred_backend="cpu")
    app = create_app(
        settings=cfg,
        registry=reg,
        pipeline_factory=lambda: FacePipeline(FakeAnalyzer(1), FakeSwapper()),
    )

    lifespan = app.router.lifespan_context
    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            up = await client.post(
                "/v1/source-assets",
                headers={"Authorization": "Bearer rtc-token"},
                files={"file": ("face.jpg", _make_test_jpeg(), "image/jpeg")},
            )
            assert up.status_code == 200
            asset_id = up.json()["asset_id"]

            ses = await client.post(
                "/v1/sessions",
                headers={"Authorization": "Bearer rtc-token"},
                json={"asset_id": asset_id, "consent_acknowledged": True},
            )
            assert ses.status_code == 200
            sid = ses.json()["session_id"]
            stoken = ses.json()["session_token"]

            pc = RTCPeerConnection()
            received_frames: list[np.ndarray] = []
            got_frame = asyncio.Event()

            @pc.on("track")
            def on_track(track: MediaStreamTrack) -> None:
                async def _drain() -> None:
                    try:
                        for _ in range(3):
                            f = await asyncio.wait_for(track.recv(), timeout=5.0)
                            convert = getattr(f, "to_ndarray", None)
                            if not callable(convert):
                                continue
                            array = convert(format="bgr24")
                            if isinstance(array, np.ndarray):
                                received_frames.append(array)
                                got_frame.set()
                    except (MediaStreamError, TimeoutError, asyncio.CancelledError):
                        pass

                asyncio.create_task(_drain())

            pc.addTrack(SyntheticVideoTrack())
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)

            off_res = await client.post(
                f"/v1/sessions/{sid}/offer",
                headers={"Authorization": f"Bearer {stoken}"},
                json={"sdp": pc.localDescription.sdp, "type": "offer"},
            )
            assert off_res.status_code == 200
            ans = off_res.json()
            await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type="answer"))

            await asyncio.wait_for(got_frame.wait(), timeout=8.0)
            assert len(received_frames) >= 1
            # FakeSwapper paints top-left 10x10 green (0, 255, 0)
            top_left = received_frames[0][2, 2]
            assert top_left[1] > 180 and top_left[0] < 80

            await pc.close()
            del_res = await client.delete(
                f"/v1/sessions/{sid}", headers={"Authorization": f"Bearer {stoken}"}
            )
            assert del_res.status_code == 200
