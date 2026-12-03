"""Tests for server file-conversion jobs (Image & Video, no camera required)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from contracts.schemas import ErrorCode, JobState
from packages.face_core.pipeline import FacePipeline
from packages.model_registry import ModelRegistry
from services.api.app import create_app
from services.api.config import Settings
from tests.test_api_and_webrtc import _make_test_jpeg
from tests.test_pipeline_and_queue import FakeAnalyzer, FakeSwapper


def test_image_file_job_end_to_end_and_isolation(tmp_path: Path, monkeypatch) -> None:
    import services.api.app as app_mod

    monkeypatch.setattr(app_mod, "ONNXFaceAnalyzer", lambda _reg: FakeAnalyzer(1))
    cfg = Settings(auth_token="job-token", models_dir=str(tmp_path), max_jobs=1)
    reg = ModelRegistry(models_dir=tmp_path, preferred_backend="cpu")
    app = create_app(
        settings=cfg,
        registry=reg,
        pipeline_factory=lambda: FacePipeline(FakeAnalyzer(1), FakeSwapper()),
    )

    with TestClient(app) as client:
        h_alice = {"Authorization": "Bearer job-token", "X-Client-Id": "alice"}
        h_bob = {"Authorization": "Bearer job-token", "X-Client-Id": "bob"}

        src_res = client.post(
            "/v1/source-assets",
            headers=h_alice,
            files={"file": ("src.jpg", _make_test_jpeg(), "image/jpeg")},
        )
        assert src_res.status_code == 200
        src_id = src_res.json()["asset_id"]

        # Invalid MIME rejected
        bad_tgt = client.post(
            "/v1/target-assets",
            headers=h_alice,
            files={"file": ("bad.txt", b"hello", "text/plain")},
        )
        assert bad_tgt.status_code == 400
        assert bad_tgt.json()["detail"]["error_code"] == ErrorCode.TARGET_INVALID_ASSET.value

        # Valid target image upload (no camera required)
        tgt_res = client.post(
            "/v1/target-assets",
            headers=h_alice,
            files={"file": ("tgt.jpg", _make_test_jpeg(), "image/jpeg")},
        )
        assert tgt_res.status_code == 200
        tgt_id = tgt_res.json()["target_asset_id"]

        # Consent required
        no_con = client.post(
            "/v1/jobs",
            headers=h_alice,
            json={"source_asset_id": src_id, "target_asset_id": tgt_id, "consent_acknowledged": False},
        )
        assert no_con.status_code == 400

        # Submit job with idempotency key
        job_res = client.post(
            "/v1/jobs",
            headers=h_alice,
            json={
                "source_asset_id": src_id,
                "target_asset_id": tgt_id,
                "consent_acknowledged": True,
                "idempotency_key": "job-idem-1",
            },
        )
        assert job_res.status_code == 200
        jid = job_res.json()["job_id"]

        # Idempotent retry returns same job_id
        job_dup = client.post(
            "/v1/jobs",
            headers=h_alice,
            json={
                "source_asset_id": src_id,
                "target_asset_id": tgt_id,
                "consent_acknowledged": True,
                "idempotency_key": "job-idem-1",
            },
        )
        assert job_dup.json()["job_id"] == jid

        # Bob cannot read Alice's job or output
        assert client.get(f"/v1/jobs/{jid}", headers=h_bob).status_code == 404
        assert client.get(f"/v1/jobs/{jid}/output", headers=h_bob).status_code == 404

        # Poll until completed
        for _ in range(30):
            st = client.get(f"/v1/jobs/{jid}", headers=h_alice).json()
            if st["state"] == JobState.COMPLETED.value:
                break
            time.sleep(0.05)
        assert st["state"] == JobState.COMPLETED.value
        assert st["output_ready"] is True

        # Download and verify FakeSwapper output pixel
        out_res = client.get(f"/v1/jobs/{jid}/output", headers=h_alice)
        assert out_res.status_code == 200
        arr = np.frombuffer(out_res.content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        assert img is not None
        assert img[2, 2, 1] == 255


def test_video_with_audio_file_job_preserves_audio(tmp_path: Path, monkeypatch) -> None:
    """Regression: PyAV 19.0.2 Packet.rescale_ts(time_base) must not crash on MP4 with AAC audio."""
    import av

    from packages.face_core.offline import process_video_file

    # Synthesize a tiny 6-frame H.264 + AAC MP4 file
    mp4_in = tmp_path / "sample_av.mp4"
    with av.open(str(mp4_in), mode="w") as container:
        vstream = container.add_stream("h264", rate=15)
        vstream.width = 64
        vstream.height = 64
        vstream.pix_fmt = "yuv420p"
        astream = container.add_stream("aac", rate=44100)
        astream.layout = "mono"
        for i in range(6):
            vf = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), 120, dtype=np.uint8), format="bgr24"
            )
            vf.pts = i
            for pkt in vstream.encode(vf):
                container.mux(pkt)
        for i in range(4):
            samples = np.zeros((1, 1024), dtype=np.float32)
            af = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            af.sample_rate = 44100
            af.pts = i * 1024
            for pkt in astream.encode(af):
                container.mux(pkt)
        for pkt in vstream.encode():
            container.mux(pkt)
        for pkt in astream.encode():
            container.mux(pkt)

    # 1) Offline video path
    out_offline = tmp_path / "out_offline.mp4"
    pipe = FacePipeline(FakeAnalyzer(1), FakeSwapper())
    src_img = tmp_path / "src.jpg"
    cv2.imwrite(str(src_img), np.full((64, 64, 3), 128, dtype=np.uint8))
    summary = process_video_file(pipe, src_img, mp4_in, out_offline)
    assert summary["processed_frames"] >= 6
    assert summary["audio_preserved"] is True
    with av.open(str(out_offline)) as check_c:
        assert len(check_c.streams.video) == 1
        assert len(check_c.streams.audio) == 1

    # 2) Server JobManager API path
    import services.api.app as app_mod

    monkeypatch.setattr(app_mod, "ONNXFaceAnalyzer", lambda _reg: FakeAnalyzer(1))
    cfg = Settings(auth_token="job-token", models_dir=str(tmp_path / "srv"), max_jobs=2)
    reg = ModelRegistry(models_dir=tmp_path / "srv", preferred_backend="cpu")
    app = create_app(
        settings=cfg,
        registry=reg,
        pipeline_factory=lambda: FacePipeline(FakeAnalyzer(1), FakeSwapper()),
    )

    with TestClient(app) as client:
        h = {"Authorization": "Bearer job-token", "X-Client-Id": "alice"}
        src_id = client.post(
            "/v1/source-assets",
            headers=h,
            files={"file": ("src.jpg", _make_test_jpeg(), "image/jpeg")},
        ).json()["asset_id"]
        tgt_id = client.post(
            "/v1/target-assets",
            headers=h,
            files={"file": ("clip.mp4", mp4_in.read_bytes(), "video/mp4")},
        ).json()["target_asset_id"]
        jid = client.post(
            "/v1/jobs",
            headers=h,
            json={
                "source_asset_id": src_id,
                "target_asset_id": tgt_id,
                "consent_acknowledged": True,
            },
        ).json()["job_id"]
        st = {}
        for _ in range(60):
            st = client.get(f"/v1/jobs/{jid}", headers=h).json()
            if st["state"] in (JobState.COMPLETED.value, JobState.FAILED.value):
                break
            time.sleep(0.05)
        assert st.get("state") == JobState.COMPLETED.value, f"Job failed: {st}"
        out_res = client.get(f"/v1/jobs/{jid}/output", headers=h)
        assert out_res.status_code == 200
        out_srv = tmp_path / "out_srv.mp4"
        out_srv.write_bytes(out_res.content)
        with av.open(str(out_srv)) as check_srv:
            assert len(check_srv.streams.video) == 1
            assert len(check_srv.streams.audio) == 1
