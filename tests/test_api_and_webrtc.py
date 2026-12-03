"""Contract, auth isolation, consent, and WebRTC signaling tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from contracts.schemas import ErrorCode, SessionState
from packages.face_core.pipeline import FacePipeline
from packages.model_registry import ModelRegistry
from services.api.app import create_app
from services.api.config import Settings
from tests.test_pipeline_and_queue import FakeAnalyzer, FakeSwapper


def _make_test_jpeg() -> bytes:
    img = np.full((128, 128, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_capabilities_and_auth_and_consent(tmp_path: Path, monkeypatch) -> None:
    # Patch ONNXFaceAnalyzer in app so upload works without real ONNX files
    import services.api.app as app_mod

    monkeypatch.setattr(app_mod, "ONNXFaceAnalyzer", lambda _reg: FakeAnalyzer(1))

    cfg = Settings(
        auth_token="test-secret-token",
        models_dir=str(tmp_path),
        max_sessions=1,
    )
    reg = ModelRegistry(models_dir=tmp_path, preferred_backend="cpu")
    app = create_app(
        settings=cfg,
        registry=reg,
        pipeline_factory=lambda: FacePipeline(FakeAnalyzer(1), FakeSwapper()),
    )

    with TestClient(app) as client:
        caps = client.get("/v1/capabilities")
        assert caps.status_code == 200
        data = caps.json()
        assert data["protocol_version"] == "1.0.0"
        assert data["models_ready"] is False

        # Unauthorized upload rejected
        unauth = client.post(
            "/v1/source-assets",
            files={"file": ("face.jpg", _make_test_jpeg(), "image/jpeg")},
        )
        assert unauth.status_code == 401

        # Authorized upload by Tenant A
        up = client.post(
            "/v1/source-assets",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            files={"file": ("face.jpg", _make_test_jpeg(), "image/jpeg")},
        )
        assert up.status_code == 200
        asset_id = up.json()["asset_id"]

        # Missing consent rejected
        no_consent = client.post(
            "/v1/sessions",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            json={"asset_id": asset_id, "consent_acknowledged": False},
        )
        assert no_consent.status_code == 400
        assert no_consent.json()["detail"]["error_code"] == ErrorCode.CONSENT_REQUIRED.value

        # Tenant B cannot use Tenant A's asset
        cross = client.post(
            "/v1/sessions",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "bob"},
            json={"asset_id": asset_id, "consent_acknowledged": True},
        )
        assert cross.status_code == 404

        # Tenant A creates session with idempotency key
        s1 = client.post(
            "/v1/sessions",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            json={
                "asset_id": asset_id,
                "consent_acknowledged": True,
                "idempotency_key": "idem-1",
            },
        )
        assert s1.status_code == 200
        sid = s1.json()["session_id"]
        stoken = s1.json()["session_token"]

        s1_dup = client.post(
            "/v1/sessions",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            json={
                "asset_id": asset_id,
                "consent_acknowledged": True,
                "idempotency_key": "idem-1",
            },
        )
        assert s1_dup.json()["session_id"] == sid

        # Server full check (max_sessions=1)
        s_full = client.post(
            "/v1/sessions",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            json={"asset_id": asset_id, "consent_acknowledged": True},
        )
        assert s_full.status_code == 429
        assert s_full.json()["detail"]["error_code"] == ErrorCode.SERVER_FULL.value

        # Wrong session token cannot read session
        bad_get = client.get(f"/v1/sessions/{sid}", headers={"Authorization": "Bearer wrong"})
        assert bad_get.status_code == 401

        # PATCH config bumps config_generation
        patched = client.patch(
            f"/v1/sessions/{sid}/config",
            headers={"Authorization": f"Bearer {stoken}"},
            json={"paused": True, "quality": "720p24"},
        )
        assert patched.status_code == 200
        assert patched.json()["config_generation"] == 2
        assert patched.json()["paused"] is True

        # Idempotent DELETE stops session and frees capacity
        stopped = client.delete(
            f"/v1/sessions/{sid}",
            headers={"Authorization": f"Bearer {stoken}"},
        )
        assert stopped.status_code == 200
        assert stopped.json()["state"] == SessionState.STOPPED.value

        # Multi-source identity fusion endpoint (/v1/source-assets/blend)
        blend = client.post(
            "/v1/source-assets/blend",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            files=[
                ("files", ("f1.jpg", _make_test_jpeg(), "image/jpeg")),
                ("files", ("f2.jpg", _make_test_jpeg(), "image/jpeg")),
            ],
        )
        assert blend.status_code == 200
        blend_data = blend.json()
        assert blend_data["face_count"] == 1
        assert blend_data["selected_face_index"] == 0
        assert blend_data["input_count"] == 2
        assert blend_data["fused_count"] == 2
        assert blend_data["skipped_count"] == 0

        # Blend with all-corrupt images returns 400 SOURCE_INVALID_ASSET
        bad_blend = client.post(
            "/v1/source-assets/blend",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            files=[("files", ("bad.jpg", b"not-a-jpeg", "image/jpeg"))],
        )
        assert bad_blend.status_code == 400
        assert bad_blend.json()["detail"]["error_code"] == ErrorCode.SOURCE_INVALID_ASSET.value

        s_blend = client.post(
            "/v1/sessions",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            json={"asset_id": blend_data["asset_id"], "consent_acknowledged": True},
        )
        assert s_blend.status_code == 200
        assert s_blend.json()["quality"] == "480p30"
        client.delete(
            f"/v1/sessions/{s_blend.json()['session_id']}",
            headers={"Authorization": f"Bearer {s_blend.json()['session_token']}"},
        )


def test_source_embedding_and_mobile_models_vwpkg(tmp_path: Path, monkeypatch) -> None:
    import struct

    import services.api.app as app_mod

    monkeypatch.setattr(app_mod, "ONNXFaceAnalyzer", lambda _reg: FakeAnalyzer(1))

    # Create a tiny synthetic .mlmodelc directory to test .vwpkg packing & streaming
    compiled_dir = tmp_path / "coreml" / "compiled" / "det_10g_fp16.mlmodelc"
    (compiled_dir / "weights").mkdir(parents=True)
    (compiled_dir / "model.mil").write_bytes(b"mil-header")
    (compiled_dir / "weights" / "weight.bin").write_bytes(b"\x01\x02\x03\x04")

    cfg = Settings(
        auth_token="test-secret-token",
        models_dir=str(tmp_path),
        max_sessions=1,
    )
    reg = ModelRegistry(models_dir=tmp_path, preferred_backend="cpu")
    app = create_app(
        settings=cfg,
        registry=reg,
        pipeline_factory=lambda: FacePipeline(FakeAnalyzer(1), FakeSwapper()),
    )

    with TestClient(app) as client:
        up = client.post(
            "/v1/source-assets",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
            files={"file": ("face.jpg", _make_test_jpeg(), "image/jpeg")},
        )
        assert up.status_code == 200
        asset_id = up.json()["asset_id"]

        # Cross-tenant embedding access rejected
        cross = client.get(
            f"/v1/source-assets/{asset_id}/embedding",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "bob"},
        )
        assert cross.status_code == 404

        # Owner embedding access returns 512-dim vector
        emb = client.get(
            f"/v1/source-assets/{asset_id}/embedding",
            headers={"Authorization": "Bearer test-secret-token", "X-Client-Id": "alice"},
        )
        assert emb.status_code == 200
        emb_data = emb.json()
        assert emb_data["asset_id"] == asset_id
        assert emb_data["selected_face_index"] == 0
        assert len(emb_data["embedding"]) == 512

        # List mobile models
        listed = client.get(
            "/v1/mobile-models",
            headers={"Authorization": "Bearer test-secret-token"},
        )
        assert listed.status_code == 200
        assert listed.json()["format"] == "vwpkg"
        models = listed.json()["models"]
        assert len(models) == 1
        assert models[0]["name"] == "det_10g_fp16"
        assert models[0]["size_bytes"] > 8

        # Download and verify .vwpkg binary framing
        dl = client.get(
            "/v1/mobile-models/det_10g_fp16",
            headers={"Authorization": "Bearer test-secret-token"},
        )
        assert dl.status_code == 200
        payload = dl.content
        assert payload[:4] == b"VWPK"
        (file_count,) = struct.unpack("<I", payload[4:8])
        assert file_count == 2
        off = 8
        unpacked: dict[str, bytes] = {}
        for _ in range(file_count):
            (path_len,) = struct.unpack("<I", payload[off : off + 4])
            off += 4
            rel = payload[off : off + path_len].decode("utf-8")
            off += path_len
            (data_len,) = struct.unpack("<Q", payload[off : off + 8])
            off += 8
            unpacked[rel] = payload[off : off + data_len]
            off += data_len
        assert unpacked == {
            "model.mil": b"mil-header",
            "weights/weight.bin": b"\x01\x02\x03\x04",
        }

        # Android ONNX mobile model delivery
        (tmp_path / "det_10g.onnx").write_bytes(b"fake-onnx-det")
        listed_android = client.get(
            "/v1/mobile-models?platform=android",
            headers={"Authorization": "Bearer test-secret-token"},
        )
        assert listed_android.status_code == 200
        assert listed_android.json()["format"] == "onnx"
        assert len(listed_android.json()["models"]) == 1
        assert listed_android.json()["models"][0]["name"] == "det_10g"
        dl_onnx = client.get(
            "/v1/mobile-models/onnx/det_10g",
            headers={"Authorization": "Bearer test-secret-token"},
        )
        assert dl_onnx.status_code == 200
        assert dl_onnx.content == b"fake-onnx-det"
        disallowed = client.get(
            "/v1/mobile-models/onnx/gfpgan_1.4",
            headers={"Authorization": "Bearer test-secret-token"},
        )
        assert disallowed.status_code == 404

