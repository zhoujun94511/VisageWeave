"""FastAPI control plane for VisageWeave."""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import secrets
import threading
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from contracts.schemas import (
    PROTOCOL_VERSION,
    QUALITY_PRESET_SPECS,
    AnswerResponse,
    CapabilitiesResponse,
    CreateJobRequest,
    CreateSessionRequest,
    CreateSessionResponse,
    ErrorCode,
    FaceBox,
    IceCandidateRequest,
    JobState,
    JobStatusResponse,
    OfferRequest,
    QualityPreset,
    SessionMetrics,
    SessionState,
    SessionStatusResponse,
    SourceAssetResponse,
    TargetAssetResponse,
    UpdateSessionConfigRequest,
)
from packages.face_core.arcface import average_embeddings
from packages.face_core.pipeline import FacePipeline, ONNXFaceAnalyzer
from packages.face_core.types import ProcessorOptions
from packages.model_registry import BackendIncompatibleError, ModelMissingError, ModelRegistry
from services.media.webrtc import WebRTCSessionManager

from .config import Settings
from .jobs import JobManager, TargetAssetStore
from .store import SessionRecord, SessionStore, SourceAssetStore


def _error_detail(code: ErrorCode, message: str) -> dict[str, str]:
    return {"error_code": code.value, "message": message}


def _extract_bearer(authorization: str | None, x_api_key: str | None = None) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    if x_api_key:
        return x_api_key.strip()
    return ""


def _owner_hash(token: str, tenant_id: str | None = None) -> str:
    raw = f"{token}:{tenant_id or 'default'}".encode()
    return hashlib.sha256(raw).hexdigest()


def create_app(
    settings: Settings | None = None,
    registry: ModelRegistry | None = None,
    pipeline_factory: Any = None,
) -> FastAPI:
    cfg = settings or Settings()
    import os

    if cfg.macos_coreml_strategy:
        os.environ["VISAGEWEAVE_MACOS_COREML_STRATEGY"] = cfg.macos_coreml_strategy
    if cfg.execution_provider:
        os.environ["VISAGEWEAVE_EXECUTION_PROVIDER"] = cfg.execution_provider
    reg = registry or ModelRegistry(
        models_dir=cfg.models_dir, preferred_backend=cfg.execution_provider
    )
    asset_store = SourceAssetStore(ttl_seconds=cfg.source_ttl_seconds)
    target_store = TargetAssetStore(ttl_seconds=cfg.source_ttl_seconds)
    session_store = SessionStore(max_sessions=cfg.max_sessions)

    def default_file_pipeline_factory() -> FacePipeline:
        return FacePipeline.from_registry(reg, prefer_fast_enhancer=False, live_mode=False)

    def default_live_pipeline_factory() -> FacePipeline:
        return FacePipeline.from_registry(reg, prefer_fast_enhancer=True, live_mode=True)

    job_mgr = JobManager(
        max_jobs=cfg.max_jobs,
        ttl_seconds=cfg.source_ttl_seconds,
        pipeline_factory=pipeline_factory or default_file_pipeline_factory,
        active_backend_fn=lambda: reg.active_backend,
    )
    webrtc_mgr = WebRTCSessionManager(
        ice_servers=cfg.build_ice_servers(),
        pipeline_factory=pipeline_factory or default_live_pipeline_factory,
        max_workers=max(1, cfg.max_sessions),
        active_backend_fn=lambda: reg.active_backend,
        media_gw_url=cfg.media_gw_url,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()

        async def _reaper() -> None:
            while not stop_event.is_set():
                asset_store.cleanup_expired()
                target_store.cleanup_expired(protected_ids=job_mgr.active_target_ids())
                job_mgr.cleanup_expired()
                evicted = session_store.cleanup_stopped()
                for ev_sid in evicted:
                    with suppress(Exception):
                        await webrtc_mgr.close_session(ev_sid)
                if (
                    reg.loaded_session_count > 0
                    and session_store.active_count() == 0
                    and job_mgr.active_count() == 0
                    and reg.last_used_mono > 0
                    and (time.monotonic() - reg.last_used_mono) > 300.0
                ):
                    await asyncio.to_thread(reg.unload_all)
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=30.0)

        reaper_task = asyncio.create_task(_reaper())
        try:
            yield
        finally:
            stop_event.set()
            reaper_task.cancel()
            await webrtc_mgr.shutdown()
            job_mgr.shutdown()
            target_store.shutdown()
            reg.unload_all()

    app = FastAPI(title="VisageWeave Control & Media API", version=PROTOCOL_VERSION, lifespan=lifespan)

    origins = [o.strip() for o in cfg.allowed_origins.split(",") if o.strip()]
    allow_all_origins = not origins or "*" in origins
    app.add_middleware(
        cast(Any, CORSMiddleware),
        allow_origins=["*"] if allow_all_origins else origins,
        allow_credentials=not allow_all_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def _read_upload_limited(upload: UploadFile, max_bytes: int, err_code: ErrorCode, label: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        chunk_size = 1024 * 1024
        while True:
            chunk = await upload.read(chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=_error_detail(err_code, f"{label} exceeds max upload size ({max_bytes} bytes)"),
                )
            chunks.append(chunk)
        if total == 0:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(err_code, f"{label} is empty"),
            )
        return b"".join(chunks)

    def require_api_auth(
        authorization: str | None = Header(default=None),
        x_api_key: str | None = Header(default=None),
        x_client_id: str | None = Header(default=None),
    ) -> str:
        token = _extract_bearer(authorization, x_api_key)
        if not token or not secrets.compare_digest(token, cfg.auth_token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=_error_detail(ErrorCode.UNAUTHORIZED, "Invalid or missing API token"),
            )
        return _owner_hash(token, x_client_id)

    def require_session_auth(
        session_id: str,
        authorization: str | None = Header(default=None),
    ) -> SessionRecord:
        token = _extract_bearer(authorization)
        rec = session_store.get_authorized(session_id, token)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=_error_detail(ErrorCode.UNAUTHORIZED, "Invalid session or session token"),
            )
        return rec

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        ready = await asyncio.to_thread(reg.models_ready)
        return {
            "status": "ok",
            "protocol_version": PROTOCOL_VERSION,
            "active_sessions": session_store.active_count(),
            "models_ready": ready,
        }

    _REPO_ROOT = Path(__file__).resolve().parents[2]
    _PRESET_DIR = _REPO_ROOT / "assets" / "presets"
    _PRESET_CACHE: list[dict[str, Any]] | None = None

    def _build_presets_payload() -> list[dict[str, Any]]:
        nonlocal _PRESET_CACHE
        if _PRESET_CACHE is not None:
            return _PRESET_CACHE
        import base64
        import re

        import cv2

        items: list[dict[str, Any]] = []
        if _PRESET_DIR.is_dir():
            def _nat_key(item_path: Path) -> list[int | str]:
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", item_path.name)]

            for p in sorted(_PRESET_DIR.iterdir(), key=_nat_key):
                if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                    continue
                thumb_b64 = ""
                img = cv2.imread(str(p))
                if img is not None:
                    h, w = img.shape[:2]
                    scale = 160.0 / max(h, w, 1)
                    tw, th = max(16, int(w * scale)), max(16, int(h * scale))
                    small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
                    ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok:
                        thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                items.append({"name": p.name, "url": f"/v1/presets/{p.name}", "thumb": thumb_b64})
        _PRESET_CACHE = items
        return items

    @app.get("/v1/presets")
    async def list_presets() -> dict[str, Any]:
        items = _build_presets_payload()
        default_sources = [it for it in items if it["name"].startswith("source")]
        default_targets = [it for it in items if it["name"].startswith("target")]
        def_src = next((it for it in default_sources if it["name"] == "source_02.webp"), None)
        if def_src is None:
            def_src = default_sources[0] if default_sources else (items[0] if items else None)
        def_tgt = default_targets[0] if default_targets else (items[min(1, len(items) - 1)] if items else None)
        return {
            "presets": items,
            "sources": items if items else default_sources,
            "targets": items if items else default_targets,
            "default_source": def_src,
            "default_target": def_tgt,
        }

    @app.get("/v1/presets/{filename}")
    async def get_preset(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if Path(safe_name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise HTTPException(status_code=404, detail="Preset not found")
        target = _PRESET_DIR / safe_name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Preset not found")
        mime_type = mimetypes.guess_type(safe_name)[0] or "image/png"
        return FileResponse(
            path=str(target),
            media_type=mime_type,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/v1/capabilities", response_model=CapabilitiesResponse)
    async def get_capabilities(
        authorization: str | None = Header(default=None),
    ) -> CapabilitiesResponse:
        statuses = await asyncio.to_thread(reg.inspect_all)
        missing = [s.role for s in statuses if not (s.exists and s.valid_onnx)]
        models_info = [
            {
                "name": s.name,
                "role": s.role,
                "ready": s.exists and s.valid_onnx,
                "sha256": s.sha256,
            }
            for s in statuses
        ]
        public_ice = [
            s for s in cfg.build_ice_servers() if not s.get("credential") and not s.get("username")
        ]
        auth_ok: bool | None = None
        if authorization is not None:
            scheme, _, param = authorization.partition(" ")
            auth_ok = (
                scheme.lower() == "bearer"
                and bool(param)
                and secrets.compare_digest(param, cfg.auth_token)
            )
        return CapabilitiesResponse(
            protocol_version=PROTOCOL_VERSION,
            available_models=models_info,
            active_backend=reg.active_backend,
            available_backends=reg.get_available_providers(),
            quality_presets=[q.value for q in QualityPreset],
            active_sessions=session_store.active_count(),
            max_sessions=cfg.max_sessions,
            models_ready=len(missing) == 0,
            missing_models=missing,
            ice_servers=public_ice,
            auth_valid=auth_ok,
        )

    @app.post("/v1/source-assets", response_model=SourceAssetResponse)
    async def upload_source_asset(
        file: UploadFile = File(...),
        owner_hash: str = Depends(require_api_auth),
    ) -> SourceAssetResponse:
        mime = (file.content_type or "application/octet-stream").split(";")[0].strip().lower()
        if mime not in ("image/jpeg", "image/jpg", "image/png", "image/webp", "application/octet-stream"):
            raise HTTPException(
                status_code=400,
                detail=_error_detail(ErrorCode.SOURCE_INVALID_ASSET, "Unsupported image MIME type"),
            )
        raw = await _read_upload_limited(
            file, cfg.max_upload_bytes, ErrorCode.SOURCE_INVALID_ASSET, "Source image"
        )

        def _decode_and_analyze() -> tuple[np.ndarray | None, list[Any], dict[int, np.ndarray]]:
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return None, [], {}
            from packages.face_core.pipeline import DML_RUN_LOCK

            analyzer = ONNXFaceAnalyzer(reg)
            if reg.active_backend == "DmlExecutionProvider":
                with DML_RUN_LOCK:
                    det = analyzer.detect(img)
                    embs = {f.index: analyzer.extract_embedding(img, f.kps) for f in det}
            else:
                det = analyzer.detect(img)
                embs = {f.index: analyzer.extract_embedding(img, f.kps) for f in det}
            return img, det, embs

        try:
            img_bgr, detected, embeddings = await asyncio.to_thread(_decode_and_analyze)
        except ModelMissingError as exc:
            raise HTTPException(
                status_code=503,
                detail=_error_detail(ErrorCode.MODEL_MISSING, str(exc)),
            ) from exc
        except BackendIncompatibleError as exc:
            raise HTTPException(
                status_code=503,
                detail=_error_detail(ErrorCode.BACKEND_INCOMPATIBLE, str(exc)),
            ) from exc

        if img_bgr is None:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(ErrorCode.SOURCE_INVALID_ASSET, "Could not decode image"),
            )

        if not detected:
            raise HTTPException(
                status_code=422,
                detail=_error_detail(ErrorCode.SOURCE_NO_FACE, "No face detected in source image"),
            )

        faces: list[FaceBox] = [
            FaceBox(
                index=f.index,
                bbox=[round(float(x), 1) for x in f.bbox],
                score=round(float(f.score), 4),
                landmarks=[[round(float(px), 1), round(float(py), 1)] for px, py in f.kps],
            )
            for f in detected
        ]

        rec = asset_store.put(owner_hash, img_bgr, faces, embeddings)
        return SourceAssetResponse(
            asset_id=rec.asset_id,
            face_count=len(faces),
            faces=faces,
            selected_face_index=0 if len(faces) == 1 else None,
            ttl_seconds=cfg.source_ttl_seconds,
            expires_at=rec.expires_at,
        )

    @app.post("/v1/source-assets/blend", response_model=SourceAssetResponse)
    async def upload_blended_source_assets(
        files: list[UploadFile] = File(...),
        owner_hash: str = Depends(require_api_auth),
    ) -> SourceAssetResponse:
        if not files or len(files) > 6:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(
                    ErrorCode.SOURCE_INVALID_ASSET,
                    "Provide between 1 and 6 source portrait images for identity fusion",
                ),
            )
        raw_blobs: list[bytes] = []
        allowed_mimes = {"image/jpeg", "image/jpg", "image/png", "image/webp", "application/octet-stream"}
        for idx, up in enumerate(files):
            mime = (up.content_type or "application/octet-stream").split(";")[0].strip().lower()
            if mime not in allowed_mimes:
                raise HTTPException(
                    status_code=400,
                    detail=_error_detail(ErrorCode.SOURCE_INVALID_ASSET, f"Unsupported image MIME type at #{idx + 1}"),
                )
            raw_blobs.append(
                await _read_upload_limited(
                    up, cfg.max_upload_bytes, ErrorCode.SOURCE_INVALID_ASSET, f"Source image #{idx + 1}"
                )
            )

        def _decode_and_blend() -> tuple[np.ndarray | None, FaceBox | None, np.ndarray | None, int, int]:
            from packages.face_core.pipeline import DML_RUN_LOCK

            analyzer = ONNXFaceAnalyzer(reg)
            primary_img: np.ndarray | None = None
            primary_box: FaceBox | None = None
            primary_metric = -1.0
            num_decoded = 0
            embs: list[np.ndarray] = []
            for blob in raw_blobs:
                arr = np.frombuffer(blob, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                num_decoded += 1
                ih, iw = int(img.shape[0]), int(img.shape[1])
                max_side = max(ih, iw)
                if max_side > 1600:
                    s = 1600.0 / float(max_side)
                    img = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA)
                if "DmlExecutionProvider" in reg.active_backend:
                    with DML_RUN_LOCK:
                        det = analyzer.detect(img)
                else:
                    det = analyzer.detect(img)
                if not det:
                    continue
                best = max(
                    det,
                    key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0]))
                    * max(0.0, float(f.bbox[3] - f.bbox[1])),
                )
                if "DmlExecutionProvider" in reg.active_backend:
                    with DML_RUN_LOCK:
                        embs.append(analyzer.extract_embedding(img, best.kps))
                else:
                    embs.append(analyzer.extract_embedding(img, best.kps))
                metric = float(best.score) * max(1.0, float(best.bbox[2] - best.bbox[0]))
                if primary_img is None or metric > primary_metric:
                    primary_metric = metric
                    primary_img = img
                    primary_box = FaceBox(
                        index=0,
                        bbox=[round(float(x), 1) for x in best.bbox],
                        score=round(float(best.score), 4),
                        landmarks=[[round(float(px), 1), round(float(py), 1)] for px, py in best.kps],
                    )
            if primary_img is None or primary_box is None or not embs:
                return None, None, None, num_decoded, 0
            return primary_img, primary_box, average_embeddings(embs), num_decoded, len(embs)

        try:
            primary_bgr, face_box, fused_emb, decoded_count, fused_count = await asyncio.to_thread(_decode_and_blend)
        except ModelMissingError as exc:
            raise HTTPException(
                status_code=503,
                detail=_error_detail(ErrorCode.MODEL_MISSING, str(exc)),
            ) from exc
        except BackendIncompatibleError as exc:
            raise HTTPException(
                status_code=503,
                detail=_error_detail(ErrorCode.BACKEND_INCOMPATIBLE, str(exc)),
            ) from exc

        if decoded_count == 0:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(ErrorCode.SOURCE_INVALID_ASSET, "Could not decode any source image"),
            )

        if primary_bgr is None or face_box is None or fused_emb is None:
            raise HTTPException(
                status_code=422,
                detail=_error_detail(ErrorCode.SOURCE_NO_FACE, "No face detected in provided source images"),
            )

        rec = asset_store.put(owner_hash, primary_bgr, [face_box], {0: fused_emb})
        total_in = len(raw_blobs)
        return SourceAssetResponse(
            asset_id=rec.asset_id,
            face_count=1,
            faces=[face_box],
            selected_face_index=0,
            ttl_seconds=cfg.source_ttl_seconds,
            expires_at=rec.expires_at,
            input_count=total_in,
            fused_count=fused_count,
            skipped_count=max(0, total_in - fused_count),
        )

    _simswap_conv_lock = threading.Lock()
    _simswap_conv_sess: list[Any] = []

    def _convert_embedding_for_simswap(emb: Any) -> Any:
        import numpy as np
        import onnxruntime as ort

        vec = np.asarray(emb, dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        conv_path = reg.models_dir / "android" / "arcface_converter_simswap.onnx"
        if not conv_path.is_file():
            return vec.reshape(-1)
        with _simswap_conv_lock:
            if not _simswap_conv_sess:
                _simswap_conv_sess.append(
                    ort.InferenceSession(str(conv_path), providers=["CPUExecutionProvider"])
                )
            sess = _simswap_conv_sess[0]
        in_name = sess.get_inputs()[0].name
        out = sess.run(None, {in_name: vec})[0]
        out_norm = float(np.linalg.norm(out))
        if out_norm > 1e-12:
            out = out / out_norm
        return out.reshape(-1)

    @app.get("/v1/source-assets/{asset_id}/embedding")
    async def get_source_asset_embedding(
        asset_id: str,
        face_index: int = 0,
        target_model: str = "hyperswap",
        owner_hash: str = Depends(require_api_auth),
    ) -> dict[str, Any]:
        rec = asset_store.get(asset_id, owner_hash)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.SOURCE_NOT_FOUND, "Source asset not found or expired"),
            )
        emb = rec.embeddings.get(face_index)
        if emb is None and rec.embeddings:
            first_key = next(iter(rec.embeddings))
            face_index = first_key
            emb = rec.embeddings[first_key]
        if emb is None:
            raise HTTPException(
                status_code=422,
                detail=_error_detail(ErrorCode.SOURCE_NO_FACE, "No face embedding available"),
            )
        if target_model.strip().lower() == "simswap":
            emb = await asyncio.to_thread(_convert_embedding_for_simswap, emb)
        return {
            "asset_id": asset_id,
            "selected_face_index": face_index,
            "embedding": [float(v) for v in emb.reshape(-1).tolist()],
        }

    vwpkg_locks: dict[str, threading.Lock] = {}
    vwpkg_locks_guard = threading.Lock()

    def _ensure_vwpkg(model_name: str) -> Path | None:
        import os
        import struct

        safe_name = Path(model_name).name
        if not safe_name or "/" in safe_name or "\\" in safe_name or ".." in safe_name:
            return None
        compiled_dir = reg.models_dir / "coreml" / "compiled" / f"{safe_name}.mlmodelc"
        if not compiled_dir.is_dir():
            return None
        with vwpkg_locks_guard:
            lock = vwpkg_locks.setdefault(safe_name, threading.Lock())
        with lock:
            dist_dir = reg.models_dir / "coreml" / "dist"
            dist_dir.mkdir(parents=True, exist_ok=True)
            pkg_path = dist_dir / f"{safe_name}.vwpkg"
            src_mtime = max((p.stat().st_mtime_ns for p in compiled_dir.rglob("*") if p.is_file()), default=0)
            if pkg_path.is_file() and pkg_path.stat().st_mtime_ns >= src_mtime:
                return pkg_path

            files = sorted(p for p in compiled_dir.rglob("*") if p.is_file())
            tmp_path = dist_dir / f"{safe_name}.vwpkg.{os.getpid()}.{threading.get_ident()}.part"
            try:
                with open(tmp_path, "wb") as out:
                    out.write(b"VWPK")
                    out.write(struct.pack("<I", len(files)))
                    for fpath in files:
                        rel = fpath.relative_to(compiled_dir).as_posix().encode("utf-8")
                        data = fpath.read_bytes()
                        out.write(struct.pack("<I", len(rel)))
                        out.write(rel)
                        out.write(struct.pack("<Q", len(data)))
                        out.write(data)
                tmp_path.replace(pkg_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
            return pkg_path

    _ANDROID_MNN_MODELS = ("scrfd_2.5g_fp16", "hyperswap_1a_256_fp16")

    _mfs_sess_lock = threading.Lock()
    _mfs_sessions: dict[str, Any] = {}

    @app.post("/v1/mobile-models/mobilefaceswap-weights")
    async def compute_mobilefaceswap_weights(
        file: UploadFile = File(...),
        face_index: int = 0,
        _owner_hash: str = Depends(require_api_auth),
    ) -> Response:
        raw = await _read_upload_limited(
            file, cfg.max_upload_bytes, ErrorCode.SOURCE_INVALID_ASSET, "Source image"
        )

        def _compute_weights() -> bytes:
            import onnxruntime as ort

            arr = np.frombuffer(raw, dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise HTTPException(
                    status_code=400,
                    detail=_error_detail(ErrorCode.SOURCE_INVALID_ASSET, "Could not decode image"),
                )
            analyzer = ONNXFaceAnalyzer(reg)
            faces = analyzer.detect(img_bgr)
            if not faces:
                raise HTTPException(
                    status_code=422,
                    detail=_error_detail(ErrorCode.SOURCE_NO_FACE, "No face detected in source image"),
                )
            idx = face_index if 0 <= face_index < len(faces) else 0
            kps = np.asarray(faces[idx].kps, dtype=np.float64)
            ref = np.array(
                [
                    [30.29459953, 51.69630051],
                    [65.53179932, 51.50139999],
                    [48.02519989, 71.73660278],
                    [33.54930115, 92.3655014],
                    [62.72990036, 92.20410156],
                ],
                dtype=np.float64,
            )
            ref[:, 0] += 8.0
            n_pts = kps.shape[0]
            a_mat = np.hstack([kps, np.ones((n_pts, 1), dtype=np.float64)])
            sol, _, _, _ = np.linalg.lstsq(a_mat, ref, rcond=None)
            tfm = np.float32([[sol[0, 0], sol[1, 0], sol[2, 0]], [sol[0, 1], sol[1, 1], sol[2, 1]]])
            aligned_bgr = cv2.warpAffine(img_bgr, tfm, (112, 112), flags=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            chw = np.transpose((rgb - mean) / std, (2, 0, 1))[None, ...].astype(np.float32)

            arc_path = reg.models_dir / "android" / "arcface.onnx"
            bfs_path = reg.models_dir / "android" / "BuildFaceSwap.onnx"
            if not arc_path.is_file() or not bfs_path.is_file():
                raise HTTPException(
                    status_code=503,
                    detail=_error_detail(ErrorCode.MODEL_MISSING, "MobileFaceSwap builder models missing"),
                )
            with _mfs_sess_lock:
                if "arc" not in _mfs_sessions:
                    _mfs_sessions["arc"] = ort.InferenceSession(
                        str(arc_path), providers=["CPUExecutionProvider"]
                    )
                if "bfs" not in _mfs_sessions:
                    _mfs_sessions["bfs"] = ort.InferenceSession(
                        str(bfs_path), providers=["CPUExecutionProvider"]
                    )
                arc_sess = _mfs_sessions["arc"]
                bfs_sess = _mfs_sessions["bfs"]

            id_emb, id_feat = arc_sess.run(None, {arc_sess.get_inputs()[0].name: chw})
            norm = float(np.linalg.norm(id_emb))
            if norm > 1e-12:
                id_emb = id_emb / norm
            weights = bfs_sess.run(None, {"id_emb": id_emb, "id_feature": id_feat})
            flat = np.concatenate([w.reshape(-1) for w in weights]).astype("<f4")
            return flat.tobytes()

        payload = await asyncio.to_thread(_compute_weights)
        return Response(content=payload, media_type="application/octet-stream")

    @app.get("/v1/mobile-models")
    async def list_mobile_models(
        platform: str = "ios",
        _owner_hash: str = Depends(require_api_auth),
    ) -> dict[str, Any]:
        plat = platform.strip().lower()
        if plat == "android":
            mnn_root = reg.models_dir / "android"
            mnn_items: list[dict[str, Any]] = []
            for mname in _ANDROID_MNN_MODELS:
                fpath = mnn_root / f"{mname}.mnn"
                if fpath.is_file():
                    mnn_items.append(
                        {
                            "name": mname,
                            "size_bytes": fpath.stat().st_size,
                            "url": f"/v1/mobile-models/mnn/{mname}",
                        }
                    )
            return {"format": "mnn", "models": mnn_items}

        compiled_root = reg.models_dir / "coreml" / "compiled"
        items: list[dict[str, Any]] = []
        if compiled_root.is_dir():
            entries: list[Path] = sorted(compiled_root.iterdir())
            for entry in entries:
                if entry.is_dir() and entry.name.endswith(".mlmodelc"):
                    mname = entry.name[: -len(".mlmodelc")]
                    pkg = await asyncio.to_thread(_ensure_vwpkg, mname)
                    if pkg is not None:
                        items.append(
                            {
                                "name": mname,
                                "size_bytes": pkg.stat().st_size,
                                "url": f"/v1/mobile-models/{mname}",
                            }
                        )
        return {"format": "vwpkg", "models": items}

    @app.get("/v1/mobile-models/mnn/{model_name}")
    async def download_android_mnn_model(
        model_name: str,
        _owner_hash: str = Depends(require_api_auth),
    ) -> FileResponse:
        safe_name = Path(model_name).name
        if safe_name not in _ANDROID_MNN_MODELS:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.MODEL_MISSING, f"Android MNN model not allowed: {model_name}"),
            )
        fpath = reg.models_dir / "android" / f"{safe_name}.mnn"
        if not fpath.is_file():
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.MODEL_MISSING, f"Android ONNX model not found: {safe_name}"),
            )
        return FileResponse(
            path=str(fpath),
            media_type="application/octet-stream",
            filename=fpath.name,
            headers={"Cache-Control": "private, max-age=86400"},
        )

    @app.get("/v1/mobile-models/{model_name}")
    async def download_mobile_model(
        model_name: str,
        _owner_hash: str = Depends(require_api_auth),
    ) -> FileResponse:
        pkg = await asyncio.to_thread(_ensure_vwpkg, model_name)
        if pkg is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.MODEL_MISSING, f"Mobile model not found: {model_name}"),
            )
        return FileResponse(
            path=str(pkg),
            media_type="application/octet-stream",
            filename=pkg.name,
            headers={"Cache-Control": "private, max-age=86400"},
        )

    @app.delete("/v1/source-assets/{asset_id}")
    async def delete_source_asset(
        asset_id: str,
        owner_hash: str = Depends(require_api_auth),
    ) -> dict[str, bool]:
        deleted = asset_store.delete(asset_id, owner_hash)
        return {"deleted": deleted}

    @app.post("/v1/target-assets", response_model=TargetAssetResponse)
    async def upload_target_asset(
        file: UploadFile = File(...),
        owner_hash: str = Depends(require_api_auth),
    ) -> TargetAssetResponse:
        ct = (file.content_type or "").lower()
        filename = (file.filename or "").lower()
        media_type: Literal["image", "video"]
        if ct.startswith("image/") or filename.endswith((".jpg", ".jpeg", ".png", ".webp")):
            media_type = "image"
            suffix = ".png" if filename.endswith(".png") else ".jpg"
            mime = ct if ct.startswith("image/") else "image/jpeg"
        elif ct.startswith("video/") or filename.endswith((".mp4", ".mov", ".webm", ".mkv")):
            media_type = "video"
            suffix = ".mp4"
            mime = ct if ct.startswith("video/") else "video/mp4"
        else:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(
                    ErrorCode.TARGET_INVALID_ASSET,
                    "Unsupported target file type (use JPG/PNG/WEBP or MP4/MOV/WEBM)",
                ),
            )

        raw = await _read_upload_limited(
            file, cfg.max_target_upload_bytes, ErrorCode.TARGET_INVALID_ASSET, "Target file"
        )
        rec = target_store.put(
            owner_hash=owner_hash,
            media_type=media_type,
            mime_type=mime,
            suffix=suffix,
            data=raw,
        )
        return TargetAssetResponse(
            target_asset_id=rec.target_asset_id,
            media_type=rec.media_type,
            mime_type=rec.mime_type,
            size_bytes=rec.size_bytes,
            ttl_seconds=cfg.source_ttl_seconds,
            expires_at=rec.expires_at,
        )

    def _job_to_response(rec) -> JobStatusResponse:
        return JobStatusResponse(
            job_id=rec.job_id,
            state=rec.state,
            media_type=rec.media_type,
            progress=round(rec.progress, 3),
            processed_frames=rec.processed_frames,
            total_frames=rec.total_frames,
            active_backend=rec.active_backend,
            output_ready=rec.state == JobState.COMPLETED and rec.output_path is not None,
            output_mime=rec.output_mime,
            error_code=rec.error_code,
            error_message=rec.error_message,
            expires_at=rec.expires_at,
        )

    @app.post("/v1/jobs", response_model=JobStatusResponse)
    async def create_job(
        body: CreateJobRequest,
        owner_hash: str = Depends(require_api_auth),
    ) -> JobStatusResponse:
        if body.client_protocol_version.split(".")[0] != PROTOCOL_VERSION.split(".")[0]:
            raise HTTPException(
                status_code=426,
                detail=_error_detail(
                    ErrorCode.PROTOCOL_INCOMPATIBLE,
                    f"Server requires protocol major {PROTOCOL_VERSION.split('.')[0]}",
                ),
            )
        if not body.consent_acknowledged:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(
                    ErrorCode.CONSENT_REQUIRED,
                    "User must acknowledge that source photo and target file are sent to the server",
                ),
            )
        existing = job_mgr.get_idempotent(owner_hash, body.idempotency_key)
        if existing is not None:
            return _job_to_response(existing)

        if pipeline_factory is None and not await asyncio.to_thread(reg.models_ready):
            missing = await asyncio.to_thread(reg.missing_roles)
            raise HTTPException(
                status_code=503,
                detail=_error_detail(
                    ErrorCode.MODEL_MISSING,
                    f"Required models missing: {', '.join(missing)}",
                ),
            )
        src = asset_store.get(body.source_asset_id, owner_hash)
        if src is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.SOURCE_NOT_FOUND, "Source asset not found or expired"),
            )
        if body.selected_face_index not in src.embeddings:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(ErrorCode.SOURCE_MULTIPLE_FACES, "Invalid selected_face_index"),
            )
        tgt = target_store.get(
            body.target_asset_id, owner_hash, protected_ids=job_mgr.active_target_ids()
        )
        if tgt is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.TARGET_NOT_FOUND, "Target asset not found or expired"),
            )

        rec = job_mgr.try_submit(
            owner_hash=owner_hash,
            source_asset_id=body.source_asset_id,
            target_asset=tgt,
            selected_face_index=body.selected_face_index,
            source_embedding=src.embeddings[body.selected_face_index],
            target_face_policy=body.target_face_policy,
            processor_options=ProcessorOptions(
                enhance_strength=body.enhance_strength,
                color_match=body.color_match,
                color_match_mode=body.color_match_mode,
                mouth_mask=body.mouth_mask,
                swap_opacity=body.swap_opacity,
                detect_interval=body.detect_interval,
                mask_blur=body.mask_blur,
                face_scale=body.face_scale,
                use_occluder=body.use_occluder,
            ),
            idempotency_key=body.idempotency_key,
        )
        if rec is None:
            raise HTTPException(
                status_code=429,
                detail=_error_detail(ErrorCode.SERVER_FULL, "File job queue capacity reached"),
            )
        return _job_to_response(rec)

    @app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    async def get_job(
        job_id: str,
        owner_hash: str = Depends(require_api_auth),
    ) -> JobStatusResponse:
        rec = job_mgr.get(job_id, owner_hash)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.JOB_NOT_FOUND, "Job not found or expired"),
            )
        return _job_to_response(rec)

    @app.delete("/v1/jobs/{job_id}", response_model=JobStatusResponse)
    async def cancel_job(
        job_id: str,
        owner_hash: str = Depends(require_api_auth),
    ) -> JobStatusResponse:
        rec = job_mgr.cancel(job_id, owner_hash)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.JOB_NOT_FOUND, "Job not found"),
            )
        return _job_to_response(rec)

    @app.get("/v1/jobs/{job_id}/output")
    async def download_job_output(
        job_id: str,
        owner_hash: str = Depends(require_api_auth),
    ) -> FileResponse:
        rec = job_mgr.get(job_id, owner_hash)
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.JOB_NOT_FOUND, "Job not found or expired"),
            )
        if rec.state != JobState.COMPLETED or rec.output_path is None or not rec.output_path.is_file():
            raise HTTPException(
                status_code=409,
                detail=_error_detail(ErrorCode.JOB_NOT_FOUND, f"Job output not ready (state={rec.state.value})"),
            )
        ext = "png" if rec.media_type == "image" else "mp4"
        return FileResponse(
            path=str(rec.output_path),
            media_type=rec.output_mime or "application/octet-stream",
            filename=f"visageweave_{job_id}.{ext}",
        )

    @app.post("/v1/sessions", response_model=CreateSessionResponse)
    async def create_session(
        body: CreateSessionRequest,
        owner_hash: str = Depends(require_api_auth),
    ) -> CreateSessionResponse:
        if body.client_protocol_version.split(".")[0] != PROTOCOL_VERSION.split(".")[0]:
            raise HTTPException(
                status_code=426,
                detail=_error_detail(
                    ErrorCode.PROTOCOL_INCOMPATIBLE,
                    f"Server requires protocol major {PROTOCOL_VERSION.split('.')[0]}",
                ),
            )
        if not body.consent_acknowledged:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(
                    ErrorCode.CONSENT_REQUIRED,
                    "User must acknowledge that camera frames and source photo are sent to the server",
                ),
            )
        existing = session_store.get_idempotent(owner_hash, body.idempotency_key)
        if existing is not None:
            return CreateSessionResponse(
                session_id=existing.session_id,
                session_token=existing.session_token,
                state=existing.state,
                config_generation=existing.config_generation,
                quality=existing.quality,
                active_backend=reg.active_backend,
                models_ready=await asyncio.to_thread(reg.models_ready),
            )
        if session_store.active_count() >= cfg.max_sessions:
            raise HTTPException(
                status_code=429,
                detail=_error_detail(ErrorCode.SERVER_FULL, "Server session capacity reached"),
            )
        asset = asset_store.get(body.asset_id, owner_hash)
        if asset is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.SOURCE_NOT_FOUND, "Source asset not found or expired"),
            )
        if body.selected_face_index not in asset.embeddings:
            raise HTTPException(
                status_code=400,
                detail=_error_detail(
                    ErrorCode.SOURCE_MULTIPLE_FACES,
                    f"Invalid selected_face_index {body.selected_face_index}",
                ),
            )

        rec = session_store.create(
            owner_hash=owner_hash,
            asset_id=body.asset_id,
            selected_face_index=body.selected_face_index,
            quality=body.quality,
            target_face_policy=body.target_face_policy,
            enhance_strength=body.enhance_strength,
            color_match=body.color_match,
            color_match_mode=body.color_match_mode,
            mouth_mask=body.mouth_mask,
            swap_opacity=body.swap_opacity,
            detect_interval=body.detect_interval,
            mask_blur=body.mask_blur,
            face_scale=body.face_scale,
            use_occluder=body.use_occluder,
            idempotency_key=body.idempotency_key,
        )
        ready = await asyncio.to_thread(reg.models_ready)
        return CreateSessionResponse(
            session_id=rec.session_id,
            session_token=rec.session_token,
            state=rec.state,
            config_generation=rec.config_generation,
            quality=rec.quality,
            active_backend=reg.active_backend,
            models_ready=ready,
        )

    @app.post("/v1/sessions/{session_id}/offer", response_model=AnswerResponse)
    async def session_offer(
        session_id: str,
        body: OfferRequest,
        rec: SessionRecord = Depends(require_session_auth),
    ) -> AnswerResponse:
        if rec.state in (SessionState.STOPPING, SessionState.STOPPED, SessionState.FAILED):
            raise HTTPException(
                status_code=409,
                detail=_error_detail(ErrorCode.SESSION_NOT_FOUND, f"Session is already {rec.state.value}"),
            )
        if pipeline_factory is None and not await asyncio.to_thread(reg.models_ready):
            missing = await asyncio.to_thread(reg.missing_roles)
            raise HTTPException(
                status_code=503,
                detail=_error_detail(
                    ErrorCode.MODEL_MISSING,
                    f"Required models missing: {', '.join(missing)}",
                ),
            )
        asset = asset_store.get(rec.asset_id, rec.owner_hash)
        if asset is None:
            raise HTTPException(
                status_code=404,
                detail=_error_detail(ErrorCode.SOURCE_NOT_FOUND, "Source asset expired"),
            )

        rec.state = SessionState.NEGOTIATING
        rec.updated_at = time.time()

        def on_state(new_state: SessionState, err_code: ErrorCode | None, err_msg: str | None) -> None:
            resolved_state = SessionState.PAUSED if (new_state == SessionState.RUNNING and rec.paused) else new_state
            rec.state = resolved_state
            rec.error_code = err_code
            rec.error_message = err_msg
            rec.updated_at = time.time()
            session_store.emit_event(
                session_id,
                {
                    "type": "state",
                    "state": resolved_state.value,
                    "config_generation": rec.config_generation,
                    "error_code": err_code.value if err_code else None,
                    "message": err_msg,
                },
            )

        def on_event(ev: dict[str, Any]) -> None:
            session_store.emit_event(session_id, ev)
            if ev.get("error_code") == ErrorCode.MEDIA_TRACK_ENDED.value and rec.state in (
                SessionState.RUNNING,
                SessionState.PAUSED,
                SessionState.NEGOTIATING,
            ):
                on_state(SessionState.STOPPED, ErrorCode.MEDIA_TRACK_ENDED, ev.get("message"))
                try:
                    asyncio.get_running_loop().create_task(webrtc_mgr.close_session(session_id))
                except RuntimeError:
                    pass

        def _live_config_snapshot() -> dict[str, Any]:
            cur_asset = asset_store.get(rec.asset_id, rec.owner_hash)
            cur_emb = (
                cur_asset.embeddings.get(rec.selected_face_index)
                if cur_asset is not None
                else None
            )
            fallback_asset = cur_asset if cur_asset is not None else asset
            if cur_emb is None and fallback_asset is not None:
                cur_emb = fallback_asset.embeddings.get(rec.selected_face_index) or next(
                    iter(fallback_asset.embeddings.values())
                )
            pw, _ph, pfps = QUALITY_PRESET_SPECS[rec.quality]
            return {
                "config_generation": rec.config_generation,
                "source_embedding": cur_emb,
                "paused": rec.paused,
                "target_face_policy": rec.target_face_policy,
                "max_width": pw,
                "target_fps": pfps,
                "enhance_strength": rec.enhance_strength,
                "color_match": rec.color_match,
                "color_match_mode": rec.color_match_mode,
                "mouth_mask": rec.mouth_mask,
                "swap_opacity": rec.swap_opacity,
                "detect_interval": rec.detect_interval,
                "mask_blur": rec.mask_blur,
                "face_scale": rec.face_scale,
                "use_occluder": rec.use_occluder,
            }

        try:
            answer_sdp = await webrtc_mgr.handle_offer(
                session_id=session_id,
                sdp=body.sdp,
                sdp_type=body.type,
                initial_config=_live_config_snapshot(),
                on_state_change=on_state,
                on_event=on_event,
                config_provider=_live_config_snapshot,
            )
        except Exception as exc:
            on_state(SessionState.FAILED, ErrorCode.ICE_FAILED, f"Offer negotiation failed: {exc}")
            raise HTTPException(
                status_code=400,
                detail=_error_detail(ErrorCode.ICE_FAILED, f"Offer negotiation failed: {exc}"),
            ) from exc
        return AnswerResponse(
            sdp=answer_sdp,
            type="answer",
            session_id=session_id,
            state=rec.state,
        )

    @app.post("/v1/sessions/{session_id}/ice")
    async def session_ice(
        session_id: str,
        body: IceCandidateRequest,
        rec: SessionRecord = Depends(require_session_auth),
    ) -> dict[str, bool]:
        if rec.state in (SessionState.STOPPING, SessionState.STOPPED, SessionState.FAILED):
            raise HTTPException(
                status_code=409,
                detail=_error_detail(ErrorCode.SESSION_NOT_FOUND, f"Session is already {rec.state.value}"),
            )
        ok = await webrtc_mgr.add_ice_candidate(
            session_id, body.candidate, body.sdpMid, body.sdpMLineIndex
        )
        return {"accepted": ok}

    @app.patch("/v1/sessions/{session_id}/config", response_model=SessionStatusResponse)
    async def patch_session_config(
        session_id: str,
        body: UpdateSessionConfigRequest,
        rec: SessionRecord = Depends(require_session_auth),
    ) -> SessionStatusResponse:
        if rec.state in (SessionState.STOPPING, SessionState.STOPPED, SessionState.FAILED):
            raise HTTPException(
                status_code=409,
                detail=_error_detail(ErrorCode.SESSION_NOT_FOUND, f"Session is already {rec.state.value}"),
            )
        new_emb = None
        if body.asset_id is not None:
            asset = asset_store.get(body.asset_id, rec.owner_hash)
            if asset is None:
                raise HTTPException(
                    status_code=404,
                    detail=_error_detail(ErrorCode.SOURCE_NOT_FOUND, "Source asset not found"),
                )
            face_idx = body.selected_face_index if body.selected_face_index is not None else 0
            if face_idx not in asset.embeddings:
                raise HTTPException(
                    status_code=400,
                    detail=_error_detail(ErrorCode.SOURCE_MULTIPLE_FACES, "Invalid face index"),
                )
            rec.asset_id = body.asset_id
            rec.selected_face_index = face_idx
            new_emb = asset.embeddings[face_idx]
        elif body.selected_face_index is not None:
            asset = asset_store.get(rec.asset_id, rec.owner_hash)
            if asset is None:
                raise HTTPException(
                    status_code=404,
                    detail=_error_detail(ErrorCode.SOURCE_NOT_FOUND, "Source asset not found or expired"),
                )
            if body.selected_face_index not in asset.embeddings:
                raise HTTPException(
                    status_code=400,
                    detail=_error_detail(
                        ErrorCode.SOURCE_MULTIPLE_FACES,
                        f"Invalid selected_face_index {body.selected_face_index}",
                    ),
                )
            rec.selected_face_index = body.selected_face_index
            new_emb = asset.embeddings[body.selected_face_index]

        if body.quality is not None:
            rec.quality = body.quality
        if body.paused is not None:
            rec.paused = body.paused
            if rec.state in (SessionState.RUNNING, SessionState.PAUSED):
                rec.state = SessionState.PAUSED if body.paused else SessionState.RUNNING
        if body.target_face_policy is not None:
            rec.target_face_policy = body.target_face_policy
        if body.enhance_strength is not None:
            rec.enhance_strength = body.enhance_strength
        if body.color_match is not None:
            rec.color_match = body.color_match
        if body.color_match_mode is not None:
            rec.color_match_mode = body.color_match_mode
        if body.mouth_mask is not None:
            rec.mouth_mask = body.mouth_mask
        if body.swap_opacity is not None:
            rec.swap_opacity = body.swap_opacity
        if body.detect_interval is not None:
            rec.detect_interval = body.detect_interval
        if body.mask_blur is not None:
            rec.mask_blur = body.mask_blur
        if body.face_scale is not None:
            rec.face_scale = body.face_scale
        if body.use_occluder is not None:
            rec.use_occluder = body.use_occluder

        rec.config_generation += 1
        rec.updated_at = time.time()

        track = webrtc_mgr.get_track(session_id)
        if track is not None:
            w, _h, fps = QUALITY_PRESET_SPECS[rec.quality]
            track.update_config(
                generation=rec.config_generation,
                source_embedding=new_emb,
                paused=rec.paused,
                target_policy=rec.target_face_policy,
                max_width=w,
                target_fps=fps,
                enhance_strength=rec.enhance_strength,
                color_match=rec.color_match,
                color_match_mode=rec.color_match_mode,
                mouth_mask=rec.mouth_mask,
                swap_opacity=rec.swap_opacity,
                detect_interval=rec.detect_interval,
                mask_blur=rec.mask_blur,
                face_scale=rec.face_scale,
                use_occluder=rec.use_occluder,
            )

        session_store.emit_event(
            session_id,
            {
                "type": "config_applied",
                "config_generation": rec.config_generation,
                "paused": rec.paused,
                "quality": rec.quality.value,
            },
        )
        metrics = track.get_metrics() if track else SessionMetrics(active_backend=reg.active_backend)
        return SessionStatusResponse(
            session_id=rec.session_id,
            state=rec.state,
            config_generation=rec.config_generation,
            asset_id=rec.asset_id,
            selected_face_index=rec.selected_face_index,
            quality=rec.quality,
            paused=rec.paused,
            error_code=rec.error_code,
            error_message=rec.error_message,
            metrics=metrics,
        )

    @app.get("/v1/sessions/{session_id}", response_model=SessionStatusResponse)
    async def get_session(
        session_id: str,
        rec: SessionRecord = Depends(require_session_auth),
    ) -> SessionStatusResponse:
        track = webrtc_mgr.get_track(session_id)
        metrics = track.get_metrics() if track else SessionMetrics(active_backend=reg.active_backend)
        return SessionStatusResponse(
            session_id=rec.session_id,
            state=rec.state,
            config_generation=rec.config_generation,
            asset_id=rec.asset_id,
            selected_face_index=rec.selected_face_index,
            quality=rec.quality,
            paused=rec.paused,
            error_code=rec.error_code,
            error_message=rec.error_message,
            metrics=metrics,
        )

    @app.delete("/v1/sessions/{session_id}")
    async def delete_session(
        session_id: str,
        rec: SessionRecord = Depends(require_session_auth),
    ) -> dict[str, Any]:
        rec.state = SessionState.STOPPING
        await webrtc_mgr.close_session(session_id)
        rec.state = SessionState.STOPPED
        rec.updated_at = time.time()
        session_store.emit_event(session_id, {"type": "state", "state": SessionState.STOPPED.value})
        return {"session_id": session_id, "state": rec.state.value}

    @app.websocket("/v1/sessions/{session_id}/events")
    async def session_events_ws(
        websocket: WebSocket,
        session_id: str,
        token: str = Query(default=""),
    ) -> None:
        rec = session_store.get_authorized(session_id, token)
        if rec is None:
            await websocket.close(code=4401)
            return
        await websocket.accept()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        rec.event_queues.append(q)
        try:
            await websocket.send_json(
                {
                    "type": "state",
                    "state": rec.state.value,
                    "config_generation": rec.config_generation,
                }
            )
            if rec.state in (SessionState.STOPPED, SessionState.FAILED):
                await websocket.close(code=1000)
                return
            while True:
                ev = await q.get()
                await websocket.send_json(ev)
                if ev.get("type") == "state" and ev.get("state") in (
                    SessionState.STOPPED.value,
                    SessionState.FAILED.value,
                ):
                    await websocket.close(code=1000)
                    break
        except WebSocketDisconnect:
            pass
        finally:
            if q in rec.event_queues:
                rec.event_queues.remove(q)

    return app
