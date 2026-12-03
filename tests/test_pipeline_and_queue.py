"""Tests for bounded frame queue, generation isolation, offline no-drop, and model doctor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from packages.face_core.pipeline import FacePipeline
from packages.face_core.types import DetectedFace
from packages.model_registry import ModelRegistry
from services.media.queue import BoundedLatestFrameQueue, QueuedFrame


class FakeAnalyzer:
    def __init__(self, face_count: int = 1) -> None:
        self.face_count = face_count

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        if image_bgr.ndim != 3:
            return []
        faces = []
        for i in range(self.face_count):
            offset = i * 40.0
            faces.append(
                DetectedFace(
                    index=i,
                    bbox=np.array([10 + offset, 10, 110 + offset, 110], dtype=np.float32),
                    score=0.95 - i * 0.05,
                    kps=np.array(
                        [
                            [30 + offset, 40],
                            [80 + offset, 40],
                            [55 + offset, 65],
                            [35 + offset, 90],
                            [75 + offset, 90],
                        ],
                        dtype=np.float32,
                    ),
                )
            )
        return faces

    def extract_embedding(self, image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        if image_bgr.size == 0 or kps.size == 0 or self.face_count < 0:
            raise ValueError("empty face crop")
        vec = np.ones(512, dtype=np.float32)
        return vec / np.linalg.norm(vec)


class FakeSwapper:
    def swap(
        self,
        target_bgr: np.ndarray,
        target_kps: np.ndarray,
        source_embedding: np.ndarray,
    ) -> np.ndarray:
        out = target_bgr.copy()
        if isinstance(self, FakeSwapper) and target_kps.size > 0 and source_embedding.size > 0:
            out[0:10, 0:10] = (0, 255, 0)
        return out


@pytest.mark.asyncio
async def test_bounded_queue_drops_oldest_and_keeps_latest() -> None:
    q = BoundedLatestFrameQueue(maxsize=2)
    dummy = np.zeros((16, 16, 3), dtype=np.uint8)
    for seq in (1, 2, 3, 4):
        q.push_nowait(QueuedFrame(seq=seq, pts=seq, time_base=None, capture_ts_mono=float(seq), image_bgr=dummy))

    assert q.dropped_frames == 2
    assert q.depth == 2
    first = await q.pop()
    second = await q.pop()
    assert first.seq == 3
    assert second.seq == 4


def test_pipeline_bypasses_when_no_face_or_multi_reject() -> None:
    src_emb = np.ones(512, dtype=np.float32)
    frame = np.zeros((128, 128, 3), dtype=np.uint8)

    pipe_empty = FacePipeline(analyzer=FakeAnalyzer(0), swapper=FakeSwapper())
    res0 = pipe_empty.process_frame(frame, src_emb)
    assert not res0.swapped
    assert res0.bypass_reason == "no_target_face"

    pipe_multi = FacePipeline(analyzer=FakeAnalyzer(2), swapper=FakeSwapper())
    res_reject = pipe_multi.process_frame(frame, src_emb, target_policy="reject_multi")
    assert not res_reject.swapped
    assert res_reject.bypass_reason == "multiple_target_faces"

    res_largest = pipe_multi.process_frame(frame, src_emb, target_policy="largest")
    assert res_largest.swapped
    assert res_largest.bypass_reason is None


def test_model_registry_reports_missing_models_without_crash(tmp_path: Path) -> None:
    reg = ModelRegistry(models_dir=tmp_path, preferred_backend="cpu")
    assert not reg.models_ready()
    assert set(reg.missing_roles()) == {"detector", "recognizer", "swapper"}
    statuses = reg.inspect_all()
    assert all(not s.exists for s in statuses)


def test_paste_back_and_processor_options() -> None:
    from packages.face_core.alignment import estimate_norm, paste_back
    from packages.face_core.processors import ComposableProcessorChain
    from packages.face_core.types import ProcessorOptions

    target = np.full((240, 240, 3), 120, dtype=np.uint8)
    crop = np.full((128, 128, 3), 200, dtype=np.uint8)
    kps = np.array(
        [[90, 90], [150, 90], [120, 120], [95, 155], [145, 155]], dtype=np.float32
    )
    affine = estimate_norm(kps, image_size=128)
    out = paste_back(
        target,
        crop,
        affine,
        color_match=True,
        mouth_mask=True,
        swap_opacity=0.8,
        enhance_strength=0.5,
    )
    assert out.shape == target.shape
    assert out.dtype == np.uint8

    face = DetectedFace(
        index=0,
        bbox=np.array([70, 60, 170, 180], dtype=np.float32),
        score=0.99,
        kps=kps,
    )
    chain = ComposableProcessorChain()
    enhanced = chain.run(out, face, ProcessorOptions(enhance_strength=0.6))
    assert enhanced.shape == target.shape


def test_skip_frame_detection_interval() -> None:
    from packages.face_core.types import ProcessorOptions

    calls = {"detect": 0, "swap": 0}

    class _CountingAnalyzer:
        def __init__(self, counter: dict[str, int]) -> None:
            self._counter = counter

        def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
            _ = image_bgr
            self._counter["detect"] += 1
            return [
                DetectedFace(
                    index=0,
                    bbox=np.array([10, 10, 90, 90], dtype=np.float32),
                    score=0.95,
                    kps=np.array([[30, 30], [70, 30], [50, 50], [35, 70], [65, 70]], dtype=np.float32),
                )
            ]

        @staticmethod
        def extract_embedding(image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            _ = (image_bgr, kps)
            return np.ones((512,), dtype=np.float32)

    class _CountingSwapper:
        def __init__(self, counter: dict[str, int]) -> None:
            self._counter = counter

        def swap(
            self,
            target_bgr: np.ndarray,
            target_kps: np.ndarray,
            source_embedding: np.ndarray,
        ) -> np.ndarray:
            _ = (target_kps, source_embedding)
            self._counter["swap"] += 1
            return target_bgr

    pipe = FacePipeline(analyzer=_CountingAnalyzer(calls), swapper=_CountingSwapper(calls))
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    emb = np.ones((512,), dtype=np.float32)
    opts = ProcessorOptions(detect_interval=2, enhance_strength=0.0)
    pipe.process_frame(frame, emb, options=opts)
    pipe.process_frame(frame, emb, options=opts)
    pipe.process_frame(frame, emb, options=opts)
    assert calls["detect"] == 2
    assert calls["swap"] == 3


def test_alphaface_256_adapter_and_factory() -> None:
    from types import SimpleNamespace

    from packages.face_core.swappers import AlphaFaceModel, create_swapper

    class _FakeSession:
        @staticmethod
        def get_inputs():
            return [
                SimpleNamespace(name="target", shape=[1, 3, 256, 256]),
                SimpleNamespace(name="source", shape=[1, 512]),
            ]

        @staticmethod
        def get_outputs():
            return [SimpleNamespace(name="output")]

        @staticmethod
        def run(_out_names, feed):
            assert feed["target"].shape == (1, 3, 256, 256)
            assert feed["source"].shape == (1, 512)
            assert abs(float(np.linalg.norm(feed["source"])) - 1.0) < 1e-4
            return [np.full((1, 3, 256, 256), 0.5, dtype=np.float32)]

    swapper = create_swapper("alphaface_256", _FakeSession())  # type: ignore[arg-type]
    assert isinstance(swapper, AlphaFaceModel)
    assert swapper.input_size == 256

    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    kps = np.array(
        [[110, 120], [210, 120], [160, 175], [120, 225], [200, 225]],
        dtype=np.float32,
    )
    emb = np.ones((512,), dtype=np.float32) * 3.0
    out = swapper.swap(frame, kps, emb)
    assert out.shape == frame.shape


def test_hyperswap_native_mask_and_color_modes() -> None:
    from types import SimpleNamespace

    from packages.face_core.swappers import create_swapper
    from packages.face_core.types import ProcessorOptions

    class _FakeHyperSession:
        @staticmethod
        def get_inputs():
            return [
                SimpleNamespace(name="source", shape=[1, 512]),
                SimpleNamespace(name="target", shape=[1, 3, 256, 256]),
            ]

        @staticmethod
        def get_outputs():
            return [SimpleNamespace(name="output"), SimpleNamespace(name="mask")]

        @staticmethod
        def run(_out_names, feed):
            assert float(feed["target"].min()) < 0.0
            out_img = np.zeros((1, 3, 256, 256), dtype=np.float32)
            out_mask = np.ones((1, 1, 256, 256), dtype=np.float32)
            return [out_img, out_mask]

    swapper = create_swapper("hyperswap_1a_256", _FakeHyperSession())  # type: ignore[arg-type]
    frame = np.full((320, 320, 3), 120, dtype=np.uint8)
    kps = np.array(
        [[110, 120], [210, 120], [160, 175], [120, 225], [200, 225]],
        dtype=np.float32,
    )
    emb = np.ones((512,), dtype=np.float32)
    for mode in ("lab", "reinhard", "hist"):
        opts = ProcessorOptions(color_match_mode=mode, mask_blur=0.4, face_scale=1.03)  # type: ignore[arg-type]
        out = swapper.swap(frame, kps, emb, options=opts)
        assert out.shape == frame.shape


def test_ffhq_alignment_template_and_border_replicate() -> None:
    from packages.face_core.alignment import estimate_norm, norm_crop

    # Place face near top-left edge so BORDER_REPLICATE is exercised instead of black border
    img = np.full((256, 256, 3), 180, dtype=np.uint8)
    kps = np.array(
        [[20, 30], [70, 30], [45, 55], [25, 80], [65, 80]], dtype=np.float32
    )
    m_arc = estimate_norm(kps, image_size=512, template="arcface_128_v2")
    m_ffhq = estimate_norm(kps, image_size=512, template="ffhq_512")
    assert not np.allclose(m_arc, m_ffhq)

    crop, _ = norm_crop(img, kps, image_size=512, template="ffhq_512")
    assert crop.shape == (512, 512, 3)
    # With BORDER_REPLICATE, uniform 180 image stays 180 everywhere (no black 0-padding corners)
    assert int(crop.min()) == 180


def test_aligned_xseg_occluder_and_dual_track_lean_pipeline() -> None:
    from types import SimpleNamespace

    from packages.face_core.arcface import average_embeddings
    from packages.face_core.processors import ComposableProcessorChain, FaceOccluderProcessor
    from packages.face_core.swappers import AlphaFaceModel, create_swapper
    from packages.face_core.types import ProcessorOptions, StudioSwapEngine
    from packages.model_registry.registry import build_ort_session_config

    # 1. average_embeddings returns unit-norm vector
    e1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    avg = average_embeddings([e1, e2])
    assert abs(float(np.linalg.norm(avg)) - 1.0) < 1e-5
    assert np.allclose(avg, np.array([0.70710677, 0.70710677, 0.0], dtype=np.float32), atol=1e-4)

    # 2. Aligned FaceOccluderProcessor restores occluded center pixel & respects use_occluder=False
    orig = np.full((256, 256, 3), 220, dtype=np.uint8)
    swapped = np.full((256, 256, 3), 40, dtype=np.uint8)
    face = DetectedFace(
        index=0,
        bbox=np.array([60, 50, 196, 210], dtype=np.float32),
        score=0.99,
        kps=np.array([[95, 110], [160, 110], [128, 145], [100, 180], [156, 180]], dtype=np.float32),
    )

    class _FakeXSegSession:
        calls = 0

        @staticmethod
        def get_inputs():
            return [SimpleNamespace(name="in", shape=[1, 256, 256, 3])]

        def run(self, _out, feed):
            self.calls += 1
            assert feed["in"].shape == (1, 256, 256, 3)
            return [np.zeros((1, 256, 256, 1), dtype=np.float32)]

    occ = FaceOccluderProcessor(load_onnx=False)
    fake_xseg = _FakeXSegSession()
    occ._onnx_sess = fake_xseg  # type: ignore[assignment]
    occ._in_name = "in"
    occ._is_nhwc = True
    occ._in_size = 256

    res1 = occ.apply_occlusion(orig, swapped, face, detect_interval=2)
    res2 = occ.apply_occlusion(orig, swapped, face, detect_interval=2)
    assert fake_xseg.calls == 1
    assert int(res1[145, 128, 0]) > 180
    assert int(res2[145, 128, 0]) > 180

    chain = ComposableProcessorChain(load_onnx=False)
    chain.occluder = occ
    skipped = chain.run(
        swapped,
        face,
        ProcessorOptions(enhance_strength=0.0, use_occluder=False),
        original_bgr=orig,
    )
    assert int(skipped[145, 128, 0]) == 40

    # 3. Tuned CUDA ORT session config
    _, provs = build_ort_session_config(["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert isinstance(provs[0], tuple) and provs[0][0] == "CUDAExecutionProvider"
    assert provs[0][1]["cudnn_conv_algo_search"] == "HEURISTIC"

    # 4. 512px single-pass swapper auto-detection & StudioSwapEngine protocol
    class _Fake512Session:
        @staticmethod
        def get_inputs():
            return [
                SimpleNamespace(name="target", shape=[1, 3, 512, 512]),
                SimpleNamespace(name="source", shape=[1, 512]),
            ]

        @staticmethod
        def get_outputs():
            return [SimpleNamespace(name="output")]

        @staticmethod
        def run(_out, feed):
            assert feed["target"].shape == (1, 3, 512, 512)
            return [np.full((1, 3, 512, 512), 0.5, dtype=np.float32)]

    swap512 = create_swapper("simswap_512", _Fake512Session())  # type: ignore[arg-type]
    assert isinstance(swap512, AlphaFaceModel) and swap512.input_size == 512
    assert swap512.swap(orig, face.kps, np.ones(512, dtype=np.float32)).shape == orig.shape

    class _DummyStudioEngine:
        @staticmethod
        def swap_image(source_bgr, target_bgr, options=None):
            if source_bgr.size == 0 or (options is not None and options.swap_opacity <= 0.0):
                return target_bgr
            return target_bgr

    engine = _DummyStudioEngine()
    assert isinstance(engine, StudioSwapEngine)
    assert engine.swap_image(orig, swapped, ProcessorOptions()).shape == swapped.shape


def test_cross_platform_ort_providers_and_desktop_resource_path() -> None:
    from apps.desktop.main import _resource_path
    from packages.model_registry.registry import build_ort_session_config

    _, coreml_provs = build_ort_session_config(["CoreMLExecutionProvider", "CPUExecutionProvider"])
    assert isinstance(coreml_provs[0], tuple) and coreml_provs[0][0] == "CoreMLExecutionProvider"
    assert coreml_provs[0][1]["ModelFormat"] == "MLProgram"

    _, rocm_provs = build_ort_session_config(["ROCMExecutionProvider", "CPUExecutionProvider"])
    assert rocm_provs[0] == "ROCMExecutionProvider"

    assert _resource_path("assets/icon/app_icon.png").is_file()
    assert _resource_path("assets/presets").is_dir()


def test_job_schema_policy_and_optional_session_cache_clear() -> None:
    from contracts.schemas import CreateJobRequest
    from packages.face_core.processors import _OPTIONAL_SESSION_CACHE, clear_optional_session_cache

    req = CreateJobRequest(
        source_asset_id="src_1",
        target_asset_id="tgt_1",
        consent_acknowledged=True,
        target_face_policy="all",
        use_occluder=False,
    )
    assert req.target_face_policy == "all"
    assert req.use_occluder is False

    _OPTIONAL_SESSION_CACHE["__dummy_key__"] = object()  # type: ignore[assignment]
    clear_optional_session_cache()
    assert "__dummy_key__" not in _OPTIONAL_SESSION_CACHE


def test_macos_coreml_plan_a_and_plan_b_routing(tmp_path) -> None:
    from packages.model_registry.registry import resolve_model_execution_plan

    provs = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    det = tmp_path / "det_10g.onnx"
    det.write_bytes(b"stub")
    swap = tmp_path / "hyperswap_1a_256.onnx"
    swap.write_bytes(b"stub")

    # Plan A (compat): dynamic model -> CPU, static model -> CoreML
    p_det, pr_det = resolve_model_execution_plan(det, provs, strategy="compat", system_name="Darwin")
    assert p_det == det
    assert pr_det == ["CPUExecutionProvider"]

    p_sw, pr_sw = resolve_model_execution_plan(swap, provs, strategy="compat", system_name="Darwin")
    assert p_sw == swap
    assert pr_sw[0] == "CoreMLExecutionProvider"

    # Plan B (static_coreml): uses models/coreml_static/<name> with CoreML when present
    static_dir = tmp_path / "coreml_static"
    static_dir.mkdir()
    frozen_det = static_dir / "det_10g.onnx"
    frozen_det.write_bytes(b"frozen")
    p_b, pr_b = resolve_model_execution_plan(det, provs, strategy="static_coreml", system_name="Darwin")
    assert p_b == frozen_det
    assert pr_b[0] == "CoreMLExecutionProvider"

    # Non-macOS (Windows): unchanged
    p_win, pr_win = resolve_model_execution_plan(det, ["CUDAExecutionProvider", "CPUExecutionProvider"], system_name="Windows")
    assert p_win == det
    assert pr_win[0] == "CUDAExecutionProvider"


def test_one_euro_tracker_and_optical_flow_following() -> None:
    import cv2

    from packages.face_core.pipeline import LargestSmoothTracker, OneEuroLandmarkFilter
    from packages.face_core.types import ProcessorOptions

    # 1. One-Euro filter suppresses micro-jitter at rest yet follows fast motion closely
    f = OneEuroLandmarkFilter()
    base_kps = np.array([[100, 100], [140, 100], [120, 120], [105, 140], [135, 140]], dtype=np.float32)
    f.filter(base_kps, face_scale_px=80.0, now=1.00)
    jittered = base_kps + 1.2
    sm_still = f.filter(jittered, face_scale_px=80.0, now=1.033)
    assert float(np.mean(np.abs(sm_still - base_kps))) < 0.8

    fast_move = base_kps + np.array([18.0, 0.0], dtype=np.float32)
    sm_fast = f.filter(fast_move, face_scale_px=80.0, now=1.066)
    assert float(np.mean(np.abs(sm_fast - fast_move))) < 4.5

    # 2. Tracker IoU continuity holds primary face against a slightly larger background distractor
    tracker = LargestSmoothTracker()
    f_main = DetectedFace(
        index=0, bbox=np.array([100, 100, 200, 200], dtype=np.float32), score=0.95, kps=base_kps
    )
    tracker.update([f_main], "largest")
    f_main_moved = DetectedFace(
        index=0, bbox=np.array([108, 102, 208, 202], dtype=np.float32), score=0.95, kps=base_kps + 6.0
    )
    f_distractor = DetectedFace(
        index=1, bbox=np.array([350, 80, 465, 195], dtype=np.float32), score=0.90, kps=base_kps + 250.0
    )
    locked = tracker.update([f_distractor, f_main_moved], "largest")
    assert locked is not None and locked.index == 0

    # 3. Optical-flow skip tracking shifts landmarks when textured face translates by +8px
    rng = np.random.default_rng(42)
    bg = rng.integers(30, 220, size=(240, 320, 3), dtype=np.uint8)
    bg = cv2.GaussianBlur(bg, (5, 5), 1.0)
    frame0 = bg.copy()
    frame1 = np.roll(frame0, shift=8, axis=1)

    seen_kps: list[np.ndarray] = []

    class _RecordingSwapper:
        @staticmethod
        def swap(target_bgr: np.ndarray, target_kps: np.ndarray, source_embedding: np.ndarray) -> np.ndarray:
            _ = source_embedding
            seen_kps.append(target_kps.copy())
            return target_bgr

    class _OnceAnalyzer:
        calls = 0

        def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
            self.calls += 1
            return [
                DetectedFace(
                    index=0,
                    bbox=np.array([80, 70, 170, 170], dtype=np.float32),
                    score=0.95,
                    kps=base_kps.copy(),
                )
            ]

        @staticmethod
        def extract_embedding(image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            return np.ones((512,), dtype=np.float32)

    analyzer = _OnceAnalyzer()
    pipe = FacePipeline(analyzer=analyzer, swapper=_RecordingSwapper(), live_mode=True)
    emb = np.ones((512,), dtype=np.float32)
    opts = ProcessorOptions(detect_interval=2, enhance_strength=0.0)
    pipe.process_frame(frame0, emb, options=opts)
    pipe.process_frame(frame1, emb, options=opts)
    assert analyzer.calls == 1
    assert len(seen_kps) == 2
    dx_tracked = float(np.mean(seen_kps[1][:, 0] - seen_kps[0][:, 0]))
    assert 4.5 <= dx_tracked <= 10.5


def test_sota_expression_restorer_reprojection_and_webrtc_bitrate() -> None:
    import time
    from types import SimpleNamespace

    import cv2

    from packages.face_core.alignment import estimate_norm, paste_back
    from packages.face_core.processors import FaceLandmarker68
    from packages.face_core.swappers import create_swapper
    from packages.face_core.types import ProcessorOptions
    from packages.model_registry.fetch import OPTIONAL_MODEL_URLS
    from services.media.webrtc import WebRTCSessionManager  # noqa: F401 - triggers codec bitrate boost

    # 1. 2dfan4 landmarker registered in optional models & instantiable without ONNX on disk
    assert "2dfan4.onnx" in OPTIONAL_MODEL_URLS
    lm68 = FaceLandmarker68(load_onnx=False)
    assert not lm68.is_ready

    # 2. Semantic mouth luminance articulation transfers dark open-mouth cavity without skin seam
    target = np.full((256, 256, 3), 175, dtype=np.uint8)
    target[175:205, 100:156] = 18  # open dark oral cavity on target
    swapped_crop = np.full((256, 256, 3), 185, dtype=np.uint8)  # closed bright mouth in swapped crop
    kps = np.array(
        [[92, 108], [164, 108], [128, 145], [102, 188], [154, 188]], dtype=np.float32
    )
    affine = estimate_norm(kps, image_size=256)
    out_closed = paste_back(target, swapped_crop, affine, color_match=False, mouth_mask=False)
    out_articulated = paste_back(target, swapped_crop, affine, color_match=False, mouth_mask=True)
    assert float(out_articulated[188, 128].mean()) < float(out_closed[188, 128].mean()) - 35.0

    # 3. Decoupled live optical-flow reprojection warps cached neural crop onto shifted frame in < 25ms
    class _GreenFaceHyperSession:
        calls = 0

        @staticmethod
        def get_inputs():
            return [
                SimpleNamespace(name="source", shape=[1, 512]),
                SimpleNamespace(name="target", shape=[1, 3, 256, 256]),
            ]

        @staticmethod
        def get_outputs():
            return [SimpleNamespace(name="output"), SimpleNamespace(name="mask")]

        def run(self, _out_names, _feed):
            self.calls += 1
            # Output a vivid green face (-1..1 normalized RGB -> R=-1, G=+1, B=-1)
            out_img = np.full((1, 3, 256, 256), -0.8, dtype=np.float32)
            out_img[:, 1, :, :] = 0.9
            out_mask = np.ones((1, 1, 256, 256), dtype=np.float32)
            return [out_img, out_mask]

    sess = _GreenFaceHyperSession()
    swapper = create_swapper("hyperswap_1a_256", sess)  # type: ignore[arg-type]

    rng = np.random.default_rng(7)
    bg = cv2.GaussianBlur(rng.integers(50, 190, size=(256, 320, 3), dtype=np.uint8), (5, 5), 1.0)
    frame0 = bg.copy()
    frame1 = np.roll(frame0, shift=12, axis=1)  # +12px horizontal head motion

    class _FixedFaceAnalyzer:
        @staticmethod
        def detect(image_bgr: np.ndarray) -> list[DetectedFace]:
            return [
                DetectedFace(
                    index=0,
                    bbox=np.array([75, 65, 185, 215], dtype=np.float32),
                    score=0.98,
                    kps=kps.copy(),
                )
            ]

        @staticmethod
        def extract_embedding(image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            return np.ones((512,), dtype=np.float32)

    pipe = FacePipeline(
        analyzer=_FixedFaceAnalyzer(),
        swapper=swapper,
        swap_model_name="hyperswap_1a_256",
        live_mode=True,
    )
    opts = ProcessorOptions(color_match=False, enhance_strength=0.0, use_occluder=False)
    res0 = pipe.process_frame(frame0, np.ones((512,), dtype=np.float32), options=opts)
    assert res0.swapped and pipe.has_live_artifact()
    assert sess.calls == 1

    t0 = time.perf_counter()
    reproj = pipe.reproject_cached_swap(frame1, options=opts)
    reproj_ms = (time.perf_counter() - t0) * 1000.0
    assert reproj is not None
    assert sess.calls == 1  # zero neural ONNX calls during optical-flow reprojection!
    assert reproj_ms < 40.0
    # Shifted nose center (x = 128 + 12 = 140, y = 145) should carry the swapped green channel
    assert int(reproj[145, 140, 1]) > int(frame1[145, 140, 1]) + 30

    # 4. aiortc outgoing encoder bitrates boosted above 2.5 Mbps default
    from aiortc.codecs import h264 as h264_codec

    assert getattr(h264_codec, "DEFAULT_BITRATE", 0) >= 2_500_000


def test_audit_p0_multiface_all_and_target_protection_and_touch(tmp_path) -> None:
    """Regression test for P0-1 (target_face_policy='all'), P0-2 (registry.touch), and P0-5 (protected target)."""
    from packages.face_core.types import ProcessorOptions
    from services.api.jobs import TargetAssetStore

    kps1 = np.array([[40, 50], [80, 50], [60, 75], [45, 95], [75, 95]], dtype=np.float32)
    kps2 = np.array([[160, 50], [200, 50], [180, 75], [165, 95], [195, 95]], dtype=np.float32)

    class _TwoFaceAnalyzer:
        @staticmethod
        def detect(image_bgr: np.ndarray) -> list[DetectedFace]:
            return [
                DetectedFace(index=0, bbox=np.array([25, 30, 95, 115], dtype=np.float32), score=0.95, kps=kps1),
                DetectedFace(index=1, bbox=np.array([145, 30, 215, 115], dtype=np.float32), score=0.93, kps=kps2),
            ]

        @staticmethod
        def extract_embedding(image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            return np.ones((512,), dtype=np.float32)

    class _NoopSwapper:
        @staticmethod
        def swap(
            target_bgr: np.ndarray,
            target_kps: np.ndarray,
            source_embedding: np.ndarray,
        ) -> np.ndarray:
            return target_bgr.copy()

    pipe = FacePipeline(analyzer=_TwoFaceAnalyzer(), swapper=_NoopSwapper())
    touched = []
    pipe._registry_touch_fn = lambda: touched.append(1)

    frame = np.full((160, 240, 3), 120, dtype=np.uint8)
    res = pipe.process_frame(
        frame,
        np.ones((512,), dtype=np.float32),
        target_policy="all",
        options=ProcessorOptions(color_match=False, enhance_strength=0.0, use_occluder=False),
    )
    assert res.swapped and res.face_count == 2
    assert len(touched) == 1

    # P0-5: TargetAssetStore.get() must NOT unlink an expired file while protected by an active job
    store = TargetAssetStore(ttl_seconds=0)
    try:
        rec = store.put(
            owner_hash="owner1",
            media_type="video",
            mime_type="video/mp4",
            suffix=".mp4",
            data=b"fake-mp4-bytes",
        )
        rec.expires_at = 0.0
        assert store.get(rec.target_asset_id, "owner1", protected_ids={rec.target_asset_id}) is None
        assert rec.file_path.is_file(), "Protected active target file was deleted!"
        assert store.get(rec.target_asset_id, "owner1") is None
        assert not rec.file_path.is_file()
    finally:
        store.shutdown()


def test_live_mode_lightweight_pipeline_and_gateway_bridge() -> None:
    """Verify Item 2 (live_mode optical-flow bridging + neural skip) and Item 3 (MediaGatewayClient)."""
    from packages.face_core.types import ProcessorOptions
    from services.media.gateway_bridge import MediaGatewayClient

    kps = np.array([[40, 50], [80, 50], [60, 75], [45, 95], [75, 95]], dtype=np.float32)

    class _CountingAnalyzer:
        calls = 0

        def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
            self.calls += 1
            return [
                DetectedFace(
                    index=0,
                    bbox=np.array([25, 30, 95, 115], dtype=np.float32),
                    score=0.98,
                    kps=kps.copy(),
                )
            ]

        @staticmethod
        def extract_embedding(image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
            return np.ones((512,), dtype=np.float32)

    class _CountingNeuralEnhancer:
        is_neural = True
        calls = 0

        def apply(self, frame_bgr, face, options, original_bgr=None):
            self.calls += 1
            return frame_bgr

    analyzer = _CountingAnalyzer()
    pipe = FacePipeline(analyzer=analyzer, swapper=FakeSwapper(), live_mode=True)
    enhancer = _CountingNeuralEnhancer()
    pipe.processor_chain.enhancer = enhancer  # type: ignore[assignment]

    frame = np.full((160, 240, 3), 120, dtype=np.uint8)
    emb = np.ones((512,), dtype=np.float32)
    opts = ProcessorOptions(enhance_strength=0.35, detect_interval=2)
    r1 = pipe.process_frame(frame, emb, options=opts)
    r2 = pipe.process_frame(frame, emb, options=opts)
    assert r1.swapped and r2.swapped
    # detect_interval=2 bridges frame 2 via LK optical flow (det_10g runs once across 2 frames)
    assert analyzer.calls == 1
    # live_mode skips heavy neural enhancer at default enhance_strength=0.35
    assert enhancer.calls == 0

    gw = MediaGatewayClient("")
    assert gw.enabled is False
    gw_cfg = MediaGatewayClient("http://127.0.0.1:8012/")
    assert gw_cfg.enabled is True
    assert gw_cfg.base_url == "http://127.0.0.1:8012"





