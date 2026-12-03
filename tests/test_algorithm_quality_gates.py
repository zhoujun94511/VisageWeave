"""White-box algorithm quality gates & regression baselines for VisageWeave.

Every optimization to alignment, tracking, blending, or live scheduling MUST pass these
objective numeric thresholds so regressions (ghosting, eye-bleed, tracking lag, stale-frame
time jumps, or identity degradation) fail immediately in `pytest`.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import fractions
import time
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from aiortc import MediaStreamError, MediaStreamTrack

from packages.face_core.alignment import estimate_norm, paste_back
from packages.face_core.pipeline import FacePipeline, LargestSmoothTracker, OneEuroLandmarkFilter
from packages.face_core.types import DetectedFace, ProcessorOptions
from packages.model_registry import ModelRegistry
from services.media.queue import SessionVideoProcessorTrack

ROOT = Path(__file__).resolve().parents[1]


def _highpass(gray: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    f = gray.astype(np.float32)
    return f - cv2.GaussianBlur(f, (0, 0), sigma)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float32) - float(a.mean())
    b0 = b.astype(np.float32) - float(b.mean())
    denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum())) + 1e-6
    return float((a0 * b0).sum() / denom)


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    a_f, b_f = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a, mu_b = cv2.GaussianBlur(a_f, (11, 11), 1.5), cv2.GaussianBlur(b_f, (11, 11), 1.5)
    s_aa = cv2.GaussianBlur(a_f * a_f, (11, 11), 1.5) - mu_a * mu_a
    s_bb = cv2.GaussianBlur(b_f * b_f, (11, 11), 1.5) - mu_b * mu_b
    s_ab = cv2.GaussianBlur(a_f * b_f, (11, 11), 1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * s_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (s_aa + s_bb + c2)
    return float((num / den).mean())


# --------------------------------------------------------------------------- Gate 1: Zero Ghosting
def test_gate_static_zero_eye_ghosting_and_sharpness() -> None:
    """paste_back must NOT bleed target eye contours into swapped eyes (ghosting gate)."""
    target = np.full((320, 320, 3), 155, dtype=np.uint8)
    # Paint strong high-contrast horizontal stripes across target eye band (y=120..150)
    for y in range(122, 152, 4):
        target[y : y + 2, 95:225] = 25

    # Clean swapped crop with subtle vertical texture (orthogonal to target eye stripes)
    crop = np.full((256, 256, 3), 160, dtype=np.uint8)
    for x in range(40, 216, 6):
        crop[70:190, x : x + 2] = 125

    kps = np.array(
        [[124, 136], [196, 136], [160, 174], [134, 212], [186, 212]], dtype=np.float32
    )
    affine = estimate_norm(kps, image_size=256)
    out = paste_back(
        target,
        crop,
        affine,
        color_match=True,
        mouth_mask=False,
        swap_opacity=1.0,
        enhance_strength=0.35,
        mask_blur=0.3,
    )

    eye_out = cv2.cvtColor(out[122:152, 115:205], cv2.COLOR_BGR2GRAY)
    eye_tgt = cv2.cvtColor(target[122:152, 115:205], cv2.COLOR_BGR2GRAY)
    leak_ncc = _ncc(_highpass(eye_out), _highpass(eye_tgt))
    assert leak_ncc < 0.08, f"Target eye contour leaked into swapped face (ghosting NCC={leak_ncc:.3f})"

    # Background far from face must remain 100% untouched (no halo spill)
    assert np.array_equal(out[0:30, 0:30], target[0:30, 0:30])
    assert np.array_equal(out[290:320, 290:320], target[290:320, 290:320])

    # Interior swapped texture must stay sharp (Laplacian variance preserved)
    face_lap = float(cv2.Laplacian(cv2.cvtColor(out[120:210, 120:200], cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())
    assert face_lap > 40.0, f"Swapped interior overly blurred (lap_var={face_lap:.1f})"


# --------------------------------------------------------------------------- Gate 2: Tracking Lag
def test_gate_tracking_jitter_suppression_and_fast_response() -> None:
    """1-Euro tracker must suppress static jitter yet follow slow & fast head motion with low NME."""
    flt = OneEuroLandmarkFilter()
    base = np.array([[120, 120], [180, 120], [150, 155], [130, 190], [170, 190]], dtype=np.float32)
    iod = float(np.linalg.norm(base[0] - base[1]))  # 60 px
    face_w = 110.0
    dt = 1.0 / 30.0
    t = 10.0

    # 1. Static segment with +/-1.5px Gaussian detector jitter
    rng = np.random.default_rng(123)
    flt.filter(base, face_scale_px=face_w, now=t)
    raw_errs, flt_errs = [], []
    for _ in range(25):
        t += dt
        noisy = base + rng.normal(0.0, 1.5, base.shape).astype(np.float32)
        out = flt.filter(noisy, face_scale_px=face_w, now=t)
        raw_errs.append(float(np.linalg.norm(noisy - base, axis=1).mean()))
        flt_errs.append(float(np.linalg.norm(out - base, axis=1).mean()))
    assert np.mean(flt_errs) < 0.70 * np.mean(raw_errs), (
        f"Static jitter not suppressed: raw={np.mean(raw_errs):.2f} flt={np.mean(flt_errs):.2f}"
    )

    # 2. Slow sinusoidal head movement (no speed-deadzone sluggishness)
    slow_nmes = []
    for k in range(30):
        t += dt
        dx = 30.0 * np.sin(2.0 * np.pi * 0.5 * (k * dt))
        gt = base + np.array([dx, 0.0], dtype=np.float32)
        out = flt.filter(gt, face_scale_px=face_w, now=t)
        slow_nmes.append(float(np.linalg.norm(out - gt, axis=1).mean()) / iod * 100.0)
    assert float(np.mean(slow_nmes)) < 2.5, f"Slow motion NME too high: {np.mean(slow_nmes):.2f}%"
    assert float(np.max(slow_nmes)) < 4.5, f"Slow motion peak NME too high: {np.max(slow_nmes):.2f}%"

    # 3. Sudden fast turn (+14px single-frame jump): must track immediately without heavy lag
    flt.reset()
    flt.filter(base, face_scale_px=face_w, now=20.0)
    jumped = base + np.array([14.0, 0.0], dtype=np.float32)
    out1 = flt.filter(jumped, face_scale_px=face_w, now=20.0 + dt)
    step_tracked = float(np.mean(out1[:, 0] - base[:, 0]))
    assert step_tracked >= 8.5, f"Fast turn 1st-frame lag too high: tracked only {step_tracked:.2f}/14.0px"

    # Also verify tracker continuity lock holds primary face
    tracker = LargestSmoothTracker()
    f0 = DetectedFace(index=0, bbox=np.array([95, 95, 205, 215], np.float32), score=0.95, kps=base)
    assert tracker.update([f0], "largest") is not None


# --------------------------------------------------------------------------- Gate 3: Zero Time-Jump
@pytest.mark.asyncio
async def test_gate_live_queue_zero_stale_frame_time_jump() -> None:
    """Every frame emitted by SessionVideoProcessorTrack must be swapped on THAT exact frame's pose."""

    class _MovingMarkerTrack(MediaStreamTrack):
        kind = "video"

        def __init__(self, n_frames: int = 24) -> None:
            super().__init__()
            self._n = n_frames
            self._i = 0

        async def recv(self) -> av.VideoFrame:
            if self._i >= self._n:
                raise MediaStreamError("done")
            await asyncio.sleep(1.0 / 30.0)
            img = np.zeros((160, 240, 3), dtype=np.uint8)
            cx = 30 + self._i * 7  # moves +7px every 33ms
            # Encode ground-truth center x as a white vertical bar in the top strip
            cv2.rectangle(img, (cx - 4, 50), (cx + 4, 110), (200, 200, 200), -1)
            fr = av.VideoFrame.from_ndarray(img, format="bgr24")
            fr.pts = self._i
            fr.time_base = fractions.Fraction(1, 30)
            self._i += 1
            return fr

    class _MarkerAnalyzer:
        @staticmethod
        def detect(image_bgr: np.ndarray) -> list[DetectedFace]:
            xs = np.where(image_bgr[80, :, 0] > 150)[0]
            cx = float(xs.mean()) if xs.size else 30.0
            kps = np.array(
                [[cx - 10, 70], [cx + 10, 70], [cx, 80], [cx - 8, 92], [cx + 8, 92]],
                dtype=np.float32,
            )
            return [
                DetectedFace(
                    index=0,
                    bbox=np.array([cx - 20, 50, cx + 20, 110], dtype=np.float32),
                    score=0.99,
                    kps=kps,
                )
            ]

        @staticmethod
        def extract_embedding(_img: np.ndarray, _kps: np.ndarray) -> np.ndarray:
            return np.ones((512,), dtype=np.float32)

    class _SlowExactSwapper:
        @staticmethod
        def swap(target_bgr: np.ndarray, target_kps: np.ndarray, _emb: np.ndarray) -> np.ndarray:
            time.sleep(0.055)  # simulate ~55ms GPU inference (< 30 FPS)
            out = target_bgr.copy()
            cx = round(float(target_kps[2, 0]))
            # Paint bright green swapped marker at swapped nose x
            cv2.rectangle(out, (max(0, cx - 3), 72), (min(239, cx + 3), 88), (0, 255, 0), -1)
            return out

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    src = _MovingMarkerTrack(n_frames=24)
    track = SessionVideoProcessorTrack(
        "gate-ses",
        src,
        lambda: FacePipeline(_MarkerAnalyzer(), _SlowExactSwapper(), live_mode=True),
        executor,
        active_backend="test",
    )
    track.update_config(
        generation=2,
        source_embedding=np.ones((512,), dtype=np.float32),
        target_fps=30,
        max_width=240,
        detect_interval=1,
    )

    emitted = 0
    max_pose_err = 0.0
    try:
        while True:
            try:
                fr = await asyncio.wait_for(track.recv(), timeout=1.0)
            except (TimeoutError, asyncio.CancelledError, MediaStreamError):
                break
            bgr = fr.to_ndarray(format="bgr24")
            gt_cx = 30.0 + int(fr.pts) * 7.0
            # Locate green swapped marker in output
            green_xs = np.where((bgr[80, :, 1] > 200) & (bgr[80, :, 0] < 80))[0]
            assert green_xs.size > 0, f"Frame pts={fr.pts} was not swapped!"
            swap_cx = float(green_xs.mean())
            err = abs(swap_cx - gt_cx)
            max_pose_err = max(max_pose_err, err)
            emitted += 1
    finally:
        track.stop()
        executor.shutdown(wait=True, cancel_futures=True)

    assert emitted >= 5, f"Too few frames emitted: {emitted}"
    # Every emitted frame's swapped face must stay tightly locked to that frame's GT pose
    assert max_pose_err <= 3.5, f"Stale-frame / lag pose error exceeded gate: {max_pose_err:.2f}px"


# --------------------------------------------------------------------------- Gate 4: Real ONNX Baseline
def test_gate_real_onnx_live_quality_baseline() -> None:
    """End-to-end real ONNX quality gate (runs when local models exist, skipped in model-less CI)."""
    reg = ModelRegistry()
    if not reg.models_ready():
        pytest.skip("Local ONNX models not installed")

    src_path = ROOT / "assets/presets/source_02.webp"
    tgt_path = ROOT / "assets/presets/target_02.webp"
    if not (src_path.is_file() and tgt_path.is_file()):
        pytest.skip("Preset images missing")

    pipe = FacePipeline.from_registry(reg, prefer_fast_enhancer=True, live_mode=True)
    analyzer = pipe.analyzer
    src_img = cv2.imread(str(src_path))
    tgt_img = cv2.imread(str(tgt_path))
    assert src_img is not None and tgt_img is not None

    sf = max(analyzer.detect(src_img), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    src_emb = analyzer.extract_embedding(src_img, sf.kps)

    # Normalize target portrait into 854x480 stage
    tf0 = max(analyzer.detect(tgt_img), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    scale = 190.0 / float(tf0.bbox[3] - tf0.bbox[1])
    cx, cy = 0.5 * float(tf0.bbox[0] + tf0.bbox[2]), 0.5 * float(tf0.bbox[1] + tf0.bbox[3])
    m0 = np.array([[scale, 0, 427.0 - scale * cx], [0, scale, 250.0 - scale * cy]], dtype=np.float32)
    base = cv2.warpAffine(tgt_img, m0, (854, 480), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    bf = max(analyzer.detect(base), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    kps0 = bf.kps.astype(np.float32)
    center = (float((bf.bbox[0] + bf.bbox[2]) / 2), float((bf.bbox[1] + bf.bbox[3]) / 2))

    opts = ProcessorOptions(
        enhance_strength=0.35, color_match=True, color_match_mode="lab",
        mouth_mask=False, swap_opacity=1.0, detect_interval=2, mask_blur=0.3,
    )

    # Sequence: 4 static + 8 fast head-motion frames
    motions = [(0.0, 0.0, 0.0)] * 4 + [
        (45.0 * np.sin(0.8 * k), 10.0 * np.cos(0.6 * k), 10.0 * np.sin(0.8 * k)) for k in range(1, 9)
    ]
    nmes, ids, ssims, sharps, leaks = [], [], [], [], []
    for idx, (dx, dy, rot) in enumerate(motions):
        mat = cv2.getRotationMatrix2D(center, rot, 1.0).astype(np.float32)
        mat[:, 2] += (dx, dy)
        frame = cv2.warpAffine(base, mat, (854, 480), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        gt_kps = np.hstack([kps0, np.ones((5, 1), np.float32)]) @ mat.T
        iod = float(np.linalg.norm(gt_kps[0] - gt_kps[1]))

        res = pipe.process_frame(frame, src_emb, options=opts)
        assert res.swapped, f"Frame {idx} unexpectedly bypassed: {res.bypass_reason}"
        out = res.image_bgr

        det = analyzer.detect(out)
        assert det, f"No face detected in swapped output frame {idx}"
        f_out = min(det, key=lambda f: float(np.linalg.norm(f.kps.mean(0) - gt_kps.mean(0))))
        nme = float(np.mean(np.linalg.norm(f_out.kps - gt_kps, axis=1))) / iod * 100.0
        emb_out = analyzer.extract_embedding(out, f_out.kps)
        id_sim = float(np.dot(emb_out, src_emb) / (np.linalg.norm(emb_out) * np.linalg.norm(src_emb) + 1e-6))

        # Face ROI & clean per-frame reference check on sample frames
        x0 = max(0, int(gt_kps[:, 0].min() - 40))
        y0 = max(0, int(gt_kps[:, 1].min() - 50))
        x1 = min(854, int(gt_kps[:, 0].max() + 40))
        y1 = min(480, int(gt_kps[:, 1].max() + 45))
        roi_out = cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        roi_tgt = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)

        if idx >= 1:  # skip first warmup frame
            nmes.append(nme)
            ids.append(id_sim)
            if idx in (2, 6, 10):
                # Compare against clean single-frame fresh swap
                f_clean = max(analyzer.detect(frame), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                fake, mask, _t, aff = pipe.swapper.swap_crop(frame, f_clean.kps, src_emb)  # type: ignore[union-attr]
                clean = paste_back(
                    frame, fake, aff, color_match=True, color_match_mode="lab",
                    mouth_mask=False, swap_opacity=1.0, enhance_strength=0.35, mask_blur=0.3, model_mask=mask,
                )
                roi_clean = cv2.cvtColor(clean[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                ssims.append(_ssim_gray(roi_out, roi_clean))
                lap_out = float(cv2.Laplacian(roi_out.astype(np.float32), cv2.CV_32F).var())
                lap_cln = float(cv2.Laplacian(roi_clean.astype(np.float32), cv2.CV_32F).var())
                sharps.append(lap_out / max(lap_cln, 1e-6))
                eb0, eb1 = int(roi_out.shape[0] * 0.25), int(roi_out.shape[0] * 0.50)
                leaks.append(
                    _ncc(_highpass(roi_out[eb0:eb1]), _highpass(roi_tgt[eb0:eb1]))
                    - _ncc(_highpass(roi_clean[eb0:eb1]), _highpass(roi_tgt[eb0:eb1]))
                )

    reg.unload_all()

    # Hard quality gates anchored to real GPU baseline
    assert float(np.mean(nmes)) <= 4.5, f"Tracking NME regressed: {np.mean(nmes):.2f}% > 4.5%"
    assert float(np.max(nmes)) <= 7.0, f"Peak tracking NME regressed: {np.max(nmes):.2f}% > 7.0%"
    assert float(np.mean(ids)) >= 0.68, f"Identity similarity regressed: {np.mean(ids):.3f} < 0.68"
    assert float(np.mean(ssims)) >= 0.95, f"Face SSIM vs clean reference regressed: {np.mean(ssims):.3f} < 0.95"
    assert float(np.mean(sharps)) >= 0.90, f"Sharpness ratio regressed: {np.mean(sharps):.3f} < 0.90"
    assert float(np.max(leaks)) <= 0.03, f"Eye ghosting leakage regressed: {np.max(leaks):.3f} > 0.03"


# --------------------------------------------------------------------------- Gate 5: HW H.264 Roundtrip
def test_gate_hw_h264_encoder_and_roundtrip_quality() -> None:
    """Verify HardwareAcceleratedH264Encoder produces decodable Annex-B NALUs with high PSNR."""
    import av

    from services.media.hw_h264 import HardwareAcceleratedH264Encoder, install_hw_h264_encoder

    active = install_hw_h264_encoder()
    assert active in ("h264_videotoolbox", "h264_nvenc", "libx264")

    img_path = ROOT / "assets/presets/target_01.webp"
    if img_path.is_file():
        src = cv2.resize(cv2.imread(str(img_path)), (480, 640))
    else:
        rng = np.random.default_rng(7)
        src = rng.integers(30, 225, (640, 480, 3), dtype=np.uint8)

    enc = HardwareAcceleratedH264Encoder()
    enc.target_bitrate = 4_000_000
    dec = av.CodecContext.create("h264", "r")

    decoded_frames: list[np.ndarray] = []
    emitted_pkts = 0
    t0 = time.perf_counter()
    for i in range(15):
        shift_x = float(i * 2)
        mat = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, 0.0]], dtype=np.float32)
        bgr = cv2.warpAffine(src, mat, (480, 640), borderMode=cv2.BORDER_REFLECT)
        vf = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        vf.pts = i
        vf.time_base = fractions.Fraction(1, 30)
        nalus = list(enc._encode_frame(vf, force_keyframe=(i == 0)))
        if not nalus:
            continue
        emitted_pkts += 1
        bitstream = b"".join(b"\x00\x00\x00\x01" + n for n in nalus)
        for out_f in dec.decode(av.Packet(bitstream)):
            decoded_frames.append(out_f.to_ndarray(format="bgr24"))
    encode_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    assert emitted_pkts >= 13, f"Too few H.264 encoded frames emitted: {emitted_pkts}/15"
    assert len(decoded_frames) >= 12, f"Expected >=12 decoded frames, got {len(decoded_frames)}"
    # Compare first keyframe PSNR
    mse = float(np.mean((src.astype(np.float32) - decoded_frames[0].astype(np.float32)) ** 2))
    psnr = 20.0 * np.log10(255.0 / np.sqrt(max(mse, 1e-6)))
    assert psnr >= 30.0, f"H.264 keyframe PSNR too low: {psnr:.2f} dB"
    assert encode_ms <= 35.0, f"H.264 encode too slow: {encode_ms:.2f} ms/frame"


# --------------------------------------------------------------------------- Gate 6: 68-pt Mouth Polygon
def test_gate_68pt_mouth_polygon_mask_precision() -> None:
    """Verify 68-point lip polygon mask stays tightly localized to the mouth with zero eye bleed."""
    from packages.face_core.alignment import _build_mouth_zone_from_polygon

    up_w, up_h = 512, 512
    affine_hi = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    # Synthetic 20-point lip ring centered at (256, 405) with radius (62, 26)
    angles = np.linspace(0.0, 2.0 * np.pi, 20, endpoint=False)
    mouth_poly = np.stack(
        [256.0 + 62.0 * np.cos(angles), 405.0 + 26.0 * np.sin(angles)],
        axis=-1,
    ).astype(np.float32)

    zone = _build_mouth_zone_from_polygon(up_w, up_h, mouth_poly, affine_hi)
    assert zone is not None
    assert zone.shape == (up_h, up_w)
    # Center of mouth must have near-1.0 weight
    assert float(zone[405, 256]) >= 0.90, f"Mouth center weight too low: {zone[405, 256]:.3f}"
    # Eye band (y=170..230) must have strictly zero leakage
    assert float(zone[170:230, :].max()) == 0.0, "Mouth polygon mask leaked into eye region!"
    # Fallback on invalid input must cleanly return None
    assert _build_mouth_zone_from_polygon(up_w, up_h, np.zeros((2, 2), dtype=np.float32), affine_hi) is None


# --------------------------------------------------------------------------- Gate 7: White-Box Multi-Angle Seam/Lighting
def test_gate_whitebox_frontal_profile_roll_seam_and_lighting() -> None:
    """White-box gate across frontal, side-lit, 3/4 profile, and ±25° roll for Cloud Studio & Cloud Live."""
    from packages.face_core.alignment import norm_crop

    reg = ModelRegistry()
    if not reg.models_ready():
        pytest.skip("Local ONNX models not installed")

    src_path = ROOT / "assets/presets/source_04.webp"
    t01_path = ROOT / "assets/presets/target_01.webp"
    t02_path = ROOT / "assets/presets/target_02.webp"
    t06_path = ROOT / "assets/presets/target_06.webp"
    if not all(p.is_file() for p in (src_path, t01_path, t02_path, t06_path)):
        pytest.skip("Preset images missing")

    pipe_studio = FacePipeline.from_registry(reg, live_mode=False)
    pipe_live = FacePipeline.from_registry(reg, live_mode=True)
    src_bgr = cv2.imread(str(src_path))
    t01 = cv2.imread(str(t01_path))
    t02 = cv2.imread(str(t02_path))
    t06 = cv2.imread(str(t06_path))
    assert src_bgr is not None and t01 is not None and t02 is not None and t06 is not None

    sf = max(pipe_studio.analyzer.detect(src_bgr), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    src_emb = pipe_studio.analyzer.extract_embedding(src_bgr, sf.kps)
    se = src_emb.astype(np.float32).ravel()
    se /= max(1e-6, float(np.linalg.norm(se)))

    h, w = t01.shape[:2]
    t01_rot = cv2.warpAffine(
        t01,
        cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 25.0, 1.0),
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    cases = [
        ("frontal", t01),
        ("sidelit", t02),
        ("profile_yaw037", t06),
        ("roll_25deg", t01_rot),
    ]
    opts = ProcessorOptions()

    try:
        for case_name, img in cases:
            faces = pipe_studio.analyzer.detect(img)
            assert faces, f"No face detected in white-box case {case_name}"
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            orig_c, aff = norm_crop(img, face.kps, image_size=256, template="arcface_128_v2")
            xseg = pipe_studio.processor_chain.occluder.compute_mask(orig_c)
            assert xseg is not None, "XSeg occluder mask must be active for white-box probe"

            ring = (xseg > 0.15) & (xseg < 0.85)
            bg_mask = xseg < 0.08
            core = xseg > 0.70

            orig_gray = cv2.cvtColor(orig_c, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g_orig = cv2.Sobel(orig_gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(orig_gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
            orig_l = cv2.GaussianBlur(cv2.cvtColor(orig_c, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32), (0, 0), 22.0)

            for mode_name, pipe in (("studio", pipe_studio), ("live", pipe_live)):
                pipe.clear_live_cache()
                res = pipe.process_frame(img, src_emb, "largest", opts)
                assert res.swapped, f"{case_name}/{mode_name} unexpectedly bypassed"
                out_bgr = res.image_bgr

                out_faces = pipe.analyzer.detect(out_bgr)
                eval_kps = (
                    max(out_faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).kps
                    if out_faces
                    else face.kps
                )
                oe = pipe.analyzer.extract_embedding(out_bgr, eval_kps).astype(np.float32).ravel()
                oe /= max(1e-6, float(np.linalg.norm(oe)))
                id_sim = float(oe @ se)

                out_c = cv2.warpAffine(out_bgr, aff, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                out_gray = cv2.cvtColor(out_c, cv2.COLOR_BGR2GRAY).astype(np.float32)
                g_out = cv2.Sobel(out_gray, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(out_gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
                seam_ratio = float(np.sqrt(g_out[ring]).mean() / max(1.0, float(np.sqrt(g_orig[ring]).mean())))
                bg_leak = float(np.abs(out_c[bg_mask].astype(np.float32) - orig_c[bg_mask].astype(np.float32)).mean())
                out_l = cv2.GaussianBlur(cv2.cvtColor(out_c, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32), (0, 0), 22.0)
                illum_err = float(np.abs(out_l[core] - orig_l[core]).mean())

                assert id_sim >= 0.42, f"{case_name}/{mode_name} id_sim too low: {id_sim:.3f}"
                assert seam_ratio <= 1.25, f"{case_name}/{mode_name} hard seam detected: {seam_ratio:.2f}"
                assert bg_leak <= 1.20, f"{case_name}/{mode_name} background spill too high: {bg_leak:.2f}"
                assert illum_err <= 6.0, f"{case_name}/{mode_name} directional lighting flattened: {illum_err:.2f}"
    finally:
        reg.unload_all()
