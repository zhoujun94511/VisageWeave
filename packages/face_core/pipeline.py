"""Per-session face-swap pipeline with explicit bypass and tracking."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from packages.model_registry import ModelRegistry

from .alignment import AlignTemplate, estimate_norm, estimate_yaw_ratio, paste_back
from .arcface import ArcFaceRecognizer
from .inswapper import InswapperModel
from .processors import ComposableProcessorChain
from .scrfd import SCRFDDetector
from .swappers import AlphaFaceModel, create_swapper
from .types import (
    DetectedFace,
    FaceAnalyzer,
    FaceTracker,
    PipelineStats,
    ProcessorOptions,
    SwapModel,
)


@dataclass
class PipelineResult:
    image_bgr: np.ndarray
    swapped: bool
    bypass_reason: str | None
    stats: PipelineStats
    face_count: int


@dataclass
class LiveSwapArtifact:
    swapped_crop_bgr: np.ndarray
    model_mask: np.ndarray | None
    template: AlignTemplate
    ref_face: DetectedFace
    ref_gray_half: np.ndarray
    enhance_strength: float
    post_opts: ProcessorOptions
    created_mono: float
    occlusion_mask: np.ndarray | None = None
    mouth_polygon: np.ndarray | None = None
    yaw_ratio: float = 0.0


class OneEuroLandmarkFilter:
    """Casiez et al. (2012) 1-Euro Filter for 2D facial landmarks.

    Eliminates sub-pixel detector jitter when the head is stationary while scaling
    the low-pass cutoff linearly with normalized landmark velocity (`beta`), so fast
    head movements and turns track with virtually zero lag.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 25.0,
        d_cutoff: float = 3.5,
        speed_deadzone: float = 0.18,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.speed_deadzone = speed_deadzone
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _smoothing_factor(te: float, cutoff: float | np.ndarray) -> float | np.ndarray:
        r = 2.0 * math.pi * cutoff * te
        return r / (r + 1.0)

    def filter(self, kps: np.ndarray, face_scale_px: float, now: float | None = None) -> np.ndarray:
        ts = now if now is not None else time.monotonic()
        x_prev = self._x_prev
        if x_prev is None or self._t_prev is None or x_prev.shape != kps.shape:
            x_init = kps.astype(np.float32).copy()
            self._x_prev = x_init
            self._dx_prev = np.zeros_like(x_init)
            self._t_prev = ts
            return x_init.copy()

        te = max(1.0 / 120.0, min(0.25, ts - self._t_prev))
        self._t_prev = ts
        scale = max(16.0, float(face_scale_px))

        # Reset filter immediately on scene cut / teleport (> 45% of face width)
        jump_rel = float(np.mean(np.linalg.norm(kps - x_prev, axis=1))) / scale
        if jump_rel > 0.45:
            x_reset = kps.astype(np.float32).copy()
            self._x_prev = x_reset
            self._dx_prev = np.zeros_like(x_reset)
            return x_reset.copy()

        dx = (kps - x_prev) / te
        a_d = float(self._smoothing_factor(te, self.d_cutoff))
        dx_prev = self._dx_prev if self._dx_prev is not None else np.zeros_like(x_prev)
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev

        # Normalize speed by face width (face-widths per second) with a micro-jitter deadzone
        speed_norm = np.linalg.norm(dx_hat, axis=1, keepdims=True) / scale
        speed_eff = np.maximum(0.0, speed_norm - self.speed_deadzone)
        cutoff = self.min_cutoff + self.beta * speed_eff
        a = self._smoothing_factor(te, cutoff)
        x_hat = np.asarray(a * kps + (1.0 - a) * x_prev, dtype=np.float32)

        self._x_prev = x_hat
        self._dx_prev = np.asarray(dx_hat, dtype=np.float32)
        return x_hat.copy()


def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    w = max(0.0, xx2 - xx1)
    h = max(0.0, yy2 - yy1)
    inter = w * h
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / (area_a + area_b - inter + 1e-6)


class LargestSmoothTracker:
    """Selects and tracks the primary face with IoU continuity + 1-Euro landmark filtering."""

    def __init__(self, alpha: float = 0.65) -> None:
        self._alpha = alpha
        self._prev_bbox: np.ndarray | None = None
        self._one_euro = OneEuroLandmarkFilter()

    def reset(self) -> None:
        self._prev_bbox = None
        self._one_euro.reset()

    def update(self, faces: list[DetectedFace], policy: str) -> DetectedFace | None:
        if not faces:
            self.reset()
            return None
        if policy == "reject_multi" and len(faces) > 1:
            self.reset()
            return None

        best: DetectedFace | None = None
        if self._prev_bbox is not None and len(faces) > 1:
            prev_cx = 0.5 * float(self._prev_bbox[0] + self._prev_bbox[2])
            prev_cy = 0.5 * float(self._prev_bbox[1] + self._prev_bbox[3])
            prev_w = max(16.0, float(self._prev_bbox[2] - self._prev_bbox[0]))
            prev_area = prev_w * max(16.0, float(self._prev_bbox[3] - self._prev_bbox[1]))
            best_score = -1.0
            for cand in faces:
                iou = _bbox_iou(cand.bbox, self._prev_bbox)
                cx = 0.5 * float(cand.bbox[0] + cand.bbox[2])
                cy = 0.5 * float(cand.bbox[1] + cand.bbox[3])
                dist_rel = math.hypot(cx - prev_cx, cy - prev_cy) / prev_w
                area = max(0.0, float(cand.bbox[2] - cand.bbox[0])) * max(
                    0.0, float(cand.bbox[3] - cand.bbox[1])
                )
                if (iou > 0.20 or dist_rel < 0.55) and area >= 0.40 * prev_area:
                    continuity = iou + max(0.0, 1.0 - dist_rel) * 0.5
                    if continuity > best_score:
                        best_score = continuity
                        best = cand

        if best is None:
            selected: DetectedFace = max(
                faces,
                key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0]))
                * max(0.0, float(f.bbox[3] - f.bbox[1])),
            )
            if self._prev_bbox is not None and _bbox_iou(selected.bbox, self._prev_bbox) < 0.05:
                self._one_euro.reset()
        else:
            selected = best

        box_w = max(16.0, float(selected.bbox[2] - selected.bbox[0]))
        smoothed_kps = self._one_euro.filter(selected.kps, face_scale_px=box_w)
        self._prev_bbox = selected.bbox.copy()
        return DetectedFace(
            index=selected.index,
            bbox=selected.bbox.copy(),
            score=selected.score,
            kps=smoothed_kps,
            embedding=selected.embedding,
        )


class ONNXFaceAnalyzer:
    """Wraps SCRFD + ArcFace from a ModelRegistry."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self._detector: SCRFDDetector | None = None
        self._recognizer: ArcFaceRecognizer | None = None

    def _ensure_loaded(self) -> None:
        self.registry.touch()
        if self._detector is None:
            self._detector = SCRFDDetector(self.registry.get_session("detector"))
        if self._recognizer is None:
            self._recognizer = ArcFaceRecognizer(self.registry.get_session("recognizer"))

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        self._ensure_loaded()
        assert self._detector is not None
        return self._detector.detect(image_bgr)

    def extract_embedding(self, image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        self._ensure_loaded()
        assert self._recognizer is not None
        return self._recognizer.extract_embedding(image_bgr, kps)


_DML_RUN_LOCK = threading.Lock()


DML_RUN_LOCK = _DML_RUN_LOCK


class FacePipeline:
    """Stateless-weights / per-session-tracker real-time face swap pipeline."""

    def __init__(
        self,
        analyzer: FaceAnalyzer,
        swapper: SwapModel,
        tracker: FaceTracker | None = None,
        serialize_inference: bool = False,
        processor_chain: ComposableProcessorChain | None = None,
        swap_model_name: str = "inswapper_128",
        live_mode: bool = False,
    ) -> None:
        self.analyzer = analyzer
        self.swapper = swapper
        self.tracker = tracker or LargestSmoothTracker()
        self._serialize_inference = serialize_inference
        if processor_chain is not None:
            self.processor_chain = processor_chain
        else:
            is_real_swapper = isinstance(swapper, (InswapperModel, AlphaFaceModel))
            self.processor_chain = ComposableProcessorChain(load_onnx=is_real_swapper, prefer_fast=live_mode)
        self.swap_model_name = swap_model_name
        self.live_mode = live_mode
        self._registry_touch_fn: Callable[[], None] | None = None
        self._cached_face: DetectedFace | None = None
        self._skip_counter: int = 0
        self._prev_gray_half: np.ndarray | None = None
        self._missed_live_frames: int = 0
        self._live_cache_lock = threading.Lock()
        self._latest_live_artifact: LiveSwapArtifact | None = None
        self._multi_face_filters: list[tuple[np.ndarray, OneEuroLandmarkFilter]] = []

    def clear_live_cache(self) -> None:
        """Reset temporal tracker state and invalidate any cached live swap crop."""
        self.tracker.reset()
        self._cached_face = None
        self._skip_counter = 0
        self._prev_gray_half = None
        self._missed_live_frames = 0
        self.processor_chain.occluder._cached_mask = None
        self.processor_chain.occluder._skip_counter = 0
        self._multi_face_filters: list[tuple[np.ndarray, OneEuroLandmarkFilter]] = []
        with self._live_cache_lock:
            self._latest_live_artifact = None

    def has_live_artifact(self) -> bool:
        with self._live_cache_lock:
            art = self._latest_live_artifact
        return art is not None and (time.monotonic() - art.created_mono) <= 0.35

    @classmethod
    def from_registry(
        cls,
        registry: ModelRegistry,
        *,
        prefer_fast_enhancer: bool = False,
        live_mode: bool = False,
    ) -> FacePipeline:
        analyzer = ONNXFaceAnalyzer(registry)
        swapper_spec = next(s for s in registry.specs if s.role == "swapper")
        swapper_path: Path = registry.resolve_path(swapper_spec)
        swapper = create_swapper(
            model_name=swapper_spec.name,
            session=registry.get_session("swapper"),
            model_path=swapper_path,
        )
        serialize = "DmlExecutionProvider" in registry.active_backend
        pipe = cls(
            analyzer=analyzer,
            swapper=swapper,
            serialize_inference=serialize,
            processor_chain=ComposableProcessorChain(
                models_dir=registry.models_dir,
                prefer_fast=prefer_fast_enhancer or live_mode,
            ),
            swap_model_name=swapper_spec.name,
            live_mode=live_mode,
        )
        pipe._registry_touch_fn = registry.touch
        return pipe

    @staticmethod
    def _to_half_gray(bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if w > 320 and h > 240:
            small = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _track_kps_lk(
        prev_gray: np.ndarray | None,
        curr_gray: np.ndarray,
        face: DetectedFace,
        frame_shape: tuple[int, int],
        max_rel_shift: float = 0.18,
    ) -> tuple[DetectedFace | None, bool]:
        """Stateless forward-backward pyramidal LK optical-flow tracker for 5-point landmarks."""
        if prev_gray is None or prev_gray.shape != curr_gray.shape or face.kps.shape != (5, 2):
            return face, False

        fh, fw = frame_shape
        gh, gw = curr_gray.shape[:2]
        sx, sy = float(gw) / max(1.0, float(fw)), float(gh) / max(1.0, float(fh))
        inv_sx, inv_sy = 1.0 / sx, 1.0 / sy

        # Build 9-point constellation (5 facial landmarks + 4 mid-cheek/bridge anchors)
        kps = face.kps.astype(np.float32)
        extra = np.array(
            [
                0.5 * (kps[0] + kps[1]),  # nasal bridge
                0.5 * (kps[0] + kps[3]),  # left cheek
                0.5 * (kps[1] + kps[4]),  # right cheek
                0.5 * (kps[3] + kps[4]),  # mouth center
            ],
            dtype=np.float32,
        )
        pts0_full = np.vstack([kps, extra])
        pts0 = (pts0_full * np.array([sx, sy], dtype=np.float32)).reshape(-1, 1, 2)

        lk_params = {
            "winSize": (21, 21),
            "maxLevel": 3,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        }
        pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None, **lk_params)  # type: ignore[call-overload]
        if pts1 is None or st_fwd is None:
            return face, False

        valid_fwd = st_fwd.reshape(-1) == 1
        if int(np.count_nonzero(valid_fwd)) < 4:
            if float(curr_gray.std()) < 2.0:
                return face, False
            return None, True

        pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, pts1, None, **lk_params)  # type: ignore[call-overload]
        if pts0_back is None or st_bwd is None:
            return None, True

        fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
        good = valid_fwd & (st_bwd.reshape(-1) == 1) & (fb_err < 2.5)
        if int(np.count_nonzero(good)) < 4:
            return None, True

        src_pts = pts0_full[good]
        dst_pts = pts1.reshape(-1, 2)[good] * np.array([inv_sx, inv_sy], dtype=np.float32)
        box_w = max(16.0, float(face.bbox[2] - face.bbox[0]))
        med_shift = float(np.median(np.linalg.norm(dst_pts - src_pts, axis=1)))
        if med_shift > max_rel_shift * box_w:
            return None, True

        mat, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if mat is None:
            delta = np.median(dst_pts - src_pts, axis=0).astype(np.float32)
            new_kps = kps + delta
            new_bbox = face.bbox.copy()
            new_bbox[0::2] += delta[0]
            new_bbox[1::2] += delta[1]
        else:
            m32 = mat.astype(np.float32)
            ones = np.ones((5, 1), dtype=np.float32)
            new_kps = np.hstack([kps, ones]) @ m32.T
            b_corners = np.array(
                [[face.bbox[0], face.bbox[1], 1.0], [face.bbox[2], face.bbox[3], 1.0]],
                dtype=np.float32,
            ) @ m32.T
            new_bbox = np.array(
                [b_corners[0, 0], b_corners[0, 1], b_corners[1, 0], b_corners[1, 1]],
                dtype=np.float32,
            )

        return (
            DetectedFace(
                index=face.index,
                bbox=new_bbox,
                score=face.score,
                kps=new_kps.astype(np.float32),
                embedding=face.embedding,
            ),
            False,
        )

    def _track_face_optical_flow(
        self,
        curr_gray: np.ndarray,
        face: DetectedFace,
        frame_shape: tuple[int, int],
    ) -> tuple[DetectedFace | None, bool]:
        return self._track_kps_lk(
            self._prev_gray_half, curr_gray, face, frame_shape, max_rel_shift=0.18
        )

    def reproject_cached_swap(
        self,
        target_bgr: np.ndarray,
        options: ProcessorOptions | None = None,
    ) -> np.ndarray | None:
        """Reproject the latest neural swapped crop onto a new camera frame via LK flow (~2ms)."""
        if target_bgr.ndim != 3:
            return None
        with self._live_cache_lock:
            art = self._latest_live_artifact
        if art is None or (time.monotonic() - art.created_mono) > 0.50:
            return None

        curr_gray = self._to_half_gray(target_bgr)
        tracked, failed = self._track_kps_lk(
            art.ref_gray_half,
            curr_gray,
            art.ref_face,
            target_bgr.shape[:2],
            max_rel_shift=0.45,
        )
        if failed or tracked is None:
            return None

        opts = options or art.post_opts
        crop_sz = int(art.swapped_crop_bgr.shape[1])
        affine = estimate_norm(tracked.kps, image_size=crop_sz, template=art.template)
        return paste_back(
            target_bgr,
            art.swapped_crop_bgr,
            affine,
            color_match=opts.color_match,
            color_match_mode=opts.color_match_mode,
            mouth_mask=opts.mouth_mask,
            swap_opacity=opts.swap_opacity,
            enhance_strength=art.enhance_strength,
            mask_blur=opts.mask_blur,
            face_scale=opts.face_scale,
            model_mask=art.model_mask,
            mouth_polygon=None,
            yaw_ratio=art.yaw_ratio,
            occlusion_mask=art.occlusion_mask,
        )

    def process_frame(
        self,
        target_bgr: np.ndarray,
        source_embedding: np.ndarray,
        target_policy: Literal["largest", "reject_multi", "all"] = "largest",
        options: ProcessorOptions | None = None,
    ) -> PipelineResult:
        if self._registry_touch_fn is not None:
            self._registry_touch_fn()
        opts = options or ProcessorOptions()
        if self._serialize_inference:
            with _DML_RUN_LOCK:
                return self._process_frame_impl(
                    target_bgr, source_embedding, target_policy, opts
                )
        return self._process_frame_impl(target_bgr, source_embedding, target_policy, opts)

    def _process_frame_impl(
        self,
        target_bgr: np.ndarray,
        source_embedding: np.ndarray,
        target_policy: Literal["largest", "reject_multi", "all"] = "largest",
        options: ProcessorOptions | None = None,
    ) -> PipelineResult:
        opts = options or ProcessorOptions()
        t0 = time.perf_counter()
        curr_gray = (
            self._to_half_gray(target_bgr)
            if (self.live_mode or opts.detect_interval > 1) and target_bgr.ndim == 3
            else None
        )
        effective_det_interval = opts.detect_interval
        cached = self._cached_face
        use_cached = (
            effective_det_interval > 1
            and target_policy == "largest"
            and cached is not None
            and self._skip_counter < (effective_det_interval - 1)
        )
        faces: list[DetectedFace] = []
        used_lk_skip = False
        if use_cached and cached is not None:
            if curr_gray is not None:
                tracked, force_redetect = self._track_face_optical_flow(
                    curr_gray, cached, target_bgr.shape[:2]
                )
                if not force_redetect and tracked is not None:
                    self._skip_counter += 1
                    faces = [tracked]
                    used_lk_skip = True
            else:
                self._skip_counter += 1
                faces = [cached]
                used_lk_skip = True

        if not used_lk_skip:
            self._skip_counter = 0
            faces = self.analyzer.detect(target_bgr)
            # In live mode, bridge 1-2 frame motion-blur detector dropouts via LK optical flow
            # so fast head turns never flash the raw unswapped face.
            if (
                not faces
                and self.live_mode
                and cached is not None
                and curr_gray is not None
                and self._missed_live_frames < 2
            ):
                bridged, _ = self._track_face_optical_flow(
                    curr_gray, cached, target_bgr.shape[:2]
                )
                if bridged is not None:
                    self._missed_live_frames += 1
                    faces = [bridged]
            elif faces:
                self._missed_live_frames = 0

        if curr_gray is not None:
            self._prev_gray_half = curr_gray
        t_det = time.perf_counter()

        if not faces:
            self._cached_face = None
            self._missed_live_frames = 0
            self.tracker.reset()
            with self._live_cache_lock:
                self._latest_live_artifact = None
            return PipelineResult(
                image_bgr=target_bgr,
                swapped=False,
                bypass_reason="no_target_face",
                stats=PipelineStats(
                    detect_ms=(t_det - t0) * 1000.0,
                    total_ms=(t_det - t0) * 1000.0,
                ),
                face_count=0,
            )

        if target_policy == "reject_multi" and len(faces) > 1:
            self._cached_face = None
            self._missed_live_frames = 0
            self.tracker.reset()
            with self._live_cache_lock:
                self._latest_live_artifact = None
            return PipelineResult(
                image_bgr=target_bgr,
                swapped=False,
                bypass_reason="multiple_target_faces",
                stats=PipelineStats(
                    detect_ms=(t_det - t0) * 1000.0,
                    total_ms=(t_det - t0) * 1000.0,
                ),
                face_count=len(faces),
            )

        # Live 256px models (HyperSwap / AlphaFace) already output crisp 256px crops (and HyperSwap
        # includes its own learned occlusion/jawline mask). Keep heavy neural restoration (70ms+)
        # for offline Studio jobs or explicit high-strength live mode (> 0.65) so Live runs at 15-25 FPS.
        has_native_swap_mask = isinstance(self.swapper, AlphaFaceModel) and self.swapper.has_native_mask
        run_neural_post = (
            self.processor_chain.has_neural_enhancer
            and opts.enhance_strength > 0.05
            and (not self.live_mode or opts.enhance_strength > 0.75)
        )
        swap_opts = replace(opts, enhance_strength=0.0) if run_neural_post else opts
        if self.live_mode:
            post_opts = replace(
                opts,
                use_occluder=opts.use_occluder and not has_native_swap_mask,
                detect_interval=max(3, effective_det_interval),
                enhance_strength=opts.enhance_strength if run_neural_post else 0.0,
            )
        else:
            # Avoid double non-neural sharpening when paste_back already applied _apply_detail_enhance
            post_opts = replace(
                opts,
                enhance_strength=opts.enhance_strength if run_neural_post else 0.0,
            )

        if target_policy == "all":
            out_bgr = target_bgr
            t_swap_acc = 0.0
            t_enh_acc = 0.0
            per_face_opts = replace(post_opts, detect_interval=1)
            multi_filters: list[tuple[np.ndarray, OneEuroLandmarkFilter]] = getattr(
                self, "_multi_face_filters", []
            )
            next_multi_filters: list[tuple[np.ndarray, OneEuroLandmarkFilter]] = []
            claimed_indices: set[int] = set()
            now_ts = time.monotonic()
            for face in faces:
                matched_flt: OneEuroLandmarkFilter | None = None
                matched_idx = -1
                best_iou = 0.25
                for f_idx, (prev_box, flt) in enumerate(multi_filters):
                    if f_idx in claimed_indices:
                        continue
                    iou_val = _bbox_iou(prev_box, face.bbox)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        matched_flt = flt
                        matched_idx = f_idx
                if matched_idx >= 0:
                    claimed_indices.add(matched_idx)
                active_flt: OneEuroLandmarkFilter = (
                    matched_flt if matched_flt is not None else OneEuroLandmarkFilter()
                )
                fw = max(16.0, float(face.bbox[2] - face.bbox[0]))
                smooth_kps = active_flt.filter(face.kps, face_scale_px=fw, now=now_ts)
                next_multi_filters.append((face.bbox.copy(), active_flt))
                smooth_face = replace(face, kps=smooth_kps)

                pre_swap_bgr = out_bgr
                ts0 = time.perf_counter()
                face_opts = per_face_opts
                if isinstance(self.swapper, (InswapperModel, AlphaFaceModel)):
                    bgr_fake, native_mask, _tmpl, affine = self.swapper.swap_crop(
                        out_bgr, smooth_kps, source_embedding
                    )
                    mouth_poly: np.ndarray | None = None
                    if swap_opts.mouth_mask and self.processor_chain.landmarker.is_neural:
                        pts_68 = self.processor_chain.landmarker.detect_68(out_bgr, face.bbox)
                        if pts_68 is not None and pts_68.shape[0] >= 68:
                            mouth_poly = pts_68[48:68]
                    occ_mask: np.ndarray | None = None
                    if per_face_opts.use_occluder and self.processor_chain.occluder.is_ready:
                        occ_mask = self.processor_chain.occluder.compute_aligned_mask(
                            out_bgr, smooth_face, detect_interval=1
                        )
                    out_bgr = paste_back(
                        out_bgr,
                        bgr_fake,
                        affine,
                        color_match=swap_opts.color_match,
                        color_match_mode=swap_opts.color_match_mode,
                        mouth_mask=swap_opts.mouth_mask,
                        swap_opacity=swap_opts.swap_opacity,
                        enhance_strength=swap_opts.enhance_strength,
                        mask_blur=swap_opts.mask_blur,
                        face_scale=swap_opts.face_scale,
                        model_mask=native_mask,
                        mouth_polygon=mouth_poly,
                        yaw_ratio=estimate_yaw_ratio(smooth_kps, affine),
                        occlusion_mask=occ_mask,
                    )
                    expr_will_run = (
                        per_face_opts.expression_restore
                        and self.processor_chain.expression_restorer.is_ready
                    )
                    if occ_mask is not None and not run_neural_post and not expr_will_run:
                        face_opts = replace(per_face_opts, use_occluder=False)
                else:
                    out_bgr = self.swapper.swap(out_bgr, smooth_kps, source_embedding)
                ts1 = time.perf_counter()
                out_bgr = self.processor_chain.run(
                    out_bgr, smooth_face, face_opts, original_bgr=pre_swap_bgr
                )
                ts2 = time.perf_counter()
                t_swap_acc += (ts1 - ts0) * 1000.0
                t_enh_acc += (ts2 - ts1) * 1000.0
            self._multi_face_filters = next_multi_filters
            t_end = time.perf_counter()
            return PipelineResult(
                image_bgr=out_bgr,
                swapped=True,
                bypass_reason=None,
                stats=PipelineStats(
                    detect_ms=(t_det - t0) * 1000.0,
                    swap_ms=t_swap_acc,
                    enhance_ms=t_enh_acc,
                    total_ms=(t_end - t0) * 1000.0,
                ),
                face_count=len(faces),
            )

        selected = self.tracker.update(faces, target_policy)
        if selected is None:
            self._cached_face = None
            with self._live_cache_lock:
                self._latest_live_artifact = None
            return PipelineResult(
                image_bgr=target_bgr,
                swapped=False,
                bypass_reason="tracker_bypass",
                stats=PipelineStats(
                    detect_ms=(t_det - t0) * 1000.0,
                    total_ms=(t_det - t0) * 1000.0,
                ),
                face_count=len(faces),
            )

        self._cached_face = selected
        if isinstance(self.swapper, (InswapperModel, AlphaFaceModel)):
            bgr_fake, native_mask, tmpl, affine = self.swapper.swap_crop(
                target_bgr, selected.kps, source_embedding
            )
            mouth_poly: np.ndarray | None = None
            if swap_opts.mouth_mask and self.processor_chain.landmarker.is_neural:
                pts_68 = self.processor_chain.landmarker.detect_68(target_bgr, selected.bbox)
                if pts_68 is not None and pts_68.shape[0] >= 68:
                    mouth_poly = pts_68[48:68]
            occ_mask: np.ndarray | None = None
            if post_opts.use_occluder and self.processor_chain.occluder.is_ready:
                occ_mask = self.processor_chain.occluder.compute_aligned_mask(
                    target_bgr, selected, detect_interval=post_opts.detect_interval
                )
            yaw_r = estimate_yaw_ratio(selected.kps, affine)
            out_bgr = paste_back(
                target_bgr,
                bgr_fake,
                affine,
                color_match=swap_opts.color_match,
                color_match_mode=swap_opts.color_match_mode,
                mouth_mask=swap_opts.mouth_mask,
                swap_opacity=swap_opts.swap_opacity,
                enhance_strength=swap_opts.enhance_strength,
                mask_blur=swap_opts.mask_blur,
                face_scale=swap_opts.face_scale,
                model_mask=native_mask,
                mouth_polygon=mouth_poly,
                yaw_ratio=yaw_r,
                occlusion_mask=occ_mask,
            )
            expr_will_run = (
                post_opts.expression_restore
                and self.processor_chain.expression_restorer.is_ready
            )
            if occ_mask is not None and not run_neural_post and not expr_will_run:
                # XSeg was already applied inside paste_back and neither enhancer nor LivePortrait runs afterward
                post_opts = replace(post_opts, use_occluder=False)
            if self.live_mode and curr_gray is not None:
                with self._live_cache_lock:
                    self._latest_live_artifact = LiveSwapArtifact(
                        swapped_crop_bgr=bgr_fake,
                        model_mask=native_mask,
                        template=tmpl,
                        ref_face=selected,
                        ref_gray_half=curr_gray,
                        enhance_strength=swap_opts.enhance_strength,
                        post_opts=post_opts,
                        created_mono=time.monotonic(),
                        occlusion_mask=occ_mask,
                        mouth_polygon=mouth_poly,
                        yaw_ratio=yaw_r,
                    )
        else:
            out_bgr = self.swapper.swap(target_bgr, selected.kps, source_embedding)
        t_swap = time.perf_counter()

        out_bgr = self.processor_chain.run(
            out_bgr, selected, post_opts, original_bgr=target_bgr
        )
        t_enh = time.perf_counter()
        return PipelineResult(
            image_bgr=out_bgr,
            swapped=True,
            bypass_reason=None,
            stats=PipelineStats(
                detect_ms=(t_det - t0) * 1000.0,
                swap_ms=(t_swap - t_det) * 1000.0,
                enhance_ms=(t_enh - t_swap) * 1000.0,
                total_ms=(t_enh - t0) * 1000.0,
            ),
            face_count=len(faces),
        )
