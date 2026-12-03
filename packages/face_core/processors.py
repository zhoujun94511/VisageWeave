"""Composable post-swap frame processors (FaceFusion / Deep-Live-Cam style)."""

from __future__ import annotations

import functools
import importlib
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from packages.model_registry.registry import (
    build_ort_session_config,
    ensure_cuda_dll_paths,
    resolve_model_execution_plan,
)

from .alignment import estimate_yaw_ratio, norm_crop, paste_back
from .types import DetectedFace, ProcessorOptions


def _ort_exception_types(*names: str) -> tuple[type[BaseException], ...]:
    try:
        mod = importlib.import_module("onnxruntime.capi.onnxruntime_pybind11_state")
    except ImportError:
        return ()
    found: list[type[BaseException]] = []
    for n in names:
        exc = getattr(mod, n, None)
        if isinstance(exc, type) and issubclass(exc, BaseException):
            found.append(exc)
    return tuple(found)


_ORT_LOAD_ERRORS: tuple[type[BaseException], ...] = (
    RuntimeError,
    OSError,
    ValueError,
    *_ort_exception_types("Fail", "InvalidProtobuf", "NoSuchFile", "RuntimeException"),
)
_ORT_RUN_ERRORS: tuple[type[BaseException], ...] = (
    RuntimeError,
    ValueError,
    TypeError,
    IndexError,
    *_ort_exception_types("Fail", "RuntimeException"),
)

_OPTIONAL_SESSION_LOCK = threading.Lock()
_OPTIONAL_SESSION_CACHE: dict[str, ort.InferenceSession] = {}


def optional_session_cache_count() -> int:
    """Return number of currently cached optional ONNX processor sessions."""
    with _OPTIONAL_SESSION_LOCK:
        return len(_OPTIONAL_SESSION_CACHE)


def clear_optional_session_cache() -> None:
    """Release cached optional ONNX processor sessions (GFPGAN/GPEN/XSeg/LivePortrait)."""
    with _OPTIONAL_SESSION_LOCK:
        _OPTIONAL_SESSION_CACHE.clear()


def _try_load_optional_session(
    filenames: tuple[str, ...],
    models_dir: Path | None = None,
) -> ort.InferenceSession | None:
    resolved_dir = (
        models_dir
        if models_dir is not None
        else Path(os.environ.get("VISAGEWEAVE_MODELS_DIR", "./models")).resolve()
    )
    preferred = os.environ.get("VISAGEWEAVE_EXECUTION_PROVIDER", "auto").strip().lower()
    ensure_cuda_dll_paths()
    for name in filenames:
        path = resolved_dir / name
        if path.is_file():
            cache_key = f"{path.resolve()}::{preferred}"
            with _OPTIONAL_SESSION_LOCK:
                cached = _OPTIONAL_SESSION_CACHE.get(cache_key)
                if cached is not None:
                    return cached
                try:
                    avail = ort.get_available_providers()
                    pref_map = {
                        "cpu": ["CPUExecutionProvider"],
                        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                        "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
                        "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                        "rocm": ["ROCMExecutionProvider", "CPUExecutionProvider"],
                        "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
                        "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
                    }
                    if preferred in pref_map:
                        provs = [p for p in pref_map[preferred] if p in avail] or ["CPUExecutionProvider"]
                    else:
                        provs = [
                            p
                            for p in (
                                "CUDAExecutionProvider",
                                "ROCMExecutionProvider",
                                "DmlExecutionProvider",
                                "CoreMLExecutionProvider",
                                "CPUExecutionProvider",
                            )
                            if p in avail
                        ] or ["CPUExecutionProvider"]
                    effective_path, effective_provs = resolve_model_execution_plan(path, provs)
                    opts, configured_provs = build_ort_session_config(effective_provs)
                    try:
                        sess = ort.InferenceSession(
                            str(effective_path), sess_options=opts, providers=configured_provs
                        )
                    except _ORT_LOAD_ERRORS:
                        if effective_provs == ["CPUExecutionProvider"]:
                            raise
                        cpu_opts, cpu_provs = build_ort_session_config(["CPUExecutionProvider"])
                        sess = ort.InferenceSession(
                            str(path), sess_options=cpu_opts, providers=cpu_provs
                        )
                    _OPTIONAL_SESSION_CACHE[cache_key] = sess
                    return sess
                except _ORT_LOAD_ERRORS:
                    continue
    return None


class FaceEnhancerProcessor:
    """ROI detail enhancer with automatic optional GFPGAN / GPEN ONNX restoration."""

    name = "face_enhancer"

    def __init__(
        self,
        models_dir: Path | None = None,
        load_onnx: bool = True,
        prefer_fast: bool = False,
    ) -> None:
        order = (
            ("gpen_bfr_256.onnx", "gfpgan_1.4.onnx", "codeformer.onnx")
            if prefer_fast
            else ("gfpgan_1.4.onnx", "gpen_bfr_256.onnx", "codeformer.onnx")
        )
        sess = (
            _try_load_optional_session(order, models_dir=models_dir)
            if load_onnx
            else None
        )
        self._onnx_sess = sess
        inputs = sess.get_inputs() if sess is not None else []
        self._in_name = inputs[0].name if inputs else ""
        shape_last = inputs[0].shape[-1] if inputs else 512
        self._in_size = int(shape_last) if isinstance(shape_last, int) else 512
        # CodeFormer ONNX models accept a second scalar fidelity weight input `w`
        self._weight_name = inputs[1].name if len(inputs) > 1 else ""
        weight_type = inputs[1].type if len(inputs) > 1 else ""
        self._weight_dtype = np.float64 if "double" in weight_type else np.float32

    @property
    def is_neural(self) -> bool:
        return self._onnx_sess is not None

    def _run_onnx_restore(self, roi_bgr: np.ndarray) -> np.ndarray | None:
        sess = self._onnx_sess
        if sess is None:
            return None
        try:
            sz = self._in_size
            resized = (
                roi_bgr
                if roi_bgr.shape[0] == sz and roi_bgr.shape[1] == sz
                else cv2.resize(roi_bgr, (sz, sz), interpolation=cv2.INTER_CUBIC)
            )
            rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
            norm = (rgb - 0.5) / 0.5
            blob = np.transpose(norm, (2, 0, 1))[None, ...]
            feed: dict[str, np.ndarray] = {self._in_name: blob}
            if self._weight_name:
                feed[self._weight_name] = np.array(0.5, dtype=self._weight_dtype)
            out = np.asarray(sess.run(None, feed)[0])[0]
            out = np.clip((np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            restored_bgr = out[:, :, ::-1]
            if restored_bgr.shape[:2] == roi_bgr.shape[:2]:
                return restored_bgr
            return cv2.resize(restored_bgr, (roi_bgr.shape[1], roi_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
        except _ORT_RUN_ERRORS:
            return None

    def apply(
        self,
        frame_bgr: np.ndarray,
        face: DetectedFace,
        options: ProcessorOptions,
    ) -> np.ndarray:
        strength = float(np.clip(options.enhance_strength, 0.0, 1.0))
        if strength <= 0.05:
            return frame_bgr

        if self._onnx_sess is not None and face.kps is not None and face.kps.shape == (5, 2):
            # GFPGAN 1.4 / GPEN-BFR-256 are trained on FFHQ-512 alignment (full forehead/chin context)
            crop_bgr, affine = norm_crop(
                frame_bgr, face.kps, image_size=self._in_size, template="ffhq_512"
            )
            restored = self._run_onnx_restore(crop_bgr)
            if restored is not None:
                yaw_ratio = estimate_yaw_ratio(face.kps, affine)
                return paste_back(
                    frame_bgr,
                    restored,
                    affine,
                    color_match=options.color_match,
                    color_match_mode=options.color_match_mode,
                    mouth_mask=False,
                    swap_opacity=strength,
                    enhance_strength=0.0,
                    mask_blur=max(0.32, options.mask_blur),
                    yaw_ratio=yaw_ratio,
                )

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        pad_x = max(8, int((x2 - x1) * 0.12))
        pad_y = max(8, int((y2 - y1) * 0.12))
        rx0 = max(0, x1 - pad_x)
        ry0 = max(0, y1 - pad_y)
        rx1 = min(w, x2 + pad_x)
        ry1 = min(h, y2 + pad_y)
        if rx1 - rx0 < 16 or ry1 - ry0 < 16:
            return frame_bgr

        roi = frame_bgr[ry0:ry1, rx0:rx1]
        # Fast edge-preserving detail enhancement fallback
        smooth = cv2.bilateralFilter(roi, d=5, sigmaColor=24, sigmaSpace=24)
        detail = cv2.subtract(roi, smooth)
        enhanced = cv2.addWeighted(roi, 1.0, detail, 0.45 * strength, 0)

        # Wide soft elliptical blend back into ROI border to avoid any seam
        rh, rw = roi.shape[:2]
        mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(
            mask,
            (rw // 2, rh // 2),
            (max(4, int(rw * 0.36)), max(4, int(rh * 0.38))),
            0,
            0,
            360,
            1.0,
            -1,
        )
        bk = max(15, (rw // 5) | 1)
        mask = cv2.GaussianBlur(mask, (bk, bk), 0)[..., None]
        blended = mask * enhanced.astype(np.float32) + (1.0 - mask) * roi.astype(np.float32)

        out = frame_bgr.copy()
        out[ry0:ry1, rx0:rx1] = np.clip(blended, 0, 255).astype(np.uint8)
        return out


class FaceOccluderProcessor:
    """Optional ONNX foreground occluder (occluder.onnx / xseg_1.onnx) to preserve bangs/glasses/hands."""

    name = "face_occluder"

    def __init__(self, models_dir: Path | None = None, load_onnx: bool = True) -> None:
        sess = (
            _try_load_optional_session(("xseg_1.onnx", "occluder.onnx"), models_dir=models_dir)
            if load_onnx
            else None
        )
        self._onnx_sess = sess
        self._in_name = sess.get_inputs()[0].name if sess is not None else ""
        shape = sess.get_inputs()[0].shape if sess is not None else [1, 256, 256, 3]
        self._is_nhwc = len(shape) == 4 and shape[-1] == 3
        raw_h = shape[1] if self._is_nhwc else (shape[2] if len(shape) >= 4 else 256)
        self._in_size = max(128, int(raw_h)) if isinstance(raw_h, int) else 256
        self._cached_mask: np.ndarray | None = None
        self._skip_counter: int = 0

    @property
    def is_ready(self) -> bool:
        return self._onnx_sess is not None

    @property
    def is_neural(self) -> bool:
        return self._onnx_sess is not None

    def compute_mask(self, roi_bgr: np.ndarray) -> np.ndarray | None:
        """Return a soft foreground-face mask in [0, 1] (1=face, 0=occluded), or None."""
        sess = self._onnx_sess
        if sess is None:
            return None
        try:
            sz = self._in_size
            resized = (
                roi_bgr
                if roi_bgr.shape[0] == sz and roi_bgr.shape[1] == sz
                else cv2.resize(roi_bgr, (sz, sz), interpolation=cv2.INTER_AREA)
            )
            rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
            blob = rgb[None, ...] if self._is_nhwc else np.transpose(rgb, (2, 0, 1))[None, ...]
            pred = np.asarray(sess.run(None, {self._in_name: blob})[0])[0]
            if pred.ndim == 3:
                pred = pred[:, :, 0] if pred.shape[-1] == 1 else pred[0]
            mask = np.clip(pred, 0.0, 1.0).astype(np.float32)
            # Softly feather XSeg's sharp binary silhouette so jawline/chin never gets a scissor edge
            blur_k = max(13, int(sz * 0.075) | 1)
            mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
            if mask.shape[:2] != roi_bgr.shape[:2]:
                mask = cv2.resize(mask, (roi_bgr.shape[1], roi_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
            return mask
        except _ORT_RUN_ERRORS:
            return None

    def compute_aligned_mask(
        self,
        original_bgr: np.ndarray,
        face: DetectedFace,
        detect_interval: int = 1,
    ) -> np.ndarray | None:
        """Compute (or reuse cached) soft foreground-face XSeg mask in aligned crop space."""
        if self._onnx_sess is None or face.kps is None or face.kps.shape != (5, 2):
            return None
        sz = self._in_size
        if (
            detect_interval > 1
            and self._cached_mask is not None
            and self._cached_mask.shape == (sz, sz)
            and self._skip_counter < (detect_interval - 1)
        ):
            self._skip_counter += 1
            return self._cached_mask
        self._skip_counter = 0
        aligned_orig, _ = norm_crop(original_bgr, face.kps, image_size=sz, template="arcface_128_v2")
        crop_mask = self.compute_mask(aligned_orig)
        if crop_mask is not None:
            self._cached_mask = crop_mask
        return crop_mask

    @staticmethod
    @functools.lru_cache(maxsize=8)
    def _build_crop_border_window(size: int) -> np.ndarray:
        """Soft fade only along the outer 6% border of an aligned crop to prevent square seams."""
        win = np.zeros((size, size), dtype=np.float32)
        margin = max(6, int(size * 0.06))
        win[margin : size - margin, margin : size - margin] = 1.0
        bk = max(9, (margin * 2) | 1)
        return cv2.GaussianBlur(win, (bk, bk), 0)

    def apply_occlusion(
        self,
        original_bgr: np.ndarray,
        swapped_bgr: np.ndarray,
        face: DetectedFace,
        detect_interval: int = 1,
    ) -> np.ndarray:
        """Restore foreground occluders (bangs/glasses/hands) using aligned XSeg inference."""
        if self._onnx_sess is None:
            return swapped_bgr

        if face.kps is not None and face.kps.shape == (5, 2):
            sz = self._in_size
            aligned_orig, affine = norm_crop(
                original_bgr, face.kps, image_size=sz, template="arcface_128_v2"
            )
            if (
                detect_interval > 1
                and self._cached_mask is not None
                and self._cached_mask.shape == (sz, sz)
                and self._skip_counter < (detect_interval - 1)
            ):
                self._skip_counter += 1
                crop_mask = self._cached_mask
            else:
                self._skip_counter = 0
                crop_mask = self.compute_mask(aligned_orig)
                if crop_mask is not None:
                    self._cached_mask = crop_mask

            if crop_mask is None:
                return swapped_bgr

            # Occlusion restoration weight in aligned crop space: 1 = restore occluder from original
            occ_crop = (1.0 - crop_mask) * self._build_crop_border_window(sz)
            if float(occ_crop.max()) < 0.02:
                return swapped_bgr

            h, w = original_bgr.shape[:2]
            inverse = cv2.invertAffineTransform(affine.astype(np.float32))
            corners = np.array(
                [[0.0, 0.0, 1.0], [float(sz), 0.0, 1.0], [0.0, float(sz), 1.0], [float(sz), float(sz), 1.0]],
                dtype=np.float32,
            )
            warped_corners = corners @ inverse.T
            rx0 = max(0, int(np.floor(warped_corners[:, 0].min())) - 2)
            ry0 = max(0, int(np.floor(warped_corners[:, 1].min())) - 2)
            rx1 = min(w, int(np.ceil(warped_corners[:, 0].max())) + 2)
            ry1 = min(h, int(np.ceil(warped_corners[:, 1].max())) + 2)
            if rx1 - rx0 < 8 or ry1 - ry0 < 8:
                return swapped_bgr

            roi_inv = inverse.copy()
            roi_inv[0, 2] -= float(rx0)
            roi_inv[1, 2] -= float(ry0)
            occ_roi = cv2.warpAffine(
                occ_crop,
                roi_inv,
                (rx1 - rx0, ry1 - ry0),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )
            orig_roi = original_bgr[ry0:ry1, rx0:rx1]
            swap_roi = swapped_bgr[ry0:ry1, rx0:rx1]
            m = (1.0 - np.clip(occ_roi, 0.0, 1.0))[..., None]
            blended = m * swap_roi.astype(np.float32) + (1.0 - m) * orig_roi.astype(np.float32)
            out = swapped_bgr.copy()
            out[ry0:ry1, rx0:rx1] = np.clip(blended, 0, 255).astype(np.uint8)
            return out

        h, w = original_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face.bbox]
        pad_x = max(8, int((x2 - x1) * 0.15))
        pad_y = max(8, int((y2 - y1) * 0.15))
        rx0, ry0 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        rx1, ry1 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if rx1 - rx0 < 16 or ry1 - ry0 < 16:
            return swapped_bgr
        orig_roi = original_bgr[ry0:ry1, rx0:rx1]
        swap_roi = swapped_bgr[ry0:ry1, rx0:rx1]
        mask = self.compute_mask(orig_roi)
        if mask is None:
            return swapped_bgr
        rh, rw = orig_roi.shape[:2]
        win = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(
            win,
            (rw // 2, rh // 2),
            (max(4, int(rw * 0.40)), max(4, int(rh * 0.42))),
            0,
            0,
            360,
            1.0,
            -1,
        )
        bk = max(15, (rw // 6) | 1)
        win = cv2.GaussianBlur(win, (bk, bk), 0)
        occ_weight = (1.0 - mask) * win
        m = (1.0 - occ_weight)[..., None]
        blended = m * swap_roi.astype(np.float32) + (1.0 - m) * orig_roi.astype(np.float32)
        out = swapped_bgr.copy()
        out[ry0:ry1, rx0:rx1] = np.clip(blended, 0, 255).astype(np.uint8)
        return out


class FaceLandmarker68:
    """Optional 68-point dense facial landmarker (`2dfan4.onnx`, FaceFusion compatible)."""

    name = "face_landmarker_68"

    def __init__(self, models_dir: Path | None = None, load_onnx: bool = True) -> None:
        sess = _try_load_optional_session(("2dfan4.onnx",), models_dir=models_dir) if load_onnx else None
        self._onnx_sess = sess
        self._in_name = sess.get_inputs()[0].name if sess is not None else ""

    @property
    def is_ready(self) -> bool:
        return self._onnx_sess is not None

    @property
    def is_neural(self) -> bool:
        return self._onnx_sess is not None

    def detect_68(self, frame_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        """Predict (68, 2) landmarks in frame coordinates from `2dfan4.onnx` heatmaps/coords."""
        sess = self._onnx_sess
        if sess is None:
            return None
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            scale = max(x2 - x1, y2 - y1) * 1.25
            if scale < 8.0:
                return None
            half = 0.5 * scale
            src_tri = np.array([[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]], dtype=np.float32)
            dst_tri = np.array([[0.0, 0.0], [256.0, 0.0], [0.0, 256.0]], dtype=np.float32)
            mat = cv2.getAffineTransform(src_tri, dst_tri)
            crop = cv2.warpAffine(frame_bgr, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            blob = np.transpose(crop[:, :, ::-1].astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            out = np.asarray(sess.run(None, {self._in_name: blob})[0])[0]
            if out.ndim == 3 and out.shape[0] == 68:
                # Heatmap output (68, 64, 64)
                hm_h, hm_w = out.shape[1], out.shape[2]
                flat_idx = out.reshape(68, -1).argmax(axis=1)
                ys = (flat_idx // hm_w).astype(np.float32) * (256.0 / float(hm_h))
                xs = (flat_idx % hm_w).astype(np.float32) * (256.0 / float(hm_w))
                pts_crop = np.stack([xs, ys], axis=-1)
            elif out.shape[-2:] == (68, 2) or out.shape[-2:] == (68, 3):
                raw_pts = out.reshape(-1, out.shape[-1])[:68, :2].astype(np.float32)
                max_val = float(np.max(raw_pts)) if raw_pts.size else 0.0
                if max_val <= 1.5:
                    pts_crop = raw_pts * 256.0
                elif max_val <= 64.5:
                    # 2dfan4.onnx outputs (1, 68, 3) in 64x64 heatmap coordinate space
                    pts_crop = raw_pts * (256.0 / 64.0)
                else:
                    pts_crop = raw_pts
            else:
                return None
            inv = cv2.invertAffineTransform(mat)
            ones = np.ones((68, 1), dtype=np.float32)
            return (np.hstack([pts_crop, ones]) @ inv.T).astype(np.float32)
        except _ORT_RUN_ERRORS:
            return None


class LivePortraitExpressionRestorer:
    """3D implicit-keypoint expression & head-pose restorer (FaceFusion / LivePortrait ONNX).

    Active in Cloud Studio mode (``prefer_fast=False``) when the 3 LivePortrait ONNX weights
    (feature_extractor, motion_extractor, generator) are present in ``models_dir``.
    Transfers the original target face's exact 3D gaze, eyelid tension, cheek smile, lip
    articulation, and head pose onto the swapped face to eliminate 2D stiffness.
    """

    name = "live_portrait_expression_restorer"

    def __init__(self, models_dir: Path | None = None, load_onnx: bool = True) -> None:
        self._feat_sess: ort.InferenceSession | None = None
        self._mot_sess: ort.InferenceSession | None = None
        self._gen_sess: ort.InferenceSession | None = None
        if not load_onnx:
            return
        # Verify all 3 LivePortrait files exist BEFORE loading any session (prevents partial-load RAM leak)
        base_dir = models_dir if models_dir is not None else Path(os.environ.get("VISAGEWEAVE_MODELS_DIR", "./models"))
        required = (
            "live_portrait_feature_extractor.onnx",
            "live_portrait_motion_extractor.onnx",
            "live_portrait_generator.onnx",
        )
        if not all((base_dir / fn).is_file() for fn in required):
            return
        feat = _try_load_optional_session((required[0],), models_dir=models_dir)
        mot = _try_load_optional_session((required[1],), models_dir=models_dir)
        gen = _try_load_optional_session((required[2],), models_dir=models_dir)
        if feat is not None and mot is not None and gen is not None:
            self._feat_sess = feat
            self._mot_sess = mot
            self._gen_sess = gen

    @property
    def is_ready(self) -> bool:
        return (
            self._feat_sess is not None
            and self._mot_sess is not None
            and self._gen_sess is not None
        )

    @property
    def is_gpu_accelerated(self) -> bool:
        """True only when LivePortrait runs on a GPU/accelerator EP (not CPU fallback)."""
        if not self.is_ready or self._gen_sess is None:
            return False
        return any(p != "CPUExecutionProvider" for p in self._gen_sess.get_providers())

    @staticmethod
    def _create_rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
        p = np.deg2rad(float(pitch))
        y = np.deg2rad(float(yaw))
        r = np.deg2rad(float(roll))
        rx = np.array(
            [[1.0, 0.0, 0.0], [0.0, np.cos(p), -np.sin(p)], [0.0, np.sin(p), np.cos(p)]],
            dtype=np.float32,
        )
        ry = np.array(
            [[np.cos(y), 0.0, np.sin(y)], [0.0, 1.0, 0.0], [-np.sin(y), 0.0, np.cos(y)]],
            dtype=np.float32,
        )
        rz = np.array(
            [[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        return (rz @ ry @ rx).T

    @staticmethod
    def _prep_256(bgr_crop: np.ndarray) -> np.ndarray:
        im = cv2.resize(bgr_crop, (256, 256), interpolation=cv2.INTER_AREA)
        rgb = im[:, :, ::-1].astype(np.float32) / 255.0
        return np.transpose(rgb, (2, 0, 1))[None, ...]

    def apply(
        self,
        original_bgr: np.ndarray,
        swapped_bgr: np.ndarray,
        face: DetectedFace,
        options: ProcessorOptions,
        *,
        factor: float = 0.85,
        occluder: FaceOccluderProcessor | None = None,
    ) -> np.ndarray:
        if (
            not self.is_ready
            or face.kps is None
            or face.kps.shape != (5, 2)
            or self._feat_sess is None
            or self._mot_sess is None
            or self._gen_sess is None
        ):
            return swapped_bgr
        try:
            orig_crop, affine = norm_crop(original_bgr, face.kps, image_size=512, template="ffhq_512")
            swap_crop = cv2.warpAffine(
                swapped_bgr, affine, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            orig_in = self._prep_256(orig_crop)
            swap_in = self._prep_256(swap_crop)

            feat_vol = self._feat_sess.run(None, {"input": swap_in})[0]
            s_p, s_y, s_r, s_scale, s_trans, s_exp, s_mp = self._mot_sess.run(None, {"input": swap_in})
            _t_p, _t_y, _t_r, _t_scale, _t_trans, t_exp, _t_mp = self._mot_sess.run(None, {"input": orig_in})

            # Lock rigid head pose (r_t = r_s) and outer skull/hairline keypoints (FaceFusion 3.x
            # expression_restorer convention) so only eyes, brows, cheeks, and mouth animate —
            # eliminating hairline/chin double-edge halos even at extreme face_scale or mask_blur.
            f_clamped = float(np.clip(factor, 0.0, 1.0))
            r_s = self._create_rotation(float(s_p), float(s_y), float(s_r))
            blended_exp = s_exp.copy()
            # Keep rigid head/contour indices fixed; transfer expressive inner-face indices
            rigid_indices = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 13)
            for idx in range(s_exp.shape[1]):
                if idx not in rigid_indices:
                    blended_exp[:, idx, :] = s_exp[:, idx, :] * (1.0 - f_clamped) + t_exp[:, idx, :] * f_clamped
            # Gentle blend on upper cheeks/brows (indices 1, 2, 11, 12, 14..20 already included above)
            kp_source = (s_mp @ r_s + s_exp) * s_scale[:, :, None] + s_trans[:, None, :]
            kp_target = (s_mp @ r_s + blended_exp) * s_scale[:, :, None] + s_trans[:, None, :]

            out = self._gen_sess.run(
                None,
                {
                    "feature_volume": feat_vol,
                    "source": kp_source.astype(np.float32),
                    "target": kp_target.astype(np.float32),
                },
            )[0][0]
            out_bgr = np.clip(np.transpose(out, (1, 2, 0))[:, :, ::-1] * 255.0, 0, 255).astype(np.uint8)
            yaw_ratio = estimate_yaw_ratio(face.kps, affine)
            occ_mask = None
            if options.use_occluder and occluder is not None and occluder.is_ready:
                occ_mask = occluder.compute_mask(orig_crop)
            return paste_back(
                original_bgr,
                out_bgr,
                affine,
                color_match=options.color_match,
                color_match_mode=options.color_match_mode,
                mouth_mask=False,
                swap_opacity=options.swap_opacity,
                enhance_strength=0.15,
                mask_blur=max(0.35, options.mask_blur),
                face_scale=options.face_scale,
                yaw_ratio=yaw_ratio,
                occlusion_mask=occ_mask,
            )
        except _ORT_RUN_ERRORS:
            return swapped_bgr


class ComposableProcessorChain:
    """Post-swap processor chain: Studio 3D LivePortrait expression restorer + enhancer + XSeg occluder."""

    def __init__(
        self,
        models_dir: Path | None = None,
        load_onnx: bool = True,
        prefer_fast: bool = False,
    ) -> None:
        self._models_dir = models_dir
        self._load_onnx = load_onnx
        self._landmarker: FaceLandmarker68 | None = None
        self.occluder = FaceOccluderProcessor(models_dir=models_dir, load_onnx=load_onnx)
        self.enhancer = FaceEnhancerProcessor(
            models_dir=models_dir,
            load_onnx=load_onnx,
            prefer_fast=prefer_fast,
        )
        # LivePortrait 3D expression & pose restoration runs in Studio mode only (never slows 30 FPS Live)
        self.expression_restorer = LivePortraitExpressionRestorer(
            models_dir=models_dir,
            load_onnx=load_onnx and (not prefer_fast),
        )

    @property
    def landmarker(self) -> FaceLandmarker68:
        if self._landmarker is None:
            self._landmarker = FaceLandmarker68(models_dir=self._models_dir, load_onnx=self._load_onnx)
        return self._landmarker

    @property
    def has_neural_enhancer(self) -> bool:
        return self.enhancer.is_neural

    def run(
        self,
        frame_bgr: np.ndarray,
        face: DetectedFace,
        options: ProcessorOptions,
        original_bgr: np.ndarray | None = None,
    ) -> np.ndarray:
        out = frame_bgr
        if (
            original_bgr is not None
            and options.expression_restore
            and self.expression_restorer.is_ready
        ):
            # 3D expression restoration eliminates 2D swap stiffness & outputs crisp 512px
            out = self.expression_restorer.apply(
                original_bgr, out, face, options, occluder=self.occluder
            )
            # Keep GFPGAN subtle after LivePortrait so it polishes detail without re-flattening expression
            if options.enhance_strength > 0.05:
                gentle_opts = ProcessorOptions(
                    enhance_strength=min(0.25, options.enhance_strength * 0.45),
                    color_match=options.color_match,
                    color_match_mode=options.color_match_mode,
                    mouth_mask=options.mouth_mask,
                    swap_opacity=options.swap_opacity,
                    detect_interval=options.detect_interval,
                    mask_blur=options.mask_blur,
                    face_scale=options.face_scale,
                    use_occluder=options.use_occluder,
                )
                out = self.enhancer.apply(out, face, gentle_opts)
        else:
            # Run enhancer BEFORE XSeg occluder so neural restoration (GPEN/GFPGAN) never overwrites
            # foreground glasses, hair bangs, or hands restored by XSeg.
            if options.enhance_strength > 0.05:
                out = self.enhancer.apply(out, face, options)
        if original_bgr is not None and options.use_occluder:
            out = self.occluder.apply_occlusion(
                original_bgr,
                out,
                face,
                detect_interval=options.detect_interval,
            )
        return out
