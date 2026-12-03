"""Multimodel swapper adapters (INSwapper-128, AlphaFace-256, HyperSwap-256)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .alignment import AlignTemplate, norm_crop, paste_back
from .inswapper import InswapperModel
from .types import ProcessorOptions


class AlphaFaceModel:
    """ONNX Runtime swapper adapter for 256x256 models (AlphaFace / HyperSwap).

    Unlike `inswapper_128`, 256x256 models take L2-normalized ArcFace embeddings
    directly (no 512x512 `emap` projection) and operate on 256x256 aligned crops,
    yielding 4x the native facial pixel area.
    """

    def __init__(
        self,
        session: ort.InferenceSession,
        model_name: str = "alphaface_256",
        default_size: int = 256,
    ) -> None:
        self.session = session
        self.model_name = model_name
        inputs = session.get_inputs()
        self.input_names = [i.name for i in inputs]
        self.output_names = [o.name for o in session.get_outputs()]

        # Detect spatial input size from 4D image input signature (fallback to 256)
        img_input = next((i for i in inputs if len(i.shape) == 4), inputs[0] if inputs else None)
        img_shape = img_input.shape if img_input is not None else [1, 3, default_size, default_size]
        in_h = img_shape[2] if len(img_shape) >= 4 and isinstance(img_shape[2], int) else default_size
        self.input_size = max(128, int(in_h))

    @property
    def has_native_mask(self) -> bool:
        # HyperSwap's 2nd output is a soft auxiliary attention map with eye/mouth holes,
        # not a clean solid face-alpha mask (FaceFusion uses box + XSeg occlusion instead).
        if "hyperswap" in self.model_name.lower():
            return False
        return len(self.output_names) > 1

    @staticmethod
    def _prepare_embedding(source_embedding: np.ndarray) -> np.ndarray:
        vec = source_embedding.reshape((1, 512)).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
        return vec

    def swap_crop(
        self,
        target_bgr: np.ndarray,
        target_kps: np.ndarray,
        source_embedding: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, AlignTemplate, np.ndarray]:
        sz = self.input_size
        template: AlignTemplate = "ffhq_512" if sz >= 512 else "arcface_128_v2"
        crop_bgr, affine = norm_crop(target_bgr, target_kps, image_size=sz, template=template)
        is_hyperswap = "hyperswap" in self.model_name.lower()
        if is_hyperswap:
            rgb = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
            norm = (rgb - 0.5) / 0.5
            blob = np.transpose(norm, (2, 0, 1))[None, ...]
        else:
            blob = cv2.dnn.blobFromImage(
                crop_bgr, 1.0 / 255.0, (sz, sz), (0.0, 0.0, 0.0), swapRB=True
            )
        latent = self._prepare_embedding(source_embedding)

        feed: dict[str, np.ndarray] = {}
        for idx, name in enumerate(self.input_names):
            shape = self.session.get_inputs()[idx].shape
            if len(shape) == 2:
                feed[name] = latent
            else:
                feed[name] = blob

        req_outputs = [self.output_names[0]] if is_hyperswap else self.output_names
        outs = self.session.run(req_outputs, feed)
        pred = np.asarray(outs[0])
        native_mask: np.ndarray | None = None
        if len(outs) > 1 and not is_hyperswap:
            mask_out = outs[1]
            if isinstance(mask_out, np.ndarray) and mask_out.ndim == 4:
                native_mask = mask_out[0, 0]
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        if is_hyperswap:
            img_fake = img_fake * 0.5 + 0.5
        bgr_fake = np.clip(255.0 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]
        return bgr_fake, native_mask, template, affine

    def swap(
        self,
        target_bgr: np.ndarray,
        target_kps: np.ndarray,
        source_embedding: np.ndarray,
        options: ProcessorOptions | None = None,
    ) -> np.ndarray:
        opts = options or ProcessorOptions()
        bgr_fake, native_mask, _tmpl, affine = self.swap_crop(
            target_bgr, target_kps, source_embedding
        )
        return paste_back(
            target_bgr,
            bgr_fake,
            affine,
            color_match=opts.color_match,
            color_match_mode=opts.color_match_mode,
            mouth_mask=opts.mouth_mask,
            swap_opacity=opts.swap_opacity,
            enhance_strength=opts.enhance_strength,
            mask_blur=opts.mask_blur,
            face_scale=opts.face_scale,
            model_mask=native_mask,
        )


def create_swapper(
    model_name: str,
    session: ort.InferenceSession,
    model_path: Path | None = None,
) -> InswapperModel | AlphaFaceModel:
    """Instantiate the appropriate swapper adapter for 128/256/512 single-pass ONNX models."""
    lower = model_name.lower()
    if any(tag in lower for tag in ("alphaface", "hyperswap", "simswap", "ghost", "256", "512")):
        default_sz = 512 if "512" in lower else 256
        return AlphaFaceModel(session=session, model_name=model_name, default_size=default_sz)
    return InswapperModel(session=session, model_path=model_path)
