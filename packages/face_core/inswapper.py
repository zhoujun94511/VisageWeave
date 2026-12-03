"""Pure ONNX Runtime inswapper_128 face swapper."""

from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .alignment import AlignTemplate, norm_crop, paste_back
from .types import ProcessorOptions


@functools.lru_cache(maxsize=4)
def _extract_emap_cached(path_str: str, _mtime_ns: int) -> np.ndarray | None:
    """Cache the 512x512 float32 `emap` matrix so 500MB+ ONNX files are parsed once.

    `_mtime_ns` is the cache key. A replaced model file with the same path is parsed again.
    """
    model_path = Path(path_str)
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError:
        onnx = None
        numpy_helper = None
    if onnx is not None and numpy_helper is not None:
        model = onnx.load(str(model_path), load_external_data=False)
        for init in reversed(model.graph.initializer):
            if tuple(init.dims) == (512, 512):
                arr = numpy_helper.to_array(init).astype(np.float32).copy()
                del model
                return arr
        del model

    # Fallback lightweight protobuf scan for 512x512 float32 raw_data (1,048,576 bytes)
    data = model_path.read_bytes()
    target_len = 512 * 512 * 4
    # In TensorProto, raw_data is field 9 (tag 0x4a) followed by varint 1048576 (0x80 0x80 0x40)
    pattern = b"\x4a\x80\x80\x40"
    idx = data.rfind(pattern)
    if idx != -1:
        start = idx + len(pattern)
        end = start + target_len
        if end <= len(data):
            arr = np.frombuffer(data[start:end], dtype=np.float32).copy()
            return arr.reshape((512, 512))
    return None


def _extract_emap_from_onnx(model_path: Path) -> np.ndarray | None:
    """Extract the 512x512 float32 `emap` initializer from an ONNX ModelProto (cached)."""
    return _extract_emap_cached(str(model_path), model_path.stat().st_mtime_ns)


class InswapperModel:
    """ONNX Runtime swapper compatible with `inswapper_128.onnx`."""

    def __init__(self, session: ort.InferenceSession, model_path: Path | None = None) -> None:
        self.session = session
        inputs = session.get_inputs()
        self.input_names = [i.name for i in inputs]
        self.output_names = [o.name for o in session.get_outputs()]
        emap = _extract_emap_from_onnx(model_path) if model_path and model_path.is_file() else None
        self.emap = emap if emap is not None else np.eye(512, dtype=np.float32)

    def _prepare_latent(self, source_embedding: np.ndarray) -> np.ndarray:
        latent = source_embedding.reshape((1, 512)).astype(np.float32)
        latent = np.dot(latent, self.emap)
        norm = float(np.linalg.norm(latent))
        if norm > 1e-6:
            latent = latent / norm
        return np.asarray(latent, dtype=np.float32)

    def swap_crop(
        self,
        target_bgr: np.ndarray,
        target_kps: np.ndarray,
        source_embedding: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray | None, AlignTemplate, np.ndarray]:
        crop_bgr, affine = norm_crop(target_bgr, target_kps, image_size=128)
        blob = cv2.dnn.blobFromImage(
            crop_bgr, 1.0 / 255.0, (128, 128), (0.0, 0.0, 0.0), swapRB=True
        )
        latent = self._prepare_latent(source_embedding)
        pred = np.asarray(
            self.session.run(
                self.output_names,
                {self.input_names[0]: blob, self.input_names[1]: latent},
            )[0]
        )
        img_fake = pred.transpose((0, 2, 3, 1))[0]
        bgr_fake = np.clip(255.0 * img_fake, 0, 255).astype(np.uint8)[:, :, ::-1]
        return bgr_fake, None, "arcface_128_v2", affine

    def swap(
        self,
        target_bgr: np.ndarray,
        target_kps: np.ndarray,
        source_embedding: np.ndarray,
        options: ProcessorOptions | None = None,
    ) -> np.ndarray:
        opts = options or ProcessorOptions()
        bgr_fake, model_mask, _tmpl, affine = self.swap_crop(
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
            model_mask=model_mask,
        )
