"""Pure ONNX Runtime ArcFace 512-d face embedding extractor."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import onnxruntime as ort

from .alignment import norm_crop


def average_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """Compute an L2-normalized mean identity embedding across multiple source portraits."""
    if not embeddings:
        raise ValueError("embeddings must not be empty")
    stacked = np.stack([np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings], axis=0)
    mean_vec = stacked.mean(axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm > 1e-6:
        mean_vec = mean_vec / norm
    return np.asarray(mean_vec, dtype=np.float32)


class ArcFaceRecognizer:
    """ONNX Runtime ArcFace recognizer compatible with `w600k_r50.onnx`."""

    def __init__(self, session: ort.InferenceSession) -> None:
        self.session = session
        self.input_name = session.get_inputs()[0].name

    def extract_embedding(self, image_bgr: np.ndarray, kps: np.ndarray) -> np.ndarray:
        crop_bgr, _ = norm_crop(image_bgr, kps, image_size=112)
        blob = cv2.dnn.blobFromImage(
            crop_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        emb = np.asarray(
            self.session.run(None, {self.input_name: blob})[0], dtype=np.float32
        )[0]
        norm = float(np.linalg.norm(emb))
        if norm > 1e-6:
            emb = emb / norm
        return emb
