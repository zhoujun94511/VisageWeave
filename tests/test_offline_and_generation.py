"""Tests for offline image processing, generation isolation, and TTL expiration."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from packages.face_core.offline import process_image_file
from packages.face_core.pipeline import FacePipeline
from services.api.store import SourceAssetStore
from tests.test_pipeline_and_queue import FakeAnalyzer, FakeSwapper


def test_offline_image_processing(tmp_path: Path) -> None:
    src = tmp_path / "src.jpg"
    tgt = tmp_path / "tgt.jpg"
    out = tmp_path / "out.png"
    img = np.full((128, 128, 3), 100, dtype=np.uint8)
    cv2.imwrite(str(src), img)
    cv2.imwrite(str(tgt), img)

    pipe = FacePipeline(analyzer=FakeAnalyzer(1), swapper=FakeSwapper())
    res = process_image_file(pipe, src, tgt, out)
    assert res["swapped"] is True
    assert out.is_file()
    out_img = cv2.imread(str(out))
    assert out_img is not None
    assert out_img[2, 2, 1] == 255  # FakeSwapper green marker


def test_source_asset_ttl_cleanup() -> None:
    store = SourceAssetStore(ttl_seconds=1)
    dummy = np.zeros((32, 32, 3), dtype=np.uint8)
    rec = store.put("owner1", dummy, [], {0: np.zeros(512, dtype=np.float32)})
    assert store.get(rec.asset_id, "owner1") is not None
    rec.expires_at = time.time() - 5
    assert store.get(rec.asset_id, "owner1") is None
