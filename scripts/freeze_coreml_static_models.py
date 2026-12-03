#!/usr/bin/env python3
"""Freeze dynamic input dimensions of VisageWeave ONNX models for macOS CoreML Plan B (static_coreml)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import shape_inference

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from packages.model_registry.registry import build_ort_session_config

STATIC_SPECS: dict[str, dict[str, list[int]]] = {
    "det_10g.onnx": {"input.1": [1, 3, 640, 640]},
    "w600k_r50.onnx": {"input.1": [1, 3, 112, 112]},
    "alphaface_256.onnx": {"target": [1, 3, 256, 256], "source": [1, 512]},
    "hyperswap_1a_256.onnx": {"source": [1, 512], "target": [1, 3, 256, 256]},
    "xseg_1.onnx": {"input": [1, 256, 256, 3]},
}


def freeze_model(src: Path, dst: Path, input_shapes: dict[str, list[int]]) -> None:
    model = onnx.load(str(src))
    for inp in model.graph.input:
        if inp.name not in input_shapes:
            continue
        dims = input_shapes[inp.name]
        tensor_shape = inp.type.tensor_type.shape
        while len(tensor_shape.dim) > 0:
            tensor_shape.dim.pop()
        for val in dims:
            d = tensor_shape.dim.add()
            d.dim_value = int(val)

    # Clear stale dynamic value_info and symbolic output dims so shape_inference propagates static dims
    del model.graph.value_info[:]
    for out in model.graph.output:
        if out.type.HasField("tensor_type") and out.type.tensor_type.HasField("shape"):
            for dim in out.type.tensor_type.shape.dim:
                if dim.HasField("dim_param"):
                    dim.ClearField("dim_param")

    inferred = shape_inference.infer_shapes(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(inferred, str(dst))


def benchmark_model(path: Path, input_shapes: dict[str, list[int]]) -> tuple[float, float, str]:
    provs = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    opts, configured = build_ort_session_config(provs)
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=configured)
    load_ms = (time.perf_counter() - t0) * 1000.0
    feed = {name: np.zeros(shape, dtype=np.float32) for name, shape in input_shapes.items()}
    # Warmup + timed run
    sess.run(None, feed)
    t1 = time.perf_counter()
    sess.run(None, feed)
    run_ms = (time.perf_counter() - t1) * 1000.0
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    return load_ms, run_ms, active


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze dynamic ONNX shapes for macOS CoreML Plan B")
    parser.add_argument("--models-dir", default="./models", help="Models directory")
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir).resolve()
    out_dir = models_dir / "coreml_static"
    out_dir.mkdir(parents=True, exist_ok=True)

    for filename, shapes in STATIC_SPECS.items():
        src = models_dir / filename
        if not src.is_file():
            print(f"[SKIP] {filename} not found in {models_dir}")
            continue
        dst = out_dir / filename
        freeze_model(src, dst, shapes)
        load_ms, run_ms, active = benchmark_model(dst, shapes)
        print(f"[OK] {filename:22s} -> coreml_static/{filename} | provider={active} | load={load_ms:6.1f}ms | run={run_ms:5.1f}ms")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
