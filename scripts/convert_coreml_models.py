#!/usr/bin/env python3
"""Plan C Phase 0: Convert VisageWeave ONNX models to iOS 16+ CoreML (.mlpackage) and benchmark.

Run with the dedicated conversion environment:
    .venv-coreml/bin/python scripts/convert_coreml_models.py --models det_10g hyperswap_1a_256 xseg_1 --benchmark
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import coremltools as ct
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx2torch import convert as onnx_to_torch

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ModelConvertSpec:
    key: str
    onnx_name: str
    input_specs: tuple[tuple[str, tuple[int, ...]], ...]
    output_names: tuple[str, ...]
    supports_w8: bool = False


SPECS: dict[str, ModelConvertSpec] = {
    "det_10g": ModelConvertSpec(
        key="det_10g",
        onnx_name="det_10g.onnx",
        input_specs=(("input_1", (1, 3, 640, 640)),),
        output_names=("s8", "s16", "s32", "b8", "b16", "b32", "k8", "k16", "k32"),
    ),
    "hyperswap_1a_256": ModelConvertSpec(
        key="hyperswap_1a_256",
        onnx_name="hyperswap_1a_256.onnx",
        input_specs=(("source", (1, 512)), ("target", (1, 3, 256, 256))),
        output_names=("output", "mask"),
        supports_w8=True,
    ),
    "xseg_1": ModelConvertSpec(
        key="xseg_1",
        onnx_name="xseg_1.onnx",
        input_specs=(("input", (1, 256, 256, 3)),),
        output_names=("output",),
    ),
}


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def _freeze_onnx_batch(onnx_path: Path, spec: ModelConvertSpec) -> onnx.ModelProto:
    model = onnx.load(str(onnx_path))
    for inp, (_name, shape) in zip(model.graph.input, spec.input_specs, strict=False):
        dims = inp.type.tensor_type.shape.dim
        for dim, val in zip(dims, shape, strict=False):
            dim.ClearField("dim_param")
            dim.dim_value = int(val)
    # Normalize mixed internal FP16 casts/initializers to uniform FP32 before torch trace;
    # coremltools then lowers the entire MIL graph cleanly to uniform FP16 / W8A16.
    for init in model.graph.initializer:
        if init.data_type == onnx.TensorProto.FLOAT16:
            arr = onnx.numpy_helper.to_array(init).astype(np.float32)
            init.CopyFrom(onnx.numpy_helper.from_array(arr, name=init.name))
    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT16:
                    attr.i = onnx.TensorProto.FLOAT
        elif node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value" and attr.t.data_type == onnx.TensorProto.FLOAT16:
                    arr = onnx.numpy_helper.to_array(attr.t).astype(np.float32)
                    attr.t.CopyFrom(onnx.numpy_helper.from_array(arr, name=attr.t.name))
    return model


def convert_one(
    spec: ModelConvertSpec,
    models_dir: Path,
    out_dir: Path,
    *,
    quantize_w8: bool = False,
    compile_mlmodelc: bool = True,
) -> tuple[Path, Path | None]:
    onnx_path = models_dir / spec.onnx_name
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Missing ONNX model: {onnx_path}")

    print(f"\n[Convert] {spec.key} ({onnx_path.name}, {_dir_size_mb(onnx_path):.1f} MB)")
    model_proto = _freeze_onnx_batch(onnx_path, spec)
    torch_model = onnx_to_torch(model_proto)
    torch_model.eval()

    example_inputs = tuple(torch.randn(*shape, dtype=torch.float32) for _, shape in spec.input_specs)
    with torch.no_grad():
        traced = torch.jit.trace(torch_model, example_inputs, strict=False)
        traced.eval()

    ct_inputs = [ct.TensorType(name=name, shape=shape, dtype=np.float32) for name, shape in spec.input_specs]
    ct_outputs = [ct.TensorType(name=name, dtype=np.float32) for name in spec.output_names]

    mlmodel = ct.convert(
        traced,
        inputs=ct_inputs,
        outputs=ct_outputs,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS16,
        compute_units=ct.ComputeUnit.ALL,
    )

    assert mlmodel is not None
    out_dir.mkdir(parents=True, exist_ok=True)
    fp16_path = out_dir / f"{spec.key}_fp16.mlpackage"
    if fp16_path.exists():
        shutil.rmtree(fp16_path)
    mlmodel.save(str(fp16_path))  # type: ignore[union-attr]
    print(f"  -> Saved FP16: {fp16_path.name} ({_dir_size_mb(fp16_path):.1f} MB)")

    if compile_mlmodelc:
        compiled_dir = out_dir / "compiled"
        compiled_dir.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(fp16_path), str(compiled_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"coremlcompiler failed for {fp16_path.name}: {res.stderr.strip()}")
        print(f"  -> Compiled iOS .mlmodelc OK ({compiled_dir / (fp16_path.stem + '.mlmodelc')})")

    w8_path: Path | None = None
    if quantize_w8 and spec.supports_w8:
        opt_coreml = getattr(getattr(ct, "optimize", None), "coreml", None)
        if opt_coreml is None:
            raise RuntimeError("coremltools.optimize.coreml is unavailable in this environment")
        op_cfg = opt_coreml.OpLinearQuantizerConfig(
            mode="linear",
            dtype="int8",
            weight_threshold=16384,
        )
        opt_cfg = opt_coreml.OptimizationConfig(global_config=op_cfg)
        ml_w8 = opt_coreml.linear_quantize_weights(mlmodel, config=opt_cfg)
        w8_out = out_dir / f"{spec.key}_w8a16.mlpackage"
        if w8_out.exists():
            shutil.rmtree(w8_out)
        ml_w8.save(str(w8_out))
        w8_path = w8_out
        print(f"  -> Saved W8A16: {w8_out.name} ({_dir_size_mb(w8_out):.1f} MB)")
        if compile_mlmodelc:
            compiled_dir = out_dir / "compiled"
            compiled_dir.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(w8_out), str(compiled_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"coremlcompiler failed for {w8_out.name}: {res.stderr.strip()}")
            print(f"  -> Compiled iOS .mlmodelc OK ({compiled_dir / (w8_out.stem + '.mlmodelc')})")

    return fp16_path, w8_path


def _make_sample_feed(spec: ModelConvertSpec) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build deterministic real-image test tensors for both ONNX and CoreML."""
    img_path = ROOT / "assets/presets/target_01.webp"
    img = cv2.imread(str(img_path))
    if img is None:
        rng = np.random.default_rng(42)
        img = rng.integers(0, 255, (640, 640, 3), dtype=np.uint8)

    if spec.key == "det_10g":
        resized = cv2.resize(img, (640, 640))
        blob = ((resized[:, :, ::-1].astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]
        return {"input.1": blob}, {"input_1": blob}

    if spec.key == "hyperswap_1a_256":
        resized = cv2.resize(img, (256, 256))
        rgb = np.asarray((resized[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5, dtype=np.float32)
        tgt = rgb.transpose(2, 0, 1)[None, ...]
        rng = np.random.default_rng(7)
        src = rng.normal(0.0, 1.0, (1, 512)).astype(np.float32)
        src /= np.linalg.norm(src) + 1e-6
        return {"source": src, "target": tgt}, {"source": src, "target": tgt}

    if spec.key == "xseg_1":
        resized = cv2.resize(img, (256, 256))
        rgb = (resized[:, :, ::-1].astype(np.float32) / 255.0)[None, ...]
        return {"input": rgb}, {"input": rgb}

    raise ValueError(f"Unknown spec: {spec.key}")


def benchmark_one(
    spec: ModelConvertSpec,
    models_dir: Path,
    pkg_path: Path,
    *,
    iters: int = 30,
    warmup: int = 5,
) -> dict[str, Any]:
    onnx_path = models_dir / spec.onnx_name
    onnx_feed, ct_feed = _make_sample_feed(spec)

    # 1. ONNX Runtime CPU reference (exact FP32 ground truth)
    ort_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ref_outs = ort_cpu.run(None, onnx_feed)

    # 2. ONNX Runtime CoreML EP (current server baseline)
    providers = [p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    ort_sess = ort.InferenceSession(str(onnx_path), providers=providers)
    for _ in range(warmup):
        ort_sess.run(None, onnx_feed)
    t_ort = []
    for _ in range(iters):
        t0 = time.perf_counter()
        ort_sess.run(None, onnx_feed)
        t_ort.append((time.perf_counter() - t0) * 1000.0)

    # 3. Native CoreML (.mlpackage, ALL = ANE + GPU + CPU)
    ml = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.ALL)
    for _ in range(warmup):
        ml.predict(ct_feed)
    t_cm = []
    cm_out_dict: dict[str, np.ndarray] = {}
    for _ in range(iters):
        t0 = time.perf_counter()
        cm_out_dict = ml.predict(ct_feed)
        t_cm.append((time.perf_counter() - t0) * 1000.0)

    ref0 = np.asarray(ref_outs[0], dtype=np.float32)
    cm0 = np.asarray(cm_out_dict[spec.output_names[0]], dtype=np.float32)
    mae = float(np.mean(np.abs(ref0 - cm0)))
    max_diff = float(np.max(np.abs(ref0 - cm0)))
    val_range = float(max(ref0.max() - ref0.min(), 1.0))
    mse = float(np.mean((ref0 - cm0) ** 2))
    psnr = float(20.0 * np.log10(val_range / np.sqrt(max(mse, 1e-10))))

    ort_p50 = float(np.median(t_ort))
    cm_p50 = float(np.median(t_cm))
    row = {
        "model": pkg_path.stem,
        "onnx_mb": round(_dir_size_mb(onnx_path), 1),
        "coreml_mb": round(_dir_size_mb(pkg_path), 1),
        "ort_p50_ms": round(ort_p50, 2),
        "coreml_p50_ms": round(cm_p50, 2),
        "speedup": round(ort_p50 / max(cm_p50, 1e-3), 2),
        "mae": round(mae, 5),
        "max_diff": round(max_diff, 4),
        "psnr_db": round(psnr, 2),
    }
    print(
        f"[Bench] {row['model']:26s} | size {row['onnx_mb']:5.1f}->{row['coreml_mb']:5.1f} MB | "
        f"ORT {row['ort_p50_ms']:5.2f}ms -> CoreML {row['coreml_p50_ms']:5.2f}ms ({row['speedup']}x) | "
        f"MAE={row['mae']:.5f} PSNR={row['psnr_db']:.2f}dB"
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert VisageWeave ONNX models to CoreML (.mlpackage)")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["det_10g", "hyperswap_1a_256", "xseg_1"],
        choices=list(SPECS.keys()),
    )
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument("--out-dir", default=str(ROOT / "models" / "coreml"))
    parser.add_argument("--quantize-w8", action="store_true", help="Also emit W8A16 quantized swapper")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark ONNX vs CoreML latency & fidelity")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)

    for key in args.models:
        spec = SPECS[key]
        fp16_pkg, w8_pkg = convert_one(spec, models_dir, out_dir, quantize_w8=args.quantize_w8)
        if args.benchmark:
            benchmark_one(spec, models_dir, fp16_pkg)
            if w8_pkg is not None:
                benchmark_one(spec, models_dir, w8_pkg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
