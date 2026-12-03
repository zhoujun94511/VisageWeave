#!/usr/bin/env python3
"""Rebuild derived weights from downloaded ONNX files.

Source weights stay out of git and are fetched on demand. This script only
produces the second-stage artifacts the server and phones consume:

  static   macOS Plan B ONNX with frozen input shapes (models/coreml_static)
  coreml   iOS FP16 .mlpackage / .mlmodelc, plus W8A16 for the 256 swapper
  android  MNN FP16 (models/android/*.mnn) via the external MNNConvert tool

Examples:
  python scripts/quantize_derived_models.py --static
  .venv-coreml/bin/python scripts/quantize_derived_models.py --coreml
  python scripts/quantize_derived_models.py --android
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Android on-device names served by GET /v1/mobile-models/mnn/{name}.
# scrfd_2.5g is smaller than det_10g; place the ONNX next to the other weights.
ANDROID_MNN_SPECS: tuple[tuple[str, str], ...] = (
    ("scrfd_2.5g.onnx", "scrfd_2.5g_fp16.mnn"),
    ("hyperswap_1a_256.onnx", "hyperswap_1a_256_fp16.mnn"),
)


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def export_static(python: str, models_dir: Path) -> None:
    _run([python, str(ROOT / "scripts" / "freeze_coreml_static_models.py"), "--models-dir", str(models_dir)])


def export_coreml(python: str, models_dir: Path) -> None:
    _run(
        [
            python,
            str(ROOT / "scripts" / "convert_coreml_models.py"),
            "--models-dir",
            str(models_dir),
            "--out-dir",
            str(models_dir / "coreml"),
            "--models",
            "det_10g",
            "hyperswap_1a_256",
            "xseg_1",
            "--quantize-w8",
        ]
    )


def export_android(models_dir: Path, mnnconvert: str) -> None:
    tool = shutil.which(mnnconvert) or mnnconvert
    if Path(tool).is_file():
        tool_path = tool
    elif shutil.which(tool):
        tool_path = shutil.which(tool) or tool
    else:
        raise SystemExit(
            "MNNConvert was not found. Build it from https://github.com/alibaba/MNN "
            "and pass --mnnconvert /path/to/MNNConvert"
        )
    out_dir = models_dir / "android"
    out_dir.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in ANDROID_MNN_SPECS:
        src = models_dir / src_name
        if not src.is_file():
            print(f"[SKIP] {src_name} is not in {models_dir}")
            continue
        dst = out_dir / dst_name
        _run([tool_path, "-f", "ONNX", "--modelFile", str(src), "--MNNModel", str(dst), "--fp16"])
        print(f"[OK] {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Second-stage quantization / export from local ONNX weights")
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument("--python", default=sys.executable, help="Interpreter used for the static-shape freeze")
    parser.add_argument(
        "--coreml-python",
        default=str(ROOT / ".venv-coreml" / "bin" / "python"),
        help="Interpreter with coremltools, torch, and onnx2torch",
    )
    parser.add_argument("--mnnconvert", default="MNNConvert")
    parser.add_argument("--static", action="store_true", help="Freeze shapes into models/coreml_static")
    parser.add_argument("--coreml", action="store_true", help="Export iOS FP16 and W8A16 CoreML packages")
    parser.add_argument("--android", action="store_true", help="Export Android MNN FP16 models")
    args = parser.parse_args(argv)

    if not (args.static or args.coreml or args.android):
        parser.error("choose at least one of --static, --coreml, --android")

    models_dir = Path(args.models_dir).resolve()
    if args.static:
        export_static(args.python, models_dir)
    if args.coreml:
        coreml_python = args.coreml_python
        if not Path(coreml_python).is_file():
            coreml_python = args.python
        export_coreml(coreml_python, models_dir)
    if args.android:
        export_android(models_dir, args.mnnconvert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
