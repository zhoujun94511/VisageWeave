"""Opt-in model fetch / local import helper for VisageWeave (never runs automatically)."""

from __future__ import annotations

import argparse
import os
import shutil
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .registry import ModelRegistry

BUFFALO_L_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
INSWAPPER_URL = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
SCRFD_2_5G_URL = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/scrfd_2.5g.onnx"

OPTIONAL_MODEL_URLS: dict[str, str] = {
    "scrfd_2.5g.onnx": SCRFD_2_5G_URL,
    "2dfan4.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/2dfan4.onnx",
    "gfpgan_1.4.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx",
    "gpen_bfr_256.onnx": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx",
    "xseg_1.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/xseg_1.onnx",
    "hyperswap_1a_256.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx",
    "alphaface_256.onnx": "https://github.com/facefusion/facefusion-assets/releases/download/models-3.9.0/alphaface_256.onnx",
    "inswapper_128.onnx": INSWAPPER_URL,
    "live_portrait_feature_extractor.onnx": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_feature_extractor.onnx",
    "live_portrait_motion_extractor.onnx": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_motion_extractor.onnx",
    "live_portrait_generator.onnx": "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_generator.onnx",
}

LIVE_PORTRAIT_MODELS: tuple[str, ...] = (
    "live_portrait_feature_extractor.onnx",
    "live_portrait_motion_extractor.onnx",
    "live_portrait_generator.onnx",
)


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download_file(url: str, dest: Path) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r} (only http/https allowed)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "VisageWeave-ModelFetch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=60, context=_build_ssl_context()) as resp:
            fd = os.open(tmp_dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            try:
                while True:
                    block = resp.read(1024 * 1024)
                    if not block:
                        break
                    os.write(fd, block if isinstance(block, bytes) else block.encode("utf-8"))
            finally:
                os.close(fd)
        os.replace(tmp_dest, dest)
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise


def import_from_directory(src_dir: Path, models_dir: Path) -> list[str]:
    copied: list[str] = []
    models_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "det_10g.onnx",
        "w600k_r50.onnx",
        "scrfd_2.5g.onnx",
        "2dfan4.onnx",
        "inswapper_128.onnx",
        "alphaface_256.onnx",
        "hyperswap_1a_256.onnx",
        "hyperswap_256.onnx",
        "gfpgan_1.4.onnx",
        "gpen_bfr_256.onnx",
        "codeformer.onnx",
        "occluder.onnx",
        "xseg_1.onnx",
        "live_portrait_feature_extractor.onnx",
        "live_portrait_motion_extractor.onnx",
        "live_portrait_generator.onnx",
    ):
        matches = list(src_dir.rglob(filename))
        if matches:
            target = models_dir / filename
            if matches[0].resolve() != target.resolve() and not target.is_file():
                shutil.copy2(matches[0], target)
                copied.append(f"{filename} <- {matches[0]}")
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Opt-in helper to import local ONNX models or download InsightFace buffalo_l."
    )
    parser.add_argument("--models-dir", default=None, help="Target models directory")
    parser.add_argument(
        "--from-dir",
        default=None,
        help="Search an existing local folder (e.g. ~/.insightface or Downloads) and import .onnx files",
    )
    parser.add_argument(
        "--download-buffalo-l",
        action="store_true",
        help="Download official InsightFace v0.7 buffalo_l.zip (det_10g.onnx + w600k_r50.onnx)",
    )
    parser.add_argument(
        "--swapper-url",
        default=None,
        help="Optional user-provided URL for inswapper_128.onnx",
    )
    parser.add_argument(
        "--download-model",
        action="append",
        choices=sorted(OPTIONAL_MODEL_URLS.keys()),
        default=[],
        help="Download an optional enhancer/occluder/256px-swapper/LivePortrait model into models_dir",
    )
    parser.add_argument(
        "--download-live-portrait",
        action="store_true",
        help="Download all 3 LivePortrait 3D expression & pose restoration ONNX weights (~322 MB)",
    )
    args = parser.parse_args(argv)

    reg = ModelRegistry(models_dir=args.models_dir)
    reg.models_dir.mkdir(parents=True, exist_ok=True)

    if args.from_dir:
        src = Path(args.from_dir).expanduser().resolve()
        if not src.exists():
            print(f"Source directory not found: {src}")
            return 1
        imported = import_from_directory(src, reg.models_dir)
        print("Imported:", imported if imported else "No matching .onnx files found")

    if args.download_buffalo_l:
        zip_path = reg.models_dir / "buffalo_l.zip"
        print(f"Downloading {BUFFALO_L_URL} -> {zip_path} ...")
        try:
            _download_file(BUFFALO_L_URL, zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    base = Path(member).name
                    if base in ("det_10g.onnx", "w600k_r50.onnx"):
                        target = reg.models_dir / base
                        target.write_bytes(zf.read(member))
                        print(f"Extracted {base} -> {target}")
            zip_path.unlink(missing_ok=True)
        except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
            print(f"Download failed: {exc}")
            print("You can manually download buffalo_l.zip and run --from-dir <folder> instead.")
            return 1

    if args.swapper_url:
        dst = reg.models_dir / "inswapper_128.onnx"
        print(f"Downloading {args.swapper_url} -> {dst} ...")
        try:
            _download_file(args.swapper_url, dst)
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(f"Swapper download failed: {exc}")
            return 1

    models_to_fetch = list(args.download_model)
    if args.download_live_portrait:
        for mf in LIVE_PORTRAIT_MODELS:
            if mf not in models_to_fetch:
                models_to_fetch.append(mf)

    for model_file in models_to_fetch:
        dst = reg.models_dir / model_file
        url = OPTIONAL_MODEL_URLS[model_file]
        if dst.is_file():
            print(f"Already exists: {dst}")
            continue
        print(f"Downloading {url} -> {dst} ...")
        try:
            _download_file(url, dst)
            print(f"Saved {dst}")
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(f"Download failed for {model_file}: {exc}")
            return 1

    if not (args.from_dir or args.download_buffalo_l or args.swapper_url or models_to_fetch):
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
