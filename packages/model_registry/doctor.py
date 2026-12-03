"""CLI model doctor for inspecting local model readiness and ONNX backends."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import zipfile
from dataclasses import asdict
from pathlib import Path

from .fetch import BUFFALO_L_URL, INSWAPPER_URL, OPTIONAL_MODEL_URLS, _download_file, import_from_directory
from .registry import ModelRegistry


def _extract_buffalo_zip(zip_path: Path, models_dir: Path) -> bool:
    extracted = False
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = Path(member).name
            if base in ("det_10g.onnx", "w600k_r50.onnx"):
                target = models_dir / base
                if not target.is_file():
                    target.write_bytes(zf.read(member))
                    print(f"Extracted {base} <- {zip_path}")
                extracted = True
    return extracted


def _ensure_models(reg: ModelRegistry, swapper_url: str | None = None) -> None:
    reg.models_dir.mkdir(parents=True, exist_ok=True)
    missing = set(reg.missing_roles())
    if not missing:
        return

    # 1. Auto-search models_dir (nested subdirs), ~/.insightface, and ~/Downloads
    for candidate_dir in (reg.models_dir, Path.home() / ".insightface", Path.home() / "Downloads"):
        if candidate_dir.exists():
            copied = import_from_directory(candidate_dir, reg.models_dir)
            if copied:
                print(f"Found local models in {candidate_dir}: {copied}")

    missing = set(reg.missing_roles())
    # 2. Check for existing local buffalo_l.zip before downloading anything
    if "detector" in missing or "recognizer" in missing:
        local_zips = [
            p
            for p in (
                reg.models_dir / "buffalo_l.zip",
                Path.home() / "Downloads" / "buffalo_l.zip",
            )
            if p.is_file() and p.stat().st_size > 0
        ]
        if local_zips:
            try:
                _extract_buffalo_zip(local_zips[0], reg.models_dir)
            except (OSError, zipfile.BadZipFile) as exc:
                print(f"[WARN] Existing zip {local_zips[0]} could not be extracted: {exc}")

    missing = set(reg.missing_roles())
    # 3. Download buffalo_l.zip only if still missing
    if "detector" in missing or "recognizer" in missing:
        zip_path = reg.models_dir / "buffalo_l.zip"
        print(f"Downloading InsightFace buffalo_l -> {zip_path} ...")
        try:
            _download_file(BUFFALO_L_URL, zip_path)
            _extract_buffalo_zip(zip_path, reg.models_dir)
            zip_path.unlink(missing_ok=True)
        except (OSError, urllib.error.URLError, zipfile.BadZipFile, ValueError) as exc:
            print(f"[WARN] Failed to download buffalo_l: {exc}")

    # 4. Download inswapper_128.onnx only if still missing
    if "swapper" in set(reg.missing_roles()):
        url = swapper_url or INSWAPPER_URL
        dst = reg.models_dir / "inswapper_128.onnx"
        print(f"Downloading inswapper_128.onnx -> {dst} ...")
        try:
            _download_file(url, dst)
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(f"[WARN] Failed to download inswapper_128.onnx: {exc}")
            print(f"       Place inswapper_128.onnx manually in {reg.models_dir}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VisageWeave Model Doctor")
    parser.add_argument("--models-dir", default=None, help="Override models directory")
    parser.add_argument("--backend", default=None, help="Preferred backend (auto|cuda|dml|coreml|cpu)")
    parser.add_argument(
        "--ensure",
        action="store_true",
        help="One-stop check: import from local folders or download missing models, then verify",
    )
    parser.add_argument("--swapper-url", default=None, help="Custom URL for inswapper_128.onnx")
    parser.add_argument("--json", action="store_true", help="Output JSON report")
    args = parser.parse_args(argv)

    reg = ModelRegistry(models_dir=args.models_dir, preferred_backend=args.backend)
    if args.ensure:
        _ensure_models(reg, swapper_url=args.swapper_url)
    statuses = reg.inspect_all()
    available_providers = reg.get_available_providers()
    providers, fallback_reason = reg.select_providers()

    opt_processors = reg.list_optional_processors()
    report = {
        "models_dir": str(reg.models_dir),
        "available_ort_providers": available_providers,
        "selected_providers": providers,
        "fallback_reason": fallback_reason,
        "models_ready": all(s.exists and s.valid_onnx for s in statuses),
        "optional_processors": opt_processors,
        "models": [asdict(s) for s in statuses],
    }

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("VisageWeave Model Doctor")
        print(f"Models Dir       : {reg.models_dir}")
        print(f"ORT Available    : {', '.join(available_providers)}")
        print(f"Selected Order   : {', '.join(providers)}")
        if fallback_reason:
            print(f"Fallback Notice  : {fallback_reason}")
        print("-" * 64)
        for st in statuses:
            state = "READY" if (st.exists and st.valid_onnx) else "MISSING/INVALID"
            print(f"[{state}] {st.role:10s} | {st.name} -> {st.path}")
            if st.sha256:
                print(f"         sha256={st.sha256} ({st.size_bytes} bytes)")
            if st.inputs:
                print(f"         inputs={st.inputs}")
            if st.error:
                print(f"         error={st.error}")
        print("-" * 64)
        for role, fname in opt_processors.items():
            tag = "READY" if fname else "OPTIONAL_MISSING"
            hint = ""
            if not fname:
                sample = "gfpgan_1.4.onnx" if role == "enhancer" else "xseg_1.onnx"
                hint = f" | fetch: python -m packages.model_registry.fetch --download-model {sample}"
            print(f"[{tag}] {role:10s} -> {fname or 'not installed (fallback active)'}{hint}")
        print(
            "[OPTIONAL_URLS] "
            + ", ".join(f"{k}={v}" for k, v in OPTIONAL_MODEL_URLS.items())
        )
        print("-" * 64)
        if not report["models_ready"]:
            print(
                "Note: Place det_10g.onnx, w600k_r50.onnx, and inswapper_128.onnx in "
                f"{report['models_dir']} (see docs/models.md)."
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
