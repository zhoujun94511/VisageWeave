"""Model registry, SHA-256 verification, and ONNX Runtime backend probing."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import importlib
import os
import platform
import sys
import sysconfig
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import onnxruntime as ort

_CUDA_DLLS_LOCK = threading.Lock()
_CUDA_DLLS_REGISTERED = False


def ensure_cuda_dll_paths() -> None:
    """Register pip-installed nvidia CUDA/cuDNN shared libraries on Windows and Linux."""
    global _CUDA_DLLS_REGISTERED
    if _CUDA_DLLS_REGISTERED:
        return
    with _CUDA_DLLS_LOCK:
        if _CUDA_DLLS_REGISTERED:
            return
        _register_cuda_dll_paths_unlocked()
        _CUDA_DLLS_REGISTERED = True


def _register_cuda_dll_paths_unlocked() -> None:

    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return

    site_roots: list[Path] = []
    for key in ("platlib", "purelib"):
        p = sysconfig.get_paths().get(key)
        if p:
            cand = Path(p) / "nvidia"
            if cand.is_dir() and cand not in site_roots:
                site_roots.append(cand)
    fallback_win = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if fallback_win.is_dir() and fallback_win not in site_roots:
        site_roots.append(fallback_win)

    if sys_name == "windows":
        bin_dirs = [str(p) for root in site_roots for p in root.glob("*/bin") if p.is_dir()]
        if bin_dirs:
            cur_path = os.environ.get("PATH", "")
            missing = [d for d in bin_dirs if d not in cur_path]
            if missing:
                os.environ["PATH"] = os.pathsep.join(missing) + os.pathsep + cur_path
            if hasattr(os, "add_dll_directory"):
                for d in bin_dirs:
                    with contextlib.suppress(OSError):
                        os.add_dll_directory(d)
    elif sys_name == "linux":
        lib_dirs = [str(p) for root in site_roots for p in root.glob("*/lib") if p.is_dir()]
        if lib_dirs:
            cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
            missing = [d for d in lib_dirs if d not in cur_ld]
            if missing:
                os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(missing) + (os.pathsep + cur_ld if cur_ld else "")
            rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
            for d in lib_dirs:
                for so_path in sorted(Path(d).glob("lib*.so*")):
                    if so_path.is_file():
                        with contextlib.suppress(OSError):
                            ctypes.CDLL(str(so_path), mode=rtld_global)

    if hasattr(ort, "preload_dlls"):
        with contextlib.suppress(RuntimeError, OSError, ValueError):
            ort.preload_dlls()


def build_ort_session_config(
    providers: list[str],
) -> tuple[ort.SessionOptions, list[str | tuple[str, dict[str, Any]]]]:
    """Build tuned ONNX Runtime SessionOptions and provider configs for CUDA / DirectML / CoreML / ROCm / CPU."""
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if "DmlExecutionProvider" in providers:
        # Official ONNX Runtime DirectML requirements: disable mem pattern & force sequential execution
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    configured: list[str | tuple[str, dict[str, Any]]] = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            ensure_cuda_dll_paths()
            configured.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": "1",
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                )
            )
        elif p == "CoreMLExecutionProvider":
            configured.append(
                (
                    "CoreMLExecutionProvider",
                    {
                        "ModelFormat": "MLProgram",
                        "MLComputeUnits": "CPUAndGPU",
                        "RequireStaticInputShapes": "1",
                    },
                )
            )
        else:
            configured.append(p)
    return sess_opts, configured


# Models whose upstream ONNX graphs carry dynamic/unbounded dimensions that fail
# Apple's MILCompilerForANE / CoreML static-shape checks on macOS.
MACOS_DYNAMIC_SHAPE_MODELS: frozenset[str] = frozenset(
    {
        "det_10g.onnx",
        "w600k_r50.onnx",
        "alphaface_256.onnx",
        "xseg_1.onnx",
        "live_portrait_feature_extractor.onnx",
        "live_portrait_motion_extractor.onnx",
        "live_portrait_generator.onnx",
    }
)


def get_macos_coreml_strategy() -> str:
    """Return configured macOS CoreML strategy: 'compat' (Plan A, default) or 'static_coreml' (Plan B)."""
    raw = os.environ.get("VISAGEWEAVE_MACOS_COREML_STRATEGY", "compat").strip().lower()
    return raw if raw in ("compat", "static_coreml") else "compat"


def resolve_model_execution_plan(
    model_path: Path,
    providers: list[str],
    *,
    strategy: str | None = None,
    system_name: str | None = None,
) -> tuple[Path, list[str]]:
    """Resolve platform-aware model path and ORT provider list for a specific ONNX model.

    - Windows / Linux: returns ``(model_path, providers)`` unchanged (CUDA/DML/ROCm handle dynamic dims).
    - macOS Plan A (``compat``, default): routes known dynamic-shape models directly to CPU to avoid
      CoreML/ANE compilation stalls, while static-shape swappers/enhancers use CoreML (CPUAndGPU).
    - macOS Plan B (``static_coreml``): prefers pre-frozen static-shape weights under
      ``<models_dir>/coreml_static/<filename>`` for full CoreML acceleration, falling back to CPU
      only when a dynamic-shape model has no frozen counterpart yet.
    """
    sys_name = system_name if system_name is not None else platform.system()
    if sys_name != "Darwin" or "CoreMLExecutionProvider" not in providers:
        return model_path, list(providers)

    active_strategy = (strategy or get_macos_coreml_strategy()).strip().lower()
    if active_strategy == "static_coreml":
        static_candidate = model_path.parent / "coreml_static" / model_path.name
        if static_candidate.is_file():
            return static_candidate, list(providers)

    if model_path.name in MACOS_DYNAMIC_SHAPE_MODELS:
        cpu_only = [p for p in providers if p != "CoreMLExecutionProvider"] or [
            "CPUExecutionProvider"
        ]
        return model_path, cpu_only

    return model_path, list(providers)


class ModelMissingError(RuntimeError):
    """Raised when one or more required model files are absent or unreadable."""


class BackendIncompatibleError(RuntimeError):
    """Raised when the requested ONNX execution provider cannot initialize."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    role: str  # "detector" | "recognizer" | "swapper"
    default_filename: str
    env_override: str
    description: str
    source_url: str
    expected_sha256: str | None = None


DEFAULT_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="scrfd_10g",
        role="detector",
        default_filename="det_10g.onnx",
        env_override="VISAGEWEAVE_DETECTOR_PATH",
        description="InsightFace SCRFD-10G face detector + 5-point landmarks",
        source_url="https://github.com/deepinsight/insightface#license",
    ),
    ModelSpec(
        name="arcface_w600k_r50",
        role="recognizer",
        default_filename="w600k_r50.onnx",
        env_override="VISAGEWEAVE_RECOGNIZER_PATH",
        description="InsightFace ArcFace ResNet50 512-d identity embedding",
        source_url="https://github.com/deepinsight/insightface#license",
    ),
    ModelSpec(
        name="inswapper_128",
        role="swapper",
        default_filename="inswapper_128.onnx",
        env_override="VISAGEWEAVE_SWAPPER_PATH",
        description="InsightFace inswapper_128 face swapper",
        source_url="https://github.com/deepinsight/insightface#license",
    ),
)


@dataclass
class ModelStatus:
    name: str
    role: str
    path: str
    exists: bool
    valid_onnx: bool = False
    size_bytes: int = 0
    sha256: str | None = None
    hash_verified: bool | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


OPTIONAL_SWAP_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="hyperswap_1a_256",
        role="swapper",
        default_filename="hyperswap_1a_256.onnx",
        env_override="VISAGEWEAVE_SWAPPER_PATH",
        description="HyperSwap 1A 256x256 fast high-resolution face swapper",
        source_url="https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx",
    ),
    ModelSpec(
        name="alphaface_256",
        role="swapper",
        default_filename="alphaface_256.onnx",
        env_override="VISAGEWEAVE_SWAPPER_PATH",
        description="AlphaFace 256x256 pose-robust face swapper",
        source_url="https://github.com/facefusion/facefusion-assets/releases/download/models-3.9.0/alphaface_256.onnx",
    ),
    ModelSpec(
        name="hyperswap_256",
        role="swapper",
        default_filename="hyperswap_256.onnx",
        env_override="VISAGEWEAVE_SWAPPER_PATH",
        description="HyperSwap 256x256 high-resolution face swapper",
        source_url="https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx",
    ),
)

OPTIONAL_PROCESSOR_FILES: dict[str, tuple[str, ...]] = {
    "enhancer": ("gfpgan_1.4.onnx", "gpen_bfr_256.onnx", "codeformer.onnx"),
    "occluder": ("xseg_1.onnx", "occluder.onnx"),
    "landmarker": ("2dfan4.onnx",),
}


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Thread-safe registry for locating, validating, and loading ONNX models."""

    def __init__(
        self,
        models_dir: str | Path | None = None,
        preferred_backend: str | None = None,
        specs: tuple[ModelSpec, ...] = DEFAULT_MODEL_SPECS,
    ) -> None:
        raw_models_dir = models_dir or os.environ.get("VISAGEWEAVE_MODELS_DIR", "./models")
        resolved_models = Path(raw_models_dir).expanduser().resolve()
        if models_dir is None and not resolved_models.is_dir():
            candidates = [
                Path(__file__).resolve().parents[2] / "models",
                Path(sys.executable).resolve().parent / "models",
            ]
            sys_name = platform.system().lower()
            if sys_name == "darwin":
                candidates.append(Path.home() / "Library" / "Application Support" / "VisageWeave" / "models")
            elif sys_name == "windows":
                local_app = os.environ.get("LOCALAPPDATA", "").strip()
                if local_app:
                    candidates.append(Path(local_app) / "VisageWeave" / "models")
            else:
                candidates.append(Path.home() / ".local" / "share" / "VisageWeave" / "models")
            for cand in candidates:
                if cand.is_dir():
                    resolved_models = cand
                    break
        self.models_dir = resolved_models
        self.preferred_backend = (
            preferred_backend
            or os.environ.get("VISAGEWEAVE_EXECUTION_PROVIDER", "auto")
        ).lower()
        self.specs = self._resolve_active_specs(specs)
        self._lock = threading.Lock()
        self._sessions: dict[str, ort.InferenceSession] = {}
        self._inspect_cache: dict[tuple[str, int, int], ModelStatus] = {}
        self._active_backend: str = "CPUExecutionProvider"
        self._fallback_reason: str | None = None
        self._last_load_ms: dict[str, float] = {}
        self._last_used_mono: float = 0.0

    def _resolve_active_specs(self, specs: tuple[ModelSpec, ...]) -> tuple[ModelSpec, ...]:
        explicit_path = os.environ.get("VISAGEWEAVE_SWAPPER_PATH", "").strip()
        if explicit_path:
            from dataclasses import replace as _dc_replace

            stem = Path(explicit_path).stem
            return tuple(
                _dc_replace(
                    s,
                    name=stem,
                    default_filename=Path(explicit_path).name,
                )
                if s.role == "swapper"
                else s
                for s in specs
            )
        preferred = os.environ.get("VISAGEWEAVE_SWAP_MODEL", "auto").strip().lower()
        if preferred in ("alphaface_256", "hyperswap_1a_256", "hyperswap_256"):
            cand = next((s for s in OPTIONAL_SWAP_SPECS if s.name == preferred), None)
            if cand and (self.models_dir / cand.default_filename).is_file():
                return tuple(cand if s.role == "swapper" else s for s in specs)
        elif preferred == "auto":
            for cand in OPTIONAL_SWAP_SPECS:
                if (self.models_dir / cand.default_filename).is_file():
                    return tuple(cand if s.role == "swapper" else s for s in specs)
        return specs

    def list_optional_processors(self) -> dict[str, str | None]:
        found: dict[str, str | None] = {}
        for role, names in OPTIONAL_PROCESSOR_FILES.items():
            found[role] = next((n for n in names if (self.models_dir / n).is_file()), None)
        return found

    def resolve_path(self, spec: ModelSpec) -> Path:
        override = os.environ.get(spec.env_override, "").strip()
        if override:
            return Path(override).expanduser().resolve()
        return (self.models_dir / spec.default_filename).resolve()

    @staticmethod
    def get_available_providers() -> list[str]:
        return list(ort.get_available_providers())

    def select_providers(self) -> tuple[list[str], str | None]:
        avail = self.get_available_providers()
        pref = self.preferred_backend
        if pref == "cpu":
            return ["CPUExecutionProvider"], None
        if pref == "tensorrt":
            if "TensorrtExecutionProvider" in avail:
                order = ["TensorrtExecutionProvider"]
                if "CUDAExecutionProvider" in avail:
                    order.append("CUDAExecutionProvider")
                order.append("CPUExecutionProvider")
                return order, None
            return ["CPUExecutionProvider"], "TensorrtExecutionProvider not available"
        if pref == "cuda":
            if "CUDAExecutionProvider" in avail:
                return ["CUDAExecutionProvider", "CPUExecutionProvider"], None
            return ["CPUExecutionProvider"], "CUDAExecutionProvider not available in ONNX Runtime"
        if pref == "dml":
            if "DmlExecutionProvider" in avail:
                return ["DmlExecutionProvider", "CPUExecutionProvider"], None
            return ["CPUExecutionProvider"], "DmlExecutionProvider not available"
        if pref == "coreml":
            if "CoreMLExecutionProvider" in avail:
                return ["CoreMLExecutionProvider", "CPUExecutionProvider"], None
            return ["CPUExecutionProvider"], "CoreMLExecutionProvider not available"
        if pref == "rocm":
            if "ROCMExecutionProvider" in avail:
                return ["ROCMExecutionProvider", "CPUExecutionProvider"], None
            return ["CPUExecutionProvider"], "ROCMExecutionProvider not available"
        if pref == "openvino":
            if "OpenVINOExecutionProvider" in avail:
                return ["OpenVINOExecutionProvider", "CPUExecutionProvider"], None
            return ["CPUExecutionProvider"], "OpenVINOExecutionProvider not available"

        # auto: prefer CUDA -> ROCm -> DML -> CoreML -> CPU (TensorRT only when explicitly requested)
        ordered: list[str] = [
            candidate
            for candidate in (
                "CUDAExecutionProvider",
                "ROCMExecutionProvider",
                "DmlExecutionProvider",
                "CoreMLExecutionProvider",
            )
            if candidate in avail
        ]
        ordered.append("CPUExecutionProvider")
        return ordered, None

    def inspect_model(self, spec: ModelSpec) -> ModelStatus:
        path = self.resolve_path(spec)
        if not path.is_file():
            return ModelStatus(
                name=spec.name,
                role=spec.role,
                path=str(path),
                exists=False,
                error=f"File not found at {path}",
            )
        st = path.stat()
        size_bytes = st.st_size
        cache_key = (str(path), st.st_mtime_ns, size_bytes)
        with self._lock:
            if cache_key in self._inspect_cache:
                return self._inspect_cache[cache_key]
        sha256 = compute_sha256(path)
        hash_verified = (
            (sha256.lower() == spec.expected_sha256.lower())
            if spec.expected_sha256
            else None
        )
        sess = None
        try:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            inputs = [{"name": i.name, "shape": i.shape, "type": i.type} for i in sess.get_inputs()]
            outputs = [
                {"name": o.name, "shape": o.shape, "type": o.type} for o in sess.get_outputs()
            ]
            res = ModelStatus(
                name=spec.name,
                role=spec.role,
                path=str(path),
                exists=True,
                valid_onnx=True,
                size_bytes=size_bytes,
                sha256=sha256,
                hash_verified=hash_verified,
                inputs=inputs,
                outputs=outputs,
            )
            with self._lock:
                self._inspect_cache[cache_key] = res
            return res
        except Exception as exc:  # noqa: BLE001 - ONNX Runtime raises varied C++ exceptions on corrupt models
            return ModelStatus(
                name=spec.name,
                role=spec.role,
                path=str(path),
                exists=True,
                valid_onnx=False,
                size_bytes=size_bytes,
                sha256=sha256,
                hash_verified=hash_verified,
                error=str(exc),
            )
        finally:
            if sess is not None:
                del sess
                gc.collect()

    def inspect_all(self) -> list[ModelStatus]:
        return [self.inspect_model(s) for s in self.specs]

    def missing_roles(self) -> list[str]:
        statuses = self.inspect_all()
        return [s.role for s in statuses if not (s.exists and s.valid_onnx)]

    def models_ready(self) -> bool:
        return len(self.missing_roles()) == 0

    def get_session(self, role: str) -> ort.InferenceSession:
        with self._lock:
            self._last_used_mono = time.monotonic()
            if role in self._sessions:
                return self._sessions[role]

            spec = next((s for s in self.specs if s.role == role), None)
            if spec is None:
                raise ModelMissingError(f"Unknown model role: {role}")
            path = self.resolve_path(spec)
            if not path.is_file():
                raise ModelMissingError(f"Missing {role} model at {path}")

            providers, fallback_reason = self.select_providers()
            effective_path, effective_providers = resolve_model_execution_plan(path, providers)
            sess_opts, configured_providers = build_ort_session_config(effective_providers)

            t0 = time.perf_counter()
            try:
                sess = ort.InferenceSession(
                    str(effective_path), sess_options=sess_opts, providers=configured_providers
                )
            except Exception as exc:
                if "CPUExecutionProvider" in effective_providers and effective_providers != [
                    "CPUExecutionProvider"
                ]:
                    fallback_reason = (
                        f"Fell back to CPU after {effective_providers[0]} failed: {exc}"
                    )
                    sess = ort.InferenceSession(
                        str(effective_path), providers=["CPUExecutionProvider"]
                    )
                else:
                    raise BackendIncompatibleError(str(exc)) from exc

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            actual_providers = sess.get_providers()
            active = actual_providers[0] if actual_providers else "CPUExecutionProvider"
            if (
                providers
                and providers[0] != "CPUExecutionProvider"
                and active == "CPUExecutionProvider"
                and not fallback_reason
            ):
                fallback_reason = (
                    f"{providers[0]} fell back to CPUExecutionProvider "
                    "(verify CUDA 12 + cuDNN 9 DLLs are installed or in PATH)"
                )
            if role == "swapper" or active != "CPUExecutionProvider" or not self._sessions:
                self._active_backend = active
            self._fallback_reason = fallback_reason
            self._last_load_ms[role] = round(elapsed_ms, 2)
            self._sessions[role] = sess
            return sess

    @property
    def active_backend(self) -> str:
        if self._sessions:
            return self._active_backend
        providers, _ = self.select_providers()
        return providers[0]

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    @property
    def loaded_session_count(self) -> int:
        with self._lock:
            core_count = len(self._sessions)
        opt_count = 0
        with contextlib.suppress(Exception):
            processors_mod = importlib.import_module("packages.face_core.processors")
            count_fn = getattr(processors_mod, "optional_session_cache_count", None)
            if callable(count_fn):
                raw_cnt = count_fn()
                if isinstance(raw_cnt, int):
                    opt_count = raw_cnt
        return core_count + opt_count

    def touch(self) -> None:
        """Refresh last-used timestamp during active inference so idle reaper never evicts hot models."""
        self._last_used_mono = time.monotonic()

    @property
    def last_used_mono(self) -> float:
        return self._last_used_mono

    def unload_all(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._last_load_ms.clear()
        try:
            processors_mod = importlib.import_module("packages.face_core.processors")
            clear_cache = getattr(processors_mod, "clear_optional_session_cache", None)
            if callable(clear_cache):
                clear_cache()
        except ImportError:
            pass
        gc.collect()
