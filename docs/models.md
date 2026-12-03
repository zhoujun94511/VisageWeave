# Model Setup, Execution Routing & Mobile On-Device Delivery

VisageWeave **does not** bundle or redistribute pretrained model weights. Download the ONNX files you need into `./models` (gitignored). Static-shape copies, CoreML packages, and Android MNN files are second-stage exports: rebuild them with `scripts/quantize_derived_models.py` instead of keeping those copies around.

## 1. Supported Models & License Summary

Place locally obtained ONNX models into `./models/` (or set `VISAGEWEAVE_MODELS_DIR`). VisageWeave's MIT license applies **only to source code**; third-party weights remain governed by their respective upstream licenses:

| Role | Filename | Input / Output | Upstream License | Commercial Use |
|---|---|---|---|---|
| Face Detector | `det_10g.onnx` (`buffalo_l`) | `[1, 3, H, W]` → bboxes + 5 kps | InsightFace Non-Commercial Research | No |
| Face Recognition | `w600k_r50.onnx` (`buffalo_l`) | `[1, 3, 112, 112]` → `[1, 512]` | InsightFace Non-Commercial Research | No |
| 68-pt Landmarker (Optional) | `2dfan4.onnx` | `[1, 3, 256, 256]` → `[1, 68, 64, 64]` heatmaps | Non-Commercial Research | No |
| Face Swapper (Default 256px) | `hyperswap_1a_256.onnx` | `[-1, 1]` `[1, 3, 256, 256]` + `[1, 512]` → image + native mask | ResearchRAIL | No |
| Face Swapper (256px Alt) | `alphaface_256.onnx` | `[0, 1]` `[1, 3, 256, 256]` + `[1, 512]` → `[1, 3, 256, 256]` | Non-Commercial | No |
| Face Swapper (Baseline) | `inswapper_128.onnx` | `[0, 1]` `[1, 3, 128, 128]` + `[1, 512]` → `[1, 3, 128, 128]` | InsightFace Non-Commercial Research | No |
| Face Enhancer (File Studio) | `gfpgan_1.4.onnx` | `[-1, 1]` `[1, 3, 512, 512]` → `[1, 3, 512, 512]` | Apache-2.0 | Permissive (pipeline still bound by swapper/detector) |
| Face Enhancer (Live Fast) | `gpen_bfr_256.onnx` | `[-1, 1]` `[1, 3, 256, 256]` → `[1, 3, 256, 256]` | Non-Commercial | No |
| Foreground Occluder | `xseg_1.onnx` | NHWC `[B, 256, 256, 3]` → `[B, 256, 256, 1]` | GPL-3.0 (optional runtime-only weight, never bundled) | Subject to GPL-3.0 |
| 3D Expression Restorer (Optional) | `live_portrait_feature_extractor.onnx`, `live_portrait_motion_extractor.onnx`, `live_portrait_generator.onnx` | `[1, 3, 256, 256]` + implicit 3D keypoints | MIT (LivePortrait) / FaceFusion `models-3.0.0` | Permissive (pipeline still bound by swapper/detector) |

Download URLs live in `packages/model_registry/fetch.py` (`BUFFALO_L_URL`, `INSWAPPER_URL`, `OPTIONAL_MODEL_URLS`). `buffalo_l.zip` is extracted to `det_10g.onnx` and `w600k_r50.onnx`, then deleted. Android detection uses a separate smaller ONNX, `scrfd_2.5g.onnx`, which you supply locally before the MNN export.

## 2. Model Selection & Execution Routing Logic

### Swapper & Processor Selection
1. **Explicit override**: `VISAGEWEAVE_SWAPPER_PATH` (if set) overrides the swapper weight path directly.
2. **Automatic swapper priority (`VISAGEWEAVE_SWAP_MODEL=auto`)**: `hyperswap_1a_256.onnx` → `alphaface_256.onnx` → `hyperswap_256.onnx` → `inswapper_128.onnx`.
3. **Scene-adaptive enhancement & 3D expression restoration**: Live WebRTC / real-time sessions prefer `gpen_bfr_256.onnx` for low latency; offline image/video studio jobs prefer `gfpgan_1.4.onnx` (512×512). When the 3 `live_portrait_*.onnx` weights are present, `LivePortraitExpressionRestorer` runs for single-image studio jobs and GPU-accelerated video jobs, while automatically skipping CPU-only fallback on video jobs (`is_gpu_accelerated == False`) to preserve >10× video throughput.
4. **Multi-image identity fusion**: `POST /v1/source-assets/blend` runs SCRFD + ArcFace on every uploaded source image, L2-normalizes valid 512-d embeddings, averages them, re-normalizes, and returns `input_count`, `fused_count`, and `skipped_count`.

### Execution Provider Priority (`packages/model_registry/registry.py`)
- With `VISAGEWEAVE_EXECUTION_PROVIDER=auto`:
  `CUDAExecutionProvider` → `ROCMExecutionProvider` → `DmlExecutionProvider` → `CoreMLExecutionProvider` → `CPUExecutionProvider`.
- Explicit overrides supported: `cuda`, `dml`, `coreml`, `rocm`, `tensorrt`, `openvino`, `cpu`.
- On Windows/Linux with pip-installed NVIDIA CUDA/cuDNN packages, `ensure_cuda_dll_paths()` automatically registers shared library paths and preloads ORT DLLs.
- On Windows DirectML (`DmlExecutionProvider`), `enable_mem_pattern=False` and `ORT_SEQUENTIAL` are automatically enforced per ONNX Runtime requirements.

### macOS Apple Silicon CoreML Dual Strategy (`VISAGEWEAVE_MACOS_COREML_STRATEGY`)
Upstream ONNX graphs for `det_10g.onnx`, `w600k_r50.onnx`, `alphaface_256.onnx`, and `xseg_1.onnx` contain dynamic dimensions that can stall Apple's ANE/MIL compiler. VisageWeave provides two strategies:

| Strategy | Env Value | Behavior |
|---|---|---|
| **Plan A (Default)** | `compat` | Dynamic-shape models run on `CPUExecutionProvider`; static-shape swappers & enhancers run on `CoreMLExecutionProvider` (`MLProgram`, `CPUAndGPU`). Zero extra setup. |
| **Plan B (Full CoreML)** | `static_coreml` | Prefers pre-frozen static-shape ONNX weights under `models/coreml_static/<name>.onnx` for full CoreML acceleration, falling back to CPU only when a frozen weight is absent. |

Plan B weights are a shape freeze of the downloaded ONNX files, not a second copy you need to archive:

```bash
python scripts/quantize_derived_models.py --static
```

## 3. Configuration Template

Copy `.env.example` to `.env`:
```env
VISAGEWEAVE_MODELS_DIR=./models
VISAGEWEAVE_EXECUTION_PROVIDER=auto       # auto | cuda | dml | coreml | rocm | tensorrt | openvino | cpu
VISAGEWEAVE_MACOS_COREML_STRATEGY=compat  # compat (Plan A) | static_coreml (Plan B)
VISAGEWEAVE_SWAP_MODEL=auto               # auto | hyperswap_1a_256 | alphaface_256 | inswapper_128
```

## 4. Model Doctor & Opt-In Fetch Helper

Inspect model readiness, tensor shapes, SHA-256 checksums, and active ONNX Runtime Execution Providers:
```bash
# macOS / Linux
.venv/bin/python -m packages.model_registry.doctor
.venv/bin/python -m packages.model_registry.doctor --json

# Windows PowerShell
.\.venv\Scripts\python.exe -m packages.model_registry.doctor --ensure
```

Fetch optional 256px swappers, 68-point landmarker, enhancers, and occluder:
```bash
.venv/bin/python -m packages.model_registry.fetch \
  --download-model hyperswap_1a_256.onnx \
  --download-model alphaface_256.onnx \
  --download-model 2dfan4.onnx \
  --download-model gfpgan_1.4.onnx \
  --download-model gpen_bfr_256.onnx \
  --download-model xseg_1.onnx \
  --download-live-portrait
```

Missing models never crash the server: `/v1/capabilities` reports exact missing paths, and inference endpoints return structured `MODEL_MISSING` (`503`) responses.

## 5. Mobile On-Device Model Delivery & Hardware Requirements

To guarantee smooth 256×256 quality without degrading to low-quality lightweight models, both mobile apps enforce a **hardware capability gate**: devices that meet the requirements unlock both **On-Device** and **Cloud/Server WebRTC** modes; devices below the threshold hide on-device controls automatically and use **Cloud/Server WebRTC** mode.

| Platform | On-Device Engine | Minimum Hardware Requirement | Below-Threshold Behavior |
|---|---|---|---|
| **iOS** | CoreML + Metal (`.vwpkg`) | Physical device (non-simulator), **A15 Bionic / M1+** (`MTLGPUFamily.apple8`), **≥ 6 GB RAM** (≥ 5.5 GB reported), Release (`-O`) build | Hides on-device CoreML section in Settings; defaults to Server/Cloud WebRTC |
| **Android** | ONNX Runtime Mobile (NNAPI-FP16 + XNNPACK) | `arm64-v8a`, **Android 14+ (API 34+)**, **≥ 8 CPU cores**, **≥ 12 GB RAM** (≥ 9.5 GB reported), **Vulkan ≥ 1.3 or Media Performance Class ≥ 34** (no SoC whitelist) | Hides on-device ONNX section in Settings; defaults to Server/Cloud WebRTC |

### Second-stage export

Keep the downloaded ONNX files. Rebuild everything else when a phone or Plan B needs it. `models/coreml/dist/*.vwpkg` is packed from `models/coreml/compiled` the first time a phone asks for it, so that archive does not need to be stored.

| Target | Command | Result |
|---|---|---|
| macOS Plan B | `python scripts/quantize_derived_models.py --static` | `models/coreml_static/*.onnx` with fixed input shapes |
| iOS CoreML | `.venv-coreml/bin/python scripts/quantize_derived_models.py --coreml` | FP16 `.mlpackage` and `.mlmodelc` for `det_10g`, `hyperswap_1a_256`, `xseg_1`; W8A16 for the swapper (`coremltools.optimize.coreml.linear_quantize_weights`, int8 weights, FP16 activations) |
| Android MNN | `python scripts/quantize_derived_models.py --android` | `models/android/scrfd_2.5g_fp16.mnn` and `hyperswap_1a_256_fp16.mnn` |

The CoreML step needs the extra macOS environment in `requirements-mac.txt` (`coremltools`, `torch`, `onnx2torch`). The Android step needs [MNNConvert](https://github.com/alibaba/MNN) on `PATH` (or `--mnnconvert /path/to/MNNConvert`). It runs `MNNConvert -f ONNX --modelFile <src> --MNNModel <dst> --fp16`.

### iOS (CoreML + Metal)
1. Export with the CoreML command above.
2. The server exposes `GET /v1/mobile-models` (manifest) and `GET /v1/mobile-models/{model_name}` (`.vwpkg` packed from the compiled model).
3. `LocalModelManager.swift` checks `supportsOnDeviceSwap`, downloads/unpacks `.vwpkg`, and loads `.mlmodelc`; `LocalCoreMLSwapEngine.swift` executes detection, swap, skin-tone color matching, and local MP4 recording with zero WebRTC compression.

### Android (MNN FP16)
1. Place the prebuilt MNN shared libraries described in [apps/android/README.md](../apps/android/README.md). `libMNN.so` is required to compile the on-device module; OpenCL and Vulkan libraries are optional. These `*.so` files are not stored in the repository.
2. Export with the Android command above. The server serves `GET /v1/mobile-models/mnn/{model_name}`.
3. `DeviceCapability.kt` validates ABI, API level, CPU cores, RAM, and Vulkan 1.3 / Media Performance Class thresholds (no hardcoded SoC whitelist) before exposing on-device controls in `SettingsActivity`.
4. On eligible flagship devices, `LocalModelManager.kt` caches the MNN files and the on-device engine runs FP16 inference, skin-tone color matching, and local MP4 recording.

## 6. Docker Mounts

Mount your local models directory read-only into the container:
```bash
docker run -v /path/to/local/models:/app/models:ro ...
```
Never bake third-party weights into container images.
