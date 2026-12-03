# VisageWeave Full-Stack Engineering Audit & Verification Report

Audit Date: 2026-11-23  
Environment: Windows 11, Python 3.13.5 (`.venv`), Node v22.17.0, Java 21.0.9, NVIDIA GeForce RTX 4060 (CUDA 12.6, 8188 MiB), Android SDK `android-35` + ADB device `83fc400c`.

---

## 1. Baseline & Architecture Summary

- **Git Status**: Clean greenfield VisageWeave repository (no pre-existing code overwritten; all files added/modified cleanly).
- **Two Verified End-to-End Chains**:
  1. **Live Camera Mode**: Native/browser camera capture → `POST /v1/source-assets` → `POST /v1/sessions` (consent + protocol + concurrency) → `POST /v1/sessions/{id}/offer` (SDP) → `SessionVideoProcessorTrack` → `BoundedLatestFrameQueue(maxsize=2)` → `ThreadPoolExecutor` (`FacePipeline` with `config_generation` guard) → WebRTC return track → Client preview & explicit recording.
  2. **File Job Mode (No Camera Required)**: Client selects source portrait + target image/video → `POST /v1/source-assets` + `POST /v1/target-assets` → `POST /v1/jobs` → `JobManager` sequential `FacePipeline` / `av` muxing (preserving FPS & audio) → `GET /v1/jobs/{id}` progress / `DELETE /v1/jobs/{id}` cancel → `GET /v1/jobs/{id}/output` preview/save/share.
- **Local Models**: No `.onnx` weights currently in `./models/`. Run `.\.venv\Scripts\python.exe -m packages.model_registry.doctor --ensure` to import or download local weights before real-model E2E.

---

## 2. Issues Found & Fixed (P0 / P1)

| ID | Sev | Component & Location | Symptom & Root Cause | Fix & Verification |
|---|---|---|---|---|
| AUD-01 | P0 | `services/api/app.py`, `services/api/store.py` | Idempotent `POST /v1/sessions` retry returned `429 SERVER_FULL` at capacity. | Checked `get_idempotent()` before capacity guard; verified by `pytest`. |
| AUD-02 | P0 | `services/api/app.py`, `services/media/queue.py` | Missing ONNX models emitted `WORKER_CRASHED` or passed through unswapped frames on `/offer`. | Added `503 MODEL_MISSING` fast-fail on `/offer` and explicit `MODEL_MISSING`/`BACKEND_INCOMPATIBLE` classification. |
| AUD-03 | P0 | `services/api/store.py`, `services/api/app.py` | Stopped/failed sessions remained in memory indefinitely. | Added `cleanup_stopped()` to 30s background lifespan reaper. |
| AUD-04 | P1 | `services/api/jobs.py` | Odd-dimension target videos fail `libx264`/`yuv420p` encoding; unreadable target images raised `WORKER_CRASHED`. | Rounded output dims to even (`& ~1`) with resize if needed; set `ErrorCode.TARGET_INVALID_ASSET` on decode failure. |
| AUD-05 | P1 | `apps/desktop/camera.py`, `webrtc_client.py`, `main.py` | Windows `CAP_DSHOW`-only probe; blocking `open()` in async; hardcoded `480x360` preview; Server File Job tab didn't show progress or have Cancel. | Added `CAP_DSHOW -> CAP_MSMF` fallback, `asyncio.to_thread`, dynamic `QLabel` scaling, `srv_file_status_signal`, `Cancel Job` button, and `mimetypes.guess_type`. |
| AUD-06 | P1 | `apps/web/src/App.vue`, `index.html` | Missing `track.onended` handler, `models_ready` guard, 3-mode file job UI, favicon 404, and form `id`/`name`/username accessibility attributes. | Added all guards, 3-mode UI (`Live Camera` / `Image Swap` / `Video Swap`), inline SVG favicon, and form `id`/`name`/hidden username; verified in Chrome at `1280x800` & `390x844`. |
| AUD-07 | P1 | `apps/android` (`MainActivity.kt`, `activity_main.xml`) | Image Job result was saved/sharable but not previewed in-app. | Added `ivJobResult` (`ImageView`) in-app preview on image job completion; rebuilt `app-debug.apk` & installed on `83fc400c`. |

---

## 3. Static Checks, Builds & Automated Tests

| Check | Command | Result |
|---|---|---|
| Python Test Suite | `.\.venv\Scripts\python.exe -m pytest -v` | **8 passed in 5.94s** (includes `test_file_jobs.py` + `test_webrtc_loopback.py`) |
| Model Doctor | `.\.venv\Scripts\python.exe -m packages.model_registry.doctor` | **Passed** (`CUDAExecutionProvider` + `CPUExecutionProvider`; reports missing `.onnx` in `./models/`) |
| Ruff (`E,F,W,I`) | `.\.venv\Scripts\ruff.exe check --select E,F,W,I contracts packages services tests apps/desktop` | 0 syntax/unused-import errors; 24 minor `E501` (>100 char) line-length notices |
| Web Build | `cd apps/web && npm run build` | **Passed** (`vue-tsc --noEmit && vite build`) |
| Chrome 3-Mode UI Check | `http://127.0.0.1:4173/` (`1280x800` & `390x844`) | **Passed** — 0 console 404s, all 3 modes verified, file modes hide camera controls |
| WebRTC 640x480 Loopback | 60-frame synthetic `aiortc` loopback | **20.6 FPS** (`input_fps=21.7`, `output_fps=21.7`, `dropped_frames=0`, `queue_depth=0`) |
| Android Build & Install | `gradle assembleDebug lintDebug` + `adb -s 83fc400c install -r` | **APK Built & Installed** (`MainActivity` running on `83fc400c`) |

---

## 4. Verification Matrix

| Target | Static / Build | No-Camera File Mode | Image Real Model | Video Real Model | Live Camera Real Model | Notes |
|---|---|---|---|---|---|---|
| **Server** (`services/` + `packages/`) | Passed (`8/8 pytest`) | **Automated Passed** (no camera required) | Pending Local Models | Pending Local Models | Pending Local Models | Run `doctor --ensure` to import/download weights |
| **Web** (`apps/web`) | **Built** (`vue-tsc` + Vite) | **Chrome UI Verified** (`1280x800` & `390x844`) | Pending Models | Pending Models | Pending Models + Webcam | Zero horizontal overflow |
| **Desktop** (`apps/desktop`) | Import OK | Offline image test passed | Pending Models | Pending Models | Pending Models + Webcam | No physical webcam on this Windows host |
| **Android** (`apps/android`) | **APK Built** + Installed (`83fc400c`) | UI & API wired; pending LAN run | Pending Models + LAN | Pending Models + LAN | Pending Models + LAN | Real device `83fc400c` ready |
| **iOS & macOS** (`apps/ios`) | Source complete | **Unverified** (Mac required) | **Unverified** | **Unverified** | **Unverified** | Verify on Mac per `apps/ios/README.md` |
