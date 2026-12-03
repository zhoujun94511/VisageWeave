# Upstream Audit & Baseline Capability Matrix

Audit Date: 2026-11-23  
Workspace State at Audit Start: Greenfield empty workspace (`d:\projectx\VisageWeave` contained only `.idea/` and `.venv/` with Python 3.13.5).

Because the workspace started empty, VisageWeave is implemented as a **clean-room original codebase** (MIT-licensed) rather than a code fork of AGPL-3.0/GPL-3.0/OpenRAIL-AS repositories. Architectural patterns are studied and adapted cleanly without copying copyleft or incompatible-license source code.

## Reference Repositories Audited

| Repository | URL | Audited Commit (HEAD) | License | What Was Studied / Adapted |
|---|---|---|---|---|
| Deep-Live-Cam | https://github.com/hacksider/Deep-Live-Cam | `08896a51c9a6198f50dc9f7508acf39fc460c8f1` | AGPL-3.0 | Single-source-photo desktop swap workflow, image/video/webcam UX flow, content/safety check concept |
| FaceFusion | https://github.com/facefusion/facefusion | `decc6c9d8f8e014878624452c6e8fe208726b4ec` | OpenRAIL-AS | Composable processor pipeline, model registry & execution provider abstraction, model hash/validation separation |
| DeepFaceLive | https://github.com/iperov/DeepFaceLive | `fc7b787bda2b8c186e142c52857458eea3a935ed` | GPL-3.0 | Multi-stage pipeline separation (Capture → Detector → Aligner → Swapper → Merger → Output) and bounded frame queue |
| Rope-Live | https://github.com/aidivas/Rope-Live | `7f612054394a23e44ccacc6ca38b77049a79baa3` | GPL-3.0 | Future P2 research reference for desktop camera/OBS output concepts (not used as 4-client base) |

## Four-State Baseline Table (At Project Start)

| Capability | State at Audit | Target in VisageWeave |
|---|---|---|
| Desktop physical camera (Win/Linux/macOS) | Not Yet Implemented (greenfield) | P0/P1: PySide6 + OpenCV/AVFoundation/V4L2 + WebRTC server mode + optional local mode |
| Desktop offline image & video processing | Not Yet Implemented (greenfield) | P0: Offline image & video processor preserving frame rate & audio (no live frame-drop) |
| Web browser camera + WebRTC live swap | Not Yet Implemented (greenfield) | P0/P1: Vue 3 + TypeScript + Vite (`getUserMedia` + `RTCPeerConnection`) |
| Android native app (CameraX + WebRTC) | Not Yet Implemented (greenfield) | P0/P1: Kotlin + CameraX single-owner + WebRTC + APK build |
| iOS native app (AVFoundation + WebRTC) | Not Yet Implemented (greenfield) | P0/P1: Swift + AVFoundation single-owner + WebRTC + Xcode project |
| Server control + WebRTC + ONNX inference | Not Yet Implemented (greenfield) | P0/P1: FastAPI + `aiortc` + ONNX Runtime (`face_core` + `model_registry`) |
| Explicit recording & local export/share | Not Yet Implemented (greenfield) | P1: Explicit user-triggered recording across all 4 clients |
| Multi-face mapping / virtual camera / 3rd-party App | Not Yet Implemented | Out of scope for P0/P1 (P2 research only; virtual cam not promised) |

## License & Distribution Decision

- VisageWeave's own source code is original and licensed under **MIT** (`LICENSE`), avoiding AGPL-3.0 network-service source-disclosure entanglement and OpenRAIL-AS/GPL-3.0 cross-license conflicts.
- No third-party pretrained model weights are bundled in the repository, installers, or Docker images.
