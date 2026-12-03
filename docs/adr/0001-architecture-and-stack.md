# ADR 0001: Single Unified Server Inference Path & Clean-Room Architecture

- **Status**: Accepted
- **Date**: 2026-11-23

## Context

VisageWeave must deliver a real-time face-swap loop across four clients (Desktop, Web, Android, iOS) plus a shared Server, while preserving offline desktop image/video processing and avoiding premature P2 complexity (on-device mobile/WebGPU inference, virtual cameras, third-party app hooks).

## Decisions

1. **Clean-Room Original Codebase (MIT)**:
   Because the workspace started empty, we build original modular packages (`packages/face_core`, `packages/model_registry`, `services/api`, `services/media`, `contracts/`) instead of copying AGPL-3.0/GPL-3.0/OpenRAIL-AS code.
2. **Unified P0/P1 Inference Path**:
   All four clients capture camera frames natively in-app, send video via WebRTC (`RTCPeerConnection`) to the user's VisageWeave Server, receive swapped video back via WebRTC, and render it in-app. Desktop additionally retains an optional local offline image/video (and optional local live) path.
3. **Technology Choices**:
   - **Server**: Python 3.13 + FastAPI + `aiortc` + ONNX Runtime (`CUDAExecutionProvider` with automatic `CPUExecutionProvider` fallback). Chosen for rapid end-to-end WebRTC media + ONNX integration on Windows/Linux/macOS.
   - **Web**: Vue 3 + TypeScript + Vite. Native `getUserMedia` + `RTCPeerConnection` + `MediaRecorder` for P1 export.
   - **Desktop**: PySide6 + OpenCV (`VideoCapture` with platform backend hints: DirectShow/MSMF on Windows, V4L2 on Linux, AVFoundation on macOS) + `aiortc` for server mode + local `face_core` for offline image/video.
   - **Android**: Kotlin + CameraX (single camera owner, `ImageAnalysis` / `Surface` -> WebRTC `VideoCapturer`) + `org.webrtc` + OkHttp.
   - **iOS**: Swift + AVFoundation (single `AVCaptureSession` owner, `alwaysDiscardsLateVideoFrames = true`) + WebRTC.
4. **Explicit Consent & Privacy Boundary**:
   Server mode requires explicit user acknowledgment before transmitting camera frames or source images. Default behavior never persists raw camera frames or embeddings to disk or logs.
