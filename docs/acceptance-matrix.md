# VisageWeave Verification & Acceptance Matrix

This matrix records the current verified status across the Server, Web, Desktop, Android, and iOS targets.

| Target | Built | Automated Tests | Real Model Verified | Real Camera / Real Device | Status & Notes |
|---|---|---|---|---|---|
| Server (`services/api` + `services/media` + `packages/`) | Yes | `pytest -v` (28 passed) + `ruff check` (0 errors) | Yes (`det_10g`, `w600k_r50`, `2dfan4`, `hyperswap_1a_256`, `alphaface_256`, `inswapper_128`, `xseg_1`, `gfpgan_1.4`, `gpen_bfr_256`, `live_portrait_*`) | N/A | CoreML Plan A/B + CUDA/DirectML/CPU EP routing; VFR MP4 timescale normalization + PyAV 19.0.2 audio passthrough verified |
| Web (`apps/web`) | Yes (`vue-tsc --noEmit && vite build`) | Typecheck + Vite production bundle passed | Yes (against `:8010` server) | Verified in browser | Responsive desktop + mobile browser UI, `MediaRecorder` export, `<video preload="auto">` preview/playback, simplified Settings |
| Desktop (`apps/desktop`) | Yes (`scripts/build_desktop.sh` → `dist/desktop/VisageWeaveDesktop.app`) | `ruff check` + offline pipeline tests passed | Yes (Server + Local Offline / Direct GPU) | Verified on macOS (camera-less Mac mini auto-gates Live) | Native `QtMultimedia` inline video player with A/B sync (`⇄`), rotation-aware first-frame preview, OBS virtual cam, macOS Dock support |
| Android (`apps/android`) | Yes (`gradle -p apps/android assembleDebug`) | Debug APK built cleanly | Yes (Server WebRTC + On-Device ORT architecture) | Installed & verified on Samsung Galaxy S20+ 5G (`R5CN30EQKNM`) | CameraX + WebRTC + `VideoView` preview/playback + `DeviceCapability` hardware gate + `LocalOnnxSwapEngine` (NNAPI/XNNPACK) |
| iOS (`apps/ios`) | Yes (`xcodebuild -configuration Release`) | Release arm64 build succeeded | Yes (Server WebRTC + CoreML `.vwpkg` models) | Installed & verified on iPhone 15 Pro Max (`6438F1D0-32A1-5EC3-ADA9-41BB242BBAF7`) | AVFoundation + WebRTC + `AVKit.VideoPlayer` + `LocalCoreMLSwapEngine` (CoreML + Metal, yaw-adaptive mask) |
