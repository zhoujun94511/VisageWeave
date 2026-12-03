# Privacy Notice & Known Scope Limits

## Privacy & Consent

- **Explicit Server-Mode Consent**: Before any camera frame or source image leaves the client, the user must explicitly confirm both:
  1. Authorization/rights to use the selected source portrait.
  2. Acknowledgment that camera frames and the source image are transmitted to the user-configured VisageWeave Server for processing.
- **No Persistent Raw Frames or Embeddings**: By default, the server holds source images and derived embeddings in memory only for the active session and TTL (`VISAGEWEAVE_SOURCE_TTL_SECONDS`, default 1800s), and never writes raw frames or embeddings to logs or crash reports.
- **Explicit Recording**: Video recording is off by default and only runs when explicitly triggered by the user in-app.

## Known Scope Limits

- **No Third-Party App Injection or Kernel Drivers**: VisageWeave does **not** inject into or hook WeChat, QQ, Douyin, Zoom, or other third-party apps, and does not ship kernel/virtual camera drivers or require root/jailbreak. (On Desktop, users may optionally route output to an externally installed OBS Virtual Camera.)
- **No Pretrained Weights Distributed**: Users must opt in to import or fetch their own local model weights (`det_10g.onnx`, `w600k_r50.onnx`, `hyperswap_1a_256.onnx`, `inswapper_128.onnx`, etc.) for personal, non-commercial research.
- **Mobile On-Device Hardware Gate**: On-device live inference (iOS CoreML + Metal; Android ORT Mobile + NNAPI) is unlocked only on devices meeting minimum GPU/RAM/OS thresholds; below-threshold devices default to Server/Cloud WebRTC mode.
- **Multi-Face Swap**: Supports both single largest face (`largest`, default) and all detected faces (`all`, toggled in Settings), mapping the blended source identity onto selected faces.
