# VisageWeave iOS App

Native SwiftUI client featuring both **Server WebRTC Live / File Studio** and **On-Device CoreML + Metal Zero-Compression Live** modes.

## Prerequisites

- macOS with Xcode 16+ (verified with Xcode 26.5, iOS 16.0+ deployment target)
- Apple Developer Team ID for real-device signing
- Optional: `xcodegen` (`brew install xcodegen`) if regenerating `VisageWeave.xcodeproj` from `project.yml`

## Build & Install on Real iPhone

```bash
# Build Release (-O) for physical iPhone (required for full on-device CoreML FPS)
xcodebuild -project apps/ios/VisageWeave.xcodeproj \
  -scheme VisageWeave \
  -configuration Release \
  -destination 'generic/platform=iOS' \
  -derivedDataPath /tmp/vw_ios_dd \
  DEVELOPMENT_TEAM=<YOUR_TEAM_ID> \
  -allowProvisioningUpdates build

# Install via devicectl
xcrun devicectl device install app --device <DEVICE_UDID> \
  /tmp/vw_ios_dd/Build/Products/Release-iphoneos/VisageWeave.app
```

Or open `apps/ios/VisageWeave.xcodeproj` in Xcode, select **Release** in the Run scheme, choose your Team under **Signing & Capabilities**, connect your iPhone via USB, and press **Run (`Cmd+R`)**.

## Connecting to Local Server & On-Device CoreML

- Ensure your iPhone and server host share the same LAN and set **Server URL** in **Settings** to `http://<HOST_LAN_IP>:8010` (printed by `run.py` on startup).
- **On-Device CoreML Hardware Requirements**: Physical iPhone/iPad with **A15 Bionic / M1 or newer** (`MTLGPUFamily.apple8`) and **≥ 6 GB RAM** (e.g. iPhone 13 Pro / 14 / 15 / 16 series, M-series iPads). Always build with **`-configuration Release`** (`-O`) for full 20–30 FPS performance.
- Devices below this hardware threshold automatically hide the on-device CoreML section in Settings and default to **Server/Cloud WebRTC** mode.
- On supported devices, run `scripts/convert_coreml_models.py` on the server so `/v1/mobile-models` serves `.vwpkg` bundles, then tap **Download Models** in iOS Settings.
- Note: iOS Simulator has no physical camera; Live mode is automatically gated when no hardware camera is present.
- In-app Image/Video Studio supports native `AVKit.VideoPlayer` preview & playback, locked optimal algorithm defaults (keeping only essential controls such as preserve mouth and swap all faces in Settings), and timestamped exports (`visageweave_out_YYYYMMDD_HHMMSS.png/.mp4`).
