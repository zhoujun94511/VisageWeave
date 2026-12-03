# VisageWeave Android App

Native Kotlin client featuring **Server WebRTC Live / File Studio** and **On-Device ONNX Runtime Mobile + NNAPI Zero-Compression Live** modes.

## Prerequisites

- Android SDK (`compileSdk 35`, `minSdk 26`, `targetSdk 35`)
- JDK 17+ (verified with JDK 21)
- Gradle 8.10+ / 9.x (or Android Studio)

## MNN 动态库

服务端 WebRTC 和图片/视频作业不依赖这些库。端侧换脸在编译时要链接 `libMNN.so`，所以编包含端侧模块的 APK 之前需要先放好动态库。`libMNN_CL.so` 和 `libMNN_Vulkan.so` 只用于 GPU 加速，缺失时应用会跳过对应后端。`libc++_shared.so` 是 MNN 使用 `c++_shared` 编译时的运行库。

从 [MNN Releases](https://github.com/alibaba/MNN/releases) 取得对应 ABI 的预编译包，或用 Android NDK 自行编译（`ANDROID_STL=c++_shared`，需要 OpenCL / Vulkan 时打开 `MNN_OPENCL`、`MNN_VULKAN`）。把下面的文件放到对应目录，这些 `*.so` 不进入版本库：

```text
apps/android/app/src/main/jniLibs/arm64-v8a/libMNN.so
apps/android/app/src/main/jniLibs/arm64-v8a/libc++_shared.so
apps/android/app/src/main/jniLibs/armeabi-v7a/libMNN.so
apps/android/app/src/main/jniLibs/armeabi-v7a/libc++_shared.so
```

可选：

```text
libMNN_CL.so
libMNN_Vulkan.so
```

端侧模型本身仍由 `python scripts/quantize_derived_models.py --android` 生成，说明见 [docs/models.md](../../docs/models.md)。

## Build Debug APK

Ensure `apps/android/local.properties` points to your local Android SDK (gitignored):
```properties
sdk.dir=/Users/<USER>/Library/Android/sdk
```

Build from `apps/android/` with the Gradle wrapper (Gradle 8.10.2):
```bash
# macOS / Linux
cd apps/android && ./gradlew assembleDebug

# Windows PowerShell
powershell -ExecutionPolicy Bypass -File .\scripts\build_android.ps1
```

ABI splits are enabled, so the debug outputs are:

- `apps/android/app/build/outputs/apk/debug/app-arm64-v8a-debug.apk`
- `apps/android/app/build/outputs/apk/debug/app-armeabi-v7a-debug.apk`

## Install & Launch on Real Device via ADB

```bash
# 1. Check connected devices
adb devices

# 2. Optional: forward localhost:8010 over USB (no LAN Wi-Fi needed)
adb -s <DEVICE_ID> reverse tcp:8010 tcp:8010

# 3. Install & launch
adb -s <DEVICE_ID> install -r apps/android/app/build/outputs/apk/debug/app-arm64-v8a-debug.apk
adb -s <DEVICE_ID> shell am start -n org.visageweave.android/.MainActivity
```

## Connecting to Local Server & On-Device ONNX

- **USB Reverse (`adb reverse`)**: Set **Server URL** in **Settings** to `http://127.0.0.1:8010`.
- **LAN / Wi-Fi**: Set **Server URL** to `http://<HOST_LAN_IP>:8010` (printed by `run.py` on startup).
- **On-Device ONNX Hardware Requirements**: Forward-compatible capability thresholds (no SoC whitelist) — `arm64-v8a`, **Android 14+ (API 34+)**, **≥ 8 CPU cores**, **≥ 12 GB RAM**, and **Vulkan ≥ 1.3 or Media Performance Class ≥ 34**.
- Devices below this threshold (such as Snapdragon 865 / Galaxy S20+) automatically hide the on-device ONNX section in Settings and use **Server/Cloud WebRTC** mode to maintain smooth 256×256 quality.
- On eligible flagship devices, download local ONNX models in **Settings** (fetched from `/v1/mobile-models/onnx/{name}`) to run zero-compression live swapping and local MP4 recording directly on the phone.
- In-app Image/Video Studio supports native `VideoView` preview & playback, locked optimal algorithm defaults (keeping only essential controls such as preserve mouth and swap all faces in Settings), and timestamped exports (`visageweave_out_YYYYMMDD_HHMMSS.png/.mp4`).
