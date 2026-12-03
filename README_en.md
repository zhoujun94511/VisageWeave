<div align="center">
<h1>
  <img src="assets/icon/readme_mark.png" width="88" height="67" alt="VisageWeave">
  <br>
  VisageWeave
</h1>

**Self-Hosted Cross-Platform AI Face-Swap Studio**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Clients](https://img.shields.io/badge/Clients-Web%20%7C%20macOS%20%7C%20Windows%20%7C%20iOS%20%7C%20Android-2563EB)](#clients--builds)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

[简体中文](README.md) · [English](README_en.md)

[Features](#features) · [Screenshots](#screenshots) · [Quick Start](#quick-start) · [Clients & Builds](#clients--builds) · [FAQ](#faq) · [Disclaimer & License](#disclaimer--license)

</div>

---

VisageWeave is a **self-hosted AI face-swap studio** for live camera streams, photos, and videos. Deploy it once on your computer or server and use it across **Web, macOS / Windows Desktop, iPhone, and Android**.

---

## Features

| Feature | Overview |
| --- | --- |
| **Live Camera Swap** | Real-time webcam & phone camera swapping, with **OBS Virtual Camera** output and MP4 recording on Desktop |
| **Photo & Video Swap** | One-click image & video face swapping that preserves original audio and portrait orientation, with built-in playback on all 4 clients |
| **Multi-Photo & Multi-Face** | Upload 1–6 reference photos for stronger likeness, and toggle between main-face or **Swap All Faces** |
| **On-Device + Server Modes** | Flagship iOS/Android devices & Desktop GPUs can run locally with zero compression; browsers and lighter devices connect to your server |
| **Zero-Friction Defaults** | Optimal lighting, skin-tone matching, occlusion handling, and expression preservation are locked in out of the box, with **48 built-in sample portraits** and bilingual UI |

---

## Screenshots

### Web Studio
<p align="center">
  <img src="pic/webinterface.webp" alt="Web Studio" width="90%" />
</p>

### macOS Desktop
<p align="center">
  <img src="pic/desktopmac.webp" alt="Desktop macOS" width="90%" />
</p>

### iOS & Android Apps

| iOS App | Android App |
| :---: | :---: |
| <img src="pic/iosapp.webp" alt="iOS App" width="260" /> | <img src="pic/androidapp.webp" alt="Android App" width="260" /> |

---

## Quick Start

### Prerequisites
- **Python 3.11+** (3.13 recommended)
- **Node.js 18+** (for the Web UI)
- Optional acceleration: NVIDIA CUDA (Windows / Linux), Apple Silicon CoreML (macOS), or DirectML (Windows)

### 1. Install Dependencies

```bash
git clone https://github.com/zhoujun94511/VisageWeave.git VisageWeave
cd VisageWeave

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS only, when converting CoreML models or packaging with PyInstaller
# pip install -r requirements-mac.txt

# Install Web UI dependencies (once)
cd apps/web && npm install && cd ../..
cp .env.example .env
```

<details>
<summary>Windows PowerShell</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd apps\web; npm install; cd ..\..
copy .env.example .env
```

</details>

### 2. Download Model Weights

> VisageWeave does not bundle pretrained weights. Fetch them on demand into `./models/`:

```bash
# Baseline models (detection + recognition + baseline swapper)
python -m packages.model_registry.doctor --ensure

# Recommended: HD swapper, occlusion mask, restoration & 3D expression models
python -m packages.model_registry.fetch \
  --download-model hyperswap_1a_256.onnx \
  --download-model 2dfan4.onnx \
  --download-model xseg_1.onnx \
  --download-model gfpgan_1.4.onnx \
  --download-model gpen_bfr_256.onnx \
  --download-live-portrait

# Rebuild derived weights only when you need them. See docs/models.md.
# python scripts/quantize_derived_models.py --static
# .venv-coreml/bin/python scripts/quantize_derived_models.py --coreml
# python scripts/quantize_derived_models.py --android
```

### 3. Launch

```bash
python run.py
```

The launcher prints your local URLs:
- **Web Studio**: `https://<LAN_IP>:5173`
- **Server URL (for Desktop / iOS / Android)**: All four clients default to `http://127.0.0.1:8010` (ready out of the box for same-machine use or Android `adb reverse`). When connecting over LAN or from another host, open **Settings** in the client and replace `http://127.0.0.1:8010` with your actual server IP (e.g. `http://<SERVER_IP>:8010`).

<details>
<summary>Useful Launch Flags</summary>

- `python run.py --no-web`: Run only the backend server (for Desktop or mobile apps).
- `python run.py --with-media-gw`: Also launch the Go `pion` media gateway (requires Go and a built `services/media_gw` binary).
- `python run.py stop`: Clean up any leftover processes on occupied ports.

</details>

---

## Clients & Builds

| Client | Overview | Docs / Commands |
| --- | --- | --- |
| **Web Studio** | Zero-install browser app for desktop and mobile | Starts with `run.py`; build: `cd apps/web && npm run build` |
| **Desktop (macOS / Windows)** | Standalone app with offline mode, A/B video sync playback, and virtual camera | Run: `python -m apps.desktop.main`<br>macOS bundle: `bash scripts/build_desktop.sh`<br>Windows bundle: `.\scripts\build_desktop.ps1` |
| **iOS (SwiftUI)** | Server mode + on-device CoreML live mode on flagship devices | [apps/ios/README.md](apps/ios/README.md) |
| **Android (Kotlin)** | Server mode + on-device ONNX live mode on flagship devices | [apps/android/README.md](apps/android/README.md) |

Technical docs: [Models & Hardware Routing](docs/models.md) · [Privacy & Scope Limits](docs/privacy-and-limits.md) · [Acceptance Matrix](docs/acceptance-matrix.md)

---

## FAQ

- **Why does the browser show a security warning on the LAN URL?**  
  Browsers require HTTPS for camera access over LAN. `run.py` generates a local self-signed certificate automatically — accept it once under *Advanced → Proceed*.
- **Why is Live Camera mode hidden on my computer?**  
  Headless machines without a physical webcam (such as a Mac mini) automatically hide Live mode and open straight into Photo/Video mode.
- **How do I enable offline mode in the standalone Desktop app?**  
  Place your models folder in `~/Library/Application Support/VisageWeave/models` (macOS) or `%LOCALAPPDATA%\VisageWeave\models` (Windows), or pick a custom folder in Desktop Settings.

---

## Repository layout

The repository tracks source and small assets. Local environments, build outputs, and model weights stay on disk.

| Path | Contents |
| --- | --- |
| `services/api`, `services/media` | FastAPI server and WebRTC inference pipeline |
| `services/media_gw` | Optional Go media gateway sources (the compiled binary is not tracked) |
| `packages/face_core`, `packages/model_registry` | Swap pipeline, model checks, and downloads |
| `apps/web` | Vue 3 + Vite studio |
| `apps/desktop` | PySide6 desktop app |
| `apps/ios` | SwiftUI client (server WebRTC + on-device CoreML) |
| `apps/android` | Kotlin client (server WebRTC + optional on-device MNN) |
| `contracts` | HTTP / WebRTC protocol |
| `assets/presets` | 48 WebP sample portraits |
| `tests` | API, pipeline, and offline job tests |
| `docs` | Models, privacy, architecture, and acceptance notes |

Ignored by `.gitignore`: `.venv`, `.venv-coreml`, weights under `models/`, `.env`, `.certs/`, `apps/android/local.properties`, `*.so` files under `jniLibs`, Gradle / CMake caches, `node_modules`, `build/`, `dist/`, and APKs. After clone, run `cp .env.example .env` and download models as described in [docs/models.md](docs/models.md). Before building on-device Android inference, install the MNN libraries as described in [apps/android/README.md](apps/android/README.md).

---

## Disclaimer & License

- **Responsible Use**: VisageWeave is intended strictly for research, personal creative workflows, and authorized demonstrations. Explicit in-app consent is required before sending any media to a server.
- **License**: Source code is released under the [MIT](LICENSE) License. Third-party model weights remain governed by their respective upstream licenses (see [docs/models.md](docs/models.md)).
