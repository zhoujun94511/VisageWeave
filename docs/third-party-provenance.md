# Third-Party Provenance & Governance

## 1. Architectural References (No Copied Source Code)

VisageWeave was written from scratch in a clean-room workspace. The following projects served as architectural and domain references:

1. **Deep-Live-Cam** (`https://github.com/hacksider/Deep-Live-Cam`, commit `08896a51c9a6198f50dc9f7508acf39fc460c8f1`, `AGPL-3.0`): Referenced for single-photo source face swap UX, desktop image/video workflow, and safety/consent check expectations.
2. **FaceFusion** (`https://github.com/facefusion/facefusion`, commit `decc6c9d8f8e014878624452c6e8fe208726b4ec`, `OpenRAIL-AS`): Referenced for modular `FrameProcessor` / `model_registry` separation and ONNX execution provider selection.
3. **DeepFaceLive** (`https://github.com/iperov/DeepFaceLive`, commit `fc7b787bda2b8c186e142c52857458eea3a935ed`, `GPL-3.0`): Referenced for stage-isolated real-time pipeline (`CaptureSource` → `FaceAnalyzer` → `FaceTracker` → `SwapModel` → `FrameProcessor` → `OutputSink`).
4. **Rope-Live** (`https://github.com/aidivas/Rope-Live`, commit `7f612054394a23e44ccacc6ca38b77049a79baa3`, `GPL-3.0`): Recorded for P2 future desktop output research only.

## 2. Core Runtime Dependencies

- **Backend & Inference**: FastAPI (MIT), Uvicorn (BSD-3-Clause), Pydantic (MIT), `aiortc` (BSD-3-Clause), PyAV / FFmpeg (`av`, BSD-3-Clause; underlying FFmpeg LGPL/GPL depending on build), ONNX Runtime / `onnxruntime-gpu` (MIT), OpenCV (`opencv-python`, Apache-2.0), NumPy (BSD-3-Clause), Pillow (HPND).
- **Desktop**: PySide6 (LGPL-3.0 / commercial), `aiortc`, OpenCV.
- **Web**: Vue 3 (MIT), Vite (MIT), TypeScript (Apache-2.0).
- **Android**: Kotlin (Apache-2.0), AndroidX CameraX (Apache-2.0), OkHttp (Apache-2.0), WebRTC Android SDK (BSD-3-Clause).
- **iOS**: Swift (Apache-2.0), AVFoundation (Apple SDK), WebRTC iOS SDK (BSD-3-Clause).

## 3. Model Weights Provenance (User-Provided, Not Distributed)

VisageWeave does **not** ship, mirror, or bundle pretrained weights in its repository or release artifacts. VisageWeave's MIT license applies solely to VisageWeave source code. Users opting in to download or import local weights for personal, non-commercial research must comply with each publisher's original license:

- **InsightFace** (`buffalo_l`: `det_10g.onnx`, `w600k_r50.onnx`; `inswapper_128.onnx`):  
  Source & License: https://github.com/deepinsight/insightface#license  
  Terms: Code is MIT; pretrained weights are strictly **non-commercial research only**.
- **HyperSwap 256** (`hyperswap_1a_256.onnx`):  
  Upstream: FaceFusion `models-3.3.0` (https://huggingface.co/facefusion/models-3.3.0)  
  Terms: **ResearchRAIL** (academic / non-commercial research only).
- **AlphaFace 256** (`alphaface_256.onnx`):  
  Upstream: `andrewyu90/Alphaface_Official` / FaceFusion `models-3.9.0`  
  Terms: **Non-Commercial**.
- **GFPGAN 1.4** (`gfpgan_1.4.onnx`):  
  Upstream: Tencent ARC (`GFPGAN`) / FaceFusion `models-3.0.0`  
  Terms: **Apache-2.0**.
- **GPEN-BFR-256** (`gpen_bfr_256.onnx`):  
  Upstream: `yangxy/GPEN` / FaceFusion `models-3.0.0`  
  Terms: **Non-Commercial**.
- **XSeg** (`xseg_1.onnx`):  
  Upstream: DeepFaceLab (`XSeg`) / FaceFusion `models-3.1.0`  
  Terms: **GPL-3.0** (strictly optional, dynamically loaded at runtime only when supplied locally by the user; never bundled).
