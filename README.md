<div align="center">
<h1>
  <img src="assets/icon/readme_mark.png" width="88" height="67" alt="VisageWeave">
  <br>
  VisageWeave
</h1>

**跨平台实时人像融合与换脸工作台**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Clients](https://img.shields.io/badge/Clients-Web%20%7C%20macOS%20%7C%20Windows%20%7C%20iOS%20%7C%20Android-2563EB)](#客户端与打包)
[![License](https://img.shields.io/badge/License-MIT-64748B)](LICENSE)

[简体中文](README.md) · [English](README_en.md)

[核心能力](#核心能力) · [界面预览](#界面预览) · [快速开始](#快速开始) · [客户端与打包](#客户端与打包) · [常见问题](#常见问题) · [免责声明与协议](#免责声明与协议)

</div>

---

VisageWeave 是一个可**完全本地自托管**的 AI 换脸工作台。只需在一台电脑或服务器上部署，就能通过 **Web 浏览器、macOS / Windows 桌面端、iPhone 和 Android** 四端进行实时摄像头换脸、照片换脸和视频换脸。

---

## 核心能力

| 能力 | 说明 |
| --- | --- |
| **实时摄像头换脸** | 支持浏览器、桌面端和手机摄像头实时换脸，桌面端可输出到 **OBS 虚拟摄像头** 或录制 MP4 |
| **照片与视频处理** | 支持单图/视频一键换脸，自动保留视频原声与竖屏方向，四端均可直接在应用内预览播放与导出 |
| **多图融合与多人同框** | 支持上传 1–6 张不同角度人像自动融合，提升侧脸相似度；可选仅换主脸或一键「多人脸全换」 |
| **云端 + 端侧双模式** | 旗舰手机与桌面显卡支持纯端侧离线运行（无网络压缩）；浏览器与普通设备自动走你的自建服务端 |
| **开箱即用免调参** | 默认锁定最佳融合、光影匹配与遮挡修复策略；内置 **48 张人像示例素材** 与中英双语界面 |

---

## 界面预览

### Web 工作台
<p align="center">
  <img src="pic/webinterface.webp" alt="Web Studio" width="90%" />
</p>

### macOS 桌面端
<p align="center">
  <img src="pic/desktopmac.webp" alt="Desktop macOS" width="90%" />
</p>

### iOS & Android 客户端

| iOS 客户端 | Android 客户端 |
| :---: | :---: |
| <img src="pic/iosapp.webp" alt="iOS App" width="260" /> | <img src="pic/androidapp.webp" alt="Android App" width="260" /> |

---

## 快速开始

### 前置要求
- **Python 3.11+**（推荐 3.13）
- **Node.js 18+**（仅运行 Web 工作台需要）
- 可选硬件加速：NVIDIA CUDA（Windows / Linux）、Apple Silicon CoreML（macOS）或 DirectML（Windows）

### 1. 安装依赖

```bash
git clone https://github.com/zhoujun94511/VisageWeave.git VisageWeave
cd VisageWeave

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 仅在需要 CoreML 转换或 PyInstaller 打包时安装（macOS）
# pip install -r requirements-mac.txt

# 安装 Web 前端依赖（仅需一次）
cd apps/web && npm install && cd ../..
cp .env.example .env
```

<details>
<summary>Windows PowerShell 命令</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd apps\web; npm install; cd ..\..
copy .env.example .env
```

</details>

### 2. 获取模型权重

> 本项目仓库不包含预训练模型权重，需按需下载到本地 `./models/` 目录。

```bash
# 基础模型（人脸检测 + 特征提取 + 基础换脸）
python -m packages.model_registry.doctor --ensure

# 推荐：补齐高清换脸、遮挡修复与画质增强模型
python -m packages.model_registry.fetch \
  --download-model hyperswap_1a_256.onnx \
  --download-model 2dfan4.onnx \
  --download-model xseg_1.onnx \
  --download-model gfpgan_1.4.onnx \
  --download-model gpen_bfr_256.onnx \
  --download-live-portrait

# 需要端侧或 macOS 全 CoreML 时再量化，不要把产物长期留在 models/ 里
# python scripts/quantize_derived_models.py --static
# .venv-coreml/bin/python scripts/quantize_derived_models.py --coreml
# python scripts/quantize_derived_models.py --android
```

### 3. 启动服务

```bash
python run.py
```

启动后终端会输出访问地址：
- **Web 工作台**：`https://<局域网IP>:5173`
- **桌面端 / 手机端连接地址**：四端默认连接 `http://127.0.0.1:8010`（本机使用或 Android `adb reverse` 直连无需修改）；若需通过局域网 / 远程连接，请在对应客户端的**设置界面**中将 `http://127.0.0.1:8010` 替换为终端输出的实际服务器 IP 地址（如 `http://<实际IP>:8010`）。

<details>
<summary>常用启动参数</summary>

- `python run.py --no-web`：仅启动后端服务（供桌面端或手机端连接）。
- `python run.py --with-media-gw`：同时拉起 Go 媒体网关（需先安装 Go 并编译 `services/media_gw`）。
- `python run.py stop`：清理残留占用端口。

</details>

---

## 客户端与打包

| 客户端 | 说明 | 文档 / 命令 |
| --- | --- | --- |
| **Web 工作台** | 电脑与手机浏览器打开即用 | 随 `run.py` 自动启动；构建：`cd apps/web && npm run build` |
| **Desktop (macOS / Windows)** | 独立桌面应用，支持本地离线、左右视频同步对比播放、虚拟摄像头 | 直接运行：`python -m apps.desktop.main`<br>macOS 打包：`bash scripts/build_desktop.sh`<br>Windows 打包：`.\scripts\build_desktop.ps1` |
| **iOS (SwiftUI)** | 支持服务端模式与旗舰机型 CoreML 端侧实时换脸 | [apps/ios/README.md](apps/ios/README.md) |
| **Android (Kotlin)** | 支持服务端模式与旗舰机型 ONNX 端侧实时换脸 | [apps/android/README.md](apps/android/README.md) |

更多技术文档：[模型与硬件加速说明](docs/models.md) · [隐私与使用边界](docs/privacy-and-limits.md) · [验证矩阵](docs/acceptance-matrix.md)

---

## 常见问题

- **局域网打开 Web 端提示证书不安全或摄像头无法开启？**  
  局域网内浏览器要求 HTTPS 才能调用摄像头，`run.py` 会自动生成本地自签名证书。首次访问时点击「高级 → 继续前往」即可。
- **为什么电脑上没有看到「实时摄像头」模式？**  
  程序会自动检测物理摄像头；在没有摄像头的机器（如 Mac mini）上会自动隐藏实时模式，直接进入图片/视频处理界面。
- **独立打包的桌面 App 如何开启本地离线模式？**  
  将模型目录放入 `~/Library/Application Support/VisageWeave/models`（macOS）或 `%LOCALAPPDATA%\VisageWeave\models`（Windows），或在桌面端设置中指定模型路径即可。

---

## 目录与提交范围

仓库目前按源码提交，不包含本机虚拟环境、构建产物和模型权重。

| 路径 | 内容 |
| --- | --- |
| `services/api`、`services/media` | FastAPI 服务与 WebRTC 推理管线 |
| `services/media_gw` | 可选 Go 媒体网关源码（编译出的二进制不入库） |
| `packages/face_core`、`packages/model_registry` | 换脸管线与模型校验、下载 |
| `apps/web` | Vue 3 + Vite 工作台 |
| `apps/desktop` | PySide6 桌面端 |
| `apps/ios` | SwiftUI 客户端（服务端 WebRTC + CoreML 端侧） |
| `apps/android` | Kotlin 客户端（服务端 WebRTC + 可选 MNN 端侧） |
| `contracts` | HTTP / WebRTC 协议 |
| `assets/presets` | 48 张 WebP 示例人像 |
| `tests` | API、管线与离线任务测试 |
| `docs` | 模型、隐私、架构与验收说明 |

以下内容留在本机，已写入 `.gitignore`：`.venv`、`.venv-coreml`、`models/` 下的权重、`.env`、`.certs/`、`apps/android/local.properties`、`jniLibs` 里的 `*.so`、Gradle / CMake 缓存、`node_modules`、`build/`、`dist/`、APK。克隆后执行 `cp .env.example .env`，再按 [docs/models.md](docs/models.md) 下载模型。编译 Android 端侧推理前，按 [apps/android/README.md](apps/android/README.md) 放入 MNN 动态库。

---

## 免责声明与协议

- **合法与合规使用**：本项目仅用于技术研究、个人创作与授权演示，**严禁用于任何未经本人授权的换脸、欺诈或违法用途**。使用服务端模式时，必须由用户在界面内明确确认肖像授权后方可传输。
- **开源协议**：本项目源代码基于 [MIT](LICENSE) 协议开源；第三方预训练模型权重受其各自上游许可约束，详见 [docs/models.md](docs/models.md)。
