# VisageWeave 映织 — 四端界面与交互重构报告

Date: 2026-11-23  
Scope: **Web (`apps/web`)**, **Desktop (`apps/desktop`)**, **Android (`apps/android`)**, **iOS (`apps/ios`)**

---

## 1. 改造前基线问题（结合 Web 实测与四端走查）

- **技术术语外露与表单堆叠**：原界面出现 `Personal Research Web Client`、`Server URL`、`API Token`、`WebRTC`、`480p @ 15 FPS` 等实现词汇，且顶部巨大“1/2/3 步骤卡”挤占了媒体画面空间。
- **空状态与错误反馈不明确**：未开相机/未连接时出现大块黑色空白框；`IDLE — Not connected` 与红色 `Cannot reach server: Failed to fetch` 同时出现，缺少可操作引导与可展开诊断。
- **窄屏体验割裂**：手机窄屏需穿过很长的配置表单才能触达底部操作按钮；禁用的红色停止按钮在空闲时也占据显眼位置。
- **中英文混排**：系统原生文件选择器（中文）与英文界面标签混排。

---

## 2. 参考项目与设计取舍表

| 参考项目 | 借鉴重点 | VisageWeave 对应场景 | 实际落地改动（不照搬无关复杂功能） |
|---|---|---|---|
| **OBS Studio** | 预览/输出双画布优先、来源与控制分离 | Desktop (`apps/desktop/main.py`) | 采用 `QSplitter` 左侧双预览舞台 + 右侧上下文 Dock + 顶部可折叠连接抽屉 |
| **LiveKit Meet** | 设备准备、权限/占用空状态、紧凑实时控制条 | 四端「实时摄像头」模式 | 为未开相机/拒绝权限/被占用/等待首帧提供明确空状态与一键切换至文件模式入口 |
| **Immich** | 图片/视频素材预览、作业进度、保存与系统分享 | 四端「图片处理 / 视频处理」模式 | 源人像与目标文件视觉分离；支持未连接先选本地素材、实时进度条、取消与结果分享 |
| **Shotcut** | 媒体任务与属性/结果区关系 | Desktop 服务端作业与本机离线模式 | 保留「本机离线图片/视频」回归，新增「服务端图片/视频」作业进度条与取消，不引入时间线 |

---

## 3. 逐端改造文件与关键交互

1. **Web (`apps/web/src/App.vue`, `index.html`)**：
   - 顶部紧凑工作台栏（品牌 + `实时摄像头 / 图片处理 / 视频处理` 分段切换 + 连接状态胶囊开关，点击展开服务地址/令牌设置）。
   - 桌面端左舞台（`1fr`）+ 右上下文面板（`330px`）；`<= 960px` 自动转为单列聚焦布局。
   - 新增 `liveDisabledReason` / `fileDisabledReason` 明确提示禁用原因，仅在运行时显示暂停/停止/录制危险按钮；新增 `modeEpoch` 防止快速切换模式导致旧请求回写；`onBeforeUnmount` 释放全部 Object URL 与媒体轨。
2. **Desktop (`apps/desktop/main.py`)**：
   - 重构为深色媒体工作台（`QSplitter` + `QStackedWidget`），支持窗口自适应缩放（最小 `880×580`）与 `Ctrl+O` 快捷键；顶部可折叠连接设置抽屉；明确区分「实时摄像头」「图片/视频处理（服务端）」「本机离线图片/视频」。
3. **Android (`apps/android/app/src/main/res/layout/activity_main.xml`, `MainActivity.kt`)**：
   - 顶部折叠「连接设置」卡片、三模式分段按钮（`实时相机 / 图片处理 / 视频处理`）、主预览舞台（`SurfaceViewRenderer` + `ivJobResult` + 空状态提示）、`>= 44dp` 触控按钮；非实时模式不申请相机权限。
4. **iOS (`apps/ios/VisageWeave/ContentView.swift`)**：
   - `NavigationStack` 顶部工具栏「连接设置」开关、原生分段 `Picker` 三模式、主预览舞台、`PhotosPicker` 选源图与目标文件、`ShareLink` 保存/分享结果；后台或切出实时模式时自动停止 `AVCaptureSession`。

---

## 4. 构建、自动化测试与实测状态

| 端 / 检查项 | 命令与结果 | 真实模型 / 真机状态 |
|---|---|---|
| **Python 测试** | `.\.venv\Scripts\python.exe -m pytest -v` → **8 passed (6.97s)** | 已用 `./models/` 验证真实 `det_10g.onnx` / `w600k_r50.onnx` / `inswapper_128.onnx` 加载与前向推理（回退 `CPUExecutionProvider`） |
| **Web 构建与浏览器** | `cd apps/web && npm run build` → **通过 (637 ms)** | 改造前已通过 Chrome `1280×800` & `390×844` 实测；改造后 Chrome 远程调试授权超时未完成复拍（可用 `npm run preview` 后在浏览器打开 `http://127.0.0.1:4173/` 复核） |
| **Desktop** | `import apps.desktop.main` → **OK**；离线图片测试通过 | 本机无实体摄像头（`enumerate_cameras() == []`） |
| **Android** | `gradle assembleDebug` → **BUILD SUCCESSFUL (25s)**；`adb -s 83fc400c install -r` → **Success (`pid 24169`)** | 已安装并启动至真机 `83fc400c`；待真机点按授权并连局域网服务端 |
| **iOS** | SwiftUI 工作台代码已更新 | **未验证**（需在 macOS + Xcode + 真机 iPhone 编译运行） |
