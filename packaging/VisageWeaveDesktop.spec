# -*- mode: python ; coding: utf-8 -*-
"""macOS .app BUNDLE spec for VisageWeave Desktop (PySide6 + WebRTC + ONNX).

Reference: WebAppForIOS/packaging/WebAppForIOS.spec & ae-mac-python-app-packaging skill.
Build from repo root via: ./scripts/build_desktop.sh
"""
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
ICON = os.path.join(SPECPATH, "AppIcon.icns")
APP_VERSION = "1.0.0"

datas = [
    (os.path.join(ROOT, "assets", "presets"), "assets/presets"),
    (os.path.join(ROOT, "assets", "icon"), "assets/icon"),
]

hidden = []
hidden += collect_submodules("aiortc")
hidden += collect_submodules("av")
hidden += collect_submodules("onnxruntime")
hidden += [
    "AppKit",
    "AVFoundation",
    "Foundation",
    "objc",
    "cv2",
    "PIL",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
]

a = Analysis(
    [os.path.join(ROOT, "apps", "desktop", "launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "PyQt5",
        "PyQt6",
        "PySide2",
        "torch",
        "torchvision",
        "torchaudio",
        "coremltools",
        "scipy",
        "matplotlib",
        "pandas",
        "IPython",
        "jupyter",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQuick",
        "PySide6.QtQml",
        "PySide6.Qt3DCore",
        "PySide6.QtCharts",
        "PySide6.QtPdf",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisageWeaveDesktop",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity="-",
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="VisageWeaveDesktop",
)
app = BUNDLE(
    coll,
    name="VisageWeaveDesktop.app",
    icon=ICON if os.path.isfile(ICON) else None,
    bundle_identifier="org.visageweave.desktop",
    codesign_identity="-",
    info_plist={
        "CFBundleName": "VisageWeave",
        "CFBundleDisplayName": "VisageWeave",
        "CFBundleIdentifier": "org.visageweave.desktop",
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleVersion": APP_VERSION,
        "CFBundlePackageType": "APPL",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "12.0",
        "LSUIElement": False,
        "NSPrincipalClass": "NSApplication",
        "NSCameraUsageDescription": "VisageWeave requires camera access for real-time authorized portrait swapping.",
        "NSMicrophoneUsageDescription": "VisageWeave may request microphone permission for optional live recording.",
        "NSLocalNetworkUsageDescription": "VisageWeave connects to your local LAN server for real-time and offline portrait processing.",
    },
)
