#!/usr/bin/env bash
set -euo pipefail

ONEFILE=false
INSTALL_PYINSTALLER=false
for arg in "$@"; do
  case "$arg" in
    --onefile) ONEFILE=true ;;
    --install-pyinstaller) INSTALL_PYINSTALLER=true ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY_EXE="$REPO_ROOT/.venv/bin/python"
else
  PY_EXE="${PYTHON:-python3}"
fi

if ! "$PY_EXE" -c "import PyInstaller" 2>/dev/null; then
  if [[ "$INSTALL_PYINSTALLER" == "true" ]]; then
    echo "[VisageWeave Desktop] Installing pyinstaller..."
    "$PY_EXE" -m pip install pyinstaller
  else
    echo "PyInstaller is not installed. Re-run with --install-pyinstaller or run: $PY_EXE -m pip install pyinstaller" >&2
    exit 1
  fi
fi

DIST_DIR="$REPO_ROOT/dist/desktop"
WORK_DIR="$REPO_ROOT/build/desktop_pyinstaller"
OS_NAME="$(uname -s)"

if [[ "$OS_NAME" == "Darwin" && "$ONEFILE" == "false" ]]; then
  # macOS native .app BUNDLE pipeline (mirrors WebAppForIOS/packaging/build_mac.sh)
  LOGO="$REPO_ROOT/assets/icon/app_icon.png"
  ICONSET="$REPO_ROOT/packaging/AppIcon.iconset"
  ICNS="$REPO_ROOT/packaging/AppIcon.icns"
  rm -rf "$ICONSET" "$ICNS"
  mkdir -p "$ICONSET"
  for size in 16 32 128 256 512; do
    sips -z "$size" "$size" "$LOGO" --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
    double=$((size * 2))
    sips -z "$double" "$double" "$LOGO" --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$ICNS"
  echo "[VisageWeave Desktop] Generated Retina icon: $ICNS"

  echo "[VisageWeave Desktop] Building macOS .app via packaging/VisageWeaveDesktop.spec ..."
  "$PY_EXE" -m PyInstaller \
    --noconfirm \
    --clean \
    --distpath "$DIST_DIR" \
    --workpath "$WORK_DIR" \
    "$REPO_ROOT/packaging/VisageWeaveDesktop.spec"

  APP_PATH="$DIST_DIR/VisageWeaveDesktop.app"
  codesign --force --deep --sign - "$APP_PATH"
  echo "[VisageWeave Desktop] Done (ad-hoc signed): $APP_PATH"
  exit 0
fi

ENTRY="$REPO_ROOT/apps/desktop/launcher.py"
ARGS=(
  -m PyInstaller
  --noconfirm
  --clean
  --windowed
  --name VisageWeaveDesktop
  --distpath "$DIST_DIR"
  --workpath "$WORK_DIR"
  --specpath "$WORK_DIR"
  --paths "$REPO_ROOT"
  --add-data "$REPO_ROOT/assets/presets:assets/presets"
  --add-data "$REPO_ROOT/assets/icon:assets/icon"
  --collect-submodules aiortc
  --collect-submodules av
  --collect-submodules onnxruntime
)

if [[ "$ONEFILE" == "true" ]]; then
  ARGS+=(--onefile)
else
  ARGS+=(--onedir)
fi

ARGS+=("$ENTRY")

echo "[VisageWeave Desktop] Packaging ($OS_NAME) $ENTRY -> $DIST_DIR ..."
"$PY_EXE" "${ARGS[@]}"
echo "[VisageWeave Desktop] Done. Output directory: $DIST_DIR"
