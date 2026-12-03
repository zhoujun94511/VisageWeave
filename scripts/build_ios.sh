#!/usr/bin/env bash
set -euo pipefail

# Build VisageWeave iOS app on macOS using XcodeGen + xcodebuild.
# Usage:
#   ./scripts/build_ios.sh                # Debug build for iOS Simulator (unsigned)
#   ./scripts/build_ios.sh --device       # Release archive for iOS device (requires Xcode signing)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IOS_DIR="${REPO_ROOT}/apps/ios"
OUT_DIR="${REPO_ROOT}/dist/ios"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[VisageWeave iOS] Error: iOS builds require macOS + Xcode." >&2
  exit 1
fi

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "[VisageWeave iOS] Error: xcodegen not found. Install via: brew install xcodegen" >&2
  exit 1
fi

if ! command -v xcodebuild >/dev/null 2>&1; then
  echo "[VisageWeave iOS] Error: xcodebuild not found. Install Xcode Command Line Tools." >&2
  exit 1
fi

MODE="simulator"
if [[ "${1:-}" == "--device" ]]; then
  MODE="device"
fi

mkdir -p "${OUT_DIR}"
cd "${IOS_DIR}"

echo "[VisageWeave iOS] Generating Xcode project via xcodegen..."
xcodegen generate --spec project.yml

if [[ "${MODE}" == "device" ]]; then
  ARCHIVE_PATH="${OUT_DIR}/VisageWeave.xcarchive"
  echo "[VisageWeave iOS] Archiving Release build for generic/platform=iOS -> ${ARCHIVE_PATH}"
  xcodebuild \
    -project VisageWeave.xcodeproj \
    -scheme VisageWeave \
    -configuration Release \
    -destination "generic/platform=iOS" \
    -archivePath "${ARCHIVE_PATH}" \
    archive
  echo "[VisageWeave iOS] Archive complete: ${ARCHIVE_PATH}"
else
  DERIVED_PATH="${OUT_DIR}/derived"
  echo "[VisageWeave iOS] Building Debug for iOS Simulator (unsigned)..."
  xcodebuild \
    -project VisageWeave.xcodeproj \
    -scheme VisageWeave \
    -configuration Debug \
    -sdk iphonesimulator \
    -derivedDataPath "${DERIVED_PATH}" \
    CODE_SIGNING_ALLOWED=NO \
    build
  echo "[VisageWeave iOS] Build complete under: ${DERIVED_PATH}/Build/Products/Debug-iphonesimulator"
fi
