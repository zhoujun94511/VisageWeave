#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PY_EXE="$REPO_ROOT/.venv/bin/python"
else
  PY_EXE="${PYTHON:-python3}"
fi

# On Linux, prepend pip-installed NVIDIA CUDA/cuDNN .so directories to LD_LIBRARY_PATH
if [[ "$(uname -s)" == "Linux" ]]; then
  NVIDIA_LIBS="$("$PY_EXE" -c 'import pathlib, sysconfig
dirs = []
for key in ("platlib", "purelib"):
    p = sysconfig.get_paths().get(key)
    if p:
        for d in (pathlib.Path(p) / "nvidia").glob("*/lib"):
            if d.is_dir() and str(d) not in dirs:
                dirs.append(str(d))
print(":".join(dirs))' 2>/dev/null || true)"
  if [[ -n "$NVIDIA_LIBS" ]]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi

exec "$PY_EXE" -m services.api "$@"
