"""PyInstaller-safe entrypoint for VisageWeave Desktop (avoids relative-import ImportError)."""

from __future__ import annotations

from apps.desktop.macos_ui import activate_dock_presence
from apps.desktop.main import main

if __name__ == "__main__":
    activate_dock_presence()
    raise SystemExit(main())
