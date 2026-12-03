"""macOS .app Dock presence helper (mirrors WebAppForIOS/backend_function/macos_ui.py).

Ensures a PyInstaller-bundled macOS .app registers with NSApplicationActivationPolicyRegular
so its icon stays cleanly in the Dock and supports standard Dock re-activation & Cmd+Q quit.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

# AppKit.NSApplicationActivationPolicyRegular
_DOCK_ACTIVATION_POLICY_REGULAR = 0


def activate_dock_presence() -> None:
    if sys.platform != "darwin":
        return
    try:
        appkit: Any = importlib.import_module("AppKit")
    except ImportError:
        return
    ns_app = appkit.NSApplication.sharedApplication()
    ns_app.setActivationPolicy_(_DOCK_ACTIVATION_POLICY_REGULAR)
    ns_app.activateIgnoringOtherApps_(True)
