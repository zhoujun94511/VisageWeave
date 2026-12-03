"""Entrypoint for running the VisageWeave API & WebRTC server."""

from __future__ import annotations

import uvicorn

from .app import create_app
from .config import Settings

app = create_app()


def main() -> None:
    import socket

    cfg = Settings()
    if cfg.auth_token == "dev-local-token-change-me":
        print(
            "[SECURITY WARNING] Using default VISAGEWEAVE_AUTH_TOKEN ('dev-local-token-change-me'). "
            "Set a strong token in .env before exposing this server beyond localhost."
        )
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        lan_ip = s.getsockname()[0]
        s.close()
        print(f"VisageWeave Server LAN URL: http://{lan_ip}:{cfg.port}")
    except OSError:
        pass
    uvicorn.run(
        "services.api.__main__:app",
        host=cfg.host,
        port=cfg.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
