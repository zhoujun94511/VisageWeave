"""Server configuration loaded from environment variables."""

from __future__ import annotations

from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VISAGEWEAVE_", env_file=".env", extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8010
    auth_token: str = "dev-local-token-change-me"
    models_dir: str = "./models"
    execution_provider: str = "auto"
    macos_coreml_strategy: str = "compat"  # compat (Plan A) | static_coreml (Plan B)
    max_sessions: int = 4
    max_jobs: int = 2
    source_ttl_seconds: int = 1800
    max_upload_bytes: int = 10 * 1024 * 1024
    max_target_upload_bytes: int = 100 * 1024 * 1024
    stun_urls: str = ""
    turn_url: str = ""
    turn_username: str = ""
    turn_credential: str = ""
    allowed_origins: str = "*"
    media_gw_url: str = ""

    def build_ice_servers(self) -> list[dict[str, Any]]:
        servers: list[dict[str, Any]] = []
        if self.stun_urls.strip():
            urls = [u.strip() for u in self.stun_urls.split(",") if u.strip()]
            if urls:
                servers.append({"urls": urls})
        if self.turn_url.strip():
            entry: dict[str, Any] = {"urls": [self.turn_url.strip()]}
            if self.turn_username:
                entry["username"] = self.turn_username
            if self.turn_credential:
                entry["credential"] = self.turn_credential
            servers.append(entry)
        return servers
