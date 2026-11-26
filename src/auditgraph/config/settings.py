"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime settings for AuditGraph."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AuditGraph"
    app_env: str = "development"
    log_level: str = "INFO"

    database_url: str = "postgresql+psycopg://auditgraph:auditgraph_dev@localhost:5432/auditgraph"
    qdrant_url: str = "http://localhost:6333"
    sec_user_agent: str = "AuditGraphDev/0.1 (contact@example.com)"
    data_dir: Path = Path("./data")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
