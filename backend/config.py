"""Pydantic Settings for GoAssist FastAPI backend."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"

    llm_backend: str = "mock"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5-coder:7b"
    llm_api_key: str = "not-needed"
    llm_lora_adapter: str = ""
    llm_timeout: float = 60.0

    godot_bridge_mode: str = "mock"
    godot_bridge_host: str = "127.0.0.1"
    godot_bridge_port: int = 6543
    godot_bin: str = ""
    godot_project_dir: str = ""

    chroma_persist_dir: str = "rag/chroma_db"
    embedding_backend: str = "auto"
    ml_artifact_path: str = "ml/artifacts/intent_classifier.joblib"

    jwt_secret_key: str = "dev-goassist-secret-key-change-in-production-32bytes"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 120
    auth_db_path: str = "backend/data/goassist_auth.db"
    seed_demo_user: bool = True
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    telemetry_log_path: str = "monitoring/data/live_requests.jsonl"
    session_ttl_seconds: int = 3600
    rate_limit_requests_per_min: int = 60

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
