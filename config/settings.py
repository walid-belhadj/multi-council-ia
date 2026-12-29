from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Multi-AI Council"
    app_version: str = "0.1.0"
    app_environment: Literal["development", "production", "test"] = "development"
    app_debug: bool = False

    data_dir: Path = PROJECT_ROOT / "data"
    log_dir: Path = PROJECT_ROOT / "logs"
    database_url: str = f"sqlite+aiosqlite:///{PROJECT_ROOT / 'data' / 'council.db'}"

    enable_ollama: bool = True
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        min_length=1,
    )
    ollama_default_model: str = Field(
        default="qwen2.5:3b",
        min_length=1,
    )
    ollama_timeout_seconds: int = Field(default=180, ge=5, le=900)

    enable_gemini: bool = True
    enable_claude: bool = True
    enable_openai: bool = True
    enable_grok: bool = True
    enable_microsoft: bool = False

    max_parallel_models: int = Field(default=5, ge=1, le=10)
    request_timeout_seconds: int = Field(default=90, ge=5, le=300)

    max_debate_rounds: int = Field(default=3, ge=0, le=10)
    require_human_approval_for_memory: bool = True


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    return settings
