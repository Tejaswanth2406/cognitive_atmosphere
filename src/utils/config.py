"""Configuration management — env vars take precedence over settings.yaml."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class FrontogenesisSettings(BaseSettings):
    gradient_threshold: float = 0.35
    max_fronts: int = 8
    min_front_energy: float = 0.15
    cyclogenesis_depth: int = 3
    convergence_threshold: float = 0.9

    model_config = SettingsConfigDict(env_prefix="CA_FRONT_")


class MonitoringSettings(BaseSettings):
    enable_metrics: bool = True
    metrics_port: int = 9090
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    model_config = SettingsConfigDict(env_prefix="CA_MON_")


class RetrySettings(BaseSettings):
    max_attempts: int = 3
    min_wait: float = 1.0
    max_wait: float = 30.0
    exponential_base: float = 2.0

    model_config = SettingsConfigDict(env_prefix="CA_RETRY_")


class APISettings(BaseSettings):
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    enable_docs: bool = True
    cors_origins: list[str] = ["*"]

    model_config = SettingsConfigDict(env_prefix="CA_API_")


class Settings(BaseSettings):
    """Root settings — env vars override file values."""

    provider: Literal["anthropic", "openai", "ollama"] = "anthropic"
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    temperature: float = 0.7
    timeout: int = 60

    # API keys (from env only — never in config files)
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    ollama_base_url: str = "http://localhost:11434"

    frontogenesis: FrontogenesisSettings = Field(default_factory=FrontogenesisSettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    api: APISettings = Field(default_factory=APISettings)

    model_config = SettingsConfigDict(
        env_prefix="CA_",
        populate_by_name=True,
        extra="ignore",
    )

    @model_validator(mode="before")
    @classmethod
    def load_yaml(cls, data: Any) -> Any:
        """Merge settings.yaml under env overrides."""
        yaml_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
        if yaml_path.exists():
            with yaml_path.open() as f:
                file_data: dict[str, Any] = yaml.safe_load(f) or {}
            # env > yaml: only set yaml values when env doesn't already provide them
            if isinstance(data, dict):
                merged = {**file_data, **data}
            else:
                merged = file_data
            return merged
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
