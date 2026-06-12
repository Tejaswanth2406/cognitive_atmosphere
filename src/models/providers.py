"""
Provider abstraction layer.

All LLM providers implement BaseProvider.  The factory function
`get_provider()` returns the correct instance based on settings.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class CompletionResult:
    content: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str


class BaseProvider(ABC):
    """Common interface for all LLM backends."""

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult: ...

    @abstractmethod
    async def health_check(self) -> bool: ...


def get_provider() -> BaseProvider:
    from cognitive_atmosphere.src.utils.config import get_settings
    cfg = get_settings()
    if cfg.provider == "anthropic":
        from cognitive_atmosphere.src.models.anthropic_client import AnthropicProvider
        return AnthropicProvider()
    if cfg.provider == "openai":
        from cognitive_atmosphere.src.models.openai_client import OpenAIProvider
        return OpenAIProvider()
    if cfg.provider == "ollama":
        from cognitive_atmosphere.src.models.ollama_client import OllamaProvider
        return OllamaProvider()
    raise ValueError(f"Unknown provider: {cfg.provider}")
