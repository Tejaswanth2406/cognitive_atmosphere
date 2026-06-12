"""Ollama local provider (httpx-based)."""

from __future__ import annotations

import httpx

from cognitive_atmosphere.src.models.providers import BaseProvider, CompletionResult
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger
from cognitive_atmosphere.src.utils.retry import retryable

logger = get_logger(__name__)


class OllamaProvider(BaseProvider):
    def __init__(self) -> None:
        cfg = get_settings()
        self._base_url = cfg.ollama_base_url
        self._model = cfg.model
        self._max_tokens = cfg.max_tokens
        self._temperature = cfg.temperature

    @retryable
    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        async with httpx.AsyncClient(timeout=120) as client:
            payload = {
                "model": self._model,
                "prompt": prompt,
                "system": system or "",
                "options": {
                    "num_predict": max_tokens or self._max_tokens,
                    "temperature": temperature or self._temperature,
                },
                "stream": False,
            }
            response = await client.post(f"{self._base_url}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()

        content: str = data.get("response", "")
        return CompletionResult(
            content=content,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            model=self._model,
            provider="ollama",
        )

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self._base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False
