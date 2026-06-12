"""OpenAI provider."""

from __future__ import annotations

import openai

from cognitive_atmosphere.src.models.providers import BaseProvider, CompletionResult
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger
from cognitive_atmosphere.src.utils.metrics import REQUEST_COUNT, TOKEN_USAGE
from cognitive_atmosphere.src.utils.retry import retryable

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an expert reasoning engine. "
    "Respond with clear, structured, evidence-based analysis."
)


class OpenAIProvider(BaseProvider):
    def __init__(self) -> None:
        cfg = get_settings()
        self._client = openai.AsyncOpenAI(
            api_key=cfg.openai_api_key,
            timeout=cfg.timeout,
        )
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
        response = await self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens or self._max_tokens,
            temperature=temperature or self._temperature,
            messages=[
                {"role": "system", "content": system or SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content or ""
        usage = response.usage
        input_tok = usage.prompt_tokens if usage else 0
        output_tok = usage.completion_tokens if usage else 0

        TOKEN_USAGE.labels(provider="openai", direction="input").inc(input_tok)
        TOKEN_USAGE.labels(provider="openai", direction="output").inc(output_tok)
        REQUEST_COUNT.labels(provider="openai", status="success").inc()

        return CompletionResult(
            content=content,
            input_tokens=input_tok,
            output_tokens=output_tok,
            model=self._model,
            provider="openai",
        )

    async def health_check(self) -> bool:
        try:
            result = await self.complete("Say OK", max_tokens=5)
            return bool(result.content)
        except Exception:
            return False
