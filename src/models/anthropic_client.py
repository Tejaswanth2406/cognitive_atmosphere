"""Anthropic Claude provider."""

from __future__ import annotations

import anthropic

from cognitive_atmosphere.src.models.providers import BaseProvider, CompletionResult
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger
from cognitive_atmosphere.src.utils.metrics import REQUEST_COUNT, TOKEN_USAGE
from cognitive_atmosphere.src.utils.retry import retryable

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an expert reasoning engine. "
    "Respond with clear, structured, evidence-based analysis. "
    "When multiple explanations exist, distinguish them explicitly. "
    "Be concise but complete."
)


class AnthropicProvider(BaseProvider):
    def __init__(self) -> None:
        cfg = get_settings()
        self._client = anthropic.AsyncAnthropic(
            api_key=cfg.anthropic_api_key,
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
        response = await self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens or self._max_tokens,
            temperature=temperature or self._temperature,
            system=system or SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )

        content = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
        input_tok = response.usage.input_tokens
        output_tok = response.usage.output_tokens

        TOKEN_USAGE.labels(provider="anthropic", direction="input").inc(input_tok)
        TOKEN_USAGE.labels(provider="anthropic", direction="output").inc(output_tok)
        REQUEST_COUNT.labels(provider="anthropic", status="success").inc()

        logger.debug(
            "anthropic_completion",
            model=self._model,
            input_tokens=input_tok,
            output_tokens=output_tok,
        )

        return CompletionResult(
            content=content,
            input_tokens=input_tok,
            output_tokens=output_tok,
            model=self._model,
            provider="anthropic",
        )

    async def health_check(self) -> bool:
        try:
            result = await self.complete("Say OK", max_tokens=5)
            return bool(result.content)
        except Exception:
            return False
