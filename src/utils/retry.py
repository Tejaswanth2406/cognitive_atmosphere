"""Async retry decorator wrapping tenacity with config-driven settings."""

from __future__ import annotations

import functools
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger

logger = get_logger(__name__)
F = TypeVar("F", bound=Callable[..., Coroutine[Any, Any, Any]])

# Exceptions that warrant a retry
_RETRYABLE = (
    TimeoutError,
    ConnectionError,
    OSError,
)


def retryable(func: F) -> F:
    """Decorator: wrap an async function with config-driven exponential backoff."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        cfg = get_settings().retry
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(cfg.max_attempts),
            wait=wait_exponential(
                multiplier=cfg.exponential_base,
                min=cfg.min_wait,
                max=cfg.max_wait,
            ),
            retry=retry_if_exception_type(_RETRYABLE),
            reraise=True,
        ):
            with attempt:
                try:
                    return await func(*args, **kwargs)
                except _RETRYABLE as exc:
                    logger.warning(
                        "retryable_error",
                        attempt=attempt.retry_state.attempt_number,
                        error=str(exc),
                    )
                    raise

    return wrapper  # type: ignore[return-value]
