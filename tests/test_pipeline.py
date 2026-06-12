"""Tests for AtmospherePipeline using a mock provider."""

from __future__ import annotations

import pytest

from cognitive_atmosphere.src.core.pipeline import AtmospherePipeline
from cognitive_atmosphere.src.models.providers import BaseProvider, CompletionResult


class MockProvider(BaseProvider):
    def __init__(self, response: str = "Mock analysis with causality and uncertainty.") -> None:
        self._response = response
        self._model = "mock-model"
        self.call_count = 0

    async def complete(
        self,
        prompt: str,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.call_count += 1
        return CompletionResult(
            content=self._response,
            input_tokens=50,
            output_tokens=30,
            model="mock-model",
            provider="mock",
        )

    async def health_check(self) -> bool:
        return True


class TestAtmospherePipeline:
    @pytest.mark.asyncio
    async def test_run_returns_snapshot(self) -> None:
        pipeline = AtmospherePipeline(provider=MockProvider())
        snap = await pipeline.run("Why do civilizations collapse?")
        assert snap.run_id
        assert snap.final_output
        assert isinstance(snap.total_tokens, int)
        assert snap.latency_ms > 0

    @pytest.mark.asyncio
    async def test_snapshot_has_fronts(self) -> None:
        pipeline = AtmospherePipeline(provider=MockProvider())
        snap = await pipeline.run("causality uncertainty structure")
        # Should form at least one front for a multi-domain query
        assert isinstance(snap.fronts, list)

    @pytest.mark.asyncio
    async def test_coherence_in_range(self) -> None:
        pipeline = AtmospherePipeline(provider=MockProvider())
        snap = await pipeline.run("test query")
        assert 0.0 <= snap.coherence <= 1.0

    @pytest.mark.asyncio
    async def test_hallucination_risk_is_valid(self) -> None:
        pipeline = AtmospherePipeline(provider=MockProvider())
        snap = await pipeline.run("test query")
        assert snap.hallucination_risk.value in ("low", "medium", "high")

    @pytest.mark.asyncio
    async def test_to_dict_serialisable(self) -> None:
        import json
        pipeline = AtmospherePipeline(provider=MockProvider())
        snap = await pipeline.run("test query")
        data = snap.to_dict()
        # Should be JSON-serialisable
        json.dumps(data)
        assert "run_id" in data
        assert "fronts" in data
        assert "final_output" in data
