"""Tests for StormTracker."""

from __future__ import annotations

import pytest

from cognitive_atmosphere.src.core.atmosphere import (
    AtmosphereSnapshot,
    ConceptualAtmosphere,
    HallucinationRisk,
)
from cognitive_atmosphere.src.core.storm_tracker import StormTracker


def _make_snapshot(run_id: str = "r1", query: str = "q") -> AtmosphereSnapshot:
    atm = ConceptualAtmosphere(run_id, query, "anthropic", "model")
    return atm.snapshot("output", 100, 500.0)


class TestStormTracker:
    @pytest.fixture
    def tracker(self) -> StormTracker:
        return StormTracker()

    @pytest.mark.asyncio
    async def test_record_and_retrieve(self, tracker: StormTracker) -> None:
        snap = _make_snapshot("abc123")
        await tracker.record(snap)
        result = await tracker.get("abc123")
        assert result is not None
        assert result.run_id == "abc123"

    @pytest.mark.asyncio
    async def test_missing_returns_none(self, tracker: StormTracker) -> None:
        result = await tracker.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_list_recent(self, tracker: StormTracker) -> None:
        for i in range(5):
            await tracker.record(_make_snapshot(f"run-{i}", f"query {i}"))
        runs = await tracker.list_recent(limit=3)
        assert len(runs) <= 3
        assert all("run_id" in r for r in runs)

    @pytest.mark.asyncio
    async def test_summary_stats_empty(self, tracker: StormTracker) -> None:
        stats = await tracker.summary_stats()
        assert stats["total_runs"] == 0

    @pytest.mark.asyncio
    async def test_summary_stats_populated(self, tracker: StormTracker) -> None:
        for i in range(3):
            await tracker.record(_make_snapshot(f"r{i}"))
        stats = await tracker.summary_stats()
        assert stats["total_runs"] == 3
        assert "avg_coherence" in stats
