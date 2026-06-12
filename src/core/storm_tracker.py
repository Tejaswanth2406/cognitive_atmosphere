"""
StormTracker

In-memory run registry.  Records every AtmosphereSnapshot with a TTL,
provides retrieval and summary statistics.

Production: swap the in-memory store for Redis or a time-series DB.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any

from cognitive_atmosphere.src.core.atmosphere import AtmosphereSnapshot
from cognitive_atmosphere.src.utils.logging import get_logger

logger = get_logger(__name__)

_TTL_SECONDS = 3600          # keep snapshots for 1 hour
_MAX_ENTRIES = 1000          # hard cap on stored runs


class StormTracker:
    """Thread-safe (asyncio) snapshot registry."""

    def __init__(self) -> None:
        self._store: OrderedDict[str, tuple[AtmosphereSnapshot, datetime]] = (
            OrderedDict()
        )
        self._lock = asyncio.Lock()

    async def record(self, snapshot: AtmosphereSnapshot) -> None:
        async with self._lock:
            self._store[snapshot.run_id] = (snapshot, datetime.now(timezone.utc))
            # Evict oldest if over cap
            while len(self._store) > _MAX_ENTRIES:
                self._store.popitem(last=False)
        logger.info(
            "run_recorded",
            run_id=snapshot.run_id,
            coherence=round(snapshot.coherence, 3),
            fronts=len(snapshot.fronts),
            tokens=snapshot.total_tokens,
            latency_ms=round(snapshot.latency_ms, 1),
            hallucination_risk=snapshot.hallucination_risk.value,
        )

    async def get(self, run_id: str) -> AtmosphereSnapshot | None:
        async with self._lock:
            entry = self._store.get(run_id)
            if entry is None:
                return None
            snapshot, recorded_at = entry
            age = datetime.now(timezone.utc) - recorded_at
            if age > timedelta(seconds=_TTL_SECONDS):
                del self._store[run_id]
                return None
            return snapshot

    async def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        async with self._lock:
            results = []
            now = datetime.now(timezone.utc)
            for run_id, (snap, recorded_at) in reversed(self._store.items()):
                if (now - recorded_at).seconds > _TTL_SECONDS:
                    continue
                results.append(
                    {
                        "run_id": run_id,
                        "query": snap.query[:80],
                        "provider": snap.provider,
                        "coherence": round(snap.coherence, 3),
                        "fronts": len(snap.fronts),
                        "hallucination_risk": snap.hallucination_risk.value,
                        "latency_ms": round(snap.latency_ms, 1),
                        "created_at": snap.created_at.isoformat(),
                    }
                )
                if len(results) >= limit:
                    break
            return results

    async def summary_stats(self) -> dict[str, Any]:
        async with self._lock:
            snaps = [s for s, _ in self._store.values()]
            if not snaps:
                return {"total_runs": 0}
            coherences = [s.coherence for s in snaps]
            latencies = [s.latency_ms for s in snaps]
            return {
                "total_runs": len(snaps),
                "avg_coherence": round(sum(coherences) / len(coherences), 3),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
                "hallucination_risk_distribution": {
                    "low": sum(1 for s in snaps if s.hallucination_risk.value == "low"),
                    "medium": sum(
                        1 for s in snaps if s.hallucination_risk.value == "medium"
                    ),
                    "high": sum(
                        1 for s in snaps if s.hallucination_risk.value == "high"
                    ),
                },
            }


# Module-level singleton — shared across the FastAPI app
_tracker: StormTracker | None = None


def get_storm_tracker() -> StormTracker:
    global _tracker
    if _tracker is None:
        _tracker = StormTracker()
    return _tracker
