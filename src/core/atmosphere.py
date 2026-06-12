"""
Core domain model: ConceptualAtmosphere

The atmosphere is the primary state object for a single reasoning run.
It holds the evolving conceptual field, registered fronts, and telemetry.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class FrontStatus(str, Enum):
    FORMING = "forming"
    ACTIVE = "active"
    CYCLOGENESIS = "cyclogenesis"
    DISSIPATING = "dissipating"
    PRECIPITATED = "precipitated"  # resolved into output


class HallucinationRisk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class ConceptualRegion:
    """A region of the conceptual atmosphere — an activated concept cluster."""

    name: str
    activation: float          # [0, 1]
    related: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningFront:
    """A sharpened conceptual boundary — the core unit of coherent reasoning."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    label: str = ""
    regions: list[str] = field(default_factory=list)    # concept names involved
    gradient: float = 0.0       # how sharp the boundary is [0, 1]
    energy: float = 0.0         # total activation energy
    confidence: float = 0.0     # internal coherence [0, 1]
    status: FrontStatus = FrontStatus.FORMING
    cycle_depth: int = 0        # how many cyclogenesis loops completed
    contradictions: int = 0
    supporting_evidence: list[str] = field(default_factory=list)
    formed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    resolved_at: datetime | None = None
    precipitation: str | None = None   # final language output from this front


@dataclass
class AtmosphereSnapshot:
    """Point-in-time snapshot of the cognitive atmosphere — for logging & replay."""

    run_id: str
    query: str
    provider: str
    model: str
    regions: list[ConceptualRegion]
    fronts: list[ReasoningFront]
    coherence: float
    hallucination_risk: HallucinationRisk
    total_tokens: int
    latency_ms: float
    final_output: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "query": self.query,
            "provider": self.provider,
            "model": self.model,
            "coherence": self.coherence,
            "hallucination_risk": self.hallucination_risk.value,
            "total_tokens": self.total_tokens,
            "latency_ms": self.latency_ms,
            "fronts": [
                {
                    "id": f.id,
                    "label": f.label,
                    "gradient": round(f.gradient, 3),
                    "energy": round(f.energy, 3),
                    "confidence": round(f.confidence, 3),
                    "status": f.status.value,
                    "cycle_depth": f.cycle_depth,
                    "contradictions": f.contradictions,
                    "regions": f.regions,
                }
                for f in self.fronts
            ],
            "regions": [
                {"name": r.name, "activation": round(r.activation, 3)}
                for r in self.regions
            ],
            "final_output": self.final_output,
            "created_at": self.created_at.isoformat(),
        }


class ConceptualAtmosphere:
    """
    Mutable cognitive field for a single reasoning run.

    Lifecycle:
        atmosphere = ConceptualAtmosphere(run_id, query, provider, model)
        atmosphere.seed_regions(concepts)
        front = atmosphere.register_front(...)
        atmosphere.update_front(front.id, ...)
        snapshot = atmosphere.snapshot(output, tokens, latency_ms)
    """

    def __init__(self, run_id: str, query: str, provider: str, model: str) -> None:
        self.run_id = run_id
        self.query = query
        self.provider = provider
        self.model = model
        self.regions: dict[str, ConceptualRegion] = {}
        self.fronts: list[ReasoningFront] = []
        self._created_at = datetime.now(timezone.utc)

    # ── Region management ────────────────────────────────────────────────────

    def seed_regions(self, concepts: list[tuple[str, float]]) -> None:
        """Initialise conceptual regions from (name, activation) pairs."""
        for name, activation in concepts:
            self.regions[name] = ConceptualRegion(name=name, activation=activation)

    def activate(self, name: str, delta: float) -> None:
        """Strengthen or weaken a region's activation."""
        if name in self.regions:
            r = self.regions[name]
            r.activation = max(0.0, min(1.0, r.activation + delta))
        else:
            self.regions[name] = ConceptualRegion(name=name, activation=max(0.0, delta))

    # ── Front management ─────────────────────────────────────────────────────

    def register_front(
        self,
        label: str,
        regions: list[str],
        gradient: float,
        energy: float,
    ) -> ReasoningFront:
        front = ReasoningFront(
            label=label,
            regions=regions,
            gradient=gradient,
            energy=energy,
            status=FrontStatus.FORMING,
        )
        self.fronts.append(front)
        return front

    def update_front(self, front_id: str, **kwargs: Any) -> None:
        for front in self.fronts:
            if front.id == front_id:
                for k, v in kwargs.items():
                    setattr(front, k, v)
                return

    def active_fronts(self) -> list[ReasoningFront]:
        return [f for f in self.fronts if f.status not in (FrontStatus.DISSIPATING,)]

    # ── Diagnostics ──────────────────────────────────────────────────────────

    @property
    def coherence(self) -> float:
        """Mean confidence across active fronts (0 if none)."""
        active = self.active_fronts()
        if not active:
            return 0.0
        return sum(f.confidence for f in active) / len(active)

    @property
    def hallucination_risk(self) -> HallucinationRisk:
        """Estimate hallucination risk from contradiction load and low confidence."""
        total_contradictions = sum(f.contradictions for f in self.fronts)
        low_confidence_fronts = sum(1 for f in self.fronts if f.confidence < 0.4)
        score = (total_contradictions * 0.15) + (low_confidence_fronts * 0.2)
        if score < 0.2:
            return HallucinationRisk.LOW
        if score < 0.5:
            return HallucinationRisk.MEDIUM
        return HallucinationRisk.HIGH

    def snapshot(
        self,
        final_output: str,
        total_tokens: int,
        latency_ms: float,
    ) -> AtmosphereSnapshot:
        return AtmosphereSnapshot(
            run_id=self.run_id,
            query=self.query,
            provider=self.provider,
            model=self.model,
            regions=list(self.regions.values()),
            fronts=list(self.fronts),
            coherence=self.coherence,
            hallucination_risk=self.hallucination_risk,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            final_output=final_output,
        )
