"""
Tests for the cognitive atmosphere core components.
Run with: pytest tests/ -v
"""

from __future__ import annotations

import pytest

from cognitive_atmosphere.src.core.atmosphere import (
    ConceptualAtmosphere,
    FrontStatus,
    HallucinationRisk,
)
from cognitive_atmosphere.src.core.frontogenesis import FrontogenesisEngine


# ── ConceptualAtmosphere ─────────────────────────────────────────────────────

class TestConceptualAtmosphere:
    def _make(self) -> ConceptualAtmosphere:
        return ConceptualAtmosphere("run-1", "test query", "anthropic", "test-model")

    def test_seed_regions(self) -> None:
        atm = self._make()
        atm.seed_regions([("causality", 0.8), ("uncertainty", 0.3)])
        assert "causality" in atm.regions
        assert atm.regions["causality"].activation == pytest.approx(0.8)

    def test_activate_clamps(self) -> None:
        atm = self._make()
        atm.seed_regions([("causality", 0.9)])
        atm.activate("causality", 0.5)   # would exceed 1.0
        assert atm.regions["causality"].activation == pytest.approx(1.0)
        atm.activate("causality", -2.0)  # would go below 0
        assert atm.regions["causality"].activation == pytest.approx(0.0)

    def test_register_and_update_front(self) -> None:
        atm = self._make()
        front = atm.register_front("a ↔ b", ["a", "b"], gradient=0.5, energy=0.4)
        assert front.status == FrontStatus.FORMING
        atm.update_front(front.id, confidence=0.9, status=FrontStatus.ACTIVE)
        assert front.confidence == pytest.approx(0.9)
        assert front.status == FrontStatus.ACTIVE

    def test_coherence_empty(self) -> None:
        atm = self._make()
        assert atm.coherence == pytest.approx(0.0)

    def test_coherence_with_fronts(self) -> None:
        atm = self._make()
        f1 = atm.register_front("a ↔ b", ["a"], gradient=0.4, energy=0.3)
        f2 = atm.register_front("c ↔ d", ["c"], gradient=0.5, energy=0.4)
        atm.update_front(f1.id, confidence=0.8)
        atm.update_front(f2.id, confidence=0.6)
        assert atm.coherence == pytest.approx(0.7, abs=0.01)

    def test_hallucination_risk_low(self) -> None:
        atm = self._make()
        f = atm.register_front("a ↔ b", ["a"], gradient=0.5, energy=0.4)
        atm.update_front(f.id, confidence=0.9, contradictions=0)
        assert atm.hallucination_risk == HallucinationRisk.LOW

    def test_snapshot(self) -> None:
        atm = self._make()
        snap = atm.snapshot("final answer", total_tokens=150, latency_ms=320.5)
        assert snap.run_id == "run-1"
        assert snap.final_output == "final answer"
        assert snap.total_tokens == 150
        d = snap.to_dict()
        assert "run_id" in d
        assert "fronts" in d


# ── FrontogenesisEngine ───────────────────────────────────────────────────────

class TestFrontogenesisEngine:
    def setup_method(self) -> None:
        self.engine = FrontogenesisEngine()

    def _atm(self, query: str = "test") -> ConceptualAtmosphere:
        return ConceptualAtmosphere("r1", query, "anthropic", "m")

    def test_seed_atmosphere_populates_regions(self) -> None:
        atm = self._atm("why do civilizations collapse due to causality")
        self.engine.seed_atmosphere(atm, atm.query)
        assert len(atm.regions) > 0

    def test_fronts_respect_max(self) -> None:
        atm = self._atm("complex query touching all domains")
        self.engine.seed_atmosphere(atm, atm.query)
        # Force high activations to ensure enough gradients
        for name in list(atm.regions.keys())[:4]:
            atm.regions[name].activation = 0.9
        for name in list(atm.regions.keys())[4:]:
            atm.regions[name].activation = 0.1
        fronts = self.engine.detect_and_form_fronts(atm)
        assert len(fronts) <= self.engine.max_fronts

    def test_update_front_confidence(self) -> None:
        atm = self._atm()
        self.engine.seed_atmosphere(atm, "causality and uncertainty")
        fronts = self.engine.detect_and_form_fronts(atm)
        if fronts:
            front = fronts[0]
            self.engine.update_front_confidence(
                atm, front,
                f"This analysis covers {front.regions[0]} in depth with strong evidence."
            )
            assert front.confidence >= 0.0

    def test_classify_tension(self) -> None:
        assert FrontogenesisEngine._classify_tension("causality", "agency") == "causal"
        assert FrontogenesisEngine._classify_tension("uncertainty", "contradiction") == "epistemic"
        assert FrontogenesisEngine._classify_tension("structure", "scale") == "structural"
