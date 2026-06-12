"""Tests for monitoring — dashboard and hallucination forecaster."""

from __future__ import annotations

import pytest

from cognitive_atmosphere.src.core.atmosphere import (
    ConceptualAtmosphere,
    FrontStatus,
    HallucinationRisk,
)
from cognitive_atmosphere.src.monitoring.dashboard import CognitiveMeteorologyDashboard
from cognitive_atmosphere.src.monitoring.forecaster import HallucinationForecaster


def _atm(run_id: str = "r1") -> ConceptualAtmosphere:
    atm = ConceptualAtmosphere(run_id, "test query", "anthropic", "model")
    atm.seed_regions([("causality", 0.8), ("uncertainty", 0.3), ("structure", 0.5)])
    return atm


class TestHallucinationForecaster:
    def setup_method(self) -> None:
        self.forecaster = HallucinationForecaster()

    def test_low_risk_clean_atmosphere(self) -> None:
        atm = _atm()
        f = atm.register_front("causality ↔ uncertainty", ["causality"], 0.5, 0.4)
        atm.update_front(f.id, confidence=0.9, contradictions=0, status=FrontStatus.PRECIPITATED)
        result = self.forecaster.forecast(atm)
        assert result.risk == HallucinationRisk.LOW
        assert result.score < 0.2
        assert result.recommendation == "proceed"

    def test_medium_risk_high_contradictions(self) -> None:
        atm = _atm()
        f = atm.register_front("a ↔ b", ["a"], 0.5, 0.5)
        atm.update_front(f.id, confidence=0.5, contradictions=8)
        result = self.forecaster.forecast(atm)
        assert result.risk in (HallucinationRisk.MEDIUM, HallucinationRisk.HIGH)
        assert any("contradiction" in s for s in result.signals)

    def test_high_risk_overdeveloped_front(self) -> None:
        atm = _atm()
        f = atm.register_front("a ↔ b", ["a"], 0.8, 0.9)
        atm.update_front(f.id, confidence=0.1, contradictions=10, status=FrontStatus.CYCLOGENESIS)
        result = self.forecaster.forecast(atm)
        assert result.risk == HallucinationRisk.HIGH
        assert result.recommendation == "flag_for_review"

    def test_signals_populated(self) -> None:
        atm = _atm()
        f = atm.register_front("a ↔ b", ["a"], 0.7, 0.8)
        atm.update_front(f.id, confidence=0.1, contradictions=12)
        result = self.forecaster.forecast(atm)
        assert len(result.signals) > 0

    def test_to_dict(self) -> None:
        atm = _atm()
        result = self.forecaster.forecast(atm)
        d = result.to_dict()
        assert "risk" in d
        assert "score" in d
        assert "signals" in d
        assert "recommendation" in d


class TestCognitiveMeteorologyDashboard:
    def setup_method(self) -> None:
        self.dashboard = CognitiveMeteorologyDashboard()

    def _snapshot(self) -> object:
        atm = _atm()
        f = atm.register_front("causality ↔ uncertainty", ["causality"], 0.5, 0.4)
        atm.update_front(f.id, confidence=0.8, contradictions=1, status=FrontStatus.PRECIPITATED)
        return atm.snapshot("final answer", 200, 450.0)

    def test_report_keys(self) -> None:
        snap = self._snapshot()
        report = self.dashboard.report(snap)  # type: ignore[arg-type]
        for key in ("run_id", "coherence", "hallucination_risk", "front_count",
                    "avg_gradient", "top_regions"):
            assert key in report

    def test_report_coherence_range(self) -> None:
        snap = self._snapshot()
        report = self.dashboard.report(snap)  # type: ignore[arg-type]
        assert 0.0 <= report["coherence"] <= 1.0

    def test_render_does_not_raise(self, capsys: pytest.CaptureFixture[str]) -> None:
        snap = self._snapshot()
        # render() prints to console — just ensure no exception
        self.dashboard.render(snap)  # type: ignore[arg-type]
