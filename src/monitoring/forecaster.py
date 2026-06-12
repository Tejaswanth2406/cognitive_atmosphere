"""
HallucinationForecaster

Estimates hallucination risk *before* the final answer is generated,
based on the current atmosphere state. Analogous to storm instability
forecasting in meteorology.

Signals monitored:
  - Low-confidence fronts with high energy       → overdeveloped low-pressure system
  - High contradiction count                     → internally incoherent storm
  - Poorly grounded fronts (few evidence points) → storm over wrong terrain
  - Cyclogenesis depth without convergence        → unstable rotating system
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cognitive_atmosphere.src.core.atmosphere import (
    ConceptualAtmosphere,
    FrontStatus,
    HallucinationRisk,
)
from cognitive_atmosphere.src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ForecastResult:
    risk: HallucinationRisk
    score: float                  # [0, 1] raw risk score
    signals: list[str]            # human-readable warning signals
    recommendation: str           # what the pipeline should do

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk": self.risk.value,
            "score": round(self.score, 3),
            "signals": self.signals,
            "recommendation": self.recommendation,
        }


class HallucinationForecaster:
    """
    Analyses a ConceptualAtmosphere mid-run and emits a hallucination forecast.

    Call `forecast()` after front formation and initial LLM pass but before
    synthesis, so the pipeline can decide whether to:
      - Proceed   (LOW risk)
      - Run extra cyclogenesis passes (MEDIUM risk)
      - Reject / flag the response  (HIGH risk)
    """

    def forecast(self, atmosphere: ConceptualAtmosphere) -> ForecastResult:
        score = 0.0
        signals: list[str] = []

        fronts = atmosphere.fronts

        # Signal 1: high-energy fronts with low confidence
        for f in fronts:
            if f.energy > 0.4 and f.confidence < 0.4:
                score += 0.20
                signals.append(
                    f"Front '{f.label}' has high energy ({f.energy:.2f}) "
                    f"but low confidence ({f.confidence:.2f}) — overdeveloped without grounding"
                )

        # Signal 2: contradiction overload
        total_contradictions = sum(f.contradictions for f in fronts)
        if total_contradictions > 5:
            score += min(0.25, total_contradictions * 0.04)
            signals.append(
                f"{total_contradictions} total contradictions across fronts — "
                "high internal incoherence"
            )

        # Signal 3: cyclogenesis without convergence
        deep_non_converged = [
            f for f in fronts
            if f.cycle_depth >= 2 and f.confidence < 0.6
            and f.status == FrontStatus.CYCLOGENESIS
        ]
        if deep_non_converged:
            score += 0.20 * len(deep_non_converged)
            signals.append(
                f"{len(deep_non_converged)} front(s) completed deep cyclogenesis "
                "without converging — unstable reasoning loop"
            )

        # Signal 4: no precipitation despite high energy
        total_energy = sum(f.energy for f in fronts)
        precipitated = sum(1 for f in fronts if f.status == FrontStatus.PRECIPITATED)
        if total_energy > 1.0 and precipitated == 0:
            score += 0.15
            signals.append(
                f"Total front energy {total_energy:.2f} but zero fronts precipitated — "
                "storm activity without rainfall"
            )

        # Signal 5: very low overall coherence
        if atmosphere.coherence < 0.25 and len(fronts) > 0:
            score += 0.15
            signals.append(
                f"Overall coherence {atmosphere.coherence:.2f} is critically low"
            )

        score = min(1.0, score)

        if score < 0.2:
            risk = HallucinationRisk.LOW
            recommendation = "proceed"
        elif score < 0.5:
            risk = HallucinationRisk.MEDIUM
            recommendation = "run_additional_cyclogenesis"
        else:
            risk = HallucinationRisk.HIGH
            recommendation = "flag_for_review"

        result = ForecastResult(
            risk=risk,
            score=score,
            signals=signals,
            recommendation=recommendation,
        )

        logger.info(
            "hallucination_forecast",
            run_id=atmosphere.run_id,
            risk=risk.value,
            score=round(score, 3),
            signal_count=len(signals),
            recommendation=recommendation,
        )

        return result
