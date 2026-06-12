"""
FrontogenesisEngine

Analyses the conceptual atmosphere to detect gradient formation and
instantiate reasoning fronts — the core novel component of this architecture.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from cognitive_atmosphere.src.core.atmosphere import (
    ConceptualAtmosphere,
    FrontStatus,
    ReasoningFront,
)
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger
from cognitive_atmosphere.src.utils.metrics import (
    ACTIVE_FRONTS,
    FRONT_ENERGY,
    FRONTS_FORMED,
    GRADIENT_MAGNITUDE,
)

logger = get_logger(__name__)


# Conceptual domain clusters — used for seeding atmosphere regions.
# In a production system these would come from an embedding model.
DOMAIN_CLUSTERS: dict[str, list[str]] = {
    "causality": ["cause", "effect", "mechanism", "trigger", "consequence"],
    "temporality": ["time", "sequence", "history", "duration", "change"],
    "agency": ["actor", "intent", "decision", "action", "responsibility"],
    "structure": ["organization", "hierarchy", "system", "pattern", "order"],
    "uncertainty": ["doubt", "probability", "risk", "unknown", "estimate"],
    "contradiction": ["conflict", "paradox", "opposition", "tension", "debate"],
    "scale": ["local", "global", "micro", "macro", "level"],
    "identity": ["self", "category", "boundary", "definition", "nature"],
}


@dataclass
class GradientMap:
    """Detected conceptual gradients before front formation."""

    domain_pair: tuple[str, str]
    magnitude: float          # difference in activation energy
    tension_type: str         # e.g. "causal", "temporal", "structural"


class FrontogenesisEngine:
    """
    Detects conceptual gradients in the atmosphere and forms reasoning fronts.

    Algorithm:
        1. Seed atmosphere regions from query analysis
        2. Compute pairwise activation gradients across domain clusters
        3. For each gradient above threshold → form a ReasoningFront
        4. Prune weak fronts (below min_energy)
        5. Return formed fronts sorted by energy desc
    """

    def __init__(self) -> None:
        cfg = get_settings().frontogenesis
        self.gradient_threshold = cfg.gradient_threshold
        self.max_fronts = cfg.max_fronts
        self.min_front_energy = cfg.min_front_energy

    # ── Public API ───────────────────────────────────────────────────────────

    def seed_atmosphere(self, atmosphere: ConceptualAtmosphere, query: str) -> None:
        """
        Analyse query text and seed atmosphere regions with initial activations.
        """
        concepts = self._extract_concepts(query)
        atmosphere.seed_regions(concepts)
        logger.debug(
            "atmosphere_seeded",
            run_id=atmosphere.run_id,
            concept_count=len(concepts),
            top_concepts=[c[0] for c in concepts[:5]],
        )

    def detect_and_form_fronts(
        self, atmosphere: ConceptualAtmosphere
    ) -> list[ReasoningFront]:
        """
        Compute gradient map and form fronts where gradients exceed threshold.
        Returns newly formed fronts sorted by energy (highest first).
        """
        gradients = self._compute_gradients(atmosphere)
        fronts: list[ReasoningFront] = []

        for g in sorted(gradients, key=lambda x: x.magnitude, reverse=True):
            if len(fronts) >= self.max_fronts:
                break
            if g.magnitude < self.gradient_threshold:
                continue

            energy = self._compute_energy(atmosphere, g)
            if energy < self.min_front_energy:
                continue

            label = f"{g.domain_pair[0]} ↔ {g.domain_pair[1]}"
            front = atmosphere.register_front(
                label=label,
                regions=list(g.domain_pair),
                gradient=g.magnitude,
                energy=energy,
            )
            front.status = FrontStatus.ACTIVE

            FRONTS_FORMED.inc()
            FRONT_ENERGY.observe(energy)
            GRADIENT_MAGNITUDE.observe(g.magnitude)

            fronts.append(front)
            logger.info(
                "front_formed",
                run_id=atmosphere.run_id,
                front_id=front.id,
                label=label,
                gradient=round(g.magnitude, 3),
                energy=round(energy, 3),
            )

        ACTIVE_FRONTS.set(len(fronts))
        return fronts

    def update_front_confidence(
        self,
        atmosphere: ConceptualAtmosphere,
        front: ReasoningFront,
        model_response: str,
    ) -> None:
        """
        Update front confidence based on how strongly the model's response
        addresses the conceptual tension represented by this front.
        """
        confidence = self._score_response_coherence(front, model_response)
        contradictions = self._count_contradictions(model_response)

        atmosphere.update_front(
            front.id,
            confidence=confidence,
            contradictions=contradictions,
            status=FrontStatus.PRECIPITATED if confidence > 0.7 else FrontStatus.ACTIVE,
            precipitation=model_response[:200] if confidence > 0.7 else None,
        )
        logger.debug(
            "front_updated",
            run_id=atmosphere.run_id,
            front_id=front.id,
            confidence=round(confidence, 3),
            contradictions=contradictions,
        )

    # ── Internal: concept extraction ─────────────────────────────────────────

    def _extract_concepts(self, query: str) -> list[tuple[str, float]]:
        """
        Map query tokens to domain clusters and assign initial activations.
        Uses simple keyword overlap — replace with embedding similarity in prod.
        """
        tokens = set(re.sub(r"[^\w\s]", "", query.lower()).split())
        activations: dict[str, float] = {}

        for domain, keywords in DOMAIN_CLUSTERS.items():
            overlap = tokens & set(keywords)
            if overlap:
                activations[domain] = min(1.0, len(overlap) * 0.3 + 0.2)

        # Always give a small baseline activation to all domains
        for domain in DOMAIN_CLUSTERS:
            if domain not in activations:
                activations[domain] = float(np.random.uniform(0.05, 0.15))

        return sorted(activations.items(), key=lambda x: x[1], reverse=True)

    # ── Internal: gradient computation ───────────────────────────────────────

    def _compute_gradients(
        self, atmosphere: ConceptualAtmosphere
    ) -> list[GradientMap]:
        """Compute pairwise activation gradients between domain clusters."""
        regions = atmosphere.regions
        domain_names = list(regions.keys())
        gradients: list[GradientMap] = []

        for i in range(len(domain_names)):
            for j in range(i + 1, len(domain_names)):
                a, b = domain_names[i], domain_names[j]
                magnitude = abs(regions[a].activation - regions[b].activation)
                if magnitude > 0.05:  # ignore flat regions
                    tension = self._classify_tension(a, b)
                    gradients.append(GradientMap((a, b), magnitude, tension))

        return gradients

    def _compute_energy(
        self, atmosphere: ConceptualAtmosphere, gradient: GradientMap
    ) -> float:
        """Energy = geometric mean of the two regions' activations × gradient magnitude."""
        r = atmosphere.regions
        a_act = r.get(gradient.domain_pair[0], None)
        b_act = r.get(gradient.domain_pair[1], None)
        if a_act is None or b_act is None:
            return 0.0
        return float(np.sqrt(a_act.activation * b_act.activation) * gradient.magnitude)

    @staticmethod
    def _classify_tension(a: str, b: str) -> str:
        causal = {"causality", "agency", "temporality"}
        structural = {"structure", "scale", "identity"}
        epistemic = {"uncertainty", "contradiction"}
        pair = {a, b}
        if pair & causal:
            return "causal"
        if pair & structural:
            return "structural"
        if pair & epistemic:
            return "epistemic"
        return "general"

    # ── Internal: response scoring ────────────────────────────────────────────

    @staticmethod
    def _score_response_coherence(front: ReasoningFront, response: str) -> float:
        """
        Heuristic coherence score: how much of the response addresses the front's
        conceptual regions. Production version would use embedding cosine similarity.
        """
        if not response:
            return 0.0
        response_lower = response.lower()
        hits = sum(1 for region in front.regions if region in response_lower)
        base = hits / max(len(front.regions), 1)
        # Penalise very short responses
        length_factor = min(1.0, len(response) / 200)
        return round(min(1.0, base * 0.6 + length_factor * 0.4), 3)

    @staticmethod
    def _count_contradictions(response: str) -> int:
        """Count explicit contradiction markers in the response."""
        markers = [
            "however", "but", "although", "yet", "nevertheless",
            "on the other hand", "conversely", "in contrast",
        ]
        return sum(response.lower().count(m) for m in markers)
