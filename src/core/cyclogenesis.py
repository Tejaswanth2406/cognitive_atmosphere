"""
CyclogenesisModule

Implements self-sustaining reasoning loops (cognitive cyclones).
When a front's confidence is below threshold, the module drives additional
reasoning passes — deepening the model's engagement until convergence or
max_depth is reached.
"""

from __future__ import annotations

from cognitive_atmosphere.src.core.atmosphere import (
    ConceptualAtmosphere,
    FrontStatus,
    ReasoningFront,
)
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger
from cognitive_atmosphere.src.utils.metrics import CYCLOGENESIS_DEPTH

logger = get_logger(__name__)


class CyclogenesisModule:
    """
    Drives iterative deepening on low-confidence fronts.

    For each active front below the convergence threshold, this module:
        1. Constructs a targeted sub-query focusing on the front's tension
        2. Requests an additional reasoning pass from the provider
        3. Updates the front's confidence
        4. Repeats up to max_depth times or until convergence

    The caller (Atmosphere pipeline) is responsible for injecting the
    LLM call function.
    """

    def __init__(self) -> None:
        cfg = get_settings().frontogenesis
        self.max_depth = cfg.cyclogenesis_depth
        self.convergence_threshold = cfg.convergence_threshold

    async def deepen(
        self,
        atmosphere: ConceptualAtmosphere,
        fronts: list[ReasoningFront],
        llm_call: object,  # Callable[[str], Awaitable[str]]
        original_query: str,
    ) -> dict[str, list[str]]:
        """
        Run cyclogenesis on under-resolved fronts.

        Returns a mapping of front_id → list of reasoning cycle outputs.
        """
        from collections.abc import Awaitable, Callable

        call = llm_call  # type: ignore[assignment]
        cycles: dict[str, list[str]] = {}

        for front in fronts:
            if front.status == FrontStatus.PRECIPITATED:
                continue
            if front.confidence >= self.convergence_threshold:
                continue

            depth = 0
            cycle_outputs: list[str] = []

            while depth < self.max_depth and front.confidence < self.convergence_threshold:
                sub_query = self._build_sub_query(front, original_query, depth)

                logger.info(
                    "cyclogenesis_pass",
                    run_id=atmosphere.run_id,
                    front_id=front.id,
                    depth=depth + 1,
                    front_label=front.label,
                )

                response: str = await call(sub_query)  # type: ignore[operator]
                cycle_outputs.append(response)

                # Confidence grows slightly per cycle — real system uses embedding sim
                new_confidence = min(
                    1.0, front.confidence + 0.15 + (0.05 * depth)
                )
                atmosphere.update_front(
                    front.id,
                    confidence=new_confidence,
                    cycle_depth=depth + 1,
                    status=(
                        FrontStatus.CYCLOGENESIS
                        if new_confidence < self.convergence_threshold
                        else FrontStatus.PRECIPITATED
                    ),
                )

                depth += 1

            CYCLOGENESIS_DEPTH.observe(depth)
            cycles[front.id] = cycle_outputs
            logger.info(
                "cyclogenesis_complete",
                run_id=atmosphere.run_id,
                front_id=front.id,
                final_depth=depth,
                final_confidence=round(front.confidence, 3),
            )

        return cycles

    @staticmethod
    def _build_sub_query(
        front: ReasoningFront, original_query: str, depth: int
    ) -> str:
        """Construct a targeted sub-query to resolve the front's tension."""
        tension = front.label
        depth_directives = [
            "Focus specifically on the tension between",
            "Go deeper on the relationship between",
            "Resolve the contradiction between",
        ]
        directive = depth_directives[min(depth, len(depth_directives) - 1)]
        return (
            f"Original question: {original_query}\n\n"
            f"{directive} {tension}. "
            f"Provide a concise, evidence-grounded analysis."
        )
