"""
AtmospherePipeline

The top-level orchestrator.  Wires together:
    ConceptualAtmosphere → FrontogenesisEngine → provider →
    CyclogenesisModule → StormTracker → AtmosphereSnapshot

Usage:
    pipeline = AtmospherePipeline()
    result = await pipeline.run("Why do empires collapse?")
    print(result.final_output)
    print(result.to_dict())
"""

from __future__ import annotations

import time
import uuid

from cognitive_atmosphere.src.core.atmosphere import AtmosphereSnapshot, ConceptualAtmosphere
from cognitive_atmosphere.src.core.cyclogenesis import CyclogenesisModule
from cognitive_atmosphere.src.core.frontogenesis import FrontogenesisEngine
from cognitive_atmosphere.src.core.storm_tracker import get_storm_tracker
from cognitive_atmosphere.src.models.providers import BaseProvider, get_provider
from cognitive_atmosphere.src.utils.logging import get_logger
from cognitive_atmosphere.src.utils.metrics import (
    COHERENCE_SCORE,
    HALLUCINATION_RISK,
    REQUEST_COUNT,
    REQUEST_LATENCY,
)

logger = get_logger(__name__)


class AtmospherePipeline:
    """End-to-end cognitive atmosphere reasoning pipeline."""

    def __init__(self, provider: BaseProvider | None = None) -> None:
        self._provider = provider or get_provider()
        self._frontogenesis = FrontogenesisEngine()
        self._cyclogenesis = CyclogenesisModule()
        self._tracker = get_storm_tracker()

    async def run(self, query: str) -> AtmosphereSnapshot:
        """
        Execute a full reasoning cycle on the given query.

        Returns an AtmosphereSnapshot containing:
            - final_output: the synthesised answer
            - fronts: all reasoning fronts formed (with metrics)
            - coherence / hallucination_risk
            - token usage and latency
        """
        run_id = str(uuid.uuid4())
        cfg_model = self._provider.__class__.__name__.replace("Provider", "").lower()

        logger.info("pipeline_start", run_id=run_id, query=query[:120])
        t0 = time.perf_counter()

        atmosphere = ConceptualAtmosphere(
            run_id=run_id,
            query=query,
            provider=cfg_model,
            model=getattr(self._provider, "_model", "unknown"),
        )

        # ── Step 1: Seed atmosphere ──────────────────────────────────────────
        self._frontogenesis.seed_atmosphere(atmosphere, query)

        # ── Step 2: Detect gradients & form fronts ───────────────────────────
        fronts = self._frontogenesis.detect_and_form_fronts(atmosphere)
        logger.info(
            "fronts_formed", run_id=run_id, count=len(fronts),
            labels=[f.label for f in fronts[:3]],
        )

        # ── Step 3: Initial LLM pass (primary precipitation) ─────────────────
        system = self._build_system_prompt(fronts)
        primary_result = await self._provider.complete(
            prompt=query,
            system=system,
        )

        total_tokens = primary_result.input_tokens + primary_result.output_tokens

        # ── Step 4: Update front confidence from primary response ─────────────
        for front in fronts:
            self._frontogenesis.update_front_confidence(
                atmosphere, front, primary_result.content
            )

        # ── Step 5: Cyclogenesis — deepen under-resolved fronts ───────────────
        cycle_map = await self._cyclogenesis.deepen(
            atmosphere=atmosphere,
            fronts=fronts,
            llm_call=self._provider.complete,  # type: ignore[arg-type]
            original_query=query,
        )

        # Accumulate tokens from cycle passes
        # (In a production system, complete() returns CompletionResult;
        #  here we keep the cycle outputs as strings for simplicity)
        cycle_token_estimate = sum(len(outputs) * 2 for outputs in cycle_map.values())
        total_tokens += cycle_token_estimate // 4  # rough word-to-token ratio

        # ── Step 6: Synthesise final output ───────────────────────────────────
        final_output = await self._synthesise(
            query=query,
            primary=primary_result.content,
            cycle_map=cycle_map,
            atmosphere=atmosphere,
        )

        latency_ms = (time.perf_counter() - t0) * 1000

        # ── Step 7: Snapshot & record ─────────────────────────────────────────
        snapshot = atmosphere.snapshot(
            final_output=final_output,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )

        await self._tracker.record(snapshot)

        # Emit metrics
        REQUEST_LATENCY.labels(provider=cfg_model).observe(latency_ms / 1000)
        REQUEST_COUNT.labels(provider=cfg_model, status="success").inc()
        COHERENCE_SCORE.observe(snapshot.coherence)
        risk_score = {"low": 0.1, "medium": 0.4, "high": 0.8}[
            snapshot.hallucination_risk.value
        ]
        HALLUCINATION_RISK.observe(risk_score)

        logger.info(
            "pipeline_complete",
            run_id=run_id,
            latency_ms=round(latency_ms, 1),
            tokens=total_tokens,
            coherence=round(snapshot.coherence, 3),
            hallucination_risk=snapshot.hallucination_risk.value,
            active_fronts=len(atmosphere.active_fronts()),
        )

        return snapshot

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _build_system_prompt(fronts: list) -> str:  # type: ignore[type-arg]
        """Construct a system prompt that focuses the LLM on detected fronts."""
        if not fronts:
            return (
                "You are an expert analytical reasoning engine. "
                "Respond with evidence-based, structured analysis."
            )
        top_fronts = fronts[:3]
        tensions = "; ".join(f.label for f in top_fronts)
        return (
            "You are an expert analytical reasoning engine employing frontogenesis "
            "reasoning: identify and resolve conceptual tensions explicitly.\n\n"
            f"Key conceptual tensions to address: {tensions}.\n\n"
            "Structure your response to acknowledge competing perspectives, "
            "provide evidence for each, and synthesise a coherent conclusion."
        )

    async def _synthesise(
        self,
        query: str,
        primary: str,
        cycle_map: dict[str, list[str]],
        atmosphere: ConceptualAtmosphere,
    ) -> str:
        """
        Merge primary response with cyclogenesis outputs.
        If no cycles ran, returns primary directly.
        """
        if not cycle_map or not any(cycle_map.values()):
            return primary

        # Flatten cycle outputs
        cycle_blocks = []
        for front_id, outputs in cycle_map.items():
            if outputs:
                front_label = next(
                    (f.label for f in atmosphere.fronts if f.id == front_id), front_id
                )
                cycle_blocks.append(f"[Deep analysis — {front_label}]\n{outputs[-1]}")

        if not cycle_blocks:
            return primary

        synthesis_prompt = (
            f"Original question: {query}\n\n"
            f"Primary analysis:\n{primary}\n\n"
            + "\n\n".join(cycle_blocks)
            + "\n\nSynthesize the above into a single, coherent, well-structured answer. "
            "Eliminate redundancy. Preserve all key insights."
        )

        result = await self._provider.complete(synthesis_prompt)
        return result.content
