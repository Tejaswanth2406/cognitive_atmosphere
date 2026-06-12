"""API route definitions."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from cognitive_atmosphere.src.api.schemas import (
    FrontSummary,
    HealthResponse,
    ReasonRequest,
    ReasonResponse,
    RunSummary,
    StatsResponse,
)
from cognitive_atmosphere.src.core.pipeline import AtmospherePipeline
from cognitive_atmosphere.src.core.storm_tracker import get_storm_tracker
from cognitive_atmosphere.src.models.providers import get_provider
from cognitive_atmosphere.src.utils.config import get_settings
from cognitive_atmosphere.src.utils.logging import get_logger

logger = get_logger(__name__)
router = APIRouter()


# ── Reasoning endpoint ────────────────────────────────────────────────────────

@router.post("/reason", response_model=ReasonResponse, status_code=status.HTTP_200_OK)
async def reason(body: ReasonRequest) -> ReasonResponse:
    """
    Run the full cognitive atmosphere pipeline on a query.
    Returns the synthesised answer plus full observability data.
    """
    try:
        pipeline = AtmospherePipeline()
        snapshot = await pipeline.run(body.query)
    except Exception as exc:
        logger.exception("pipeline_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {exc}",
        ) from exc

    return ReasonResponse(
        run_id=snapshot.run_id,
        query=snapshot.query,
        answer=snapshot.final_output,
        coherence=snapshot.coherence,
        hallucination_risk=snapshot.hallucination_risk.value,
        fronts=[
            FrontSummary(
                id=f.id,
                label=f.label,
                gradient=round(f.gradient, 3),
                energy=round(f.energy, 3),
                confidence=round(f.confidence, 3),
                status=f.status.value,
                cycle_depth=f.cycle_depth,
                contradictions=f.contradictions,
                regions=f.regions,
            )
            for f in snapshot.fronts
        ],
        total_tokens=snapshot.total_tokens,
        latency_ms=round(snapshot.latency_ms, 1),
        created_at=snapshot.created_at,
    )


# ── Observability endpoints ───────────────────────────────────────────────────

@router.get("/runs", response_model=list[RunSummary])
async def list_runs(limit: int = 20) -> list[RunSummary]:
    tracker = get_storm_tracker()
    runs = await tracker.list_recent(limit=limit)
    return [RunSummary(**r) for r in runs]


@router.get("/runs/{run_id}", response_model=dict)
async def get_run(run_id: str) -> dict:
    tracker = get_storm_tracker()
    snapshot = await tracker.get(run_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail="Run not found or expired")
    return snapshot.to_dict()


@router.get("/stats", response_model=StatsResponse)
async def stats() -> StatsResponse:
    tracker = get_storm_tracker()
    data = await tracker.summary_stats()
    return StatsResponse(**data)


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    cfg = get_settings()
    try:
        provider = get_provider()
        ok = await provider.health_check()
    except Exception:
        ok = False
    return HealthResponse(
        status="ok" if ok else "degraded",
        provider=cfg.provider,
        provider_healthy=ok,
    )
