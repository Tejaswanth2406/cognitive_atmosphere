"""Pydantic schemas for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ReasonRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000, description="The reasoning query")
    provider: str | None = Field(None, description="Override provider for this request")
    max_tokens: int | None = Field(None, ge=100, le=8192)
    temperature: float | None = Field(None, ge=0.0, le=2.0)


class FrontSummary(BaseModel):
    id: str
    label: str
    gradient: float
    energy: float
    confidence: float
    status: str
    cycle_depth: int
    contradictions: int
    regions: list[str]


class ReasonResponse(BaseModel):
    run_id: str
    query: str
    answer: str
    coherence: float
    hallucination_risk: str
    fronts: list[FrontSummary]
    total_tokens: int
    latency_ms: float
    created_at: datetime


class RunSummary(BaseModel):
    run_id: str
    query: str
    provider: str
    coherence: float
    fronts: int
    hallucination_risk: str
    latency_ms: float
    created_at: str


class StatsResponse(BaseModel):
    total_runs: int
    avg_coherence: float | None = None
    avg_latency_ms: float | None = None
    hallucination_risk_distribution: dict[str, int] | None = None


class HealthResponse(BaseModel):
    status: str
    provider: str
    provider_healthy: bool
    version: str = "0.1.0"
