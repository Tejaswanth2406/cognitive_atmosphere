"""Prometheus metrics for cognitive atmosphere monitoring."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Summary

# ── Request-level metrics ────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "ca_requests_total",
    "Total reasoning requests",
    ["provider", "status"],
)

REQUEST_LATENCY = Histogram(
    "ca_request_latency_seconds",
    "End-to-end request latency",
    ["provider"],
    buckets=(0.1, 0.5, 1, 2, 5, 10, 30, 60),
)

TOKEN_USAGE = Counter(
    "ca_tokens_total",
    "Cumulative tokens consumed",
    ["provider", "direction"],  # direction: input | output
)

# ── Frontogenesis metrics ────────────────────────────────────────────────────
FRONTS_FORMED = Counter(
    "ca_fronts_formed_total",
    "Total conceptual fronts formed",
)

FRONT_ENERGY = Histogram(
    "ca_front_energy",
    "Energy of formed fronts",
    buckets=(0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0),
)

ACTIVE_FRONTS = Gauge(
    "ca_active_fronts",
    "Currently active reasoning fronts",
)

GRADIENT_MAGNITUDE = Summary(
    "ca_gradient_magnitude",
    "Conceptual gradient magnitude at front formation",
)

CYCLOGENESIS_DEPTH = Histogram(
    "ca_cyclogenesis_depth",
    "Depth of reasoning cycles",
    buckets=(1, 2, 3, 4, 5),
)

# ── Quality metrics ──────────────────────────────────────────────────────────
COHERENCE_SCORE = Histogram(
    "ca_coherence_score",
    "Output coherence score [0, 1]",
    buckets=(0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0),
)

HALLUCINATION_RISK = Histogram(
    "ca_hallucination_risk",
    "Estimated hallucination risk per run [0, 1]",
    buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0),
)
