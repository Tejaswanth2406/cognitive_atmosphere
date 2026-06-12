# Architecture Guide

## Overview

Cognitive Atmosphere replaces the standard token-in → token-out LLM pipeline with a **field-dynamics model** inspired by meteorological frontogenesis. Language is the final precipitation of an internal reasoning process, not the process itself.

---

## Core Concepts

### ConceptualAtmosphere (`src/core/atmosphere.py`)

The mutable state object for a single reasoning run. Holds:

- **Regions** — activated concept clusters (e.g. `causality`, `uncertainty`, `structure`)
- **Fronts** — sharpened conceptual boundaries where reasoning concentrates
- **Coherence** — mean confidence across active fronts
- **HallucinationRisk** — derived from contradiction load and low-confidence fronts

```
atmosphere = ConceptualAtmosphere(run_id, query, provider, model)
atmosphere.seed_regions([("causality", 0.8), ("uncertainty", 0.3)])
front = atmosphere.register_front("causality ↔ uncertainty", [...], gradient, energy)
```

---

### FrontogenesisEngine (`src/core/frontogenesis.py`)

1. **Seed** — parse query into domain cluster activations
2. **Detect** — compute pairwise activation gradients across all region pairs
3. **Form** — register a `ReasoningFront` for each gradient above `gradient_threshold`
4. **Prune** — discard fronts below `min_front_energy`

The tension classification (`causal`, `structural`, `epistemic`, `general`) feeds into the system prompt, directing the LLM to address the specific conceptual boundary.

---

### CyclogenesisModule (`src/core/cyclogenesis.py`)

Self-sustaining reasoning loops. For any front whose confidence is below `convergence_threshold` after the primary LLM pass:

1. Build a targeted sub-query focusing on the front's tension
2. Request an additional pass from the provider
3. Update confidence; repeat up to `cyclogenesis_depth` times

This mirrors how meteorological cyclones deepen through continuous energy input.

---

### StormTracker (`src/core/storm_tracker.py`)

In-memory run registry with TTL eviction. Every completed `AtmosphereSnapshot` is recorded and queryable by `run_id`. Swap for Redis or TimescaleDB in production.

---

### HallucinationForecaster (`src/monitoring/forecaster.py`)

Pre-synthesis risk assessment. Evaluates five signals:

| Signal | Meteorological analogy |
|---|---|
| High-energy, low-confidence front | Overdeveloped low-pressure system |
| High contradiction count | Incoherent storm internal structure |
| Cyclogenesis without convergence | Unstable rotating system |
| No precipitation despite energy | Storm activity without rainfall |
| Critically low overall coherence | Weak atmospheric column |

Returns `LOW / MEDIUM / HIGH` with a `recommendation`: `proceed`, `run_additional_cyclogenesis`, or `flag_for_review`.

---

## Request Lifecycle

```
POST /v1/reason  {"query": "Why do empires collapse?"}
        │
        ▼
AtmospherePipeline.run()
        │
        ├─► FrontogenesisEngine.seed_atmosphere()
        │       Parse query → activate domain regions
        │
        ├─► FrontogenesisEngine.detect_and_form_fronts()
        │       Compute gradients → instantiate ReasoningFronts
        │
        ├─► provider.complete()   [primary LLM pass]
        │       System prompt encodes top-3 front tensions
        │
        ├─► FrontogenesisEngine.update_front_confidence()
        │       Score how well response addresses each front
        │
        ├─► CyclogenesisModule.deepen()
        │       For under-resolved fronts: targeted sub-queries
        │
        ├─► AtmospherePipeline._synthesise()
        │       Merge primary + cycle outputs via final LLM pass
        │
        └─► StormTracker.record()
                Persist AtmosphereSnapshot for /v1/runs inspection
```

---

## Configuration Reference

| Key | Default | Description |
|---|---|---|
| `provider` | `anthropic` | LLM backend |
| `model` | `claude-sonnet-4-6` | Model identifier |
| `frontogenesis.gradient_threshold` | `0.35` | Minimum gradient to form a front |
| `frontogenesis.max_fronts` | `8` | Cap on simultaneous fronts |
| `frontogenesis.min_front_energy` | `0.15` | Discard weak fronts |
| `frontogenesis.cyclogenesis_depth` | `3` | Max reasoning loop depth |
| `frontogenesis.convergence_threshold` | `0.9` | Stop cycling at this confidence |
| `monitoring.log_format` | `json` | `json` (prod) or `console` (dev) |

All keys can be overridden via environment variables with the `CA_` prefix (e.g. `CA_PROVIDER=openai`).

---

## Extending the System

### Add a new provider

1. Create `src/models/my_provider.py` implementing `BaseProvider`
2. Register it in `src/models/providers.py` `get_provider()`
3. Add the provider name to `Settings.provider` literal type

### Add a new gradient signal

1. Add a keyword list to `DOMAIN_CLUSTERS` in `frontogenesis.py`
2. Extend `_classify_tension()` if needed

### Swap the in-memory store

Replace `StormTracker._store` with a Redis-backed implementation.
The public interface (`record`, `get`, `list_recent`, `summary_stats`) is stable.
