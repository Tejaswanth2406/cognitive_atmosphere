<img width="1774" height="887" alt="image" src="https://github.com/user-attachments/assets/c664c478-2309-44ae-a708-a9e585be1999" />

# Cognitive Atmosphere — AI Integration Framework

A production-grade Python framework inspired by **frontogenesis** in meteorology.

Instead of treating LLM reasoning as token sequences, this system models it as a **dynamically evolving conceptual field** — tracking gradient formation, front emergence, and thought precipitation in real time.

---

## Architecture

```
User Query
    ↓
ConceptualAtmosphere (latent field state)
    ↓
GradientDetector     (where are tensions forming?)
    ↓
FrontogenesisEngine  (sharpen boundaries → hypotheses)
    ↓
CyclogenesisModule   (self-sustaining reasoning loops)
    ↓
StormTracker         (observability / interpretability)
    ↓
LanguageProjection   (precipitation → tokens)
    ↓
Response
```

---

## Features

- **Multi-provider support**: Anthropic Claude, OpenAI, Ollama (local)
- **Constraint Field Architecture**: reasoning as field dynamics, not token sequences
- **Storm tracking**: every reasoning run is inspectable with gradient metrics
- **Async-first**: fully async I/O, rate limiting, retries
- **Structured outputs**: Pydantic models throughout
- **Observability**: Prometheus metrics, structured JSON logging
- **FastAPI REST layer**: production-ready HTTP endpoints
- **CLI**: `atmosphere run`, `atmosphere inspect`, `atmosphere benchmark`

---

## Quick Start

```bash
pip install -e ".[dev]"

# Set API key
export ANTHROPIC_API_KEY=sk-...

# Run a query
atmosphere run "Why do empires collapse?"

# Start API server
atmosphere serve --host 0.0.0.0 --port 8000

# Inspect a reasoning run
atmosphere inspect --run-id <id>
```

---

## Configuration

All configuration via `config/settings.yaml` or environment variables.

```yaml
provider: anthropic          # anthropic | openai | ollama
model: claude-sonnet-4-6
max_tokens: 4096
temperature: 0.7

frontogenesis:
  gradient_threshold: 0.35   # when to form a front
  max_fronts: 8
  cyclogenesis_depth: 3      # reasoning loop depth

monitoring:
  enable_metrics: true
  log_level: INFO
```

---

## Project Layout

```
cognitive_atmosphere/
├── src/
│   ├── core/
│   │   ├── atmosphere.py        # ConceptualAtmosphere field state
│   │   ├── frontogenesis.py     # Front formation engine
│   │   ├── cyclogenesis.py      # Reasoning loop module
│   │   └── storm_tracker.py     # Observability
│   ├── models/
│   │   ├── providers.py         # Multi-provider abstraction
│   │   ├── anthropic_client.py
│   │   ├── openai_client.py
│   │   └── ollama_client.py
│   ├── api/
│   │   ├── app.py               # FastAPI application
│   │   ├── routes.py
│   │   └── schemas.py
│   └── utils/
│       ├── config.py
│       ├── logging.py
│       ├── metrics.py
│       └── retry.py
├── tests/
├── config/
│   └── settings.yaml
├── scripts/
│   └── cli.py
└── pyproject.toml
```
