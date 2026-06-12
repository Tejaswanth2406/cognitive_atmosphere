# Quickstart

## 1. Install

```bash
git clone <repo>
cd cognitive_atmosphere
pip install -e ".[dev]"
```

## 2. Configure

```bash
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY (or OPENAI_API_KEY for OpenAI)
```

## 3. Run a query

```bash
atmosphere run "Why do empires collapse?" --verbose
```

Output includes the answer plus a table of all reasoning fronts formed, their gradients, energies, confidences, and cyclogenesis depth.

## 4. Start the API server

```bash
atmosphere serve --port 8000
```

Then:

```bash
# Submit a query
curl -X POST http://localhost:8000/v1/reason \
     -H "Content-Type: application/json" \
     -d '{"query": "What drives technological adoption?"}'

# List recent runs
curl http://localhost:8000/v1/runs

# Inspect a specific run
curl http://localhost:8000/v1/runs/<run_id>

# Aggregate stats
curl http://localhost:8000/v1/stats

# Prometheus metrics
curl http://localhost:8000/metrics
```

## 5. Run tests

```bash
pytest tests/ -v
```

## 6. Use the dashboard in code

```python
import asyncio
from cognitive_atmosphere.src.core.pipeline import AtmospherePipeline
from cognitive_atmosphere.src.monitoring.dashboard import CognitiveMeteorologyDashboard

async def main():
    pipeline = AtmospherePipeline()
    snapshot = await pipeline.run("How does language shape thought?")

    dash = CognitiveMeteorologyDashboard()
    dash.render(snapshot)          # prints rich terminal panels
    report = dash.report(snapshot) # structured dict for logging

asyncio.run(main())
```

## 7. Use the hallucination forecaster

```python
from cognitive_atmosphere.src.monitoring.forecaster import HallucinationForecaster

forecaster = HallucinationForecaster()
# Call after front formation, before synthesis:
result = forecaster.forecast(atmosphere)
print(result.risk.value)        # "low" | "medium" | "high"
print(result.recommendation)   # "proceed" | "run_additional_cyclogenesis" | "flag_for_review"
print(result.signals)           # list of human-readable warning strings
```

## 8. Switch providers

```bash
# OpenAI
CA_PROVIDER=openai CA_MODEL=gpt-4o atmosphere run "test"

# Ollama (local)
CA_PROVIDER=ollama CA_MODEL=llama3 atmosphere run "test"
```
