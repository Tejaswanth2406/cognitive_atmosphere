"""
atmosphere CLI

Commands:
    atmosphere run "Why do empires collapse?"
    atmosphere serve
    atmosphere inspect --run-id <id>
    atmosphere health
    atmosphere benchmark --queries 10
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(
    name="atmosphere",
    help="Cognitive Atmosphere — frontogenesis AI reasoning CLI",
    pretty_exceptions_enable=False,
)
console = Console()


# ── run ──────────────────────────────────────────────────────────────────────

@app.command()
def run(
    query: str = typer.Argument(..., help="The reasoning query"),
    json_output: bool = typer.Option(False, "--json", help="Output raw JSON"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the cognitive atmosphere pipeline on a query."""

    async def _run() -> None:
        from cognitive_atmosphere.src.core.pipeline import AtmospherePipeline
        pipeline = AtmospherePipeline()
        with console.status("[bold cyan]Forming conceptual fronts…"):
            snapshot = await pipeline.run(query)

        if json_output:
            console.print_json(json.dumps(snapshot.to_dict(), indent=2))
            return

        # Pretty output
        console.print(
            Panel(
                snapshot.final_output,
                title=f"[bold green]Answer[/bold green] · run {snapshot.run_id[:8]}",
                border_style="green",
            )
        )

        if verbose:
            _print_fronts(snapshot)

        console.print(
            f"\n[dim]Coherence: {snapshot.coherence:.2f}  │  "
            f"Hallucination risk: {snapshot.hallucination_risk.value}  │  "
            f"Tokens: {snapshot.total_tokens}  │  "
            f"Latency: {snapshot.latency_ms:.0f}ms[/dim]"
        )

    asyncio.run(_run())


def _print_fronts(snapshot: object) -> None:  # type: ignore[type-arg]
    from cognitive_atmosphere.src.core.atmosphere import AtmosphereSnapshot
    snap: AtmosphereSnapshot = snapshot  # type: ignore[assignment]
    table = Table(title="Reasoning Fronts", show_lines=True)
    table.add_column("ID", style="dim", width=8)
    table.add_column("Label")
    table.add_column("Gradient", justify="right")
    table.add_column("Energy", justify="right")
    table.add_column("Confidence", justify="right")
    table.add_column("Status")
    table.add_column("Cycles", justify="right")

    for f in snap.fronts:
        table.add_row(
            f.id,
            f.label,
            f"{f.gradient:.3f}",
            f"{f.energy:.3f}",
            f"{f.confidence:.3f}",
            f.status.value,
            str(f.cycle_depth),
        )
    console.print(table)


# ── serve ─────────────────────────────────────────────────────────────────────

@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    workers: int = typer.Option(1, help="Uvicorn workers"),
    reload: bool = typer.Option(False, help="Auto-reload (dev only)"),
) -> None:
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "cognitive_atmosphere.src.api.app:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
        log_level="info",
    )


# ── inspect ───────────────────────────────────────────────────────────────────

@app.command()
def inspect(
    run_id: str = typer.Option(..., "--run-id", help="Run ID to inspect"),
) -> None:
    """Inspect a reasoning run by ID."""

    async def _inspect() -> None:
        from cognitive_atmosphere.src.core.storm_tracker import get_storm_tracker
        tracker = get_storm_tracker()
        snap = await tracker.get(run_id)
        if snap is None:
            console.print(f"[red]Run {run_id} not found or expired.[/red]")
            raise typer.Exit(1)
        console.print_json(json.dumps(snap.to_dict(), indent=2))

    asyncio.run(_inspect())


# ── health ────────────────────────────────────────────────────────────────────

@app.command()
def health() -> None:
    """Check provider connectivity."""

    async def _health() -> None:
        from cognitive_atmosphere.src.models.providers import get_provider
        from cognitive_atmosphere.src.utils.config import get_settings
        cfg = get_settings()
        provider = get_provider()
        ok = await provider.health_check()
        status = "[green]✓ healthy[/green]" if ok else "[red]✗ unhealthy[/red]"
        console.print(f"Provider: {cfg.provider} ({cfg.model}) — {status}")

    asyncio.run(_health())


# ── benchmark ─────────────────────────────────────────────────────────────────

@app.command()
def benchmark(
    queries: int = typer.Option(5, "--queries", "-n", help="Number of queries to run"),
) -> None:
    """Run a quick benchmark with synthetic queries."""
    _QUERIES = [
        "Why do civilizations collapse?",
        "What is the relationship between consciousness and complexity?",
        "How does information propagate through networks?",
        "Why does scientific progress accelerate?",
        "What is the nature of creativity?",
        "How do languages evolve?",
        "Why do markets produce inequality?",
        "What drives technological adoption?",
    ]

    async def _bench() -> None:
        import time
        from cognitive_atmosphere.src.core.pipeline import AtmospherePipeline

        pipeline = AtmospherePipeline()
        results = []

        for i, q in enumerate(_QUERIES[:queries]):
            console.print(f"[{i+1}/{queries}] {q[:60]}…")
            t0 = time.perf_counter()
            snap = await pipeline.run(q)
            elapsed = (time.perf_counter() - t0) * 1000
            results.append(
                {
                    "latency_ms": elapsed,
                    "coherence": snap.coherence,
                    "tokens": snap.total_tokens,
                    "fronts": len(snap.fronts),
                }
            )

        avg_lat = sum(r["latency_ms"] for r in results) / len(results)
        avg_coh = sum(r["coherence"] for r in results) / len(results)
        avg_tok = sum(r["tokens"] for r in results) / len(results)

        console.print(
            f"\n[bold]Benchmark summary[/bold]  n={len(results)}\n"
            f"  Avg latency : {avg_lat:.0f}ms\n"
            f"  Avg coherence: {avg_coh:.3f}\n"
            f"  Avg tokens  : {avg_tok:.0f}"
        )

    asyncio.run(_bench())


if __name__ == "__main__":
    app()
