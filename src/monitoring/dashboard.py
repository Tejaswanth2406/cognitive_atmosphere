"""
CognitiveMeteorologyDashboard

Provides a live, human-readable view of the reasoning atmosphere during a run.
Intended for development / debugging; in production, export to Prometheus / Grafana.

Usage:
    dashboard = CognitiveMeteorologyDashboard()
    dashboard.render(snapshot)          # rich table to terminal
    report   = dashboard.report(snapshot)  # dict for structured logging
"""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from cognitive_atmosphere.src.core.atmosphere import (
    AtmosphereSnapshot,
    FrontStatus,
    HallucinationRisk,
)

console = Console()

_RISK_COLOUR = {
    HallucinationRisk.LOW: "green",
    HallucinationRisk.MEDIUM: "yellow",
    HallucinationRisk.HIGH: "red",
}

_STATUS_COLOUR = {
    FrontStatus.FORMING: "dim",
    FrontStatus.ACTIVE: "cyan",
    FrontStatus.CYCLOGENESIS: "yellow",
    FrontStatus.DISSIPATING: "dim red",
    FrontStatus.PRECIPITATED: "green",
}


class CognitiveMeteorologyDashboard:
    """Render AtmosphereSnapshots as weather-radar-style terminal panels."""

    # ── Public API ────────────────────────────────────────────────────────────

    def render(self, snapshot: AtmosphereSnapshot) -> None:
        """Print a full dashboard to the terminal."""
        console.rule(f"[bold]Cognitive Atmosphere  ·  run {snapshot.run_id[:8]}[/bold]")
        console.print(self._header_panel(snapshot))
        console.print(self._fronts_table(snapshot))
        console.print(self._regions_table(snapshot))

    def report(self, snapshot: AtmosphereSnapshot) -> dict[str, Any]:
        """Return a structured dict suitable for JSON logging or export."""
        return {
            "run_id": snapshot.run_id,
            "query": snapshot.query,
            "coherence": round(snapshot.coherence, 3),
            "hallucination_risk": snapshot.hallucination_risk.value,
            "latency_ms": round(snapshot.latency_ms, 1),
            "total_tokens": snapshot.total_tokens,
            "front_count": len(snapshot.fronts),
            "active_front_count": sum(
                1 for f in snapshot.fronts
                if f.status not in (FrontStatus.DISSIPATING,)
            ),
            "avg_gradient": _safe_avg([f.gradient for f in snapshot.fronts]),
            "avg_energy": _safe_avg([f.energy for f in snapshot.fronts]),
            "total_contradictions": sum(f.contradictions for f in snapshot.fronts),
            "max_cycle_depth": max((f.cycle_depth for f in snapshot.fronts), default=0),
            "top_regions": [
                {"name": r.name, "activation": round(r.activation, 3)}
                for r in sorted(snapshot.regions, key=lambda r: r.activation, reverse=True)[:5]
            ],
        }

    # ── Internal renderers ────────────────────────────────────────────────────

    @staticmethod
    def _header_panel(snapshot: AtmosphereSnapshot) -> Panel:
        risk = snapshot.hallucination_risk
        colour = _RISK_COLOUR[risk]
        lines = [
            f"[bold]Query:[/bold]  {snapshot.query[:100]}",
            f"[bold]Provider:[/bold] {snapshot.provider}  ·  {snapshot.model}",
            f"[bold]Coherence:[/bold] {snapshot.coherence:.3f}  "
            f"[bold]Hallucination risk:[/bold] [{colour}]{risk.value.upper()}[/{colour}]",
            f"[bold]Tokens:[/bold] {snapshot.total_tokens}  "
            f"[bold]Latency:[/bold] {snapshot.latency_ms:.0f}ms",
        ]
        return Panel("\n".join(lines), title="Atmosphere Status", border_style="blue")

    @staticmethod
    def _fronts_table(snapshot: AtmosphereSnapshot) -> Table:
        table = Table(title="Reasoning Fronts", show_lines=True, border_style="cyan")
        table.add_column("ID", style="dim", width=8)
        table.add_column("Label", min_width=24)
        table.add_column("Gradient", justify="right")
        table.add_column("Energy", justify="right")
        table.add_column("Confidence", justify="right")
        table.add_column("Status")
        table.add_column("Cycles", justify="right")
        table.add_column("⚡ Contradictions", justify="right")

        for f in sorted(snapshot.fronts, key=lambda x: x.energy, reverse=True):
            colour = _STATUS_COLOUR.get(f.status, "white")
            table.add_row(
                f.id,
                f.label,
                _bar(f.gradient),
                _bar(f.energy),
                _bar(f.confidence),
                Text(f.status.value, style=colour),
                str(f.cycle_depth),
                str(f.contradictions),
            )
        return table

    @staticmethod
    def _regions_table(snapshot: AtmosphereSnapshot) -> Table:
        table = Table(title="Conceptual Pressure Map (top 8)", border_style="magenta")
        table.add_column("Region")
        table.add_column("Activation", justify="right")
        table.add_column("Pressure Bar")

        top = sorted(snapshot.regions, key=lambda r: r.activation, reverse=True)[:8]
        for region in top:
            filled = int(region.activation * 20)
            bar = "█" * filled + "░" * (20 - filled)
            colour = "green" if region.activation > 0.6 else "yellow" if region.activation > 0.3 else "dim"
            table.add_row(region.name, f"{region.activation:.3f}", Text(bar, style=colour))
        return table


# ── Helpers ───────────────────────────────────────────────────────────────────

def _bar(value: float, width: int = 10) -> Text:
    """Render a mini bar + numeric value."""
    filled = int(value * width)
    bar = "█" * filled + "░" * (width - filled)
    colour = "green" if value > 0.65 else "yellow" if value > 0.35 else "red"
    return Text(f"{bar} {value:.2f}", style=colour)


def _safe_avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0
