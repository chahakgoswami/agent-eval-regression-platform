"""Terminal quality dashboard for the Agent Eval and Regression Platform.

Uses Rich to display:
- Per-trajectory pass rates
- Metric trend sparklines across stored runs
- Top regressing prompts
- A summary health score

All data is rendered from the local results store with no external dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent_eval.store import ResultsStore, TrajectoryStore, DEFAULT_STORE_DIR
from agent_eval.models import EvalResult


# ---------------------------------------------------------------------------
# Sparkline helper (pure text, no external deps)
# ---------------------------------------------------------------------------

_SPARK_CHARS = " ▁▂▃▄▅▆▇█"


def _sparkline(values: List[float], min_val: float = 0.0, max_val: float = 1.0) -> str:
    """Render a list of floats as a Unicode sparkline string."""
    if not values:
        return ""
    span = max_val - min_val
    if span == 0:
        return _SPARK_CHARS[-1] * len(values)
    chars = []
    for v in values:
        # Clamp to [min_val, max_val]
        v = max(min_val, min(max_val, v))
        idx = int((v - min_val) / span * (len(_SPARK_CHARS) - 1))
        chars.append(_SPARK_CHARS[idx])
    return "".join(chars)


def _sparkline_latency(values: List[float]) -> str:
    """Sparkline for latency delta (can be negative; centred around 0)."""
    if not values:
        return ""
    abs_max = max(abs(v) for v in values) or 1.0
    return _sparkline(values, min_val=-abs_max, max_val=abs_max)


# ---------------------------------------------------------------------------
# Data aggregation helpers
# ---------------------------------------------------------------------------

def _group_by_trajectory(
    results: List[EvalResult],
) -> Dict[str, List[EvalResult]]:
    """Group EvalResults by trajectory_id, oldest first per group."""
    groups: Dict[str, List[EvalResult]] = defaultdict(list)
    for r in results:
        groups[r.trajectory_id].append(r)
    for tid in groups:
        groups[tid].sort(key=lambda r: r.evaluated_at)
    return groups


def _pass_rate(results: List[EvalResult]) -> float:
    """Fraction of results that have passed=True."""
    if not results:
        return 0.0
    passed = sum(1 for r in results if r.passed is True)
    return passed / len(results)


def _health_score(results: List[EvalResult]) -> float:
    """Overall health score = weighted mean of action match rate and output similarity."""
    if not results:
        return 0.0
    total = sum(
        0.5 * r.action_match_rate + 0.5 * r.avg_output_similarity for r in results
    )
    return total / len(results)


def _top_regressing_prompts(
    results: List[EvalResult],
    traj_store: Optional[TrajectoryStore] = None,
    top_n: int = 5,
) -> List[Tuple[str, int, float]]:
    """Return top-N trajectories by regression count.

    Returns list of (trajectory_id, regression_count, pass_rate).
    """
    grouped = _group_by_trajectory(results)
    rows: List[Tuple[str, int, float]] = []
    for tid, traj_results in grouped.items():
        regression_count = sum(1 for r in traj_results if r.passed is False)
        pr = _pass_rate(traj_results)
        rows.append((tid, regression_count, pr))
    rows.sort(key=lambda x: (-x[1], x[0]))
    return rows[:top_n]


# ---------------------------------------------------------------------------
# Dashboard renderer
# ---------------------------------------------------------------------------

class Dashboard:
    """Renders the terminal quality dashboard using Rich.

    Parameters
    ----------
    store_dir:
        Directory for the ResultsStore and TrajectoryStore.
    console:
        Rich Console to render to.  A fresh one is created if not provided.
    """

    def __init__(
        self,
        store_dir: Path = DEFAULT_STORE_DIR,
        console: Optional[Console] = None,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.results_store = ResultsStore(store_dir=self.store_dir)
        self.traj_store = TrajectoryStore(store_dir=self.store_dir)
        self.console = console or Console()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render(self, run_id: Optional[str] = None) -> None:
        """Render the full dashboard to the console.

        Parameters
        ----------
        run_id:
            If provided, filter results to this run only.
        """
        all_results = self.results_store.list_all()
        if run_id:
            results = [r for r in all_results if r.run_id == run_id]
        else:
            results = all_results

        self.console.print()
        self._render_header(run_id)
        self._render_health_score(results)
        self.console.print()
        self._render_trajectory_table(results)
        self.console.print()
        self._render_top_regressions(results)
        self.console.print()
        self._render_metric_trends(results)
        self.console.print()

    # ------------------------------------------------------------------
    # Section renderers
    # ------------------------------------------------------------------

    def _render_header(self, run_id: Optional[str]) -> None:
        title = "[bold cyan]Agent Eval Quality Dashboard[/bold cyan]"
        subtitle = (
            f"Run filter: [yellow]{run_id}[/yellow]" if run_id else "All runs"
        )
        self.console.print(
            Panel(
                Text.from_markup(f"{title}\n{subtitle}"),
                box=box.DOUBLE_EDGE,
                style="bold",
                expand=True,
            )
        )

    def _render_health_score(self, results: List[EvalResult]) -> None:
        score = _health_score(results)
        pass_rate = _pass_rate(results)
        total = len(results)
        passed = sum(1 for r in results if r.passed is True)
        failed = sum(1 for r in results if r.passed is False)
        pending = total - passed - failed

        # Colour the health score
        if score >= 0.85:
            score_style = "bold green"
        elif score >= 0.60:
            score_style = "bold yellow"
        else:
            score_style = "bold red"

        health_text = Text()
        health_text.append("Health Score: ", style="bold")
        health_text.append(f"{score:.1%}", style=score_style)
        health_text.append("  |  ")
        health_text.append("Pass Rate: ", style="bold")
        health_text.append(f"{pass_rate:.1%}", style=score_style)
        health_text.append(f"  |  Total: {total}")
        health_text.append(f"  Passed: ", style="bold")
        health_text.append(f"{passed}", style="green")
        health_text.append(f"  Failed: ", style="bold")
        health_text.append(f"{failed}", style="red")
        if pending:
            health_text.append(f"  Pending: {pending}", style="dim")

        self.console.print(
            Panel(health_text, title="Summary", box=box.ROUNDED, expand=True)
        )

    def _render_trajectory_table(self, results: List[EvalResult]) -> None:
        grouped = _group_by_trajectory(results)

        table = Table(
            title="Per-Trajectory Pass Rates & Metric Trends",
            box=box.SIMPLE_HEAD,
            show_lines=False,
            expand=True,
        )
        table.add_column("Trajectory ID", style="cyan", no_wrap=True, max_width=38)
        table.add_column("Runs", justify="right", style="dim", width=5)
        table.add_column("Pass Rate", justify="right", width=10)
        table.add_column("Trend (sim)", justify="left", width=14)
        table.add_column("Trend (match)", justify="left", width=14)
        table.add_column("Trend (latΔ)", justify="left", width=14)
        table.add_column("Avg Sim", justify="right", width=8)
        table.add_column("Avg Match", justify="right", width=10)
        table.add_column("Last Result", justify="center", width=11)

        if not grouped:
            table.add_row("[dim]No results found[/dim]", "", "", "", "", "", "", "", "")
        else:
            for tid, traj_results in sorted(grouped.items()):
                pr = _pass_rate(traj_results)
                runs = len(traj_results)
                sim_values = [r.avg_output_similarity for r in traj_results]
                match_values = [r.action_match_rate for r in traj_results]
                lat_values = [r.avg_latency_delta_ms for r in traj_results]

                avg_sim = sum(sim_values) / len(sim_values) if sim_values else 0.0
                avg_match = sum(match_values) / len(match_values) if match_values else 0.0

                spark_sim = _sparkline(sim_values)
                spark_match = _sparkline(match_values)
                spark_lat = _sparkline_latency(lat_values)

                last = traj_results[-1]
                if last.passed is True:
                    last_str = "[green]✓ PASS[/green]"
                elif last.passed is False:
                    last_str = "[red]✗ FAIL[/red]"
                else:
                    last_str = "[dim]--[/dim]"

                if pr >= 0.85:
                    pr_style = "green"
                elif pr >= 0.60:
                    pr_style = "yellow"
                else:
                    pr_style = "red"

                table.add_row(
                    tid,
                    str(runs),
                    Text(f"{pr:.1%}", style=pr_style),
                    spark_sim,
                    spark_match,
                    spark_lat,
                    f"{avg_sim:.3f}",
                    f"{avg_match:.3f}",
                    Text.from_markup(last_str),
                )

        self.console.print(table)

    def _render_top_regressions(self, results: List[EvalResult]) -> None:
        top = _top_regressing_prompts(results, top_n=5)

        table = Table(
            title="Top Regressing Trajectories",
            box=box.SIMPLE_HEAD,
            show_lines=False,
            expand=True,
        )
        table.add_column("Trajectory ID", style="cyan", no_wrap=True, max_width=40)
        table.add_column("Regressions", justify="right", width=13)
        table.add_column("Pass Rate", justify="right", width=10)
        table.add_column("Status", justify="center", width=10)

        if not top:
            table.add_row("[dim]No regressions detected[/dim]", "", "", "")
        else:
            for tid, reg_count, pr in top:
                if reg_count == 0:
                    status = "[green]Healthy[/green]"
                elif reg_count <= 2:
                    status = "[yellow]Flaky[/yellow]"
                else:
                    status = "[red]Regressing[/red]"

                if pr >= 0.85:
                    pr_style = "green"
                elif pr >= 0.60:
                    pr_style = "yellow"
                else:
                    pr_style = "red"

                table.add_row(
                    tid,
                    str(reg_count),
                    Text(f"{pr:.1%}", style=pr_style),
                    Text.from_markup(status),
                )

        self.console.print(table)

    def _render_metric_trends(self, results: List[EvalResult]) -> None:
        """Show run-level aggregate trend across all stored runs."""
        if not results:
            self.console.print(
                Panel(
                    "[dim]No results to trend.[/dim]",
                    title="Global Metric Trends",
                    box=box.ROUNDED,
                )
            )
            return

        # Group by run_id (sorted by first evaluated_at in that run)
        run_groups: Dict[str, List[EvalResult]] = defaultdict(list)
        for r in results:
            run_groups[r.run_id].append(r)

        # Sort runs by their earliest evaluated_at
        sorted_runs = sorted(
            run_groups.items(),
            key=lambda kv: min(r.evaluated_at for r in kv[1]),
        )

        run_ids = [rid for rid, _ in sorted_runs]
        avg_sims = [
            sum(r.avg_output_similarity for r in rs) / len(rs)
            for _, rs in sorted_runs
        ]
        avg_matches = [
            sum(r.action_match_rate for r in rs) / len(rs)
            for _, rs in sorted_runs
        ]
        avg_lats = [
            sum(r.avg_latency_delta_ms for r in rs) / len(rs)
            for _, rs in sorted_runs
        ]
        pass_rates = [_pass_rate(rs) for _, rs in sorted_runs]

        table = Table(
            title=f"Global Metric Trends Across {len(sorted_runs)} Run(s)",
            box=box.SIMPLE_HEAD,
            show_lines=False,
            expand=True,
        )
        table.add_column("Run ID", style="cyan", no_wrap=True, max_width=32)
        table.add_column("Results", justify="right", width=8)
        table.add_column("Pass Rate", justify="right", width=10)
        table.add_column("Avg Sim", justify="right", width=9)
        table.add_column("Avg Match", justify="right", width=10)
        table.add_column("Avg LatΔ ms", justify="right", width=11)

        for i, (run_id, run_results) in enumerate(sorted_runs):
            pr = pass_rates[i]
            if pr >= 0.85:
                pr_style = "green"
            elif pr >= 0.60:
                pr_style = "yellow"
            else:
                pr_style = "red"

            table.add_row(
                run_id,
                str(len(run_results)),
                Text(f"{pr:.1%}", style=pr_style),
                f"{avg_sims[i]:.3f}",
                f"{avg_matches[i]:.3f}",
                f"{avg_lats[i]:.1f}",
            )

        # Add sparkline summary row
        trend_text = Text()
        trend_text.append("Sparklines:  ", style="bold dim")
        trend_text.append("Sim  ", style="dim")
        trend_text.append(_sparkline(avg_sims), style="cyan")
        trend_text.append("   Match  ", style="dim")
        trend_text.append(_sparkline(avg_matches), style="green")
        trend_text.append("   LatΔ  ", style="dim")
        trend_text.append(_sparkline_latency(avg_lats), style="yellow")
        trend_text.append("   Pass  ", style="dim")
        trend_text.append(_sparkline(pass_rates), style="magenta")

        self.console.print(table)
        self.console.print(Panel(trend_text, box=box.ROUNDED, expand=True))


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def render_dashboard(
    store_dir: Path = DEFAULT_STORE_DIR,
    run_id: Optional[str] = None,
    console: Optional[Console] = None,
) -> None:
    """Render the quality dashboard to the terminal.

    Parameters
    ----------
    store_dir:
        Directory containing the results store.
    run_id:
        If provided, filter to a specific run.
    console:
        Rich Console to use.  A new one is created if not provided.
    """
    dashboard = Dashboard(store_dir=store_dir, console=console)
    dashboard.render(run_id=run_id)
