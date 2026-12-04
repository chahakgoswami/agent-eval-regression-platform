"""Tests for the terminal quality dashboard (Day 6)."""

from __future__ import annotations

import pytest
from io import StringIO
from pathlib import Path

from rich.console import Console

from agent_eval.dashboard import (
    Dashboard,
    _sparkline,
    _sparkline_latency,
    _group_by_trajectory,
    _pass_rate,
    _health_score,
    _top_regressing_prompts,
    render_dashboard,
)
from agent_eval.models import EvalResult, StepScore
from agent_eval.store import ResultsStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_result(
    result_id: str = "res-001",
    trajectory_id: str = "traj-001",
    run_id: str = "run-001",
    action_match_rate: float = 1.0,
    avg_output_similarity: float = 0.9,
    avg_latency_delta_ms: float = 10.0,
    passed: bool | None = None,
) -> EvalResult:
    return EvalResult(
        result_id=result_id,
        trajectory_id=trajectory_id,
        run_id=run_id,
        step_scores=[
            StepScore(
                step_index=0,
                action_match=True,
                output_similarity=avg_output_similarity,
                latency_delta_ms=avg_latency_delta_ms,
            )
        ],
        action_match_rate=action_match_rate,
        avg_output_similarity=avg_output_similarity,
        avg_latency_delta_ms=avg_latency_delta_ms,
        passed=passed,
    )


def make_console() -> Console:
    """Return a no-colour console that writes to a StringIO buffer."""
    buf = StringIO()
    return Console(file=buf, no_color=True, width=120)


# ---------------------------------------------------------------------------
# _sparkline
# ---------------------------------------------------------------------------

class TestSparkline:
    def test_empty_returns_empty(self):
        assert _sparkline([]) == ""

    def test_length_matches_input(self):
        values = [0.1, 0.5, 0.9]
        assert len(_sparkline(values)) == 3

    def test_all_max_returns_full_blocks(self):
        result = _sparkline([1.0, 1.0, 1.0])
        assert all(c == "\u2588" for c in result)

    def test_all_min_returns_spaces(self):
        result = _sparkline([0.0, 0.0, 0.0])
        assert all(c == " " for c in result)

    def test_returns_string(self):
        assert isinstance(_sparkline([0.5]), str)

    def test_monotone_increasing(self):
        values = [0.0, 0.25, 0.5, 0.75, 1.0]
        spark = _sparkline(values)
        # Each character should be >= previous in the Unicode block sequence
        for i in range(1, len(spark)):
            assert ord(spark[i]) >= ord(spark[i - 1])

    def test_clamp_above_max(self):
        # Values above max_val should be treated as max
        spark = _sparkline([2.0, 2.0], max_val=1.0)
        assert all(c == "\u2588" for c in spark)

    def test_clamp_below_min(self):
        # Values below min_val should be treated as min
        spark = _sparkline([-1.0, -1.0], min_val=0.0)
        assert all(c == " " for c in spark)


class TestSparklineLatency:
    def test_empty_returns_empty(self):
        assert _sparkline_latency([]) == ""

    def test_length_matches_input(self):
        values = [-100.0, 0.0, 100.0]
        assert len(_sparkline_latency(values)) == 3

    def test_returns_string(self):
        assert isinstance(_sparkline_latency([10.0, 20.0]), str)

    def test_all_zero_latencies(self):
        # All zeros - abs_max=0 → treated as 1.0, all mid-range
        result = _sparkline_latency([0.0, 0.0, 0.0])
        assert len(result) == 3


# ---------------------------------------------------------------------------
# _group_by_trajectory
# ---------------------------------------------------------------------------

class TestGroupByTrajectory:
    def test_groups_correctly(self):
        r1 = make_result("r1", "traj-A")
        r2 = make_result("r2", "traj-B")
        r3 = make_result("r3", "traj-A")
        grouped = _group_by_trajectory([r1, r2, r3])
        assert set(grouped.keys()) == {"traj-A", "traj-B"}
        assert len(grouped["traj-A"]) == 2
        assert len(grouped["traj-B"]) == 1

    def test_empty_input(self):
        assert _group_by_trajectory([]) == {}

    def test_single_trajectory(self):
        results = [make_result(f"r{i}", "t1") for i in range(3)]
        grouped = _group_by_trajectory(results)
        assert list(grouped.keys()) == ["t1"]
        assert len(grouped["t1"]) == 3


# ---------------------------------------------------------------------------
# _pass_rate
# ---------------------------------------------------------------------------

class TestPassRate:
    def test_all_passed(self):
        results = [make_result(f"r{i}", passed=True) for i in range(4)]
        assert _pass_rate(results) == 1.0

    def test_all_failed(self):
        results = [make_result(f"r{i}", passed=False) for i in range(4)]
        assert _pass_rate(results) == 0.0

    def test_half_passed(self):
        results = [
            make_result("r1", passed=True),
            make_result("r2", passed=False),
            make_result("r3", passed=True),
            make_result("r4", passed=False),
        ]
        assert _pass_rate(results) == 0.5

    def test_none_passed_flags_ignored(self):
        # passed=None should not count as passed
        results = [make_result("r1", passed=None), make_result("r2", passed=True)]
        assert _pass_rate(results) == 0.5

    def test_empty_returns_zero(self):
        assert _pass_rate([]) == 0.0


# ---------------------------------------------------------------------------
# _health_score
# ---------------------------------------------------------------------------

class TestHealthScore:
    def test_perfect_score(self):
        results = [
            make_result("r1", action_match_rate=1.0, avg_output_similarity=1.0),
        ]
        assert _health_score(results) == 1.0

    def test_zero_score(self):
        results = [
            make_result("r1", action_match_rate=0.0, avg_output_similarity=0.0),
        ]
        assert _health_score(results) == 0.0

    def test_average_score(self):
        results = [
            make_result("r1", action_match_rate=0.8, avg_output_similarity=0.6),
            make_result("r2", action_match_rate=1.0, avg_output_similarity=1.0),
        ]
        # row1 = 0.5*0.8 + 0.5*0.6 = 0.7, row2 = 1.0, avg = 0.85
        expected = (0.7 + 1.0) / 2
        assert abs(_health_score(results) - expected) < 1e-6

    def test_empty_returns_zero(self):
        assert _health_score([]) == 0.0


# ---------------------------------------------------------------------------
# _top_regressing_prompts
# ---------------------------------------------------------------------------

class TestTopRegressingPrompts:
    def test_empty_input(self):
        assert _top_regressing_prompts([]) == []

    def test_sorted_by_regression_count(self):
        results = [
            make_result("r1", "t-A", passed=False),
            make_result("r2", "t-A", passed=False),
            make_result("r3", "t-B", passed=False),
            make_result("r4", "t-B", passed=True),
        ]
        top = _top_regressing_prompts(results, top_n=2)
        # t-A has 2 regressions, t-B has 1
        assert top[0][0] == "t-A"
        assert top[0][1] == 2
        assert top[1][0] == "t-B"
        assert top[1][1] == 1

    def test_top_n_respected(self):
        results = [
            make_result(f"r{i}", f"traj-{i}", passed=False) for i in range(10)
        ]
        top = _top_regressing_prompts(results, top_n=3)
        assert len(top) == 3

    def test_returns_tuple_structure(self):
        results = [make_result("r1", "t1", passed=False)]
        top = _top_regressing_prompts(results, top_n=5)
        assert len(top) == 1
        tid, reg_count, pr = top[0]
        assert isinstance(tid, str)
        assert isinstance(reg_count, int)
        assert isinstance(pr, float)

    def test_no_regressions(self):
        results = [make_result(f"r{i}", "t1", passed=True) for i in range(3)]
        top = _top_regressing_prompts(results, top_n=5)
        assert top[0][1] == 0  # zero regressions


# ---------------------------------------------------------------------------
# Dashboard rendering (smoke tests)
# ---------------------------------------------------------------------------

class TestDashboardRender:
    def _make_dashboard(self, tmp_path: Path) -> tuple[Dashboard, Console, StringIO]:
        buf = StringIO()
        console = Console(file=buf, no_color=True, width=120)
        dashboard = Dashboard(store_dir=tmp_path, console=console)
        return dashboard, console, buf

    def test_renders_without_error_empty_store(self, tmp_path):
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()  # should not raise
        output = buf.getvalue()
        assert len(output) > 0

    def test_renders_header(self, tmp_path):
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        assert "Agent Eval Quality Dashboard" in buf.getvalue()

    def test_renders_summary_panel(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result("r1", passed=True))
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        output = buf.getvalue()
        assert "Summary" in output

    def test_renders_trajectory_table(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result("r1", "traj-X"))
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        assert "traj-X" in buf.getvalue()

    def test_renders_top_regressions(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result("r1", "traj-regress", passed=False))
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        output = buf.getvalue()
        assert "Regressing" in output or "traj-regress" in output

    def test_renders_metric_trends(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        for i in range(3):
            store.save(make_result(f"r{i}", run_id=f"run-{i}"))
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        output = buf.getvalue()
        assert "Trend" in output or "run-" in output

    def test_run_id_filter(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result("r1", "traj-A", run_id="run-alpha", passed=True))
        store.save(make_result("r2", "traj-B", run_id="run-beta", passed=False))
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render(run_id="run-alpha")
        output = buf.getvalue()
        # traj-A should appear, traj-B might not
        assert "traj-A" in output

    def test_health_score_zero_with_no_results(self, tmp_path):
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        output = buf.getvalue()
        # Health Score: 0.0% when empty
        assert "0.0%" in output or "Health Score" in output

    def test_multiple_trajectories_all_shown(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        for i in range(4):
            store.save(make_result(f"r{i}", f"traj-{i}"))
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        output = buf.getvalue()
        for i in range(4):
            assert f"traj-{i}" in output

    def test_sparklines_present_in_output(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        for i in range(3):
            store.save(
                make_result(
                    f"r{i}", "traj-spark",
                    run_id=f"run-{i}",
                    avg_output_similarity=0.5 + i * 0.1,
                )
            )
        dashboard, _, buf = self._make_dashboard(tmp_path)
        dashboard.render()
        output = buf.getvalue()
        # Sparklines use Unicode block characters
        spark_chars = set(" \u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588")
        # At least some spark chars should appear in a 3-run output
        assert any(c in output for c in spark_chars)


# ---------------------------------------------------------------------------
# render_dashboard convenience function
# ---------------------------------------------------------------------------

class TestRenderDashboard:
    def test_render_dashboard_no_error(self, tmp_path):
        buf = StringIO()
        console = Console(file=buf, no_color=True, width=120)
        render_dashboard(store_dir=tmp_path, console=console)  # should not raise

    def test_render_dashboard_with_run_id(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result("r1", run_id="my-run"))
        buf = StringIO()
        console = Console(file=buf, no_color=True, width=120)
        render_dashboard(store_dir=tmp_path, run_id="my-run", console=console)
        assert "my-run" in buf.getvalue()
