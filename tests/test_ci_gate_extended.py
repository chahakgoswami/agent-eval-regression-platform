"""Additional CI gate tests with fully mocked data (Day 7)."""

from __future__ import annotations

import io
import pytest

from agent_eval.ci_gate import (
    CIGate,
    GateThresholds,
    MetricViolation,
    RunGateOutcome,
    evaluate_result,
    run_gate_for_run,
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
    )


DEFAULT_THRESHOLDS = GateThresholds(
    min_action_match_rate=0.8,
    min_avg_output_similarity=0.7,
    max_avg_latency_delta_ms=500.0,
)


# ---------------------------------------------------------------------------
# evaluate_result with mocked boundary data
# ---------------------------------------------------------------------------

class TestEvaluateResultMocked:
    def test_exactly_at_action_threshold_passes(self):
        result = make_result(action_match_rate=0.8)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        assert detail.passed is True

    def test_just_below_action_threshold_fails(self):
        result = make_result(action_match_rate=0.799)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        assert detail.passed is False
        assert any(v.metric == "action_match_rate" for v in detail.violations)

    def test_exactly_at_similarity_threshold_passes(self):
        result = make_result(avg_output_similarity=0.7)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        assert detail.passed is True

    def test_just_below_similarity_threshold_fails(self):
        result = make_result(avg_output_similarity=0.699)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        assert detail.passed is False

    def test_exactly_at_latency_threshold_passes(self):
        result = make_result(avg_latency_delta_ms=500.0)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        assert detail.passed is True

    def test_just_above_latency_threshold_fails(self):
        result = make_result(avg_latency_delta_ms=500.1)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        assert detail.passed is False

    def test_negative_latency_always_passes_latency_check(self):
        """Faster than golden is never a latency violation."""
        result = make_result(avg_latency_delta_ms=-999.0)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        latency_violations = [v for v in detail.violations if v.metric == "avg_latency_delta_ms"]
        assert len(latency_violations) == 0

    def test_violation_actual_value_matches(self):
        result = make_result(action_match_rate=0.3)
        detail = evaluate_result(result, DEFAULT_THRESHOLDS)
        violation = next(v for v in detail.violations if v.metric == "action_match_rate")
        assert abs(violation.actual - 0.3) < 1e-6
        assert violation.threshold == 0.8


# ---------------------------------------------------------------------------
# CIGate with fully mocked confirm_fn
# ---------------------------------------------------------------------------

class TestCIGateMocked:
    def test_confirm_fn_called_with_summary_text(self, tmp_path):
        """The confirm_fn should receive a prompt string about the regression."""
        received_prompts = []

        def capture_confirm(prompt: str) -> bool:
            received_prompts.append(prompt)
            return True

        gate = CIGate(
            store_dir=tmp_path,
            thresholds=DEFAULT_THRESHOLDS,
            require_confirmation=True,
            confirm_fn=capture_confirm,
        )
        gate.evaluate_run(
            run_id="r",
            results=[make_result(action_match_rate=0.1)],
        )
        assert len(received_prompts) == 1
        assert "REGRESSION" in received_prompts[0].upper() or "regression" in received_prompts[0].lower()

    def test_multiple_failures_single_confirmation_prompt(self, tmp_path):
        """Only one confirm prompt regardless of how many failures."""
        call_count = [0]

        def counting_confirm(prompt: str) -> bool:
            call_count[0] += 1
            return True

        gate = CIGate(
            store_dir=tmp_path,
            thresholds=DEFAULT_THRESHOLDS,
            require_confirmation=True,
            confirm_fn=counting_confirm,
        )
        gate.evaluate_run(
            run_id="r",
            results=[
                make_result("r1", action_match_rate=0.0),
                make_result("r2", action_match_rate=0.0),
                make_result("r3", action_match_rate=0.0),
            ],
        )
        assert call_count[0] == 1

    def test_exit_code_on_all_pass_no_confirm_called(self, tmp_path):
        """confirm_fn should NOT be called when all results pass."""
        called = [False]

        def should_not_be_called(prompt: str) -> bool:
            called[0] = True
            return True

        gate = CIGate(
            store_dir=tmp_path,
            thresholds=DEFAULT_THRESHOLDS,
            require_confirmation=True,
            confirm_fn=should_not_be_called,
        )
        gate.evaluate_run(
            run_id="r",
            results=[make_result(action_match_rate=1.0, avg_output_similarity=0.9)],
        )
        assert called[0] is False

    def test_outcome_details_populated(self, tmp_path):
        gate = CIGate(
            store_dir=tmp_path,
            thresholds=DEFAULT_THRESHOLDS,
            require_confirmation=False,
        )
        results = [
            make_result("r1", action_match_rate=1.0),
            make_result("r2", action_match_rate=0.0),
        ]
        outcome = gate.evaluate_run(run_id="r", results=results)
        assert len(outcome.details) == 2
        passed_details = [d for d in outcome.details if d.passed]
        failed_details = [d for d in outcome.details if not d.passed]
        assert len(passed_details) == 1
        assert len(failed_details) == 1


# ---------------------------------------------------------------------------
# run_gate_for_run with mocked data
# ---------------------------------------------------------------------------

class TestRunGateForRunMocked:
    def test_summary_includes_total(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        for i in range(3):
            store.save(make_result(f"r{i}", run_id="r"))

        buf = io.StringIO()
        run_gate_for_run(
            run_id="r",
            store_dir=tmp_path,
            thresholds=DEFAULT_THRESHOLDS,
            require_confirmation=False,
            out=buf,
        )
        summary = buf.getvalue()
        assert "3" in summary  # total count

    def test_summary_includes_pass_fail_counts(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result("r1", run_id="r", action_match_rate=1.0))
        store.save(make_result("r2", run_id="r", action_match_rate=0.0))

        buf = io.StringIO()
        run_gate_for_run(
            run_id="r",
            store_dir=tmp_path,
            thresholds=DEFAULT_THRESHOLDS,
            require_confirmation=False,
            out=buf,
        )
        summary = buf.getvalue()
        assert "Passed" in summary or "passed" in summary
        assert "Failed" in summary or "failed" in summary

    def test_exit_0_when_empty_run(self, tmp_path):
        buf = io.StringIO()
        code = run_gate_for_run(
            run_id="empty",
            store_dir=tmp_path,
            require_confirmation=False,
            out=buf,
        )
        assert code == 0
