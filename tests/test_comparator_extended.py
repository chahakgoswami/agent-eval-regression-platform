"""Additional comparator tests with fully mocked data (Day 7)."""

from __future__ import annotations

import pytest

from agent_eval.comparator import (
    TrajectoryComparator,
    compare_trajectories,
    token_overlap_similarity,
)
from agent_eval.models import EvalResult, GoldenTrajectory, StepScore, TrajectoryStep
from agent_eval.store import ResultsStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_step(
    index: int = 0,
    action: str = "search",
    output: str = "some output",
    latency_ms: float = 100.0,
) -> TrajectoryStep:
    return TrajectoryStep(
        step_index=index,
        action=action,
        action_input={"q": "test"},
        output=output,
        latency_ms=latency_ms,
    )


def _make_trajectory(
    tid: str = "traj-gold",
    steps: list[TrajectoryStep] | None = None,
) -> GoldenTrajectory:
    if steps is None:
        steps = [
            _make_step(0, "search", "the quick brown fox", 100.0),
            _make_step(1, "summarize", "summary result here", 200.0),
        ]
    return GoldenTrajectory(
        trajectory_id=tid,
        task_description="Test task",
        prompt="Do the task",
        steps=steps,
    )


# ---------------------------------------------------------------------------
# Token overlap edge cases
# ---------------------------------------------------------------------------

class TestTokenOverlapEdgeCases:
    def test_single_token_match(self):
        assert token_overlap_similarity("hello", "hello") == 1.0

    def test_single_token_no_match(self):
        assert token_overlap_similarity("hello", "world") == 0.0

    def test_whitespace_only_strings_treated_as_empty(self):
        # Whitespace splits to empty set
        sim = token_overlap_similarity("   ", "   ")
        assert sim == 1.0  # Both empty token sets

    def test_repeated_tokens_treated_as_set(self):
        # Sets deduplicate; {the} vs {the} -> Jaccard 1.0
        assert token_overlap_similarity("the the the", "the") == 1.0


# ---------------------------------------------------------------------------
# compare_trajectories with mocked data
# ---------------------------------------------------------------------------

class TestCompareWithMockedData:
    def test_all_steps_mismatch(self):
        golden = _make_trajectory(
            steps=[
                _make_step(0, "search", "output A", 100.0),
                _make_step(1, "lookup", "output B", 200.0),
            ]
        )
        actual = _make_trajectory(
            tid="actual",
            steps=[
                _make_step(0, "respond", "totally different", 300.0),
                _make_step(1, "format", "nothing in common", 400.0),
            ],
        )
        result = compare_trajectories(golden, actual, run_id="mock-run")
        assert result.action_match_rate == 0.0
        assert result.avg_output_similarity < 1.0

    def test_latency_aggregation(self):
        golden = _make_trajectory(
            steps=[
                _make_step(0, "search", "x", 100.0),
                _make_step(1, "search", "y", 200.0),
            ]
        )
        actual = _make_trajectory(
            tid="actual",
            steps=[
                _make_step(0, "search", "x", 150.0),  # +50
                _make_step(1, "search", "y", 300.0),  # +100
            ],
        )
        result = compare_trajectories(golden, actual)
        # Average latency delta = (50 + 100) / 2 = 75
        assert abs(result.avg_latency_delta_ms - 75.0) < 1e-3

    def test_one_step_golden_many_actual(self):
        """Only the first step should be scored."""
        golden = _make_trajectory(steps=[_make_step(0, "search", "result", 100.0)])
        actual = _make_trajectory(
            tid="act",
            steps=[
                _make_step(0, "search", "result", 100.0),
                _make_step(1, "lookup", "extra", 50.0),
                _make_step(2, "respond", "more", 20.0),
            ],
        )
        result = compare_trajectories(golden, actual)
        assert len(result.step_scores) == 1
        assert result.step_scores[0].action_match is True

    def test_metadata_golden_actual_ids(self):
        golden = _make_trajectory(tid="my-gold")
        actual = _make_trajectory(tid="my-actual")
        result = compare_trajectories(golden, actual)
        assert result.metadata["golden_id"] == "my-gold"
        assert result.metadata["actual_id"] == "my-actual"

    def test_extra_metadata_merged(self):
        golden = _make_trajectory()
        actual = _make_trajectory(tid="act")
        result = compare_trajectories(
            golden, actual, metadata={"env": "test", "ci": True}
        )
        assert result.metadata["env"] == "test"
        assert result.metadata["ci"] is True


# ---------------------------------------------------------------------------
# TrajectoryComparator with mocked data
# ---------------------------------------------------------------------------

class TestComparatorWithMockedData:
    def test_compare_and_save_then_load(self, tmp_path):
        comparator = TrajectoryComparator(store_dir=tmp_path)
        golden = _make_trajectory()
        actual = _make_trajectory(tid="act")
        result = comparator.compare_and_save(golden, actual, run_id="r1")

        store = ResultsStore(store_dir=tmp_path)
        loaded = store.load(result.result_id)
        assert loaded.trajectory_id == golden.trajectory_id
        assert loaded.run_id == "r1"

    def test_compare_many_different_run_ids(self, tmp_path):
        comparator = TrajectoryComparator(store_dir=tmp_path)
        pairs = [
            (_make_trajectory(tid=f"g{i}"), _make_trajectory(tid=f"a{i}"))
            for i in range(5)
        ]
        results_a = comparator.compare_many_and_save(pairs, run_id="run-A")
        results_b = comparator.compare_many_and_save(pairs, run_id="run-B")
        assert all(r.run_id == "run-A" for r in results_a)
        assert all(r.run_id == "run-B" for r in results_b)

    def test_all_results_persisted(self, tmp_path):
        comparator = TrajectoryComparator(store_dir=tmp_path)
        pairs = [
            (_make_trajectory(tid=f"g{i}"), _make_trajectory(tid=f"a{i}"))
            for i in range(4)
        ]
        comparator.compare_many_and_save(pairs, run_id="r")
        store = ResultsStore(store_dir=tmp_path)
        assert len(store.list_all()) == 4
