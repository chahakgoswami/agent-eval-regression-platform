"""Tests for the unified eval CLI (Day 7)."""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_eval.cli import build_parser, main
from agent_eval.models import GoldenTrajectory, TrajectoryStep, EvalResult, StepScore
from agent_eval.runner import MockAgentRunner
from agent_eval.store import TrajectoryStore, ResultsStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_golden(tmp_path: Path, tid: str = "gold-001") -> GoldenTrajectory:
    """Record a golden trajectory into a tmp store and return it."""
    store = TrajectoryStore(store_dir=tmp_path)
    runner = MockAgentRunner(seed=0)
    traj = runner.run(
        trajectory_id=tid,
        task_description="CLI test task",
        prompt="Find the answer step by step.",
        num_steps=2,
    )
    store.save(traj)
    return traj


def make_result(
    result_id: str = "res-001",
    trajectory_id: str = "gold-001",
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


# ---------------------------------------------------------------------------
# Parser smoke tests
# ---------------------------------------------------------------------------

class TestBuildParser:
    def test_parser_created(self):
        parser = build_parser()
        assert parser is not None

    def test_version_subcommand_exists(self):
        parser = build_parser()
        args = parser.parse_args(["version"])
        assert args.command == "version"

    def test_record_subcommand_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["record"])
        assert args.command == "record"
        assert args.num_steps == 3
        assert args.seed == 42

    def test_run_subcommand_defaults(self):
        parser = build_parser()
        args = parser.parse_args(["run"])
        assert args.command == "run"
        assert args.noise is False

    def test_gate_subcommand_requires_run_id(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["gate"])

    def test_gate_subcommand_parses(self):
        parser = build_parser()
        args = parser.parse_args(["gate", "--run-id", "my-run", "--no-confirm"])
        assert args.run_id == "my-run"
        assert args.no_confirm is True

    def test_mutate_subcommand_requires_trajectory_id(self):
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["mutate"])

    def test_mutate_subcommand_parses(self):
        parser = build_parser()
        args = parser.parse_args(["mutate", "my-traj"])
        assert args.trajectory_id == "my-traj"

    def test_dashboard_subcommand_exists(self):
        parser = build_parser()
        args = parser.parse_args(["dashboard"])
        assert args.command == "dashboard"

    def test_dashboard_run_id_flag(self):
        parser = build_parser()
        args = parser.parse_args(["dashboard", "--run-id", "abc"])
        assert args.run_id == "abc"

    def test_list_subcommand_exists(self):
        parser = build_parser()
        args = parser.parse_args(["list"])
        assert args.command == "list"

    def test_no_subcommand_returns_0(self, capsys):
        exit_code = main([])
        assert exit_code == 0


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------

class TestCmdVersion:
    def test_version_prints_version(self, capsys):
        exit_code = main(["version"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "agent-eval" in captured.out
        assert "0.1.0" in captured.out


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------

class TestCmdRecord:
    def test_record_creates_trajectory(self, tmp_path):
        exit_code = main([
            "--store-dir", str(tmp_path),
            "record",
            "--trajectory-id", "test-traj",
            "--prompt", "Do the thing.",
            "--num-steps", "2",
        ])
        assert exit_code == 0
        store = TrajectoryStore(store_dir=tmp_path)
        assert store.exists("test-traj")

    def test_record_correct_step_count(self, tmp_path):
        main([
            "--store-dir", str(tmp_path),
            "record",
            "--trajectory-id", "step-traj",
            "--prompt", "Some prompt.",
            "--num-steps", "4",
        ])
        store = TrajectoryStore(store_dir=tmp_path)
        traj = store.load("step-traj")
        assert len(traj.steps) == 4

    def test_record_deterministic_with_seed(self, tmp_path):
        main([
            "--store-dir", str(tmp_path),
            "record",
            "--trajectory-id", "det-traj",
            "--prompt", "Deterministic prompt.",
            "--seed", "99",
        ])
        store = TrajectoryStore(store_dir=tmp_path)
        traj = store.load("det-traj")
        # Second record with same seed should produce same first step action
        runner = MockAgentRunner(seed=99)
        t2 = runner.run(
            trajectory_id="x",
            task_description="Demo task",
            prompt="Deterministic prompt.",
            num_steps=3,
        )
        assert traj.steps[0].action == t2.steps[0].action

    def test_record_prints_confirmation(self, tmp_path, capsys):
        main([
            "--store-dir", str(tmp_path),
            "record",
            "--trajectory-id", "print-traj",
            "--prompt", "Some prompt.",
        ])
        out = capsys.readouterr().out
        assert "print-traj" in out
        assert "Recorded" in out


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

class TestCmdRun:
    def test_run_no_goldens_exits_0(self, tmp_path, capsys):
        exit_code = main(["--store-dir", str(tmp_path), "run"])
        assert exit_code == 0
        assert "No golden" in capsys.readouterr().out

    def test_run_with_goldens_saves_results(self, tmp_path):
        make_golden(tmp_path, "g1")
        exit_code = main([
            "--store-dir", str(tmp_path),
            "run",
            "--run-id", "my-run-001",
        ])
        assert exit_code == 0
        results_store = ResultsStore(store_dir=tmp_path)
        results = results_store.list_for_run("my-run-001")
        assert len(results) == 1

    def test_run_single_trajectory(self, tmp_path):
        make_golden(tmp_path, "single")
        make_golden(tmp_path, "other")
        exit_code = main([
            "--store-dir", str(tmp_path),
            "run",
            "--trajectory-id", "single",
            "--run-id", "single-run",
        ])
        assert exit_code == 0
        results_store = ResultsStore(store_dir=tmp_path)
        results = results_store.list_for_run("single-run")
        assert len(results) == 1
        assert results[0].trajectory_id == "single"

    def test_run_missing_trajectory_exits_1(self, tmp_path, capsys):
        exit_code = main([
            "--store-dir", str(tmp_path),
            "run",
            "--trajectory-id", "nonexistent",
        ])
        assert exit_code == 1

    def test_run_prints_run_id(self, tmp_path, capsys):
        make_golden(tmp_path)
        main([
            "--store-dir", str(tmp_path),
            "run",
            "--run-id", "printed-run",
        ])
        out = capsys.readouterr().out
        assert "printed-run" in out


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------

class TestCmdGate:
    def test_gate_pass_exits_0(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result(run_id="run-pass", action_match_rate=1.0))
        exit_code = main([
            "--store-dir", str(tmp_path),
            "gate",
            "--run-id", "run-pass",
            "--no-confirm",
        ])
        assert exit_code == 0

    def test_gate_fail_exits_1(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result(run_id="run-fail", action_match_rate=0.0))
        exit_code = main([
            "--store-dir", str(tmp_path),
            "gate",
            "--run-id", "run-fail",
            "--no-confirm",
        ])
        assert exit_code == 1

    def test_gate_no_results_exits_0(self, tmp_path):
        exit_code = main([
            "--store-dir", str(tmp_path),
            "gate",
            "--run-id", "nonexistent-run",
            "--no-confirm",
        ])
        assert exit_code == 0

    def test_gate_prints_summary(self, tmp_path, capsys):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result(run_id="r"))
        main([
            "--store-dir", str(tmp_path),
            "gate",
            "--run-id", "r",
            "--no-confirm",
        ])
        out = capsys.readouterr().out
        assert "CI Gate Summary" in out

    def test_gate_custom_thresholds(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        # Result with 0.5 action_match_rate
        store.save(make_result(run_id="r", action_match_rate=0.5))
        # With very low threshold, should pass
        exit_code = main([
            "--store-dir", str(tmp_path),
            "gate",
            "--run-id", "r",
            "--no-confirm",
            "--min-action-match-rate", "0.0",
            "--min-avg-output-similarity", "0.0",
        ])
        assert exit_code == 0


# ---------------------------------------------------------------------------
# mutate
# ---------------------------------------------------------------------------

class TestCmdMutate:
    def test_mutate_missing_trajectory_exits_1(self, tmp_path):
        exit_code = main([
            "--store-dir", str(tmp_path),
            "mutate",
            "nonexistent-traj",
        ])
        assert exit_code == 1

    def test_mutate_runs_and_prints_report(self, tmp_path, capsys):
        make_golden(tmp_path, "mut-gold")
        exit_code = main([
            "--store-dir", str(tmp_path),
            "mutate",
            "mut-gold",
            "--no-save",
            "--min-action-match-rate", "0.0",
            "--min-avg-output-similarity", "0.0",
        ])
        out = capsys.readouterr().out
        assert "Mutation Test Report" in out
        assert "mut-gold" in out
        # With loose thresholds, all pass => exit 0
        assert exit_code == 0

    def test_mutate_strict_thresholds_exits_1(self, tmp_path):
        make_golden(tmp_path, "strict-gold")
        exit_code = main([
            "--store-dir", str(tmp_path),
            "mutate",
            "strict-gold",
            "--no-save",
            "--min-action-match-rate", "1.0",
            "--min-avg-output-similarity", "1.0",
        ])
        # At least one mutation should cause a regression
        assert exit_code == 1

    def test_mutate_saves_results_by_default(self, tmp_path):
        make_golden(tmp_path, "save-gold")
        main([
            "--store-dir", str(tmp_path),
            "mutate",
            "save-gold",
            "--min-action-match-rate", "0.0",
            "--min-avg-output-similarity", "0.0",
        ])
        results_store = ResultsStore(store_dir=tmp_path)
        # 1 paraphrase + 3 truncations + 3 adversarial = 7 mutations
        assert len(results_store.list_all()) == 7

    def test_mutate_no_save_flag(self, tmp_path):
        make_golden(tmp_path, "nosave-gold")
        main([
            "--store-dir", str(tmp_path),
            "mutate",
            "nosave-gold",
            "--no-save",
        ])
        results_store = ResultsStore(store_dir=tmp_path)
        assert len(results_store.list_all()) == 0


# ---------------------------------------------------------------------------
# dashboard
# ---------------------------------------------------------------------------

class TestCmdDashboard:
    def test_dashboard_runs_without_error(self, tmp_path):
        exit_code = main(["--store-dir", str(tmp_path), "dashboard"])
        assert exit_code == 0

    def test_dashboard_with_results(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result(run_id="dash-run", trajectory_id="traj-dash"))
        exit_code = main([
            "--store-dir", str(tmp_path),
            "dashboard",
        ])
        assert exit_code == 0

    def test_dashboard_run_id_filter(self, tmp_path):
        store = ResultsStore(store_dir=tmp_path)
        store.save(make_result(result_id="r1", run_id="run-A"))
        store.save(make_result(result_id="r2", run_id="run-B"))
        exit_code = main([
            "--store-dir", str(tmp_path),
            "dashboard",
            "--run-id", "run-A",
        ])
        assert exit_code == 0


# ---------------------------------------------------------------------------
# list / show / delete (regression from Day 1)
# ---------------------------------------------------------------------------

class TestCmdListShowDelete:
    def test_list_empty(self, tmp_path, capsys):
        exit_code = main(["--store-dir", str(tmp_path), "list"])
        assert exit_code == 0
        assert "No golden" in capsys.readouterr().out

    def test_list_shows_trajectories(self, tmp_path, capsys):
        make_golden(tmp_path, "shown-traj")
        main(["--store-dir", str(tmp_path), "list"])
        assert "shown-traj" in capsys.readouterr().out

    def test_show_prints_json(self, tmp_path, capsys):
        make_golden(tmp_path, "show-me")
        exit_code = main(["--store-dir", str(tmp_path), "show", "show-me"])
        assert exit_code == 0
        out = capsys.readouterr().out
        data = json.loads(out)
        assert data["trajectory_id"] == "show-me"

    def test_show_missing_exits_1(self, tmp_path):
        exit_code = main(["--store-dir", str(tmp_path), "show", "ghost"])
        assert exit_code == 1

    def test_delete_removes_trajectory(self, tmp_path):
        make_golden(tmp_path, "del-me")
        exit_code = main(["--store-dir", str(tmp_path), "delete", "del-me"])
        assert exit_code == 0
        store = TrajectoryStore(store_dir=tmp_path)
        assert not store.exists("del-me")

    def test_delete_missing_exits_1(self, tmp_path):
        exit_code = main(["--store-dir", str(tmp_path), "delete", "ghost"])
        assert exit_code == 1


# ---------------------------------------------------------------------------
# End-to-end flow: record -> run -> gate -> dashboard
# ---------------------------------------------------------------------------

class TestEndToEndFlow:
    def test_full_pipeline(self, tmp_path):
        """Record a golden, run against it, gate the results, show dashboard."""
        # 1. Record
        rc = main([
            "--store-dir", str(tmp_path),
            "record",
            "--trajectory-id", "e2e-golden",
            "--prompt", "Solve this end-to-end test.",
            "--num-steps", "2",
            "--seed", "42",
        ])
        assert rc == 0

        # 2. Run
        rc = main([
            "--store-dir", str(tmp_path),
            "run",
            "--run-id", "e2e-run",
            "--seed", "42",
        ])
        assert rc == 0

        # 3. Gate (no confirm, loose thresholds)
        rc = main([
            "--store-dir", str(tmp_path),
            "gate",
            "--run-id", "e2e-run",
            "--no-confirm",
            "--min-action-match-rate", "0.0",
            "--min-avg-output-similarity", "0.0",
        ])
        assert rc == 0

        # 4. Dashboard
        rc = main(["--store-dir", str(tmp_path), "dashboard"])
        assert rc == 0

        # Verify results exist
        results_store = ResultsStore(store_dir=tmp_path)
        results = results_store.list_for_run("e2e-run")
        assert len(results) == 1
        assert results[0].trajectory_id == "e2e-golden"
