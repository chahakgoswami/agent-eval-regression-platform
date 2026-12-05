"""CLI entry point for the Agent Eval and Regression Platform.

Subcommands:
  record     - Record a golden trajectory using the mock runner
  run        - Run actual trajectories against stored goldens and compare
  gate       - Apply CI gate thresholds to a run's eval results
  mutate     - Run prompt mutation tests against a golden trajectory
  dashboard  - Render the terminal quality dashboard
  list       - List all stored golden trajectories
  show       - Show details of a golden trajectory
  delete     - Delete a golden trajectory
  version    - Print version and exit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from agent_eval import __version__
from agent_eval.store import TrajectoryStore, ResultsStore, DEFAULT_STORE_DIR


# ---------------------------------------------------------------------------
# record subcommand
# ---------------------------------------------------------------------------

def cmd_record(args: argparse.Namespace) -> int:
    """Record a golden trajectory using the mock runner and persist it."""
    from agent_eval.runner import MockAgentRunner

    runner = MockAgentRunner(seed=args.seed)
    trajectory = runner.run(
        trajectory_id=args.trajectory_id,
        task_description=args.task_description,
        prompt=args.prompt,
        num_steps=args.num_steps,
        tags=args.tags or [],
    )

    store = TrajectoryStore(store_dir=Path(args.store_dir))
    path = store.save(trajectory)
    print(f"Recorded golden trajectory '{args.trajectory_id}' -> {path}")
    print(f"  Steps    : {len(trajectory.steps)}")
    print(f"  Prompt   : {args.prompt[:60]}{'...' if len(args.prompt) > 60 else ''}")
    return 0


# ---------------------------------------------------------------------------
# run subcommand
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    """Run actual trajectories against stored goldens and compare."""
    from agent_eval.runner import MockAgentRunner
    from agent_eval.comparator import TrajectoryComparator

    store = TrajectoryStore(store_dir=Path(args.store_dir))
    comparator = TrajectoryComparator(store_dir=Path(args.store_dir))
    runner = MockAgentRunner(seed=args.seed)

    # Determine which trajectories to run against
    if args.trajectory_id:
        try:
            goldens = [store.load(args.trajectory_id)]
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        goldens = store.list_all()
        if not goldens:
            print("No golden trajectories found in store.")
            return 0

    run_id = args.run_id or f"run-{__import__('uuid').uuid4().hex[:8]}"
    print(f"Run ID: {run_id}")
    print(f"Evaluating {len(goldens)} trajectory/trajectories...")
    print()

    for golden in goldens:
        actual = runner.run_from_golden(golden, run_id=run_id, noise=args.noise)
        result = comparator.compare_and_save(golden, actual, run_id=run_id)
        status = "PASS" if result.action_match_rate >= 0.8 else "FAIL"
        print(
            f"  [{status}] {golden.trajectory_id}  "
            f"match={result.action_match_rate:.2f}  "
            f"sim={result.avg_output_similarity:.2f}  "
            f"latΔ={result.avg_latency_delta_ms:.1f}ms"
        )

    print()
    print(f"Results saved. Use `agent-eval gate --run-id {run_id}` to apply CI thresholds.")
    return 0


# ---------------------------------------------------------------------------
# gate subcommand
# ---------------------------------------------------------------------------

def cmd_gate(args: argparse.Namespace) -> int:
    """Apply CI gate thresholds to a run's eval results."""
    from agent_eval.ci_gate import CIGate, GateThresholds, run_gate_for_run

    thresholds = GateThresholds(
        min_action_match_rate=args.min_action_match_rate,
        min_avg_output_similarity=args.min_avg_output_similarity,
        max_avg_latency_delta_ms=(
            args.max_avg_latency_delta_ms
            if args.max_avg_latency_delta_ms is not None
            else None
        ),
    )

    # In non-interactive (--no-confirm) mode, skip the HITL prompt
    require_confirmation = not args.no_confirm

    exit_code = run_gate_for_run(
        run_id=args.run_id,
        store_dir=Path(args.store_dir),
        thresholds=thresholds,
        require_confirmation=require_confirmation,
        out=sys.stdout,
    )
    return exit_code


# ---------------------------------------------------------------------------
# mutate subcommand
# ---------------------------------------------------------------------------

def cmd_mutate(args: argparse.Namespace) -> int:
    """Run prompt mutation tests against a golden trajectory."""
    from agent_eval.mutator import PromptMutationTester, PromptMutationGenerator
    from agent_eval.runner import MockAgentRunner
    from agent_eval.ci_gate import GateThresholds

    store = TrajectoryStore(store_dir=Path(args.store_dir))
    try:
        golden = store.load(args.trajectory_id)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    thresholds = GateThresholds(
        min_action_match_rate=args.min_action_match_rate,
        min_avg_output_similarity=args.min_avg_output_similarity,
        max_avg_latency_delta_ms=None,
    )

    gen = PromptMutationGenerator(
        truncation_fractions=[0.75, 0.5, 0.25],
        adversarial_count=3,
        include_paraphrase=True,
    )
    runner = MockAgentRunner(seed=args.seed)
    tester = PromptMutationTester(
        store_dir=Path(args.store_dir),
        runner=runner,
        thresholds=thresholds,
        generator=gen,
        save_results=not args.no_save,
    )

    run_id = args.run_id or f"mutate-{__import__('uuid').uuid4().hex[:8]}"
    report = tester.test_golden(golden, run_id=run_id)

    print(f"Mutation Test Report for trajectory '{golden.trajectory_id}'")
    print(f"  Run ID       : {report.run_id}")
    print(f"  Total        : {report.total}")
    print(f"  Regressions  : {report.regression_count}")
    print(f"  Pass Rate    : {(1 - report.regression_rate):.1%}")
    print()

    for r in report.results:
        status = "REGRESS" if r.is_regression else "PASS"
        print(
            f"  [{status}] {r.mutation.mutation_type:<12} "
            f"match={r.eval_result.action_match_rate:.2f}  "
            f"sim={r.eval_result.avg_output_similarity:.2f}"
        )
        for v in r.violations:
            print(f"            ✗ {v}")

    if report.regression_count > 0:
        return 1
    return 0


# ---------------------------------------------------------------------------
# dashboard subcommand
# ---------------------------------------------------------------------------

def cmd_dashboard(args: argparse.Namespace) -> int:
    """Render the terminal quality dashboard."""
    from agent_eval.dashboard import render_dashboard

    render_dashboard(
        store_dir=Path(args.store_dir),
        run_id=args.run_id if hasattr(args, 'run_id') and args.run_id else None,
    )
    return 0


# ---------------------------------------------------------------------------
# list / show / delete subcommands (kept from Day 1)
# ---------------------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> int:
    """List all stored golden trajectories."""
    store = TrajectoryStore(store_dir=Path(args.store_dir))
    trajectories = store.list_all()
    if not trajectories:
        print("No golden trajectories found.")
        return 0
    print(f"{'ID':<36}  {'Task':<40}  {'Steps':>5}  Created")
    print("-" * 100)
    for t in trajectories:
        print(
            f"{t.trajectory_id:<36}  "
            f"{t.task_description[:40]:<40}  "
            f"{len(t.steps):>5}  "
            f"{t.created_at.strftime('%Y-%m-%d %H:%M')}"
        )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    """Show details of a golden trajectory."""
    store = TrajectoryStore(store_dir=Path(args.store_dir))
    try:
        trajectory = store.load(args.trajectory_id)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(json.loads(trajectory.model_dump_json()), indent=2))
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    """Delete a golden trajectory."""
    store = TrajectoryStore(store_dir=Path(args.store_dir))
    deleted = store.delete(args.trajectory_id)
    if deleted:
        print(f"Deleted trajectory '{args.trajectory_id}'.")
        return 0
    print(f"Trajectory '{args.trajectory_id}' not found.", file=sys.stderr)
    return 1


def cmd_version(args: argparse.Namespace) -> int:  # noqa: ARG001
    """Print the version."""
    print(f"agent-eval {__version__}")
    return 0


# ---------------------------------------------------------------------------
# Parser builder
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-eval",
        description="Agent Eval and Regression Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  agent-eval record --trajectory-id demo-001 "
            "--prompt 'Find the answer.' --num-steps 3\n"
            "  agent-eval run --run-id my-run-001\n"
            "  agent-eval gate --run-id my-run-001 --no-confirm\n"
            "  agent-eval mutate demo-001\n"
            "  agent-eval dashboard\n"
        ),
    )
    parser.add_argument(
        "--store-dir",
        default=str(DEFAULT_STORE_DIR),
        help="Path to the local store directory (default: .agent_eval_store)",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ----- version -----
    subparsers.add_parser("version", help="Show version and exit")

    # ----- record -----
    record_p = subparsers.add_parser(
        "record",
        help="Record a golden trajectory using the mock runner",
    )
    record_p.add_argument(
        "--trajectory-id",
        dest="trajectory_id",
        default="golden-001",
        help="Unique ID for the trajectory (default: golden-001)",
    )
    record_p.add_argument(
        "--task-description",
        dest="task_description",
        default="Demo task",
        help="Human-readable task description",
    )
    record_p.add_argument(
        "--prompt",
        default="Please search and find the best answer step by step.",
        help="Agent prompt",
    )
    record_p.add_argument(
        "--num-steps",
        dest="num_steps",
        type=int,
        default=3,
        help="Number of steps to generate (default: 3)",
    )
    record_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation (default: 42)",
    )
    record_p.add_argument(
        "--tags",
        nargs="*",
        default=[],
        help="Optional tags (space-separated)",
    )

    # ----- run -----
    run_p = subparsers.add_parser(
        "run",
        help="Run actual trajectories against stored goldens and compare",
    )
    run_p.add_argument(
        "--trajectory-id",
        dest="trajectory_id",
        default=None,
        help="Run against a single trajectory ID (default: all stored)",
    )
    run_p.add_argument(
        "--run-id",
        dest="run_id",
        default=None,
        help="Run identifier (auto-generated if omitted)",
    )
    run_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Runner seed (default: 42)",
    )
    run_p.add_argument(
        "--noise",
        action="store_true",
        default=False,
        help="Inject noise into the actual run to simulate drift",
    )

    # ----- gate -----
    gate_p = subparsers.add_parser(
        "gate",
        help="Apply CI gate thresholds to a run's eval results",
    )
    gate_p.add_argument(
        "--run-id",
        dest="run_id",
        required=True,
        help="Run ID to evaluate",
    )
    gate_p.add_argument(
        "--min-action-match-rate",
        dest="min_action_match_rate",
        type=float,
        default=0.8,
        help="Minimum action match rate threshold (default: 0.8)",
    )
    gate_p.add_argument(
        "--min-avg-output-similarity",
        dest="min_avg_output_similarity",
        type=float,
        default=0.7,
        help="Minimum average output similarity threshold (default: 0.7)",
    )
    gate_p.add_argument(
        "--max-avg-latency-delta-ms",
        dest="max_avg_latency_delta_ms",
        type=float,
        default=None,
        help="Maximum average latency delta in ms (default: disabled)",
    )
    gate_p.add_argument(
        "--no-confirm",
        dest="no_confirm",
        action="store_true",
        default=False,
        help="Skip human-in-the-loop confirmation (CI/automated mode)",
    )

    # ----- mutate -----
    mutate_p = subparsers.add_parser(
        "mutate",
        help="Run prompt mutation tests against a golden trajectory",
    )
    mutate_p.add_argument(
        "trajectory_id",
        help="Trajectory ID to run mutation tests against",
    )
    mutate_p.add_argument(
        "--run-id",
        dest="run_id",
        default=None,
        help="Run identifier (auto-generated if omitted)",
    )
    mutate_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Runner seed (default: 42)",
    )
    mutate_p.add_argument(
        "--min-action-match-rate",
        dest="min_action_match_rate",
        type=float,
        default=0.8,
        help="Minimum action match rate threshold (default: 0.8)",
    )
    mutate_p.add_argument(
        "--min-avg-output-similarity",
        dest="min_avg_output_similarity",
        type=float,
        default=0.7,
        help="Minimum average output similarity threshold (default: 0.7)",
    )
    mutate_p.add_argument(
        "--no-save",
        dest="no_save",
        action="store_true",
        default=False,
        help="Do not persist mutation eval results to the store",
    )

    # ----- dashboard -----
    dash_p = subparsers.add_parser(
        "dashboard",
        help="Render the terminal quality dashboard",
    )
    dash_p.add_argument(
        "--run-id",
        dest="run_id",
        default=None,
        help="Filter dashboard to a specific run ID",
    )

    # ----- list -----
    subparsers.add_parser(
        "list",
        help="List all stored golden trajectories",
    )

    # ----- show -----
    show_p = subparsers.add_parser(
        "show",
        help="Show details of a golden trajectory as JSON",
    )
    show_p.add_argument("trajectory_id", help="Trajectory ID to display")

    # ----- delete -----
    delete_p = subparsers.add_parser(
        "delete",
        help="Delete a golden trajectory",
    )
    delete_p.add_argument("trajectory_id", help="Trajectory ID to delete")

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    dispatch = {
        "version": cmd_version,
        "record": cmd_record,
        "run": cmd_run,
        "gate": cmd_gate,
        "mutate": cmd_mutate,
        "dashboard": cmd_dashboard,
        "list": cmd_list,
        "show": cmd_show,
        "delete": cmd_delete,
    }

    if args.command is None:
        parser.print_help()
        return 0

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        return 1

    return handler(args)


if __name__ == "__main__":
    sys.exit(main())
