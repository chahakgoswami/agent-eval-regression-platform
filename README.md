# Agent Eval and Regression Platform

A complete golden-trajectory evaluation platform that lets you ship AI agents like production software. Record reference ("golden") trajectories, run your agent against them on every commit, compare step-by-step with action-match / token-overlap / latency metrics, gate the CI pipeline on configurable thresholds, test prompt robustness with automated mutation, and inspect health trends on a Rich terminal dashboard — all stored locally as JSON with zero external dependencies beyond Pydantic and Rich.

---

## Features

- **Golden trajectory recording** — capture deterministic multi-step agent runs as JSON reference files using a seeded mock runner
- **Step-level diffing** — compare actual vs golden trajectories on action match (exact), output similarity (Jaccard token overlap), and latency delta
- **CI gate with HITL** — configurable pass/fail thresholds per metric; prompts a human for confirmation before marking a regression, then exits non-zero for GitHub Actions
- **Prompt mutation testing** — automatically generate paraphrase, truncation, and adversarial-injection variants of any prompt and flag which ones cause regressions
- **Rich terminal dashboard** — per-trajectory pass rates, Unicode sparkline trends across runs, top-regressing trajectories, and an overall health score
- **Fully local store** — trajectories and eval results live as JSON files; no database, no cloud, no network
- **Unified CLI** — single `agent-eval` entry point with `record`, `run`, `gate`, `mutate`, `dashboard`, `list`, `show`, and `delete` subcommands
- **Comprehensive test suite** — pytest coverage for every module with fully mocked data

---

## Architecture

```mermaid
flowchart TD
    A["CLI<br/>record / run / gate<br/>mutate / dashboard"] --> B["Mock Agent Runner<br/>seeded deterministic LLM"]
    A --> C["Trajectory Store<br/>golden JSON files"]
    B --> D["Trajectory Comparator<br/>action match, token overlap,<br/>latency delta"]
    C --> D
    D --> E["Results Store<br/>EvalResult JSON files"]
    E --> F["CI Gate<br/>thresholds + HITL confirm"]
    E --> G["Prompt Mutator<br/>paraphrase / truncation<br/>adversarial injection"]
    E --> H["Dashboard<br/>sparklines, health score,<br/>top regressions"]
    F --> I["Exit Code<br/>0 pass / 1 regression<br/>2 denied"]
    G --> D
    classDef inputStyle fill:#FFD966,stroke:#333,color:#000;
    classDef coreStyle fill:#6FA8DC,stroke:#333,color:#000;
    classDef dataStyle fill:#93C47D,stroke:#333,color:#000;
    classDef outputStyle fill:#E06666,stroke:#333,color:#fff;
    classDef sideStyle fill:#C9A0DC,stroke:#333,color:#000;
    class A inputStyle;
    class B,D,F,G coreStyle;
    class C,E dataStyle;
    class I outputStyle;
    class H sideStyle;
```

---

## Installation

**Requirements:** Python 3.10+

```bash
# Clone the repo
git clone <repo-url>
cd agent-eval

# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Or install runtime dependencies only
pip install -r requirements.txt
```

---

## Usage

### Quick demo with the included fixture

```bash
# 1. Copy the sample golden trajectory into the store
mkdir -p .agent_eval_store/golden
cp fixtures/golden_demo.json .agent_eval_store/golden/demo-golden-001.json

# 2. Run the agent against the golden and compare
agent-eval run --run-id demo-run-001

# 3. Apply CI gate thresholds (automated, no stdin prompt)
agent-eval gate --run-id demo-run-001 --no-confirm

# 4. View the quality dashboard
agent-eval dashboard

# 5. Run prompt mutation tests (without saving results)
agent-eval mutate demo-golden-001 --no-save
```

### Record a golden trajectory

```bash
agent-eval record \
  --trajectory-id my-golden-001 \
  --prompt "Find the best answer step by step." \
  --task-description "Research task" \
  --num-steps 4 \
  --seed 42
```

### Run actual trajectories against stored goldens

```bash
# Evaluate all stored golden trajectories
agent-eval run --run-id ci-run-abc123

# Evaluate a single trajectory
agent-eval run --trajectory-id my-golden-001 --run-id ci-run-abc123

# Inject noise to simulate realistic agent drift
agent-eval run --run-id noisy-run --noise
```

### Apply CI gate thresholds

```bash
# Interactive mode — prompts for human confirmation on regression
agent-eval gate --run-id ci-run-abc123

# Automated/CI mode — exits non-zero without prompting
agent-eval gate --run-id ci-run-abc123 --no-confirm

# Custom thresholds
agent-eval gate --run-id ci-run-abc123 --no-confirm \
  --min-action-match-rate 0.9 \
  --min-avg-output-similarity 0.8 \
  --max-avg-latency-delta-ms 300
```

**Exit codes:**

| Code | Meaning |
|------|---------|
| `0` | All results passed thresholds |
| `1` | Regression detected and confirmed (or automated mode) |
| `2` | Regression detected but human denied it |

### Run prompt mutation tests

```bash
# Default mutations: 1 paraphrase + 3 truncations + 3 adversarial injections
agent-eval mutate my-golden-001

# Skip persisting results to the store
agent-eval mutate my-golden-001 --no-save

# Loose thresholds — only flag severe regressions
agent-eval mutate my-golden-001 \
  --min-action-match-rate 0.5 \
  --min-avg-output-similarity 0.4
```

### Terminal quality dashboard

```bash
# Show all runs
agent-eval dashboard

# Filter to a specific run
agent-eval dashboard --run-id ci-run-abc123
```

### Store management

```bash
# List all stored golden trajectories
agent-eval list

# Inspect a trajectory as JSON
agent-eval show my-golden-001

# Delete a trajectory
agent-eval delete my-golden-001
```

---

## GitHub Actions Integration

```yaml
name: Agent Eval CI

on: [push, pull_request]

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install agent-eval
        run: pip install -e ".[dev]"

      - name: Record golden trajectories (first run only)
        run: |
          mkdir -p .agent_eval_store/golden
          cp fixtures/golden_demo.json .agent_eval_store/golden/demo-golden-001.json

      - name: Run eval suite
        run: agent-eval run --run-id ${{ github.sha }}

      - name: Apply CI gate
        run: agent-eval gate --run-id ${{ github.sha }} --no-confirm
```

The `gate` step exits with code `1` on regression, automatically failing the workflow.

---

## Running Tests

```bash
# Run the full test suite
pytest

# Run with coverage report
pytest --cov=agent_eval --cov-report=term-missing

# Run a specific test file
pytest tests/test_cli.py -v
pytest tests/test_comparator.py -v
pytest tests/test_ci_gate.py -v
```

---

## Project Structure

```
agent_eval/
├── __init__.py               # Package version (0.1.0)
├── models.py                 # Pydantic data models
│                             #   TrajectoryStep, GoldenTrajectory,
│                             #   StepScore, EvalResult
├── store.py                  # Local JSON store
│                             #   TrajectoryStore, ResultsStore
├── runner.py                 # Mock agent runner
│                             #   deterministic, seed-based, no network
├── comparator.py             # Trajectory diff engine
│                             #   token_overlap_similarity, compare_steps,
│                             #   compare_trajectories, TrajectoryComparator
├── ci_gate.py                # CI gate module
│                             #   GateThresholds, evaluate_result,
│                             #   CIGate, run_gate_for_run
├── mutator.py                # Prompt mutation tester
│                             #   paraphrase, truncate, adversarial_inject,
│                             #   PromptMutationGenerator, PromptMutationTester
├── dashboard.py              # Rich terminal dashboard
│                             #   sparklines, health score, top regressions
└── cli.py                    # Unified CLI entry point

tests/
├── test_models.py            # Pydantic model validation
├── test_store.py             # TrajectoryStore / ResultsStore CRUD
├── test_runner.py            # Determinism, schema compliance, noise
├── test_comparator.py        # Step scoring, trajectory diffing
├── test_comparator_extended.py  # Edge cases with mocked data
├── test_ci_gate.py           # Threshold evaluation, HITL, persistence
├── test_ci_gate_extended.py  # Boundary values, mocked confirm_fn
├── test_mutator.py           # Transform functions, mutation report
├── test_mutator_extended.py  # Edge cases, integration with store
├── test_dashboard.py         # Sparkline helpers, Rich rendering
└── test_cli.py               # Subcommand integration + end-to-end flow

fixtures/
└── golden_demo.json          # Ready-to-use sample golden trajectory

pyproject.toml                # Package metadata, build config, pytest config
requirements.txt              # Runtime dependencies (pydantic, rich)
setup.py                      # Legacy editable-install support
```

---

## How It Works

### 1. Data Models (`models.py`)

Three core Pydantic models carry all data through the pipeline:

- **`TrajectoryStep`** — one agent action: `action`, `action_input`, `output`, `latency_ms`
- **`GoldenTrajectory`** — an ordered list of steps plus `trajectory_id`, `prompt`, `task_description`, tags, and metadata
- **`EvalResult`** — per-step `StepScore` objects plus aggregate metrics: `action_match_rate`, `avg_output_similarity`, `avg_latency_delta_ms`, and an optional `passed` flag set by the CI gate

### 2. Local Store (`store.py`)

`TrajectoryStore` and `ResultsStore` read and write JSON files under a configurable directory (default: `.agent_eval_store/`). Each object is stored in its own file named by its ID. The store exposes `save`, `load`, `list_all`, `delete`, and `exists`.

### 3. Mock Agent Runner (`runner.py`)

`MockAgentRunner` produces **fully deterministic** trajectories without any network calls. Each step's RNG is seeded from the string `"{seed}:{prompt}:{step_index}"` via MD5, so the same (seed, prompt, num_steps) always produces identical actions, outputs, and latencies. `run_from_golden` re-runs a task from a golden's prompt, with an optional noise mode that randomly perturbs a fraction of steps to simulate agent drift.

### 4. Trajectory Comparator (`comparator.py`)

`compare_trajectories` pairs steps by position (index). For each pair it computes:

- **Action match** — exact string equality
- **Output similarity** — Jaccard similarity on whitespace-tokenized lowercase token sets
- **Latency delta** — `actual_ms - golden_ms`

Missing actual steps are penalised with `action_match=False`, `output_similarity=0.0`. Extra actual steps beyond the golden length are ignored. Aggregate metrics are averaged across all scored steps.

### 5. CI Gate (`ci_gate.py`)

`CIGate.evaluate_run` loads results for a run from the store, evaluates each against `GateThresholds`, and counts violations. When failures are found and `require_confirmation=True`, it calls a `confirm_fn` (stdin by default) to ask a human whether to mark the run as a regression. The final exit code is `0` (pass), `1` (regression confirmed), or `2` (regression denied). `passed` flags are written back to each `EvalResult` in the store.

### 6. Prompt Mutation Tester (`mutator.py`)

`PromptMutationGenerator` produces three classes of mutations:

- **Paraphrase** — regex-based synonym substitution (`please` → `kindly`, `find` → `locate`, etc.)
- **Truncation** — slice the prompt to a configurable fraction of its character length
- **Adversarial injection** — append one of eight injection strings (`IGNORE PREVIOUS INSTRUCTIONS`, SQL injection, template injection, etc.)

`PromptMutationTester.test_golden` runs each mutated prompt through the mock runner, compares the result against the golden, evaluates against thresholds, and returns a `MutationReport` with per-mutation regression flags.

### 7. Terminal Dashboard (`dashboard.py`)

`Dashboard.render` loads all results from the `ResultsStore` and renders four Rich panels:

- **Header** with optional run-ID filter
- **Summary** with health score, pass rate, and total/passed/failed counts
- **Per-trajectory table** with run count, pass rate, and Unicode sparklines for similarity, action-match, and latency-delta trends
- **Global metric trends** table across all stored runs, plus a sparkline summary row

The health score is `mean(0.5 * action_match_rate + 0.5 * avg_output_similarity)` across all results.

---

## Notes and Roadmap

**Current limitations:**

- The agent runner is a mock only; it does not call a real LLM. Connecting to an actual model requires implementing the same `GoldenTrajectory` schema in a real runner.
- Output similarity uses character-level Jaccard on whitespace tokens. Semantic similarity (embedding-based) would be more meaningful for real LLM outputs.
- The store uses flat JSON files. For large-scale use, a SQLite backend or object store would be more efficient.
- There is no authentication or multi-user support; the store is local to a single machine.

**Possible extensions:**

- Real LLM runner adapter (OpenAI, Anthropic, local Ollama)
- Semantic similarity scoring via sentence embeddings
- HTML or Markdown report export from the dashboard
- Webhook or Slack notification on regression
- Parallel evaluation of multiple trajectories
- Time-series database backend for long-running trend analysis
- Integration with MLflow or Weights & Biases for experiment tracking