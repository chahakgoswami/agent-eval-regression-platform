# Agent Eval and Regression Platform

Golden trajectory eval platform with CI gates and quality dashboards for shipping agents like production software.

**Domain:** Agentic AI  
**Language:** Python 3.10+  
**Demonstrates:** You ship agents like production software.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        agent-eval CLI                               │
│  record │ run │ gate │ mutate │ dashboard │ list │ show │ delete    │
└────────┬───────────────────────────────────────────────────────────┘
         │
   ┌─────▼──────┐    ┌──────────────┐    ┌─────────────────┐
   │  Runner    │    │  Comparator  │    │   CI Gate       │
   │ (mock LLM) │───▶│ (step diff)  │───▶│ (thresholds +   │
   │ seed-based │    │ action match │    │  HITL confirm)  │
   └────────────┘    │ token overlap│    └────────┬────────┘
                     │ latency delta│             │
                     └──────┬───────┘    ┌────────▼────────┐
                            │            │   ResultsStore  │
                     ┌──────▼───────┐    │   (JSON files)  │
                     │  Mutator     │    └────────┬────────┘
                     │ paraphrase   │             │
                     │ truncation   │    ┌────────▼────────┐
                     │ adversarial  │    │   Dashboard     │
                     └──────────────┘    │ (Rich terminal) │
                                         │ sparklines      │
                                         │ health score    │
                                         └─────────────────┘
```

---

## Quick Start

### Install

```bash
pip install -e .[dev]
```

### Demo run (uses the included fixture)

```bash
# 1. Import the sample golden fixture
mkdir -p .agent_eval_store/golden
cp fixtures/golden_demo.json .agent_eval_store/golden/demo-golden-001.json

# 2. Run actual trajectories against the golden
agent-eval run --run-id demo-run-001

# 3. Apply CI gate (no human prompt in automated mode)
agent-eval gate --run-id demo-run-001 --no-confirm

# 4. View the quality dashboard
agent-eval dashboard

# 5. Run mutation tests
agent-eval mutate demo-golden-001 --no-save
```

---

## CLI Reference

### `agent-eval record`

Record a golden trajectory using the mock agent runner.

```bash
agent-eval record \
  --trajectory-id my-golden \
  --prompt "Find the best answer step by step." \
  --num-steps 4 \
  --seed 42
```

### `agent-eval run`

Run actual trajectories against stored goldens and persist comparison results.

```bash
# Run all goldens
agent-eval run --run-id my-run-001

# Run a specific golden only
agent-eval run --trajectory-id my-golden --run-id my-run-002

# Inject noise to simulate agent drift
agent-eval run --run-id noisy-run --noise
```

### `agent-eval gate`

Apply CI thresholds to a completed run. Exits with non-zero code on regression.

```bash
# Interactive mode (prompts human for confirmation)
agent-eval gate --run-id my-run-001

# Automated / CI mode (no stdin prompt)
agent-eval gate --run-id my-run-001 --no-confirm

# Custom thresholds
agent-eval gate --run-id my-run-001 --no-confirm \
  --min-action-match-rate 0.9 \
  --min-avg-output-similarity 0.8
```

**Exit codes:**
- `0` – All results passed
- `1` – Regression confirmed
- `2` – Regression detected but human denied it

### `agent-eval mutate`

Run prompt mutation tests (paraphrase, truncation, adversarial injection).

```bash
agent-eval mutate my-golden
agent-eval mutate my-golden --no-save  # don't persist results
```

### `agent-eval dashboard`

Render the terminal quality dashboard.

```bash
agent-eval dashboard
agent-eval dashboard --run-id my-run-001  # filter to one run
```

### Other commands

```bash
agent-eval list              # list all stored golden trajectories
agent-eval show my-golden    # print trajectory as JSON
agent-eval delete my-golden  # delete a trajectory
agent-eval version           # print version
```

---

## GitHub Actions Integration

```yaml
- name: Run eval suite
  run: |
    agent-eval run --run-id ${{ github.sha }}
    agent-eval gate --run-id ${{ github.sha }} --no-confirm
```

The gate step exits with code `1` on regression, failing the workflow automatically.

---

## Project Structure

```
agent_eval/
  __init__.py       # version
  models.py         # Pydantic data models (TrajectoryStep, GoldenTrajectory, EvalResult)
  store.py          # Local JSON store (TrajectoryStore, ResultsStore)
  runner.py         # Mock agent runner (deterministic, seed-based)
  comparator.py     # Trajectory diff engine (action match, token overlap, latency)
  ci_gate.py        # CI gate (thresholds + HITL confirmation)
  mutator.py        # Prompt mutation tester (paraphrase, truncation, adversarial)
  dashboard.py      # Rich terminal dashboard (sparklines, health score)
  cli.py            # Unified CLI with all subcommands

tests/
  test_models.py            # Model validation tests
  test_store.py             # Store CRUD tests
  test_runner.py            # Mock runner determinism tests
  test_comparator.py        # Comparator scoring tests
  test_comparator_extended.py  # Additional comparator tests (Day 7)
  test_ci_gate.py           # CI gate threshold tests
  test_ci_gate_extended.py  # Additional gate tests (Day 7)
  test_mutator.py           # Mutation tester tests
  test_mutator_extended.py  # Additional mutator tests (Day 7)
  test_dashboard.py         # Dashboard rendering tests
  test_cli.py               # CLI subcommand tests (Day 7)

fixtures/
  golden_demo.json  # Sample golden trajectory for instant demo

pyproject.toml      # Package metadata and tool config
requirements.txt    # Runtime dependencies
setup.py            # Legacy editable-install support
```

---

## Running Tests

```bash
# Run all tests
pytest

# With coverage
pytest --cov=agent_eval --cov-report=term-missing

# Run a specific test file
pytest tests/test_cli.py -v
```

---

## 7-day build plan

- [x] Day 1: Scaffold the project structure with a CLI entry point, define core data models (TrajectoryStep, GoldenTrajectory, EvalResult) using Pydantic, and implement a local JSON-based trajectory store that saves and loads golden trajectories from disk.
- [x] Day 2: Build a mock agent runner that simulates an LLM-backed agent executing multi-step tasks, produces deterministic fake outputs based on seeded inputs, and records actual trajectories in the same schema as golden trajectories.
- [x] Day 3: Implement the trajectory comparator that diffs actual vs golden trajectories step-by-step, scoring on action match, output similarity (token overlap), and latency delta, then writes EvalResult objects to a results store.
- [x] Day 4: Add a CI gate module that reads EvalResults, applies configurable pass/fail thresholds per metric, enforces human-in-the-loop confirmation (stdin prompt) before marking any run as a regression, and exits with a non-zero code on failure so it can be called from GitHub Actions.
- [x] Day 5: Create a prompt mutation tester that generates variants of agent prompts (paraphrase, truncation, adversarial injection) using rule-based transforms, runs each variant through the mock agent and comparator, and flags prompts that cause trajectory regressions.
- [x] Day 6: Build a terminal quality dashboard using Rich that displays per-trajectory pass rates, metric trend sparklines across stored runs, top regressing prompts, and a summary health score, all rendered from the local results store with no external dependencies.
- [x] Day 7: Wire everything into a single `eval` CLI with subcommands (record, run, gate, mutate, dashboard), add a pytest suite covering the comparator, CI gate logic, and prompt mutator with fully mocked data, and package the project with pyproject.toml and a sample golden trajectory fixture for instant demo runs.
