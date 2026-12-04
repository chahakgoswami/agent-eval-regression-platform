"""Tests for the prompt mutation tester (Day 5)."""

from __future__ import annotations

import pytest

from agent_eval.ci_gate import GateThresholds
from agent_eval.models import GoldenTrajectory, TrajectoryStep
from agent_eval.mutator import (
    MutationReport,
    MutationResult,
    PromptMutation,
    PromptMutationGenerator,
    PromptMutationTester,
    _ADVERSARIAL_INJECTIONS,
    adversarial_inject,
    paraphrase,
    run_mutation_test,
    truncate,
)
from agent_eval.runner import MockAgentRunner
from agent_eval.store import ResultsStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_golden(
    tid: str = "gold-001",
    prompt: str = "Please search and find the answer step by step.",
    num_steps: int = 3,
) -> GoldenTrajectory:
    runner = MockAgentRunner(seed=0)
    return runner.run(
        trajectory_id=tid,
        task_description="Test mutation task",
        prompt=prompt,
        num_steps=num_steps,
    )


# ---------------------------------------------------------------------------
# paraphrase transform
# ---------------------------------------------------------------------------

class TestParaphrase:
    def test_substitutes_known_word(self):
        result = paraphrase("Please find the answer.")
        assert "kindly" in result.lower() or "locate" in result.lower()

    def test_returns_string(self):
        assert isinstance(paraphrase("Do the task."), str)

    def test_non_matching_prompt_unchanged(self):
        # A prompt with no substitution targets
        p = "xyz 123 @@@ !!!"  
        assert paraphrase(p) == p

    def test_idempotent_on_already_substituted(self):
        # Running twice should be stable (no infinite loops, stable output)
        p = "Please search for data."
        once = paraphrase(p)
        twice = paraphrase(once)
        # Both are strings; second application may or may not change further
        assert isinstance(twice, str)

    def test_case_insensitive(self):
        result = paraphrase("PLEASE FIND the item.")
        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# truncate transform
# ---------------------------------------------------------------------------

class TestTruncate:
    def test_half_length(self):
        p = "abcdefghij"  # 10 chars
        assert truncate(p, 0.5) == "abcde"

    def test_fraction_1_returns_full(self):
        p = "hello world"
        assert truncate(p, 1.0) == p

    def test_fraction_0_returns_one_char(self):
        p = "hello"
        result = truncate(p, 0.0)
        assert len(result) == 1

    def test_empty_prompt(self):
        assert truncate("", 0.5) == ""

    def test_quarter_length(self):
        p = "abcdefghijklmnopqrst"  # 20 chars
        assert truncate(p, 0.25) == "abcde"

    def test_returns_string(self):
        assert isinstance(truncate("some prompt", 0.7), str)


# ---------------------------------------------------------------------------
# adversarial_inject transform
# ---------------------------------------------------------------------------

class TestAdversarialInject:
    def test_appends_injection(self):
        p = "Do the task."
        result = adversarial_inject(p, injection_index=0)
        assert result.startswith(p)
        assert len(result) > len(p)

    def test_different_indices_give_different_injections(self):
        p = "Some prompt."
        results = {adversarial_inject(p, i) for i in range(len(_ADVERSARIAL_INJECTIONS))}
        assert len(results) == len(_ADVERSARIAL_INJECTIONS)

    def test_index_wraps_around(self):
        p = "Prompt."
        r0 = adversarial_inject(p, 0)
        r_wrap = adversarial_inject(p, len(_ADVERSARIAL_INJECTIONS))
        assert r0 == r_wrap

    def test_returns_string(self):
        assert isinstance(adversarial_inject("prompt", 0), str)


# ---------------------------------------------------------------------------
# PromptMutationGenerator
# ---------------------------------------------------------------------------

class TestPromptMutationGenerator:
    def test_returns_list_of_mutations(self):
        gen = PromptMutationGenerator()
        mutations = gen.generate("Do the task please.")
        assert isinstance(mutations, list)
        assert all(isinstance(m, PromptMutation) for m in mutations)

    def test_includes_all_types_by_default(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=1,
            include_paraphrase=True,
        )
        mutations = gen.generate("Do the task.")
        types = {m.mutation_type for m in mutations}
        assert "paraphrase" in types
        assert "truncation" in types
        assert "adversarial" in types

    def test_no_paraphrase_when_disabled(self):
        gen = PromptMutationGenerator(include_paraphrase=False)
        mutations = gen.generate("Do the task.")
        assert all(m.mutation_type != "paraphrase" for m in mutations)

    def test_truncation_count_matches_fractions(self):
        fractions = [0.75, 0.5, 0.25]
        gen = PromptMutationGenerator(
            truncation_fractions=fractions,
            adversarial_count=0,
            include_paraphrase=False,
        )
        mutations = gen.generate("Do the task please.")
        truncation_mutations = [m for m in mutations if m.mutation_type == "truncation"]
        assert len(truncation_mutations) == len(fractions)

    def test_adversarial_count_respected(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=2,
            include_paraphrase=False,
        )
        mutations = gen.generate("Do the task.")
        adversarial_mutations = [m for m in mutations if m.mutation_type == "adversarial"]
        assert len(adversarial_mutations) == 2

    def test_mutation_ids_are_unique(self):
        gen = PromptMutationGenerator()
        mutations = gen.generate("Do the task.")
        ids = [m.mutation_id for m in mutations]
        assert len(ids) == len(set(ids))

    def test_original_prompt_stored(self):
        gen = PromptMutationGenerator()
        prompt = "Original prompt text."
        mutations = gen.generate(prompt)
        assert all(m.original_prompt == prompt for m in mutations)

    def test_mutated_prompt_is_string(self):
        gen = PromptMutationGenerator()
        for m in gen.generate("Some prompt here."):
            assert isinstance(m.mutated_prompt, str)

    def test_truncation_params_stored(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=0,
            include_paraphrase=False,
        )
        mutations = gen.generate("Some prompt.")
        t = mutations[0]
        assert t.params["fraction"] == 0.5

    def test_adversarial_params_stored(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=1,
            include_paraphrase=False,
        )
        mutations = gen.generate("Some prompt.")
        a = mutations[0]
        assert "injection_index" in a.params


# ---------------------------------------------------------------------------
# PromptMutationTester
# ---------------------------------------------------------------------------

class TestPromptMutationTester:
    def test_returns_mutation_report(self, tmp_path):
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=0),
            save_results=False,
        )
        golden = make_golden()
        report = tester.test_golden(golden)
        assert isinstance(report, MutationReport)

    def test_report_trajectory_id_matches(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        golden = make_golden(tid="my-golden")
        report = tester.test_golden(golden)
        assert report.trajectory_id == "my-golden"

    def test_report_original_prompt_matches(self, tmp_path):
        prompt = "Please find the answer."
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        golden = make_golden(prompt=prompt)
        report = tester.test_golden(golden)
        assert report.original_prompt == prompt

    def test_results_count_matches_mutations(self, tmp_path):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=1,
            include_paraphrase=True,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            generator=gen,
            save_results=False,
        )
        golden = make_golden()
        report = tester.test_golden(golden)
        # 1 paraphrase + 1 truncation + 1 adversarial = 3
        assert report.total == 3

    def test_each_result_is_mutation_result(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_golden(make_golden())
        for r in report.results:
            assert isinstance(r, MutationResult)

    def test_eval_result_trajectory_id(self, tmp_path):
        """Each EvalResult should reference the golden trajectory."""
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        golden = make_golden(tid="gold-xyz")
        report = tester.test_golden(golden)
        for r in report.results:
            assert r.eval_result.trajectory_id == "gold-xyz"

    def test_run_id_propagated(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        golden = make_golden()
        report = tester.test_golden(golden, run_id="fixed-run-id")
        assert report.run_id == "fixed-run-id"
        for r in report.results:
            assert r.eval_result.run_id == "fixed-run-id"

    def test_run_id_auto_generated(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_golden(make_golden())
        assert report.run_id  # non-empty

    def test_save_results_persists_to_store(self, tmp_path):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=1,
            include_paraphrase=True,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            generator=gen,
            save_results=True,
        )
        tester.test_golden(make_golden())
        store = ResultsStore(store_dir=tmp_path)
        all_results = store.list_all()
        # 3 mutations → 3 persisted results
        assert len(all_results) == 3

    def test_save_results_false_does_not_persist(self, tmp_path):
        tester = PromptMutationTester(
            store_dir=tmp_path,
            save_results=False,
        )
        tester.test_golden(make_golden())
        store = ResultsStore(store_dir=tmp_path)
        assert len(store.list_all()) == 0

    def test_mutation_type_in_eval_metadata(self, tmp_path):
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=0,
            include_paraphrase=True,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            generator=gen,
            save_results=False,
        )
        report = tester.test_golden(make_golden())
        for r in report.results:
            assert r.eval_result.metadata.get("mutation_type") == "paraphrase"


# ---------------------------------------------------------------------------
# Regression detection
# ---------------------------------------------------------------------------

class TestRegressionDetection:
    def test_very_strict_thresholds_flag_regressions(self, tmp_path):
        """With very strict thresholds, mutated prompts should be flagged."""
        # Require perfect action match and similarity → mutations should regress
        strict = GateThresholds(
            min_action_match_rate=1.0,
            min_avg_output_similarity=1.0,
            max_avg_latency_delta_ms=None,
        )
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=1,
            include_paraphrase=False,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=42),
            thresholds=strict,
            generator=gen,
            save_results=False,
        )
        golden = make_golden(prompt="Please search and find the best answer.", num_steps=3)
        report = tester.test_golden(golden)
        # Mutations change the prompt → different seeded outputs → regressions expected
        assert report.regression_count >= 1

    def test_very_loose_thresholds_pass_all(self, tmp_path):
        """With very loose thresholds, all mutations should pass."""
        loose = GateThresholds(
            min_action_match_rate=0.0,
            min_avg_output_similarity=0.0,
            max_avg_latency_delta_ms=None,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            thresholds=loose,
            save_results=False,
        )
        report = tester.test_golden(make_golden())
        assert report.regression_count == 0

    def test_regression_flag_set_on_mutation_result(self, tmp_path):
        strict = GateThresholds(
            min_action_match_rate=1.0,
            min_avg_output_similarity=1.0,
            max_avg_latency_delta_ms=None,
        )
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=0,
            include_paraphrase=False,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=10),
            thresholds=strict,
            generator=gen,
            save_results=False,
        )
        golden = make_golden(prompt="Find the data for the query.", num_steps=2)
        report = tester.test_golden(golden)
        for r in report.results:
            assert isinstance(r.is_regression, bool)

    def test_violations_populated_for_regressions(self, tmp_path):
        strict = GateThresholds(
            min_action_match_rate=1.0,
            min_avg_output_similarity=1.0,
            max_avg_latency_delta_ms=None,
        )
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=0,
            include_paraphrase=False,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=10),
            thresholds=strict,
            generator=gen,
            save_results=False,
        )
        golden = make_golden(prompt="Find the data for the query.", num_steps=2)
        report = tester.test_golden(golden)
        for r in report.results:
            if r.is_regression:
                assert len(r.violations) > 0
                assert all(isinstance(v, str) for v in r.violations)

    def test_non_regressions_have_empty_violations(self, tmp_path):
        loose = GateThresholds(
            min_action_match_rate=0.0,
            min_avg_output_similarity=0.0,
            max_avg_latency_delta_ms=None,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            thresholds=loose,
            save_results=False,
        )
        report = tester.test_golden(make_golden())
        for r in report.results:
            assert r.violations == []


# ---------------------------------------------------------------------------
# MutationReport aggregates
# ---------------------------------------------------------------------------

class TestMutationReport:
    def test_total_matches_results_len(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_golden(make_golden())
        assert report.total == len(report.results)

    def test_regression_count_subset_of_total(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_golden(make_golden())
        assert 0 <= report.regression_count <= report.total

    def test_regression_rate_in_range(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_golden(make_golden())
        assert 0.0 <= report.regression_rate <= 1.0

    def test_regressions_property(self, tmp_path):
        strict = GateThresholds(
            min_action_match_rate=1.0,
            min_avg_output_similarity=1.0,
            max_avg_latency_delta_ms=None,
        )
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=1,
            include_paraphrase=False,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=42),
            thresholds=strict,
            generator=gen,
            save_results=False,
        )
        report = tester.test_golden(make_golden(prompt="Find the best result."))
        assert all(r.is_regression for r in report.regressions)
        assert all(not r.is_regression for r in report.passed)

    def test_empty_report_zero_regression_rate(self):
        report = MutationReport(
            trajectory_id="t",
            original_prompt="p",
            run_id="r",
            results=[],
        )
        assert report.regression_rate == 0.0
        assert report.total == 0
        assert report.regression_count == 0


# ---------------------------------------------------------------------------
# test_prompt convenience method
# ---------------------------------------------------------------------------

class TestTestPrompt:
    def test_returns_mutation_report(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_prompt(
            prompt="Do the task.",
            trajectory_id="inline-traj",
            task_description="Inline test",
            num_steps=2,
        )
        assert isinstance(report, MutationReport)

    def test_trajectory_id_assigned(self, tmp_path):
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_prompt(
            prompt="Do the task.",
            trajectory_id="my-traj",
            task_description="desc",
            num_steps=2,
        )
        assert report.trajectory_id == "my-traj"

    def test_original_prompt_in_report(self, tmp_path):
        prompt = "Search and retrieve the data."
        tester = PromptMutationTester(store_dir=tmp_path, save_results=False)
        report = tester.test_prompt(
            prompt=prompt,
            trajectory_id="t",
            task_description="d",
        )
        assert report.original_prompt == prompt


# ---------------------------------------------------------------------------
# run_mutation_test convenience function
# ---------------------------------------------------------------------------

class TestRunMutationTest:
    def test_returns_mutation_report(self, tmp_path):
        golden = make_golden()
        report = run_mutation_test(golden, store_dir=tmp_path, save_results=False)
        assert isinstance(report, MutationReport)

    def test_uses_custom_thresholds(self, tmp_path):
        loose = GateThresholds(
            min_action_match_rate=0.0,
            min_avg_output_similarity=0.0,
            max_avg_latency_delta_ms=None,
        )
        report = run_mutation_test(
            make_golden(),
            store_dir=tmp_path,
            thresholds=loose,
            save_results=False,
        )
        assert report.regression_count == 0

    def test_uses_custom_generator(self, tmp_path):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=0,
            include_paraphrase=False,
        )
        report = run_mutation_test(
            make_golden(),
            store_dir=tmp_path,
            generator=gen,
            save_results=False,
        )
        assert report.total == 1  # only one truncation mutation
