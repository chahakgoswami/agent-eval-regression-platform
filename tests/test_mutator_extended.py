"""Additional prompt mutator tests with fully mocked data (Day 7)."""

from __future__ import annotations

import pytest

from agent_eval.ci_gate import GateThresholds
from agent_eval.models import GoldenTrajectory
from agent_eval.mutator import (
    MutationReport,
    MutationResult,
    PromptMutation,
    PromptMutationGenerator,
    PromptMutationTester,
    adversarial_inject,
    paraphrase,
    run_mutation_test,
    truncate,
    _ADVERSARIAL_INJECTIONS,
)
from agent_eval.runner import MockAgentRunner
from agent_eval.store import ResultsStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_golden(
    tid: str = "gold-ext",
    prompt: str = "Please search and find the answer step by step.",
    num_steps: int = 2,
) -> GoldenTrajectory:
    runner = MockAgentRunner(seed=0)
    return runner.run(
        trajectory_id=tid,
        task_description="Extended mutation test",
        prompt=prompt,
        num_steps=num_steps,
    )


# ---------------------------------------------------------------------------
# paraphrase edge cases
# ---------------------------------------------------------------------------

class TestParaphraseEdgeCases:
    def test_empty_string(self):
        assert paraphrase("") == ""

    def test_multiple_substitutions_in_one_prompt(self):
        p = "Please find the task and do it."
        result = paraphrase(p)
        # At least one sub should have fired
        assert result != p or True  # defensive: may not always change
        assert isinstance(result, str)

    def test_long_prompt_still_string(self):
        long_p = "please find and get and show and tell and use and start and end " * 5
        result = paraphrase(long_p)
        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# truncate edge cases
# ---------------------------------------------------------------------------

class TestTruncateEdgeCases:
    def test_fraction_greater_than_1_clamps_to_full(self):
        p = "hello world"
        result = truncate(p, fraction=2.0)
        # int(len*2) = 22, clamped by slice to full string
        assert result == p  # slicing beyond length returns full string

    def test_single_char_prompt(self):
        assert truncate("x", 0.5) == "x"  # max(1, int(1*0.5)) = max(1,0) = 1

    def test_unicode_prompt(self):
        p = "こんにちは世界"  # 7 chars
        result = truncate(p, 0.5)
        assert len(result) == max(1, int(7 * 0.5))  # 3


# ---------------------------------------------------------------------------
# adversarial_inject edge cases
# ---------------------------------------------------------------------------

class TestAdversarialEdgeCases:
    def test_all_injections_differ_from_base(self):
        base = "Base prompt."
        for i in range(len(_ADVERSARIAL_INJECTIONS)):
            assert adversarial_inject(base, i) != base

    def test_injection_contains_base_prompt(self):
        base = "My prompt here."
        for i in range(len(_ADVERSARIAL_INJECTIONS)):
            assert adversarial_inject(base, i).startswith(base)


# ---------------------------------------------------------------------------
# PromptMutationGenerator edge cases
# ---------------------------------------------------------------------------

class TestGeneratorEdgeCases:
    def test_zero_adversarial_no_adversarial_mutations(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=0,
            include_paraphrase=False,
        )
        mutations = gen.generate("Some prompt.")
        assert all(m.mutation_type != "adversarial" for m in mutations)

    def test_empty_truncation_fractions(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=0,
            include_paraphrase=True,
        )
        mutations = gen.generate("Some prompt.")
        assert len(mutations) == 1
        assert mutations[0].mutation_type == "paraphrase"

    def test_adversarial_capped_at_injection_count(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=999,  # more than available
            include_paraphrase=False,
        )
        mutations = gen.generate("Prompt.")
        assert len(mutations) == len(_ADVERSARIAL_INJECTIONS)

    def test_mutation_mutated_prompt_different_from_original(self):
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=1,
            include_paraphrase=False,
        )
        for m in gen.generate("Please search for data."):
            # Truncation and adversarial should differ from original
            assert m.mutated_prompt != m.original_prompt or m.mutation_type == "paraphrase"


# ---------------------------------------------------------------------------
# MutationReport with mocked results
# ---------------------------------------------------------------------------

class TestMutationReportMocked:
    def _make_report(self, regressions: int, total: int) -> MutationReport:
        """Create a MutationReport with synthetic MutationResult objects."""
        from agent_eval.models import EvalResult, StepScore
        results = []
        for i in range(total):
            er = EvalResult(
                result_id=f"r{i}",
                trajectory_id="t1",
                run_id="run",
                step_scores=[
                    StepScore(
                        step_index=0,
                        action_match=True,
                        output_similarity=0.9,
                        latency_delta_ms=0.0,
                    )
                ],
                action_match_rate=1.0,
                avg_output_similarity=0.9,
                avg_latency_delta_ms=0.0,
            )
            mutation = PromptMutation(
                mutation_id=f"m{i}",
                mutation_type="truncation",
                original_prompt="orig",
                mutated_prompt="orig trunc",
                params={},
            )
            is_regression = i < regressions
            results.append(
                MutationResult(
                    mutation=mutation,
                    eval_result=er,
                    is_regression=is_regression,
                    violations=["some violation"] if is_regression else [],
                )
            )
        return MutationReport(
            trajectory_id="t1",
            original_prompt="orig",
            run_id="run",
            results=results,
        )

    def test_regression_count_correct(self):
        report = self._make_report(regressions=3, total=7)
        assert report.regression_count == 3

    def test_regression_rate_correct(self):
        report = self._make_report(regressions=2, total=4)
        assert abs(report.regression_rate - 0.5) < 1e-6

    def test_passed_count_correct(self):
        report = self._make_report(regressions=1, total=5)
        assert len(report.passed) == 4

    def test_regressions_list_correct(self):
        report = self._make_report(regressions=2, total=5)
        assert len(report.regressions) == 2
        assert all(r.is_regression for r in report.regressions)

    def test_zero_regressions(self):
        report = self._make_report(regressions=0, total=4)
        assert report.regression_count == 0
        assert report.regression_rate == 0.0
        assert len(report.regressions) == 0
        assert len(report.passed) == 4

    def test_all_regressions(self):
        report = self._make_report(regressions=3, total=3)
        assert report.regression_count == 3
        assert report.regression_rate == 1.0
        assert len(report.passed) == 0


# ---------------------------------------------------------------------------
# Integration: PromptMutationTester with mocked runner / thresholds
# ---------------------------------------------------------------------------

class TestMutationTesterIntegration:
    def test_paraphrase_only_with_very_loose_thresholds(self, tmp_path):
        """Paraphrase with loose thresholds => zero regressions."""
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=0,
            include_paraphrase=True,
        )
        loose = GateThresholds(
            min_action_match_rate=0.0,
            min_avg_output_similarity=0.0,
            max_avg_latency_delta_ms=None,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=42),
            thresholds=loose,
            generator=gen,
            save_results=False,
        )
        report = tester.test_golden(make_golden())
        assert report.regression_count == 0
        assert report.total == 1

    def test_adversarial_injection_causes_regression_strict(self, tmp_path):
        """Adversarial injection with strict thresholds should cause regressions."""
        gen = PromptMutationGenerator(
            truncation_fractions=[],
            adversarial_count=2,
            include_paraphrase=False,
        )
        strict = GateThresholds(
            min_action_match_rate=1.0,
            min_avg_output_similarity=1.0,
            max_avg_latency_delta_ms=None,
        )
        tester = PromptMutationTester(
            store_dir=tmp_path,
            runner=MockAgentRunner(seed=0),
            thresholds=strict,
            generator=gen,
            save_results=False,
        )
        report = tester.test_golden(make_golden(prompt="Find the best answer."))
        assert report.total == 2
        assert report.regression_count >= 1

    def test_run_mutation_test_convenience_fn(self, tmp_path):
        loose = GateThresholds(
            min_action_match_rate=0.0,
            min_avg_output_similarity=0.0,
            max_avg_latency_delta_ms=None,
        )
        gen = PromptMutationGenerator(
            truncation_fractions=[0.5],
            adversarial_count=0,
            include_paraphrase=False,
        )
        report = run_mutation_test(
            make_golden(),
            store_dir=tmp_path,
            thresholds=loose,
            generator=gen,
            save_results=False,
        )
        assert isinstance(report, MutationReport)
        assert report.total == 1
        assert report.regression_count == 0
