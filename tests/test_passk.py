from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from llm_evalgate import PassKReport, TaskPassK, Trial, evaluate_pass_k


def _trials(n: int, n_passed: int, *, task_id: str = "task") -> list[Trial]:
    return [
        Trial(task_id, "cohort", attempt, attempt < n_passed)
        for attempt in range(n)
    ]


def _oracle(outcomes: list[bool], k: int, *, require_all: bool) -> float:
    selected = combinations(range(len(outcomes)), k)
    successes = sum(
        all(outcomes[index] for index in choice)
        if require_all
        else any(outcomes[index] for index in choice)
        for choice in selected
    )
    return successes / comb(len(outcomes), k)


def test_pass_k_matches_exhaustive_finite_population_oracle():
    for n in range(1, 7):
        for n_passed in range(n + 1):
            outcomes = [attempt < n_passed for attempt in range(n)]
            for k in range(1, n + 1):
                report = evaluate_pass_k(_trials(n, n_passed), k=k)
                task = report.tasks[0]
                assert task.pass_at_k == pytest.approx(
                    _oracle(outcomes, k, require_all=False)
                )
                assert task.pass_pow_k == pytest.approx(
                    _oracle(outcomes, k, require_all=True)
                )
                assert report.mean_pass_at_k == task.pass_at_k
                assert report.mean_pass_pow_k == task.pass_pow_k


def test_tasks_are_sorted_and_macro_averaged():
    trials = _trials(2, 1, task_id="z-task") + _trials(2, 2, task_id="a-task")
    report = evaluate_pass_k(list(reversed(trials)), k=1)

    assert isinstance(report, PassKReport)
    assert report.tasks == (
        TaskPassK("a-task", 2, 2, 1.0, 1.0),
        TaskPassK("z-task", 2, 1, 0.5, 0.5),
    )
    assert report.mean_pass_at_k == pytest.approx(0.75)
    assert report.mean_pass_pow_k == pytest.approx(0.75)


@pytest.mark.parametrize("bad_k", [True, False, 1.0, "1", None])
def test_k_requires_exact_int_and_valid_range(bad_k):
    with pytest.raises((TypeError, ValueError)):
        evaluate_pass_k(_trials(2, 1), k=bad_k)


@pytest.mark.parametrize("bad_trial", [
    Trial("", "cohort", 0, True),
    Trial("task", "", 0, True),
    Trial("task", "cohort", True, True),
    Trial("task", "cohort", 0, 1),
    Trial(1, "cohort", 0, True),
])
def test_trial_fields_are_validated(bad_trial):
    with pytest.raises((TypeError, ValueError)):
        evaluate_pass_k([bad_trial], k=1)


def test_validation_rejects_empty_non_trial_and_multiple_cohorts():
    with pytest.raises(ValueError):
        evaluate_pass_k([], k=1)
    with pytest.raises(TypeError):
        evaluate_pass_k([object()], k=1)
    with pytest.raises(ValueError):
        evaluate_pass_k(
            [Trial("task", "a", 0, True), Trial("task", "b", 1, True)],
            k=1,
        )


@pytest.mark.parametrize("trials", [
    [Trial("task", "cohort", 0, True), Trial("task", "cohort", 0, False)],
    [Trial("task", "cohort", 0, True), Trial("task", "cohort", 2, False)],
    [Trial("task", "cohort", 1, True)],
    _trials(2, 1) + _trials(3, 1, task_id="other"),
])
def test_validation_rejects_invalid_attempt_layouts(trials):
    with pytest.raises(ValueError):
        evaluate_pass_k(trials, k=1)


def test_validation_rejects_k_larger_than_balanced_attempt_count():
    with pytest.raises(ValueError):
        evaluate_pass_k(_trials(2, 1), k=3)
