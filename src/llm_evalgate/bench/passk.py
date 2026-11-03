"""Finite-population pass@k and pass^k metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb

__all__ = ["Trial", "TaskPassK", "PassKReport", "evaluate_pass_k"]


@dataclass(frozen=True)
class Trial:
    """One pre-scored attempt for a task in a benchmark cohort."""

    task_id: str
    cohort_id: str
    attempt: int
    passed: bool


@dataclass(frozen=True)
class TaskPassK:
    """Finite-population pass@k and pass^k for one task."""

    task_id: str
    n_attempts: int
    n_passed: int
    pass_at_k: float
    pass_pow_k: float


@dataclass(frozen=True)
class PassKReport:
    """Macro-averaged finite-population pass@k and pass^k for one cohort."""

    k: int
    cohort_id: str
    tasks: tuple[TaskPassK, ...]
    mean_pass_at_k: float
    mean_pass_pow_k: float


def evaluate_pass_k(trials: Sequence[Trial], *, k: int) -> PassKReport:
    """Evaluate pass@k and pass^k over a balanced observed trial cohort.

    For each task, ``n`` is the number of observed attempts and ``c`` is the
    number that passed.  The finite-population rates are
    ``pass@k = 1 - C(n-c, k) / C(n, k)`` and
    ``pass^k = C(c, k) / C(n, k)``.  The report averages task rates equally;
    it does not pool attempts across tasks.  Reconcile the supplied rows with
    the planned cohort before calling this function: contiguous observed
    attempts cannot prove that no task or trailing attempt is missing.
    """
    _validate_k(k)
    materialized = list(trials)
    if not materialized:
        raise ValueError("trials must contain at least one Trial")

    by_task: dict[str, list[Trial]] = {}
    cohorts: set[str] = set()
    for index, trial in enumerate(materialized):
        _validate_trial(trial, index=index)
        cohorts.add(trial.cohort_id)
        by_task.setdefault(trial.task_id, []).append(trial)

    if len(cohorts) != 1:
        raise ValueError("all trials must belong to exactly one cohort")

    task_reports: list[TaskPassK] = []
    attempt_counts: set[int] = set()
    for task_id in sorted(by_task):
        task_trials = by_task[task_id]
        n_attempts = len(task_trials)
        if k > n_attempts:
            raise ValueError(f"k must be <= the number of attempts per task ({n_attempts})")
        attempts = [trial.attempt for trial in task_trials]
        expected_attempts = set(range(n_attempts))
        if set(attempts) != expected_attempts:
            raise ValueError(
                f"task {task_id!r} must have unique contiguous attempts 0..{n_attempts - 1}"
            )
        attempt_counts.add(n_attempts)

        n_passed = sum(trial.passed for trial in task_trials)
        task_reports.append(
            _task_pass_k(task_id, n_attempts, n_passed, k)
        )

    if len(attempt_counts) != 1:
        raise ValueError("every task must have the same number of attempts")

    return PassKReport(
        k=k,
        cohort_id=next(iter(cohorts)),
        tasks=tuple(task_reports),
        mean_pass_at_k=sum(task.pass_at_k for task in task_reports) / len(task_reports),
        mean_pass_pow_k=sum(task.pass_pow_k for task in task_reports) / len(task_reports),
    )


def _validate_k(k: int) -> None:
    if type(k) is not int:
        raise TypeError("k must be an int, not bool or another type")
    if k < 1:
        raise ValueError("k must be >= 1")


def _validate_trial(trial: Trial, *, index: int) -> None:
    if not isinstance(trial, Trial):
        raise TypeError(f"trials[{index}] must be a Trial")
    if not isinstance(trial.task_id, str) or not trial.task_id:
        raise ValueError(f"trials[{index}].task_id must be a nonempty string")
    if not isinstance(trial.cohort_id, str) or not trial.cohort_id:
        raise ValueError(f"trials[{index}].cohort_id must be a nonempty string")
    if type(trial.attempt) is not int:
        raise TypeError(f"trials[{index}].attempt must be an int, not bool or another type")
    if type(trial.passed) is not bool:
        raise TypeError(f"trials[{index}].passed must be a real bool")


def _combination_count(population: int, sample_size: int) -> int:
    if sample_size > population:
        return 0
    return comb(population, sample_size)


def _task_pass_k(task_id: str, n_attempts: int, n_passed: int, k: int) -> TaskPassK:
    denominator = comb(n_attempts, k)
    failures = n_attempts - n_passed
    pass_at_k = (denominator - _combination_count(failures, k)) / denominator
    pass_pow_k = _combination_count(n_passed, k) / denominator
    return TaskPassK(
        task_id=task_id,
        n_attempts=n_attempts,
        n_passed=n_passed,
        pass_at_k=pass_at_k,
        pass_pow_k=pass_pow_k,
    )
