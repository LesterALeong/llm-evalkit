"""Offline pass@k example with pre-scored simulated coding-task outcomes.

These outcomes are illustrative fixtures, not results from a language model.
Run from the repository root::

    python examples/passk_coding_tasks.py
"""

from __future__ import annotations

from llm_evalgate import Trial, evaluate_pass_k

# Simulated, pre-scored outcomes for three coding tasks and four attempts each.
TRIALS: tuple[Trial, ...] = (
    Trial("parse_json", "offline-demo", 0, True),
    Trial("parse_json", "offline-demo", 1, False),
    Trial("parse_json", "offline-demo", 2, True),
    Trial("parse_json", "offline-demo", 3, False),
    Trial("refactor_api", "offline-demo", 0, True),
    Trial("refactor_api", "offline-demo", 1, True),
    Trial("refactor_api", "offline-demo", 2, False),
    Trial("refactor_api", "offline-demo", 3, True),
    Trial("sql_query", "offline-demo", 0, False),
    Trial("sql_query", "offline-demo", 1, False),
    Trial("sql_query", "offline-demo", 2, True),
    Trial("sql_query", "offline-demo", 3, False),
)


def main() -> None:
    report = evaluate_pass_k(TRIALS, k=2)
    print(f"cohort={report.cohort_id!r}, k={report.k}")
    print(f"mean pass@k={report.mean_pass_at_k:.3f}")
    print(f"mean pass^k={report.mean_pass_pow_k:.3f}")
    for task in report.tasks:
        print(
            f"{task.task_id}: n={task.n_attempts}, passed={task.n_passed}, "
            f"pass@k={task.pass_at_k:.3f}, pass^k={task.pass_pow_k:.3f}"
        )


if __name__ == "__main__":
    main()
