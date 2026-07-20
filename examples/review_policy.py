"""Tune a cost-aware judge threshold and human-review policy, offline.

Run from the repo root::

    python examples/review_policy.py

The calibration split chooses the policy. The untouched holdout split reports
the result, avoiding the optimistic bias from tuning and evaluating on the same
examples. Replace the fake callable with a live model adapter for a real study.
"""

from llm_evalgate import (
    CalibrationSample,
    JudgeDimension,
    evaluate_review_policy,
    score_labeled_samples,
    select_review_policy,
)

SCORES = {
    "cal-good-1": 0.95,
    "cal-good-2": 0.72,
    "cal-good-3": 0.61,
    "cal-bad-1": 0.67,
    "cal-bad-2": 0.39,
    "cal-bad-3": 0.16,
    "test-good-1": 0.91,
    "test-good-2": 0.64,
    "test-bad-1": 0.69,
    "test-bad-2": 0.12,
}


def complete(prompt: str) -> str:
    for marker, score in SCORES.items():
        if marker in prompt:
            return f"SCORE: {score}\nREASON: offline fixture for {marker}"
    return "SCORE: 0\nREASON: marker not found"


def main() -> None:
    judge = JudgeDimension(complete, rubric="Is this output acceptable?", scale=1, cache={})
    calibration = [
        CalibrationSample("cal-good-1", human_label=True),
        CalibrationSample("cal-good-2", human_label=True),
        CalibrationSample("cal-good-3", human_label=True),
        CalibrationSample("cal-bad-1", human_label=False),
        CalibrationSample("cal-bad-2", human_label=False),
        CalibrationSample("cal-bad-3", human_label=False),
    ]
    holdout = [
        CalibrationSample("test-good-1", human_label=True),
        CalibrationSample("test-good-2", human_label=True),
        CalibrationSample("test-bad-1", human_label=False),
        CalibrationSample("test-bad-2", human_label=False),
    ]

    calibration_scores, calibration_labels = score_labeled_samples(judge, calibration)
    selection = select_review_policy(
        calibration_scores,
        calibration_labels,
        false_accept_cost=5.0,
        false_reject_cost=1.0,
        review_cost=0.25,
        min_coverage=0.5,
    )
    print("CALIBRATION")
    print(selection.table())

    holdout_scores, holdout_labels = score_labeled_samples(judge, holdout)
    policy = selection.policy
    result = evaluate_review_policy(
        holdout_scores,
        holdout_labels,
        threshold=policy.threshold,
        review_margin=policy.review_margin,
        false_accept_cost=selection.false_accept_cost,
        false_reject_cost=selection.false_reject_cost,
        review_cost=selection.review_cost,
    )
    print("\nHOLDOUT")
    print(result.table())


if __name__ == "__main__":
    main()
