import pytest

from llm_evalgate import (
    CalibrationSample,
    JudgeDimension,
    evaluate_review_policy,
    score_labeled_samples,
    select_review_policy,
)


def test_evaluate_review_policy_counts_asymmetric_errors():
    result = evaluate_review_policy(
        [0.9, 0.8, 0.2, 0.1],
        [True, False, True, False],
        threshold=0.5,
        false_accept_cost=5.0,
        false_reject_cost=1.0,
        review_cost=0.25,
    )

    assert result.coverage == 1.0
    assert result.review_rate == 0.0
    assert result.auto_accuracy == pytest.approx(0.5)
    assert result.false_accepts == 1
    assert result.false_rejects == 1
    assert result.false_acceptance_rate == pytest.approx(0.5)
    assert result.false_rejection_rate == pytest.approx(0.5)
    assert result.expected_cost == pytest.approx(1.5)


def test_review_margin_routes_uncertain_cases_instead_of_counting_errors():
    result = evaluate_review_policy(
        [0.9, 0.58, 0.52, 0.1],
        [True, False, True, False],
        threshold=0.5,
        review_margin=0.1,
        review_cost=0.25,
    )

    assert result.auto_count == 2
    assert result.review_count == 2
    assert result.coverage == pytest.approx(0.5)
    assert result.auto_accuracy == pytest.approx(1.0)
    assert result.false_accepts == 0
    assert result.false_rejects == 0
    assert result.expected_cost == pytest.approx(0.125)


def test_policy_selection_beats_fixed_no_review_policy():
    scores = [0.95, 0.82, 0.61, 0.54, 0.43, 0.15]
    labels = [True, False, True, False, False, False]
    baseline = evaluate_review_policy(scores, labels, threshold=0.5)

    selection = select_review_policy(
        scores,
        labels,
        min_coverage=0.5,
        review_margins=(0.0, 0.1, 0.2),
    )

    assert selection.policy.coverage >= 0.5
    assert selection.policy.expected_cost <= baseline.expected_cost
    assert selection.candidates_evaluated > 1
    assert "ReviewPolicySelection" in selection.table()
    assert "false_acceptance_rate" in selection.policy.table()


def test_expensive_review_selects_full_coverage():
    selection = select_review_policy(
        [0.9, 0.7, 0.3, 0.1],
        [True, True, False, False],
        review_cost=100.0,
        min_coverage=0.0,
        review_margins=(0.0, 0.2),
    )
    assert selection.policy.review_margin == 0.0
    assert selection.policy.coverage == 1.0
    assert selection.policy.expected_cost == 0.0


def test_score_labeled_samples_uses_judge_and_labels():
    calls = 0

    def complete(prompt: str) -> str:
        nonlocal calls
        calls += 1
        score = 5 if "good" in prompt else 1
        return f"SCORE: {score}\nREASON: fixture"

    judge = JudgeDimension(complete=complete, rubric="quality", cache={})
    samples = [
        CalibrationSample("good", human_label=True),
        CalibrationSample("bad", human_label=False),
    ]
    scores, labels = score_labeled_samples(judge, samples)
    # A second pass should hit JudgeDimension's prompt cache.
    score_labeled_samples(judge, samples)

    assert scores == [1.0, 0.2]
    assert labels == [True, False]
    assert calls == 2


@pytest.mark.parametrize(
    ("scores", "labels", "message"),
    [
        ([], [], "non-empty"),
        ([0.5], [True, False], "equal length"),
        ([1.1], [True], r"in \[0, 1\]"),
    ],
)
def test_policy_input_validation(scores, labels, message):
    with pytest.raises(ValueError, match=message):
        evaluate_review_policy(scores, labels, threshold=0.5)


def test_policy_parameter_validation():
    with pytest.raises(ValueError, match="threshold"):
        evaluate_review_policy([0.5], [True], threshold=1.1)
    with pytest.raises(ValueError, match="review_margin"):
        evaluate_review_policy([0.5], [True], threshold=0.5, review_margin=-0.1)
    with pytest.raises(ValueError, match="costs"):
        evaluate_review_policy([0.5], [True], threshold=0.5, review_cost=-1.0)
    with pytest.raises(ValueError, match="min_coverage"):
        select_review_policy([0.5], [True], min_coverage=1.1)
    with pytest.raises(ValueError, match="review_margins"):
        select_review_policy([0.5], [True], review_margins=())
    with pytest.raises(ValueError, match="max_thresholds"):
        select_review_policy([0.5], [True], max_thresholds=1)


def test_score_labeled_samples_requires_human_labels():
    judge = JudgeDimension(lambda _: "SCORE: 5", rubric="quality")
    with pytest.raises(ValueError, match="human_label"):
        score_labeled_samples(judge, [CalibrationSample("unlabeled")])
