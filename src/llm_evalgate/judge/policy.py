from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..bench.metrics import confusion_counts
from .calibration import CalibrationSample
from .dimension import JudgeDimension


@dataclass(frozen=True)
class ReviewPolicyMetrics:
    """Observed quality and cost for one judge threshold/review policy.

    Samples whose score falls within ``review_margin`` of ``threshold`` are
    routed to a human and therefore incur review cost instead of an automatic
    classification error. Error rates use the full labeled population as their
    denominator, so routing a dangerous case to review lowers the corresponding
    escaped-error rate.
    """

    threshold: float
    review_margin: float
    n: int
    auto_count: int
    review_count: int
    coverage: float
    auto_accuracy: float | None
    false_accepts: int
    false_rejects: int
    false_acceptance_rate: float | None
    false_rejection_rate: float | None
    expected_cost: float

    @property
    def review_rate(self) -> float:
        return self.review_count / self.n

    def table(self) -> str:
        accuracy = "n/a" if self.auto_accuracy is None else f"{self.auto_accuracy:.3f}"
        far = (
            "n/a"
            if self.false_acceptance_rate is None
            else f"{self.false_acceptance_rate:.3f}"
        )
        frr = (
            "n/a"
            if self.false_rejection_rate is None
            else f"{self.false_rejection_rate:.3f}"
        )
        return "\n".join(
            [
                f"n={self.n}",
                f"threshold              {self.threshold:.3f}",
                f"review_margin          {self.review_margin:.3f}",
                f"coverage               {self.coverage:.3f}",
                f"review_rate            {self.review_rate:.3f}",
                f"auto_accuracy          {accuracy}",
                f"false_acceptance_rate  {far}",
                f"false_rejection_rate   {frr}",
                f"expected_cost          {self.expected_cost:.3f}",
            ]
        )


@dataclass(frozen=True)
class ReviewPolicySelection:
    """The lowest-cost policy found on a labeled calibration set."""

    policy: ReviewPolicyMetrics
    candidates_evaluated: int
    min_coverage: float
    false_accept_cost: float
    false_reject_cost: float
    review_cost: float

    def table(self) -> str:
        return "\n".join(
            [
                "ReviewPolicySelection",
                f"candidates_evaluated   {self.candidates_evaluated}",
                f"min_coverage           {self.min_coverage:.3f}",
                f"false_accept_cost      {self.false_accept_cost:.3f}",
                f"false_reject_cost      {self.false_reject_cost:.3f}",
                f"review_cost            {self.review_cost:.3f}",
                self.policy.table(),
            ]
        )


def _validate_scores_labels(scores: Sequence[float], labels: Sequence[bool]) -> None:
    if len(scores) != len(labels):
        raise ValueError(
            f"scores and labels must be equal length; got {len(scores)} and {len(labels)}"
        )
    if not scores:
        raise ValueError("scores and labels must be non-empty")
    if any(score < 0.0 or score > 1.0 for score in scores):
        raise ValueError("scores must all be in [0, 1]")


def _validate_policy_inputs(
    threshold: float,
    review_margin: float,
    false_accept_cost: float,
    false_reject_cost: float,
    review_cost: float,
) -> None:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1]; got {threshold}")
    if not 0.0 <= review_margin <= 1.0:
        raise ValueError(f"review_margin must be in [0, 1]; got {review_margin}")
    costs = {
        "false_accept_cost": false_accept_cost,
        "false_reject_cost": false_reject_cost,
        "review_cost": review_cost,
    }
    invalid = {name: value for name, value in costs.items() if value < 0.0}
    if invalid:
        raise ValueError(f"costs must be non-negative; got {invalid}")


def evaluate_review_policy(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    threshold: float,
    review_margin: float = 0.0,
    false_accept_cost: float = 5.0,
    false_reject_cost: float = 1.0,
    review_cost: float = 0.25,
) -> ReviewPolicyMetrics:
    """Evaluate a cost-sensitive judge policy against human labels.

    ``True`` means the output passes. A false acceptance is therefore a judge
    passing an output that a human labeled as failing; its default cost is
    intentionally higher than a false rejection. Set ``review_margin`` above
    zero to route scores close to the threshold to a human.
    """

    _validate_scores_labels(scores, labels)
    _validate_policy_inputs(
        threshold,
        review_margin,
        false_accept_cost,
        false_reject_cost,
        review_cost,
    )

    auto_predicted: list[bool] = []
    auto_labels: list[bool] = []
    review_count = 0
    for score, label in zip(scores, labels):
        if review_margin > 0.0 and abs(score - threshold) <= review_margin:
            review_count += 1
            continue
        auto_predicted.append(score >= threshold)
        auto_labels.append(label)

    auto_count = len(auto_predicted)
    false_accepts = false_rejects = correct = 0
    if auto_count:
        counts = confusion_counts(auto_predicted, auto_labels)
        false_accepts = counts["fp"]
        false_rejects = counts["fn"]
        correct = counts["tp"] + counts["tn"]

    negatives = sum(1 for label in labels if not label)
    positives = len(labels) - negatives
    total_cost = (
        false_accepts * false_accept_cost
        + false_rejects * false_reject_cost
        + review_count * review_cost
    )
    n = len(scores)
    return ReviewPolicyMetrics(
        threshold=threshold,
        review_margin=review_margin,
        n=n,
        auto_count=auto_count,
        review_count=review_count,
        coverage=auto_count / n,
        auto_accuracy=correct / auto_count if auto_count else None,
        false_accepts=false_accepts,
        false_rejects=false_rejects,
        false_acceptance_rate=false_accepts / negatives if negatives else None,
        false_rejection_rate=false_rejects / positives if positives else None,
        expected_cost=total_cost / n,
    )


def _threshold_candidates(scores: Sequence[float], max_thresholds: int) -> list[float]:
    if max_thresholds < 2:
        raise ValueError(f"max_thresholds must be >= 2; got {max_thresholds}")
    unique = sorted(set(scores))
    candidates = [0.0]
    candidates.extend((left + right) / 2.0 for left, right in zip(unique, unique[1:]))
    candidates.append(1.0)
    candidates = sorted(set(candidates))
    if len(candidates) <= max_thresholds:
        return candidates

    # Continuous scores can create thousands of breakpoints. Preserve the full
    # range while bounding policy search to a reproducible quantile grid.
    last = len(candidates) - 1
    indices = {round(i * last / (max_thresholds - 1)) for i in range(max_thresholds)}
    return [candidates[i] for i in sorted(indices)]


def select_review_policy(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    false_accept_cost: float = 5.0,
    false_reject_cost: float = 1.0,
    review_cost: float = 0.25,
    min_coverage: float = 0.5,
    review_margins: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20),
    max_thresholds: int = 101,
) -> ReviewPolicySelection:
    """Choose a threshold and review margin on labeled calibration data.

    The selected policy minimizes expected per-sample cost subject to
    ``min_coverage``. Ties favor higher automatic accuracy and then greater
    coverage. Apply the returned policy to a separate holdout set with
    :func:`evaluate_review_policy`; selecting and reporting on the same samples
    would overstate deployment quality.
    """

    _validate_scores_labels(scores, labels)
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError(f"min_coverage must be in [0, 1]; got {min_coverage}")
    margins = sorted(set(review_margins))
    if not margins:
        raise ValueError("review_margins must be non-empty")
    for margin in margins:
        _validate_policy_inputs(
            threshold=0.5,
            review_margin=margin,
            false_accept_cost=false_accept_cost,
            false_reject_cost=false_reject_cost,
            review_cost=review_cost,
        )

    candidates: list[ReviewPolicyMetrics] = []
    candidates_evaluated = 0
    for threshold in _threshold_candidates(scores, max_thresholds):
        for margin in margins:
            candidates_evaluated += 1
            point = evaluate_review_policy(
                scores,
                labels,
                threshold=threshold,
                review_margin=margin,
                false_accept_cost=false_accept_cost,
                false_reject_cost=false_reject_cost,
                review_cost=review_cost,
            )
            if point.coverage + 1e-12 >= min_coverage:
                candidates.append(point)

    if not candidates:
        raise ValueError("no candidate policy satisfies min_coverage")

    def rank(point: ReviewPolicyMetrics) -> tuple[float, float, float, float, float]:
        accuracy = point.auto_accuracy if point.auto_accuracy is not None else -1.0
        return (
            point.expected_cost,
            -accuracy,
            -point.coverage,
            -point.threshold,
            point.review_margin,
        )

    selected = min(candidates, key=rank)
    return ReviewPolicySelection(
        policy=selected,
        candidates_evaluated=candidates_evaluated,
        min_coverage=min_coverage,
        false_accept_cost=false_accept_cost,
        false_reject_cost=false_reject_cost,
        review_cost=review_cost,
    )


def score_labeled_samples(
    judge: JudgeDimension, samples: Sequence[CalibrationSample]
) -> tuple[list[float], list[bool]]:
    """Score labeled samples once, using the judge cache when configured."""

    if not samples:
        raise ValueError("samples must be non-empty")
    if any(sample.human_label is None for sample in samples):
        raise ValueError("every sample must set human_label")
    scores = [judge.evaluate(sample.text)[0] for sample in samples]
    labels = [bool(sample.human_label) for sample in samples]
    return scores, labels
