from __future__ import annotations

import pytest

from llm_evalgate.bench.dashboard import render_dashboard, write_dashboard
from llm_evalgate.bench.gate import GateReport, GateRow
from llm_evalgate.bench.runner import BenchmarkResult
from llm_evalgate.bench.stats import ConfidenceInterval


def _result() -> BenchmarkResult:
    stratum = BenchmarkResult(
        predicted=[True, False],
        labels=[True, False],
        metrics={"accuracy": 1.0},
        n=2,
    )
    return BenchmarkResult(
        predicted=[True, True, False, False],
        labels=[True, False, True, False],
        metrics={"accuracy": 0.5, "f1": 0.5},
        n=4,
        intervals={
            "accuracy": ConfidenceInterval(0.5, 0.25, 0.75, 200),
            "f1": ConfidenceInterval(0.5, 0.20, 0.80, 200),
        },
        dataset_fingerprint="abc123",
        created_at="2026-01-02T03:04:05+00:00",
        strata={"finance & legal": stratum},
    )


def _gate() -> GateReport:
    row = GateRow(
        metric="accuracy",
        baseline=0.75,
        current=0.50,
        delta=-0.25,
        ci_low=-0.50,
        ci_high=-0.10,
        p_value=0.01,
        adjusted_p=0.02,
        verdict="fail",
    )
    return GateReport(
        passed=False,
        rows=[row],
        regressed_samples=[1, 2],
        warnings=["Small <slice> needs review."],
        stratum_rows={"finance & legal": [row]},
        correction="holm",
    )


def test_render_dashboard_contains_decision_evidence():
    html = render_dashboard(_result(), gate=_gate(), title="Release <candidate>")

    assert html.startswith("<!doctype html>")
    assert "Release &lt;candidate&gt;" in html
    assert "Gate FAIL" in html
    assert "0.250 to 0.750" in html
    assert "Raw p" in html
    assert "Adjusted p" in html
    assert "Rows are predicted labels" in html
    assert "Regressed samples: 2" in html
    assert "Small &lt;slice&gt; needs review." in html
    assert "finance &amp; legal" in html
    assert "Raw inputs are intentionally omitted" in html


def test_render_dashboard_omits_gate_section_when_not_supplied():
    html = render_dashboard(_result())

    assert "Benchmark complete" in html
    assert "Regression gate" not in html


def test_write_dashboard_returns_resolved_path(tmp_path):
    output = write_dashboard(tmp_path / "nested" / "report.html", _result())

    assert output.is_absolute()
    assert output.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_render_dashboard_rejects_unpaired_inputs():
    result = BenchmarkResult(
        predicted=[True],
        labels=[True, False],
        metrics={"accuracy": 0.5},
        n=2,
    )

    with pytest.raises(ValueError, match="equal length"):
        render_dashboard(result)
