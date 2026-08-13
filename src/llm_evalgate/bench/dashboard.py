"""Portable, decision-facing HTML reports for benchmark and gate results."""

from __future__ import annotations

from html import escape
from pathlib import Path

from .gate import GateReport, GateRow
from .metrics import confusion_counts
from .runner import BenchmarkResult

__all__ = ["render_dashboard", "write_dashboard"]


def _metric_rows(result: BenchmarkResult) -> str:
    rows: list[str] = []
    for name, value in result.metrics.items():
        interval = result.intervals.get(name) if result.intervals else None
        ci = (
            f"{interval.low:.3f} to {interval.high:.3f}"
            if interval is not None
            else "Not computed"
        )
        rows.append(
            "<tr>"
            f"<th scope=\"row\">{escape(name)}</th>"
            f"<td>{value:.3f}</td>"
            f"<td>{ci}</td>"
            "</tr>"
        )
    return "".join(rows)


def _confusion_matrix(result: BenchmarkResult) -> str:
    counts = confusion_counts(result.predicted, result.labels)
    return f"""
      <table class="matrix">
        <caption>Rows are predicted labels; columns are human labels.</caption>
        <thead><tr><th></th><th scope="col">Human pass</th>
        <th scope="col">Human fail</th></tr></thead>
        <tbody>
          <tr><th scope="row">Predicted pass</th><td>{counts['tp']}</td><td>{counts['fp']}</td></tr>
          <tr><th scope="row">Predicted fail</th><td>{counts['fn']}</td><td>{counts['tn']}</td></tr>
        </tbody>
      </table>
    """


def _gate_rows(rows: list[GateRow], *, stratum: str | None = None) -> str:
    rendered: list[str] = []
    for row in rows:
        stratum_cell = f"<td>{escape(stratum)}</td>" if stratum is not None else ""
        rendered.append(
            f'<tr class="verdict-{escape(row.verdict)}">'
            f"{stratum_cell}"
            f"<th scope=\"row\">{escape(row.metric)}</th>"
            f"<td>{row.baseline:.3f}</td>"
            f"<td>{row.current:.3f}</td>"
            f"<td>{row.delta:+.3f}</td>"
            f"<td>{row.ci_low:+.3f} to {row.ci_high:+.3f}</td>"
            f"<td>{row.p_value:.3f}</td>"
            f"<td>{row.adjusted_p:.3f}</td>"
            f"<td><span class=\"pill {escape(row.verdict)}\">"
            f"{escape(row.verdict.upper())}</span></td>"
            "</tr>"
        )
    return "".join(rendered)


def _gate_section(gate: GateReport | None) -> str:
    if gate is None:
        return ""

    has_strata = bool(gate.stratum_rows)
    stratum_header = '<th scope="col">Stratum</th>' if has_strata else ""
    rows = _gate_rows(gate.rows, stratum="Overall" if has_strata else None)
    for name, stratum_rows in gate.stratum_rows.items():
        rows += _gate_rows(stratum_rows, stratum=name)

    warnings = ""
    if gate.warnings:
        items = "".join(f"<li>{escape(warning)}</li>" for warning in gate.warnings)
        warnings = f'<div class="notice"><strong>Warnings</strong><ul>{items}</ul></div>'

    regressions = ""
    if gate.regressed_samples:
        regressions = (
            '<p class="muted">Regressed samples: '
            f"{len(gate.regressed_samples)} of the paired evaluation rows. "
            "Raw inputs are intentionally omitted from this report.</p>"
        )

    return f"""
    <section>
      <h2>Regression gate</h2>
      <p class="muted">Adjusted p-values use {escape(gate.correction)} correction.</p>
      <div class="table-wrap"><table>
        <thead><tr>{stratum_header}<th scope="col">Metric</th><th scope="col">Baseline</th>
        <th scope="col">Current</th><th scope="col">Delta</th><th scope="col">Delta CI</th>
        <th scope="col">Raw p</th><th scope="col">Adjusted p</th>
        <th scope="col">Verdict</th></tr></thead>
        <tbody>{rows}</tbody>
      </table></div>
      {regressions}
      {warnings}
    </section>
    """


def _strata_section(result: BenchmarkResult) -> str:
    if not result.strata:
        return ""

    metric_names = list(result.metrics)
    headers = "".join(f'<th scope="col">{escape(name)}</th>' for name in metric_names)
    rows: list[str] = []
    for name, stratum in result.strata.items():
        values = "".join(
            f"<td>{stratum.metrics[metric]:.3f}</td>" if metric in stratum.metrics else "<td>-</td>"
            for metric in metric_names
        )
        rows.append(
            f"<tr><th scope=\"row\">{escape(name)}</th><td>{stratum.n}</td>{values}</tr>"
        )

    return f"""
    <section>
      <h2>Slice performance</h2>
      <div class="table-wrap"><table>
        <thead><tr><th scope="col">Stratum</th><th scope="col">n</th>{headers}</tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </section>
    """


def render_dashboard(
    result: BenchmarkResult,
    *,
    gate: GateReport | None = None,
    title: str = "LLM evaluation report",
) -> str:
    """Render a self-contained, dependency-free HTML benchmark report.

    The report includes uncertainty, a confusion matrix, optional slice metrics,
    and an optional regression-gate decision. It embeds no scripts, remote assets,
    sample text, or sample metadata values, so it is safe to attach to a CI artifact
    or send to a reviewer without exposing evaluation inputs.
    """
    status = "PASS" if gate is None or gate.passed else "FAIL"
    status_class = "pass" if status == "PASS" else "fail"
    status_label = "Benchmark complete" if gate is None else f"Gate {status}"
    fingerprint = escape(result.dataset_fingerprint or "Not recorded")
    created_at = escape(result.created_at or "Not recorded")
    safe_title = escape(title)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>
    :root {{ color-scheme: light; --ink:#172033; --muted:#667085; --line:#dfe3ea;
      --panel:#f7f8fa; --pass:#067647; --pass-bg:#ecfdf3; --warn:#b54708;
      --warn-bg:#fffaeb; --fail:#b42318; --fail-bg:#fef3f2; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; color:var(--ink); background:#eef1f5; font:15px/1.5 system-ui,sans-serif; }}
    main {{ max-width:1100px; margin:40px auto; padding:0 20px 48px; }}
    header,section {{ background:white; border:1px solid var(--line); border-radius:14px;
      padding:24px; margin-bottom:18px; box-shadow:0 4px 16px #1018280a; }}
    h1,h2 {{ margin:0 0 12px; }} h1 {{ font-size:28px; }} h2 {{ font-size:19px; }}
    .eyebrow {{ color:var(--muted); font-size:12px; font-weight:700; letter-spacing:.08em;
      text-transform:uppercase; }}
    .summary {{ display:flex; align-items:center; justify-content:space-between; gap:16px; }}
    .pill {{ border-radius:999px; display:inline-block; font-size:12px; font-weight:750;
      padding:4px 9px; }}
    .pill.pass {{ color:var(--pass); background:var(--pass-bg); }}
    .pill.warn {{ color:var(--warn); background:var(--warn-bg); }}
    .pill.fail {{ color:var(--fail); background:var(--fail-bg); }}
    .facts {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px;
      margin-top:20px; }}
    .fact {{ background:var(--panel); border-radius:9px; padding:12px; overflow-wrap:anywhere; }}
    .fact b {{ display:block; font-size:12px; color:var(--muted); margin-bottom:3px; }}
    .grid {{ display:grid; grid-template-columns:1.3fr 1fr; gap:18px; }}
    .grid section {{ margin:0 0 18px; }} .table-wrap {{ overflow-x:auto; }}
    table {{ border-collapse:collapse; width:100%; }} caption {{ color:var(--muted);
      margin-bottom:8px; text-align:left; }}
    th,td {{ border-bottom:1px solid var(--line); padding:10px 12px; text-align:right;
      white-space:nowrap; }} th:first-child,td:first-child {{ text-align:left; }}
    thead th {{ color:var(--muted); font-size:12px; text-transform:uppercase; }}
    tbody tr:last-child th,tbody tr:last-child td {{ border-bottom:0; }}
    .matrix td {{ font-size:20px; font-weight:700; text-align:center; }}
    .muted {{ color:var(--muted); }} .notice {{ background:var(--warn-bg); border-radius:9px;
      color:#7a2e0e; margin-top:16px; padding:12px 14px; }} .notice ul {{ margin-bottom:0; }}
    @media (max-width:760px) {{ .grid,.facts {{ grid-template-columns:1fr; }}
      .summary {{ align-items:flex-start; flex-direction:column; }} }}
    @media print {{ body {{ background:white; }} main {{ margin:0; max-width:none; }}
      header,section {{ box-shadow:none; break-inside:avoid; }} }}
  </style>
</head>
<body><main>
  <header>
    <div class="summary"><div><div class="eyebrow">llm-evalgate</div><h1>{safe_title}</h1></div>
      <span class="pill {status_class}">{escape(status_label)}</span></div>
    <div class="facts">
      <div class="fact"><b>Samples</b>{result.n}</div>
      <div class="fact"><b>Dataset fingerprint</b>{fingerprint}</div>
      <div class="fact"><b>Created</b>{created_at}</div>
    </div>
  </header>
  <div class="grid">
    <section><h2>Metrics</h2><div class="table-wrap"><table>
      <thead><tr><th scope="col">Metric</th><th scope="col">Estimate</th>
      <th scope="col">Bootstrap CI</th></tr></thead>
      <tbody>{_metric_rows(result)}</tbody>
    </table></div></section>
    <section><h2>Confusion matrix</h2>{_confusion_matrix(result)}</section>
  </div>
  {_gate_section(gate)}
  {_strata_section(result)}
  <p class="muted">Generated by llm-evalgate. Review confidence intervals and slice results,
    not point estimates alone.</p>
</main></body>
</html>
"""


def write_dashboard(
    path: str | Path,
    result: BenchmarkResult,
    *,
    gate: GateReport | None = None,
    title: str = "LLM evaluation report",
) -> Path:
    """Write :func:`render_dashboard` to ``path`` and return the resolved path."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_dashboard(result, gate=gate, title=title), encoding="utf-8")
    return output.resolve()
