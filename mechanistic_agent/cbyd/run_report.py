"""CbyD run adapter (M1b): score stored eval runs with ``cbyd_quality_v1``.

Reads one eval run's case results from the Wiggum store, takes each case's
predicted product set, scores it with :func:`mechanistic_agent.cbyd.scoring.score_case`
against the evaluator-only truth of the frozen split, and aggregates with a
cluster bootstrap over the split's ``component`` field.

Predicted product set: the ``resulting_state`` of the last step of the chosen
path. Harness runs read it from the run snapshot (``quality_scoring.steps_from_snapshot``,
the same path quality_v1 grades: a re-acceptance drops later steps); baseline
runs from ``summary.baseline_steps``. Neither mode stores a separate product
list: with ``--hide-products`` the run ends when the model declares ``final_step``,
so the last state is the model's declared answer.

The run's own internal checks are passed through as reported, never re-graded
against CbyD (which has no mechanism): quality_v1 step validity and closure, the
harness ``mechanism_audit`` grade and its unresolved steps, and the audit's net
change. Baseline runs have no audit (``audit_grade = "not_run"``).

Failure taxonomy (one primary label per case, first that applies):
``timeout`` · ``no_answer`` · ``wrong_constitution`` · ``wrong_stereo`` ·
``invalid_path`` (strict product match but the path is unbalanced or has an
invalid step) · ``correct``. ``path_invalid`` and the case's QC
``eligibility_reasons`` are reported alongside, whatever the label.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from mechanistic_agent.cbyd.scoring import aggregate, score_case

REPORT_VERSION = "cbyd_run_report.v1"
FAILURE_LABELS = (
    "timeout",
    "no_answer",
    "wrong_constitution",
    "wrong_stereo",
    "invalid_path",
    "correct",
)
CLEAN_AUDIT_GRADES = {"exact", "reconciled"}
TIMEOUT_REASONS = {"runtime_limit_reached"}


def load_truth(split_path: Path) -> Dict[str, Dict[str, Any]]:
    """Evaluator-only truth by case id from a frozen split jsonl."""
    truth: Dict[str, Dict[str, Any]] = {}
    with open(split_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                truth[str(row["case_id"])] = row
    return truth


def recorded_products(truth_row: Mapping[str, Any]) -> List[str]:
    for key in ("products", "recorded_products", "product_smiles"):
        value = truth_row.get(key)
        if value:
            return [str(v) for v in (value if isinstance(value, list) else [value])]
    return []


def _last_resulting_state(steps: Sequence[Any]) -> Optional[List[str]]:
    if not steps:
        return None
    last = steps[-1]
    state = last.resulting_state if hasattr(last, "resulting_state") else (last or {}).get("resulting_state")
    return [str(s) for s in state or []] or None


def harness_prediction(snapshot: Mapping[str, Any]) -> Optional[List[str]]:
    from mechanistic_agent.quality_scoring import steps_from_snapshot

    return _last_resulting_state(steps_from_snapshot(snapshot))


def baseline_prediction(summary: Mapping[str, Any]) -> Optional[List[str]]:
    steps = summary.get("baseline_steps")
    return _last_resulting_state(steps if isinstance(steps, list) else [])


def _events(snapshot: Optional[Mapping[str, Any]], event_type: str) -> List[Mapping[str, Any]]:
    out = []
    for event in (snapshot or {}).get("events") or []:
        if str(event.get("event_type") or "") == event_type:
            payload = event.get("payload")
            out.append(payload if isinstance(payload, Mapping) else {})
    return out


def internal_checks(summary: Mapping[str, Any], snapshot: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The run's own checks, verbatim: step validity, audit grade, net change."""
    quality = summary.get("quality") if isinstance(summary.get("quality"), Mapping) else {}
    ratios = quality.get("ratios") if isinstance(quality.get("ratios"), Mapping) else {}
    closure = quality.get("closure") if isinstance(quality.get("closure"), Mapping) else {}
    checks: Dict[str, Any] = {
        "step_count": summary.get("n_mechanistic_steps", summary.get("step_count")),
        "step_validity": ratios.get("step_validity"),
        "quality_closure_grade": closure.get("grade"),
        "quality_v1_points": quality.get("points"),
        "audit_grade": "not_run",
        "unresolved_steps": [],
        "net_left": None,
        "net_right": None,
        "acceptance_kinds": {},
    }
    if snapshot is not None:
        audits = _events(snapshot, "mechanism_audit")
        if audits:
            audit = audits[-1]
            checks.update(
                audit_grade=audit.get("grade"),
                unresolved_steps=list(audit.get("unresolved_steps") or []),
                net_left=audit.get("net_left"),
                net_right=audit.get("net_right"),
                audit_findings=sorted({str(f.get("kind") or f.get("type") or "") for f in audit.get("findings") or []
                                       if isinstance(f, Mapping)} - {""}),
            )
        else:
            checks["audit_grade"] = "missing"
        from mechanistic_agent.core.mechanism_audit import chosen_path_from_events

        # The path the run ended on, not steps a backtrack or restart dropped.
        kinds = Counter(
            str(p.get("acceptance_kind") or "validated")
            for p in chosen_path_from_events(list(snapshot.get("events") or []))
        )
        checks["acceptance_kinds"] = dict(kinds)
    return checks


def path_invalid(checks: Mapping[str, Any]) -> bool:
    validity = checks.get("step_validity")
    if validity is not None and float(validity) < 1.0:
        return True
    grade = checks.get("audit_grade")
    if grade not in ("not_run", None):
        return grade not in CLEAN_AUDIT_GRADES or bool(checks.get("unresolved_steps"))
    closure = checks.get("quality_closure_grade")
    return closure is not None and closure not in CLEAN_AUDIT_GRADES


def timed_out(summary: Mapping[str, Any], snapshot: Optional[Mapping[str, Any]]) -> bool:
    if str(summary.get("failure_reason") or "") in TIMEOUT_REASONS:
        return True
    if snapshot is not None and _events(snapshot, "runtime_limit"):
        return True
    error = str(summary.get("error") or "").lower()
    return "timed out" in error or "timeout" in error


def failure_label(scored: Mapping[str, Any], *, timeout: bool, invalid: bool) -> str:
    if scored.get("abstained"):
        return "timeout" if timeout else "no_answer"
    if not scored.get("top1_relaxed"):
        return "wrong_constitution"
    if not scored.get("top1_strict"):
        return "wrong_stereo"
    return "invalid_path" if invalid else "correct"


def _cost(result: Mapping[str, Any]) -> Optional[float]:
    cost = result.get("cost")
    if cost is None and result.get("cost_json"):
        try:
            cost = json.loads(result["cost_json"])
        except (TypeError, ValueError):
            cost = None
    if isinstance(cost, Mapping) and cost.get("total_cost") is not None:
        return float(cost["total_cost"])
    return None


def score_result(
    result: Mapping[str, Any],
    truth_row: Mapping[str, Any],
    snapshot: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """One eval_run_results row -> one scored, triaged case row."""
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    if result.get("run_id"):
        predicted = harness_prediction(snapshot) if snapshot is not None else None
    else:
        predicted = baseline_prediction(summary)
    checks = internal_checks(summary, snapshot)
    scored = score_case(
        case_id=str(result.get("case_id")),
        recorded_products=recorded_products(truth_row),
        predicted_alternatives=[predicted] if predicted else [],
        mechanism=checks,
    )
    invalid = path_invalid(checks) if predicted else False
    timeout = timed_out(summary, snapshot)
    scored.update(
        run_id=result.get("run_id"),
        component=truth_row.get("component"),
        source_path=truth_row.get("source_path"),
        source_json_pointer=truth_row.get("source_json_pointer"),
        predicted_products=predicted or [],
        path_invalid=invalid,
        timed_out=timeout,
        failure=failure_label(scored, timeout=timeout, invalid=invalid),
        qc_reasons=list(truth_row.get("eligibility_reasons") or []),
        tier=truth_row.get("tier"),
        cost_usd=_cost(result),
        latency_ms=result.get("latency_ms"),
    )
    return scored


def build_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    eval_run: Optional[Mapping[str, Any]] = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    cluster = lambda row: row.get("component") if row.get("component") is not None else row.get("case_id")  # noqa: E731
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    latencies = [float(r["latency_ms"]) for r in rows if r.get("latency_ms")]
    run = dict(eval_run or {})
    return {
        "report_version": REPORT_VERSION,
        "benchmark": "CbyD product-blind (external literature benchmark)",
        "eval_run": {k: run.get(k) for k in ("id", "eval_set_id", "run_group_name", "model", "thinking_level",
                                              "harness_bundle_hash", "created_at")},
        "summary": aggregate(rows, cluster=cluster, k=1, n_bootstrap=n_bootstrap, seed=seed),
        "path_invalid_rate": cluster_mean(rows, "path_invalid", cluster, n_bootstrap, seed),
        "failures": dict(Counter(r["failure"] for r in rows)),
        "qc_reasons_by_failure": _qc_by_failure(rows),
        "cost": {
            "total_usd": round(sum(costs), 4) if costs else None,
            "per_case_usd": round(sum(costs) / len(costs), 4) if costs else None,
            "cases_with_cost": len(costs),
        },
        "wall_time": {
            "mean_case_s": round(sum(latencies) / len(latencies) / 1000.0, 1) if latencies else None,
            "total_case_s": round(sum(latencies) / 1000.0, 1) if latencies else None,
        },
        "cases": list(rows),
    }


def cluster_mean(rows, metric, cluster, n_bootstrap, seed):
    from mechanistic_agent.cbyd.scoring import cluster_bootstrap

    return cluster_bootstrap(rows, metric, cluster=cluster, n=n_bootstrap, seed=seed)


def _qc_by_failure(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Counter] = {}
    for row in rows:
        counter = out.setdefault(row["failure"], Counter())
        for reason in row.get("qc_reasons") or ["none"]:
            counter[reason] += 1
    return {k: dict(v) for k, v in out.items()}


def report_for_eval_run(store: Any, eval_run_id: str, truth: Mapping[str, Mapping[str, Any]], **kwargs: Any) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    for result in store.list_eval_run_results(eval_run_id):
        case_id = str(result.get("case_id"))
        truth_row = truth.get(case_id)
        if truth_row is None:
            missing.append(case_id)
            continue
        snapshot = store.get_run_snapshot(result["run_id"]) if result.get("run_id") else None
        rows.append(score_result(result, truth_row, snapshot))
    report = build_report(rows, eval_run=store.get_eval_run(eval_run_id), **kwargs)
    report["cases_without_truth"] = missing
    return report
