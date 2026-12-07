"""CbyD run adapter: prediction extraction, pass-through checks, taxonomy, aggregation."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("rdkit")

from mechanistic_agent.cbyd import run_report  # noqa: E402

# (R)-1-phenylethanol from acetophenone; constitution-only key differs by stereo.
SM = ["CC(=O)c1ccccc1", "[BH4-]"]
PRODUCT_R = "C[C@@H](O)c1ccccc1"
PRODUCT_S = "C[C@H](O)c1ccccc1"
TRUTH = {"case_id": "cbyd_x", "products": [PRODUCT_R], "component": 7,
         "eligibility_reasons": ["low_mapping_confidence"], "tier": "A",
         "source_path": "data/routes/r.json", "source_json_pointer": "/synthesis/3"}


def _accepted(seq, index, resulting, **extra):
    return {"seq": seq, "event_type": "mechanism_step_accepted",
            "payload": {"step_index": index, "current_state": SM, "resulting_state": resulting, **extra}}


def _snapshot(events):
    return {"events": events, "step_outputs": []}


def _audit(grade="exact", unresolved=()):
    return {"seq": 99, "event_type": "mechanism_audit",
            "payload": {"grade": grade, "unresolved_steps": list(unresolved), "net_left": {}, "net_right": {},
                        "findings": [{"kind": "undo_step"}]}}


def _harness_result(**summary):
    return {"case_id": "cbyd_x", "run_id": "run1", "cost": {"total_cost": 0.5}, "latency_ms": 2000.0,
            "summary": {"quality": {"ratios": {"step_validity": 1.0}, "closure": {"grade": "exact"}}, **summary}}


def test_harness_uses_last_state_of_chosen_path_not_abandoned_branch():
    snap = _snapshot([
        _accepted(1, 1, ["C"]),
        _accepted(2, 2, ["CCCC"]),          # abandoned by the backtrack below
        _accepted(3, 1, [PRODUCT_R, "O"]),  # re-acceptance at step 1 drops step 2
        _audit(),
    ])
    row = run_report.score_result(_harness_result(), TRUTH, snap)
    assert row["predicted_products"] == [PRODUCT_R, "O"]
    assert row["top1_strict"] and row["failure"] == "correct"
    assert row["component"] == 7 and row["source_json_pointer"] == "/synthesis/3"
    assert row["mechanism_internal"]["audit_grade"] == "exact"
    assert row["mechanism_internal"]["audit_findings"] == ["undo_step"]
    assert row["cost_usd"] == 0.5


def test_wrong_stereo_and_wrong_constitution():
    stereo = run_report.score_result(_harness_result(), TRUTH, _snapshot([_accepted(1, 1, [PRODUCT_S]), _audit()]))
    assert stereo["failure"] == "wrong_stereo" and stereo["stereo_correct"] is False
    wrong = run_report.score_result(_harness_result(), TRUTH, _snapshot([_accepted(1, 1, ["CCO"]), _audit()]))
    assert wrong["failure"] == "wrong_constitution"


def test_strict_match_with_unresolved_audit_is_invalid_path():
    snap = _snapshot([_accepted(1, 1, [PRODUCT_R]), _audit("approximate", unresolved=[1])])
    row = run_report.score_result(_harness_result(), TRUTH, snap)
    assert row["top1_strict"] and row["path_invalid"] and row["failure"] == "invalid_path"


def test_no_steps_is_no_answer_and_runtime_limit_is_timeout():
    row = run_report.score_result(_harness_result(), TRUTH, _snapshot([]))
    assert row["abstained"] and row["failure"] == "no_answer"
    timed = run_report.score_result(
        _harness_result(failure_reason="runtime_limit_reached"), TRUTH,
        _snapshot([{"seq": 1, "event_type": "runtime_limit", "payload": {}}]))
    assert timed["failure"] == "timeout" and timed["qc_reasons"] == ["low_mapping_confidence"]


def test_baseline_reads_baseline_steps_and_closure():
    result = {"case_id": "cbyd_x", "run_id": None, "cost": {}, "latency_ms": 10.0,
              "summary": {"baseline_steps": [{"resulting_state": ["X"]}, {"resulting_state": [PRODUCT_R]}],
                          "quality": {"ratios": {"step_validity": 1.0}, "closure": {"grade": "approximate"}}}}
    row = run_report.score_result(result, TRUTH, None)
    assert row["predicted_products"] == [PRODUCT_R]
    assert row["mechanism_internal"]["audit_grade"] == "not_run"
    assert row["failure"] == "invalid_path"  # closure not exact/reconciled


def test_report_aggregates_by_component_and_counts_failures(tmp_path):
    split = tmp_path / "dev.jsonl"
    rows = [dict(TRUTH, case_id=f"c{i}", component=i // 2) for i in range(4)]
    split.write_text("\n".join(json.dumps(r) for r in rows))
    truth = run_report.load_truth(split)

    class Store:
        def list_eval_run_results(self, _):
            out = [dict(_harness_result(), case_id=f"c{i}", run_id=f"r{i}") for i in range(4)]
            return out + [dict(_harness_result(), case_id="not_in_split", run_id="r9")]

        def get_run_snapshot(self, run_id):
            state = [PRODUCT_R] if run_id in {"r0", "r1"} else ["CCO"]
            return _snapshot([_accepted(1, 1, state), _audit()])

        def get_eval_run(self, _):
            return {"id": "e1", "model": "m", "thinking_level": "low"}

    report = run_report.report_for_eval_run(Store(), "e1", truth, n_bootstrap=50)
    top1 = report["summary"]["metrics"]["top1_strict"]
    assert top1["n_cases"] == 4 and top1["n_clusters"] == 2 and top1["mean"] == 0.5
    assert report["failures"] == {"correct": 2, "wrong_constitution": 2}
    assert report["cases_without_truth"] == ["not_in_split"]
    assert report["cost"]["per_case_usd"] == 0.5
    assert report["benchmark"].startswith("CbyD product-blind")


def test_cli_refuses_sealed_split(tmp_path):
    from scripts import cbyd_run_report  # noqa: F401  (import path check below)

    sealed = tmp_path / "sealed" / "test_holdout.jsonl"
    with pytest.raises(SystemExit):
        cbyd_run_report.main(["--eval-run-id", "x", "--split-file", str(sealed)])


def test_baseline_uses_case_temperature_like_the_harness():
    from main import _case_temperature

    assert _case_temperature({"temperature_celsius": -78}, 25.0) == -78.0
    assert _case_temperature({}, 25.0) == 25.0
    assert _case_temperature({"temperature_celsius": "bad"}, 40.0) == 40.0
