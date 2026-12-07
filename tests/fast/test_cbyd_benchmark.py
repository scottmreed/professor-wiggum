"""CbyD product-blind benchmark: import/QC, blindness, grouped splits, scoring, CLI.

All fixtures are tiny synthetic CbyD-shaped routes written into tmp_path; no
real CbyD data, no network, no model calls.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from mechanistic_agent.cbyd import blind, ingest, scoring, splits

COMMIT = "a" * 40
SENTINEL_DOI = "10.9999/SENTINEL-DOI-4242"
SENTINEL_ROUTE = "Sentinelomycin_2026_Gnome"


def _conditions(**overrides):
    base = {
        "raw_description": "Et3N; CH2Cl2; 0 °C to rt; 90%",
        "GENERAL_REAGENTS": ["Et3N"],
        "GENERAL_REAGENTS_SMILES": ["CCN(CC)CC"],
        "CATALYSTS": [], "CATALYSTS_SMILES": [],
        "LIGANDS": [], "LIGANDS_SMILES": [],
        "SOLVENTS": ["CH2Cl2"], "SOLVENTS_SMILES": ["ClCCl"],
        "MODIFIERS": [],
        "TEMPERATURE": ["0 °C to rt"],
        "YIELD": ["90%"],
    }
    base.update(overrides)
    return base


ESTER_MAPPED = "[CH3:1][CH2:2][OH:3].[CH3:4][C:5](=[O:6])Cl>>[CH3:1][CH2:2][O:3][C:5]([CH3:4])=[O:6]"
ESTER_PLAIN = "CCO.CC(=O)Cl>>CCOC(C)=O"


def _record(rid, mapped=ESTER_MAPPED, plain=ESTER_PLAIN, conf=0.95, conditions=None):
    return {
        "reaction_id": rid,
        "reaction_smiles": plain,
        "reaction_smiles_mapped": mapped,
        "mapping_confidence": conf,
        "conditions": _conditions() if conditions is None else conditions,
    }


def _write_route(repo: Path, name: str, records, *, title=None, doi="10.1/x"):
    routes = repo / "data" / "routes"
    routes.mkdir(parents=True, exist_ok=True)
    doc = {
        "background": {"name": title or name.split("_")[0], "author": name.split("_")[-1], "year": 2026,
                       "citation": f"J. Test 2026, {name}", "doi": doi},
        "synthesis": records,
    }
    (routes / f"{name}.json").write_text(json.dumps(doc))


def _cases(repo: Path):
    return [c.as_dict() for c in ingest.iter_cases(repo, COMMIT)]


# --------------------------------------------------------------------------- import / QC


def test_import_round_trip_pointers_ids_and_counts(tmp_path):
    repo = tmp_path / "cbyd"
    _write_route(repo, "Empty_2020_Nobody", [])
    _write_route(repo, "One_2021_Solo", [_record("One_1")])
    _write_route(repo, "Three_2022_Trio", [_record(f"Three_{i}") for i in range(3)])
    manifest = ingest.import_release(repo, tmp_path / "out", release="test", commit=COMMIT, copy_raw=True)
    assert manifest["n_route_files"] == 3 and manifest["n_records"] == 4
    assert manifest["source_commit"] == COMMIT and manifest["license"] == "CC BY 4.0"
    assert manifest["count_change"] is None and manifest["expected_counts"] is None
    cases = ingest.load_cases(tmp_path / "out" / COMMIT / "cases.jsonl")
    trio = [c for c in cases if c["route_id"] == "Three_2022_Trio"]
    assert [c["source_json_pointer"] for c in trio] == ["/synthesis/0", "/synthesis/1", "/synthesis/2"]
    assert [c["route_step_number"] for c in trio] == [1, 2, 3] and {c["route_step_count"] for c in trio} == {3}
    assert trio[1]["case_id"] == ingest.make_case_id(COMMIT, "data/routes/Three_2022_Trio.json", 1)
    assert trio[1]["case_id"].startswith("cbyd_") and "Three" not in trio[1]["case_id"]
    # raw records preserved byte-for-byte and read-only
    raw = tmp_path / "out" / COMMIT / "raw" / "data" / "routes" / "One_2021_Solo.json"
    assert raw.read_bytes() == (repo / "data" / "routes" / "One_2021_Solo.json").read_bytes()
    assert not os.access(raw, os.W_OK) or not (raw.stat().st_mode & stat.S_IWUSR)
    # re-import is idempotent; ids are stable
    again = ingest.import_release(repo, tmp_path / "out", release="test", commit=COMMIT)
    assert again["cases_sha256"] == manifest["cases_sha256"]


def test_count_mismatch_fails_loudly_unless_explained(tmp_path, monkeypatch):
    repo = tmp_path / "cbyd"
    _write_route(repo, "One_2021_Solo", [_record("One_1")])
    monkeypatch.setitem(ingest.EXPECTED_COUNTS, "vtest", (2, 9))
    with pytest.raises(ingest.CbydImportError, match="should have 2 routes"):
        ingest.import_release(repo, tmp_path / "out", release="vtest", commit=COMMIT, copy_raw=False)
    manifest = ingest.import_release(repo, tmp_path / "out", release="vtest", commit=COMMIT, copy_raw=False,
                                     allow_count_change="upstream added routes; reviewed")
    assert manifest["count_change"]["reason"].startswith("upstream added routes")


def test_non_git_source_needs_an_explicit_commit(tmp_path):
    repo = tmp_path / "cbyd"
    _write_route(repo, "One_2021_Solo", [_record("One_1")])
    with pytest.raises(ingest.CbydImportError, match="pinned source commit"):
        ingest.import_release(repo, tmp_path / "out", release="test")


@pytest.mark.parametrize(
    ("record", "tier", "reason"),
    [
        (_record("ok"), "A", None),
        (_record("lowconf", conf=0.4), "B", "low_mapping_confidence"),
        (_record("noconf", conf=None), "B", "missing_mapping_confidence"),
        (_record("nocond", conditions={}), "B", "no_conditions"),
        (_record("telescoped", conditions=_conditions(raw_description="TBAF; then Swern (2 steps)")), "B",
         "telescoped_record"),
        (_record("names", conditions=_conditions(GENERAL_REAGENTS=["Et3N", "Mystery"])), "B",
         "reagent_name_without_smiles"),
        (_record("multi", mapped="[CH3:1][CH2:2][OH:3].[CH3:4][C:5](=[O:6])Cl>>[CH3:1][CH2:2][O:3][C:5]([CH3:4])=[O:6].Cl",
                 plain="CCO.CC(=O)Cl>>CCOC(C)=O.Cl"), "B", "multicomponent_product"),
        (_record("collision", mapped="[CH3:1][CH2:1][OH:3].[CH3:4][C:5](=[O:6])Cl>>[CH3:1][CH2:2][O:3][C:5]([CH3:4])=[O:6]"),
         "C", "atom_map_collision"),
        (_record("element", mapped="[CH3:1][CH2:2][OH:3].[CH3:4][C:5](=[O:6])Cl>>[CH3:1][CH2:2][N:3][C:5]([CH3:4])=[O:6]"),
         "C", "map_element_mismatch"),
        (_record("garbage", mapped="not>a>reaction>at all", plain="nope"), "C", "unparseable_reaction_smiles"),
        (_record("badring", mapped="", plain="C1CC>>CC"), "C", "unparseable_reactant"),
        (_record("nochange", mapped="[CH3:1][OH:2]>>[CH3:1][OH:2]", plain="CO>>CO"), "C", "no_net_change"),
    ],
)
def test_qc_tiers_and_explicit_reasons(record, tier, reason):
    qc, reasons, _r, _a, _p = ingest.qc_record(record)
    assert ingest.tier_for(reasons) == tier, reasons
    if reason:
        assert reason in reasons
    else:
        assert reasons == []


def test_stereo_is_recorded_and_confidence_drop_table_shows_bias(tmp_path):
    repo = tmp_path / "cbyd"
    stereo = _record("st", mapped="[CH3:1][C@H:2]([OH:3])[CH2:7][CH3:8].[CH3:4][C:5](=[O:6])Cl>>"
                                    "[CH3:1][C@H:2]([O:3][C:5]([CH3:4])=[O:6])[CH2:7][CH3:8]",
                     plain="C[C@H](O)CC.CC(=O)Cl>>C[C@H](OC(C)=O)CC", conf=0.5)
    _write_route(repo, "Stereo_2020_Chiral", [stereo, _record("flat", conf=0.99)])
    cases = list(ingest.iter_cases(repo, COMMIT))
    assert cases[0].qc["stereo_in_product"] is True and cases[1].qc["stereo_in_product"] is False
    table = {row["threshold"]: row for row in ingest.confidence_drop_table(cases)}
    assert table[0.9]["dropped"] == 1 and table[0.9]["dropped_with_stereo_product"] == 1


# --------------------------------------------------------------------------- blindness


def _sentinel_case(tmp_path):
    repo = tmp_path / "cbyd"
    _write_route(repo, SENTINEL_ROUTE, [_record("Sentinelomycin_rxn_7")], title="Sentinelomycin", doi=SENTINEL_DOI)
    return _cases(repo)[0]


def test_blind_input_contains_only_model_visible_fields(tmp_path):
    case = _sentinel_case(tmp_path)
    payload = blind.build_blind_input(case)
    assert set(payload) <= blind.MODEL_VISIBLE_KEYS
    assert payload["id"] == case["case_id"]
    assert payload["temperature_celsius"] == 25.0  # "0 °C to rt" -> highest stated
    text = json.dumps(payload)
    for forbidden in (SENTINEL_DOI, SENTINEL_ROUTE, "Sentinelomycin", "Gnome", "data/routes", "CCOC(C)=O", ":1]"):
        assert forbidden not in text
    assert "CCN(CC)CC" in payload["starting_materials"]  # disclosed reagent
    assert "ClCCl" not in payload["starting_materials"]  # solvent withheld (no runtime field)
    assert blind.leak_findings(payload, case) == []


def test_leak_findings_catch_every_privileged_channel(tmp_path):
    case = _sentinel_case(tmp_path)
    base = blind.build_blind_input(case)
    assert "recorded_product_among_inputs" in blind.leak_findings(
        {**base, "starting_materials": base["starting_materials"] + ["CCOC(C)=O"]}, case)
    assert "recorded_product_among_inputs" in blind.leak_findings(
        {**base, "starting_materials": base["starting_materials"] + ["CCOC(C)=O.[Na+]"]}, case)
    assert "atom_map_tokens" in blind.leak_findings({**base, "starting_materials": ["[CH3:1][OH:2]"]}, case)
    assert "privileged:doi" in blind.leak_findings({**base, "id": SENTINEL_DOI}, case)
    assert "privileged:route_id" in blind.leak_findings({**base, "id": SENTINEL_ROUTE}, case)
    assert any(f.startswith("non_model_keys") for f in blind.leak_findings({**base, "products": ["CCOC(C)=O"]}, case))


def test_eval_template_has_no_metadata_and_refuses_leaky_cases(tmp_path):
    case = _sentinel_case(tmp_path)
    leaky = dict(case, case_id="cbyd_leaky", products=["CCN(CC)CC"])  # product equals a disclosed reagent
    template, rejected = blind.build_eval_template([case, leaky], name="cbyd_t_dev", version="t")
    assert [c["id"] for c in template["cases"]] == [case["case_id"]]
    assert rejected and rejected[0]["case_id"] == "cbyd_leaky"
    entry = template["cases"][0]
    assert set(entry) <= blind.ALLOWED_BLIND_KEYS  # no name/tags/notes/description
    assert entry["products"] == ["CCOC(C)=O"]  # evaluator truth, hidden at run time
    assert template["run_requirements"]["hide_products"] is True
    for forbidden in (SENTINEL_DOI, SENTINEL_ROUTE, "Sentinelomycin"):
        assert forbidden not in json.dumps(template)


def test_hidden_products_never_reach_the_run_state(tmp_path):
    """Spy at the coordinator boundary: the imported blind case with --hide-products."""
    from mechanistic_agent.core.coordinator import RunCoordinator
    from mechanistic_agent.core.db import RunStore

    case = _sentinel_case(tmp_path)
    entry = blind.build_eval_template([case], name="cbyd_t_dev", version="t")[0]["cases"][0]
    store = RunStore(tmp_path / "data" / "mechanistic.db")
    run_id = store.create_run(
        mode="unverified",
        input_payload={"starting_materials": entry["starting_materials"], "products": entry["products"],
                       "temperature_celsius": entry.get("temperature_celsius", 25.0), "example_id": entry["id"]},
        config={"model": "gpt-4o-mini", "model_family": "openai", "max_steps": 3, "hide_products": True},
        prompt_bundle_hash="p", skill_bundle_hash="s", memory_bundle_hash="m",
    )
    state = RunCoordinator(store)._build_state(store.get_run_row(run_id))
    visible = json.dumps({"sm": state.run_input.starting_materials, "products": state.run_input.products,
                          "example_id": state.run_input.example_id})
    assert state.run_input.products == []
    for forbidden in ("CCOC(C)=O", SENTINEL_DOI, SENTINEL_ROUTE, "Sentinelomycin"):
        assert forbidden not in visible


@pytest.mark.parametrize(
    ("values", "expected"),
    [(["rt"], 25.0), (["-78 °C"], -78.0), (["-78 °C to rt"], 25.0), (["80 °C"], 80.0), (["reflux"], None), ([], None)],
)
def test_temperature_parsing_never_guesses(values, expected):
    assert blind.parse_temperature(values) == expected


# --------------------------------------------------------------------------- splits


def _many_routes(repo: Path, n: int = 40):
    for i in range(n):
        records = []
        for k in range(3):
            length = 3 + i * 3 + k
            alcohol, aldehyde = "C" * length + "O", "C" * (length - 1) + "C=O"
            records.append(_record(f"R{i}_{k}", mapped=f"{alcohol}>>{aldehyde}", plain=f"{alcohol}>>{aldehyde}"))
        _write_route(repo, f"Target{i}_20{i:02d}_Author{i}", records)


def test_same_route_and_same_target_stay_together(tmp_path):
    repo = tmp_path / "cbyd"
    _many_routes(repo)
    _write_route(repo, "Target3_2099_Other", [_record("again", mapped="CCCCO>>CCCC=O", plain="CCCCO>>CCCC=O")],
                 title="(-)-Target3")
    cases = _cases(repo)
    result = splits.build_splits(cases, seed=7)
    by_route = {}
    for c in cases:
        if c["case_id"] in result.assignments:
            by_route.setdefault(c["route_id"].split("_")[0], set()).add(result.assignments[c["case_id"]])
    assert all(len(s) == 1 for s in by_route.values()), by_route
    assert splits.normalize_target("(-)-Target3") == splits.normalize_target("Target3")


def test_duplicate_transformation_in_another_route_never_crosses_into_a_frozen_split(tmp_path):
    repo = tmp_path / "cbyd"
    _many_routes(repo)
    # Route 0's first transformation again under an unrelated route and target.
    _write_route(repo, "Unrelated_1999_Elsewhere", [_record("dup", mapped="CCCO>>CCC=O", plain="CCCO>>CCC=O")])
    cases = _cases(repo)
    original = next(c["case_id"] for c in cases if c["reaction_id"] == "R0_0")
    dup = next(c["case_id"] for c in cases if c["reaction_id"] == "dup")
    saw_exclusion = False
    for seed in range(40):
        result = splits.build_splits(cases, seed=seed)
        report = splits.leakage_report(result)
        assert report["leak_free"], report
        a, b = result.assignments.get(original), result.assignments.get(dup)
        frozen = {"calibration", "test_holdout"}
        if a and b and a != b:
            assert a not in frozen and b not in frozen
        if original in result.excluded or dup in result.excluded:
            saw_exclusion = True
            reason = (result.excluded.get(original) or result.excluded.get(dup))[0]
            assert "shared_with" in reason
    assert saw_exclusion, "fixture never exercised the pruning path"


def test_split_assignment_is_deterministic_and_quarantine_is_skipped(tmp_path):
    repo = tmp_path / "cbyd"
    _many_routes(repo, 12)
    _write_route(repo, "Broken_2000_Bad", [_record("bad", mapped="nope", plain="nope")])
    cases = _cases(repo)
    one = splits.build_splits(cases, seed=11).assignments
    two = splits.build_splits(list(reversed(cases)), seed=11).assignments
    assert one == two
    bad = next(c["case_id"] for c in cases if c["reaction_id"] == "bad")
    assert bad not in one


def test_frozen_suite_seals_holdout_and_logs_exposure(tmp_path):
    repo = tmp_path / "cbyd"
    _many_routes(repo)
    cases = _cases(repo)
    result = splits.build_splits(cases, seed=3, fractions={"explore": 0.1, "dev": 0.3, "calibration": 0.1,
                                                           "test_holdout": 0.5})
    suite = tmp_path / "suite"
    manifest = splits.write_splits(cases, result, suite, seed=3, suite="t1", cases_sha256="x", source_commit=COMMIT,
                                   fractions={"explore": 0.1, "dev": 0.3, "calibration": 0.1, "test_holdout": 0.5})
    assert manifest["splits"]["test_holdout"]["sealed"] is True
    assert manifest["splits"]["dev"]["tunable"] is True and not manifest["splits"]["calibration"]["tunable"]
    assert manifest["leakage"]["leak_free"] is True
    sealed = suite / "sealed" / "test_holdout.jsonl"
    assert not (sealed.stat().st_mode & stat.S_IWUSR)
    with pytest.raises(splits.SplitAccessError):
        splits.load_split(suite, "test_holdout")
    assert not (suite / "holdout_exposure.jsonl").exists()
    rows = splits.load_split(suite, "test_holdout", official_run_reason="release candidate rc1", actor="scott")
    assert len(rows) == manifest["splits"]["test_holdout"]["n_cases"]
    log = [json.loads(x) for x in (suite / "holdout_exposure.jsonl").read_text().splitlines()]
    assert log[0]["actor"] == "scott" and log[0]["reason"] == "release candidate rc1"
    with pytest.raises(FileExistsError):
        splits.write_splits(cases, result, suite, seed=3, suite="t1", cases_sha256="x", source_commit=COMMIT)


# --------------------------------------------------------------------------- scoring


def test_strict_and_relaxed_product_comparison():
    recorded = ["C[C@H](OC(C)=O)CC"]
    exact = scoring.compare_products(["C[C@H](OC(C)=O)CC"], recorded)
    assert exact["major_strict"] and exact["stereo_correct"] is True
    wrong_stereo = scoring.compare_products(["C[C@@H](OC(C)=O)CC"], recorded)
    assert not wrong_stereo["major_strict"] and wrong_stereo["major_relaxed"]
    assert wrong_stereo["stereo_correct"] is False
    charged = scoring.compare_products(["CCC(C)OC(C)=O.[Na+]"], recorded)
    assert charged["major_relaxed"] and charged["stereo_correct"] is False
    miss = scoring.compare_products(["CCO"], recorded)
    assert not miss["major_relaxed"] and miss["stereo_correct"] is None


def test_score_case_never_invents_a_reference_mechanism_score():
    row = scoring.score_case(case_id="c1", recorded_products=["CCOC(C)=O"],
                             predicted_alternatives=[["CCO"], ["CCOC(C)=O"]], k=2,
                             mechanism={"step_validity": 1.0})
    assert row["top1_strict"] is False and row["top2_strict"] is True
    assert row["mechanism_reference"] is None
    assert row["mechanism_reference_status"] == "not_available_in_source"
    assert row["mechanism_internal"] == {"step_validity": 1.0}
    abstain = scoring.score_case(case_id="c2", recorded_products=["CCOC(C)=O"], predicted_alternatives=[])
    assert abstain["abstained"] and not abstain["top1_strict"]


def test_cluster_bootstrap_resamples_clusters_not_cases():
    rows = [{"top1_strict": True, "component": 1}] * 9 + [{"top1_strict": False, "component": 2}]
    out = scoring.cluster_bootstrap(rows, "top1_strict", cluster=lambda r: r["component"], n=200, seed=1)
    assert out["n_clusters"] == 2 and out["n_cases"] == 10
    assert out["mean"] == pytest.approx(0.9)
    assert out["ci"][0] == 0.0 and out["ci"][1] == 1.0  # two clusters: whole-cluster draws only
    agg = scoring.aggregate(rows, cluster=lambda r: r["component"], n_bootstrap=50)
    assert agg["metric_version"] == "cbyd_quality_v1" and set(agg["comparator_policies"]) == {"strict", "relaxed"}


# --------------------------------------------------------------------------- CLI


def test_cli_end_to_end_and_sealed_export_refusal(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cbyd_benchmark_cli", Path(__file__).resolve().parents[2] / "scripts" / "cbyd_benchmark.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    repo = tmp_path / "cbyd"
    _many_routes(repo)
    ext = tmp_path / "ext"
    assert cli.main(["import", "--source", str(repo), "--commit", COMMIT, "--release", "test",
                     "--out", str(ext), "--no-raw-copy"]) == 0
    suite = tmp_path / "suite"
    assert cli.main(["splits", "--commit", COMMIT, "--suite", "t1", "--seed", "5",
                     "--cases-dir", str(ext / COMMIT), "--out", str(suite)]) == 0
    out = tmp_path / "dev.json"
    assert cli.main(["export-eval", "--suite", "t1", "--suite-dir", str(suite), "--split", "dev",
                     "--tier", "A", "B", "--out", str(out)]) == 0
    template = json.loads(out.read_text())
    assert template["split"] == "dev" and template["run_requirements"]["hide_products"] is True
    assert all(set(c) <= blind.ALLOWED_BLIND_KEYS for c in template["cases"])
    assert cli.main(["export-eval", "--suite", "t1", "--suite-dir", str(suite), "--split", "test_holdout",
                     "--out", str(tmp_path / "h.json")]) == 2
    assert "sealed" in capsys.readouterr().err
    assert not (tmp_path / "h.json").exists()
