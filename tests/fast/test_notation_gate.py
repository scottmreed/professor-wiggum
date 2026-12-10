"""Notation checks on a proposed step: stereo drawn flat, and a SMIRKS that
reacts a species the reaction does not have. Enforced on the first proposal
round of a step, reported afterwards."""
from __future__ import annotations

import threading
from typing import Any, Dict, List

import pytest

from mechanistic_agent.core.coordinator import RunCoordinator
from mechanistic_agent.core.db import RunStore
from mechanistic_agent.core.spectators import rejection_note
from mechanistic_agent.core.types import (
    BranchCandidate,
    RunState,
    StepResult,
    StepValidationCheck,
    StepValidationResult,
)

CHIRAL = "C[C@H](O)[C@@H](N)CC"      # two defined centres
FLAT = "CC(O)C(N)CC"                 # the same molecule drawn without them
START = [CHIRAL, "[OH-]"]


@pytest.fixture(autouse=True)
def _python_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MECHANISTIC_CHEMISTRY_BACKEND", "python")


def _coordinator(tmp_path, *, mode: str = "unverified", **config: Any):
    store = RunStore(tmp_path / "data" / "mechanistic.db")
    run_id = store.create_run(
        mode=mode,
        input_payload={"starting_materials": START, "products": [], "temperature_celsius": 25.0, "ph": 7.0},
        config={"model": "gpt-4o-mini", "model_family": "openai", "max_steps": 6, "max_runtime_seconds": 60.0,
                "intermediate_prediction_enabled": True, "hide_products": True, **config},
        prompt_bundle_hash="p", skill_bundle_hash="s", memory_bundle_hash="m",
    )
    coordinator = RunCoordinator(store)
    state = coordinator._build_state(store.get_run_row(run_id))
    state.initialise()
    state.current_state = list(START)
    return store, run_id, coordinator, state


def _result(output: Dict[str, Any]) -> StepResult:
    result = StepResult(step_name="mechanism_synthesis", tool_name="predict_mechanistic_step", output=output)
    result.validation = StepValidationResult(checks=[StepValidationCheck(name="atom_balance", passed=True)])
    return result


def _events(store: RunStore, run_id: str, kind: str) -> List[Dict[str, Any]]:
    return [e["payload"] for e in store.list_events(run_id, limit=5000) if e["event_type"] == kind]


CANDIDATE = {"rank": 1, "candidate_id": "c1-r1-abc", "intermediate_smiles": FLAT}


def _flat_step() -> Dict[str, Any]:
    # A proton transfer far from both centres, with the product drawn flat.
    return {
        "current_state": list(START),
        "resulting_state": ["CC([O-])C(N)CC", "O"],
        "reaction_smirks": "[O:1][H:2].[OH-:3]>>[O-:1].[H:2][OH:3]",
    }


def test_a_result_drawn_without_any_stereo_is_marked(tmp_path) -> None:
    _store, _run_id, coordinator, state = _coordinator(tmp_path)
    output = _flat_step()
    coordinator._carry_stereo_into_output(state, CANDIDATE, output)
    assert output["stereo_flattened"]["before"]["defined"] == 2
    assert output["stereo_flattened"]["after"] == {"defined": 0, "undefined": 2}


def test_stereo_carry_restores_the_centres_so_nothing_is_marked(tmp_path) -> None:
    _store, _run_id, coordinator, state = _coordinator(tmp_path, stereo_carry_enabled=True)
    output = _flat_step()
    coordinator._carry_stereo_into_output(state, CANDIDATE, output)
    assert "stereo_flattened" not in output
    assert output["resulting_state"][0] == "C[C@H]([O-])[C@@H](N)CC" or "@" in output["resulting_state"][0]


def test_a_step_that_destroys_its_centres_is_not_marked(tmp_path) -> None:
    _store, _run_id, coordinator, state = _coordinator(tmp_path)
    # Both centres become sp2: nothing is left to draw stereo on.
    output = {"current_state": list(START), "resulting_state": ["CC(=O)C(=N)CC", "[OH-]"], "reaction_smirks": ""}
    coordinator._carry_stereo_into_output(state, CANDIDATE, output)
    assert "stereo_flattened" not in output


def test_the_first_round_rejects_a_flattened_result_and_says_why(tmp_path) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path)
    output = _flat_step()
    coordinator._carry_stereo_into_output(state, CANDIDATE, output)
    result = _result(output)
    coordinator._notation_checks(state, CANDIDATE, result, enforce=True)
    payload = result.validation.as_dict()
    assert payload["passed"] is False
    failed = [c for c in payload["checks"] if not c["passed"]]
    assert [c["name"] for c in failed] == ["stereo_retained"]
    assert "drops all 2 stereo descriptors" in failed[0]["details"]["message"]
    event = _events(store, run_id, "notation_check")[0]
    assert event["check"] == "stereo_retained" and event["enforced"] is True
    assert event["candidate_id"] == "c1-r1-abc"
    note = rejection_note(CANDIDATE, {"status": "failed", "failed_checks": ["stereo_retained"],
                                      "last_validation": payload})
    assert "stereo_retained: resulting_state drops all 2 stereo descriptors" in note
    assert "does not change" in note


def test_a_later_round_accepts_the_step_and_keeps_the_report(tmp_path) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path)
    output = _flat_step()
    coordinator._carry_stereo_into_output(state, CANDIDATE, output)
    result = _result(output)
    coordinator._notation_checks(state, CANDIDATE, result, enforce=False)
    assert result.validation.passed is True
    assert _events(store, run_id, "notation_check")[0]["enforced"] is False


def test_the_gate_can_be_switched_off(tmp_path) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path, notation_gate_enabled=False)
    output = _flat_step()
    coordinator._carry_stereo_into_output(state, CANDIDATE, output)
    result = _result(output)
    coordinator._notation_checks(state, CANDIDATE, result, enforce=True)
    assert result.validation.passed is True
    assert _events(store, run_id, "notation_check")[0]["enforced"] is False


def test_a_smirks_reactant_the_reaction_does_not_have_is_rejected(tmp_path) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path)
    output = {
        "current_state": list(START),
        "resulting_state": [CHIRAL, "[OH-]", "CCOC(C)=O"],
        # ethyl acetate chemistry, but the state holds neither acetyl chloride nor ethanol
        "reaction_smirks": "[CH3:1][C:2](=[O:3])[Cl:4].[CH3:5][CH2:6][OH:7]>>[CH3:1][C:2](=[O:3])[O:7][CH2:6][CH3:5].[Cl:4]",
    }
    result = _result(output)
    coordinator._notation_checks(state, CANDIDATE, result, enforce=True)
    failed = [c for c in result.validation.as_dict()["checks"] if not c["passed"]]
    assert [c["name"] for c in failed] == ["smirks_reactants"]
    assert sorted(failed[0]["details"]["absent"]) == ["CC(=O)Cl", "CCO"]
    assert "which current_state does not hold" in failed[0]["details"]["message"]
    assert _events(store, run_id, "notation_check")[0]["check"] == "smirks_reactants"


@pytest.mark.parametrize(
    "smirks",
    [
        # the state's own species, drawn without stereo
        "[CH3:1][CH:2]([OH:3])[CH:4]([NH2:5])[CH2:6][CH3:7].[OH-:8]>>[CH3:1][CH:2]([O-:3])[CH:4]([NH2:5])[CH2:6][CH3:7].[OH2:8]",
        # a reacting core only
        "[O:1][H:2].[O-:3]>>[O-:1].[H:2][O:3]",
        # the conjugate acid of a held species (water for hydroxide) and a small species
        "[OH2:1].[Cl-:2]>>[OH-:1].[Cl:2][H:3]",
        # a listed reagent (a starting material) the state no longer shows
        "[OH-:8].[OH-:9]>>[OH-:8].[OH-:9]",
    ],
)
def test_reactants_the_reaction_does_have_pass(tmp_path, smirks) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path)
    result = _result({"current_state": list(START), "resulting_state": list(START), "reaction_smirks": smirks})
    coordinator._notation_checks(state, CANDIDATE, result, enforce=True)
    assert result.validation.passed is True
    assert not _events(store, run_id, "notation_check")


def test_verified_runs_are_never_checked(tmp_path) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path, mode="verified")
    output = _flat_step()
    output["stereo_flattened"] = {"before": {"defined": 2, "undefined": 0}, "after": {"defined": 0, "undefined": 2}}
    result = _result(output)
    coordinator._notation_checks(state, CANDIDATE, result, enforce=True)
    assert result.validation.passed is True
    assert not _events(store, run_id, "notation_check")


class _Proposals:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, _state: RunState, template_guidance=None) -> StepResult:
        self.calls += 1
        if self.calls >= 3:
            output: Dict[str, Any] = {"step_classification": "final_step", "candidates": []}
        else:
            output = {"classification": "intermediate_step", "candidates": [
                {"rank": 1, "intermediate_smiles": f"round{self.calls}", "reaction_smirks": "",
                 "electron_pushes": [], "resulting_state": []}]}
        return StepResult(step_name="mechanism_step_proposal", tool_name="propose_mechanism_step",
                          output=output, source="llm")


def test_the_loop_enforces_on_the_first_round_of_a_step_only(tmp_path) -> None:
    store, run_id, coordinator, state = _coordinator(tmp_path, unattended=True, max_reproposals_per_step=2)
    coordinator.intermediate_agent = _Proposals()  # type: ignore[assignment]
    seen: List[Any] = []

    def _try(st: RunState, cand: Dict[str, Any], *_a: Any, **kwargs: Any) -> Dict[str, Any]:
        name = str(cand.get("intermediate_smiles"))
        seen.append((name, kwargs.get("notation_gate")))
        if name == "round1":  # rejected: the step is proposed again
            return {"status": "failed", "branch_candidate": None,
                    "last_validation": {"passed": False, "checks": [
                        {"name": "stereo_retained", "passed": False, "details": {"message": "flat"}}]},
                    "failed_checks": ["stereo_retained"], "validation_signature": "sig",
                    "candidate_rank": 1, "rescue_attempted": False, "rescue_outcome": "none",
                    "mechanism_output": {"current_state": list(st.current_state), "resulting_state": []}}
        resulting = ["C[C@H]([O-])[C@@H](N)CC", "O"]
        return {"status": "validated", "branch_candidate": BranchCandidate(
            rank=1, intermediate_smiles=name, intermediate_output=dict(cand),
            mechanism_output={"resulting_state": resulting, "contains_target_product": False},
            resulting_state=resulting, validation_summary={"passed": True}),
            "last_validation": {"passed": True}, "failed_checks": []}

    coordinator._try_candidate_with_retries = _try  # type: ignore[method-assign]
    coordinator._run_post_step_modules = lambda *_a, **_k: None  # type: ignore[method-assign]
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert seen == [("round1", True), ("round2", False)]
    notes = [e.get("rejection_notes") for e in _events(store, run_id, "mechanism_reproposal_requested")]
    assert notes and any("stereo_retained: flat" in str(n) for n in notes)
