"""Second path: what an unattended run does at a dead end instead of pausing.

An eval, bridge or embedded run has nobody to resume a pause. With
``RunConfig.unattended`` the coordinator takes a stored alternative, then
restarts the path from the start of the loop, and keeps the better path.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

import pytest

from mechanistic_agent.core.coordinator import RunCoordinator, _RunPaused
from mechanistic_agent.core.db import RunStore
from mechanistic_agent.core.mechanism_audit import chosen_path_from_events
from mechanistic_agent.core.observatory import build_observatory
from mechanistic_agent.core.types import BranchCandidate, RunState, StepResult

START = ["CCBr", "[OH-]"]


@pytest.fixture(autouse=True)
def _python_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MECHANISTIC_CHEMISTRY_BACKEND", "python")


class _Proposals:
    """Proposal agent that offers one named candidate per round and records the guidance."""

    def __init__(self, rounds: List[Any]) -> None:
        self.rounds = rounds
        self.guidance: List[Dict[str, Any]] = []

    def run(self, _state: RunState, template_guidance: Optional[Dict[str, Any]] = None) -> StepResult:
        item = self.rounds[min(len(self.guidance), len(self.rounds) - 1)]
        self.guidance.append(dict(template_guidance or {}))
        if item == "FINAL":
            output: Dict[str, Any] = {"step_classification": "final_step", "candidates": []}
        elif item == "NO_ANSWER":
            # What tools.propose_intermediates returns when no model answered.
            output = {"status": "fallback", "non_executable_fallback": True, "no_model_response": True,
                      "error": "LLM call failed: agent-bridge: responder failed", "intermediates": [], "candidates": []}
        elif item == "REJECTED":
            # Every candidate refused before validation (no executable candidate).
            output = {
                "classification": "intermediate_step",
                "candidates": [],
                "rejected_candidates": [{"rank": 1, "intermediate_smiles": "[Na+]",
                                         "reason": "intermediate_degenerate_species"}],
            }
        else:
            names = item if isinstance(item, list) else [item]
            output = {
                "classification": "intermediate_step",
                "candidates": [
                    {"rank": rank, "intermediate_smiles": name, "reaction_smirks": "", "electron_pushes": [],
                     "resulting_state": []}
                    for rank, name in enumerate(names, start=1)
                ],
            }
        return StepResult(step_name="mechanism_step_proposal", tool_name="propose_mechanism_step",
                          output=output, source="llm")


def _setup(tmp_path, proposals: _Proposals, outcomes: Dict[str, Any], **config: Any):
    """``outcomes`` maps a candidate name to its resulting state, or to None for a
    candidate that fails validation."""
    store = RunStore(tmp_path / "data" / "mechanistic.db")
    run_id = store.create_run(
        mode="unverified",
        input_payload={"starting_materials": START, "products": [], "temperature_celsius": 25.0, "ph": 7.0},
        config={"model": "gpt-4o-mini", "model_family": "openai", "max_steps": 6, "max_runtime_seconds": 60.0,
                "intermediate_prediction_enabled": True, "hide_products": True, "max_reproposals_per_step": 1,
                "unattended": True, **config},
        prompt_bundle_hash="p", skill_bundle_hash="s", memory_bundle_hash="m",
    )
    coordinator = RunCoordinator(store)
    state = coordinator._build_state(store.get_run_row(run_id))
    state.initialise()
    state.current_state = list(START)
    coordinator.intermediate_agent = proposals  # type: ignore[assignment]

    def _try(st: RunState, cand: Dict[str, Any], *_a: Any, **_k: Any) -> Dict[str, Any]:
        name = str(cand.get("intermediate_smiles"))
        resulting = outcomes[name]
        if isinstance(resulting, tuple):
            # ("balance_only", state): fails atom balance and nothing else.
            _kind, flagged_state = resulting
            return {
                "status": "failed", "branch_candidate": None,
                "last_validation": {"passed": False, "checks": [
                    {"name": "atom_balance", "passed": False, "details": {"error": "surplus C1"}},
                    {"name": "bond_electron", "passed": True},
                    {"name": "state_progress", "passed": True},
                ]},
                "failed_checks": ["atom_balance"], "validation_signature": f"sig-{name}",
                "candidate_rank": int(cand.get("rank") or 1), "rescue_attempted": False, "rescue_outcome": "none",
                "mechanism_output": {"current_state": list(st.current_state), "resulting_state": list(flagged_state),
                                     "contains_target_product": False},
            }
        if resulting is None:
            return {
                "status": "failed", "branch_candidate": None,
                "last_validation": {"passed": False, "checks": [{"name": "atom_balance", "passed": False,
                                                                   "details": {"deficit": {"C": 1}, "surplus": {}}}]},
                "failed_checks": ["atom_balance"], "validation_signature": f"sig-{name}",
                "candidate_rank": int(cand.get("rank") or 1), "rescue_attempted": False, "rescue_outcome": "none",
                "mechanism_output": {"current_state": list(st.current_state), "resulting_state": []},
            }
        return {
            "status": "validated",
            "branch_candidate": BranchCandidate(
                rank=int(cand.get("rank") or 1), intermediate_smiles=name, intermediate_output=dict(cand),
                mechanism_output={"resulting_state": list(resulting), "contains_target_product": False},
                resulting_state=list(resulting), validation_summary={"passed": True},
            ),
            "last_validation": {"passed": True}, "failed_checks": [],
        }

    coordinator._try_candidate_with_retries = _try  # type: ignore[method-assign]
    coordinator._run_post_step_modules = lambda *_a, **_k: None  # type: ignore[method-assign]
    return store, run_id, coordinator, state


def _events(store: RunStore, run_id: str, kind: str) -> List[Dict[str, Any]]:
    return [e["payload"] for e in store.list_events(run_id, limit=5000) if e["event_type"] == kind]


def _path(store: RunStore, run_id: str) -> List[str]:
    return [str(p.get("predicted_intermediate")) for p in chosen_path_from_events(store.list_events(run_id, limit=5000))]


BALANCED_1 = ["CCO", "[Br-]"]                 # CCBr + OH-  ->  CCO + Br-
ALKENE = ["C=C", "O", "[Br-]"]                # the E2 outcome of the same pair, also balanced
UNBALANCED = ["CCOC", "[Br-]"]                # a carbon from nowhere


def test_dead_end_with_a_stored_alternative_backtracks_and_continues(tmp_path) -> None:
    # Step 1 offers two validated candidates; the first leads to a dead end at step 2.
    proposals = _Proposals([["CCO", "C=C"], "dead", "dead", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "C=C": ALKENE, "dead": None}
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    assert len(_events(store, run_id, "backtrack")) == 1
    assert not _events(store, run_id, "path_restarted")
    assert not _events(store, run_id, "run_paused")
    assert _path(store, run_id) == ["C=C"]
    assert state.declared_complete is True
    assert state.current_state == ALKENE
    kinds = [p["acceptance_kind"] for p in _events(store, run_id, "mechanism_step_accepted")]
    assert kinds == ["validated", "backtrack_alternative"]


def test_dead_end_without_an_alternative_restarts_the_path_once(tmp_path) -> None:
    # Path 1: A then a dead end. Path 2 (after the restart): B, then the model finishes.
    proposals = _Proposals(["CCO", "dead", "dead", "C=C", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "C=C": ALKENE, "dead": None}
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    (restart,) = _events(store, run_id, "path_restarted")
    assert restart["from_step"] == 0 and restart["reason"] == "retry_exhausted"
    assert restart["restart_count"] == 1 and restart["dead_end_step"] == 2 and restart["steps_abandoned"] == 1
    # The first proposal after the restart is told what happened; later steps are not.
    restart_turn = proposals.guidance[3]
    assert restart_turn["path_restart_note"].startswith("NEW ATTEMPT")
    assert "no step 2 passed the checks" in restart_turn["path_restart_note"]
    assert "rejection_notes" not in restart_turn, "the dead end's reproposal hints belong to the old path"
    assert "path_restart_note" not in proposals.guidance[4]
    assert _path(store, run_id) == ["C=C"]
    assert state.declared_complete is True and state.path_restarts == 1
    (selected,) = _events(store, run_id, "path_selected")
    assert selected["kept"] == "latest"


def test_second_dead_end_ends_the_run_and_keeps_the_path_that_got_further(tmp_path) -> None:
    # Path 1 accepts one step, path 2 accepts none: path 1 stays the run's result.
    proposals = _Proposals(["CCO", "dead", "dead", "dead"])
    store, run_id, coordinator, state = _setup(tmp_path, proposals, {"CCO": BALANCED_1, "dead": None})
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    assert len(_events(store, run_id, "path_restarted")) == 1, "the restart budget is 1"
    (selected,) = _events(store, run_id, "path_selected")
    assert selected["kept"] == "earlier"
    assert selected["earlier"]["steps"] == 1 and selected["latest"]["steps"] == 0
    assert _path(store, run_id) == ["CCO"]
    assert state.current_state == BALANCED_1 and state.step_index == 1
    restored = [p for p in _events(store, run_id, "mechanism_step_accepted") if p.get("restored")]
    assert len(restored) == 1
    assert len(_events(store, run_id, "run_paused")) == 1


def test_attended_run_still_pauses_at_the_dead_end(tmp_path) -> None:
    proposals = _Proposals(["CCO", "dead", "dead"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "dead": None}, unattended=False
    )
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert not _events(store, run_id, "path_restarted")
    assert not _events(store, run_id, "path_selected")
    assert _events(store, run_id, "run_paused")


def test_restart_budget_of_zero_turns_restarts_off(tmp_path) -> None:
    proposals = _Proposals(["CCO", "dead", "dead"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "dead": None}, max_path_restarts=0
    )
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert not _events(store, run_id, "path_restarted")


def test_finished_path_with_an_unbalanced_equation_gets_a_second_attempt_and_the_better_one_is_kept(tmp_path) -> None:
    # Path 1 finishes on a state that conjures a carbon; path 2 finishes balanced.
    proposals = _Proposals(["CCOC", "FINAL", "CCO", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCOC": UNBALANCED, "CCO": BALANCED_1}, restart_on_poor_audit=True
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    (restart,) = _events(store, run_id, "path_restarted")
    assert restart["reason"] == "poor_audit"
    assert "does not balance" in proposals.guidance[2]["path_restart_note"]
    (selected,) = _events(store, run_id, "path_selected")
    assert selected["kept"] == "latest"
    assert selected["earlier"]["grade"] == "approximate" and selected["latest"]["grade"] == "exact"
    assert _path(store, run_id) == ["CCO"]
    assert state.declared_complete is True and state.current_state == BALANCED_1
    assert len(_events(store, run_id, "mechanism_declared_complete")) == 1


def test_first_finished_path_is_restored_when_the_second_attempt_is_no_better(tmp_path) -> None:
    # Path 1 finishes unbalanced; path 2 dead-ends at its first step.
    proposals = _Proposals(["CCOC", "FINAL", "dead", "dead"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCOC": UNBALANCED, "dead": None}, restart_on_poor_audit=True
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    (selected,) = _events(store, run_id, "path_selected")
    assert selected["kept"] == "earlier"
    assert _path(store, run_id) == ["CCOC"]
    assert state.declared_complete is True
    assert state.current_state == UNBALANCED and state.step_index == 1
    assert not _events(store, run_id, "run_paused"), "a finished path is the result; the run does not pause"
    declared = _events(store, run_id, "mechanism_declared_complete")
    assert len(declared) == 1 and declared[0]["restored"] is True


def test_unbalanced_finished_path_is_not_restarted_unless_asked(tmp_path) -> None:
    proposals = _Proposals(["CCOC", "FINAL", "CCO", "FINAL"])
    store, run_id, coordinator, state = _setup(tmp_path, proposals, {"CCOC": UNBALANCED, "CCO": BALANCED_1})
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert not _events(store, run_id, "path_restarted")
    assert state.declared_complete is True and _path(store, run_id) == ["CCOC"]


def test_balanced_finished_path_is_never_restarted(tmp_path) -> None:
    proposals = _Proposals(["CCO", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1}, restart_on_poor_audit=True
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert not _events(store, run_id, "path_restarted")
    assert len(proposals.guidance) == 2
    assert state.declared_complete is True


def test_reproposal_budget_is_fresh_after_a_restart(tmp_path) -> None:
    # max_reproposals_per_step is 1: step 2 of path 1 uses it up. After the restart
    # step 2 of path 2 fails once and must still get its one reproposal.
    proposals = _Proposals(["CCO", "dead", "dead", "C=C", "dead", "CCO2", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals,
        {"CCO": BALANCED_1, "C=C": ALKENE, "dead": None, "CCO2": BALANCED_1},
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    requested = _events(store, run_id, "mechanism_reproposal_requested")
    assert [p["attempt"] for p in requested] == [2, 2]
    assert [p["reproposal_count"] for p in requested] == [1, 1]
    assert _path(store, run_id) == ["C=C", "CCO2"]


def test_observatory_follows_a_restart_and_a_restored_path(tmp_path) -> None:
    proposals = _Proposals(["CCO", "dead", "dead", "dead"])
    store, run_id, coordinator, state = _setup(tmp_path, proposals, {"CCO": BALANCED_1, "dead": None})
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    events = store.list_events(run_id, limit=5000)
    observatory = build_observatory(run_id=run_id, events=events, run_input={"starting_materials": START, "products": []})
    assert [s["predicted_intermediate"] for s in observatory["accepted_path"]] == ["CCO"]
    assert len(observatory["path_restarts"]) == 1
    assert observatory["path_selected"]["kept"] == "earlier"
    assert observatory["abandoned_candidate_ids"] == []


def test_chosen_path_drops_steps_after_a_restart() -> None:
    def _accepted(seq: int, index: int, name: str) -> Dict[str, Any]:
        return {"seq": seq, "event_type": "mechanism_step_accepted",
                "payload": {"step_index": index, "predicted_intermediate": name}}

    events = [
        _accepted(1, 1, "a"), _accepted(2, 2, "b"),
        {"seq": 3, "event_type": "path_restarted", "payload": {"from_step": 0}},
    ]
    assert chosen_path_from_events(events) == []
    events.append(_accepted(4, 1, "c"))
    assert [p["predicted_intermediate"] for p in chosen_path_from_events(events)] == ["c"]


def test_alternative_taken_after_a_final_step_that_failed_does_not_end_the_run(tmp_path) -> None:
    # Step 2's proposal says "final_step" but its candidate fails; the alternative
    # for step 1 is then applied. That proposal's declaration must not carry over.
    class _FinalThenMore(_Proposals):
        def run(self, _state, template_guidance=None):  # noqa: ANN001
            result = super().run(_state, template_guidance)
            if len(self.guidance) in (2, 3):
                result.output["step_classification"] = "final_step"
            return result

    proposals = _FinalThenMore([["CCO", "C=C"], "dead", "dead", "CCO2", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "C=C": ALKENE, "dead": None, "CCO2": ALKENE}
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert len(_events(store, run_id, "backtrack")) == 1
    assert len(proposals.guidance) == 5, "the run goes on to propose after the alternative"
    assert _path(store, run_id) == ["C=C", "CCO2"]


def test_proposal_phase_failure_also_gets_a_second_path(tmp_path) -> None:
    # Half of the stopped dev100 runs never reached the pause: they ended as
    # run_failed while still proposing. That exit restarts the path too.
    proposals = _Proposals(["CCO", "REJECTED", "C=C", "FINAL"])
    store, run_id, coordinator, state = _setup(tmp_path, proposals, {"CCO": BALANCED_1, "C=C": ALKENE})
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    (restart,) = _events(store, run_id, "path_restarted")
    assert restart["reason"] == "proposal_all_candidates_rejected"
    assert not _events(store, run_id, "run_failed")
    assert _path(store, run_id) == ["C=C"]
    assert state.declared_complete is True


def test_proposal_phase_failure_without_restarts_left_still_fails_the_run(tmp_path) -> None:
    proposals = _Proposals(["CCO", "REJECTED"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1}, max_path_restarts=0
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    (failed,) = _events(store, run_id, "run_failed")
    assert failed["reason"] == "proposal_all_candidates_rejected"
    assert store.get_run_row(run_id)["status"] == "failed"


# --- last resort: a flagged advance when no alternative and no restart is left ---

BALANCE_ONLY = ("balance_only", UNBALANCED)


def test_last_resort_accepts_a_balance_only_failure_when_nothing_else_is_left(tmp_path) -> None:
    # balance_mode is strict here: the advance overrides it, flagged for the audit.
    proposals = _Proposals(["CCO", "odd", "odd", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "odd": BALANCE_ONLY}, max_path_restarts=0
    )
    assert state.run_config.balance_mode == "strict"
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    assert _path(store, run_id) == ["CCO", "odd"]
    assert state.declared_complete is True and not _events(store, run_id, "run_paused")
    (soft,) = _events(store, run_id, "mechanism_step_soft_advance")
    assert soft["last_resort"] is True and soft["balance_mode"] == "strict" and soft["step_index"] == 2
    accepted = _events(store, run_id, "mechanism_step_accepted")[-1]
    assert accepted["acceptance_kind"] == "soft_advance"
    assert accepted["balance_flag"]["last_resort"] is True
    assert accepted["balance_flag"]["failed_checks"] == ["atom_balance"]


def test_a_restart_is_tried_before_the_last_resort(tmp_path) -> None:
    proposals = _Proposals(["CCO", "odd", "odd", "C=C", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "odd": BALANCE_ONLY, "C=C": ALKENE}
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    assert len(_events(store, run_id, "path_restarted")) == 1
    assert not _events(store, run_id, "mechanism_step_soft_advance")
    assert _path(store, run_id) == ["C=C"]


def test_last_resort_is_used_on_the_restarted_path_once_the_restart_is_spent(tmp_path) -> None:
    # Path 1: CCO, then a dead end. Path 2: C=C, then only a balance-only candidate.
    proposals = _Proposals(["CCO", "dead", "dead", "C=C", "odd", "odd", "FINAL"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "dead": None, "C=C": ALKENE, "odd": BALANCE_ONLY}
    )
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    assert len(_events(store, run_id, "path_restarted")) == 1
    assert len(_events(store, run_id, "mechanism_step_soft_advance")) == 1
    assert _path(store, run_id) == ["C=C", "odd"]
    assert state.declared_complete is True


def test_last_resort_is_capped_per_path(tmp_path) -> None:
    proposals = _Proposals(["odd", "odd", "odd2", "odd2"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"odd": BALANCE_ONLY, "odd2": ("balance_only", ["CCOCC", "[Br-]"])},
        max_path_restarts=0, max_last_resort_advances=1,
    )
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert len(_events(store, run_id, "mechanism_step_soft_advance")) == 1
    assert _path(store, run_id) == ["odd"]


@pytest.mark.parametrize("config", [{"max_last_resort_advances": 0}, {"unattended": False}])
def test_last_resort_is_off_when_disabled_or_attended(tmp_path, config) -> None:
    proposals = _Proposals(["CCO", "odd", "odd"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "odd": BALANCE_ONLY}, max_path_restarts=0, **config
    )
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert not _events(store, run_id, "mechanism_step_soft_advance")


def test_last_resort_never_takes_a_candidate_that_fails_another_check(tmp_path) -> None:
    proposals = _Proposals(["CCO", "dead", "dead"])
    store, run_id, coordinator, state = _setup(
        tmp_path, proposals, {"CCO": BALANCED_1, "dead": None}, max_path_restarts=0
    )
    with pytest.raises(_RunPaused):
        coordinator._run_mechanism_loop(state, threading.Event(), harness=None)
    assert not _events(store, run_id, "mechanism_step_soft_advance")


# --- a model or responder outage is not a bad proposal ---


def test_two_unanswered_proposals_end_the_run_as_inference_unavailable(tmp_path) -> None:
    proposals = _Proposals(["CCO", "NO_ANSWER", "NO_ANSWER", "NO_ANSWER"])
    store, run_id, coordinator, state = _setup(tmp_path, proposals, {"CCO": BALANCED_1}, max_reproposals_per_step=4)
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    (failed,) = _events(store, run_id, "run_failed")
    assert failed["reason"] == "inference_unavailable" and failed["step_index"] == 2
    assert failed["consecutive_unanswered_proposals"] == 2 and "responder failed" in failed["error"]
    assert len(proposals.guidance) == 3, "one retry, then stop: the reproposal budget is not spent on an outage"
    assert not _events(store, run_id, "path_restarted")
    assert store.get_run_row(run_id)["status"] == "failed"


def test_one_unanswered_proposal_is_retried(tmp_path) -> None:
    proposals = _Proposals(["NO_ANSWER", "CCO", "FINAL"])
    store, run_id, coordinator, state = _setup(tmp_path, proposals, {"CCO": BALANCED_1}, max_reproposals_per_step=4)
    coordinator._run_mechanism_loop(state, threading.Event(), harness=None)

    assert not _events(store, run_id, "run_failed")
    assert _path(store, run_id) == ["CCO"] and state.declared_complete is True
