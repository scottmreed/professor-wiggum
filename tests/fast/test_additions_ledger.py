"""Rescue additions: where they come from, how the path settles them, and how they are scored."""

from __future__ import annotations

from mechanistic_agent.core.mechanism_audit import (
    audit_mechanism,
    classify_addition,
    unapplied_products,
)
from mechanistic_agent.quality_scoring import QualityStep, score_step, steps_from_snapshot

ESTER = "COC(=O)c1ccccc1"
ACID = "O=C(O)c1ccccc1"
TETRA = "COC(O)(O)c1ccccc1"
TFA = "O=C(O)C(F)(F)F"


def _step(i, current, resulting, *, reactants=None, products=None):
    return {
        "step_index": i,
        "current_state": current,
        "resulting_state": resulting,
        "rescue_additions": {"add_reactants": reactants or [], "add_products": products or []},
        "balance_flag": None,
    }


def test_classify_addition_sources() -> None:
    assert classify_addition("O", [ESTER], [ESTER]) == "ubiquitous"
    assert classify_addition("[H+]", [ESTER], [ESTER]) == "ubiquitous"
    assert classify_addition(TFA, [ESTER, TFA], [ESTER, TFA]) == "pool"
    # The conjugate base of a pool acid is a further equivalent of it.
    assert classify_addition("O=C([O-])C(F)(F)F", [ESTER, TFA], [ESTER]) == "pool"
    # Methanol next to a methyl ester is the ester's own alcohol; ethanol is not.
    assert classify_addition("CO", [ESTER], [ESTER]) == "ubiquitous"
    assert classify_addition("CCO", [ESTER], [ESTER]) == "invented"
    assert classify_addition("C=[N+]=[N-]", [ACID], [ACID]) == "invented"
    assert classify_addition("not a smiles", [ACID], [ACID]) == "invented"


def test_added_water_that_is_consumed_is_listed_and_reconciled() -> None:
    audit = audit_mechanism(
        starting=[ESTER],
        targets=[],
        steps=[_step(1, [ESTER], [TETRA], reactants=["O"])],
    )
    assert audit["balanced"] is True
    assert audit["grade"] == "reconciled"
    assert audit["reagents_added"] == ["O"]
    assert audit["ledger"] == [
        {"step_index": 1, "species": "O", "side": "reactant", "source": "ubiquitous", "closed": "consumed"}
    ]
    assert not [f for f in audit["findings"] if f["type"] == "invented_reagent"]


def test_water_added_then_released_closes_as_returned() -> None:
    audit = audit_mechanism(
        starting=[ESTER],
        targets=[],
        steps=[
            _step(1, [ESTER], [TETRA], reactants=["O"]),
            _step(2, [TETRA], [ESTER, "O"]),
        ],
    )
    assert audit["balanced"] is True
    assert audit["catalysts"] == ["O"]
    assert [e["closed"] for e in audit["ledger"]] == ["returned"]


def test_invented_consumed_reagent_is_named_but_still_reconciled() -> None:
    audit = audit_mechanism(
        starting=[ACID],
        targets=[],
        steps=[_step(1, [ACID], [ESTER, "N#N"], reactants=["C=[N+]=[N-]"])],
    )
    assert audit["balanced"] is True
    assert audit["grade"] == "reconciled"
    assert audit["ledger"][0]["source"] == "invented"
    assert audit["ledger"][0]["closed"] == "consumed"
    assert {"type": "invented_reagent", "species": ["C=[N+]=[N-]"]} in audit["findings"]


def test_added_product_already_in_the_resulting_state_is_counted_once() -> None:
    # The coordinator merges add_products into the resulting state before accepting.
    merged = _step(1, [ESTER, "O"], [ACID, "CO"], products=["CO"])
    assert unapplied_products(merged) == []
    audit = audit_mechanism(starting=[ESTER, "O"], targets=[], steps=[merged])
    assert audit["balanced"] is True
    assert audit["net_delta"] == {}
    # A record that kept the addition apart still gets it counted.
    apart = _step(1, [ESTER, "O"], [ACID], products=["CO"])
    assert unapplied_products(apart) == ["CO"]
    assert audit_mechanism(starting=[ESTER, "O"], targets=[], steps=[apart])["balanced"] is True


def _accepted(index, current, resulting, *, reactants=None, smirks=""):
    return {
        "seq": index,
        "event_type": "mechanism_step_accepted",
        "payload": {
            "step_index": index,
            "current_state": current,
            "resulting_state": resulting,
            "reaction_smirks": smirks,
            "electron_pushes": [],
            "rescue_additions": {"add_reactants": reactants or [], "add_products": []},
        },
    }


def test_scorer_applies_the_added_reactants_the_step_was_validated_with() -> None:
    snapshot = {"events": [_accepted(1, [ESTER], [TETRA], reactants=["O"])]}
    (step,) = steps_from_snapshot(snapshot)
    assert step.added_reactants == ["O"]
    assert sorted(step.current_state) == sorted([ESTER, "O"])
    scored = score_step(step, [ESTER], [])
    assert scored["checks"]["atom_balance"] is True
    assert scored["additions"] == ["O"]


def test_scorer_does_not_add_a_species_the_state_already_holds() -> None:
    # The coordinator's merge skips an addition that is already there.
    snapshot = {"events": [_accepted(1, [ESTER, "O"], [TETRA], reactants=["O"])]}
    (step,) = steps_from_snapshot(snapshot)
    assert step.added_reactants == []
    assert sorted(step.current_state) == sorted([ESTER, "O"])


def test_steps_without_additions_are_scored_exactly_as_before() -> None:
    snapshot = {"events": [_accepted(1, [ESTER, "O"], [TETRA])]}
    (step,) = steps_from_snapshot(snapshot)
    assert step == QualityStep(1, [ESTER, "O"], [TETRA], "", [])
    assert "additions" not in score_step(step, [ESTER, "O"], [])


def test_addition_the_step_never_uses_closes_as_unused() -> None:
    audit = audit_mechanism(
        starting=[ESTER, "O"],
        targets=[],
        steps=[_step(1, [ESTER, "O"], [TETRA, "CCO"], reactants=["CCO"])],
    )
    assert [(e["species"], e["closed"]) for e in audit["ledger"]] == [("CCO", "unused")]
