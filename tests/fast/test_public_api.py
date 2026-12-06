"""mechanistic_agent.public_api: the deterministic half of a step, without a run."""

from __future__ import annotations

import pytest

from mechanistic_agent import public_api as api
from mechanistic_agent.core.coordinator import RunCoordinator
from mechanistic_agent.core.mechanism_moves import extract_mechanism_moves
from mechanistic_agent.core.step_feedback import retry_feedback_for_validation, validation_signature

SN2 = "[CH3:1][Br:2].[OH-:3]>>[CH3:1][OH:3].[Br-:2] |mech:v1;lp:3>1;sigma:1-2>2|"
SN2_PUSHES = [
    {"kind": "lone_pair", "source_atom": "3", "target_atom": "1", "electrons": 2},
    {"kind": "sigma_bond", "source_bond": ["1", "2"], "through_atom": "2", "target_atom": "2", "electrons": 2},
]
HOMOLYSIS = "[Cl:1][Cl:2]>>[Cl:1].[Cl:2] |mech:v1;sigma:1-2>2:e1;sigma:2-1>1:e1|"


@pytest.fixture(scope="module")
def sn2_start():
    return api.map_starting_state(["CBr", "[OH-]"], products=["CO", "[Br-]"])


def _check(start, candidate, **kwargs):
    return api.check_step(
        step_index=1,
        current_state=start["mapped_current_state"],
        candidate=candidate,
        target_products=start["products"],
        starting_materials=start["starting_materials"],
        reagent_pool={s: "starting_material" for s in start["starting_materials"]},
        **kwargs,
    )


def test_map_starting_state_numbers_every_heavy_atom_once(sn2_start):
    assert sn2_start["api_version"] == api.PUBLIC_API_VERSION
    assert sn2_start["mapped_current_state"] == ["[CH3:1][Br:2]", "[OH-:3]"]
    assert sn2_start["next_map_number"] == 4
    assert sn2_start["origin_by_map"][3] == {"role": "starting_material", "index": 1, "species": 1}
    assert sn2_start["balance"]["balanced"] is True


def test_map_starting_state_numbers_reagents_and_catalysts_after_starting_materials():
    start = api.map_starting_state(["CC=O"], reagents=["O"], catalysts=["[Na+]"])
    assert start["mapped_current_state"] == ["[CH3:1][CH:2]=[O:3]", "[OH2:4]", "[Na+:5]"]
    assert start["origin_by_map"][4]["role"] == "reagent"
    assert start["origin_by_map"][5]["role"] == "catalyst"


def test_map_starting_state_rejects_bad_smiles():
    with pytest.raises(api.PublicApiError) as exc:
        api.map_starting_state(["C1CC"])
    assert exc.value.code == "invalid_smiles"


@pytest.mark.parametrize(
    "candidate",
    [
        {"reaction_smirks": SN2, "resulting_state": ["[CH3:1][OH:3]", "[Br-:2]"]},
        {"reaction_smirks": SN2.split(" |")[0], "electron_pushes": SN2_PUSHES, "resulting_state": ["CO", "[Br-]"]},
        {"reaction_smirks": SN2, "electron_pushes": SN2_PUSHES, "resulting_state": ["CO", "[Br-]"]},
    ],
    ids=["mech-block-only", "pushes-only", "both-agree"],
)
def test_sn2_passes_with_either_arrow_form(sn2_start, candidate):
    result = _check(sn2_start, candidate)
    assert result["passed"], result["feedback"]
    assert result["contains_target_product"] is True
    assert result["signature"] == ""


def test_mech_block_and_pushes_must_agree_on_two_electron_steps(sn2_start):
    result = _check(
        sn2_start,
        {"reaction_smirks": SN2, "electron_pushes": SN2_PUSHES[:1], "resulting_state": ["CO", "[Br-]"]},
    )
    assert not result["passed"]
    assert result["feedback"]["failed_checks"] == ["dbe_metadata"]


def test_a_missing_arrow_fails_arrow_bond_agreement(sn2_start):
    result = _check(
        sn2_start,
        {"reaction_smirks": SN2.replace(";sigma:1-2>2", ""), "resulting_state": ["CO", "[Br-]"]},
    )
    assert not result["passed"]
    assert "arrow_bond_agreement" in result["feedback"]["failed_checks"]
    assert "bond 1-2 breaks" in result["feedback"]["guidance"]


def test_dropping_a_hydrogen_fails_atom_balance(sn2_start):
    result = _check(sn2_start, {"reaction_smirks": SN2, "resulting_state": ["[CH2]O", "[Br-]"]})
    assert not result["passed"]
    assert "atom_balance" in result["feedback"]["failed_checks"]
    assert result["signature"]


def test_duplicate_map_numbers_are_refused_before_rdkit_overwrites_them(sn2_start):
    smirks = "[CH3:1][Br:1].[OH-:3]>>[CH3:1][OH:3].[Br-:1] |mech:v1;lp:3>1|"
    assert api.duplicate_atom_maps(smirks) == {"reactants": [1], "products": [1]}
    result = _check(sn2_start, {"reaction_smirks": smirks, "resulting_state": ["CO", "[Br-]"]})
    assert result["feedback"]["failed_checks"] == ["duplicate_atom_map"]


def test_no_arrows_and_no_resulting_state_are_reported_not_raised(sn2_start):
    assert _check(sn2_start, {"reaction_smirks": SN2.split(" |")[0], "resulting_state": ["CO", "[Br-]"]})["passed"] is False
    assert _check(sn2_start, {"reaction_smirks": SN2})["feedback"]["failed_checks"] == ["state_progress"]
    assert _check(sn2_start, {"resulting_state": ["CO"]})["feedback"]["failed_checks"] == ["dbe_metadata"]


def test_excess_reagent_reconciles():
    start = api.map_starting_state(["CBr", "[OH-]"])
    result = api.check_step(
        step_index=1,
        current_state=start["mapped_current_state"] + ["[OH-:4]"],
        candidate={"reaction_smirks": SN2, "resulting_state": ["CO", "[Br-]", "[OH-]"]},
        starting_materials=start["starting_materials"],
        reagent_pool={"[OH-]": "starting_material"},
    )
    assert result["passed"], result["feedback"]


def test_radical_homolysis_passes():
    start = api.map_starting_state(["ClCl"])
    result = api.check_step(
        step_index=1,
        current_state=start["mapped_current_state"],
        candidate={"reaction_smirks": HOMOLYSIS, "resulting_state": ["[Cl:1]", "[Cl:2]"]},
        starting_materials=start["starting_materials"],
    )
    assert result["passed"], result["feedback"]
    assert result["one_electron"] is True


def test_explicit_mapped_hydrogen_proton_transfer_passes():
    start = api.map_starting_state(["CCO", "Br"])
    assert start["next_map_number"] == 5
    result = api.check_step(
        step_index=1,
        current_state=start["mapped_current_state"],
        candidate={
            "reaction_smirks": "[CH3:1][CH2:2][OH:3].[Br:4][H:5]>>[CH3:1][CH2:2][OH+:3][H:5].[Br-:4] |mech:v1;lp:3>5;sigma:5-4>4|",
            "resulting_state": ["CC[OH2+]", "[Br-]"],
        },
        starting_materials=start["starting_materials"],
    )
    assert result["passed"], result["feedback"]


def test_aromatic_half_order_changes_are_not_missing_arrows():
    smirks = (
        "[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1.[Br+:7]>>"
        "[CH:1]1([Br:7])[CH+:2][CH:3]=[CH:4][CH:5]=[CH:6]1 |mech:v1;pi:2-1>7|"
    )
    agreement = api.arrow_bond_agreement(smirks, extract_mechanism_moves(smirks)[1])
    assert agreement["passed"], agreement


def test_advance_state_keeps_atom_identity(sn2_start):
    history: dict = {}
    snapshot, record = api.advance_state(
        sn2_start["snapshot"],
        previous_state=sn2_start["mapped_current_state"],
        stated_resulting_state=["[CH3:1][OH:3]", "[Br-:2]"],
        reaction_smirks=SN2,
        history=history,
        step_index=0,
    )
    assert record["smirks_state_agreement"] is True
    assert record["identity_resynced"] is False
    assert sorted(api.mapped_species(snapshot)) == ["[Br-:2]", "[CH3:1][OH:3]"]
    assert api.next_map_number(snapshot) == 4
    assert 0 in history


def test_feedback_matches_the_coordinator():
    validation = {
        "checks": [
            {"name": "atom_balance", "passed": False, "details": {"error": "Atom imbalance detected: H: 4->3", "error_code": "imbalance"}},
            {"name": "dbe_metadata", "passed": True, "details": {"warning_only": True, "warnings": ["soft"]}},
            {"name": "state_progress", "passed": False, "details": {"message": "unchanged"}},
        ]
    }
    expected = {
        "failed_checks": ["atom_balance", "state_progress"],
        "warning_checks": ["dbe_metadata"],
        "guidance": "atom_balance [imbalance]; atom_balance: Atom imbalance detected: H: 4->3; dbe_metadata: soft; state_progress: unchanged",
        "validator_hints": {
            "atom_balance": (
                "Ensure current_state and resulting_state conserve atom counts; include expected "
                "counterions/byproducts and proton transfer species when required."
            ),
            "state_progress": (
                "Ensure resulting_state is not identical to current_state and reflects forward "
                "mechanistic progress toward target products."
            ),
        },
    }
    assert retry_feedback_for_validation(validation) == expected
    assert RunCoordinator._retry_feedback_for_validation(validation) == expected
    assert api.step_feedback(validation) == expected
    assert RunCoordinator._validation_signature(validation) == validation_signature(validation)
    assert len(validation_signature(validation)) == 16


def test_arrow_contract_carries_the_harness_rules():
    contract = api.arrow_contract()
    assert contract["format"] == "mech:v1"
    assert "through_atom" in contract["rules"] and "source_bond[1]" in contract["rules"]
    assert ":e1" in contract["rules"]
    for example in contract["examples"]:
        start_species = example["reaction_smirks"].split(">>")[0]
        assert api.duplicate_atom_maps(example["reaction_smirks"]) == {}
        assert start_species
