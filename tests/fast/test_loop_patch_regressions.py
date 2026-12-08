"""Step shapes that the harness rejected for bookkeeping reasons.

Each fixture is a hand-built analogue of a step that stopped a CbyD dev100 run
(eval runs 055a161f… and d7fcde61…): same reagents and same bookkeeping, on a
simple substrate, so no benchmark structure is stored here. The chemistry is
right in every one; the tests pin the bookkeeping that used to reject it.
"""
import json

from mechanistic_agent import tools

BIRCH_STATE = ["COc1ccccc1", "N", "[Li]"]
BIRCH_SMIRKS = (
    "[CH3:1][O:2][C:3]1=[CH:4][CH:5]=[CH:6][CH:7]=[CH:8]1.[Li:12]>>"
    "[CH3:1][O:2][C:3]1=[CH:4][CH-:5][CH:6][CH:7]=[CH:8]1.[Li+:12] "
    "|mech:v1;et:12>5;pi:5-6>6:e1|"
)
BIRCH_PUSHES = [
    {"kind": "electron_transfer", "source_atom": "12", "target_atom": "5", "electrons": 1},
    {"kind": "pi_bond", "source_bond": ["5", "6"], "through_atom": "6", "target_atom": "6", "electrons": 1},
]


def _step(**kwargs):
    return json.loads(tools.predict_mechanistic_step(step_index=0, target_products=[], **kwargs))


def test_birch_first_step_keeps_one_radical_anion():
    out = _step(
        current_state=BIRCH_STATE,
        electron_pushes=BIRCH_PUSHES,
        reaction_smirks=BIRCH_SMIRKS,
        predicted_intermediate="COC1=C[CH-][CH]C=C1 |^1:5|",
        resulting_state=["COC1=C[CH-][CH]C=C1", "[Li+]", "N"],
    )
    assert out["resulting_state"] == ["COC1=C[CH-][CH]C=C1", "[Li+]", "N"]


def test_dithionite_homolysis_keeps_exactly_two_radical_anions():
    out = _step(
        current_state=["O=[N+]([O-])c1ccccc1", "O=S([O-])S(=O)[O-]", "[Na+]", "[Na+]"],
        electron_pushes=[
            {"kind": "sigma_bond", "source_bond": ["2", "4"], "through_atom": "4", "target_atom": "4", "electrons": 1},
            {"kind": "sigma_bond", "source_bond": ["4", "2"], "through_atom": "2", "target_atom": "2", "electrons": 1},
        ],
        reaction_smirks=(
            "[O:1]=[S:2]([O-:3])[S:4](=[O:5])[O-:6]>>[O:1]=[S:2][O-:3].[O:5]=[S:4][O-:6] "
            "|mech:v1;sigma:2-4>4:e1;sigma:4-2>2:e1|"
        ),
        predicted_intermediate="O=[S][O-] |^1:1|",
        resulting_state=["O=[N+]([O-])c1ccccc1", "O=[S][O-]", "O=[S][O-]", "[Na+]", "[Na+]"],
    )
    assert [s for s in out["resulting_state"] if s.startswith("O=[S][O-]")] == ["O=[S][O-]", "O=[S][O-]"]


def test_closed_shell_intermediate_missing_from_state_is_still_appended():
    out = _step(
        current_state=["CCBr", "[Cl-]"],
        electron_pushes=[{"kind": "lone_pair", "source_atom": "4", "target_atom": "2", "electrons": 2}],
        reaction_smirks="[CH3:1][CH2:2][Br:3].[Cl-:4]>>[CH3:1][CH2:2][Cl:4].[Br-:3] |mech:v1;lp:4>2;sigma:2-3>3|",
        predicted_intermediate="CCCl",
        resulting_state=["[Br-]"],
    )
    assert "CCCl" in out["resulting_state"]


# --- degenerate filter -------------------------------------------------------


def test_metal_hydrides_and_bare_metal_are_real_intermediates():
    for smiles in ("[PdH2]", "[NiH2]", "[PdH-]", "[PdH+]", "[Pd]"):
        assert tools._is_degenerate_intermediate_smiles(smiles) == (False, ""), smiles


def test_bare_ions_and_small_molecules_are_still_degenerate():
    for smiles in ("[Cl-]", "[HH]", "[Na+]", "[Li+]", "O", "[OH-]", "N"):
        assert tools._is_degenerate_intermediate_smiles(smiles)[0] is True, smiles


def test_ion_pair_is_reduced_to_the_fragment_the_step_makes():
    state = ["CCN(CC)CC", "I", "c1ccccc1"]
    assert tools._focal_fragment_of_ion_pair("CC[NH+](CC)CC.[I-]", state) == "CC[NH+](CC)CC"
    # Both fragments already present: the heaviest is the focal species.
    assert tools._focal_fragment_of_ion_pair("CC[NH+](CC)CC.[I-]", ["CC[NH+](CC)CC", "[I-]"]) == "CC[NH+](CC)CC"
    # The new fragment wins over a heavier one the state already holds.
    assert tools._focal_fragment_of_ion_pair("CCCC[N+](CCCC)(CCCC)CCCC.CC[O-]", ["CCCC[N+](CCCC)(CCCC)CCCC"]) == "CC[O-]"


def test_single_species_and_radical_tag_pass_through_unchanged():
    assert tools._focal_fragment_of_ion_pair("CCO", []) == "CCO"
    assert tools._focal_fragment_of_ion_pair("C[CH]C |^1:1|", []) == "C[CH]C |^1:1|"
    assert tools._is_degenerate_intermediate_smiles("C[CH]C |^1:1|") == (False, "")


# --- spectator carry: salts and copies ---------------------------------------

from mechanistic_agent.core.spectators import analyse_step_species, carry_spectators, step_composition  # noqa: E402

TBA = "CCCC[N+](CCCC)(CCCC)CCCC"
TBSF = "CC(C)(C)[Si](C)(C)F"


def test_second_desilylation_uses_fluoride_held_as_a_salt():
    # After the first desilylation the state holds TBSF, one free Bu4N+ and a
    # second TBAF written as a salt. The step uses free F-; the step tool has
    # collapsed the second TBSF and Bu4N+ into the copies already there.
    current = ["CC(O[Si](C)(C)C(C)(C)C)C[O-]", TBSF, TBA, f"{TBA}.[F-]"]
    smirks = (
        "CC([O:2][Si:3](C)(C)C(C)(C)C)C[O-].CCCC[N+](CCCC)(CCCC)CCCC.[F-:4]>>"
        "CC([O-:2])C[O-].[F:4][Si:3](C)(C)C(C)(C)C.CCCC[N+](CCCC)(CCCC)CCCC"
    )
    resulting = ["CC([O-])C[O-]", TBSF, TBA]
    assert analyse_step_species(current, resulting, smirks)["reactants_in_current_state"] is True
    repair = carry_spectators(current, resulting, smirks)
    assert repair is not None
    assert step_composition(repair["resulting_state"]) == step_composition(current)
    assert sorted(repair["carried"]) == sorted([TBSF, TBA])


def test_second_hydride_from_borohydride_salt():
    current = ["CC(C)[O-]", "CC=O", "B", "[Li+]", "[BH4-].[Li+]"]
    smirks = "[H:3][BH3-:4].[Li+:5].[O:1]=[CH:2]C>>[O-:1][CH:2]([H:3])C.[BH3:4].[Li+:5]"
    resulting = ["CC(C)[O-]", "CC[O-]", "B", "[Li+]"]
    repair = carry_spectators(current, resulting, smirks)
    assert repair is not None
    assert step_composition(repair["resulting_state"]) == step_composition(current)


def test_second_copy_of_a_product_the_state_already_held():
    # Aqueous work-up of a second Mg alkoxide: HOMgBr is both an old spectator
    # and a new product, and the model lists it once.
    current = ["CC(C)O[Mg]Br", "O[Mg]Br", "O"]
    smirks = "[CH3:1][CH:2]([CH3:3])[O:4][Mg:5][Br:6].[OH2:7]>>[CH3:1][CH:2]([CH3:3])[OH:4].[OH:7][Mg:5][Br:6]"
    resulting = ["CC(C)O", "O[Mg]Br"]
    repair = carry_spectators(current, resulting, smirks)
    assert repair is not None
    assert step_composition(repair["resulting_state"]) == step_composition(current)


def test_counter_ion_consumed_without_a_product_is_not_repaired():
    current = ["CCBr", "[Na+]", "[OH-]"]
    smirks = "[CH3:1][CH2:2][Br:3].[OH-:4].[Na+:5]>>[CH3:1][CH2:2][OH:4].[Br-:3]"
    assert carry_spectators(current, ["CCO", "[Br-]"], smirks) is None


def test_species_listed_twice_by_mistake_is_not_repaired():
    current = ["CCBr", "[OH-]", "[Na+]"]
    smirks = "[CH3:1][CH2:2][Br:3].[OH-:4]>>[CH3:1][CH2:2][OH:4].[Br-:3]"
    assert carry_spectators(current, ["CCO", "CCO", "[Br-]", "[Na+]"], smirks) is None


# --- atom-sourced one-electron moves -----------------------------------------

from mechanistic_agent.core.coordinator import RunCoordinator  # noqa: E402


def test_lone_electron_transfer_is_a_complete_push_list():
    # Zn(0) giving one electron to an iminium carbon; Li to an arene carbon.
    for source, target in (("40", "6"), ("12", "4")):
        candidate = {
            "electron_pushes": [
                {"kind": "electron_transfer", "source_atom": source, "target_atom": target, "electrons": 1}
            ]
        }
        assert RunCoordinator._parse_candidate_pushes(candidate) == [(int(source), int(target), 1)]


def test_radical_recombination_pushes_are_kept():
    candidate = {
        "electron_pushes": [
            {"kind": "radical", "source_atom": "1", "target_atom": "2", "electrons": 1},
            {"kind": "radical", "source_atom": "2", "target_atom": "1", "electrons": 1},
        ]
    }
    assert RunCoordinator._parse_candidate_pushes(candidate) == [(1, 2, 1), (2, 1, 1)]


def test_pair_pushes_parse_as_before():
    candidate = {
        "electron_pushes": [
            {"kind": "lone_pair", "source_atom": "4", "target_atom": "2", "electrons": 2},
            {"kind": "sigma_bond", "source_bond": ["2", "3"], "through_atom": "3", "target_atom": "3", "electrons": 2},
        ]
    }
    assert RunCoordinator._parse_candidate_pushes(candidate) == [(4, 2, 2), (3, 3, 2)]


# --- informative rejection ---------------------------------------------------

REJECTED_HYDRIDE = {
    "reason": "intermediate_degenerate_species",
    "intermediate_smiles": "[Cl-]",
    "validation_error": {"code": "intermediate_degenerate_species", "input": "[Cl-]",
                         "message": "Degenerate intermediate rejected: [Cl-]"},
}
REJECTED_SMIRKS = {
    "reason": "reaction_smirks_invalid",
    "intermediate_smiles": "CC[NH3+]",
    "validation_error": {"code": "reaction_smirks_invalid", "message": "unmapped atom on the product side"},
}


def test_prevalidation_notes_name_the_species_the_reason_and_the_fix():
    notes = RunCoordinator._prevalidation_rejection_notes([REJECTED_HYDRIDE, REJECTED_SMIRKS])
    assert notes[0].startswith("[Cl-]: intermediate_degenerate_species - ")
    assert "focal intermediate" in notes[0]
    assert notes[1].startswith("CC[NH3+]: reaction_smirks_invalid - ")
    assert "unmapped atom on the product side" in notes[1]


def test_prevalidation_notes_ignore_junk_and_cap_the_list():
    assert RunCoordinator._prevalidation_rejection_notes(None) == []
    assert RunCoordinator._prevalidation_rejection_notes(["x", 3]) == []
    assert len(RunCoordinator._prevalidation_rejection_notes([REJECTED_HYDRIDE] * 20)) == 6


def test_identical_rounds_share_a_signature_whatever_the_spelling():
    a = RunCoordinator._prevalidation_rejection_signature([REJECTED_SMIRKS])
    respelled = dict(REJECTED_SMIRKS, intermediate_smiles="[NH3+]CC")
    assert a == RunCoordinator._prevalidation_rejection_signature([respelled])
    assert a != RunCoordinator._prevalidation_rejection_signature([REJECTED_HYDRIDE])
    assert RunCoordinator._prevalidation_rejection_signature([]) == frozenset()


def test_failed_round_avoid_note_carries_the_rejection_reason():
    from types import SimpleNamespace

    from mechanistic_agent.core.conversation_thread import ConversationThread

    thread = ConversationThread()
    state = SimpleNamespace(conversation_thread=thread, step_index=1)
    RunCoordinator._thread_record_failed_round(
        SimpleNamespace(_prevalidation_rejection_notes=RunCoordinator._prevalidation_rejection_notes),
        state, [], {"rejected_candidate_count": 1}, rejected_candidates=[REJECTED_HYDRIDE],
    )
    preamble = thread.preamble(2)
    assert "[Cl-]: intermediate_degenerate_species" in preamble
    assert "no executable candidates" not in preamble


def test_neutral_dotted_intermediate_is_not_an_ion_pair() -> None:
    from mechanistic_agent.tools import _focal_fragment_of_ion_pair

    assert _focal_fragment_of_ion_pair("C.C.C", ["CCBr"]) == "C.C.C"
    assert _focal_fragment_of_ion_pair("CCO.CC(C)=O", []) == "CCO.CC(C)=O"
