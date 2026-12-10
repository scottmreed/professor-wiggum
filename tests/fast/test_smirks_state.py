"""A SMIRKS and the recorded state often spell one species two ways."""
import pytest

from mechanistic_agent.quality_scoring import QualityStep, score_step
from mechanistic_agent.smirks_state import classify_reactants, fragments, side_in_state


def test_a_species_drawn_flat_matches_the_states_stereoisomer_but_not_the_reverse():
    assert side_in_state("[CH3:1][CH:2]([OH:3])[CH2:4][CH3:5]", ["C[C@H](O)CC"])
    assert not side_in_state("[CH3:1][C@H:2]([OH:3])[CH2:4][CH3:5]", ["C[C@@H](O)CC"])
    assert not side_in_state("[CH3:1][C@H:2]([OH:3])[CH2:4][CH3:5]", ["CC(O)CC"])


def test_a_covalent_alkali_metal_bond_is_the_ion_pair():
    assert side_in_state("[Li+:1].[CH3:2][CH2:3][S-:4]", ["[Li][S]CC"])
    assert side_in_state("[Li:1][S:4][CH2:3][CH3:2]", ["[Li+]", "CC[S-]"])
    assert sorted(f[0] for f in fragments("[Li]C")) == ["[CH3-]", "[Li+]"]
    assert sorted(f[0] for f in fragments("[Li][N]([Si](C)(C)C)[Si](C)(C)C")) == ["C[Si](C)(C)[N-][Si](C)(C)C", "[Li+]"]
    # a salt written whole is its ions; other metals keep their bonds
    assert side_in_state("[Na+:1].[BH4-:2]", ["[BH4-].[Na+]"])
    assert len(fragments("C[Mg]Br")) == 1


def test_copies_are_counted():
    assert side_in_state("[OH2:1].[OH2:2]", ["O", "O"])
    assert not side_in_state("[OH2:1].[OH2:2]", ["O"])
    assert not side_in_state("[CH3:1][OH:2]", ["CCO"])


def test_reactants_are_placed_by_where_they_come_from():
    state = ["C[C@H](O)CC", "[Li][S]CC", "O=S(=O)([O-])O", "[CH2]C"]
    smirks = (
        "[CH3:1][CH:2]([OH:3])[CH2:4][CH3:5].[Li+:6].[CH3:7][CH2:8][S-:9].[O:10]=[S:11](=[O:12])([OH:13])[OH:14]"
        ".[OH2:15].[CH3:16][OH:17].[CH3:18][C:19](=[O:20])[Cl:21].[C:22]=[O:23].[CH2:24][CH3:25]>>[CH3:1][CH3:5]"
    )
    placed = classify_reactants(state, smirks, pool=["CO"])
    by_species = {row["species"]: row["source"] for row in placed["reactants"]}
    assert by_species == {
        "CCC(C)O": "state",          # drawn flat
        "[Li+]": "state",            # the state's covalent salt, as ions
        "CC[S-]": "state",
        "O=S(=O)(O)O": "conjugate",  # the state holds its conjugate base
        "O": "small",
        "CO": "pool",
        "CC(=O)Cl": "absent",
        "[C]=O": "fragment",         # a reacting core, not a species
        "[CH2]C": "state",           # a real radical the state holds
    }
    assert placed["absent"] == ["CC(=O)Cl"] and placed["from_pool"] == ["CO"]


def test_a_metal_fragment_is_never_called_absent():
    placed = classify_reactants(["CCO"], "[CH3:1][O:2][Pd-:3]([Cl:4])[O:5][C:6]([CH3:7])=[O:8]>>[CH3:1][O:2][Pd:3]", pool=[])
    assert placed["absent"] == [] and placed["reactants"][0]["source"] == "fragment"


def test_an_unreadable_smirks_is_not_classified():
    assert classify_reactants(["CCO"], "not a reaction") is None
    assert classify_reactants(["CCO"], "[c:1][I:2]>>[c:1].[I:2]") is None


PUSHES = [{"notation": "lp:3>6"}, {"notation": "sigma:6-5>5"}]


def _step(current, resulting, smirks, **extra):
    return QualityStep(1, current, resulting, smirks, PUSHES, **extra)


def test_scoring_matches_a_flat_smirks_to_a_stereo_state():
    step = _step(
        ["C[C@H]([O-])CC", "O"], ["C[C@H](O)CC", "[OH-]"],
        "[CH3:1][CH:2]([O-:3])[CH2:4][CH3:7].[OH:5][H:6]>>[CH3:1][CH:2]([O:3][H:6])[CH2:4][CH3:7].[OH-:5]",
    )
    scored = score_step(step, ["C[C@H]([O-])CC", "O"], [])
    assert scored["checks"]["smirks_matches_states"] is True and scored["valid"] is True


def test_scoring_still_rejects_a_smirks_about_other_species():
    step = _step(
        ["C[C@H]([O-])CC", "O"], ["C[C@H](O)CC", "[OH-]"],
        "[CH3:1][CH2:2][O-:3].[OH:5][H:6]>>[CH3:1][CH2:2][O:3][H:6].[OH-:5]",
    )
    assert score_step(step, ["C[C@H]([O-])CC", "O"], [])["checks"]["smirks_matches_states"] is False


def test_a_recorded_extra_equivalent_counts_for_the_step_checks_only():
    # Alkoxide protonated by a methanol the conditions listed but the state does not hold.
    current, resulting = ["CC[O-]", "[Na+]"], ["CCO", "C[O-]", "[Na+]"]
    smirks = "[CH3:1][CH2:2][O-:3].[CH3:4][O:5][H:6]>>[CH3:1][CH2:2][O:3][H:6].[CH3:4][O-:5]"
    bare = score_step(_step(current, resulting, smirks), ["CC[O-]", "[Na+]"], [])
    assert bare["checks"]["atom_balance"] is False and bare["checks"]["smirks_matches_states"] is False
    step = _step(current, resulting, smirks, excess_reactants=["CO"])
    scored = score_step(step, ["CC[O-]", "[Na+]"], [])
    assert scored["checks"]["atom_balance"] is True and scored["checks"]["smirks_matches_states"] is True
    assert step.current_state == current  # the recorded state itself is untouched
    # a record that does not actually balance the step is not trusted
    wrong = score_step(_step(current, resulting, smirks, excess_reactants=["CCO"]), ["CC[O-]", "[Na+]"], [])
    assert wrong["checks"]["atom_balance"] is False


def test_a_baseline_step_gets_the_same_credit_for_an_excess_starting_material():
    # The second methanol is a starting material used in excess: no harness record needed.
    current, resulting = ["CC[O-]", "[Na+]"], ["CCO", "C[O-]", "[Na+]"]
    smirks = "[CH3:1][CH2:2][O-:3].[CH3:4][O:5][H:6]>>[CH3:1][CH2:2][O:3][H:6].[CH3:4][O-:5]"
    scored = score_step(_step(current, resulting, smirks), ["CC[O-]", "[Na+]", "CO"], [])
    assert scored["checks"]["atom_balance"] is True and scored["checks"]["smirks_matches_states"] is True


@pytest.mark.parametrize("record,expected", [
    ({"species": "CO", "count": 1}, ["CO"]),
    ({"species": "O", "count": 2}, ["O", "O"]),
    ({"species": "CO", "count": -1}, []),   # a dropped spare equivalent is not a reactant
    ({"species": "", "count": 1}, []),
    (None, []),
])
def test_drawn_equivalents_are_read_from_the_acceptance_record(record, expected):
    from mechanistic_agent.quality_scoring import _drawn_equivalents

    assert _drawn_equivalents({"excess_reagent_reconciled": record}) == expected


def test_a_recorded_equivalent_is_judged_as_an_introduced_reagent():
    from mechanistic_agent.quality_scoring import _introductions

    step = _step(["CC[O-]", "[Na+]"], ["CCO", "C[O-]", "[Na+]"], "", excess_reactants=["CO"])
    # methanol is not a starting material here: it shows up as an introduction to be explained
    assert _introductions([step], ["CC[O-]", "[Na+]"]) == [{"step_index": 1, "species": ["CO"]}]
    # and is not one when the starting materials already list it
    assert _introductions([step], ["CC[O-]", "[Na+]", "CO"]) == []
