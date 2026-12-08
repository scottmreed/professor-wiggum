"""Stereo carry: descriptors the model dropped from atoms a step does not touch are restored."""

from __future__ import annotations

import random

import pytest
from rdkit import Chem

from mechanistic_agent.core.stereo_carry import carry_stereo, stereo_counts


def _canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def _flat_spellings(smiles: str, count: int, seed: int) -> list:
    """The molecule without stereo, written with its atoms in ``count`` random orders."""
    flat = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False))
    rng = random.Random(seed)
    spellings = []
    for _ in range(count):
        order = list(range(flat.GetNumAtoms()))
        rng.shuffle(order)
        spellings.append(Chem.MolToSmiles(Chem.RenumberAtoms(flat, order), canonical=False))
    return spellings


# (current-state molecule, the product with its stereo intact): the step is far from,
# or leaves alone, every stereo element.
UNTOUCHED = [
    # ester hydrolysis next to a centre
    ("C[C@H](O)C(=O)OC", "C[C@H](O)C(=O)[O-]"),
    # the tetrahedral intermediate of the same hydrolysis: one old centre, one new one
    ("C[C@H](O)C(=O)OC", "C[C@H](O)C([O-])(O)OC"),
    # acylation of menthol: three ring centres, retention at the carbinol carbon
    ("CC(C)[C@@H]1CC[C@@H](C)C[C@H]1O", "CC(=O)O[C@@H]1C[C@H](C)CC[C@H]1C(C)C"),
    # protonation of an amino acid
    ("C[C@@H](N)C(=O)O", "C[C@@H]([NH3+])C(=O)O"),
    # oxidation of an allylic alcohol: E and Z double bonds
    ("C/C=C/CO", "C/C=C/C=O"),
    ("C/C=C\\CO", "C/C=C\\C=O"),
    # a glucoside tosylated at O6: five ring centres
    (
        "CO[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O",
        "CO[C@H]1O[C@H](COS(=O)(=O)c2ccc(C)cc2)[C@@H](O)[C@H](O)[C@H]1O",
    ),
    # a centre and a double bond in one molecule, deprotonated far away
    ("C/C=C/[C@@H](C)CC(=O)O", "C/C=C/[C@@H](C)CC(=O)[O-]"),
]


@pytest.mark.parametrize("reactant, product", UNTOUCHED)
def test_dropped_descriptors_are_restored_whatever_order_the_atoms_are_written_in(reactant: str, product: str) -> None:
    expected_defined = stereo_counts([reactant])["defined"]
    for spelling in _flat_spellings(product, count=25, seed=7):
        repair = carry_stereo([reactant, "O"], [spelling, "O"])
        assert repair is not None, spelling
        restored = repair["resulting_state"][0]
        # Every descriptor the reactant had is back, with the right handedness.
        assert stereo_counts([restored])["defined"] == expected_defined, (spelling, restored)
        reference = Chem.MolFromSmiles(product)
        # A centre the step creates stays open, so compare on what the reactant defined.
        if stereo_counts([product])["undefined"] == 0:
            assert _canonical(restored) == _canonical(product), (spelling, restored)
        else:
            assert reference.HasSubstructMatch(Chem.MolFromSmiles(restored), useChirality=True) and Chem.MolFromSmiles(
                restored
            ).HasSubstructMatch(reference, useChirality=True), (spelling, restored)
        assert repair["resulting_state"][1] == "O"
        (record,) = repair["restored"]
        assert record["before"] == spelling and record["source"] == reactant
        assert record["centres"] + record["double_bonds"] == expected_defined


def test_a_centre_the_step_destroys_is_left_alone() -> None:
    # Oxidation of (R)-butan-2-ol: the centre is gone, nothing to restore.
    assert carry_stereo(["C[C@H](O)CC"], ["CCC(C)=O"]) is None


def test_a_centre_the_step_reacts_at_is_left_alone() -> None:
    # SN2 at the stereocentre: a neighbour changed, so the harness does not guess
    # between inversion and retention.
    assert carry_stereo(["C[C@H](Br)CC", "[I-]"], ["CCC(C)I", "[Br-]"]) is None


def test_only_the_untouched_centre_is_restored_when_another_one_reacts() -> None:
    # Two centres; substitution at the bromide carbon, the alcohol carbon is untouched.
    repair = carry_stereo(["C[C@H](O)C[C@@H](C)Br", "[I-]"], ["CC(O)CC(C)I", "[Br-]"])
    assert repair is not None
    restored = repair["resulting_state"][0]
    assert stereo_counts([restored]) == {"defined": 1, "undefined": 1}
    assert Chem.MolFromSmiles("C[C@H](O)CC(C)I").HasSubstructMatch(Chem.MolFromSmiles(restored), useChirality=True)
    assert Chem.MolFromSmiles(restored).HasSubstructMatch(Chem.MolFromSmiles("C[C@H](O)CC"), useChirality=True)


def test_stereo_the_model_wrote_is_never_overwritten() -> None:
    # The model drew the other enantiomer on purpose: all elements are specified.
    assert carry_stereo(["C[C@H](O)C(=O)OC"], ["C[C@@H](O)C(=O)[O-]"]) is None


def test_unchanged_species_and_states_without_stereo_are_skipped() -> None:
    assert carry_stereo(["C[C@H](O)C(=O)OC", "O"], ["C[C@H](O)C(=O)OC", "[OH3+]"]) is None
    assert carry_stereo(["CCO", "CC(=O)Cl"], ["CCOC(C)=O", "Cl"]) is None
    assert carry_stereo([], ["CC(O)C(=O)[O-]"]) is None
    assert carry_stereo(["C[C@H](O)C(=O)OC"], ["not a smiles"]) is None


def test_stereo_counts() -> None:
    assert stereo_counts(["C[C@H](O)C(=O)OC"]) == {"defined": 1, "undefined": 0}
    assert stereo_counts(["CC(O)C(=O)OC", "CC=CC"]) == {"defined": 0, "undefined": 2}
    assert stereo_counts(["CCO"]) == {"defined": 0, "undefined": 0}


# ── In the loop ─────────────────────────────────────────────────────────


class _Store:
    def __init__(self) -> None:
        self.events = []

    def append_event(self, run_id, event_type, payload, *, step_name=None):  # noqa: ANN001
        self.events.append((event_type, payload))

    def of(self, kind):  # noqa: ANN001
        return [p for k, p in self.events if k == kind]


def _loop_state(products, *, mode="unverified", enabled=True):  # noqa: ANN001  (the run default is off)
    from mechanistic_agent.core.types import RunConfig, RunInput, RunState

    state = RunState(
        run_id="run-stereo",
        mode=mode,
        run_input=RunInput(starting_materials=["C[C@H](O)C(=O)OC", "[OH-]"], products=list(products)),
        run_config=RunConfig(model="gpt-5", max_steps=3, stereo_carry_enabled=enabled),
    )
    state.initialise()
    return state


def _output():
    return {
        "current_state": ["C[C@H](O)C(=O)OC", "[OH-]"],
        "resulting_state": ["CC(O)C(=O)[O-]", "CO"],
        "contains_target_product": False,
    }


def test_coordinator_restores_stereo_and_recognises_the_target() -> None:
    from mechanistic_agent.core.coordinator import RunCoordinator

    store = _Store()
    coordinator = RunCoordinator(store=store)  # type: ignore[arg-type]
    state = _loop_state(["C[C@H](O)C(=O)[O-]", "CO"])
    output = _output()
    coordinator._carry_stereo_into_output(state, {"rank": 1, "candidate_id": "c1-r1-x"}, output)

    assert _canonical(output["resulting_state"][0]) == _canonical("C[C@H](O)C(=O)[O-]")
    assert output["resulting_state_as_proposed"] == ["CC(O)C(=O)[O-]", "CO"]
    # The product was drawn without its stereo and did not match the target; now it does.
    assert output["contains_target_product"] is True
    (event,) = store.of("stereo_carried")
    assert event["candidate_id"] == "c1-r1-x" and event["restored"][0]["centres"] == 1
    assert not store.of("stereo_dropped")


def test_coordinator_reports_a_drop_it_cannot_restore() -> None:
    from mechanistic_agent.core.coordinator import RunCoordinator

    store = _Store()
    coordinator = RunCoordinator(store=store)  # type: ignore[arg-type]
    state = _loop_state([], enabled=False)  # reported even with the repair off
    # SN2 at the centre written without stereo: nothing safe to restore.
    output = {"current_state": ["C[C@H](Br)CC", "[I-]"], "resulting_state": ["CCC(C)I", "[Br-]"]}
    coordinator._carry_stereo_into_output(state, {"rank": 1}, output)
    assert output["resulting_state"] == ["CCC(C)I", "[Br-]"]
    assert not store.of("stereo_carried")
    (warning,) = store.of("stereo_dropped")
    assert warning["before"] == {"defined": 1, "undefined": 0} and warning["after"] == {"defined": 0, "undefined": 1}


def test_stereo_carry_is_off_by_default_and_skips_verified_runs() -> None:
    from mechanistic_agent.core.coordinator import RunCoordinator
    from mechanistic_agent.core.types import RunConfig

    assert RunConfig(model="gpt-5").stereo_carry_enabled is False
    for state in (_loop_state([], enabled=False), _loop_state([], mode="verified")):
        store = _Store()
        coordinator = RunCoordinator(store=store)  # type: ignore[arg-type]
        output = _output()
        coordinator._carry_stereo_into_output(state, {"rank": 1}, output)
        assert output["resulting_state"] == ["CC(O)C(=O)[O-]", "CO"]
        assert not store.of("stereo_carried")
    # Off, unverified: the drop is still reported.
    store = _Store()
    coordinator = RunCoordinator(store=store)  # type: ignore[arg-type]
    coordinator._carry_stereo_into_output(_loop_state([], enabled=False), {"rank": 1}, _output())
    assert len(store.of("stereo_dropped")) == 1
