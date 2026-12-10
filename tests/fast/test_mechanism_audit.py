"""Whole-mechanism audit: catalysts, conjugate pairs, flag resolution, efficiency findings."""

from __future__ import annotations

from mechanistic_agent.core.mechanism_audit import (
    audit_mechanism,
    chosen_path_from_events,
    excess_reagent_equivalents,
)

ACID = "CC(=O)O"
HYDRAZINE = "NNc1ccc([N+](=O)[O-])cc1"
PRODUCT = "CC(=O)NNc1ccc([N+](=O)[O-])cc1"
TETRA = "CC(O)(O)NNc1ccc([N+](=O)[O-])cc1"
OXONIUM = "CC(O)([OH2+])NNc1ccc([N+](=O)[O-])cc1"


def _step(i, current, resulting, *, adds=None, flag=False):
    return {
        "step_index": i,
        "current_state": current,
        "resulting_state": resulting,
        "rescue_additions": {"add_reactants": adds or [], "add_products": []},
        "balance_flag": {"reason": "balance_pending"} if flag else None,
    }


def test_acid_shuttle_is_reconciled_as_catalyst() -> None:
    # Mapped starting SMILES (as runs store them) must compare equal to unmapped path SMILES.
    audit = audit_mechanism(
        starting=["[CH3:1][C:2](=[O:3])[OH:4]", HYDRAZINE],
        targets=[PRODUCT],
        steps=[
            _step(1, [ACID, HYDRAZINE], [TETRA]),
            _step(2, [TETRA], [OXONIUM, "CC(=O)[O-]"], adds=[ACID]),
            _step(3, [OXONIUM, "CC(=O)[O-]"], [PRODUCT, "O", ACID]),
        ],
    )
    assert audit["grade"] == "reconciled"
    assert audit["balanced"] is True
    assert audit["catalysts"] == [ACID]
    assert audit["reagents_added"] == []
    assert audit["targets_reached"] is True


def test_flagged_proton_transfer_resolves_as_conjugate_pair() -> None:
    audit = audit_mechanism(
        starting=[ACID, "O"],
        targets=["CC(=O)[O-]"],
        steps=[
            _step(1, [ACID], ["CC(=O)[O-]"], flag=True),  # proton dropped from the state
            _step(2, ["CC(=O)[O-]", "O"], ["CC(=O)[O-]", "[OH3+]"]),
        ],
    )
    assert audit["balanced"] is True
    assert audit["grade"] == "reconciled"
    assert audit["flags"][0]["resolution"] == "resolved_conjugate_pair"
    assert {"left": ACID, "right": "CC(=O)[O-]", "neutral_parent": ACID} in audit["conjugate_pairs"]
    assert audit["unresolved_steps"] == []


def test_conjured_carbon_stays_unresolved() -> None:
    # Easy run 1, flower_135501: the Michael adduct gained a CH2 from nowhere.
    audit = audit_mechanism(
        starting=["C=CC#N", "[cH-]1cccc1"],
        targets=["N#CCCC1C=CC=C1"],
        steps=[_step(1, ["C=CC#N", "[cH-]1cccc1"], ["N#C[CH-]CCC1C=CC=C1"], flag=True)],
    )
    assert audit["grade"] == "approximate"
    assert audit["net_delta"]["C"] == 1
    assert audit["unresolved_steps"] == [1]


def test_clean_mechanism_is_exact() -> None:
    audit = audit_mechanism(
        starting=["CCBr", "[Cl-]"],
        targets=["CCCl"],
        steps=[_step(1, ["CCBr", "[Cl-]"], ["CCCl", "[Br-]"])],
    )
    assert audit["grade"] == "exact"
    assert audit["flags"] == [] and audit["findings"] == []


def test_efficiency_findings_undo_and_mergeable_proton_transfers() -> None:
    audit = audit_mechanism(
        starting=["CCN", ACID],
        targets=["CC[NH3+]", "CC(=O)[O-]"],
        steps=[
            _step(1, ["CCN", ACID], ["CC[NH3+]", "CC(=O)[O-]"]),
            _step(2, ["CC[NH3+]", "CC(=O)[O-]"], ["CCN", ACID]),
            _step(3, ["CCN", ACID], ["CC[NH3+]", "CC(=O)[O-]"]),
        ],
    )
    types = [f["type"] for f in audit["findings"]]
    assert "undo_step" in types
    assert "repeated_state" in types
    assert "mergeable_proton_transfers" in types
    assert audit["grade"] == "exact"


def test_invalid_species_grade() -> None:
    audit = audit_mechanism(starting=["C(("], targets=["C"], steps=[])
    assert audit["grade"] == "invalid_species"


def test_chosen_path_drops_steps_abandoned_by_backtrack() -> None:
    def ev(seq, step, tag):
        return {"seq": seq, "event_type": "mechanism_step_accepted", "payload": {"step_index": step, "tag": tag}}

    events = [ev(1, 1, "a"), ev(2, 2, "a"), ev(3, 3, "a"), ev(4, 2, "b"), ev(5, 3, "b"), ev(6, 4, "b")]
    path = chosen_path_from_events(events)
    assert [(p["step_index"], p["tag"]) for p in path] == [(1, "a"), (2, "b"), (3, "b"), (4, "b")]


def test_unaccounted_catalytic_proton_is_reconciled_and_reported() -> None:
    # Deferred hard rerun of flower_025913: acid catalysis drawn without the acid, so the
    # product arrives with a stray H3O+ (net residual = exactly one proton).
    audit = audit_mechanism(
        starting=[ACID, HYDRAZINE],
        targets=[PRODUCT],
        steps=[
            _step(1, [ACID, HYDRAZINE], [TETRA]),
            _step(2, [TETRA], ["CC(=[OH+])NNc1ccc([N+](=O)[O-])cc1", "O"]),
            _step(3, ["CC(=[OH+])NNc1ccc([N+](=O)[O-])cc1", "O"], [PRODUCT, "[OH3+]"]),
        ],
    )
    assert audit["grade"] == "reconciled"
    assert audit["proton_reconciled"] is True
    assert audit["net_delta"] == {"+": 1, "H": 1}
    assert any(f["type"] == "unaccounted_proton" for f in audit["findings"])


def test_heavy_atom_residual_is_never_proton_reconciled() -> None:
    audit = audit_mechanism(
        starting=["CCO"],
        targets=["CCOC"],
        steps=[_step(1, ["CCO"], ["CCOC"])],
    )
    assert audit["grade"] == "approximate"
    assert audit["proton_reconciled"] is False


# TFA Boc deprotection (hard tier flower_064575): TFA is the solvent, so the model carries
# a second CF3COOH the harness pool holds only one equivalent of.
TFA = "O=C(O)C(F)(F)F"
TFA_ANION = "O=C([O-])C(F)(F)F"
BOC = "CC(C)(C)OC(=O)NC1CCC(F)(F)CC1"
BOC_H = "CC(C)(C)OC(=[OH+])NC1CCC(F)(F)CC1"
AMINE = "NC1CCC(F)(F)CC1"


def test_excess_equivalent_of_pool_reagent_is_detected() -> None:
    found = excess_reagent_equivalents(
        [TFA, BOC], [BOC_H, TFA_ANION, TFA], {TFA: "starting_material"}
    )
    assert found == {"species": TFA, "count": 1, "source": "starting_material", "proton_residual": {}}


def test_dropped_excess_equivalent_is_the_mirror_image() -> None:
    found = excess_reagent_equivalents(
        [AMINE, "O=C=O", "C[C+](C)C", TFA_ANION, TFA],
        [AMINE, "O=C=O", "C=C(C)C", TFA],
        {TFA: "starting_material"},
    )
    assert found is not None
    assert (found["species"], found["count"]) == (TFA, -1)


def test_excess_reagent_tolerates_proton_bookkeeping_on_the_extra_equivalent() -> None:
    # The extra equivalent drawn as the trifluoroacetate: residual = TFA minus one proton.
    found = excess_reagent_equivalents([TFA, BOC], [BOC_H, TFA_ANION, TFA_ANION], {TFA: "starting_material"})
    assert found is not None
    assert (found["species"], found["count"]) == (TFA, 1)
    assert found["proton_residual"] == {"+": -1, "H": -1}


def test_heavy_residual_that_is_not_whole_equivalents_is_not_excess_reagent() -> None:
    # CF3 conjured without the carboxylate: not a whole TFA.
    assert excess_reagent_equivalents([TFA, BOC], [BOC_H, TFA_ANION, "FC(F)(F)"], {TFA: "x"}) is None
    # Whole equivalent of a species that is not in the pool.
    assert excess_reagent_equivalents([BOC], [BOC, "CC(=O)O"], {TFA: "x"}) is None
    # Exactly one methanol's atoms, but conjured into the ester rather than carried intact.
    assert excess_reagent_equivalents(["CC(=O)O"], ["CC(=O)OC", "O"], {"CO": "starting_material"}) is None
    # Deleting the only equivalent of a reactant is not dropping an excess one.
    assert excess_reagent_equivalents(["CCBr", "[Cl-]"], ["CCBr"], {"[Cl-]": "starting_material"}) is None
    # Balanced steps have nothing to reconcile.
    assert excess_reagent_equivalents([TFA, BOC], [BOC_H, TFA_ANION], {TFA: "x"}) is None


def test_final_state_carrying_extra_solvent_equivalent_is_excess_reconciled() -> None:
    audit = audit_mechanism(
        starting=[TFA, BOC],
        targets=[AMINE, "O=C=O", "C=C(C)C"],
        steps=[
            _step(1, [TFA, BOC], [BOC_H, TFA_ANION, TFA]),
            _step(2, [BOC_H, TFA_ANION, TFA], [AMINE, "O=C=O", "C=C(C)C", TFA, TFA]),
        ],
    )
    assert audit["balanced"] is True
    assert audit["grade"] == "reconciled"
    assert audit["excess_reagent_reconciled"] == {
        "species": TFA, "count": 1, "source": "starting_material", "proton_residual": {},
    }
    assert any(f["type"] == "excess_reagent" and f["species"] == TFA for f in audit["findings"])


def test_steps_reconciled_as_excess_reagent_grade_reconciled_and_are_listed() -> None:
    step1 = _step(1, [TFA, BOC], [BOC_H, TFA_ANION, TFA])
    step1["excess_reagent_reconciled"] = {"species": TFA, "count": 1, "source": "starting_material"}
    step2 = _step(2, [BOC_H, TFA_ANION, TFA], [AMINE, "O=C=O", "C=C(C)C", TFA])
    step2["excess_reagent_reconciled"] = {"species": TFA, "count": -1, "source": "starting_material"}
    audit = audit_mechanism(starting=[TFA, BOC], targets=[AMINE], steps=[step1, step2])
    assert audit["grade"] == "reconciled"
    assert audit["excess_reagent_reconciled"] is None
    assert audit["excess_reagent_steps"] == [
        {"step_index": 1, "species": TFA, "count": 1, "source": "starting_material"},
        {"step_index": 2, "species": TFA, "count": -1, "source": "starting_material"},
    ]


def test_conjured_carbon_is_never_excess_reconciled() -> None:
    audit = audit_mechanism(starting=["CCO"], targets=["CCOC"], steps=[_step(1, ["CCO"], ["CCOC"])])
    assert audit["grade"] == "approximate"
    assert audit["excess_reagent_reconciled"] is None


def test_vanished_starting_material_is_a_deficit_not_excess() -> None:
    # One listed water never appears again: the net equation is short a reagent, which
    # the audit must not wave through as an "excess" equivalent.
    audit = audit_mechanism(starting=["N#CO", "O"], targets=["N#CO"], steps=[_step(1, ["N#CO", "O"], ["N#CO"])])
    assert audit["grade"] == "approximate"
    assert audit["excess_reagent_reconciled"] is None


def test_flagged_step_that_drops_a_leaving_water_is_resolved() -> None:
    # Deferred rerun of flower_002647: step 4 eliminated water but never carried it,
    # and the product then shows up with H3O+ instead of the water target.
    hydrazide = "CC(=O)NN"
    acid = "O=C(O)c1ccc2occc2c1"
    product = "CC(=O)NNC(=O)c1ccc2occc2c1"
    tetra = "CC(=O)NNC(O)(O)c1ccc2occc2c1"
    oxonium = "CC(=O)NNC(O)([OH2+])c1ccc2occc2c1"
    protonated = "CC(=O)NNC(=[OH+])c1ccc2occc2c1"
    audit = audit_mechanism(
        starting=[hydrazide, acid],
        targets=[product, "O"],
        steps=[
            _step(1, [hydrazide, acid], [tetra]),
            _step(2, [tetra], [oxonium, "O"], adds=["[OH3+]"]),  # acid catalyst added by rescue
            _step(3, [oxonium, "O"], [protonated, "O"], flag=True),  # leaving water not carried
            _step(4, [protonated, "O"], [product, "[OH3+]"]),
        ],
    )
    assert audit["grade"] == "reconciled"
    assert audit["dropped_species"] == [{"species": "O", "count": 1}]
    assert audit["flags"][0]["resolution"] == "resolved_dropped_species"


def test_dropped_organic_fragment_is_not_excused() -> None:
    audit = audit_mechanism(
        starting=["CCOC(C)=O", "N"],
        targets=["CC(N)=O"],
        steps=[_step(1, ["CCOC(C)=O", "N"], ["CC(N)=O"], flag=True)],  # ethanol vanished
    )
    assert audit["grade"] == "approximate"
    assert audit["unresolved_steps"] == [1]


# 2026-10-09 jev_reaction_type run (proton_deferred, product given): K2CO3 benzoxazole SNAr.
BENZAMIDE = "O=C(Nc1cc([N+](=O)[O-])ccc1F)c1ccccc1"
IMIDATE = "[O-]C(=Nc1cc([N+](=O)[O-])ccc1F)c1ccccc1"
MEISENHEIMER = "FC12OC(c3ccccc3)=NC1=CC(=[N+]([O-])[O-])C=C2"
BENZOXAZOLE = "[O-][N+](=O)c1ccc2oc(-c3ccccc3)nc2c1"
CARBONATE = "[O-]C([O-])=O"
BICARBONATE = "OC([O-])=O"


def _benzoxazole_path(*, drop: str = "[K+]", record: bool = True):
    step1 = _step(1, [BENZAMIDE, "[K+]", "[K+]", CARBONATE], [IMIDATE, drop, BICARBONATE])
    if record:  # what validate_mechanism_step_output stored on the validated step
        step1["excess_reagent_reconciled"] = excess_reagent_equivalents(
            step1["current_state"], step1["resulting_state"],
            {s: "starting_material" for s in [BENZAMIDE, "[K+]", CARBONATE]},
        )
    return [
        step1,
        _step(2, [IMIDATE, drop, BICARBONATE], [MEISENHEIMER, drop, BICARBONATE]),
        _step(3, [MEISENHEIMER, drop, BICARBONATE], [BENZOXAZOLE, "[F-]", drop, BICARBONATE]),
    ]


def test_validated_step_dropping_a_spare_counter_ion_is_resolved() -> None:
    steps = _benzoxazole_path()
    assert steps[0]["excess_reagent_reconciled"]["count"] == -1  # the step validated as a dropped equivalent
    for recorded in (True, False):  # quality_v1 audits the path without the per-step records
        audit = audit_mechanism(
            starting=[BENZAMIDE, "[K+]", "[K+]", CARBONATE],
            targets=[BENZOXAZOLE, "[F-]", BICARBONATE],
            steps=_benzoxazole_path(record=recorded),
        )
        assert audit["net_delta"] == {"+": -1, "K": -1}
        assert audit["balanced"] is True
        assert audit["grade"] == "reconciled"
        assert audit["dropped_species"] == [{"species": "[K+]", "count": 1, "steps": [1]}]
        assert any(f["type"] == "dropped_species" and f["species"] == "[K+]" for f in audit["findings"])
        assert audit["targets_reached"] is True


def test_counter_ion_that_vanishes_without_a_spare_left_stays_unresolved() -> None:
    # Both potassium ions gone: no step dropped a *spare* equivalent, so the deficit is real.
    steps = [
        _step(1, [BENZAMIDE, "[K+]", "[K+]", CARBONATE], [IMIDATE, BICARBONATE]),
        _step(2, [IMIDATE, BICARBONATE], [MEISENHEIMER, BICARBONATE]),
        _step(3, [MEISENHEIMER, BICARBONATE], [BENZOXAZOLE, "[F-]", BICARBONATE]),
    ]
    audit = audit_mechanism(
        starting=[BENZAMIDE, "[K+]", "[K+]", CARBONATE], targets=[BENZOXAZOLE, "[F-]", BICARBONATE], steps=steps
    )
    assert audit["grade"] == "approximate"
    assert audit["dropped_species"] == []


def test_dropped_spare_equivalent_of_a_heavy_reagent_is_still_a_deficit() -> None:
    # A spare TFA the step validator let go stays a net deficit: only small spectators are excused.
    step1 = _step(1, [TFA, TFA, BOC], [BOC_H, TFA_ANION])
    step1["excess_reagent_reconciled"] = {"species": TFA, "count": -1, "source": "starting_material"}
    step2 = _step(2, [BOC_H, TFA_ANION], [AMINE, "O=C=O", "C=C(C)C", TFA])
    audit = audit_mechanism(starting=[TFA, TFA, BOC], targets=[AMINE], steps=[step1, step2])
    assert audit["grade"] == "approximate"
    assert audit["dropped_species"] == []


def test_incomplete_path_is_never_exact_or_reached() -> None:
    steps = [_step(1, ["CCO", "[H+]"], ["CC[OH2+]"])]
    complete = audit_mechanism(starting=["CCO", "[H+]"], targets=[], steps=steps)
    stopped = audit_mechanism(
        starting=["CCO", "[H+]"], targets=[], steps=steps, path_complete=False
    )
    assert complete["path_complete"] is True
    assert complete["grade"] == "exact"
    # With hidden products the target set is empty, so "reached" used to be vacuously true.
    assert stopped["path_complete"] is False
    assert stopped["targets_reached"] is False
    assert stopped["grade"] == "approximate"
    assert {"type": "path_incomplete"} in stopped["findings"]


# --- a spare equivalent that a validated step drew in and a later step consumed ---

ALDEHYDE, METHANOL = "CC=O", "CO"
HEMIACETAL, ACETAL = "CC(O)OC", "CC(OC)OC"


def _acetal_steps(*, record: bool, last=None):
    first = _step(1, [ALDEHYDE, METHANOL], [HEMIACETAL, METHANOL])
    if record:
        first["excess_reagent_reconciled"] = {"species": METHANOL, "count": 1, "source": "starting_material"}
    return [first, _step(2, [HEMIACETAL, METHANOL], last or [ACETAL, "O"])]


def test_spare_equivalent_consumed_by_a_later_step_is_reconciled() -> None:
    # One methanol is listed, the acetal needs two: the validator passed step 1 with the
    # second one as an excess equivalent, and step 2 used it up.
    audit = audit_mechanism(starting=[ALDEHYDE, METHANOL], targets=[ACETAL], steps=_acetal_steps(record=True),
                            reagent_pool=[ALDEHYDE, METHANOL])
    assert audit["net_delta"] == {"C": 1, "H": 4, "O": 1}
    assert audit["balanced"] is True and audit["grade"] == "reconciled"
    assert audit["excess_equivalents_consumed"] == [{"species": METHANOL, "count": 1, "steps": [1]}]
    assert {"type": "excess_reagent", "consumed": True, "species": METHANOL, "count": 1, "steps": [1]} in audit["findings"]


def test_consumed_spare_equivalent_is_recomputed_from_bare_states_given_the_pool() -> None:
    audit = audit_mechanism(starting=[ALDEHYDE, METHANOL], targets=[ACETAL], steps=_acetal_steps(record=False),
                            reagent_pool=[ALDEHYDE, METHANOL])
    assert audit["grade"] == "reconciled"
    assert audit["excess_equivalents_consumed"] == [{"species": METHANOL, "count": 1, "steps": [1]}]


def test_consumed_spare_equivalent_must_be_a_pool_species() -> None:
    # No record, and methanol is not in the pool: the second copy is conjured, not excess.
    audit = audit_mechanism(starting=[ALDEHYDE, METHANOL], targets=[ACETAL], steps=_acetal_steps(record=False),
                            reagent_pool=[ALDEHYDE])
    assert audit["balanced"] is False and audit["grade"] == "approximate"
    assert audit["excess_equivalents_consumed"] == []


def test_spare_equivalents_that_do_not_close_the_equation_change_nothing() -> None:
    # The second methanol is credited only when it accounts for the whole residual: a
    # carbon from nowhere is still there after it.
    audit = audit_mechanism(starting=[ALDEHYDE, METHANOL], targets=["CC(OC)OCC"],
                            steps=_acetal_steps(record=True, last=["CC(OC)OCC", "O"]),
                            reagent_pool=[ALDEHYDE, METHANOL])
    assert audit["balanced"] is False and audit["grade"] == "approximate"
    assert audit["excess_equivalents_consumed"] == []


def test_spare_equivalent_drawn_before_the_listed_copy_is_used_is_reconciled() -> None:
    # Two methanols took part and one is left: the listed copy cancels as a spectator, so
    # the net-level rule (which wants the excess intact in the residual) cannot see it.
    steps = [_step(1, [ALDEHYDE, METHANOL], [HEMIACETAL, METHANOL])]
    steps[0]["excess_reagent_reconciled"] = {"species": METHANOL, "count": 1, "source": "starting_material"}
    audit = audit_mechanism(starting=[ALDEHYDE, METHANOL], targets=[HEMIACETAL], steps=steps,
                            reagent_pool=[ALDEHYDE, METHANOL])
    assert audit["grade"] == "reconciled"
    assert audit["excess_reagent_reconciled"] is None
    assert audit["excess_equivalents_consumed"] == [{"species": METHANOL, "count": 1, "steps": [1]}]


def test_extra_equivalent_left_intact_is_still_the_net_level_excess() -> None:
    # Unchanged: TFA as the solvent, a second molecule carried to the end.
    tfa = "OC(=O)C(F)(F)F"
    steps = [_step(1, ["CCN", tfa], ["CC[NH3+]", "[O-]C(=O)C(F)(F)F", tfa])]
    audit = audit_mechanism(starting=["CCN", tfa], targets=["CC[NH3+]"], steps=steps, reagent_pool=["CCN", tfa])
    assert audit["grade"] == "reconciled"
    assert audit["excess_reagent_reconciled"]["species"] == audit["findings"][-1]["species"]
    assert audit["excess_equivalents_consumed"] == []
