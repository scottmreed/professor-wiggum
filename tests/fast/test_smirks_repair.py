"""Deterministic repairs of notation slips in a proposed reaction SMIRKS."""
import pytest
from rdkit import Chem

from mechanistic_agent.core.mechanism_moves import normalize_electron_pushes
from mechanistic_agent.core.radical_validation import validate_radical_moves
from mechanistic_agent.core.smirks_repair import explicit_proton_transfer, repair_explicit_hydrogen_counts


def _parses(smiles: str) -> bool:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    return Chem.MolFromSmiles(smiles, params) is not None


# Species the reruns' proposals were rejected for (reaction_smirks_invalid).
DOUBLE_COUNTED = [
    ("[NH2-:13][H:14]", 13),
    ("[NH2:1][C:2](=[NH:3][H:11])[n:8]1[cH:7][cH:6][cH:10][n:9]1", 3),
    ("[O:1]=[C:2]([OH:3])[c:4]1[c:5]([I:6])[cH:7][cH:8][c:9]([OH:10])[c:11]1[NH:12]([H:19])[OH:14]", 12),
    (
        "[CH3:1][C:2](=[O:3])[N:4]1[CH2:5][CH2:6][C:7]2=[CH:8][CH:9]([H:16])[CH:10]([H:18])([OH:11])"
        "[C:12]([CH3:13])=[C:14]2[CH2:15]1",
        10,
    ),
]


@pytest.mark.parametrize("species,atom_map", DOUBLE_COUNTED)
def test_a_bracket_that_double_counts_an_explicit_hydrogen_is_lowered(species, atom_map):
    assert not _parses(species)
    smirks = f"{species}.[OH2:90]>>{species}.[OH2:90]"
    repaired, changes = repair_explicit_hydrogen_counts(smirks)
    left, right = repaired.split(">>")
    assert _parses(left) and _parses(right)
    assert {change["atom_map"] for change in changes} == {atom_map}
    assert {change["side"] for change in changes} == {"reactants", "products"}
    assert all(change["hydrogens_removed"] == 1 for change in changes)
    # the explicit hydrogen itself and every atom map are kept
    before = sorted(a.GetAtomMapNum() for a in Chem.MolFromSmiles(species, sanitize=False).GetAtoms())
    params = Chem.SmilesParserParams()
    params.removeHs = False
    after = sorted(a.GetAtomMapNum() for a in Chem.MolFromSmiles(left.split(".")[0], params).GetAtoms())
    assert before == after


def test_the_repair_keeps_the_total_hydrogen_count_the_model_drew():
    repaired, _changes = repair_explicit_hydrogen_counts("[NH2-:13][H:14]>>[NH2-:13][H:14]")
    assert repaired == "[NH-:13][H:14]>>[NH-:13][H:14]"


@pytest.mark.parametrize(
    "smirks",
    [
        "[CH3:1][O:2][H:3].[NH2-:4]>>[CH3:1][O-:2].[NH2:4][H:3]",  # valid as written
        "[CH3:1][O-:2].[CH3:3][Br:4]>>[CH3:1][O:2][CH3:3].[Br-:4]",  # no explicit hydrogen
        "[c:1][I:2]>>[c:1].[I:2]",  # a different defect: not this repair's to fix
        "[CH5:1][H:2]>>[CH5:1][H:2]",  # over-valent beyond its explicit hydrogens
        "",
    ],
)
def test_anything_else_is_returned_unchanged(smirks):
    assert repair_explicit_hydrogen_counts(smirks) == (smirks, [])


def test_a_mech_block_after_the_reaction_is_kept():
    repaired, changes = repair_explicit_hydrogen_counts("[NH2-:1][H:2].[CH3:3]>>[NH2-:1][H:2].[CH3:3] |mech:v1;lp:1>3|")
    assert changes
    assert repaired.endswith(" |mech:v1;lp:1>3|")
    assert repaired.startswith("[NH-:1][H:2].[CH3:3]>>")


FOLDED = [
    # carbanion protonated by ammonia, drawn in the Birch rerun with the single arrow lp:5>13
    (
        "[CH3:1][O:2][C:3]1=[CH:4][CH-:5][CH:6]=[C:7]([CH2:8][CH2:9][NH2:10])[CH:11]1.[NH3:13]"
        ">>[CH3:1][O:2][C:3]1=[CH:4][CH2:5][CH:6]=[C:7]([CH2:8][CH2:9][NH2:10])[CH:11]1.[NH2-:13]",
        13, 5,
    ),
    ("[CH3:1][O-:2].[OH2:3]>>[CH3:1][OH:2].[OH-:3]", 3, 2),
    ("[CH3:1][NH2:2].[OH3+:3]>>[CH3:1][NH3+:2].[OH2:3]", 3, 2),
]


@pytest.mark.parametrize("smirks,donor,acceptor", FOLDED)
def test_a_folded_proton_transfer_is_rewritten_with_the_hydrogen_mapped(smirks, donor, acceptor):
    out = explicit_proton_transfer(smirks, [{"notation": f"lp:{acceptor}>{donor}"}])
    assert out is not None
    assert (out["donor"], out["acceptor"]) == (donor, acceptor)
    h = out["hydrogen"]
    assert f"[H:{h}]" in out["reaction_smirks"].split(">>")[0]
    assert f"[H:{h}]" in out["reaction_smirks"].split(">>")[1]
    assert [push["notation"] for push in out["electron_pushes"]] == [f"lp:{acceptor}>{h}", f"sigma:{h}-{donor}>{donor}"]
    # the strict electron inventory, which refused the folded form, accepts the result
    moves = normalize_electron_pushes(out["electron_pushes"])
    assert validate_radical_moves(out["reaction_smirks"], moves)["valid"]
    # species are unchanged: only the drawing of one hydrogen differs
    def flat(side):
        mol = Chem.MolFromSmiles(side)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        return Chem.MolToSmiles(Chem.RemoveHs(mol))
    for old, new in zip(smirks.split(">>"), out["reaction_smirks"].split(">>")):
        assert flat(old) == flat(new)


def test_the_folded_form_fails_the_strict_inventory_it_is_rewritten_for():
    smirks = FOLDED[1][0]
    result = validate_radical_moves(smirks, normalize_electron_pushes([{"notation": "lp:2>3"}]))
    assert not result["valid"] and "map transferred H explicitly" in result["error"]


@pytest.mark.parametrize(
    "smirks",
    [
        "[CH3:1][O:2][H:5].[NH2-:3]>>[CH3:1][O-:2].[NH2:3][H:5]",  # hydrogen already explicit
        "[CH3:1][O-:2].[CH3:3][Br:4]>>[CH3:1][O:2][CH3:3].[Br-:4]",  # a heavy-atom bond changes
        "[CH3:1][CH2:2].[CH4:3]>>[CH3:1][CH3:2].[CH3:3]",  # hydrogen-atom transfer (radicals change)
        "[CH3:1][CH2+:2].[BH4-:3]>>[CH3:1][CH3:2].[BH3:3]",  # hydride transfer (charges move the other way)
        "C[O-:2].[OH2:3]>>C[OH:2].[OH-:3]",  # not every heavy atom is mapped
        "[CH3:1][O-:2].[OH2:3]>>[CH3:1][OH:2].[OH-:3] |mech:v1;lp:2>3|",  # carries its own arrow block
        "[CH2:1]=[CH2:2].[OH3+:3]>>[CH3:1][CH2+:2].[OH2:3]",  # protonation of a pi bond
        "[Li:1][CH3:2].[OH2:3]>>[Li+:1].[CH4:2].[OH-:3]",  # a bond to the metal breaks
    ],
)
def test_other_steps_are_left_alone(smirks):
    assert explicit_proton_transfer(smirks, [{"notation": "lp:2>3"}]) is None


# ---------------------------------------------------------------- through the proposal tool


def _stub_llm(monkeypatch, payload):
    import json

    class _Response:
        usage = None

        def __init__(self) -> None:
            self.tool_calls = [{"arguments": json.dumps(payload)}]

    class _LLM:
        def invoke(self, *_args, **_kwargs):  # noqa: ANN002, ANN003
            return _Response()

    monkeypatch.setattr("mechanistic_agent.tools.adapter_supports_forced_tools", lambda _model: True)
    monkeypatch.setattr("mechanistic_agent.tools.get_model_api_key", lambda *_a, **_k: "test-key")
    monkeypatch.setattr("mechanistic_agent.tools.get_chat_model", lambda *_a, **_k: _LLM())


def _propose(monkeypatch, candidate, current_state):
    import json

    from mechanistic_agent.tools import propose_intermediates

    monkeypatch.setenv("MECHANISTIC_CHEMISTRY_BACKEND", "python")
    _stub_llm(monkeypatch, {"classification": "intermediate_step", "analysis": "a", "candidates": [candidate]})
    return json.loads(propose_intermediates(
        starting_materials=list(current_state), products=[], current_state=list(current_state),
    ))


def test_a_proposal_with_a_double_counted_hydrogen_is_no_longer_refused(monkeypatch):
    candidate = {
        "rank": 1,
        "intermediate_smiles": "CO",
        "reaction_description": "amide deprotonates methanol",
        # [NH2-:3][H:5] counts the transferred hydrogen twice on the product side
        "reaction_smirks": "[CH3:1][O:2][H:5].[NH2-:3]>>[CH3:1][O-:2].[NH2-:3][H:5]",
        "electron_pushes": [
            {"kind": "lone_pair", "source_atom": "3", "target_atom": "5", "electrons": 2},
            {"kind": "sigma_bond", "source_bond": ["5", "2"], "through_atom": "2", "target_atom": "2", "electrons": 2},
        ],
        "resulting_state": ["C[O-]", "N"],
    }
    payload = _propose(monkeypatch, candidate, ["CO", "[NH2-]"])
    assert payload.get("candidates"), payload.get("rejected_candidates")
    kept = payload["candidates"][0]
    assert kept["smirks_hydrogen_repair"][0]["atom_map"] == 3
    assert "[NH-:3][H:5]" in kept["reaction_smirks"]
    assert kept["reaction_smirks_as_proposed"] == candidate["reaction_smirks"]


def test_a_folded_proton_transfer_proposal_comes_out_with_the_hydrogen_mapped(monkeypatch):
    candidate = {
        "rank": 1,
        "intermediate_smiles": "CO",
        "reaction_description": "methoxide protonated by water",
        "reaction_smirks": "[CH3:1][O-:2].[OH2:3]>>[CH3:1][OH:2].[OH-:3]",
        "electron_pushes": [{"kind": "lone_pair", "source_atom": "2", "target_atom": "3", "electrons": 2}],
        "resulting_state": ["CO", "[OH-]"],
    }
    payload = _propose(monkeypatch, candidate, ["C[O-]", "O"])
    assert payload.get("candidates"), payload.get("rejected_candidates")
    kept = payload["candidates"][0]
    assert kept["proton_transfer_rewrite"] == {"donor": 3, "acceptor": 2, "hydrogen": 4}
    assert [push["notation"] for push in kept["electron_pushes"]] == ["lp:2>4", "sigma:4-3>3"]
    assert "[H:4]" in kept["reaction_smirks"] and "mech:v1;lp:2>4;sigma:4-3>3" in kept["reaction_smirks"]
    assert [push["notation"] for push in kept["electron_pushes_as_proposed"]] == ["lp:2>3"]


def test_a_refused_mech_block_records_what_was_refused(monkeypatch):
    candidate = {
        "rank": 1,
        "intermediate_smiles": "CCCl",
        "reaction_description": "sn2",
        "reaction_smirks": "[CH3:1][CH2:2][Br:3].[Cl-:4]>>[CH3:1][CH2:2][Cl:4].[Br-:3] |mech:v1;nonsense|",
        "electron_pushes": [
            {"kind": "lone_pair", "source_atom": "4", "target_atom": "2", "electrons": 2},
            {"kind": "sigma_bond", "source_bond": ["2", "3"], "through_atom": "3", "target_atom": "3", "electrons": 2},
        ],
        "resulting_state": ["CCCl", "[Br-]"],
    }
    payload = _propose(monkeypatch, candidate, ["CCBr", "[Cl-]"])
    rejected = payload["rejected_candidates"][0]
    assert rejected["reason"] == "reaction_smirks_invalid_mech_block"
    assert rejected["validation_error"]["code"] == "reaction_smirks_invalid_mech_block"
    assert "mech:v1;nonsense" in rejected["validation_error"]["input"]
