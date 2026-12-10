"""Does a reaction SMIRKS use the species its step's state holds?

A whole-species SMIRKS and the recorded state often spell the same species
differently, and a plain canonical-SMILES comparison then calls a sound step a
mismatch. On the stored CbyD dev100 harness runs the differences were:

* **stereo left off the SMIRKS**: the state keeps ``[C@H]``, the mapped SMIRKS
  is drawn flat;
* **salt spelling**: the state holds ``[Li][S]CC`` (the input's covalent
  drawing) and the SMIRKS uses ``[Li+]`` and ``CC[S-]``;
* **an extra reagent equivalent** the step drew from the reagent pool (a second
  methanol) that the recorded state does not list.

``side_in_state`` compares one SMIRKS side with a state fragment by fragment:
dots are split, a covalent bond from an alkali metal to a non-metal is read as
the ion pair, and a SMIRKS fragment drawn without any stereo matches a state
fragment of the same constitution. A fragment drawn with stereo must match it.

``classify_reactants`` is the harness's pre-acceptance check: every SMIRKS
reactant is placed in one of ``state`` (held as written, up to the spelling
above), ``resonance``, ``conjugate`` (a protonation state of a held species),
``pool`` (a listed reagent or its conjugate), ``small`` (at most one heavy
atom), ``fragment`` (a reacting core, not a whole species) or ``absent``.
Only ``absent`` is a defect: the SMIRKS describes a species the reaction does
not have.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:  # pragma: no cover - RDKit is a hard dependency of the validators
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]

_ALKALI = frozenset({3, 11, 19, 37, 55})
_METALS = frozenset(
    {3, 4, 11, 12, 13, 19, 20, 37, 38, 55, 56, *range(21, 32), *range(39, 51), *range(57, 84)}
)

Fragment = Tuple[str, str, bool]  # (isomeric key, flat key, drawn with stereo)


def _parse(smiles: Any):
    if Chem is None:
        return None
    text = str(smiles or "").strip()
    if not text:
        return None
    try:
        mol = Chem.MolFromSmiles(text)
    except Exception:
        return None
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    try:
        mol = Chem.RemoveHs(mol)
    except Exception:
        pass
    return mol


def _ionised(mol):
    """``mol`` with every alkali-metal to non-metal covalent bond read as an ion pair."""
    cuts = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for bond in mol.GetBonds()
        if (bond.GetBeginAtom().GetAtomicNum() in _ALKALI) != (bond.GetEndAtom().GetAtomicNum() in _ALKALI)
        and not (
            bond.GetBeginAtom().GetAtomicNum() in _METALS and bond.GetEndAtom().GetAtomicNum() in _METALS
        )
    ]
    if not cuts:
        return mol
    editable = Chem.RWMol(mol)
    for atom in editable.GetAtoms():
        hydrogens = atom.GetTotalNumHs()
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(hydrogens)
    for begin, end in cuts:
        editable.RemoveBond(begin, end)
        for index in (begin, end):
            atom = editable.GetAtomWithIdx(index)
            atom.SetFormalCharge(atom.GetFormalCharge() + (1 if atom.GetAtomicNum() in _ALKALI else -1))
    result = editable.GetMol()
    try:
        Chem.SanitizeMol(result)
    except Exception:
        return mol
    return result


def fragments(smiles: Any) -> Optional[List[Fragment]]:
    """The ionised, dot-separated fragments of one species; None if it does not parse."""
    mol = _parse(smiles)
    if mol is None:
        return None
    try:
        parts = Chem.GetMolFrags(_ionised(mol), asMols=True, sanitizeFrags=False)
        out: List[Fragment] = []
        for part in parts:
            iso = Chem.MolToSmiles(part)
            flat = Chem.MolToSmiles(part, isomericSmiles=False)
            out.append((iso, flat, iso != flat))
        return out
    except Exception:
        return None


def _pool_of(state: Iterable[Any]) -> Optional[List[Fragment]]:
    pool: List[Fragment] = []
    for item in state or []:
        parts = fragments(item)
        if parts is None:
            return None
        pool.extend(parts)
    return pool


def _take(pool: List[Fragment], wanted: Fragment) -> bool:
    """Remove one pool fragment that ``wanted`` matches; a flat SMIRKS fragment
    matches any stereoisomer, a stereo-drawn one only itself."""
    iso, flat, drawn_with_stereo = wanted
    for index, held in enumerate(pool):
        if held[0] == iso:
            del pool[index]
            return True
    if not drawn_with_stereo:
        for index, held in enumerate(pool):
            if held[1] == flat:
                del pool[index]
                return True
    return False


def side_in_state(side: Any, state: Sequence[Any]) -> bool:
    """Every fragment of one SMIRKS side is held by the state, copy for copy."""
    wanted = fragments(side)
    pool = _pool_of(state)
    if not wanted or pool is None:
        return False
    return all(_take(pool, fragment) for fragment in wanted)


def _heavy_atoms(smiles: str) -> int:
    mol = _parse(smiles)
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1) if mol is not None else 0


def _is_whole_species(token: str) -> bool:
    """A reacting core such as ``[C:1](=[O:2])[N:3]`` parses with open valences
    (radical electrons); a whole species does not, unless it is a real radical,
    which the state then holds as written."""
    mol = _parse(token)
    return mol is not None and not any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())


def _has_metal(smiles: str) -> bool:
    mol = _parse(smiles)
    return mol is not None and any(atom.GetAtomicNum() in _METALS for atom in mol.GetAtoms())


def _neutral_parent(smiles: str) -> Optional[str]:
    try:
        from mechanistic_agent.core.mechanism_audit import neutral_parent

        return neutral_parent(smiles) or None
    except Exception:
        return None


def _resonance(smiles: str) -> Optional[str]:
    try:
        from mechanistic_agent.resonance import resonance_key

        key = resonance_key(smiles)
        return str(key) if key is not None else None
    except Exception:
        return None


def _reactant_tokens(reaction_smirks: Any) -> Optional[List[str]]:
    text = str(reaction_smirks or "").strip().split(" ")[0].split("|")[0].strip()
    if text.count(">>") != 1:
        return None
    left = text.split(">>")[0]
    tokens = [token for token in left.split(".") if token.strip()]
    return tokens or None


def classify_reactants(
    current_state: Sequence[Any],
    reaction_smirks: Any,
    pool: Iterable[Any] = (),
) -> Optional[Dict[str, Any]]:
    """Where each SMIRKS reactant comes from; None when the SMIRKS cannot be read.

    Returns ``{"reactants": [{"species", "source"}], "absent": [...], "from_pool": [...]}``.
    """
    tokens = _reactant_tokens(reaction_smirks)
    held = _pool_of(current_state)
    if tokens is None or held is None:
        return None
    state_list = [str(item) for item in current_state or []]
    state_resonance = {key for key in (_resonance(s) for s in state_list) if key}
    state_parents = {key for key in (_neutral_parent(s) for s in state_list) if key}
    pool_list = [str(item) for item in pool or [] if str(item or "").strip()]
    pool_fragments = _pool_of(pool_list) or []
    pool_flat = {fragment[1] for fragment in pool_fragments}
    pool_parents = {key for key in (_neutral_parent(s) for s in pool_list) if key}
    rows: List[Dict[str, Any]] = []
    for token in tokens:
        parts = fragments(token)
        if parts is None:
            return None
        label = Chem.MolToSmiles(_parse(token))
        trial = list(held)
        if all(_take(trial, part) for part in parts):
            held[:] = trial
            source = "state"
        elif not _is_whole_species(token) or _has_metal(token):
            # A reacting core, or a metal centre drawn with part of its ligands:
            # bracket metals carry no open valence to tell the two apart.
            source = "fragment"
        elif _heavy_atoms(token) <= 1:
            source = "small"
        elif _resonance(label) in state_resonance:
            source = "resonance"
        elif _neutral_parent(label) in state_parents:
            source = "conjugate"
        elif all(part[1] in pool_flat for part in parts) or _neutral_parent(label) in pool_parents:
            source = "pool"
        else:
            source = "absent"
        rows.append({"species": label, "source": source})
    return {
        "reactants": rows,
        "absent": [row["species"] for row in rows if row["source"] == "absent"],
        "from_pool": [row["species"] for row in rows if row["source"] == "pool"],
    }


__all__ = ["classify_reactants", "fragments", "side_in_state"]
