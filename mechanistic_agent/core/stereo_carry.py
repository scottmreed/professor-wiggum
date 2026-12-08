"""Keep stereo descriptors on atoms a step does not touch.

A model that rewrites a large molecule for one step often drops ``@``/``@@`` or
``/``/``\\`` marks on centres far from the reaction. The constitution is right,
the product no longer matches a stereo-defined target, and every later step
inherits the loss. ``carry_stereo`` puts the descriptors back, as the spectator
carry puts back species the model dropped.

Only an atom the step leaves alone is restored: the atom and all its neighbours
have a counterpart in the current-state molecule with the same element, charge,
hydrogen count and bonds. A centre the step makes, breaks or changes keeps what
the model wrote. Nothing here rejects a step: without RDKit, on a parse error
or when no safe restoration exists, the state is returned unchanged and the
caller may report the drop.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # pragma: no cover - import guard
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFMCS

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    rdFMCS = None  # type: ignore[assignment]

STEREO_CARRY_SCHEMA = "stereo_carry.v1"

# Bounds that keep the repair cheap inside the loop.
MAX_HEAVY_ATOMS = 200
MCS_TIMEOUT_SECONDS = 2
MIN_SHARED_ATOMS = 3
MIN_SHARED_FRACTION = 0.5


def _parse(smiles: str):
    core = str(smiles or "").split(" |", 1)[0].strip()
    if not core or Chem is None:
        return None
    try:
        mol = Chem.MolFromSmiles(core)
    except Exception:  # noqa: BLE001
        return None
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def _canonical(mol, *, isomeric: bool = True) -> str:
    return Chem.MolToSmiles(mol, isomericSmiles=isomeric)


def _potential_stereo(mol) -> Tuple[Dict[int, bool], Dict[int, bool]]:
    """(atom index -> specified, bond index -> specified) for every possible stereo element."""
    atoms: Dict[int, bool] = {}
    bonds: Dict[int, bool] = {}
    for info in Chem.FindPotentialStereo(mol, cleanIt=False, flagPossible=True):
        specified = info.specified == Chem.StereoSpecified.Specified
        if info.type == Chem.StereoType.Atom_Tetrahedral:
            atoms[info.centeredOn] = specified
        elif info.type == Chem.StereoType.Bond_Double:
            bonds[info.centeredOn] = specified
    return atoms, bonds


def stereo_counts(smiles_list: Sequence[str]) -> Dict[str, int]:
    """Defined and undefined stereo elements (centres and double bonds) over a state."""
    defined = undefined = 0
    for smiles in smiles_list or []:
        mol = _parse(smiles)
        if mol is None:
            continue
        atoms, bonds = _potential_stereo(mol)
        for specified in list(atoms.values()) + list(bonds.values()):
            if specified:
                defined += 1
            else:
                undefined += 1
    return {"defined": defined, "undefined": undefined}


def _odd_permutation(order: Sequence[int]) -> bool:
    seen = [False] * len(order)
    odd = False
    for start in range(len(order)):
        if seen[start]:
            continue
        length = 0
        cursor = start
        while not seen[cursor]:
            seen[cursor] = True
            cursor = order[cursor]
            length += 1
        if length % 2 == 0:
            odd = not odd
    return odd


def _atom_map(source, target) -> Optional[Dict[int, int]]:
    """source atom index -> target atom index over what the two molecules share."""
    if _canonical(source, isomeric=False) == _canonical(target, isomeric=False):
        match = target.GetSubstructMatch(source, useChirality=False)
        if match and len(match) == source.GetNumAtoms():
            return dict(enumerate(match))
        return None
    heavy = min(source.GetNumHeavyAtoms(), target.GetNumHeavyAtoms())
    if heavy < MIN_SHARED_ATOMS or max(source.GetNumHeavyAtoms(), target.GetNumHeavyAtoms()) > MAX_HEAVY_ATOMS:
        return None
    try:
        result = rdFMCS.FindMCS(
            [source, target],
            timeout=MCS_TIMEOUT_SECONDS,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            matchChiralTag=False,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
        )
    except Exception:  # noqa: BLE001
        return None
    # A search cut off by the timeout depends on the machine: use complete results only.
    if getattr(result, "canceled", False):
        return None
    if result.numAtoms < max(MIN_SHARED_ATOMS, int(MIN_SHARED_FRACTION * heavy)):
        return None
    core = Chem.MolFromSmarts(result.smartsString)
    if core is None:
        return None
    source_match = source.GetSubstructMatch(core)
    target_match = target.GetSubstructMatch(core)
    if not source_match or not target_match:
        return None
    return dict(zip(source_match, target_match))


def _same_environment(source_atom, target_atom, mapping: Dict[int, int]) -> bool:
    """The step left this atom alone: same atom, and every bond goes to a mapped neighbour."""
    if (
        source_atom.GetAtomicNum() != target_atom.GetAtomicNum()
        or source_atom.GetFormalCharge() != target_atom.GetFormalCharge()
        or source_atom.GetTotalNumHs() != target_atom.GetTotalNumHs()
        or source_atom.GetDegree() != target_atom.GetDegree()
        or source_atom.GetNumRadicalElectrons() != target_atom.GetNumRadicalElectrons()
    ):
        return False
    target_mol = target_atom.GetOwningMol()
    for bond in source_atom.GetBonds():
        other = mapping.get(bond.GetOtherAtomIdx(source_atom.GetIdx()))
        if other is None:
            return False
        twin = target_mol.GetBondBetweenAtoms(target_atom.GetIdx(), other)
        if twin is None or twin.GetBondType() != bond.GetBondType():
            return False
    return True


def _restore_centre(source_atom, target_atom, mapping: Dict[int, int]) -> bool:
    tag = source_atom.GetChiralTag()
    if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
        return False
    source_order = [bond.GetOtherAtomIdx(source_atom.GetIdx()) for bond in source_atom.GetBonds()]
    target_order = [bond.GetOtherAtomIdx(target_atom.GetIdx()) for bond in target_atom.GetBonds()]
    mapped = [mapping[index] for index in source_order]
    if sorted(mapped) != sorted(target_order):
        return False
    # A chiral tag is read against the order of the atom's bonds. The same
    # arrangement written with the neighbours in an odd permutation is the other tag.
    if _odd_permutation([target_order.index(index) for index in mapped]):
        tag = (
            Chem.ChiralType.CHI_TETRAHEDRAL_CCW
            if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW
            else Chem.ChiralType.CHI_TETRAHEDRAL_CW
        )
    target_atom.SetChiralTag(tag)
    return True


def _restore_double_bond(source_bond, target_bond, mapping: Dict[int, int]) -> bool:
    stereo = source_bond.GetStereo()
    cis = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
    trans = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
    if stereo not in cis + trans:
        return False
    references = list(source_bond.GetStereoAtoms())
    if len(references) != 2:
        return False
    begin = mapping.get(source_bond.GetBeginAtomIdx())
    end = mapping.get(source_bond.GetEndAtomIdx())
    first, second = mapping.get(references[0]), mapping.get(references[1])
    if None in (begin, end, first, second):
        return False
    target_mol = target_bond.GetOwningMol()
    # The reference atoms sit on the bond's begin and end atoms; keep them paired
    # with the same ends in the target, whichever way its bond is written.
    if target_bond.GetBeginAtomIdx() == begin and target_bond.GetEndAtomIdx() == end:
        near, far = first, second
    elif target_bond.GetBeginAtomIdx() == end and target_bond.GetEndAtomIdx() == begin:
        near, far = second, first
    else:
        return False
    if (
        target_mol.GetBondBetweenAtoms(target_bond.GetBeginAtomIdx(), near) is None
        or target_mol.GetBondBetweenAtoms(target_bond.GetEndAtomIdx(), far) is None
    ):
        return False
    target_bond.SetStereoAtoms(near, far)
    target_bond.SetStereo(Chem.BondStereo.STEREOCIS if stereo in cis else Chem.BondStereo.STEREOTRANS)
    return True


def _restore_from(source, target) -> Optional[Tuple[str, int, int]]:
    """Copy descriptors from ``source`` onto untouched, unspecified elements of ``target``.

    Returns (new SMILES, centres restored, double bonds restored) or ``None``."""
    target_atoms, target_bonds = _potential_stereo(target)
    open_atoms = {index for index, specified in target_atoms.items() if not specified}
    open_bonds = {index for index, specified in target_bonds.items() if not specified}
    if not open_atoms and not open_bonds:
        return None
    mapping = _atom_map(source, target)
    if not mapping:
        return None
    work = Chem.RWMol(target)
    centres = 0
    for source_atom in source.GetAtoms():
        target_index = mapping.get(source_atom.GetIdx())
        if target_index is None or target_index not in open_atoms:
            continue
        target_atom = work.GetAtomWithIdx(target_index)
        if _same_environment(source_atom, target_atom, mapping) and _restore_centre(source_atom, target_atom, mapping):
            centres += 1
    bonds = 0
    for source_bond in source.GetBonds():
        if source_bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        begin = mapping.get(source_bond.GetBeginAtomIdx())
        end = mapping.get(source_bond.GetEndAtomIdx())
        if begin is None or end is None:
            continue
        target_bond = work.GetBondBetweenAtoms(begin, end)
        if target_bond is None or target_bond.GetIdx() not in open_bonds:
            continue
        if not (
            _same_environment(source_bond.GetBeginAtom(), work.GetAtomWithIdx(begin), mapping)
            and _same_environment(source_bond.GetEndAtom(), work.GetAtomWithIdx(end), mapping)
        ):
            continue
        if _restore_double_bond(source_bond, target_bond, mapping):
            bonds += 1
    if not centres and not bonds:
        return None
    try:
        # No stereo re-perception here: it would discard the cis/trans marks just
        # set (they carry no bond directions). Writing and re-reading the SMILES
        # below is the check that every restored element is a real one.
        restored = work.GetMol()
        smiles = _canonical(restored)
        check = Chem.MolFromSmiles(smiles)
    except Exception:  # noqa: BLE001
        return None
    if check is None or _canonical(check, isomeric=False) != _canonical(target, isomeric=False):
        return None
    before = sum(_potential_stereo(target)[0].values()) + sum(_potential_stereo(target)[1].values())
    after_atoms, after_bonds = _potential_stereo(check)
    gained = sum(after_atoms.values()) + sum(after_bonds.values()) - before
    if gained <= 0:
        return None
    return smiles, centres, bonds


def carry_stereo(current_state: Sequence[str], resulting_state: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Restore stereo descriptors the step dropped from atoms it did not touch.

    Returns ``{"resulting_state", "restored": [{before, after, source, centres,
    double_bonds}], "schema"}`` or ``None`` when nothing was restored."""
    if Chem is None:
        return None
    sources = []
    current_keys = set()
    for smiles in current_state or []:
        mol = _parse(smiles)
        if mol is None:
            continue
        current_keys.add(_canonical(mol))
        atoms, bonds = _potential_stereo(mol)
        if any(atoms.values()) or any(bonds.values()):
            sources.append((str(smiles), mol))
    if not sources:
        return None
    new_state: List[str] = []
    restored: List[Dict[str, Any]] = []
    for smiles in resulting_state or []:
        text = str(smiles)
        mol = _parse(text)
        # A species the step carried over unchanged already has its descriptors.
        if mol is None or " |" in text or _canonical(mol) in current_keys:
            new_state.append(text)
            continue
        # Closest molecule first: the one this species was made from.
        ranked = sorted(sources, key=lambda item: abs(item[1].GetNumHeavyAtoms() - mol.GetNumHeavyAtoms()))
        fixed: Optional[Tuple[str, int, int]] = None
        origin = ""
        for source_smiles, source in ranked[:3]:
            fixed = _restore_from(source, mol)
            if fixed is not None:
                origin = source_smiles
                break
        if fixed is None:
            new_state.append(text)
            continue
        new_state.append(fixed[0])
        restored.append(
            {"before": text, "after": fixed[0], "source": origin, "centres": fixed[1], "double_bonds": fixed[2]}
        )
    if not restored:
        return None
    return {"schema": STEREO_CARRY_SCHEMA, "resulting_state": new_state, "restored": restored}


__all__ = ["STEREO_CARRY_SCHEMA", "carry_stereo", "stereo_counts"]
