"""Deterministic repairs of mechanical notation slips in a proposed reaction SMIRKS.

Two slips sent otherwise sound proposals back to the model or left a correct
step with arrows no check could read:

* **Double-counted hydrogen.** A transferred hydrogen is written as an explicit
  mapped atom (``[H:16]``) but the bracket of the atom it sits on still counts
  it (``[CH:10]([H:16])(...)`` with four other bonds), so the species does not
  parse. ``repair_explicit_hydrogen_counts`` lowers the bracket count of an
  over-valent atom by the explicit hydrogens it carries, and nothing else.
* **Folded proton transfer.** A pure proton transfer is written with the
  hydrogen folded into both brackets (``[CH-:5].[NH3:13]>>[CH2:5].[NH2-:13]``)
  and one arrow between the heavy atoms. ``explicit_proton_transfer`` rewrites
  it with the transferred hydrogen as a mapped atom and the two arrows a proton
  transfer has: acceptor lone pair to H, H-donor bond to the donor.

Both only change how a step is written. The species, charges and atom maps of
the step stay the same, and every validator still runs on the result.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

try:  # pragma: no cover - RDKit is a hard dependency of the validators
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]

_MAX_REPAIR_PASSES = 12

# Atoms that give or take a proton in an ordinary acid/base step.
_PROTON_SITES = frozenset({5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53})


def _params(sanitize: bool):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = sanitize
    return params


def _split_suffix(text: str) -> Tuple[str, str]:
    """The reaction core and whatever follows it (a CXSMILES / ``mech:v1`` block)."""
    match = re.match(r"^(\S+)(.*)$", text.strip(), flags=re.DOTALL)
    if not match:
        return text.strip(), ""
    return match.group(1), match.group(2)


def _parses(token: str) -> bool:
    try:
        return Chem.MolFromSmiles(token, _params(True)) is not None
    except Exception:
        return False


def _repair_species(token: str) -> Optional[Tuple[str, List[Dict[str, Any]]]]:
    """``token`` with over-counted bracket hydrogens lowered, or None when that does not fix it."""
    try:
        mol = Chem.MolFromSmiles(token, _params(False))
    except Exception:
        mol = None
    if mol is None:
        return None
    lowered: Dict[int, int] = {}
    for _ in range(_MAX_REPAIR_PASSES):
        try:
            problems = Chem.DetectChemistryProblems(mol)
        except Exception:
            return None
        if not problems:
            break
        progressed = False
        for problem in problems:
            if problem.GetType() != "AtomValenceException":
                return None
            atom = mol.GetAtomWithIdx(problem.GetAtomIdx())
            explicit_h = sum(1 for nbr in atom.GetNeighbors() if nbr.GetAtomicNum() == 1)
            done = lowered.get(atom.GetIdx(), 0)
            if atom.GetAtomicNum() <= 1 or atom.GetNumExplicitHs() < 1 or done >= explicit_h:
                return None
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
            lowered[atom.GetIdx()] = done + 1
            progressed = True
        if not progressed:
            return None
    else:
        return None
    if not lowered:
        return None
    try:
        repaired = Chem.MolToSmiles(mol, canonical=False)
    except Exception:
        return None
    if not _parses(repaired):
        return None
    changes = [
        {
            "atom_map": mol.GetAtomWithIdx(idx).GetAtomMapNum() or None,
            "element": mol.GetAtomWithIdx(idx).GetSymbol(),
            "hydrogens_removed": count,
        }
        for idx, count in sorted(lowered.items())
    ]
    return repaired, changes


def repair_explicit_hydrogen_counts(reaction_smirks: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """Lower bracket hydrogen counts that double-count an explicit mapped hydrogen.

    Returns ``(reaction_smirks, changes)``; ``changes`` is empty and the text is
    returned unchanged when nothing needed (or could be given) this repair. Only
    a species that fails to parse is touched, and only at the atoms RDKit reports
    as over-valent that carry an explicit hydrogen.
    """
    text = str(reaction_smirks or "").strip()
    if Chem is None or not text or "[H" not in text:
        return text, []
    core, suffix = _split_suffix(text)
    if core.count(">>") != 1:
        return text, []
    all_changes: List[Dict[str, Any]] = []
    sides: List[str] = []
    for side_name, side in zip(("reactants", "products"), core.split(">>")):
        tokens: List[str] = []
        for token in side.split("."):
            if not token or "[H" not in token or _parses(token):
                tokens.append(token)
                continue
            fixed = _repair_species(token)
            if fixed is None:
                tokens.append(token)
                continue
            tokens.append(fixed[0])
            all_changes.extend({"side": side_name, "species": token, **change} for change in fixed[1])
        sides.append(".".join(tokens))
    if not all_changes:
        return text, []
    return ">>".join(sides) + suffix, all_changes


def _folded_hydrogens(atom) -> int:
    return int(atom.GetTotalNumHs())


def _heavy_profile(mol) -> Optional[Dict[int, Dict[str, Any]]]:
    """Per mapped heavy atom: element, charge, radicals, hydrogens (folded and explicit) and bonds."""
    profile: Dict[int, Dict[str, Any]] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        number = atom.GetAtomMapNum()
        if number <= 0 or number in profile:
            return None
        bonds: Dict[int, float] = {}
        explicit: List[int] = []
        for bond in atom.GetBonds():
            other = bond.GetOtherAtom(atom)
            if other.GetAtomicNum() == 1:
                explicit.append(other.GetAtomMapNum())
                continue
            if other.GetAtomMapNum() <= 0:
                return None
            bonds[other.GetAtomMapNum()] = bond.GetBondTypeAsDouble()
        profile[number] = {
            "element": atom.GetAtomicNum(),
            "charge": atom.GetFormalCharge(),
            "radicals": atom.GetNumRadicalElectrons(),
            "folded": _folded_hydrogens(atom),
            "explicit": sorted(explicit),
            "bonds": bonds,
            "index": atom.GetIdx(),
        }
    return profile


def _add_mapped_hydrogen(mol, atom_index: int, map_number: int):
    """A copy of ``mol`` with one folded hydrogen of the atom drawn as ``[H:map_number]``."""
    editable = Chem.RWMol(mol)
    atom = editable.GetAtomWithIdx(atom_index)
    folded = atom.GetTotalNumHs()
    atom.SetNoImplicit(True)
    atom.SetNumExplicitHs(folded - 1)
    hydrogen = Chem.Atom(1)
    hydrogen.SetAtomMapNum(map_number)
    hydrogen.SetNoImplicit(True)
    new_index = editable.AddAtom(hydrogen)
    editable.AddBond(atom_index, new_index, Chem.BondType.SINGLE)
    result = editable.GetMol()
    Chem.SanitizeMol(result)
    return result


def explicit_proton_transfer(reaction_smirks: Any, electron_pushes: Any = None) -> Optional[Dict[str, Any]]:
    """Rewrite a folded pure proton transfer with the hydrogen mapped and its two arrows.

    Applies only when every heavy atom is mapped the same on both sides, no bond
    between heavy atoms changes, and exactly two atoms change: a donor that loses
    one folded hydrogen and one unit of charge, and an acceptor that gains them.
    Radical counts must not change, so hydrogen-atom and hydride transfers are
    left alone, as is anything carrying a CXSMILES / ``mech`` block.

    Returns ``{"reaction_smirks", "electron_pushes", "donor", "acceptor",
    "hydrogen"}`` or None when the step is not such a transfer.
    """
    text = str(reaction_smirks or "").strip()
    if Chem is None or not text or "|" in text or " " in text or text.count(">>") != 1:
        return None
    left_text, right_text = text.split(">>")
    if not left_text or not right_text:
        return None
    try:
        left = Chem.MolFromSmiles(left_text, _params(True))
        right = Chem.MolFromSmiles(right_text, _params(True))
    except Exception:
        return None
    if left is None or right is None:
        return None
    before, after = _heavy_profile(left), _heavy_profile(right)
    if not before or not after or set(before) != set(after):
        return None
    donor = acceptor = None
    for number, was in before.items():
        now = after[number]
        if was["element"] != now["element"] or was["bonds"] != now["bonds"] or was["radicals"] != now["radicals"]:
            return None
        if was["explicit"] != now["explicit"]:
            return None  # an explicit hydrogen already moves: nothing is folded
        d_h, d_charge = now["folded"] - was["folded"], now["charge"] - was["charge"]
        if d_h == 0 and d_charge == 0:
            continue
        if d_h == -1 and d_charge == -1 and donor is None:
            donor = number
        elif d_h == 1 and d_charge == 1 and acceptor is None:
            acceptor = number
        else:
            return None
    if donor is None or acceptor is None:
        return None
    if before[donor]["element"] not in _PROTON_SITES or before[acceptor]["element"] not in _PROTON_SITES:
        return None
    used = {a.GetAtomMapNum() for mol in (left, right) for a in mol.GetAtoms()}
    hydrogen = max(used) + 1
    try:
        new_left = _add_mapped_hydrogen(left, before[donor]["index"], hydrogen)
        new_right = _add_mapped_hydrogen(right, after[acceptor]["index"], hydrogen)
        rewritten = f"{Chem.MolToSmiles(new_left, canonical=False)}>>{Chem.MolToSmiles(new_right, canonical=False)}"
    except Exception:
        return None
    if Chem.MolFromSmiles(rewritten.split(">>")[0], _params(True)) is None:
        return None
    if Chem.MolFromSmiles(rewritten.split(">>")[1], _params(True)) is None:
        return None
    a, d, h = str(acceptor), str(donor), str(hydrogen)
    pushes = [
        {"kind": "lone_pair", "source_atom": a, "target_atom": h, "electrons": 2, "notation": f"lp:{a}>{h}"},
        {
            "kind": "sigma_bond",
            "source_bond": [h, d],
            "through_atom": d,
            "target_atom": d,
            "electrons": 2,
            "notation": f"sigma:{h}-{d}>{d}",
        },
    ]
    return {
        "reaction_smirks": rewritten,
        "electron_pushes": pushes,
        "donor": donor,
        "acceptor": acceptor,
        "hydrogen": hydrogen,
        "original_reaction_smirks": text,
        "original_electron_pushes": electron_pushes,
    }


__all__ = ["explicit_proton_transfer", "repair_explicit_hydrogen_counts"]
