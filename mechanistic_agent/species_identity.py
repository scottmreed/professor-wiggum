"""One answer to "is this the same species" and "how many copies are there".

The step tool, the spectator carry and the scorer each compared species their
own way, so a radical written with and without its CXSMILES ``|^1:n|`` tag, or a
salt written whole (``[BH4-].[Li+]``) against its free ions, counted as different
species. Everything here compares on one key:

* ``species_key``: canonical SMILES of one species with atom maps removed and
  explicit hydrogens folded in. A trailing CX block is read by RDKit and never
  becomes part of the key, so ``X`` and ``X |^1:5|`` share a key.
* ``fragments``: a multiset of keys over every dot-separated fragment, so a
  salt counts as its ions and two copies stay two copies.

State lists keep the spelling the model wrote; only comparisons use the key.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Optional

try:  # pragma: no cover - RDKit is a hard dependency of the validators
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]


def _mol(smiles: str):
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


def species_key(smiles: str) -> Optional[str]:
    """Canonical, map-free key of one species (dots kept); None if unparseable."""
    mol = _mol(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def fragment_keys(smiles: str) -> Optional[List[str]]:
    """Keys of the dot-separated fragments of one species; None if unparseable."""
    mol = _mol(smiles)
    if mol is None:
        return None
    try:
        parts = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        return [Chem.MolToSmiles(part) for part in parts]
    except Exception:
        return None


def fragments(state: Iterable[str]) -> Optional[Counter]:
    """Multiset of fragment keys over a state; None if any species is unparseable."""
    counts: Counter = Counter()
    for item in state or []:
        keys = fragment_keys(str(item))
        if keys is None:
            return None
        counts.update(keys)
    return counts


def count(state: Iterable[str], species: str) -> int:
    """How many whole copies of ``species`` (all its fragments) the state holds."""
    have = fragments(state)
    need = fragments([species])
    if have is None or not need:
        return 0
    return min(have.get(key, 0) // amount for key, amount in need.items())


def contains(state: Iterable[str], species: str) -> bool:
    """True when the state holds every fragment of ``species`` with enough copies."""
    return count(state, species) >= 1
