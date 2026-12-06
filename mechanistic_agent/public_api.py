"""Stable, stateless entry points for products that bring their own proposer.

The harness loop has one LLM call per step (``propose_intermediates``); the
rest of a step is deterministic: ``predict_mechanistic_step`` reads the SMIRKS
and arrows, ``validate_mechanism_step_output`` checks the step, and the retry
feedback tells the proposer what to fix. This module exposes that deterministic
part without a :class:`~mechanistic_agent.core.coordinator.RunCoordinator`, a
database or a model key, so a host product can let an outside model (for
example a ChatGPT, Grok or Claude user over MCP) propose each step while the
harness checks it.

Hosts import only this module. ``PUBLIC_API_VERSION`` changes only on a
breaking change to a signature or to a returned key.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem, rdBase

from .core.mapped_state import (
    LOOP_HYDROGEN_POLICY,
    MappedState,
    advance_mapped_loop_state,
)
from .core.mechanism_moves import (
    MechanismMoveFormatError,
    extract_mechanism_moves,
    normalize_electron_pushes,
    push_is_one_electron,
)
from .core.radical_validation import moves_agree
from .core.step_feedback import retry_feedback_for_validation, validation_signature
from .core.validators import validate_mechanism_step_output
from .core.mechanism_moves import implied_bond_deltas, reaction_bond_deltas
from .tools import _canonicalise_candidate_smiles, analyse_balance, predict_mechanistic_step

PUBLIC_API_VERSION = 1

MAX_CANDIDATE_SMIRKS_CHARS = 4000


@dataclass(frozen=True)
class _PublicRunConfig:
    """The run-config attributes the validators read. Python RDKit only: no
    ``rdkit-agent`` subprocess per call, so results do not depend on the host."""

    chemistry_backend: str = "python"
    chemistry_backend_parity: bool = False
    metal_center_policy: str = "soft"
    dbe_policy: str = "strict"


_CONFIG = _PublicRunConfig()


class PublicApiError(ValueError):
    """An input the public API cannot work with. ``code`` is stable."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.details = details

    def as_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.details}


# --------------------------------------------------------------------------
# Starting state
# --------------------------------------------------------------------------


def _canonical(smiles: str, *, field: str) -> str:
    text = str(smiles or "").strip()
    if not text:
        raise PublicApiError("invalid_smiles", f"{field}: empty SMILES", field=field)
    blocker = rdBase.BlockLogs()
    try:
        mol = Chem.MolFromSmiles(text)
    finally:
        del blocker
    if mol is None:
        raise PublicApiError("invalid_smiles", f"{field}: RDKit cannot parse {text!r}", field=field, smiles=text)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def _number_heavy_atoms(smiles: str, start: int) -> Tuple[str, List[int]]:
    """Give every heavy atom of ``smiles`` a map number from ``start`` upward."""
    mol = Chem.MolFromSmiles(smiles)
    maps: List[int] = []
    number = start
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        atom.SetAtomMapNum(number)
        maps.append(number)
        number += 1
    return Chem.MolToSmiles(mol), maps


def map_starting_state(
    starting_materials: Sequence[str],
    products: Sequence[str] = (),
    reagents: Sequence[str] = (),
    catalysts: Sequence[str] = (),
) -> Dict[str, Any]:
    """Canonicalise the inputs and number every heavy atom once.

    Every species present at step 0 (starting materials, then reagents, then
    catalysts) is numbered from 1 with disjoint map numbers, so a proposer
    never has to invent them. Returns the mapped state, which input each map
    number came from, the next free map number (for an explicit ``[H:n]`` in a
    hydride shift or hydrogen-atom transfer), the RDKit balance of starting
    materials against products when products are given, and a
    :class:`MappedState` snapshot to pass to :func:`advance_state`.
    """
    if not starting_materials:
        raise PublicApiError("missing_starting_materials", "Give at least one starting material")
    roles: List[Tuple[str, str, int]] = []
    for role, items in (("starting_material", starting_materials), ("reagent", reagents), ("catalyst", catalysts)):
        for index, item in enumerate(items or []):
            roles.append((role, _canonical(item, field=f"{role}[{index}]"), index))
    canonical_products = [_canonical(p, field=f"product[{i}]") for i, p in enumerate(products or [])]

    mapped: List[str] = []
    origin_by_map: Dict[int, Dict[str, Any]] = {}
    next_map = 1
    for order, (role, smiles, index) in enumerate(roles):
        mapped_smiles, maps = _number_heavy_atoms(smiles, next_map)
        next_map += len(maps)
        mapped.append(mapped_smiles)
        for number in maps:
            origin_by_map[number] = {"role": role, "index": index, "species": order}

    state = MappedState.from_smiles(mapped, hydrogen_policy=LOOP_HYDROGEN_POLICY)
    balance: Optional[Dict[str, Any]] = None
    if canonical_products:
        try:
            starting = [smiles for role, smiles, _ in roles if role == "starting_material"]
            parsed_balance = json.loads(analyse_balance(starting, canonical_products))
            balance = parsed_balance.get("rdkit", parsed_balance) if isinstance(parsed_balance, dict) else None
        except Exception as exc:  # noqa: BLE001 - balance is advisory here
            balance = {"error": str(exc)}
    return {
        "api_version": PUBLIC_API_VERSION,
        "starting_materials": [s for role, s, _ in roles if role == "starting_material"],
        "reagents": [s for role, s, _ in roles if role == "reagent"],
        "catalysts": [s for role, s, _ in roles if role == "catalyst"],
        "products": canonical_products,
        "mapped_current_state": mapped,
        "origin_by_map": origin_by_map,
        "next_map_number": max(next_map, int(state.next_map)),
        "balance": balance,
        "snapshot": state.snapshot(),
    }


# --------------------------------------------------------------------------
# One step
# --------------------------------------------------------------------------


def _split_core(reaction_smirks: str) -> str:
    text = str(reaction_smirks or "").strip()
    bar = text.find(" |")
    if bar < 0 and text.endswith("|") and "|" in text[:-1]:
        bar = text.index("|")
    return text[:bar].strip() if bar >= 0 else text


def duplicate_atom_maps(reaction_smirks: str) -> Dict[str, List[int]]:
    """Map numbers that repeat within the reactant side or the product side.

    RDKit and the bond-delta dictionaries key atoms by map number, so a repeat
    silently overwrites one atom with another. Unparseable sides are left to
    the step checker, which reports them in its own words.
    """
    core = _split_core(reaction_smirks)
    if ">" not in core:
        return {}
    parts = core.split(">")
    sides = {"reactants": parts[0], "products": parts[-1]}
    params = Chem.SmilesParserParams()
    params.sanitize = False
    params.removeHs = False
    out: Dict[str, List[int]] = {}
    blocker = rdBase.BlockLogs()
    try:
        for name, side in sides.items():
            if not side.strip():
                continue
            mol = Chem.MolFromSmiles(side, params)
            if mol is None:
                continue
            counts = Counter(a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum() > 0)
            repeats = sorted(n for n, c in counts.items() if c > 1)
            if repeats:
                out[name] = repeats
    finally:
        del blocker
    return out


def _failed(check: str, message: str, **details: Any) -> Dict[str, Any]:
    validation = {
        "passed": False,
        "checks": [{"name": check, "passed": False, "details": {"error": message, **details}}],
    }
    return {
        "api_version": PUBLIC_API_VERSION,
        "passed": False,
        "validation": validation,
        "step_output": None,
        "contains_target_product": False,
        "feedback": retry_feedback_for_validation(validation),
        "signature": validation_signature(validation),
    }


def _canonical_or_none(smiles: str) -> Optional[str]:
    """Canonical SMILES with map numbers and explicit (formerly mapped) H removed."""
    blocker = rdBase.BlockLogs()
    try:
        mol = Chem.MolFromSmiles(str(smiles or ""))
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        mol = Chem.RemoveHs(mol)
        return Chem.MolToSmiles(mol)
    except Exception:  # noqa: BLE001 - an unparseable species is reported by the checker
        return None
    finally:
        del blocker


def _harness_canonical(smiles: str) -> str:
    """Map numbers removed, then the harness's own canonical form (radicals
    carry a CXSMILES ``|^1:n|`` tag), so states compare exactly as in a run."""
    plain = _canonical_or_none(smiles) or str(smiles)
    try:
        canonical, _ = _canonicalise_candidate_smiles(plain, backend_config=_CONFIG)
    except Exception:  # noqa: BLE001 - leave it for the checker to report
        canonical = None
    return canonical or plain


def unmapped(species: Iterable[str]) -> List[str]:
    """Each species without map numbers, in the harness's canonical form
    (left as written when RDKit cannot read it)."""
    return [_harness_canonical(s) for s in species if str(s or "").strip()]


def _bond_label(pair: Sequence[int]) -> str:
    return "-".join(str(int(n)) for n in pair)


def arrow_bond_agreement(reaction_smirks: str, moves: Sequence[Any]) -> Dict[str, Any]:
    """Do the arrows account for every bond the SMIRKS makes or breaks?

    Compares the bond changes the arrows imply with the changes between the
    two sides of the SMIRKS, by atom pair and direction only (a formed bond
    against a broken one), so bond-order and aromatic bookkeeping never
    count. Half-order changes (an aromatic bond becoming single or double)
    are ignored: they are resonance, not an arrow. The harness records the
    two lists; it does not compare them for two-electron steps.
    """
    try:
        observed = reaction_bond_deltas(reaction_smirks)
        implied = implied_bond_deltas(moves)
    except Exception as exc:  # noqa: BLE001
        return {"passed": True, "skipped": True, "reason": str(exc)}

    def _signs(entries: Sequence[Dict[str, Any]], *, threshold: float) -> Dict[Tuple[int, int], int]:
        out: Dict[Tuple[int, int], int] = {}
        for entry in entries or []:
            pair = entry.get("pair") or []
            delta = float(entry.get("delta") or 0.0)
            if len(pair) != 2 or abs(delta) < threshold:
                continue
            key = tuple(sorted(int(n) for n in pair))
            out[key] = 1 if delta > 0 else -1
        return out

    seen = _signs(observed, threshold=0.99)
    drawn = _signs(implied, threshold=0.01)
    unexplained = [
        {"bond": _bond_label(pair), "change": "forms" if sign > 0 else "breaks"}
        for pair, sign in sorted(seen.items())
        if drawn.get(pair) != sign
    ]
    unused = [
        {"bond": _bond_label(pair), "change": "forms" if sign > 0 else "breaks"}
        for pair, sign in sorted(drawn.items())
        if pair not in seen and pair not in _signs(observed, threshold=0.01)
    ]
    return {
        "passed": not unexplained and not unused,
        "unexplained_bond_changes": unexplained,
        "arrows_without_bond_change": unused,
        "observed_bond_deltas": observed,
        "implied_bond_deltas": implied,
    }


def _new_species(current_state: Sequence[str], resulting_state: Sequence[str]) -> Optional[str]:
    """The largest species in ``resulting_state`` that was not in ``current_state``."""
    before = Counter(filter(None, (_canonical_or_none(s) for s in current_state)))
    best: Optional[Tuple[int, str]] = None
    for raw in resulting_state:
        canonical = _canonical_or_none(raw)
        if canonical is None:
            continue
        if before[canonical] > 0:
            before[canonical] -= 1
            continue
        mol = Chem.MolFromSmiles(canonical)
        size = mol.GetNumHeavyAtoms() if mol is not None else 0
        if best is None or size > best[0]:
            best = (size, raw)
    return best[1] if best else None


def check_step(
    *,
    step_index: int,
    current_state: Sequence[str],
    candidate: Mapping[str, Any],
    target_products: Sequence[str] = (),
    starting_materials: Sequence[str] = (),
    previous_intermediates: Sequence[str] = (),
    reagent_pool: Optional[Mapping[str, str]] = None,
    allowed_extra_species: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Check one proposed elementary step the way the harness does.

    ``candidate`` holds ``reaction_smirks`` (atom-mapped, with a
    ``|mech:v1;...|`` block) and/or ``electron_pushes``, plus
    ``resulting_state`` and optionally ``intermediate_smiles`` and ``note``.
    Either arrow form is enough: the missing one is derived from the other.
    When both are given they must describe the same moves, for two-electron
    steps as well as radical ones.

    ``step_index`` is 1-based, as in the harness. Returns ``passed``, the
    validation (``checks``), the deterministic step output, whether the
    resulting state contains the target products, the retry feedback the
    harness would give its own model, and a signature of the failure for
    spotting repeats. Never raises on a bad candidate.
    """
    smirks = str(candidate.get("reaction_smirks") or "").strip()
    if len(smirks) > MAX_CANDIDATE_SMIRKS_CHARS:
        return _failed("candidate_format", f"reaction_smirks is longer than {MAX_CANDIDATE_SMIRKS_CHARS} characters")
    raw_pushes = candidate.get("electron_pushes")
    resulting_state = [str(s) for s in (candidate.get("resulting_state") or []) if str(s or "").strip()]
    if not smirks:
        return _failed(
            "dbe_metadata",
            "reaction_smirks is required: an atom-mapped reaction with a |mech:v1;...| block or electron_pushes",
        )
    if not resulting_state:
        return _failed("state_progress", "resulting_state is required: every species present after the step")

    repeats = duplicate_atom_maps(smirks)
    if repeats:
        return _failed(
            "duplicate_atom_map",
            "An atom-map number repeats on one side of reaction_smirks; every atom needs its own number",
            repeats=repeats,
        )

    try:
        _, metadata_moves, metadata = extract_mechanism_moves(smirks)
    except MechanismMoveFormatError as exc:
        return _failed("dbe_metadata", f"Cannot read the |mech:v1| block: {exc}")
    try:
        pushed_moves = normalize_electron_pushes(raw_pushes) if raw_pushes else []
    except (MechanismMoveFormatError, ValueError, TypeError) as exc:
        return _failed("dbe_metadata", f"Cannot read electron_pushes: {exc}")

    if not metadata_moves and not pushed_moves:
        return _failed(
            "dbe_metadata",
            "No arrows: add a |mech:v1;...| block to reaction_smirks or give electron_pushes",
        )
    if metadata_moves and pushed_moves and not moves_agree(metadata_moves, pushed_moves):
        return _failed(
            "dbe_metadata",
            "The |mech:v1| block and electron_pushes describe different arrows; give one, or make them match",
        )
    pushes = [m.as_dict() for m in (pushed_moves or metadata_moves)]

    # The states are compared as plain SMILES (targets and history are
    # unmapped); atom identity travels in reaction_smirks and advance_state.
    plain_current = unmapped(current_state)
    plain_resulting = unmapped(resulting_state)
    predicted_raw = str(candidate.get("intermediate_smiles") or "").strip() or _new_species(current_state, resulting_state)
    predicted = (_canonical_or_none(predicted_raw) or predicted_raw) if predicted_raw else None
    try:
        output = json.loads(
            predict_mechanistic_step(
                step_index=int(step_index),
                current_state=plain_current,
                target_products=unmapped(target_products),
                electron_pushes=pushes,
                reaction_smirks=smirks,
                predicted_intermediate=predicted,
                resulting_state=plain_resulting,
                previous_intermediates=unmapped(previous_intermediates),
                note=str(candidate.get("note") or "") or None,
                starting_materials=unmapped(starting_materials),
                allowed_extra_species=unmapped(allowed_extra_species or []),
            )
        )
    except (ValueError, TypeError) as exc:
        return _failed("dbe_metadata", str(exc))

    result = validate_mechanism_step_output(
        output,
        dbe_policy=_CONFIG.dbe_policy,
        run_config=_CONFIG,
        reagent_pool={(_canonical_or_none(k) or k): v for k, v in dict(reagent_pool or {}).items()},
    )
    validation = result.as_dict()
    agreement = arrow_bond_agreement(smirks, pushed_moves or metadata_moves)
    if not agreement.get("skipped"):
        messages = [
            f"bond {item['bond']} {item['change']} but no arrow moves its electrons"
            for item in agreement["unexplained_bond_changes"]
        ] + [
            f"an arrow makes bond {item['bond']} {'form' if item['change'] == 'forms' else 'break'}, but the SMIRKS does not show it"
            for item in agreement["arrows_without_bond_change"]
        ]
        details: Dict[str, Any] = {k: v for k, v in agreement.items() if k != "passed"}
        if messages:
            details["error"] = "; ".join(messages)
            details["fix_suggestions"] = [
                "Draw one arrow for every bond that forms or breaks, and nothing else."
            ]
        validation["checks"].append({"name": "arrow_bond_agreement", "passed": bool(agreement["passed"]), "details": details})
        validation["passed"] = bool(validation["passed"]) and bool(agreement["passed"])
    if output.get("status") == "rejected":
        validation["checks"].append(
            {"name": "state_progress", "passed": False, "details": {"error": str(output.get("reason") or "rejected")}}
        )
        validation["passed"] = False
    passed = bool(validation["passed"])
    return {
        "api_version": PUBLIC_API_VERSION,
        "passed": passed,
        "validation": validation,
        "step_output": output,
        "contains_target_product": bool(output.get("contains_target_product")),
        "one_electron": any(push_is_one_electron(p) for p in pushes),
        "feedback": retry_feedback_for_validation(validation),
        "signature": "" if passed else validation_signature(validation),
    }


def step_feedback(validation_payload: Mapping[str, Any]) -> Dict[str, Any]:
    """The harness's retry feedback for a validation (``checks`` list)."""
    return retry_feedback_for_validation(dict(validation_payload))


def advance_state(
    snapshot: Optional[Dict[str, Any]],
    *,
    previous_state: Sequence[str],
    stated_resulting_state: Sequence[str],
    reaction_smirks: Optional[str],
    electron_pushes: Any = None,
    history: Optional[Dict[int, Dict[str, Any]]] = None,
    step_index: Optional[int] = None,
    seed_species: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run an accepted step on the mapped state; see ``advance_mapped_loop_state``.

    Returns ``(next_snapshot, record)``. The record notes whether the SMIRKS,
    run on the mapped atoms, gives the stated resulting state; it never blocks.
    """
    return advance_mapped_loop_state(
        snapshot,
        previous_state=previous_state,
        stated_resulting_state=stated_resulting_state,
        reaction_smirks=reaction_smirks,
        electron_pushes=electron_pushes,
        history=history,
        step_index=step_index,
        seed_species=seed_species,
    )


def mapped_species(snapshot: Dict[str, Any]) -> List[str]:
    """The mapped SMILES of a snapshot (one per species)."""
    return list(MappedState.restore(snapshot).species)


def next_map_number(snapshot: Dict[str, Any], species: Iterable[str] = ()) -> int:
    """One more than the highest map number in the snapshot or in ``species``."""
    highest = int(MappedState.restore(snapshot).next_map) - 1
    blocker = rdBase.BlockLogs()
    try:
        for smiles in species:
            params = Chem.SmilesParserParams()
            params.sanitize = False
            mol = Chem.MolFromSmiles(str(smiles or ""), params)
            if mol is None:
                continue
            for atom in mol.GetAtoms():
                highest = max(highest, atom.GetAtomMapNum())
    finally:
        del blocker
    return highest + 1


# --------------------------------------------------------------------------
# What the proposer must be told
# --------------------------------------------------------------------------

_ARROW_RULES = """\
One call = one elementary step. Give reaction_smirks as atom-mapped reactants>>products using the map numbers you were given, with every mapped atom on both sides, then a CXSMILES arrow block: `[CH3:1][Br:2].[OH-:3]>>[CH3:1][OH:3].[Br-:2] |mech:v1;lp:3>1;sigma:1-2>2|`.
Arrow tokens (numbers are atom maps):
- lp:a>b: lone pair on a attacks b (two electrons).
- pi:a-b>c / sigma:a-b>c: electrons of the a-b bond move to c; the second bond atom (b) is the end the electrons leave from.
- One-electron (fishhook) arrows add :e1, e.g. homolysis `[Cl:1][Cl:2]>>[Cl:1].[Cl:2] |mech:v1;sigma:1-2>2:e1;sigma:2-1>1:e1|`.
- rad:a>b: a radical on a forms a bond to b with one electron; recombination needs rad:1>2;rad:2>1.
- et:a>b: single-electron transfer between atoms without forming a bond.
Instead of the block you may give electron_pushes objects: {"kind":"lone_pair","source_atom":"3","target_atom":"1","electrons":2} or {"kind":"sigma_bond","source_bond":["1","2"],"through_atom":"2","target_atom":"2","electrons":2}. through_atom is required for pi_bond and sigma_bond and must equal source_bond[1]. If you give both forms they must describe the same arrows.
resulting_state lists every species after the step, including byproducts, counterions and spectators, so atoms and net charge balance.
Proton transfers are their own steps; prefer an intermolecular shuttle (a species present, or the acid or base of the conditions) over a 1,2- or 1,3-shift.
A carbonyl oxygen, not the OH/OR/NR2 heteroatom, is the nucleophile of an acid, ester or amide.
To move a hydrogen atom or hydride, write it as an explicit mapped [H:n] using the next free map number you were given.
Use valid RDKit SMILES only: water is O, never [H2O]; no formulas or words inside brackets."""


def arrow_contract() -> Dict[str, Any]:
    """The notation a proposer must use, distilled from the harness prompt
    (``skills/mechanistic/propose_mechanism_step/SKILL.md``)."""
    return {
        "api_version": PUBLIC_API_VERSION,
        "format": "mech:v1",
        "rules": _ARROW_RULES,
        "examples": [
            {
                "label": "SN2 (polar, two-electron arrows)",
                "reaction_smirks": "[CH3:1][Br:2].[OH-:3]>>[CH3:1][OH:3].[Br-:2] |mech:v1;lp:3>1;sigma:1-2>2|",
                "resulting_state": ["[CH3:1][OH:3]", "[Br-:2]"],
            },
            {
                "label": "Cl2 homolysis (radical, fishhook arrows)",
                "reaction_smirks": "[Cl:1][Cl:2]>>[Cl:1].[Cl:2] |mech:v1;sigma:1-2>2:e1;sigma:2-1>1:e1|",
                "resulting_state": ["[Cl:1]", "[Cl:2]"],
            },
        ],
    }


__all__ = [
    "MAX_CANDIDATE_SMIRKS_CHARS",
    "PUBLIC_API_VERSION",
    "PublicApiError",
    "advance_state",
    "arrow_bond_agreement",
    "arrow_contract",
    "check_step",
    "duplicate_atom_maps",
    "map_starting_state",
    "mapped_species",
    "next_map_number",
    "step_feedback",
    "unmapped",
]
