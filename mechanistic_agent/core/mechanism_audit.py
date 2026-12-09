"""Whole-mechanism audit run once the target product is reached.

Per-step atom balance cannot see what the whole path makes obvious: a second
equivalent of acetic acid that is protonated in one step and regenerated two
steps later is a catalyst, not conjured atoms, and H3O+ + AcO- is the same
matter as H2O + AcOH. With ``balance_mode = "deferred"`` the loop accepts a step
whose only failed check is atom balance and flags it; this module resolves the
flags from the net equation of the chosen path and reports efficiency findings.

Pure and deterministic (RDKit only, no LLM, no store access):

``audit_mechanism(starting, targets, steps)`` where ``steps`` is the chosen path
in order, each ``{"step_index", "current_state", "resulting_state",
"rescue_additions": {"add_reactants", "add_products"}, "balance_flag"}``.

Grades: ``exact`` (net equation balances with nothing added or flagged),
``reconciled`` (balances once catalysts / conjugate pairs / recorded reagent
additions / excess pool equivalents are accounted for — every flag resolved),
``approximate`` (atoms still appear or vanish), ``invalid_species`` (a SMILES
does not parse).

Excess equivalents: a reagent used in excess (TFA as the solvent of a Boc
deprotection) is often drawn as a second molecule the harness pool holds only
one of. ``excess_reagent_equivalents`` recognises a residual that is exactly n
whole equivalents of one pool species, carried intact on the excess side.
The net audit counts only a surplus as excess; a small spare (at most one heavy
atom: a K+ counter-ion, a halide, a water) that a validated step dropped is
resolved as ``dropped_species``, like a small species a flagged step stopped carrying.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # pragma: no cover - optional runtime dependency
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
except Exception:  # pragma: no cover
    Chem = None  # type: ignore[assignment]
    rdMolStandardize = None  # type: ignore[assignment]

AUDIT_SCHEMA = "mechanism_audit.v1"
RESOLVED = frozenset(
    {"resolved_catalyst", "resolved_conjugate_pair", "resolved_dropped_species", "resolved_by_path"}
)


class _InvalidSpecies(ValueError):
    pass


def _tokens(species: Iterable[str]) -> List[str]:
    out: List[str] = []
    for item in species or []:
        for token in str(item or "").split("."):
            token = token.strip()
            if token:
                out.append(token)
    return out


def _mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise _InvalidSpecies(smiles)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return mol


def canonical(smiles: str) -> str:
    return Chem.MolToSmiles(_mol(smiles))


def neutral_parent(smiles: str) -> str:
    """Canonical SMILES after removing charge by adding/removing protons."""
    return Chem.MolToSmiles(rdMolStandardize.Uncharger().uncharge(_mol(smiles)))


def composition(smiles: str) -> Counter:
    """Element counts including hydrogens, plus net charge under key ``+``."""
    mol = Chem.AddHs(_mol(smiles))
    counts: Counter = Counter(atom.GetSymbol() for atom in mol.GetAtoms())
    counts["+"] = sum(atom.GetFormalCharge() for atom in mol.GetAtoms())
    return counts


def _composition_of(species: Counter) -> Counter:
    total: Counter = Counter()
    for smiles, n in species.items():
        for key, value in composition(smiles).items():
            total[key] += value * n
    return total


def _delta(left: Counter, right: Counter) -> Dict[str, int]:
    keys = set(left) | set(right)
    return {k: int(right.get(k, 0) - left.get(k, 0)) for k in sorted(keys) if right.get(k, 0) != left.get(k, 0)}


def _species(values: Iterable[str]) -> Counter:
    return Counter(canonical(token) for token in _tokens(values))


def _is_proton_only(delta: Mapping[str, int]) -> bool:
    return bool(delta) and set(delta) <= {"H", "+"} and delta.get("H", 0) == delta.get("+", 0)


def _heavy_atoms(smiles: str) -> int:
    return _mol(smiles).GetNumHeavyAtoms()


def _dropped_carrier_candidates(steps: Sequence[Mapping[str, Any]]) -> List[Tuple[str, int]]:
    """(species, copies) for small species (<= 1 heavy atom) that a flagged step stopped carrying."""
    out: List[Tuple[str, int]] = []
    for step in steps:
        if not step.get("balance_flag"):
            continue
        for species in sorted(_species(step.get("current_state") or [])):
            if _heavy_atoms(species) <= 1:
                for copies in (1, 2, 3):
                    if (species, copies) not in out:
                        out.append((species, copies))
        # A carrier can also be lost as a leaving group that never appears (e.g. H2O).
        for species in ("O",):
            for copies in (1, 2):
                if (species, copies) not in out:
                    out.append((species, copies))
    return out


def _dropped_spare_equivalents(steps: Sequence[Mapping[str, Any]], pool: Any) -> Dict[str, List[int]]:
    """Small species (<= 1 heavy atom: a K+ / Na+ counter-ion, a halide, a water) that validated
    steps let go as spare equivalents, species -> one step index per dropped copy.

    The step validator passes a step whose only imbalance is whole equivalents of a pool species
    dropped while one copy stays (``excess_reagent_equivalents`` with a negative count), so the
    net equation is then short those copies. The step's recorded ``excess_reagent_reconciled``
    is used when present; otherwise (quality_v1 audits bare states) it is recomputed."""
    dropped: Dict[str, List[int]] = {}
    for step in steps:
        record = step.get("excess_reagent_reconciled")
        if not (isinstance(record, Mapping) and record.get("species")):
            if step.get("balance_flag"):
                continue
            record = excess_reagent_equivalents(
                step.get("current_state") or [], step.get("resulting_state") or [], pool
            )
        if not record or int(record.get("count") or 0) >= 0:
            continue
        try:
            species = canonical(str(record["species"]))
            small = _heavy_atoms(species) <= 1
        except _InvalidSpecies:
            continue
        if small:
            dropped.setdefault(species, []).extend([int(step.get("step_index") or 0)] * -int(record["count"]))
    return dropped


def _drawn_spare_equivalents(steps: Sequence[Mapping[str, Any]], pool: Any) -> Dict[str, List[int]]:
    """Pool species that steps drew in as spare equivalents, species -> one step index per copy.

    The step validator passes a step whose only imbalance is whole extra equivalents of a pool
    species carried intact (``excess_reagent_equivalents`` with a positive count): a second
    Grignard beside the one that deprotonates N-H. When a later step consumes that equivalent,
    the net equation holds atoms the starting side never listed. The recorded
    ``excess_reagent_reconciled`` is used when present; otherwise (quality_v1 audits bare states)
    it is recomputed, as for dropped spares."""
    drawn: Dict[str, List[int]] = {}
    for step in steps:
        record = step.get("excess_reagent_reconciled")
        if not (isinstance(record, Mapping) and record.get("species")):
            if step.get("balance_flag"):
                continue
            record = excess_reagent_equivalents(
                step.get("current_state") or [], step.get("resulting_state") or [], pool
            )
        if not record or int(record.get("count") or 0) <= 0:
            continue
        try:
            species = canonical(str(record["species"]))
        except _InvalidSpecies:
            continue
        drawn.setdefault(species, []).extend([int(step.get("step_index") or 0)] * int(record["count"]))
    return drawn


def _has_proton_donor_or_acceptor(pool: Counter) -> bool:
    """True when some species can give or take a proton (O/N with H, a lone pair, or a charge)."""
    for smiles in pool:
        mol = _mol(smiles)
        for atom in mol.GetAtoms():
            if atom.GetFormalCharge() != 0:
                return True
            if atom.GetSymbol() in {"O", "N", "S"} and (atom.GetTotalNumHs() > 0 or atom.GetFormalCharge() == 0):
                return True
    return False


def _divides(delta: Mapping[str, int], formula: Mapping[str, int]) -> bool:
    """True when ``delta`` is a nonzero integer multiple of ``formula`` (ignoring charge)."""
    d = {k: v for k, v in delta.items() if k != "+" and v}
    f = {k: v for k, v in formula.items() if k != "+" and v}
    if not d or not f or set(d) != set(f):
        return False
    ratios = {d[k] / f[k] for k in f}
    if len(ratios) != 1:
        return False
    ratio = ratios.pop()
    return ratio != 0 and float(ratio).is_integer()


def _multiple_of(delta: Mapping[str, int], formula: Mapping[str, int]) -> int:
    """n when the heavy atoms of ``delta`` are n (nonzero) whole copies of ``formula``'s, else 0."""
    d = {k: v for k, v in delta.items() if k not in {"H", "+"} and v}
    f = {k: v for k, v in formula.items() if k not in {"H", "+"} and v}
    if not d or not f or set(d) != set(f):
        return 0
    first = next(iter(f))
    if d[first] % f[first]:
        return 0
    n = d[first] // f[first]
    return n if n and all(d[k] == n * f[k] for k in f) else 0


def _pool_items(pool: Any) -> List[Tuple[str, str]]:
    """``pool`` as (canonical SMILES, source) pairs; a mapping keeps its sources."""
    items = pool.items() if isinstance(pool, Mapping) else ((s, "pool") for s in pool or [])
    out: Dict[str, str] = {}
    for smiles, source in items:
        for token in _tokens([smiles]):
            try:
                out.setdefault(canonical(token), str(source))
            except _InvalidSpecies:
                continue
    return sorted(out.items())


def excess_reagent_equivalents(
    current_state: Sequence[str] | Counter,
    resulting_state: Sequence[str] | Counter,
    pool: Any,
) -> Optional[Dict[str, Any]]:
    """``{"species", "count", "source", "proton_residual"}`` when ``resulting - current``
    is exactly ``count`` (signed, nonzero) whole equivalents of one pool species, else None.

    Hydrogen and charge beyond those equivalents must be zero or exactly n protons
    (the extra equivalent drawn as its conjugate acid/base). The species — or a
    conjugate of it — must be carried intact on the excess side at least ``|count|``
    times, so atoms conjured into another molecule never qualify, and a step that
    drops equivalents must leave at least one behind (deleting the only chloride is
    not dropping an excess one).
    """
    if Chem is None:  # pragma: no cover
        return None
    try:
        current = current_state if isinstance(current_state, Counter) else _species(current_state)
        resulting = resulting_state if isinstance(resulting_state, Counter) else _species(resulting_state)
        delta = _delta(_composition_of(current), _composition_of(resulting))
        if not {k for k in delta if k not in {"H", "+"}}:
            return None
        for species, source in _pool_items(pool):
            formula = composition(species)
            n = _multiple_of(delta, formula)
            if not n:
                continue
            parent = neutral_parent(species)
            carried = {
                side: sum(count for smiles, count in states.items() if neutral_parent(smiles) == parent)
                for side, states in (("current", current), ("resulting", resulting))
            }
            # The excess side holds the extra equivalents intact; a dropped equivalent
            # was excess only if one is still left after the step.
            if carried["resulting" if n > 0 else "current"] < abs(n) or (n < 0 and carried["resulting"] < 1):
                continue
            remainder = {k: delta.get(k, 0) - n * formula.get(k, 0) for k in set(delta) | set(formula)}
            remainder = {k: v for k, v in sorted(remainder.items()) if v}
            if remainder and not _is_proton_only(remainder):
                continue
            return {"species": species, "count": n, "source": source, "proton_residual": remainder}
    except _InvalidSpecies:
        return None
    return None


def spare_equivalents_residual(
    current_state: Sequence[str] | Counter,
    resulting_state: Sequence[str] | Counter,
    pool: Any,
) -> Optional[Dict[str, Any]]:
    """``{"dropped": {smiles: n}, "added": {...}, "proton_residual": {...}}`` when the step's
    imbalance is nothing but spare whole equivalents of pool species, else None.

    A FlowER state often lists several copies of a reagent or spectator (three BH3, two NaOH, two
    THF); a step that carries one copy forward and leaves the spares out is bookkeeping, not
    chemistry. Each species counted here must stay present at least once on both sides, and what
    is left over must be zero or exactly n protons. Heavy atoms that appear or vanish any other way
    are never reconciled."""
    if Chem is None:  # pragma: no cover
        return None
    try:
        current = current_state if isinstance(current_state, Counter) else _species(current_state)
        resulting = resulting_state if isinstance(resulting_state, Counter) else _species(resulting_state)
        pool_parents = {neutral_parent(smiles) for smiles, _src in _pool_items(pool)}
        # How many copies of each pool species could be spare: missing from (or extra in) the
        # resulting state while the species is still present there (or already was before).
        drop_max = {s: n for s, n in (current - resulting).items()
                    if neutral_parent(s) in pool_parents and resulting.get(s, 0) >= 1}
        add_max = {s: n for s, n in (resulting - current).items()
                   if neutral_parent(s) in pool_parents and current.get(s, 0) >= 1}
        options = [(s, "drop", n) for s, n in drop_max.items()] + [(s, "add", n) for s, n in add_max.items()]
        if not options or len(options) > 8:
            return None
        from itertools import product as _product

        best: Optional[Dict[str, Any]] = None
        for counts in _product(*[range(n + 1) for _s, _kind, n in options]):
            if not any(counts):
                continue
            dropped = Counter({s: k for (s, kind, _n), k in zip(options, counts) if kind == "drop" and k})
            added = Counter({s: k for (s, kind, _n), k in zip(options, counts) if kind == "add" and k})
            remainder = _delta(_composition_of(current - dropped), _composition_of(resulting - added))
            if remainder and not _is_proton_only(remainder):
                continue
            found = {"dropped": dict(dropped), "added": dict(added), "proton_residual": remainder}
            # Prefer an exact fix, then the fewest spare copies.
            key = (bool(remainder), sum(counts))
            if best is None or key < best["_key"]:
                best = {**found, "_key": key}
        if best is None:
            return None
        best.pop("_key")
        return best
    except _InvalidSpecies:
        return None


UBIQUITOUS_ADDITIONS = frozenset({"O", "[OH3+]", "[OH-]", "[H+]"})
ADDITION_SOURCES = ("pool", "ubiquitous", "invented")


def unapplied_products(step: Mapping[str, Any]) -> List[str]:
    """A step's rescue ``add_products`` that its ``resulting_state`` does not already hold.

    The coordinator merges ``add_products`` into the resulting state before it
    validates and accepts the step, so counting them again on the right side of
    the equation counts them twice. Hand-built or older records that kept them
    apart still get them added."""
    additions = step.get("rescue_additions") if isinstance(step.get("rescue_additions"), Mapping) else {}
    added = _species(additions.get("add_products") or [])
    missing = added - _species(step.get("resulting_state") or [])
    return sorted(missing.elements())


def _alkoxy_group_present(alcohol: str, state: Iterable[str]) -> bool:
    """True when ``alcohol`` (R-OH) matches an R-O- group already in the state: the
    alcohol of an ester or ether that is present, or its alkoxide."""
    mol = _mol(alcohol)
    if mol is None:
        return False
    hydroxyls = [a for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() == 1
                 and a.GetDegree() == 1 and a.GetNeighbors()[0].GetSymbol() == "C"
                 and not a.GetNeighbors()[0].GetIsAromatic()
                 and all(b.GetBondTypeAsDouble() == 1.0 for b in a.GetNeighbors()[0].GetBonds())]
    if len(hydroxyls) != 1:
        return False
    # The same skeleton with the hydroxyl hydrogen replaced by any heavy atom.
    query = Chem.RWMol(mol)
    attach = query.AddAtom(Chem.Atom(0))
    query.AddBond(hydroxyls[0].GetIdx(), attach, Chem.BondType.SINGLE)
    pattern = Chem.MolFromSmarts(Chem.MolToSmiles(query).replace("*", "[!#1]"))
    if pattern is None:
        return False
    for token in _tokens(state):
        other = _mol(token)
        if other is not None and other.HasSubstructMatch(pattern):
            return True
    return False


def classify_addition(species: str, pool: Iterable[str], state: Iterable[str]) -> str:
    """Where a species a rescue added to a step comes from.

    ``pool``: a starting material or conditions reagent, or a conjugate acid/base
    of one or of a species in the state (a further equivalent).
    ``ubiquitous``: water, hydronium, hydroxide, a bare proton, or the alcohol of an
    alkoxy group already in the state.
    ``invented``: anything else. It is reported, never refused here."""
    try:
        key = canonical(species)
        parent = neutral_parent(species)
    except _InvalidSpecies:
        return "invented"
    if key in UBIQUITOUS_ADDITIONS:
        return "ubiquitous"
    known: set = set()
    for token in list(_tokens(pool)) + list(_tokens(state)):
        try:
            known.add(canonical(token))
            known.add(neutral_parent(token))
        except _InvalidSpecies:
            continue
    if key in known or parent in known:
        return "pool"
    if _alkoxy_group_present(species, state):
        return "ubiquitous"
    return "invented"


def audit_mechanism(
    *,
    starting: Sequence[str],
    targets: Sequence[str],
    steps: Sequence[Mapping[str, Any]],
    final_state: Optional[Sequence[str]] = None,
    reagent_pool: Any = None,
    declared_catalysts: Sequence[str] = (),
    path_complete: bool = True,
) -> Dict[str, Any]:
    """``final_state`` defaults to the last step's resulting state (or ``starting``).
    ``reagent_pool`` (SMILES -> source) defaults to the starting materials.

    ``path_complete=False`` marks the audit of a run that stopped before its
    mechanism finished: the steps it did accept are still audited, but the
    grade is at most ``approximate`` and ``targets_reached`` is false, so a
    failed run can never read as an exact, finished mechanism."""
    if Chem is None:  # pragma: no cover
        return {"schema": AUDIT_SCHEMA, "grade": "unavailable", "error": "RDKit not available"}
    if reagent_pool is None:
        reagent_pool = {smiles: "starting_material" for smiles in starting}
    try:
        return _audit(
            starting, targets, steps, final_state, reagent_pool, declared_catalysts,
            path_complete=path_complete,
        )
    except _InvalidSpecies as exc:
        return {"schema": AUDIT_SCHEMA, "grade": "invalid_species", "invalid_species": [str(exc)], "balanced": False}


def _audit(
    starting: Sequence[str],
    targets: Sequence[str],
    steps: Sequence[Mapping[str, Any]],
    final_state_override: Optional[Sequence[str]],
    reagent_pool: Any,
    declared_catalysts: Sequence[str] = (),
    *,
    path_complete: bool = True,
) -> Dict[str, Any]:
    ordered = sorted(steps, key=lambda s: int(s.get("step_index") or 0))
    if final_state_override is not None:
        final_state = list(final_state_override)
    else:
        final_state = list((ordered[-1].get("resulting_state") if ordered else starting) or [])

    added_left: Counter = Counter()
    added_right: Counter = Counter()
    for step in ordered:
        additions = step.get("rescue_additions") if isinstance(step.get("rescue_additions"), Mapping) else {}
        added_left += _species(additions.get("add_reactants") or [])
        added_right += _species(unapplied_products(step))

    left = _species(starting) + added_left
    right = _species(final_state) + added_right

    # Anything on both sides of the net equation is a catalyst (if it was added
    # mid-path) or a spectator (if it was there from the start).
    common = left & right
    residual_left = left - common
    residual_right = right - common
    catalysts = sorted(s for s in common if added_left.get(s))
    spectators = sorted(s for s in common if not added_left.get(s))

    left_comp = _composition_of(residual_left)
    right_comp = _composition_of(residual_right)
    net_delta = _delta(left_comp, right_comp)
    balanced = not net_delta
    # A residual of exactly n protons (H and charge move together) is proton
    # bookkeeping: an acid/base catalyst in the pool (e.g. AcOH -> AcO- + H+)
    # whose conjugate was not carried in the state. Reconcile it, but report it.
    proton_reconciled = False
    if not balanced and _is_proton_only(net_delta) and _has_proton_donor_or_acceptor(left):
        balanced = True
        proton_reconciled = True
    # A residual of exactly n whole equivalents of a pool species (TFA used as the
    # solvent, carried as a second molecule) is excess reagent, not conjured atoms.
    # Only a surplus counts: a listed reagent that vanishes is a deficit.
    excess_reagent: Optional[Dict[str, Any]] = None
    if not balanced:
        excess_reagent = excess_reagent_equivalents(residual_left, residual_right, reagent_pool)
        if excess_reagent is not None and excess_reagent["count"] < 0:
            excess_reagent = None
        balanced = excess_reagent is not None
    # A step that simply stopped carrying a small species (a water, a hydroxide, a
    # halide, an alkali-metal counter-ion: at most one heavy atom) leaves exactly that
    # species missing from the net equation, possibly plus proton bookkeeping: either a
    # flagged step, or a validated step that dropped a spare equivalent of it.
    dropped_species: List[Dict[str, Any]] = []
    if not balanced:
        spares = _dropped_spare_equivalents(ordered, reagent_pool)
        candidates = [(s, len(steps_)) for s, steps_ in sorted(spares.items())]
        candidates += [c for c in _dropped_carrier_candidates(ordered) if c not in candidates]
        for species, copies in candidates:
            remainder = dict(net_delta)
            for key, value in composition(species).items():
                remainder[key] = remainder.get(key, 0) + value * copies
            remainder = {k: v for k, v in remainder.items() if v}
            if not remainder or (_is_proton_only(remainder) and _has_proton_donor_or_acceptor(left)):
                balanced = True
                proton_reconciled = bool(remainder)
                item: Dict[str, Any] = {"species": species, "count": copies}
                if len(spares.get(species, [])) == copies:
                    item["steps"] = sorted(set(spares[species]))
                dropped_species.append(item)
                break

    # Spare equivalents that validated steps drew in and later steps consumed: the
    # reagent was used in excess, so those copies belong on the starting side. Tried
    # last, and all or nothing: the copies must close the net equation exactly, or
    # leave only proton bookkeeping.
    excess_consumed: List[Dict[str, Any]] = []
    if not balanced:
        drawn = _drawn_spare_equivalents(ordered, reagent_pool)
        if drawn:
            remainder = dict(net_delta)
            for species, steps_ in drawn.items():
                for key, value in composition(species).items():
                    remainder[key] = remainder.get(key, 0) - value * len(steps_)
            remainder = {k: v for k, v in remainder.items() if v}
            if not remainder or (_is_proton_only(remainder) and _has_proton_donor_or_acceptor(left)):
                balanced = True
                proton_reconciled = proton_reconciled or bool(remainder)
                excess_consumed = [
                    {"species": species, "count": len(steps_), "steps": sorted(set(steps_))}
                    for species, steps_ in sorted(drawn.items())
                ]

    # Conjugate acid/base pairs left in the residual (e.g. AcO- vs AcOH, H3O+ vs H2O).
    conjugate_pairs: List[Dict[str, str]] = []
    parents_left = {s: neutral_parent(s) for s in residual_left}
    for s_right in residual_right:
        parent = neutral_parent(s_right)
        for s_left, p_left in parents_left.items():
            if p_left == parent and s_left != s_right:
                conjugate_pairs.append({"left": s_left, "right": s_right, "neutral_parent": parent})

    target_parents = {neutral_parent(t) for t in _tokens(targets)}
    final_canonical = {canonical(t) for t in _tokens(final_state)}
    final_parents = {neutral_parent(t) for t in final_canonical}
    targets_exact = {canonical(t) for t in _tokens(targets)} <= final_canonical
    targets_as_conjugate = (not targets_exact) and target_parents <= final_parents

    reagents_added = sorted(s for s in added_left if s not in common)
    catalyst_formulas = [composition(s) for s in catalysts]

    flags: List[Dict[str, Any]] = []
    for step in ordered:
        flag = step.get("balance_flag")
        if not flag:
            continue
        current = _species(step.get("current_state") or [])
        additions = step.get("rescue_additions") if isinstance(step.get("rescue_additions"), Mapping) else {}
        current += _species(additions.get("add_reactants") or [])
        resulting = _species(step.get("resulting_state") or []) + _species(unapplied_products(step))
        step_delta = _delta(_composition_of(current), _composition_of(resulting))
        if not balanced:
            resolution = "unresolved"
        elif dropped_species and _divides(step_delta, composition(dropped_species[0]["species"])):
            resolution = "resolved_dropped_species"
        elif _is_proton_only(step_delta):
            resolution = "resolved_conjugate_pair"
        elif any(_divides(step_delta, formula) for formula in catalyst_formulas):
            resolution = "resolved_catalyst"
        else:
            resolution = "resolved_by_path"
        flags.append({"step_index": int(step.get("step_index") or 0), "step_delta": step_delta, "resolution": resolution})

    excess_steps = [
        {"step_index": int(step.get("step_index") or 0), **{k: rec.get(k) for k in ("species", "count", "source")}}
        for step in ordered
        for rec in [step.get("excess_reagent_reconciled")]
        if isinstance(rec, Mapping) and rec.get("species")
    ]

    findings = _efficiency_findings(ordered, added_left, final_state)
    for item in dropped_species:
        findings.append({"type": "dropped_species", **item})
    if proton_reconciled:
        findings.append({"type": "unaccounted_proton", "net_delta": dict(net_delta)})
    if excess_reagent:
        findings.append({"type": "excess_reagent", "species": excess_reagent["species"],
                         "count": excess_reagent["count"], "net_delta": dict(net_delta)})
    for item in excess_consumed:
        findings.append({"type": "excess_reagent", "consumed": True, **item})

    # A declared transition-metal catalyst must come back by the end of the path
    # (core/catalysis.py); one that does not leaves the grade approximate.
    regeneration = _catalyst_regeneration(starting, ordered, final_state, declared_catalysts)
    if regeneration.get("unregenerated"):
        findings.append({"type": "unregenerated_catalyst", "species": list(regeneration["unregenerated"])})

    if not balanced or regeneration.get("unregenerated"):
        grade = "approximate"
    elif (flags or added_left or added_right or proton_reconciled or excess_reagent or excess_steps
          or excess_consumed or dropped_species):
        grade = "reconciled"
    else:
        grade = "exact"
    if not path_complete:
        grade = "approximate"
        findings.append({"type": "path_incomplete"})

    # Every species a rescue added, where it came from and how the path settled it.
    # Reporting only: an invented reagent that the path consumes is listed in the net
    # equation and named in a finding, and the grade rules above are unchanged.
    pool_species = [smiles for smiles, _source in _pool_items(reagent_pool)] + list(_tokens(starting))
    ledger: List[Dict[str, Any]] = []
    for step in ordered:
        additions = step.get("rescue_additions") if isinstance(step.get("rescue_additions"), Mapping) else {}
        # Classified against the state before the step: the resulting state holds the
        # addition's own products (the bisulfate of an added sulfuric acid).
        state_then = list(step.get("current_state") or [])
        carried_through = _species(step.get("resulting_state") or [])
        for side, values in (("reactant", additions.get("add_reactants") or []),
                             ("product", additions.get("add_products") or [])):
            for species in sorted(_species(values).elements()):
                if side == "product":
                    closed = "released" if species in final_canonical else "consumed"
                elif species in common:
                    # Still there after its own step: the step never used it.
                    closed = "unused" if carried_through.get(species) else "returned"
                else:
                    closed = "consumed"
                ledger.append({
                    "step_index": int(step.get("step_index") or 0),
                    "species": species,
                    "side": side,
                    "source": classify_addition(species, pool_species, state_then),
                    "closed": closed,
                })
    invented = sorted({e["species"] for e in ledger
                       if e["side"] == "reactant" and e["source"] == "invented" and e["closed"] == "consumed"})
    if invented:
        findings.append({"type": "invented_reagent", "species": invented})

    return {
        "schema": AUDIT_SCHEMA,
        "grade": grade,
        "path_complete": bool(path_complete),
        "balanced": balanced,
        "net_left": dict(sorted(residual_left.items())),
        "net_right": dict(sorted(residual_right.items())),
        "net_delta": net_delta,
        "proton_reconciled": proton_reconciled,
        "excess_reagent_reconciled": excess_reagent,
        "excess_reagent_steps": excess_steps,
        "excess_equivalents_consumed": excess_consumed,
        "dropped_species": dropped_species,
        "catalysts": catalysts,
        "spectators": spectators,
        "reagents_added": reagents_added,
        "ledger": ledger,
        "conjugate_pairs": conjugate_pairs,
        "targets_reached": bool(path_complete) and (targets_exact or targets_as_conjugate),
        "targets_as_conjugate": targets_as_conjugate,
        "flags": flags,
        "unresolved_steps": [f["step_index"] for f in flags if f["resolution"] not in RESOLVED],
        "findings": findings,
        "catalyst_regeneration": regeneration,
    }


def _catalyst_regeneration(
    starting: Sequence[str],
    ordered: Sequence[Mapping[str, Any]],
    final_state: Sequence[str],
    declared: Sequence[str] = (),
) -> Dict[str, Any]:
    try:
        from .catalysis import catalyst_regeneration

        states = [list(step.get("resulting_state") or []) for step in ordered[:-1]] + [list(final_state)]
        return catalyst_regeneration(starting, states, declared)
    except Exception as exc:  # noqa: BLE001 - bookkeeping must never break the audit
        return {"applies": False, "error": f"{type(exc).__name__}: {exc}"}


def _efficiency_findings(
    steps: Sequence[Mapping[str, Any]], added_left: Counter, final_state: Sequence[str]
) -> List[Dict[str, Any]]:
    findings: List[Dict[str, Any]] = []
    seen: Dict[Tuple[str, ...], int] = {}
    proton_only: List[int] = []
    appears: Counter = Counter()
    for step in steps:
        index = int(step.get("step_index") or 0)
        current = tuple(sorted(_species(step.get("current_state") or []).elements()))
        resulting = tuple(sorted(_species(step.get("resulting_state") or []).elements()))
        appears.update(set(current) | set(resulting))
        if resulting in seen:
            findings.append({"type": "repeated_state", "step_index": index, "first_seen_step": seen[resulting]})
        seen.setdefault(resulting, index)
        parents_current = Counter(neutral_parent(s) for s in current)
        parents_resulting = Counter(neutral_parent(s) for s in resulting)
        if current != resulting and parents_current == parents_resulting:
            proton_only.append(index)
    for prev, nxt in zip(steps, steps[1:]):
        if Counter(_species(nxt.get("resulting_state") or [])) == Counter(_species(prev.get("current_state") or [])):
            findings.append({"type": "undo_step", "step_index": int(nxt.get("step_index") or 0),
                             "undoes_step": int(prev.get("step_index") or 0)})
    for a, b in zip(proton_only, proton_only[1:]):
        if b == a + 1:
            findings.append({"type": "mergeable_proton_transfers", "step_indices": [a, b]})
    for species in sorted(added_left):
        if not appears.get(species) and species not in {canonical(t) for t in _tokens(final_state)}:
            findings.append({"type": "unused_addition", "species": species})
    return findings


def chosen_path_from_events(events: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The final accepted path: the last acceptance per step index, dropping steps
    abandoned by a later backtrack (an acceptance at step k discards steps > k) or
    by a path restart (``path_restarted`` from step k discards steps > k). A path
    kept over a later one is written to the log again, so it needs no special case."""
    path: Dict[int, Dict[str, Any]] = {}
    for event in sorted(events, key=lambda e: int(e.get("seq") or 0)):
        kind = str(event.get("event_type") or "")
        payload = event.get("payload") if isinstance(event.get("payload"), Mapping) else {}
        if kind == "path_restarted":
            for later in [k for k in path if k > int(payload.get("from_step") or 0)]:
                del path[later]
            continue
        if kind != "mechanism_step_accepted":
            continue
        index = int(payload.get("step_index") or 0)
        for later in [k for k in path if k > index]:
            del path[later]
        path[index] = dict(payload)
    return [path[k] for k in sorted(path)]


def step_for_audit(payload: Mapping[str, Any], *, fallback_additions: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    additions = payload.get("rescue_additions") if isinstance(payload.get("rescue_additions"), Mapping) else None
    return {
        "step_index": int(payload.get("step_index") or 0),
        "current_state": list(payload.get("current_state") or []),
        "resulting_state": list(payload.get("resulting_state") or []),
        "rescue_additions": dict(additions or fallback_additions or {}),
        "balance_flag": payload.get("balance_flag"),
        "excess_reagent_reconciled": payload.get("excess_reagent_reconciled"),
    }
