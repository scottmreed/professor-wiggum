"""Grouped, deterministic CbyD splits with a sealed holdout.

Two kinds of link decide where a case may go.

**Hard links** (``route``, ``target``) group cases: every case of one route
file, and every route to the same target compound (``(−)-Strychnine`` and
``strychnine`` are one target), goes whole to one split, chosen from
``sha256(seed|group anchor)``. Groups larger than ``max_sealed_component``
never go to ``calibration`` or ``test_holdout``.

**Soft links** identify the same or a near-duplicate transformation in another
route:

* ``core`` / ``family`` — the ``reaction_corpus.v1`` keys of
  :mod:`mechanistic_agent.reaction_signatures` over reactants ``>>`` recorded
  products (same reacting species; same heaviest species on each side);
* ``product_skeleton`` / ``substrate_skeleton`` — the InChIKey connectivity
  block of the heaviest product / reactant fragment (stereoisomers; the same
  intermediate in another route);
* ``scaffold`` — the generic Murcko scaffold of the heaviest product fragment,
  when it has at least ``min_scaffold_atoms`` heavy atoms.

Soft links are **not** merged: total-synthesis routes share intermediates, and
merging on them puts most of the corpus (55k of 56k cases) in one component.
Instead a case in a frozen split that shares a soft key with a less protected
split is excluded from every split, holdout first (``PRUNE_ORDER``). Every
exclusion and its reasons go in the manifest, so the pruning is visible.
:func:`leakage_report` recomputes every key and counts collisions; any that
touch a frozen split must be zero.

Split purposes (PRD §6.2):

* ``explore`` — visible, for debugging and QC.
* ``dev`` — the tuning set; the only split ``evolve_harness`` may use.
* ``calibration`` — frozen, evaluated between iterations, never few-shot.
* ``test_holdout`` — sealed: written under ``sealed/``, read-only, and never
  exported as an importable eval set without an explicit, logged official run.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold

from mechanistic_agent.reaction_signatures import CorpusKeyError, corpus_keys

SPLIT_ALGORITHM = "cbyd_grouped_split.v1"
SPLITS = ("explore", "dev", "calibration", "test_holdout")
SEALED_SPLIT = "test_holdout"
TUNABLE_SPLITS = frozenset({"dev"})
DEFAULT_FRACTIONS: Dict[str, float] = {"explore": 0.10, "dev": 0.50, "calibration": 0.15, "test_holdout": 0.25}
DEFAULT_MAX_SEALED_COMPONENT = 200
DEFAULT_MIN_SCAFFOLD_ATOMS = 12
LINK_KINDS = ("route", "target", "core", "family", "product_skeleton", "substrate_skeleton", "scaffold")
HARD_KINDS = ("route", "target")
DEFAULT_SOFT_KINDS = ("core", "family", "product_skeleton", "scaffold")
# Most protected first: a holdout case loses to anything outside the holdout.
PRUNE_ORDER = ("test_holdout", "calibration")

_TARGET_DESCRIPTOR = re.compile(r"^\s*(\([^)]*\)\s*-?\s*)+")


class SplitAccessError(PermissionError):
    """A sealed split was requested outside an explicit official run."""


def normalize_target(name: str) -> str:
    """``(−)-Strychnine`` and ``strychnine`` are the same target."""
    text = _TARGET_DESCRIPTOR.sub("", str(name or "")).lower()
    text = text.replace("−", "-").lstrip("+-–— ")
    return re.sub(r"[^a-z0-9]+", "", text)


def _mol(smiles: str) -> Optional[Chem.Mol]:
    with rdBase.BlockLogs():
        try:
            return Chem.MolFromSmiles(smiles)
        except Exception:
            return None


def _heaviest(smiles_list: Sequence[str]) -> Optional[Chem.Mol]:
    best: Optional[Chem.Mol] = None
    for smi in smiles_list:
        mol = _mol(smi)
        if mol is None:
            continue
        for frag in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False):
            if best is None or frag.GetNumHeavyAtoms() > best.GetNumHeavyAtoms():
                best = frag
    return best


def _skeleton(mol: Optional[Chem.Mol]) -> Optional[str]:
    if mol is None:
        return None
    with rdBase.BlockLogs():
        try:
            key = Chem.MolToInchiKey(mol)
        except Exception:
            return None
    return key.split("-")[0] if key else None


def _scaffold(mol: Optional[Chem.Mol], min_atoms: int) -> Optional[str]:
    if mol is None:
        return None
    with rdBase.BlockLogs():
        try:
            core = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(Chem.Mol(mol)))
            if core.GetNumHeavyAtoms() < min_atoms:
                return None
            return Chem.MolToSmiles(core)
        except Exception:
            return None


def link_keys(case: Mapping[str, Any], *, min_scaffold_atoms: int = DEFAULT_MIN_SCAFFOLD_ATOMS) -> Dict[str, str]:
    """Every grouping key of one case, ``kind -> value`` (missing kinds omitted)."""
    keys: Dict[str, str] = {"route": str(case.get("route_id") or "")}
    target = normalize_target(str(case.get("target_name") or ""))
    if target:
        keys["target"] = target
    reactants = list(case.get("reactants") or [])
    products = list(case.get("products") or [])
    if reactants and products:
        try:
            ck = corpus_keys(reactants, products)
            keys["core"] = str(ck.core)
            keys["family"] = str(ck.family)
        except CorpusKeyError:
            pass
    heavy_product = _heaviest(products)
    for kind, value in (
        ("product_skeleton", _skeleton(heavy_product)),
        ("substrate_skeleton", _skeleton(_heaviest(reactants))),
        ("scaffold", _scaffold(heavy_product, min_scaffold_atoms)),
    ):
        if value:
            keys[kind] = value
    return keys


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _bucket(seed: int, anchor: str) -> float:
    digest = hashlib.sha256(f"{SPLIT_ALGORITHM}|{seed}|{anchor}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def _assign(bucket: float, fractions: Mapping[str, float], allowed: Sequence[str]) -> str:
    total = sum(fractions[s] for s in allowed)
    edge = 0.0
    for split in allowed:
        edge += fractions[split] / total
        if bucket < edge:
            return split
    return allowed[-1]


@dataclass
class SplitResult:
    assignments: Dict[str, str]
    components: Dict[str, int]
    component_sizes: Dict[int, int]
    keys: Dict[str, Dict[str, str]]
    excluded: Dict[str, List[str]] = field(default_factory=dict)
    link_kinds: Tuple[str, ...] = LINK_KINDS


def build_splits(
    cases: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    fractions: Optional[Mapping[str, float]] = None,
    max_sealed_component: int = DEFAULT_MAX_SEALED_COMPONENT,
    min_scaffold_atoms: int = DEFAULT_MIN_SCAFFOLD_ATOMS,
    keys: Optional[Mapping[str, Mapping[str, str]]] = None,
    soft_kinds: Sequence[str] = DEFAULT_SOFT_KINDS,
) -> SplitResult:
    """Assign every case to a split; quarantined (tier ``C``) cases are skipped.

    Two passes. (1) Cases sharing a ``route`` or ``target`` form one group that
    goes whole to one split. (2) A case in a frozen split (``test_holdout``,
    then ``calibration``) that shares any ``soft_kinds`` key with a case in a
    less protected split is **excluded** from every split (listed in
    ``excluded`` with its reasons). Merging on those keys instead makes one
    giant component, because routes share intermediates.

    ``keys`` lets a caller reuse precomputed :func:`link_keys` output.
    """
    fractions = dict(fractions or DEFAULT_FRACTIONS)
    if set(fractions) != set(SPLITS) or any(v < 0 for v in fractions.values()):
        raise ValueError(f"fractions must cover exactly {SPLITS}")
    unknown = set(soft_kinds) - set(LINK_KINDS) or set(soft_kinds) & set(HARD_KINDS)
    if unknown:
        raise ValueError(f"soft_kinds must be drawn from {LINK_KINDS} minus {HARD_KINDS}")
    pool = sorted((c for c in cases if c.get("tier") != "C"), key=lambda c: str(c["case_id"]))
    ids = [str(c["case_id"]) for c in pool]
    case_keys: Dict[str, Dict[str, str]] = {
        cid: dict(keys[cid]) if keys and cid in keys else link_keys(case, min_scaffold_atoms=min_scaffold_atoms)
        for cid, case in zip(ids, pool)
    }
    uf = _UnionFind(len(ids))
    first: Dict[Tuple[str, str], int] = {}
    for index, cid in enumerate(ids):
        for kind in HARD_KINDS:
            value = case_keys[cid].get(kind)
            if not value:
                continue
            slot = (kind, value)
            if slot in first:
                uf.union(first[slot], index)
            else:
                first[slot] = index
    members: Dict[int, List[str]] = defaultdict(list)
    for index, cid in enumerate(ids):
        members[uf.find(index)].append(cid)

    assignments: Dict[str, str] = {}
    components: Dict[str, int] = {}
    sizes: Dict[int, int] = {}
    open_splits = [s for s in SPLITS if fractions[s] > 0]
    small_only = [s for s in open_splits if s in ("explore", "dev")] or open_splits
    for root, member_ids in members.items():
        anchor = min(member_ids)
        allowed = open_splits if len(member_ids) <= max_sealed_component else small_only
        split = _assign(_bucket(seed, anchor), fractions, allowed)
        sizes[root] = len(member_ids)
        for cid in member_ids:
            assignments[cid] = split
            components[cid] = root

    excluded: Dict[str, List[str]] = {}
    for protected in PRUNE_ORDER:
        holders: Dict[Tuple[str, str], set] = defaultdict(set)
        for cid, split in assignments.items():
            for kind in soft_kinds:
                value = case_keys[cid].get(kind)
                if value:
                    holders[(kind, value)].add(split)
        for cid in sorted(c for c, s in assignments.items() if s == protected):
            reasons = sorted(
                f"{kind}_shared_with_{other}"
                for kind in soft_kinds
                if case_keys[cid].get(kind)
                for other in holders[(kind, case_keys[cid][kind])] - {protected}
            )
            if reasons:
                excluded[cid] = reasons
        for cid in excluded:
            assignments.pop(cid, None)
    return SplitResult(
        assignments=assignments,
        components=components,
        component_sizes=sizes,
        keys=case_keys,
        excluded=excluded,
        link_kinds=tuple(HARD_KINDS) + tuple(soft_kinds),
    )


def leakage_report(result: SplitResult) -> Dict[str, Any]:
    """Cross-split collisions per link kind among assigned cases.

    Collisions between ``explore`` and ``dev`` (both visible) are allowed and
    reported separately; any collision touching ``calibration`` or
    ``test_holdout`` must be zero (``leak_free``).
    """
    seen: Dict[Tuple[str, str], set] = defaultdict(set)
    for cid, split in result.assignments.items():
        for kind in result.link_kinds:
            value = result.keys[cid].get(kind)
            if value:
                seen[(kind, value)].add(split)
    frozen: Counter = Counter()
    visible: Counter = Counter()
    for (kind, _value), splits in seen.items():
        if len(splits) < 2:
            continue
        if splits & {"calibration", "test_holdout"}:
            frozen[kind] += 1
        else:
            visible[kind] += 1
    sizes = sorted(result.component_sizes.values(), reverse=True)
    excluded_reasons: Counter = Counter()
    for reasons in result.excluded.values():
        excluded_reasons.update(reasons)
    return {
        "split_algorithm": SPLIT_ALGORITHM,
        "link_kinds": list(result.link_kinds),
        "frozen_split_collisions": {kind: frozen.get(kind, 0) for kind in result.link_kinds},
        "visible_split_collisions": {kind: visible.get(kind, 0) for kind in result.link_kinds},
        "leak_free": not frozen,
        "split_counts": dict(sorted(Counter(result.assignments.values()).items())),
        "n_excluded_for_leakage": len(result.excluded),
        "excluded_reason_counts": dict(excluded_reasons.most_common()),
        "n_groups": len(sizes),
        "largest_groups": sizes[:10],
        "key_coverage": {kind: sum(1 for k in result.keys.values() if kind in k) for kind in LINK_KINDS},
    }


def _ids_hash(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def write_splits(
    cases: Sequence[Mapping[str, Any]],
    result: SplitResult,
    out_dir: Path,
    *,
    seed: int,
    suite: str,
    cases_sha256: str,
    source_commit: str,
    fractions: Optional[Mapping[str, float]] = None,
    max_sealed_component: int = DEFAULT_MAX_SEALED_COMPONENT,
    min_scaffold_atoms: int = DEFAULT_MIN_SCAFFOLD_ATOMS,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Freeze a suite: one evaluator-only JSONL per split plus the manifest.

    The sealed split goes to ``sealed/test_holdout.jsonl`` and is made
    read-only. Refuses to overwrite a frozen suite.
    """
    out_dir = Path(out_dir)
    manifest_path = out_dir / "splits_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"{out_dir} is already frozen; mint a new suite version instead")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sealed").mkdir(exist_ok=True)
    by_split: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for case in sorted(cases, key=lambda c: str(c["case_id"])):
        split = result.assignments.get(str(case["case_id"]))
        if split:
            by_split[split].append(case)
    splits_meta: Dict[str, Any] = {}
    for split in SPLITS:
        rows = by_split.get(split, [])
        path = out_dir / ("sealed" if split == SEALED_SPLIT else ".") / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for case in rows:
                record = dict(case)
                record["split"] = split
                record["component"] = result.components[str(case["case_id"])]
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        if split == SEALED_SPLIT:
            path.chmod(0o400)
        splits_meta[split] = {
            "path": str(path.relative_to(out_dir)),
            "n_cases": len(rows),
            "tier_counts": dict(sorted(Counter(str(c.get("tier")) for c in rows).items())),
            "case_ids_sha256": _ids_hash(str(c["case_id"]) for c in rows),
            "sealed": split == SEALED_SPLIT,
            "tunable": split in TUNABLE_SPLITS,
        }
    report = leakage_report(result)
    manifest = {
        "suite": suite,
        "split_algorithm": SPLIT_ALGORITHM,
        "seed": seed,
        "fractions": dict(fractions or DEFAULT_FRACTIONS),
        "max_sealed_component": max_sealed_component,
        "min_scaffold_atoms": min_scaffold_atoms,
        "link_kinds": list(LINK_KINDS),
        "source_commit": source_commit,
        "cases_sha256": cases_sha256,
        "frozen_utc": (now or datetime.now(timezone.utc)).isoformat(),
        "splits": splits_meta,
        "leakage": report,
        "holdout_exposure": [],
        "external_literature_note": (
            "Published reactions may be in model training corpora: this is an external "
            "literature benchmark, not a guaranteed unseen-chemistry test."
        ),
    }
    (out_dir / "leakage_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_split(
    suite_dir: Path,
    split: str,
    *,
    official_run_reason: Optional[str] = None,
    actor: Optional[str] = None,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    """Read one split. The sealed split needs ``official_run_reason`` and ``actor``.

    Opening the sealed split appends an entry to ``holdout_exposure.jsonl`` so
    every exposure is on record; a diagnosed holdout must be retired and a new
    one minted (PRD §8 step 9).
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    suite_dir = Path(suite_dir)
    if split == SEALED_SPLIT:
        if not (official_run_reason and actor):
            raise SplitAccessError(
                "test_holdout is sealed: only an explicitly authorised official run may open it "
                "(give official_run_reason and actor)"
            )
        path = suite_dir / "sealed" / f"{split}.jsonl"
        with (suite_dir / "holdout_exposure.jsonl").open("a", encoding="utf-8") as log:
            log.write(
                json.dumps(
                    {
                        "utc": (now or datetime.now(timezone.utc)).isoformat(),
                        "actor": actor,
                        "reason": official_run_reason,
                    }
                )
                + "\n"
            )
    else:
        path = suite_dir / f"{split}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
