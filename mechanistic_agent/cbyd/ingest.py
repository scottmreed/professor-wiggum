"""Pinned CbyD import: one evaluator-only case per synthesis record, with QC.

Grain: one ``synthesis[i]`` entry of one ``data/routes/<file>.json`` = one case.
``case_id`` is ``cbyd_`` + the first 16 hex digits of
``sha256("<commit>|data/routes/<file>|<i>")``, so it is stable for a pinned
commit and says nothing about the route, the target or the product (the model
sees it as an example id).

Every case keeps the complete source record (SMILES, map, conditions, citation)
because it is **evaluator-only**. The model input is built from it by
:mod:`mechanistic_agent.cbyd.blind`, which strips everything privileged.

Inclusion tiers (configurable; final cutoffs are set from the QC distribution):

* ``A`` — parseable, one product, mapping checked, conditions present.
* ``B`` — needs review: low or missing mapping confidence, low product map
  coverage, several product components, a telescoped record, reagent names
  without structures, or no conditions at all.
* ``C`` — quarantine: unparseable, atom-map collision, an element that changes
  under one map number, no reactant or product, or no net change.

``mapping_confidence`` is a screening signal only. It is neither chemical
correctness nor confidence in any mechanism, so it never makes a case ``A`` on
its own. Every non-``A`` case lists ``eligibility_reasons``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem, rdBase
from rdkit import __version__ as RDKIT_VERSION

from mechanistic_agent.cbyd import (
    DATASET_CITATION,
    DATASET_LICENSE,
    DATASET_LICENSE_URL,
    DATASET_NAME,
    SOURCE_REPOSITORY,
)
from mechanistic_agent.reaction_signatures import parse_reaction_smiles

CASE_VERSION = "cbyd_case.v1"
MANIFEST_VERSION = "cbyd_release_manifest.v1"
QC_VERSION = "cbyd_qc.v1"

# Counts the published release must reproduce. A different count fails the import
# unless the caller explains it (``allow_count_change``), which the manifest records.
EXPECTED_COUNTS: Dict[str, Tuple[int, int]] = {"v2026.11": (3502, 56640)}

DEFAULT_REVIEW_CONFIDENCE = 0.80
DEFAULT_MIN_PRODUCT_MAP_COVERAGE = 0.90
CONFIDENCE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

# Reasons that quarantine a case (tier C). Everything else in eligibility_reasons is tier B.
SEVERE_REASONS = frozenset(
    {
        "unparseable_reaction_smiles",
        "unparseable_reactant",
        "unparseable_product",
        "no_reactants",
        "no_products",
        "unparseable_mapped_reaction",
        "atom_map_collision",
        "map_element_mismatch",
        "no_net_change",
    }
)

_TELESCOPED = re.compile(r"\(\s*\d+\s*steps?\s*\)|\bthen\b", re.IGNORECASE)
_CONDITION_LISTS = ("GENERAL_REAGENTS", "CATALYSTS", "LIGANDS", "SOLVENTS", "MODIFIERS", "TEMPERATURE")


class CbydImportError(RuntimeError):
    """The source snapshot cannot be imported as pinned (wrong commit, counts, dirty tree)."""


@dataclass
class CbydCase:
    """One synthesis record as evaluator-only truth plus its QC."""

    case_id: str
    reaction_id: str
    route_id: str
    source_path: str
    source_json_pointer: str
    route_step_number: int
    route_step_count: int
    target_name: str
    background: Dict[str, Any]
    reaction_smiles: str
    reaction_smiles_mapped: str
    mapping_confidence: Optional[float]
    conditions: Dict[str, Any]
    reactants: List[str] = field(default_factory=list)
    agents: List[str] = field(default_factory=list)
    products: List[str] = field(default_factory=list)
    qc: Dict[str, Any] = field(default_factory=dict)
    tier: str = "C"
    eligibility_reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "case_version": CASE_VERSION,
            "case_id": self.case_id,
            "reaction_id": self.reaction_id,
            "route_id": self.route_id,
            "source_path": self.source_path,
            "source_json_pointer": self.source_json_pointer,
            "route_step_number": self.route_step_number,
            "route_step_count": self.route_step_count,
            "target_name": self.target_name,
            "background": self.background,
            "reaction_smiles": self.reaction_smiles,
            "reaction_smiles_mapped": self.reaction_smiles_mapped,
            "mapping_confidence": self.mapping_confidence,
            "conditions": self.conditions,
            "reactants": self.reactants,
            "agents": self.agents,
            "products": self.products,
            "qc": self.qc,
            "tier": self.tier,
            "eligibility_reasons": self.eligibility_reasons,
        }


def make_case_id(commit: str, source_path: str, index: int) -> str:
    digest = hashlib.sha256(f"{commit}|{source_path}|{index}".encode("utf-8")).hexdigest()
    return "cbyd_" + digest[:16]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# structure checks
# ---------------------------------------------------------------------------


def _mol(smiles: str) -> Optional[Chem.Mol]:
    with rdBase.BlockLogs():
        try:
            return Chem.MolFromSmiles(smiles)
        except Exception:
            return None


def _canonical_unmapped(smiles: str) -> Optional[str]:
    mol = _mol(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _maps(mols: Iterable[Chem.Mol]) -> Tuple[Counter, Dict[int, str]]:
    counts: Counter = Counter()
    elements: Dict[int, str] = {}
    for mol in mols:
        for atom in mol.GetAtoms():
            num = atom.GetAtomMapNum()
            if num:
                counts[num] += 1
                elements[num] = atom.GetSymbol()
    return counts, elements


def _has_stereo(mol: Chem.Mol) -> bool:
    if Chem.FindMolChiralCenters(mol, includeUnassigned=False, useLegacyImplementation=False):
        return True
    return any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds())


def _condition_qc(conditions: Mapping[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    reasons: List[str] = []
    info: Dict[str, Any] = {}
    present = any(list(conditions.get(key) or []) for key in _CONDITION_LISTS)
    info["conditions_present"] = bool(present)
    if not present:
        reasons.append("no_conditions")
    for key in ("GENERAL_REAGENTS", "CATALYSTS", "LIGANDS", "SOLVENTS"):
        names = [n for n in (conditions.get(key) or []) if str(n).strip()]
        smiles = [s for s in (conditions.get(f"{key}_SMILES") or []) if str(s).strip()]
        if len(names) > len(smiles):
            reasons.append("reagent_name_without_smiles")
            break
    raw = str(conditions.get("raw_description") or "")
    yields = " ".join(str(y) for y in (conditions.get("YIELD") or []))
    if _TELESCOPED.search(raw) or _TELESCOPED.search(yields):
        reasons.append("telescoped_record")
    return reasons, info


def qc_record(
    record: Mapping[str, Any],
    *,
    review_confidence: float = DEFAULT_REVIEW_CONFIDENCE,
    min_product_map_coverage: float = DEFAULT_MIN_PRODUCT_MAP_COVERAGE,
) -> Tuple[Dict[str, Any], List[str], List[str], List[str], List[str]]:
    """QC one ``synthesis[i]`` record.

    Returns ``(qc, reasons, reactants, agents, products)``; the species are
    unmapped canonical SMILES taken from the mapped reaction when it parses,
    otherwise from ``reaction_smiles``.
    """
    qc: Dict[str, Any] = {"qc_version": QC_VERSION}
    reasons: List[str] = []
    reactants: List[str] = []
    agents: List[str] = []
    products: List[str] = []

    mapped_text = str(record.get("reaction_smiles_mapped") or "")
    plain_text = str(record.get("reaction_smiles") or "")
    mapped_parts: Optional[Dict[str, List[str]]] = None
    try:
        mapped_parts = parse_reaction_smiles(mapped_text) if mapped_text else None
    except ValueError:
        mapped_parts = None
    if mapped_text and mapped_parts is None:
        reasons.append("unparseable_mapped_reaction")

    parts = mapped_parts
    if parts is None:
        try:
            parts = parse_reaction_smiles(plain_text)
        except ValueError:
            reasons.append("unparseable_reaction_smiles")
            parts = {"reactants": [], "reagents": [], "products": []}

    react_mols: List[Chem.Mol] = []
    prod_mols: List[Chem.Mol] = []
    for role, out, mols, err in (
        ("reactants", reactants, react_mols, "unparseable_reactant"),
        ("reagents", agents, None, "unparseable_reactant"),
        ("products", products, prod_mols, "unparseable_product"),
    ):
        for smi in parts.get(role) or []:
            mol = _mol(smi)
            if mol is None:
                if err not in reasons:
                    reasons.append(err)
                continue
            if mols is not None:
                mols.append(mol)
            canon = _canonical_unmapped(smi)
            if canon:
                out.append(canon)
    if not reactants:
        reasons.append("no_reactants")
    if not products:
        reasons.append("no_products")
    if len(products) > 1:
        reasons.append("multicomponent_product")
    if reactants and products and sorted(reactants) == sorted(products):
        reasons.append("no_net_change")

    if mapped_parts is not None and react_mols and prod_mols:
        r_counts, r_elems = _maps(react_mols)
        p_counts, p_elems = _maps(prod_mols)
        if any(c > 1 for c in r_counts.values()) or any(c > 1 for c in p_counts.values()):
            reasons.append("atom_map_collision")
        if any(num in r_elems and r_elems[num] != elem for num, elem in p_elems.items()):
            reasons.append("map_element_mismatch")
        heavy = sum(m.GetNumHeavyAtoms() for m in prod_mols)
        mapped_heavy = sum(
            1 for m in prod_mols for a in m.GetAtoms() if a.GetAtomicNum() > 1 and a.GetAtomMapNum()
        )
        orphan = sorted(num for num in p_elems if num not in r_elems)
        coverage = (mapped_heavy / heavy) if heavy else 0.0
        qc["product_map_coverage"] = round(coverage, 4)
        qc["product_maps_missing_from_reactants"] = len(orphan)
        if coverage < min_product_map_coverage:
            reasons.append("low_product_map_coverage")
        if orphan:
            reasons.append("product_map_not_in_reactants")
    elif mapped_parts is None and mapped_text == "":
        reasons.append("no_atom_map")

    conf = record.get("mapping_confidence")
    try:
        conf_value = float(conf) if conf is not None else None
    except (TypeError, ValueError):
        conf_value = None
    if conf_value is None:
        reasons.append("missing_mapping_confidence")
    elif conf_value < review_confidence:
        reasons.append("low_mapping_confidence")

    cond_reasons, cond_info = _condition_qc(record.get("conditions") or {})
    reasons.extend(cond_reasons)
    qc.update(cond_info)
    qc["stereo_in_product"] = any(_has_stereo(m) for m in prod_mols)
    qc["stereo_in_reactants"] = any(_has_stereo(m) for m in react_mols)
    qc["n_reactants"] = len(reactants)
    qc["n_agents"] = len(agents)
    qc["n_products"] = len(products)
    # de-duplicate, keep order
    seen: set = set()
    reasons = [r for r in reasons if not (r in seen or seen.add(r))]
    return qc, reasons, reactants, agents, products


def tier_for(reasons: Sequence[str]) -> str:
    if any(r in SEVERE_REASONS for r in reasons):
        return "C"
    return "B" if reasons else "A"


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def resolve_commit(repo: Path, *, commit: Optional[str] = None, allow_dirty: bool = False) -> str:
    """The commit the snapshot is pinned to.

    In a git clone, ``HEAD`` must equal ``commit`` when one is given and
    ``data/routes`` must be clean. A plain directory (an unpacked archive) needs
    an explicit ``commit``.
    """
    if (repo / ".git").exists():
        head = _git(repo, "rev-parse", "HEAD")
        if commit and not head.startswith(commit):
            raise CbydImportError(f"clone is at {head}, not the pinned commit {commit}")
        if not allow_dirty and _git(repo, "status", "--porcelain", "--", "data/routes"):
            raise CbydImportError("data/routes has local changes; import a clean pinned checkout")
        return head
    if not commit:
        raise CbydImportError("not a git checkout: pass the pinned source commit explicitly")
    return commit


def _target_name(background: Mapping[str, Any], fallback: str) -> str:
    name = str(background.get("name") or "").strip()
    return name or fallback


def iter_cases(
    repo: Path,
    commit: str,
    *,
    review_confidence: float = DEFAULT_REVIEW_CONFIDENCE,
    min_product_map_coverage: float = DEFAULT_MIN_PRODUCT_MAP_COVERAGE,
    file_checksums: Optional[Dict[str, str]] = None,
    route_errors: Optional[List[Dict[str, str]]] = None,
) -> Iterator[CbydCase]:
    """Every synthesis record under ``repo/data/routes`` in a stable order."""
    routes_dir = repo / "data" / "routes"
    if not routes_dir.is_dir():
        raise CbydImportError(f"{routes_dir} is missing; expected the CbyD data/routes layout")
    for path in sorted(routes_dir.glob("*.json")):
        rel = f"data/routes/{path.name}"
        raw = path.read_bytes()
        if file_checksums is not None:
            file_checksums[rel] = _sha256_bytes(raw)
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError as exc:
            if route_errors is not None:
                route_errors.append({"source_path": rel, "error": f"invalid JSON: {exc}"})
            continue
        background = dict(doc.get("background") or {})
        synthesis = list(doc.get("synthesis") or [])
        route_id = path.stem
        for index, record in enumerate(synthesis):
            record = record if isinstance(record, dict) else {}
            qc, reasons, reactants, agents, products = qc_record(
                record,
                review_confidence=review_confidence,
                min_product_map_coverage=min_product_map_coverage,
            )
            conf = record.get("mapping_confidence")
            yield CbydCase(
                case_id=make_case_id(commit, rel, index),
                reaction_id=str(record.get("reaction_id") or f"{route_id}_{index}"),
                route_id=route_id,
                source_path=rel,
                source_json_pointer=f"/synthesis/{index}",
                route_step_number=index + 1,
                route_step_count=len(synthesis),
                target_name=_target_name(background, route_id),
                background=background,
                reaction_smiles=str(record.get("reaction_smiles") or ""),
                reaction_smiles_mapped=str(record.get("reaction_smiles_mapped") or ""),
                mapping_confidence=(float(conf) if isinstance(conf, (int, float)) else None),
                conditions=dict(record.get("conditions") or {}),
                reactants=reactants,
                agents=agents,
                products=products,
                qc=qc,
                tier=tier_for(reasons),
                eligibility_reasons=reasons,
            )


def source_blob_url(commit: str, source_path: str) -> str:
    return f"{SOURCE_REPOSITORY}/blob/{commit}/{source_path}"


def confidence_drop_table(cases: Sequence[CbydCase]) -> List[Dict[str, Any]]:
    """How many otherwise non-quarantined cases each confidence cutoff would drop.

    Reported so the selection bias of a threshold is visible before one is chosen.
    """
    usable = [c for c in cases if c.tier != "C"]
    rows = []
    for threshold in CONFIDENCE_THRESHOLDS:
        dropped = [c for c in usable if c.mapping_confidence is None or c.mapping_confidence < threshold]
        rows.append(
            {
                "threshold": threshold,
                "dropped": len(dropped),
                "kept": len(usable) - len(dropped),
                "dropped_with_stereo_product": sum(1 for c in dropped if c.qc.get("stereo_in_product")),
                "dropped_multicomponent_product": sum(
                    1 for c in dropped if "multicomponent_product" in c.eligibility_reasons
                ),
            }
        )
    return rows


def qa_summary(cases: Sequence[CbydCase], route_errors: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
    reasons: Counter = Counter()
    for case in cases:
        reasons.update(case.eligibility_reasons)
    confidences = [c.mapping_confidence for c in cases if c.mapping_confidence is not None]
    buckets: Counter = Counter()
    for value in confidences:
        buckets[f"{min(int(value * 10), 9) / 10:.1f}"] += 1
    return {
        "qc_version": QC_VERSION,
        "n_cases": len(cases),
        "tier_counts": dict(sorted(Counter(c.tier for c in cases).items())),
        "reason_counts": dict(reasons.most_common()),
        "mapping_confidence_histogram": dict(sorted(buckets.items())),
        "n_without_mapping_confidence": len(cases) - len(confidences),
        "n_stereo_products": sum(1 for c in cases if c.qc.get("stereo_in_product")),
        "confidence_drop_table": confidence_drop_table(cases),
        "route_errors": list(route_errors),
    }


def _wiggum_commit() -> Optional[str]:
    try:
        return _git(Path(__file__).resolve().parents[2], "rev-parse", "HEAD")
    except Exception:
        return None


def import_release(
    repo: Path,
    out_root: Path,
    *,
    release: str = "v2026.11",
    commit: Optional[str] = None,
    allow_dirty: bool = False,
    allow_count_change: Optional[str] = None,
    copy_raw: bool = True,
    review_confidence: float = DEFAULT_REVIEW_CONFIDENCE,
    min_product_map_coverage: float = DEFAULT_MIN_PRODUCT_MAP_COVERAGE,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Import a pinned CbyD checkout into ``out_root/<commit>/``.

    Writes ``cases.jsonl`` (evaluator-only), ``qa.json``, ``manifest.json`` and,
    with ``copy_raw``, an immutable copy of ``raw/data/routes``. Raises
    :class:`CbydImportError` when the counts disagree with ``EXPECTED_COUNTS``
    for ``release`` and no ``allow_count_change`` reason is given.
    """
    repo = Path(repo).resolve()
    resolved = resolve_commit(repo, commit=commit, allow_dirty=allow_dirty)
    checksums: Dict[str, str] = {}
    route_errors: List[Dict[str, str]] = []
    cases = list(
        iter_cases(
            repo,
            resolved,
            review_confidence=review_confidence,
            min_product_map_coverage=min_product_map_coverage,
            file_checksums=checksums,
            route_errors=route_errors,
        )
    )
    n_routes = len(checksums)
    expected = EXPECTED_COUNTS.get(release)
    count_note = None
    if expected and (n_routes, len(cases)) != expected:
        message = (
            f"{release} should have {expected[0]} routes / {expected[1]} records, "
            f"found {n_routes} / {len(cases)}"
        )
        if not allow_count_change:
            raise CbydImportError(message + " (pass allow_count_change with the reviewed reason)")
        count_note = {"discrepancy": message, "reason": allow_count_change}

    dest = Path(out_root) / resolved
    dest.mkdir(parents=True, exist_ok=True)
    if copy_raw:
        raw_dir = dest / "raw" / "data" / "routes"
        raw_dir.mkdir(parents=True, exist_ok=True)
        for rel in checksums:
            target = dest / "raw" / rel
            if target.exists():
                if _sha256_bytes(target.read_bytes()) != checksums[rel]:
                    raise CbydImportError(f"immutable raw copy {target} differs from the source")
                continue
            target.write_bytes((repo / rel).read_bytes())
            target.chmod(0o444)

    with (dest / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case.as_dict(), sort_keys=True) + "\n")
    qa = qa_summary(cases, route_errors)
    (dest / "qa.json").write_text(json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    aggregate = _sha256_bytes("".join(f"{k}:{v}\n" for k, v in sorted(checksums.items())).encode())
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "dataset": DATASET_NAME,
        "dataset_release": release,
        "source_repository": SOURCE_REPOSITORY,
        "source_commit": resolved,
        "license": DATASET_LICENSE,
        "license_url": DATASET_LICENSE_URL,
        "citation": DATASET_CITATION,
        "extractor": {
            "module": "mechanistic_agent.cbyd.ingest",
            "case_version": CASE_VERSION,
            "qc_version": QC_VERSION,
            "wiggum_commit": _wiggum_commit(),
            "rdkit_version": RDKIT_VERSION,
            "review_confidence": review_confidence,
            "min_product_map_coverage": min_product_map_coverage,
        },
        "import_utc": (now or datetime.now(timezone.utc)).isoformat(),
        "n_route_files": n_routes,
        "n_records": len(cases),
        "tier_counts": qa["tier_counts"],
        "n_rejected": qa["tier_counts"].get("C", 0),
        "n_route_errors": len(route_errors),
        "expected_counts": ({"routes": expected[0], "records": expected[1]} if expected else None),
        "count_change": count_note,
        "files_sha256": aggregate,
        "file_checksums": checksums,
        "cases_sha256": _sha256_bytes((dest / "cases.jsonl").read_bytes()),
        "scope_warning": (
            "A synthesis record is an endpoint pair with an automatic atom map, not an "
            "elementary mechanism. CbyD supplies no reference mechanism."
        ),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_cases(cases_path: Path) -> List[Dict[str, Any]]:
    with Path(cases_path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
