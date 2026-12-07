"""``cbyd_quality_v1``: product-outcome scoring for CbyD, kept apart from quality_v2.

CbyD records a product, not a mechanism. So this scorer reports endpoint
agreement under two versioned comparison policies, side by side, and passes a
run's own internal-validity results through unchanged. It never invents a
reference-mechanism term: ``mechanism_reference`` is always ``None`` with the
status ``not_available_in_source`` (PRD §6.1, §6.3).

Policies (``COMPARATOR_POLICIES``):

* ``strict`` — canonical isomeric SMILES: constitution, charge, tetrahedral and
  double-bond stereo must all agree.
* ``relaxed`` — standard InChIKey connectivity block after neutralising
  charges: ignores stereo, protonation state and the mobile-H tautomers the
  standard InChI already merges.

``stereo_correct`` is ``True`` only for a ``strict`` match, ``False`` when only
``relaxed`` agrees (right constitution, wrong or missing stereo), and ``None``
when neither does. The comparison is about the **major product**: the heaviest
recorded product fragment. Coproducts are reported separately.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize

METRIC_VERSION = "cbyd_quality_v1"
COMPARATOR_POLICIES = {
    "strict": "canonical isomeric SMILES of each fragment",
    "relaxed": "InChIKey connectivity block of each neutralised fragment",
}
MECHANISM_REFERENCE_STATUS = "not_available_in_source"


def _fragments(smiles_list: Iterable[str]) -> List[Chem.Mol]:
    out: List[Chem.Mol] = []
    for smi in smiles_list or []:
        with rdBase.BlockLogs():
            try:
                mol = Chem.MolFromSmiles(str(smi))
            except Exception:
                mol = None
        if mol is None:
            continue
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        out.extend(Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False))
    return out


def strict_key(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def relaxed_key(mol: Chem.Mol) -> Optional[str]:
    with rdBase.BlockLogs():
        try:
            neutral = rdMolStandardize.Uncharger().uncharge(Chem.Mol(mol))
            key = Chem.MolToInchiKey(neutral)
        except Exception:
            return None
    return key.split("-")[0] if key else None


def _major(mols: Sequence[Chem.Mol]) -> Optional[Chem.Mol]:
    return max(mols, key=lambda m: m.GetNumHeavyAtoms(), default=None)


def compare_products(predicted: Sequence[str], recorded: Sequence[str]) -> Dict[str, Any]:
    """Compare one predicted product set with the recorded products."""
    rec = _fragments(recorded)
    pred = _fragments(predicted)
    major = _major(rec)
    if major is None:
        return {"comparable": False, "reason": "recorded_product_unparseable"}
    pred_strict = {strict_key(m) for m in pred}
    pred_relaxed = {k for k in (relaxed_key(m) for m in pred) if k}
    strict = strict_key(major) in pred_strict
    relaxed = (relaxed_key(major) or "\0") in pred_relaxed
    rec_side = [m for m in rec if m.GetNumHeavyAtoms() > 1 and m is not major]
    coproducts_recorded = sorted({strict_key(m) for m in rec_side})
    return {
        "comparable": True,
        "major_strict": strict,
        "major_relaxed": relaxed,
        "stereo_correct": True if strict else (False if relaxed else None),
        "recorded_coproducts": coproducts_recorded,
        "coproducts_found": sorted(set(coproducts_recorded) & pred_strict),
        "all_recorded_found": strict and set(coproducts_recorded) <= pred_strict,
        "n_predicted_fragments": len(pred),
    }


def score_case(
    *,
    case_id: str,
    recorded_products: Sequence[str],
    predicted_alternatives: Sequence[Sequence[str]],
    k: int = 3,
    mechanism: Optional[Mapping[str, Any]] = None,
    abstained: bool = False,
) -> Dict[str, Any]:
    """Score one case.

    ``predicted_alternatives`` is the ranked list of predicted product sets
    (first = top-1). ``mechanism`` carries the run's own internal checks
    (step validity, path continuity, net transformation) verbatim; this
    scorer does not grade them against CbyD, which has no mechanism.
    """
    alternatives = [list(a) for a in predicted_alternatives or [] if a]
    comparisons = [compare_products(a, recorded_products) for a in alternatives[: max(k, 1)]]
    top1 = comparisons[0] if comparisons else None

    def hit(index_limit: int, field: str) -> bool:
        return any(c.get(field) for c in comparisons[:index_limit])

    return {
        "metric_version": METRIC_VERSION,
        "case_id": case_id,
        "abstained": bool(abstained or not alternatives),
        "top1_strict": bool(top1 and top1.get("major_strict")),
        "top1_relaxed": bool(top1 and top1.get("major_relaxed")),
        f"top{k}_strict": hit(k, "major_strict"),
        f"top{k}_relaxed": hit(k, "major_relaxed"),
        "stereo_correct": (top1 or {}).get("stereo_correct"),
        "all_recorded_found": bool(top1 and top1.get("all_recorded_found")),
        "top1_detail": top1,
        "mechanism_internal": dict(mechanism or {}),
        "mechanism_reference": None,
        "mechanism_reference_status": MECHANISM_REFERENCE_STATUS,
    }


def cluster_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    cluster: Callable[[Mapping[str, Any]], Any],
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Mean of a boolean metric with a percentile CI resampled by cluster.

    Cases of one route or family are not independent, so the bootstrap draws
    whole clusters (``cluster(row)``, e.g. the split component), not cases.
    """
    groups: Dict[Any, List[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value is None:
            continue
        groups[cluster(row)].append(1.0 if value else 0.0)
    keys = sorted(groups, key=str)
    if not keys:
        return {"metric": metric, "n_cases": 0, "n_clusters": 0, "mean": None, "ci": None}
    values = [v for key in keys for v in groups[key]]
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n):
        sample = [groups[keys[rng.randrange(len(keys))]] for _ in keys]
        flat = [v for g in sample for v in g]
        means.append(sum(flat) / len(flat))
    means.sort()
    lo = means[int((alpha / 2) * (n - 1))]
    hi = means[int((1 - alpha / 2) * (n - 1))]
    return {
        "metric": metric,
        "n_cases": len(values),
        "n_clusters": len(keys),
        "mean": sum(values) / len(values),
        "ci": [lo, hi],
        "resampling": "cluster",
    }


def aggregate(
    rows: Sequence[Mapping[str, Any]],
    *,
    cluster: Callable[[Mapping[str, Any]], Any],
    k: int = 3,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run-level summary: every product metric with a cluster bootstrap CI."""
    answered = [r for r in rows if not r.get("abstained")]
    metrics = ["top1_strict", "top1_relaxed", f"top{k}_strict", f"top{k}_relaxed", "all_recorded_found"]
    return {
        "metric_version": METRIC_VERSION,
        "comparator_policies": COMPARATOR_POLICIES,
        "n_cases": len(rows),
        "n_abstained": len(rows) - len(answered),
        "metrics": {m: cluster_bootstrap(rows, m, cluster=cluster, n=n_bootstrap, seed=seed) for m in metrics},
        "stereo_correct_given_relaxed": cluster_bootstrap(
            [r for r in rows if r.get("top1_relaxed")], "stereo_correct", cluster=cluster, n=n_bootstrap, seed=seed
        ),
        "mechanism_reference_status": MECHANISM_REFERENCE_STATUS,
    }
