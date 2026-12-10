"""Deterministic mechanism scoring for eval runs."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional

from mechanistic_agent.skeleton_alignment import proton_agnostic_alignment
from mechanistic_agent.smiles_utils import (
    _tolerated_extra,
    heavy_atom_count_for_matching,
    neutral_parent_signature,
    normalize_species_for_matching,
    species_match_signature,
)


# Canonical ordered list of subagent IDs used in the harness.
SUBAGENT_IDS: List[str] = [
    "balance_analysis",
    "functional_groups",
    "ph_recommendation",
    "initial_conditions",
    "missing_reagents",
    "atom_mapping",
    "reaction_type_mapping",
    "mechanism_step_proposal",
    "bond_electron_validation",
    "atom_balance_validation",
    "state_progress_validation",
    "reflection",
    "step_atom_mapping",
]

_VALIDATION_SUBAGENTS = frozenset(
    {"bond_electron_validation", "atom_balance_validation", "state_progress_validation"}
)
_LLM_SUBAGENTS = frozenset(
    {
        "initial_conditions",
        "missing_reagents",
        "atom_mapping",
        "reaction_type_mapping",
        "mechanism_step_proposal",
    }
)
_DETERMINISTIC_SUBAGENTS = frozenset(
    {"balance_analysis", "functional_groups", "ph_recommendation", "reflection"}
)

# Scoring versions.
#   v1: the mapping part of per-step validity (20%) and the step_atom_mapping
#       subagent score are the mapping LLM's self-reported confidence (0.5 when
#       absent). Kept to reproduce historical numbers exactly.
#   v2: the mapping component is measured, not self-reported: benchmark
#       mapping agreement when the case has a benchmark mapping, else the
#       stored ``rdkit-agent atom-map check`` pass/fail, else a neutral 0.5.
#       Every component carries ``mapping_component_source``.
#   v3: v2 plus proton-transfer / shuttle agnostic alignment against the
#       reference path (``skeleton_alignment``): the alignment component is
#       max(exact per-step alignment, heavy-atom skeleton alignment), and when
#       the skeleton basis wins the extra-steps penalty compares collapsed
#       (proton-move-free) step counts. A route that moves protons through
#       water / TFA / a second amine instead of the substrate (or vice versa)
#       is not penalized relative to the FlowER reference.
SCORING_V1 = "v1"
SCORING_V2 = "v2"
SCORING_V3 = "v3"
SCORING_VERSIONS = (SCORING_V1, SCORING_V2, SCORING_V3)
DEFAULT_SCORING_VERSION = SCORING_V3
LEGACY_SCORING_VERSION = SCORING_V1  # results recorded before versioning

MAPPING_SOURCE_BENCHMARK = "benchmark_agreement"
MAPPING_SOURCE_ATOM_MAP_CHECK = "atom_map_check"
MAPPING_SOURCE_NEUTRAL = "neutral_default"
MAPPING_SOURCE_SELF_REPORTED = "self_reported_confidence"  # v1 only
_NEUTRAL_MAPPING_COMPONENT = 0.5

ALIGNMENT_BASIS_EXACT = "exact"
ALIGNMENT_BASIS_PROTON_AGNOSTIC = "proton_agnostic"


def normalize_scoring_version(value: Any) -> str:
    text = str(value or DEFAULT_SCORING_VERSION).strip().lower()
    if text not in SCORING_VERSIONS:
        raise ValueError(f"unknown scoring_version {value!r}; expected one of {SCORING_VERSIONS}")
    return text


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalise_mapping_confidence(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if isinstance(value, (int, float)):
        score = float(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if not text:
            score = default
        elif text in {"high", "very_high", "strong"}:
            score = 0.9
        elif text in {"medium", "moderate"}:
            score = 0.6
        elif text in {"low", "weak"}:
            score = 0.3
        else:
            score = _as_float(text, default=default)
    else:
        score = default
    if score is None:
        return None
    return max(0.0, min(score, 1.0))


def _normalized_species(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    return normalize_species_for_matching([str(item) for item in values])


def _overall_balance_payload(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    raw = snapshot.get("overall_balance")
    if not isinstance(raw, Mapping):
        return {"grade": "exact", "balanced": True, "final_balance": {"deficit": {}, "surplus": {}}}
    payload = dict(raw)
    payload.setdefault("grade", "exact" if payload.get("balanced", True) else "approximate")
    payload.setdefault("balanced", payload.get("grade") in {"exact", "reconciled"})
    if not isinstance(payload.get("final_balance"), Mapping):
        payload["final_balance"] = {
            "deficit": dict(payload.get("deficit") or {}),
            "surplus": dict(payload.get("surplus") or {}),
        }
    return payload


def _overall_balance_component(balance: Mapping[str, Any]) -> float:
    grade = str(balance.get("grade") or "exact")
    if grade in {"exact", "reconciled"}:
        return 1.0
    if grade == "approximate":
        return 0.55
    return 0.0


def _overall_balance_penalty(balance: Mapping[str, Any]) -> tuple[float, List[Dict[str, Any]]]:
    final_balance = balance.get("final_balance") if isinstance(balance.get("final_balance"), Mapping) else {}
    deficit = final_balance.get("deficit") if isinstance(final_balance, Mapping) else {}
    surplus = final_balance.get("surplus") if isinstance(final_balance, Mapping) else {}
    combined: Dict[str, int] = {}
    for source in (deficit, surplus):
        if not isinstance(source, Mapping):
            continue
        for element, amount in source.items():
            try:
                combined[str(element)] = combined.get(str(element), 0) + abs(int(amount))
            except Exception:
                continue

    penalty_items: List[Dict[str, Any]] = []
    penalty_total = 0.0
    halogens = {"F", "Cl", "Br", "I"}
    for element, amount in sorted(combined.items()):
        if amount <= 0:
            continue
        if element == "C":
            per_atom = 0.20
            cap = 0.40
            bucket = "backbone"
        elif element in {"O", "H"}:
            per_atom = 0.03
            cap = 0.12
            bucket = "incidental"
        elif element in {"N", "S", "P"} or element in halogens:
            per_atom = 0.08
            cap = 0.24
            bucket = "hetero_or_halogen"
        else:
            per_atom = 0.08
            cap = 0.24
            bucket = "other"
        value = min(per_atom * amount, cap)
        penalty_total += value
        penalty_items.append(
            {
                "type": "overall_balance_delta",
                "element": element,
                "count": amount,
                "bucket": bucket,
                "value": round(value, 4),
            }
        )

    if str(balance.get("grade") or "") == "invalid_species":
        penalty_total += 0.40
        penalty_items.append({"type": "overall_balance_invalid_species", "value": 0.4})

    return min(penalty_total, 0.40), penalty_items


def _balance_residual(balance: Mapping[str, Any]) -> Dict[str, int]:
    """Signed element residual of the overall balance (surplus positive, deficit negative)."""
    final_balance = balance.get("final_balance") if isinstance(balance.get("final_balance"), Mapping) else {}
    residual: Dict[str, int] = {}
    for source, sign in ((final_balance.get("surplus"), 1), (final_balance.get("deficit"), -1)):
        if not isinstance(source, Mapping):
            continue
        for element, amount in source.items():
            try:
                residual[str(element)] = residual.get(str(element), 0) + sign * abs(int(amount))
            except Exception:
                continue
    return {key: value for key, value in residual.items() if value}


def _residual_charge(balance: Mapping[str, Any], residual: Mapping[str, int]) -> Optional[int]:
    """Net charge of the residual, from the audit's net delta when it is the same residual."""
    audit = balance.get("audit") if isinstance(balance.get("audit"), Mapping) else {}
    net = audit.get("net_delta") if isinstance(audit, Mapping) else None
    if not isinstance(net, Mapping):
        return None
    try:
        elements = {str(k): int(v) for k, v in net.items() if str(k) != "+" and int(v)}
        if elements != dict(residual):
            return None
        return int(net.get("+") or 0)
    except Exception:
        return None


def _is_proton_carrier_residual(residual: Mapping[str, int], charge: Optional[int]) -> bool:
    """True when the residual is whole H2O / H3O+ / OH- / H+ units on one side.

    Each O-containing carrier has 1-3 H and charge (n_H - 2); H+ adds one H and
    +1. So the residual has only H and O of the same sign, |H| >= |O|, and (when
    the charge is known) charge == H - 2*O.
    """
    if not residual or set(residual) - {"H", "O"}:
        return False
    d_h, d_o = int(residual.get("H", 0)), int(residual.get("O", 0))
    if d_h * d_o < 0 or abs(d_h) < abs(d_o):
        return False
    return charge is None or charge == d_h - 2 * d_o


def _audit_reconciled_species(audit: Mapping[str, Any]) -> List[str]:
    out: List[str] = []

    def _add(value: Any) -> None:
        if isinstance(value, str) and value.strip() and value.strip() not in out:
            out.append(value.strip())
        elif isinstance(value, Mapping):
            _add(value.get("species") or value.get("smiles"))

    for key in ("catalysts", "reagents_added", "spectators", "excess_reagent_steps", "findings"):
        for item in audit.get(key) or []:
            _add(item)
    _add(audit.get("excess_reagent_reconciled"))
    for pair in audit.get("conjugate_pairs") or []:
        if isinstance(pair, Mapping):
            _add(pair.get("left"))
            _add(pair.get("right"))
    return out


def _tolerated_balance_residual(balance: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """v3: why an overall-balance residual is proton/shuttle bookkeeping, or None.

    Tolerated when the residual is only whole proton carriers, or when the audit
    graded the run ``reconciled`` (balanced, nothing unresolved) and the residual
    is whole equivalents (|k| <= 3) of one species the audit reconciled
    (catalyst, added reagent, spectator, excess reagent, conjugate pair member)
    plus proton carriers. Any other heavy-atom residual is penalized as before.
    """
    grade = str(balance.get("grade") or "")
    if grade == "invalid_species":
        return None
    residual = _balance_residual(balance)
    if not residual:
        return None
    charge = _residual_charge(balance, residual)
    if _is_proton_carrier_residual(residual, charge):
        return {"reason": "proton_carriers", "residual": residual, "charge": charge}
    audit = balance.get("audit") if isinstance(balance.get("audit"), Mapping) else None
    if grade != "reconciled" or not audit or audit.get("balanced") is not True:
        return None
    if audit.get("unresolved_steps") or any(
        isinstance(flag, Mapping) and str(flag.get("resolution") or "") == "unresolved"
        for flag in audit.get("flags") or []
    ):
        return None
    try:
        from mechanistic_agent.core.mechanism_audit import composition
    except Exception:  # pragma: no cover - RDKit missing
        return None
    for species in _audit_reconciled_species(audit):
        try:
            formula = composition(species)
        except Exception:
            continue
        for count in (1, -1, 2, -2, 3, -3):
            remainder = dict(residual)
            for element, amount in formula.items():
                if element == "+":
                    continue
                remainder[element] = remainder.get(element, 0) - count * int(amount)
            remainder = {key: value for key, value in remainder.items() if value}
            remainder_charge = None if charge is None else charge - count * int(formula.get("+", 0))
            if not remainder or _is_proton_carrier_residual(remainder, remainder_charge):
                return {
                    "reason": "audit_reconciled_species",
                    "residual": residual,
                    "charge": charge,
                    "species": species,
                    "count": count,
                }
    return None


def _validation_check_score(validation: Mapping[str, Any] | None) -> float:
    if not isinstance(validation, Mapping):
        return 0.0
    checks = validation.get("checks")
    if not isinstance(checks, list) or not checks:
        return 0.0
    wanted = {"dbe_metadata", "atom_balance", "state_progress"}
    values: List[float] = []
    for item in checks:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "")
        if name not in wanted:
            continue
        values.append(1.0 if bool(item.get("passed")) else 0.0)
    if not values:
        return 0.0
    return sum(values) / len(values)


def _build_mapping_confidence_by_attempt(step_outputs: List[Dict[str, Any]]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for row in step_outputs:
        if row.get("step_name") != "step_atom_mapping":
            continue
        attempt = int(row.get("attempt") or 0)
        output = row.get("output") or {}
        confidence = _normalise_mapping_confidence((output or {}).get("confidence"), default=0.0)
        if attempt <= 0:
            continue
        out[attempt] = 0.0 if confidence is None else confidence
    return out


def _atom_map_check_passed(row: Mapping[str, Any]) -> Optional[bool]:
    """Stored ``rdkit-agent atom-map check`` outcome for one mapping row (None if not run)."""
    output = row.get("output")
    if isinstance(output, str):
        output = _parse_output(output)
    candidates = [row.get("validation")]
    if isinstance(output, Mapping):
        candidates.append(output.get("atom_map_validation"))
    for validation in candidates:
        if isinstance(validation, str):
            validation = _parse_output(validation)
        if not isinstance(validation, Mapping):
            continue
        for check in validation.get("checks") or []:
            if not isinstance(check, Mapping) or str(check.get("name") or "") != "atom_map_check":
                continue
            details = check.get("details") if isinstance(check.get("details"), Mapping) else {}
            if details.get("skipped"):
                continue
            return bool(check.get("passed"))
    return None


def _atom_map_check_by_attempt(step_outputs: List[Dict[str, Any]]) -> Dict[int, bool]:
    out: Dict[int, bool] = {}
    for row in step_outputs:
        if row.get("step_name") != "step_atom_mapping":
            continue
        passed = _atom_map_check_passed(row)
        if passed is not None:
            out[int(row.get("attempt") or 0)] = passed
    return out


def mapping_component_v2(
    step_index: int,
    *,
    agreement_by_step: Mapping[int, Mapping[str, Any]],
    atom_map_check_by_step: Mapping[int, bool],
) -> tuple[float, str]:
    """(value, source) of the v2 mapping component for one step."""
    agreement = agreement_by_step.get(step_index) or {}
    if agreement.get("status") == "scored" and isinstance(agreement.get("agreement"), (int, float)):
        return max(0.0, min(float(agreement["agreement"]), 1.0)), MAPPING_SOURCE_BENCHMARK
    if step_index in atom_map_check_by_step:
        return (1.0 if atom_map_check_by_step[step_index] else 0.0), MAPPING_SOURCE_ATOM_MAP_CHECK
    return _NEUTRAL_MAPPING_COMPONENT, MAPPING_SOURCE_NEUTRAL


def extract_accepted_path(snapshot: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Extract accepted mechanism pathway from events; fallback to synthesis rows.

    The pathway is the one the run ended on: steps dropped by a backtrack or a path
    restart are not part of it (``mechanism_audit.chosen_path_from_events``). A log
    with one acceptance per step reads exactly as before."""
    from mechanistic_agent.core.mechanism_audit import chosen_path_from_events

    accepted: List[Dict[str, Any]] = []
    for payload in chosen_path_from_events(list(snapshot.get("events") or [])):
        accepted.append(
            {
                "step_index": int(payload.get("step_index") or 0),
                "candidate_rank": int(payload.get("candidate_rank") or 0),
                "current_state": _normalized_species(payload.get("current_state")),
                "resulting_state": _normalized_species(payload.get("resulting_state")),
                "predicted_intermediate": str(payload.get("predicted_intermediate") or "").strip() or None,
                "contains_target_product": bool(payload.get("contains_target_product")),
                "validation": payload.get("validation_summary"),
            }
        )
    if accepted:
        accepted.sort(key=lambda item: int(item.get("step_index") or 0))
        return accepted

    # Backward-compatible fallback for older runs without mechanism_step_accepted.
    rows = []
    for row in list(snapshot.get("step_outputs") or []):
        if row.get("step_name") != "mechanism_synthesis":
            continue
        validation = row.get("validation") or {}
        if isinstance(validation, Mapping) and validation.get("passed") is False:
            continue
        rows.append(row)

    by_attempt: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        attempt = int(row.get("attempt") or 0)
        existing = by_attempt.get(attempt)
        if existing is None or int(row.get("retry_index") or 0) > int(existing.get("retry_index") or 0):
            by_attempt[attempt] = row

    fallback: List[Dict[str, Any]] = []
    for attempt in sorted(by_attempt):
        row = by_attempt[attempt]
        output = row.get("output") or {}
        fallback.append(
            {
                "step_index": attempt,
                "candidate_rank": 1,
                "current_state": _normalized_species(output.get("current_state")),
                "resulting_state": _normalized_species(output.get("resulting_state")),
                "predicted_intermediate": str(output.get("predicted_intermediate") or "").strip() or None,
                "contains_target_product": bool(output.get("contains_target_product")),
                "validation": row.get("validation"),
            }
        )
    return fallback


def _known_targets(expected: Mapping[str, Any] | None) -> List[Dict[str, Any]]:
    if not isinstance(expected, Mapping):
        return []
    known = expected.get("known_mechanism")
    if isinstance(known, Mapping):
        steps = known.get("steps")
        if isinstance(steps, list):
            out: List[Dict[str, Any]] = []
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                target = species_match_signature(step.get("target_smiles") or "")
                if not target:
                    continue
                out.append({"step_index": int(step.get("step_index") or 0), "target_smiles": target})
            if out:
                out.sort(key=lambda x: int(x["step_index"]))
                return out

    verified = expected.get("verified_mechanism")
    if isinstance(verified, Mapping):
        steps = verified.get("steps")
        if isinstance(steps, list):
            out = []
            for step in steps:
                if not isinstance(step, Mapping):
                    continue
                resulting = _normalized_species(step.get("resulting_state"))
                if not resulting:
                    continue
                # Use first resulting species as known target proxy.
                out.append({"step_index": int(step.get("step_index") or 0), "target_smiles": resulting[0]})
            out.sort(key=lambda x: int(x["step_index"]))
            return out
    return []


def _reference_path_states(
    expected: Mapping[str, Any] | None, fallback_start: List[str]
) -> Optional[List[List[str]]]:
    """Starting state + every reference step's full resulting state, or None.

    Needs ``verified_mechanism.steps[*].resulting_state`` (FlowER cases carry
    it); ``known_mechanism`` target-only references cannot be compared as states.
    """
    if not isinstance(expected, Mapping):
        return None
    verified = expected.get("verified_mechanism")
    steps = verified.get("steps") if isinstance(verified, Mapping) else None
    if not isinstance(steps, list) or not steps:
        return None
    ordered = sorted(
        (step for step in steps if isinstance(step, Mapping)),
        key=lambda step: int(step.get("step_index") or 0),
    )
    if not ordered or any(not isinstance(step.get("resulting_state"), list) for step in ordered):
        return None
    start = ordered[0].get("current_state")
    if not isinstance(start, list) or not start:
        start = expected.get("starting_materials")
    if not isinstance(start, list) or not start:
        start = fallback_start
    if not start:
        return None
    return [[str(item) for item in start]] + [
        [str(item) for item in step["resulting_state"]] for step in ordered
    ]


def _predicted_path_states(accepted: List[Dict[str, Any]], fallback_start: List[str]) -> List[List[str]]:
    start = list(accepted[0].get("current_state") or []) if accepted else []
    return [start or list(fallback_start)] + [list(step.get("resulting_state") or []) for step in accepted]


def compute_mapping_agreement(
    snapshot: Mapping[str, Any],
    expected: Mapping[str, Any] | None,
    accepted: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Benchmark mapping agreement for a run (recorded metric; never raises)."""
    try:
        from mechanistic_agent.core.mapping_metrics import compute_run_mapping_agreement

        return compute_run_mapping_agreement(
            snapshot,
            expected,
            accepted_steps=accepted if accepted is not None else extract_accepted_path(snapshot),
        )
    except Exception as exc:  # pragma: no cover - metric must not break scoring
        return {"available": False, "reason": "error", "error": str(exc)}


def score_snapshot_against_known(
    snapshot: Mapping[str, Any],
    expected: Mapping[str, Any] | None,
    *,
    scoring_version: str = DEFAULT_SCORING_VERSION,
) -> Dict[str, Any]:
    """Return deterministic score + breakdown for leaderboard/eval use.

    ``scoring_version`` selects how the mapping part of per-step validity is
    computed (v1 vs v2+) and whether the alignment component may use the
    proton-transfer / shuttle agnostic skeleton basis (v3, see
    ``SCORING_VERSIONS``); everything else is identical.
    """
    scoring_version = normalize_scoring_version(scoring_version)
    accepted = extract_accepted_path(snapshot)
    mapping_agreement = compute_mapping_agreement(snapshot, expected, accepted)
    agreement_by_step: Dict[int, Dict[str, Any]] = {
        int(item.get("step_index") or 0): item
        for item in (mapping_agreement.get("steps") or [])
        if isinstance(item, Mapping)
    }
    step_outputs = list(snapshot.get("step_outputs") or [])
    mapping_conf = _build_mapping_confidence_by_attempt(step_outputs)
    atom_map_check_by_step = _atom_map_check_by_attempt(step_outputs)
    mapping_source_counts: Dict[str, int] = {}
    known_steps = _known_targets(expected)

    final_known_product = known_steps[-1]["target_smiles"] if known_steps else None
    final_resulting = accepted[-1]["resulting_state"] if accepted else []
    final_reached = bool(final_known_product and final_known_product in final_resulting)

    # Partial credit for byproduct completion: the primary (known final) product
    # gates the component; the remaining expected products scale it. When the
    # eval case declares no product list, this collapses to the old binary rule.
    expected_products = _normalized_species((expected or {}).get("products")) if isinstance(expected, Mapping) else []
    starting_pool = _normalized_species(
        ((snapshot.get("input") or {}) if isinstance(snapshot.get("input"), Mapping) else {}).get("starting_materials")
    )
    expected_targets = [item for item in expected_products if item not in starting_pool] or (
        [final_known_product] if final_known_product else []
    )
    if final_known_product and final_known_product not in expected_targets:
        expected_targets.append(final_known_product)
    # Same rule as the completion check (smiles_utils.assess_target_product_state):
    # a small target (<= 1 heavy atom, e.g. water) present only as its conjugate
    # (H3O+) counts as reached; the main product must match exactly.
    final_parents = {neutral_parent_signature(item): item for item in final_resulting}
    targets_as_conjugate = [
        item
        for item in expected_targets
        if item not in final_resulting
        and heavy_atom_count_for_matching(item) <= 1
        and neutral_parent_signature(item) in final_parents
    ]
    conjugate_stand_ins = {final_parents[neutral_parent_signature(item)] for item in targets_as_conjugate}
    targets_present = [item for item in expected_targets if item in final_resulting or item in targets_as_conjugate]
    target_fraction = (len(targets_present) / len(expected_targets)) if expected_targets else (1.0 if final_reached else 0.0)
    all_targets_reached = bool(expected_targets) and len(targets_present) == len(expected_targets)
    final_component = target_fraction if final_reached else 0.0
    unexpected_final_species = [
        item
        for item in final_resulting
        if item not in expected_targets
        and item not in starting_pool
        and item not in expected_products
        and item not in conjugate_stand_ins
    ] if accepted else []
    # v3: a leftover proton carrier (H2O, H3O+, OH-, H+) or a conjugate acid/base
    # form of a known species (trifluoroacetate from TFA) is shuttle residue, as
    # in the completion check; it is not penalized as an unexpected species.
    tolerated_final_species: List[str] = []
    if scoring_version == SCORING_V3 and unexpected_final_species:
        reference_parents = {
            neutral_parent_signature(item) for item in expected_targets + starting_pool + expected_products
        }
        tolerated_final_species = [
            item for item in unexpected_final_species if _tolerated_extra(item, reference_parents)
        ]
        unexpected_final_species = [
            item for item in unexpected_final_species if item not in tolerated_final_species
        ]

    step_breakdown: List[Dict[str, Any]] = []
    validity_scores: List[float] = []
    alignment_scores: List[float] = []

    prior_resulting: List[str] | None = None
    seen_signatures: set[str] = set()
    penalty_items: List[Dict[str, Any]] = []
    penalty_total = 0.0

    expected_by_idx = {int(item["step_index"]): str(item["target_smiles"]) for item in known_steps}
    expected_future: Dict[int, List[str]] = {}
    for idx in expected_by_idx:
        expected_future[idx] = [expected_by_idx[j] for j in sorted(expected_by_idx) if j > idx]

    min_steps = int(((expected or {}).get("known_mechanism") or {}).get("min_steps") or len(known_steps) or 0)

    # v3: proton-transfer / shuttle agnostic alignment on heavy-atom skeleton states.
    skeleton: Optional[Dict[str, Any]] = None
    if scoring_version == SCORING_V3 and accepted:
        reference_path = _reference_path_states(expected, starting_pool)
        if reference_path is not None:
            skeleton = proton_agnostic_alignment(
                _predicted_path_states(accepted, reference_path[0]), reference_path
            )
    skeleton_labels: List[str] = list((skeleton or {}).get("step_labels") or [])

    for step in accepted:
        step_index = int(step.get("step_index") or 0)
        resulting_state = _normalized_species(step.get("resulting_state"))
        validation_score = _validation_check_score(step.get("validation"))
        map_conf = mapping_conf.get(step_index, 0.5 if step_index > 0 else 0.0)
        if scoring_version == SCORING_V1:
            mapping_component = map_conf
            mapping_source = MAPPING_SOURCE_SELF_REPORTED if step_index in mapping_conf else MAPPING_SOURCE_NEUTRAL
        else:
            mapping_component, mapping_source = mapping_component_v2(
                step_index,
                agreement_by_step=agreement_by_step,
                atom_map_check_by_step=atom_map_check_by_step,
            )
        mapping_source_counts[mapping_source] = mapping_source_counts.get(mapping_source, 0) + 1
        validity = (0.8 * validation_score) + (0.2 * mapping_component)
        validity_scores.append(validity)

        expected_target = expected_by_idx.get(step_index)
        future_targets = expected_future.get(step_index, [])
        if expected_target and expected_target in resulting_state:
            alignment = 1.0
            alignment_label = "exact_step_match"
        elif any(target in resulting_state for target in future_targets):
            alignment = 0.75
            alignment_label = "future_step_match"
        elif resulting_state and prior_resulting is not None and set(resulting_state) != set(prior_resulting):
            alignment = 0.55
            alignment_label = "reasonable_non_identical"
        elif resulting_state:
            alignment = 0.35
            alignment_label = "weak_alignment"
        else:
            alignment = 0.0
            alignment_label = "no_alignment"
        alignment_scores.append(alignment)

        signature = "|".join(sorted(set(resulting_state)))
        if prior_resulting is not None and set(resulting_state) == set(prior_resulting):
            penalty_total += 0.08
            penalty_items.append({"type": "circular_step", "step_index": step_index, "value": 0.08})
        if signature and signature in seen_signatures:
            penalty_total += 0.05
            penalty_items.append({"type": "repeated_state", "step_index": step_index, "value": 0.05})
        if signature:
            seen_signatures.add(signature)

        step_breakdown.append(
            {
                "step_index": step_index,
                "candidate_rank": int(step.get("candidate_rank") or 0),
                "validity_score": round(validity, 4),
                "alignment_score": round(alignment, 4),
                "alignment_label": alignment_label,
                "mapping_confidence": round(map_conf, 4),
                "mapping_component": round(mapping_component, 4),
                "mapping_component_source": mapping_source,
                "validation_score": round(validation_score, 4),
                # Recorded only: benchmark mapping agreement does not enter the score.
                "mapping_agreement": (agreement_by_step.get(step_index) or {}).get("agreement"),
                "mapping_agreement_status": (agreement_by_step.get(step_index) or {}).get(
                    "status", "no_benchmark_mapping"
                ),
                "resulting_state": resulting_state,
            }
        )
        if skeleton is not None:
            position = len(step_breakdown) - 1
            step_breakdown[-1]["skeleton_label"] = (
                skeleton_labels[position] if position < len(skeleton_labels) else None
            )
        prior_resulting = resulting_state

    exact_alignment_component = (sum(alignment_scores) / len(alignment_scores)) if alignment_scores else 0.0
    proton_agnostic_component = float(skeleton["score"]) if skeleton is not None else None
    alignment_basis = ALIGNMENT_BASIS_EXACT
    alignment_component = exact_alignment_component
    if proton_agnostic_component is not None and proton_agnostic_component > exact_alignment_component:
        alignment_basis = ALIGNMENT_BASIS_PROTON_AGNOSTIC
        alignment_component = proton_agnostic_component

    if alignment_basis == ALIGNMENT_BASIS_PROTON_AGNOSTIC and skeleton is not None:
        # Compare collapsed counts: proton-transfer-only steps are free either way.
        extra = int(skeleton["predicted_skeleton_steps"]) - int(skeleton["reference_skeleton_steps"])
        if extra > 0:
            value = min(0.03 * extra, 0.2)
            penalty_total += value
            penalty_items.append(
                {"type": "extra_steps", "count": extra, "basis": alignment_basis, "value": round(value, 4)}
            )
    elif min_steps and len(accepted) > min_steps:
        extra = len(accepted) - min_steps
        value = min(0.03 * extra, 0.2)
        penalty_total += value
        penalty_items.append({"type": "extra_steps", "count": extra, "value": round(value, 4)})

    # "Nothing extra beyond declared spectators": species left in the final
    # state that are neither expected products nor starting materials are
    # leftover intermediates or phantom reagents.
    if unexpected_final_species and final_reached:
        value = min(0.05 * len(unexpected_final_species), 0.15)
        penalty_total += value
        penalty_items.append(
            {
                "type": "unexpected_final_species",
                "species": list(unexpected_final_species),
                "value": round(value, 4),
            }
        )

    validity_component = (sum(validity_scores) / len(validity_scores)) if validity_scores else 0.0
    balance_payload = _overall_balance_payload(snapshot)
    balance_component = _overall_balance_component(balance_payload)
    balance_penalty_total, balance_penalty_items = _overall_balance_penalty(balance_payload)
    # v3: a residual that is only proton-carrier / reconciled-shuttle bookkeeping
    # (water consumed, H3O+ left over, an excess TFA equivalent) is not penalized.
    balance_residual_tolerated: Optional[Dict[str, Any]] = None
    if scoring_version == SCORING_V3 and balance_penalty_items:
        balance_residual_tolerated = _tolerated_balance_residual(balance_payload)
        if balance_residual_tolerated is not None:
            balance_penalty_total, balance_penalty_items = 0.0, []
    penalty_total = min(penalty_total + balance_penalty_total, 0.4)

    overall = (
        (0.35 * validity_component)
        + (0.25 * alignment_component)
        + (0.20 * final_component)
        + (0.20 * balance_component)
        - penalty_total
    )
    overall = max(0.0, min(overall, 1.0))
    if not final_reached:
        overall = min(overall, 0.55)

    balance_grade = str(balance_payload.get("grade") or "exact")
    passed = (
        final_reached
        and all_targets_reached
        and overall >= 0.70
        and balance_grade in {"exact", "reconciled"}
    )
    result: Dict[str, Any] = {
        "score": round(overall, 6),
        "passed": passed,
        "final_product_component": round(final_component, 6),
        "final_product_reached": final_reached,
        "all_target_products_reached": all_targets_reached,
        "expected_target_products": expected_targets,
        "missing_target_products": [item for item in expected_targets if item not in targets_present],
        "targets_as_conjugate": targets_as_conjugate,
        "unexpected_final_species": unexpected_final_species,
        "overall_balance_grade": balance_grade,
        "overall_balance_component": round(balance_component, 6),
        "final_known_product": final_known_product,
        "step_validity_component": round(validity_component, 6),
        "known_alignment_component": round(alignment_component, 6),
        "efficiency_penalty_total": round(penalty_total, 6),
        "balance_penalty_total": round(balance_penalty_total, 6),
        "penalties": penalty_items + balance_penalty_items,
        "accepted_path_step_count": len(accepted),
        "known_step_count": len(known_steps),
        "step_breakdown": step_breakdown,
        "mapping_agreement": mapping_agreement,
        "mapping_component_sources": dict(sorted(mapping_source_counts.items())),
        "scoring_version": scoring_version,
    }
    if scoring_version == SCORING_V3:
        result["exact_alignment_component"] = round(exact_alignment_component, 6)
        result["proton_agnostic_alignment_component"] = (
            round(proton_agnostic_component, 6) if proton_agnostic_component is not None else None
        )
        result["alignment_basis"] = alignment_basis
        result["tolerated_final_species"] = tolerated_final_species
        result["balance_residual_tolerated"] = balance_residual_tolerated
        result["proton_agnostic_alignment"] = (
            {key: value for key, value in skeleton.items() if key != "step_labels"}
            if skeleton is not None
            else {"available": False, "reason": "no_reference_states" if accepted else "no_accepted_path"}
        )
    return result


def _parse_output(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def score_subagents_from_step_outputs(
    step_outputs: List[Dict[str, Any]],
    *,
    scoring_version: str = DEFAULT_SCORING_VERSION,
    mapping_agreement: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return per-subagent quality_score and pass_rate from a run's step_outputs.

    ``step_atom_mapping`` depends on ``scoring_version``: v1 uses the mean
    self-reported confidence; v2 uses the mean v2 mapping component per mapped
    step (v3 likewise; benchmark agreement from ``mapping_agreement`` — the
    ``score_snapshot_against_known`` field — else atom-map check, else 0.5)
    with ``pass_rate`` = fraction of components >= 0.5.

    Each subagent entry contains:
      - quality_score (0.0–1.0): composite quality signal
      - pass_rate (0.0–1.0): fraction of calls that passed their check
      - calls: total number of calls observed for this subagent
    """
    scoring_version = normalize_scoring_version(scoring_version)
    known_ids = set(SUBAGENT_IDS)
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for row in step_outputs:
        name = str(row.get("step_name") or "")
        if name in known_ids:
            by_name.setdefault(name, []).append(row)

    result: Dict[str, Any] = {}
    validated_mechanism_attempts: set[int] = set()
    for row in step_outputs:
        if str(row.get("step_name") or "") != "mechanism_synthesis":
            continue
        validation = row.get("validation")
        if not isinstance(validation, Mapping):
            continue
        if bool(validation.get("passed")):
            validated_mechanism_attempts.add(int(row.get("attempt") or 0))

    for name, rows in by_name.items():
        if name in _VALIDATION_SUBAGENTS:
            # Score by the latest outcome per (attempt, retry, check).
            latest_by_check: Dict[tuple[int, int, str], bool] = {}
            for row in rows:
                output = _parse_output(row.get("output"))
                passed = output.get("passed")
                if passed is None:
                    continue
                key = (
                    int(row.get("attempt") or 0),
                    int(row.get("retry_index") or 0),
                    str(output.get("check") or ""),
                )
                latest_by_check[key] = bool(passed)
            passes = [1.0 if item else 0.0 for item in latest_by_check.values()]
            rate = sum(passes) / len(passes) if passes else 0.0
            result[name] = {
                "quality_score": round(rate, 4),
                "pass_rate": round(rate, 4),
                "calls": len(latest_by_check),
            }

        elif name in _LLM_SUBAGENTS:
            # Valid call = structured output present; retries reduce quality.
            # For mechanism proposals, quality tracks downstream mechanism validation.
            valid = 0
            retry_calls = 0
            proposal_attempts: List[int] = []
            for row in rows:
                output = _parse_output(row.get("output"))
                if int(row.get("retry_index") or 0) > 0:
                    retry_calls += 1
                if output and any(k for k in output if not k.startswith("_")):
                    valid += 1
                if name == "mechanism_step_proposal":
                    proposal_attempts.append(int(row.get("attempt") or 0))
            n = len(rows)
            pass_rate = valid / n if n else 0.0
            retry_rate = retry_calls / n if n else 0.0
            quality = max(0.0, pass_rate - min(retry_rate * 0.4, 0.3))
            if name == "mechanism_step_proposal":
                validated_calls = sum(
                    1
                    for attempt in proposal_attempts
                    if attempt in validated_mechanism_attempts
                )
                downstream_pass_rate = (validated_calls / n) if n else 0.0
                # Blend structured-output quality with chemistry-valid downstream outcome.
                quality = max(0.0, (0.4 * quality) + (0.6 * downstream_pass_rate))
            result[name] = {
                "quality_score": round(quality, 4),
                "pass_rate": round(pass_rate, 4),
                "calls": n,
                "retry_calls": retry_calls,
            }

        elif name == "step_atom_mapping" and scoring_version != SCORING_V1:
            agreement_by_step = {
                int(item.get("step_index") or 0): item
                for item in ((mapping_agreement or {}).get("steps") or [])
                if isinstance(item, Mapping)
            }
            check_by_step = _atom_map_check_by_attempt(rows)
            components: List[float] = []
            sources: Dict[str, int] = {}
            for attempt in sorted({int(row.get("attempt") or 0) for row in rows}):
                value, source = mapping_component_v2(
                    attempt,
                    agreement_by_step=agreement_by_step,
                    atom_map_check_by_step=check_by_step,
                )
                components.append(value)
                sources[source] = sources.get(source, 0) + 1
            mean_component = sum(components) / len(components) if components else _NEUTRAL_MAPPING_COMPONENT
            pass_rate = (
                sum(1.0 for c in components if c >= 0.5) / len(components) if components else 0.0
            )
            result[name] = {
                "quality_score": round(mean_component, 4),
                "pass_rate": round(pass_rate, 4),
                "calls": len(rows),
                "mapping_component_sources": dict(sorted(sources.items())),
            }

        elif name == "step_atom_mapping":
            confidences: List[float] = []
            for row in rows:
                output = _parse_output(row.get("output"))
                conf = _normalise_mapping_confidence(output.get("confidence"), default=None)
                if conf is not None:
                    confidences.append(conf)
            mean_conf = sum(confidences) / len(confidences) if confidences else 0.5
            pass_rate = (
                sum(1.0 for c in confidences if c >= 0.5) / len(confidences)
                if confidences
                else 0.0
            )
            result[name] = {
                "quality_score": round(mean_conf, 4),
                "pass_rate": round(pass_rate, 4),
                "calls": len(rows),
            }

        else:
            # Deterministic subagents: pass = output present and no error key.
            passed_count = sum(
                1
                for row in rows
                if row.get("output") is not None
                and not _parse_output(row.get("output")).get("error")
            )
            rate = passed_count / len(rows) if rows else 0.0
            result[name] = {
                "quality_score": round(rate, 4),
                "pass_rate": round(rate, 4),
                "calls": len(rows),
            }

    return result


# ── 1000-pt eval rubric (speed calibration + component points) ──────────────
# Set HARNESS_SPEED_CALIBRATION_MS to the per-case average latency (in ms)
# observed during the benchmark dry-run. That run defines 75 pts.
# Formula: T_max = 4 × HARNESS_SPEED_CALIBRATION_MS
#   At calibration latency → speed_pts = 75  (benchmark)
#   At 0 ms               → speed_pts = 100
#   At T_max ms           → speed_pts = 0
# Calibrated to 100s/case benchmark (400s max).
HARNESS_SPEED_CALIBRATION_MS: int = 100_000


def latency_to_speed_pts(avg_latency_ms: float) -> int:
    """Convert average per-case latency to a 0-100 speed score.

    Uses HARNESS_SPEED_CALIBRATION_MS as the anchor: opus-4.6 benchmark latency → 75 pts.
    Returns 100 when uncalibrated (HARNESS_SPEED_CALIBRATION_MS == 0).
    """
    if HARNESS_SPEED_CALIBRATION_MS <= 0:
        return 100  # uncalibrated — full credit until benchmark is set
    t_max = HARNESS_SPEED_CALIBRATION_MS * 4.0
    return round(max(0.0, 1.0 - avg_latency_ms / t_max) * 100)


def graded_to_points(
    all_graded: List[Dict[str, Any]],
    all_latencies_ms: List[float],
) -> Dict[str, Any]:
    """Convert harness graded dicts + per-case latencies to a clawdiators 1000-pt breakdown.

    Rubric mapping (harness proxies):
      Product Accuracy (30%)  ← final_product_reached count / total
      Pathway Coverage (30%)  ← known_alignment_component avg
      Electron Push Quality (20%) ← step_validity_component avg (validation+mapping proxy)
      Speed (10%)             ← per-case wall-clock latency via latency_to_speed_pts()
      Methodology (10%)       ← always 100 pts in harness mode (methodology always present)
    Anti-gaming gate: if product_ratio == 0, pathway/push/speed are all zeroed.
    """
    n = len(all_graded)
    n_hit = sum(1 for g in all_graded if g.get("final_product_reached", False))
    product_ratio = n_hit / n
    pathway_ratio = sum(g.get("known_alignment_component", 0.0) for g in all_graded) / n
    push_ratio    = sum(g.get("step_validity_component", 0.0) for g in all_graded) / n
    avg_lat       = sum(all_latencies_ms) / n if all_latencies_ms else 0.0

    if product_ratio == 0.0:
        pathway_ratio = push_ratio = 0.0
        speed_pts = 0
    else:
        speed_pts = latency_to_speed_pts(avg_lat)

    pts: Dict[str, Any] = {
        "product":        round(product_ratio * 300),
        "pathway":        round(pathway_ratio * 300),
        "push":           round(push_ratio * 200),
        "speed":          speed_pts,
        "methodology":    100,
        "avg_latency_ms": round(avg_lat, 1),
        "n_total":        n,
        "n_product_hit":  n_hit,
    }
    pts["total"]   = pts["product"] + pts["pathway"] + pts["push"] + pts["speed"] + pts["methodology"]
    pts["outcome"] = "WIN" if pts["total"] >= 700 else ("DRAW" if pts["total"] >= 400 else "LOSS")
    return pts
