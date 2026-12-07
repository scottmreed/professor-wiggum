"""The product-blind model input for a CbyD case, and the check that it is blind.

Permitted model input (PRD §6.1): unmapped canonical reactant SMILES, the
disclosed reagent / catalyst / ligand structures, a temperature when the source
states one, and the opaque ``case_id``. Everything else stays evaluator-only:
the recorded product, the atom map, the route and target names, the reaction
id, the citation and DOI, the source path, edit signatures and any reference
steps.

Wiggum's run input has no solvent field, so solvents are withheld rather than
mixed into ``starting_materials`` (the evaluator record keeps them).

:func:`leak_findings` is deliberately independent of how the payload was built:
it serialises whatever will be sent and searches it for every privileged value
of the case. :func:`build_eval_template` refuses a case with any finding, so a
leak is a failed export, not a silent one.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from rdkit import Chem, rdBase

BLIND_INPUT_VERSION = "cbyd_blind_input.v1"

# Keys a blind payload may contain. Anything else is a contract violation.
ALLOWED_BLIND_KEYS = frozenset({"id", "starting_materials", "products", "temperature_celsius"})
# The model-facing subset: ``products`` is evaluator-only and only allowed in an
# eval-set template that is run with --hide-products.
MODEL_VISIBLE_KEYS = frozenset({"id", "starting_materials", "temperature_celsius"})

_MAP_TOKEN = re.compile(r":\d+\]")
_CELSIUS = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:°|º|deg\.?\s*)?\s*C\b")
_ROOM_TEMP = re.compile(r"\b(rt|r\.t\.|room\s+temperature|ambient)\b", re.IGNORECASE)
_MIN_LEAK_TEXT = 4


def _canonical(smiles: str) -> Optional[str]:
    with rdBase.BlockLogs():
        try:
            mol = Chem.MolFromSmiles(str(smiles or ""))
        except Exception:
            mol = None
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def parse_temperature(values: Iterable[Any]) -> Optional[float]:
    """The highest explicitly stated temperature in °C; ``rt`` is 25.

    ``reflux`` and other solvent-dependent temperatures give ``None`` (not
    disclosed) rather than a guess.
    """
    found: List[float] = []
    for value in values or []:
        text = str(value or "")
        found.extend(float(m) for m in _CELSIUS.findall(text))
        if _ROOM_TEMP.search(text):
            found.append(25.0)
    return max(found) if found else None


def _structures(conditions: Mapping[str, Any], key: str) -> List[str]:
    out: List[str] = []
    for smi in conditions.get(f"{key}_SMILES") or []:
        canon = _canonical(smi)
        if canon:
            out.append(canon)
    return out


def _dedupe(items: Iterable[str]) -> List[str]:
    seen: set = set()
    return [x for x in items if x and not (x in seen or seen.add(x))]


def blind_species(case: Mapping[str, Any]) -> Tuple[List[str], Dict[str, List[str]]]:
    """Model-visible species and, for the evaluator, the role of each.

    Order: reactants, mapped agents, reagents, catalysts, ligands, modifiers.
    Solvents are withheld unless the source lists them as a reactant.
    """
    conditions = case.get("conditions") or {}
    roles = {
        "reactants": list(case.get("reactants") or []),
        "agents": list(case.get("agents") or []),
        "reagents": _structures(conditions, "GENERAL_REAGENTS"),
        "catalysts": _structures(conditions, "CATALYSTS"),
        "ligands": _structures(conditions, "LIGANDS"),
        "modifiers": _structures(conditions, "MODIFIERS"),
        "solvents_withheld": _structures(conditions, "SOLVENTS"),
    }
    solvents = set(roles["solvents_withheld"]) - set(roles["reactants"])
    species = _dedupe(
        s
        for key in ("reactants", "agents", "reagents", "catalysts", "ligands", "modifiers")
        for s in roles[key]
        if s not in solvents
    )
    return species, roles


def _fragments(smiles_list: Sequence[str]) -> List[str]:
    out: List[str] = []
    for smi in smiles_list:
        for piece in str(smi).split("."):
            canon = _canonical(piece)
            if canon:
                out.append(canon)
    return out


def _heavy_atoms(smiles: str) -> int:
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    return mol.GetNumHeavyAtoms() if mol is not None else 0


def privileged_strings(case: Mapping[str, Any]) -> Dict[str, str]:
    """Every evaluator-only text value that must never reach a model, by label."""
    background = case.get("background") or {}
    values = {
        "reaction_id": case.get("reaction_id"),
        "route_id": case.get("route_id"),
        "target_name": case.get("target_name"),
        "source_path": case.get("source_path"),
        "doi": background.get("doi"),
        "citation": background.get("citation"),
        "author": background.get("author"),
        "drug_name": background.get("drug_name"),
        "reaction_smiles_mapped": case.get("reaction_smiles_mapped"),
        "reaction_smiles": case.get("reaction_smiles"),
    }
    return {k: str(v) for k, v in values.items() if v and len(str(v)) >= _MIN_LEAK_TEXT}


def leak_findings(payload: Mapping[str, Any], case: Mapping[str, Any]) -> List[str]:
    """Why ``payload`` is not product-blind for ``case`` (empty when it is).

    Checks: only model-visible keys; no atom-map tokens; no privileged string;
    no recorded-product species (heavier than one atom) among the inputs, as a
    whole species or as a ``.`` fragment.
    """
    findings: List[str] = []
    extra = set(payload) - MODEL_VISIBLE_KEYS
    if extra:
        findings.append(f"non_model_keys:{','.join(sorted(extra))}")
    text = json.dumps(payload, sort_keys=True)
    if _MAP_TOKEN.search(text):
        findings.append("atom_map_tokens")
    lowered = text.lower()
    for label, value in privileged_strings(case).items():
        if value.lower() in lowered:
            findings.append(f"privileged:{label}")
    inputs = set(_fragments(payload.get("starting_materials") or []))
    inputs.update(_canonical(s) or "" for s in payload.get("starting_materials") or [])
    for product in _fragments(case.get("products") or []):
        if _heavy_atoms(product) > 1 and product in inputs:
            findings.append("recorded_product_among_inputs")
            break
    return findings


def build_blind_input(case: Mapping[str, Any]) -> Dict[str, Any]:
    """The model-visible payload: ``id``, ``starting_materials``, optional temperature."""
    species, _roles = blind_species(case)
    payload: Dict[str, Any] = {"id": str(case["case_id"]), "starting_materials": species}
    temperature = parse_temperature((case.get("conditions") or {}).get("TEMPERATURE") or [])
    if temperature is not None:
        payload["temperature_celsius"] = temperature
    return payload


def build_eval_template(
    cases: Sequence[Mapping[str, Any]], *, name: str, version: str
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """A ``POST /api/eval_sets/import_template`` payload for product-blind runs.

    Each case carries only the blind input plus the recorded ``products`` (the
    evaluator's truth, withheld from every LLM call by ``--hide-products``).
    No name, tags, notes or description: those reach places the harness may
    show a model. Returns ``(template, rejected)``; a case with any leak
    finding is rejected, never exported.
    """
    exported: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for case in cases:
        payload = build_blind_input(case)
        findings = leak_findings(payload, case)
        if not payload["starting_materials"]:
            findings.append("no_model_inputs")
        if not case.get("products"):
            findings.append("no_recorded_products")
        if findings:
            rejected.append({"case_id": case.get("case_id"), "findings": findings})
            continue
        entry = dict(payload)
        entry["products"] = list(case.get("products") or [])
        exported.append(entry)
    template = {
        "name": name,
        "version": version,
        "blind_input_version": BLIND_INPUT_VERSION,
        "run_requirements": {
            "hide_products": True,
            "note": "Run with --hide-products. Products here are evaluator-only truth.",
        },
        "cases": exported,
    }
    return template, rejected
