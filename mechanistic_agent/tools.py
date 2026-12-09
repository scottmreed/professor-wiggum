"""Tool implementations exposed to the local mechanistic runtime."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import subprocess
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

try:  # pragma: no cover - optional import
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, rdmolfiles
except ImportError:  # pragma: no cover - handled at runtime
    Chem = None  # type: ignore[assignment]
    Descriptors = None  # type: ignore[assignment]
    rdMolDescriptors = None  # type: ignore[assignment]
    rdmolfiles = None  # type: ignore[assignment]

try:  # pragma: no cover - optional import
    # dimorphite_dl 2.x dropped the DimorphiteDL class in favor of a
    # functional API; protonate_smiles is the 2.0+ equivalent used here.
    from dimorphite_dl import protonate_smiles as _dimorphite_protonate_smiles
except ImportError:  # pragma: no cover - handled at runtime
    _dimorphite_protonate_smiles = None  # type: ignore[assignment]

from .llm import adapter_supports_forced_tools, extract_text_content, get_chat_model, get_model_api_key, get_provider_label, is_gemini_model, is_openrouter_model
from .model_registry import (
    build_reasoning_payload,
    get_default_model,
    get_fallback_model,
    get_model_catalog,
    get_model_family,
    update_usage_totals,
)
from .prompt_assets import compose_system_prompt, format_few_shot_block
from .smiles_utils import (
    assess_target_product_state,
    canonicalize_capture_error,
    canonicalize_if_valid,
    remove_mapping_and_canonicalize,
)
from .tool_schemas import (
    ASSESS_CONDITIONS_TOOL,
    ATOM_MAPPING_TOOL,
    INTERMEDIATES_TOOL,
    build_mechanism_step_proposal_tool,
    MISSING_REAGENTS_TOOL,
    REACTION_TYPE_SELECTION_TOOL,
    build_tool_choice,
)
from .core.reaction_type_templates import (
    compact_template_for_prompt,
    list_reaction_type_choices,
    load_reaction_type_catalog_for_runtime,
)
from .core.chemistry_backend import execute_chemistry_check
from .core.chemistry_backend import ChemistryBackendConfig, resolve_rdkit_cli_command
from .core.smirks_repair import explicit_proton_transfer, repair_explicit_hydrogen_counts
from .core.radical_validation import (
    moves_agree,
    radical_states_match,
    requires_radical_validation,
    validate_radical_moves,
)
from .core.mechanism_moves import (
    MechanismMoveFormatError,
    extract_mechanism_moves,
    implied_bond_deltas,
    normalize_electron_pushes,
    pushes_include_one_electron,
    reaction_bond_deltas,
    repair_candidate_reaction_smirks,
    split_cxsmiles_metadata,
    synthesize_dbe_entries,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Common LLM SMILES errors and their correct canonical forms.
# LLMs frequently produce molecular-formula-in-brackets notation or common
# abbreviations that are not valid SMILES.  This map lets us auto-correct the
# most predictable mistakes before any validation runs.
# ---------------------------------------------------------------------------
_COMMON_SMILES_CORRECTIONS: Dict[str, str] = {
    # Water
    "[H2O]": "O",
    "H2O": "O",
    # Sulfuric acid
    "[H2SO4]": "OS(=O)(=O)O",
    "H2SO4": "OS(=O)(=O)O",
    # Hydrochloric acid
    "[HCl]": "Cl",
    "HCl": "Cl",
    # Sodium hydroxide
    "[NaOH]": "[Na+].[OH-]",
    "NaOH": "[Na+].[OH-]",
    # Ammonia
    "[NH3]": "N",
    "NH3": "N",
    # Hydrobromic acid
    "[HBr]": "Br",
    "HBr": "Br",
    # Hydronium
    "[H3O+]": "[OH3+]",
    # Methanol
    "[CH3OH]": "CO",
    "CH3OH": "CO",
    "MeOH": "CO",
    "[MeOH]": "CO",
    # Ethanol
    "[EtOH]": "CCO",
    "EtOH": "CCO",
    "[C2H5OH]": "CCO",
    "C2H5OH": "CCO",
    # Hydrogen gas
    "[H2]": "[HH]",
    "H2": "[HH]",
    # Carbon dioxide
    "[CO2]": "O=C=O",
    "CO2": "O=C=O",
    # Nitric acid
    "[HNO3]": "[N+](=O)(O)[O-]",
    "HNO3": "[N+](=O)(O)[O-]",
    # Phosphoric acid
    "[H3PO4]": "OP(O)(O)=O",
    "H3PO4": "OP(O)(O)=O",
    # Acetic acid
    "[CH3COOH]": "CC(O)=O",
    "CH3COOH": "CC(O)=O",
    "AcOH": "CC(O)=O",
    "[AcOH]": "CC(O)=O",
    # Simple ionic species — LLM commonly writes shorthand that RDKit cannot parse
    "Cl-": "[Cl-]",
    "Br-": "[Br-]",
    "I-": "[I-]",
    "F-": "[F-]",
    "OH-": "[OH-]",
    "Na+": "[Na+]",
    "K+": "[K+]",
    "Li+": "[Li+]",
    "Mg2+": "[Mg+2]",
    "Ca2+": "[Ca+2]",
    "Zn2+": "[Zn+2]",
    # Ionic salts as dot-notation SMILES
    "NaCl": "[Na+].[Cl-]",
    "KCl": "[K+].[Cl-]",
    "LiCl": "[Li+].[Cl-]",
    "NaBr": "[Na+].[Br-]",
    "KBr": "[K+].[Br-]",
    "NaI": "[Na+].[I-]",
    "KI": "[K+].[I-]",
    "NaF": "[Na+].[F-]",
    "KOH": "[K+].[OH-]",
    "LiOH": "[Li+].[OH-]",
    # Common reducing agents
    "LiAlH4": "[Li+].[AlH4-]",
    "Li[AlH4]": "[Li+].[AlH4-]",
    "NaBH4": "[Na+].[BH4-]",
}

# Build a case-insensitive lookup for the correction map.
_SMILES_CORRECTIONS_LOWER: Dict[str, str] = {
    k.lower(): v for k, v in _COMMON_SMILES_CORRECTIONS.items()
}

_DEPRECATED_MODEL_ALIASES: Dict[str, str] = {
    "gemini-2.0-flash": "gemini-2.5-flash",
    "gemini-2.0-flash-thinking": "gemini-2.5-flash",
    "gemini-1.5-pro": "gemini-2.5-pro",
}


def _apply_smiles_correction(smiles: str) -> Tuple[str, bool]:
    """Attempt to correct known LLM SMILES errors.

    Returns ``(corrected_smiles, was_corrected)``.
    """
    stripped = smiles.strip()
    # Exact match first (preserves case-sensitive keys like "[H2O]")
    if stripped in _COMMON_SMILES_CORRECTIONS:
        return _COMMON_SMILES_CORRECTIONS[stripped], True
    # Case-insensitive fallback
    lower = stripped.lower()
    if lower in _SMILES_CORRECTIONS_LOWER:
        return _SMILES_CORRECTIONS_LOWER[lower], True
    return stripped, False


def _resolve_step_model(step_name: str, env_var: str) -> str:
    """Resolve the model to use for a step.

    Priority: ``MECHANISTIC_ACTIVE_MODEL`` (global force override) → thread-local step
    model → thread-local active model → per-step env var → default.

    ``MECHANISTIC_ACTIVE_MODEL`` is a *force* knob: when set it routes every LLM-backed
    step through that model (e.g. the keyless ``agent-bridge``), regardless of the
    per-run model. Previously it sat at the bottom of the chain, so a per-run model
    (set as the thread-local active model by the coordinator) shadowed it — a hosted
    model id plus ``MECHANISTIC_ACTIVE_MODEL=agent-bridge`` then raised
    ``<provider> API key not configured`` at the proposal step instead of dispatching
    keyless. Forcing it to the front aligns dispatch with origin provenance
    (``agent_bridge.origin_for_config`` already treats the same env var as
    authoritative), so a run can be *attributed* to a hosted model id while being
    *answered* keyless through the bridge.
    """
    forced = os.getenv("MECHANISTIC_ACTIVE_MODEL")
    try:
        from mechanistic_agent.core.model_context import get_active_model, get_step_model
        model = get_step_model(step_name) or get_active_model()
    except Exception:
        model = None
    resolved = forced or model or os.getenv(env_var) or get_default_model()
    replacement = _DEPRECATED_MODEL_ALIASES.get(str(resolved))
    if replacement and replacement in get_model_catalog():
        logger.warning(
            "Model '%s' is deprecated/unavailable; remapping to '%s' for step '%s'.",
            resolved,
            replacement,
            step_name,
        )
        return replacement
    return resolved


def _prompt_char_cap_for_model(model_name: str) -> int:
    prompt_char_cap = int(os.getenv("MECHANISTIC_PROMPT_CHAR_CAP", "60000"))
    if is_openrouter_model(model_name):
        return int(os.getenv("MECHANISTIC_OPENROUTER_PROMPT_CHAR_CAP", "42000"))

    model_lower = str(model_name or "").lower()
    if model_lower.startswith(("gpt-5.4", "gpt-5.5")):
        return int(
            os.getenv(
                "MECHANISTIC_GPT5_PROMPT_CHAR_CAP",
                os.getenv("MECHANISTIC_GPT54_PROMPT_CHAR_CAP", "2400000"),
            )
        )
    if model_lower.startswith("gpt-4o"):
        return int(os.getenv("MECHANISTIC_GPT4O_PROMPT_CHAR_CAP", "30000"))
    return prompt_char_cap


def _get_user_api_key_for_model(model_name: str) -> Optional[str]:
    """Return user-provided API key for a model's provider from thread-local context."""
    try:
        from mechanistic_agent.core.model_context import get_api_key
        if is_gemini_model(model_name):
            return get_api_key("gemini")
        if is_anthropic_model(model_name):
            return get_api_key("anthropic")
        if is_openrouter_model(model_name):
            return get_api_key("openrouter")
        return get_api_key("openai")
    except Exception:
        return None


def _canonicalize_constraint_smiles(smiles: Optional[str]) -> Optional[str]:
    """Canonicalize a species token for runtime constraint checks."""

    if not isinstance(smiles, str) or not smiles.strip():
        return None
    corrected, _ = _apply_smiles_correction(smiles)
    stripped = remove_mapping_and_canonicalize(corrected)
    canonical = canonicalize_if_valid(stripped)
    return canonical or str(stripped or corrected).strip() or None


def _unique_species(items: Iterable[Optional[str]]) -> List[str]:
    """Return canonical species preserving first-seen order."""

    ordered: List[str] = []
    seen: set[str] = set()
    for item in items:
        canonical = _canonicalize_constraint_smiles(item)
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        ordered.append(canonical)
    return ordered


def _species_heavy_atom_count(smiles: str) -> int:
    canonical = _canonicalize_constraint_smiles(smiles)
    if not canonical:
        return 0
    if Chem is None:
        return sum(1 for ch in canonical if ch.isalpha() and ch.isupper())
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return 0
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)


def _is_counterion_like_species(smiles: str) -> bool:
    canonical = _canonicalize_constraint_smiles(smiles)
    if not canonical:
        return False
    return canonical in {
        "[Cl-]",
        "[Br-]",
        "[I-]",
        "[F-]",
        "[Na+]",
        "[K+]",
        "[Li+]",
        "[Mg+2]",
        "[Ca+2]",
        "[Zn+2]",
        "[NH4+]",
    }


def _normalise_condition_support_species(items: Any) -> List[str]:
    supports: List[str] = []
    if not isinstance(items, (list, tuple)):
        return supports
    for item in items:
        if isinstance(item, Mapping):
            canonical = _canonicalize_constraint_smiles(item.get("smiles"))
            if canonical:
                supports.append(canonical)
        elif isinstance(item, str):
            canonical = _canonicalize_constraint_smiles(item)
            if canonical:
                supports.append(canonical)
    return _unique_species(supports)


def _build_species_registry_and_constraints(
    *,
    starting_materials: Sequence[str],
    products: Sequence[str],
    conditions_context: Optional[Mapping[str, Any]],
    missing_reactants: Sequence[str],
    missing_products: Sequence[str],
) -> Dict[str, Any]:
    """Build deterministic participant roles and proposal constraints."""

    canonical_starting = _unique_species(starting_materials)
    canonical_products = _unique_species(products)
    canonical_missing_reactants = _unique_species(missing_reactants)
    canonical_missing_products = _unique_species(missing_products)

    env = str((conditions_context or {}).get("environment") or "unknown").strip().lower() or "unknown"
    acid_supports = _normalise_condition_support_species((conditions_context or {}).get("acid_candidates"))
    base_supports = _normalise_condition_support_species((conditions_context or {}).get("base_candidates"))
    water = _canonicalize_constraint_smiles("O") or "O"
    hydronium = _canonicalize_constraint_smiles("[OH3+]") or "[OH3+]"
    hydroxide = _canonicalize_constraint_smiles("[OH-]") or "[OH-]"

    entries: List[Dict[str, Any]] = []
    index_by_species: Dict[str, int] = {}

    def _ensure_entry(species: str) -> Dict[str, Any]:
        canonical = _canonicalize_constraint_smiles(species)
        if not canonical:
            canonical = str(species).strip()
        if canonical in index_by_species:
            return entries[index_by_species[canonical]]
        entry = {
            "species": canonical,
            "roles": [],
            "tags": [],
            "sources": [],
        }
        index_by_species[canonical] = len(entries)
        entries.append(entry)
        return entry

    def _add_role(entry: Dict[str, Any], role: str) -> None:
        if role not in entry["roles"]:
            entry["roles"].append(role)

    def _add_tag(entry: Dict[str, Any], tag: str) -> None:
        if tag not in entry["tags"]:
            entry["tags"].append(tag)

    def _add_source(entry: Dict[str, Any], source: str) -> None:
        if source not in entry["sources"]:
            entry["sources"].append(source)

    def _is_unchanged_overall(species: str) -> bool:
        """True only when the species appears unchanged on BOTH sides of the
        overall reaction. Only such species may be carried forward as
        persistent (catalyst / spectator / counterion). A stoichiometric
        reagent that happens to be listed by the conditions step as an acid or
        base (SOCl2, HCl, Et3N, ...) is consumed and must NOT be re-appended to
        later resulting states."""
        return species in canonical_starting and species in canonical_products

    for idx, species in enumerate(canonical_starting):
        entry = _ensure_entry(species)
        _add_source(entry, "starting_materials")
        unchanged = _is_unchanged_overall(species)
        if species in acid_supports or species in base_supports:
            _add_role(entry, "acid" if species in acid_supports else "base")
            if unchanged:
                _add_role(entry, "catalyst")
                _add_tag(entry, "persistent")
            else:
                _add_role(entry, "reagent")
                _add_tag(entry, "consumed_on_use")
            _add_tag(entry, "eligible_now")
        elif _is_counterion_like_species(species):
            _add_role(entry, "counterion")
            if unchanged:
                _add_role(entry, "spectator")
                _add_tag(entry, "persistent")
            else:
                _add_tag(entry, "consumed_on_use")
            _add_tag(entry, "eligible_now")
        elif unchanged:
            _add_role(entry, "spectator")
            _add_tag(entry, "persistent")
            _add_tag(entry, "eligible_now")
        elif idx == 0 or _species_heavy_atom_count(species) >= 4:
            _add_role(entry, "substrate")
            _add_tag(entry, "eligible_now")
        else:
            _add_role(entry, "coreactant")
            _add_tag(entry, "eligible_now")

    # Condition-derived additives (not present in the declared starting
    # materials) are eligible reactants but never persistent: if a step
    # consumes them (e.g. Et3N -> Et3NH+) they must not be re-added.
    for species in acid_supports:
        entry = _ensure_entry(species)
        _add_source(entry, "conditions")
        _add_role(entry, "acid")
        if "starting_materials" not in entry["sources"]:
            _add_tag(entry, "condition_additive")
        _add_tag(entry, "eligible_now")

    for species in base_supports:
        entry = _ensure_entry(species)
        _add_source(entry, "conditions")
        _add_role(entry, "base")
        if "starting_materials" not in entry["sources"]:
            _add_tag(entry, "condition_additive")
        _add_tag(entry, "eligible_now")

    for species in canonical_missing_reactants:
        entry = _ensure_entry(species)
        _add_source(entry, "missing_reactants")
        if species in acid_supports:
            _add_role(entry, "acid")
        elif species in base_supports:
            _add_role(entry, "base")
        elif _is_counterion_like_species(species):
            _add_role(entry, "counterion")
        else:
            _add_role(entry, "coreactant")
        if species in canonical_products:
            _add_role(entry, "spectator")
            _add_tag(entry, "persistent")
        else:
            _add_tag(entry, "consumed_on_use")
        _add_tag(entry, "eligible_now")

    for species in canonical_missing_products:
        entry = _ensure_entry(species)
        _add_source(entry, "missing_products")
        _add_role(entry, "byproduct")
        _add_tag(entry, "forbidden_until_generated")

    persistent_species = _unique_species(
        entry["species"]
        for entry in entries
        if "persistent" in entry["tags"] or "catalyst" in entry["roles"] or "spectator" in entry["roles"]
    )
    spectator_species = _unique_species(
        entry["species"] for entry in entries if "spectator" in entry["roles"]
    )
    counterion_species = _unique_species(
        entry["species"] for entry in entries if "counterion" in entry["roles"]
    )
    eligible_reactants = _unique_species(
        canonical_starting + canonical_missing_reactants + acid_supports + base_supports
    )
    allowed_generated_species = _unique_species(canonical_missing_products)
    forbidden_new_species: List[str] = []
    conjugate_pairs: List[Dict[str, str]] = []
    if env == "acidic":
        forbidden_new_species = _unique_species([hydroxide])
        conjugate_pairs.append({"left": hydronium, "right": water, "role": "proton_shuttle"})
        allowed_generated_species = _unique_species(allowed_generated_species + [water])
    elif env == "basic":
        forbidden_new_species = _unique_species([hydronium])
        conjugate_pairs.append({"left": hydroxide, "right": water, "role": "proton_shuttle"})
        allowed_generated_species = _unique_species(allowed_generated_species + [water])

    return {
        "species_registry": entries,
        "proposal_constraints": {
            "registry_version": "v1",
            "environment": env,
            "eligible_reactants": eligible_reactants,
            "persistent_species": persistent_species,
            "spectator_species": spectator_species,
            "counterion_species": counterion_species,
            "condition_support_species": _unique_species(acid_supports + base_supports),
            "allowed_generated_species": allowed_generated_species,
            "forbidden_new_species": forbidden_new_species,
            "canonical_byproducts": canonical_missing_products,
            "conjugate_pairs": conjugate_pairs,
            "roles_by_species": {
                str(entry["species"]): list(entry["roles"])
                for entry in entries
                if entry.get("species")
            },
        },
        "participant_summary": {
            "starting_materials": canonical_starting,
            "products": canonical_products,
            "missing_reactants": canonical_missing_reactants,
            "missing_products": canonical_missing_products,
        },
    }


@dataclass(frozen=True)
class ToolDescriptor:
    """Simple local descriptor for runtime tool registration."""

    name: str
    description: str
    func: Any


def _functional_group_analysis_enabled(harness_enabled: Optional[bool] = None) -> bool:
    """Return True when functional-group context should be injected into LLM prompts.

    Source of truth is the harness ``functional_groups`` module's ``enabled``
    state, threaded through by callers as ``harness_enabled`` (wired from
    ``RunConfig.functional_groups_enabled`` via the harness module's
    ``config_gate: functional_groups_enabled``). ``MECHANISTIC_FUNCTIONAL_GROUPS_ENABLED``
    remains available as an explicit override in either direction (e.g. for
    standalone tool use or tests) but is no longer required to enable this
    behavior.
    """

    raw = os.getenv("MECHANISTIC_FUNCTIONAL_GROUPS_ENABLED")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if harness_enabled is not None:
        return bool(harness_enabled)
    return True


class ToolRuntimeError(RuntimeError):
    """Raised when a tool cannot execute due to missing optional dependencies."""


def _supports_temperature_parameter(model_name: Optional[str]) -> bool:
    """Return True when the OpenAI model accepts an explicit temperature override."""

    if not model_name:
        return True
    return "gpt-5" not in model_name.lower()


def _apply_reasoning_kwargs(
    llm_kwargs: Dict[str, Any],
    model_name: Optional[str],
    reasoning_level: Optional[str],
) -> None:
    if not model_name or not reasoning_level:
        return
    payload = build_reasoning_payload(model_name, reasoning_level)
    if not payload:
        return
    model_kwargs = dict(llm_kwargs.get("model_kwargs", {}))
    model_kwargs.update(payload)
    llm_kwargs["model_kwargs"] = model_kwargs


def _apply_output_token_cap(
    llm_kwargs: Dict[str, Any],
    model_name: Optional[str],
) -> None:
    """Apply conservative output token caps to avoid provider default overshoot."""
    if not model_name:
        return
    model_kwargs = dict(llm_kwargs.get("model_kwargs", {}))
    if "max_tokens" in model_kwargs or "max_output_tokens" in model_kwargs:
        return
    if is_openrouter_model(model_name):
        model_kwargs["max_tokens"] = max(
            512,
            int(os.getenv("MECHANISTIC_OPENROUTER_MAX_TOKENS", "12000")),
        )
    elif model_name.lower().startswith("gpt-4o"):
        model_kwargs["max_tokens"] = max(
            512,
            int(os.getenv("MECHANISTIC_GPT4O_MAX_TOKENS", "8192")),
        )
    if model_kwargs:
        llm_kwargs["model_kwargs"] = model_kwargs


def _require_rdkit() -> None:
    if Chem is None or Descriptors is None or rdMolDescriptors is None:
        raise ToolRuntimeError(
            "RDKit is required for this tool. Install `rdkit-pypi` (or conda rdkit)."
        )


_MECH_FORMAT_GUIDANCE = (
    "Append CXSMILES/SMIRKS with a '|mech:v1;...|' block using explicit move sources: "
    "'lp:a>b' for lone-pair attack, 'pi:a-b>c' for pi-bond donation, and "
    "'sigma:a-b>c' for sigma-bond attack. For fishhooks use radical sources 'rad:a>b', "
    "bond sources 'pi:a-b>c:e1'/'sigma:a-b>c:e1', or atom-to-atom SET 'et:a>b'. "
    "radical and electron_transfer moves carry electrons=1; lone_pair carries 2. "
    "Bond fishhooks carry 1. Map transferred hydrogens explicitly and include every electron."
)


_MECH_EXAMPLE = (
    "[CH3:1][CH2:2][Br:3].[Cl-:4]>>[CH3:1][CH2:2][Cl:4].[Br-:3] "
    "|mech:v1;lp:4>2;sigma:2-3>3|"
)


class BondElectronFormatError(ValueError):
    """Raised when bond-electron metadata cannot be parsed."""


@dataclass(frozen=True)
class BondElectronDelta:
    map_i: int
    map_j: int
    delta: int

    @property
    def entry_type(self) -> Literal["bond", "lone_pair"]:
        return "lone_pair" if self.map_i == self.map_j else "bond"

    def as_dict(self) -> Dict[str, object]:
        return {
            "map_i": self.map_i,
            "map_j": self.map_j,
            "pair": f"{self.map_i}-{self.map_j}",
            "delta": self.delta,
            "type": self.entry_type,
        }


def _parse_dbe_entries_python(entries: str, *, enforce_conservation: bool = True) -> List[BondElectronDelta]:
    if not entries:
        raise BondElectronFormatError("dbe metadata block is empty")
    parsed: List[BondElectronDelta] = []
    total_delta = 0
    for token in entries.split(";"):
        candidate = token.strip()
        if not candidate:
            continue
        if ":" not in candidate:
            raise BondElectronFormatError(f"Entry '{candidate}' is missing the ':' separator")
        pair_part, delta_part = candidate.split(":", 1)
        if "-" not in pair_part:
            raise BondElectronFormatError(f"Entry '{candidate}' must include a pair in the form mapI-mapJ")
        i_part, j_part = pair_part.strip().split("-", 1)
        if not re.fullmatch(r"\d+", i_part) or not re.fullmatch(r"\d+", j_part):
            raise BondElectronFormatError(f"Entry '{candidate}' must reference numeric atom-map indices")
        try:
            delta_value = int(delta_part.strip())
        except ValueError as exc:
            raise BondElectronFormatError(f"Entry '{candidate}' has a non-integer delta") from exc
        parsed.append(BondElectronDelta(map_i=int(i_part), map_j=int(j_part), delta=delta_value))
        total_delta += delta_value
    if not parsed:
        raise BondElectronFormatError("dbe metadata block did not contain any entries")
    if enforce_conservation and total_delta != 0:
        raise BondElectronFormatError(f"Bond-electron deltas must sum to zero (observed {total_delta}).")
    return parsed


def _parse_dbe_entries(
    entries: str,
    *,
    enforce_conservation: bool = True,
    backend_config: Any = None,
) -> List[BondElectronDelta]:
    """Parse DBE entries through chemistry backend with Python fallback."""

    def _python_path() -> List[BondElectronDelta]:
        return _parse_dbe_entries_python(entries, enforce_conservation=enforce_conservation)

    def _python_signature(values: List[BondElectronDelta]) -> Tuple[Any, ...]:
        rows = tuple((item.map_i, item.map_j, item.delta) for item in values)
        return rows

    def _cli_signature(output: Dict[str, Any]) -> Tuple[Any, ...]:
        checks = output.get("checks")
        if not isinstance(checks, list):
            return tuple()
        for check in checks:
            if not isinstance(check, dict):
                continue
            if str(check.get("name") or "") != "dbe_metadata":
                continue
            details = check.get("details")
            if not isinstance(details, dict):
                continue
            entries_payload = details.get("entries")
            if not isinstance(entries_payload, list):
                continue
            rows: List[Tuple[int, int, int]] = []
            for item in entries_payload:
                if not isinstance(item, dict):
                    continue
                try:
                    rows.append((int(item.get("map_i")), int(item.get("map_j")), int(item.get("delta"))))
                except Exception:
                    continue
            rows.sort()
            return tuple(rows)
        return tuple()

    def _cli_to_result(output: Dict[str, Any]) -> List[BondElectronDelta]:
        if not bool(output.get("overall_pass")):
            failed = output.get("failed_checks")
            if isinstance(failed, list) and failed:
                first = failed[0] if isinstance(failed[0], dict) else {}
                if isinstance(first, dict):
                    message = str(first.get("message") or output.get("summary") or "DBE parse failed")
                    raise BondElectronFormatError(message)
            raise BondElectronFormatError(str(output.get("summary") or "DBE parse failed"))

        checks = output.get("checks")
        if not isinstance(checks, list):
            raise BondElectronFormatError("DBE parse failed: missing checks payload")
        for check in checks:
            if not isinstance(check, dict):
                continue
            if str(check.get("name") or "") != "dbe_metadata":
                continue
            details = check.get("details")
            if not isinstance(details, dict):
                continue
            entries_payload = details.get("entries")
            if not isinstance(entries_payload, list):
                continue
            parsed: List[BondElectronDelta] = []
            for item in entries_payload:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed.append(
                        BondElectronDelta(
                            map_i=int(item.get("map_i")),
                            map_j=int(item.get("map_j")),
                            delta=int(item.get("delta")),
                        )
                    )
                except Exception as exc:
                    raise BondElectronFormatError(f"Invalid DBE entry payload: {item}") from exc
            if parsed:
                return parsed
        raise BondElectronFormatError("DBE parse failed: no parsed entries returned")

    result, _backend_meta = execute_chemistry_check(
        mode="dbe",
        payload={"dbe": str(entries or ""), "strict": bool(enforce_conservation)},
        config=backend_config,
        python_callable=_python_path,
        cli_to_result=_cli_to_result,
        python_signature=_python_signature,
        cli_signature=_cli_signature,
    )
    return result


def _extract_dbe_or_infer(expression: str, *, electron_pushes: Any) -> Tuple[str, List[BondElectronDelta], Dict[str, Any]]:
    core, metadata = split_cxsmiles_metadata(expression)
    details: Dict[str, Any] = {"raw": str(expression or "").strip(), "core": core, "metadata": metadata}
    dbe_entry = next((item for item in metadata if item.lower().startswith("dbe:")), None)
    if dbe_entry is not None:
        value = dbe_entry.split(":", 1)[1].strip() if ":" in dbe_entry else ""
        details["dbe"] = value
        try:
            deltas = _parse_dbe_entries(value)
            details["total_delta"] = sum(delta.delta for delta in deltas)
            details["source"] = "reaction_smirks"
            return core, deltas, details
        except BondElectronFormatError as exc:
            details["error"] = str(exc)
            try:
                deltas = _parse_dbe_entries(value, enforce_conservation=False)
                details["total_delta"] = sum(delta.delta for delta in deltas)
            except BondElectronFormatError:
                deltas = []
            return core, deltas, details
    inferred = synthesize_dbe_entries(electron_pushes)
    if inferred:
        details["dbe"] = inferred
        details["source"] = "inferred_from_electron_pushes"
        deltas = _parse_dbe_entries(inferred)
        details["total_delta"] = sum(delta.delta for delta in deltas)
        return core, deltas, details
    details["error"] = "Missing dbe metadata block and unable to infer one from electron_pushes"
    return core, [], details


@dataclass
class MoleculeReport:
    smiles: str
    formula: str
    mol_weight: float
    heavy_atom_count: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "smiles": self.smiles,
            "formula": self.formula,
            "molecular_weight": round(self.mol_weight, 4),
            "heavy_atom_count": self.heavy_atom_count,
        }


def _mol_from_smiles(smiles: str):
    _require_rdkit()
    candidate = str(smiles or "").strip()
    if not candidate:
        raise ToolRuntimeError("Invalid SMILES string: empty input")
    # repair-smiles (and RDKit's own writer) emits CXSMILES for radicals and dative/coordinate
    # bonds, e.g. "[CH3] |^1:0|" or "[OH-][Zn+2] |C:0.0|". Judge the SMILES part only; RDKit
    # parses the "|...|" extension itself (radical counts, coordinate bonds).
    core = candidate.split(" |", 1)[0].strip() if candidate.endswith("|") and " |" in candidate else candidate
    if not _looks_like_smiles(core):
        raise ToolRuntimeError(f"Invalid SMILES string: {candidate}")
    mol = Chem.MolFromSmiles(candidate)
    if mol is None:
        raise ToolRuntimeError(f"Invalid SMILES string: {candidate}")
    return mol


def _atom_counter(smiles_list: Iterable[str]) -> Counter:
    counts: Counter = Counter()
    for smiles in smiles_list:
        mol = _mol_from_smiles(smiles)
        for atom in mol.GetAtoms():
            counts[atom.GetSymbol()] += 1
    return counts


def _heavy_atom_counter(smiles_list: Iterable[str]) -> Counter:
    """Count heavy atoms only (atomic number > 1).

    Every hydrogen is excluded, explicit or implicit, bare or bonded: a lone
    ``[H+]`` (or ``[H-]``, ``[H][H]``) is an explicit H atom while the same proton
    once bonded becomes implicit, so counting explicit H atoms only makes a
    correct protonation look like a lost hydrogen. This matches the
    ``rdkit-agent check`` mechanism-step atom balance, which also counts heavy
    atoms only. Hydrogen bookkeeping is the mechanism audit's job.
    """
    counts: Counter = Counter()
    for smiles in smiles_list:
        mol = _mol_from_smiles(smiles)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() > 1:
                counts[atom.GetSymbol()] += 1
    return counts


def _atom_counter_with_hydrogens(smiles_list: Iterable[str]) -> Counter:
    """Count all atoms including hydrogens for proper stoichiometry."""
    counts: Counter = Counter()
    for smiles in smiles_list:
        mol = _mol_from_smiles(smiles)
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            counts[symbol] += 1
            # Add hydrogens attached to this atom
            hydrogen_count = atom.GetTotalNumHs()
            if hydrogen_count > 0:
                counts['H'] += hydrogen_count
    return counts


def _molecule_report(smiles: str) -> MoleculeReport:
    mol = _mol_from_smiles(smiles)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    weight = Descriptors.MolWt(mol)
    heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    return MoleculeReport(smiles=smiles, formula=formula, mol_weight=weight, heavy_atom_count=heavy)


def _strip_atom_mappings(mol: Any) -> Any:
    """Return a copy of the molecule without per-atom map annotations."""

    if Chem is None:
        return mol

    cleaned = Chem.Mol(mol)
    for atom in cleaned.GetAtoms():
        if atom.GetAtomMapNum():
            atom.SetAtomMapNum(0)
        if atom.HasProp("molAtomMapNumber"):
            atom.ClearProp("molAtomMapNumber")
        if atom.HasProp("_MolFileAtomMapNumber"):
            atom.ClearProp("_MolFileAtomMapNumber")

    for prop_name in ("molAtomMapNumber", "_MolFileAtomMapNumber"):
        if cleaned.HasProp(prop_name):
            cleaned.ClearProp(prop_name)

    return cleaned


def _mol_to_extended_smiles(
    mol: Any,
    *,
    canonical: bool = True,
    strip_atom_maps: bool = True,
) -> str:
    """Serialise an RDKit molecule, removing atom map annotations for readability."""

    _require_rdkit()
    export_mol = _strip_atom_mappings(mol) if strip_atom_maps else mol
    if rdmolfiles is not None and hasattr(rdmolfiles, "MolToCXSmiles"):
        try:
            return rdmolfiles.MolToCXSmiles(export_mol, canonical=canonical)
        except TypeError:
            # Older RDKit versions do not accept the canonical keyword.
            return rdmolfiles.MolToCXSmiles(export_mol)
    return Chem.MolToSmiles(export_mol, canonical=canonical)


def _mol_to_extended_smarts(mol: Any) -> str:
    """Serialise an RDKit molecule to SMARTS, preserving extended annotations."""

    _require_rdkit()
    if rdmolfiles is not None and hasattr(rdmolfiles, "MolToCXSmarts"):
        try:
            return rdmolfiles.MolToCXSmarts(mol)
        except TypeError:
            return rdmolfiles.MolToCXSmarts(mol)
    return Chem.MolToSmarts(mol)


def _serialise(data: Dict[str, object]) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


def _build_missing_reagent_suggestions(delta: Counter) -> List[str]:
    """Heuristic suggestions for reagents that could supply missing atoms."""
    if not delta:
        return []

    suggestions: List[str] = []
    elems = {el for el, amount in delta.items() if amount > 0}
    if "O" in elems and "H" in elems:
        suggestions.append("H2O")
        elems.discard("O")
        elems.discard("H")
    if "O" in elems:
        suggestions.append("O2")
        elems.discard("O")
    if "H" in elems:
        suggestions.append("H2")
        elems.discard("H")
    for halogen in {"Cl", "Br", "I", "F"}.intersection(elems):
        suggestions.append(f"{halogen}2")
        elems.discard(halogen)
    if "C" in elems and "O" in delta and delta["O"] > 0 and delta["C"] <= delta["O"]:
        suggestions.append("CO2")
        elems.discard("C")
    suggestions.extend(sorted(elems))
    return suggestions


def _build_missing_product_suggestions(surplus: Counter) -> List[str]:
    """Heuristic suggestions for potential missing products from surplus atoms."""
    if not surplus:
        return []

    suggestions: List[str] = []
    elems = {el for el, amount in surplus.items() if amount > 0}
    
    # Common byproducts and side products
    if "H" in elems and "O" in elems:
        suggestions.append("H2O")
        elems.discard("H")
        elems.discard("O")
    if "H" in elems:
        suggestions.append("H2")
        elems.discard("H")
    if "O" in elems:
        suggestions.append("O2")
        elems.discard("O")
    for halogen in {"Cl", "Br", "I", "F"}.intersection(elems):
        suggestions.append(f"{halogen}2")
        elems.discard(halogen)
    if "C" in elems and "O" in elems:
        suggestions.append("CO2")
        elems.discard("C")
        elems.discard("O")
    if "N" in elems and "H" in elems:
        suggestions.append("NH3")
        elems.discard("N")
        elems.discard("H")
    
    # Add remaining elements as potential simple products
    suggestions.extend(sorted(elems))
    return suggestions


def _normalise_counter(counter: Optional[Mapping[str, Any]]) -> Dict[str, int]:
    """Return a dictionary with canonical ordering and integer values."""

    normalised: Dict[str, int] = {}
    if not counter:
        return normalised

    for element, amount in counter.items():
        try:
            value = int(amount)
        except Exception:
            continue
        if value:
            normalised[str(element)] = value
    return dict(sorted(normalised.items()))


def _analyse_balance_rdkit_data(
    starting_materials: Sequence[str], products: Sequence[str]
) -> Dict[str, Any]:
    """Return RDKit-based stoichiometry analysis for reactants and products."""

    start_counts = _atom_counter(starting_materials)
    product_counts = _atom_counter(products)

    deficit: Counter[str] = Counter()
    surplus: Counter[str] = Counter()

    for element in set(start_counts) | set(product_counts):
        start_total = start_counts.get(element, 0)
        product_total = product_counts.get(element, 0)
        if start_total > product_total:
            deficit[element] = start_total - product_total
        elif product_total > start_total:
            surplus[element] = product_total - start_total

    balanced = not deficit and not surplus

    return {
        "balanced": balanced,
        "deficit": dict(deficit),
        "surplus": dict(surplus),
        "starting_materials": [r.as_dict() for r in map(_molecule_report, starting_materials)],
        "products": [r.as_dict() for r in map(_molecule_report, products)],
        "reactant_counts": dict(sorted(start_counts.items())),
        "product_counts": dict(sorted(product_counts.items())),
    }


def analyse_balance(starting_materials: List[str], products: List[str]) -> str:
    """Assess atom balance using the deterministic RDKit analysis."""

    rdkit_result = _analyse_balance_rdkit_data(starting_materials, products)
    payload: Dict[str, Any] = {
        "mode": "rdkit",
        "rdkit": rdkit_result,
    }
    return _serialise(payload)


def attempt_atom_mapping(
    starting_materials: List[str],
    products: List[str],
    *,
    functional_groups_enabled: Optional[bool] = None,
) -> str:
    """Use an LLM to propose atom-to-atom mappings between reactants and products."""

    start_counts = _atom_counter(starting_materials)
    product_counts = _atom_counter(products)

    deficit: Dict[str, int] = {}
    surplus: Dict[str, int] = {}
    for element in set(start_counts) | set(product_counts):
        start_total = start_counts.get(element, 0)
        product_total = product_counts.get(element, 0)
        if start_total > product_total:
            deficit[element] = start_total - product_total
        elif product_total > start_total:
            surplus[element] = product_total - start_total

    stoichiometry = {
        "reactants": dict(sorted(start_counts.items())),
        "products": dict(sorted(product_counts.items())),
    }

    def _format_counts(counter: Dict[str, int]) -> str:
        if not counter:
            return "none"
        return ", ".join(f"{element}: {amount}" for element, amount in sorted(counter.items()))

    fg_enabled = _functional_group_analysis_enabled(functional_groups_enabled)
    functional_groups_start: Dict[str, Dict[str, int]] = {}
    functional_groups_products: Dict[str, Dict[str, int]] = {}
    start_source = "functional group analysis disabled"
    product_source = "functional group analysis disabled"

    if fg_enabled:
        functional_groups_start, start_source = _retrieve_functional_group_context(starting_materials)
        functional_groups_products, product_source = _retrieve_functional_group_context(products)

        def _format_functional_group_summary(summary: Dict[str, Dict[str, int]]) -> str:
            lines: List[str] = []
            for smiles, groups in summary.items():
                reactive_groups = [
                    f"{label} (×{count})" if count > 1 else label
                    for label, count in sorted(groups.items())
                    if count > 0
                ]
                if reactive_groups:
                    lines.append(f"    - {smiles}: {', '.join(reactive_groups)}")
                else:
                    lines.append(f"    - {smiles}: none detected")
            return "\n".join(lines) if lines else "    - none"

        functional_group_section = (
            "Functional group analysis (reactive sites) for context:\n"
            f"  Starting materials ({start_source}):\n{_format_functional_group_summary(functional_groups_start)}\n"
            f"  Products ({product_source}):\n{_format_functional_group_summary(functional_groups_products)}\n"
        )
    else:
        functional_group_section = ""
    functional_group_transformation = classify_functional_group_transformation(starting_materials, products)
    functional_group_section += (
        "Functional-group transformation summary:\n"
        f"  - Label: {functional_group_transformation.get('label')}\n"
    )
    if functional_group_transformation.get("uncertainty_note"):
        functional_group_section += (
            f"  - Uncertainty: {functional_group_transformation.get('uncertainty_note')}\n"
        )

    mapping_model = _resolve_step_model("atom_mapping", "MECHANISTIC_ATOM_MAPPING_MODEL")

    system_prompt = (
        "You are an expert organic chemist performing atom-to-atom mapping. "
        "Use knowledge of common reaction types, prioritise changes at the most "
        "reactive functional groups, and assume saturated alkyl fragments are "
        "typically conserved. Consider molecular symmetry when assigning origins "
        "so equivalent atoms remain consistently labelled. Provide a best-effort "
        "mapping and explicitly highlight any uncertainty. When proposing reaction "
        "steps or example transformations, express them as CXSMILES or SMIRKS "
        "followed by the sparse delta bond-electron block using atom-map indices, "
        "e.g. "
        f"{_MECH_EXAMPLE}."
    )
    system_prompt = compose_system_prompt(
        call_name="attempt_atom_mapping",
        dynamic_system_prompt=system_prompt,
    )

    # Get missing reagent suggestions from previous analysis
    missing_reagent_info = ""
    try:
        # Check if missing reagent analysis was performed previously
        # This context would usually be available from prior runtime tool outputs
        missing_reagent_info = "\nNote: Consider that missing reagents may be involved in the reaction. "
        missing_reagent_info += "If atoms cannot be mapped from starting materials to products, "
        missing_reagent_info += "they may originate from missing reagents or form missing products."
    except:
        pass

    human_prompt = (
        "Provide a likely atom mapping between reactants and products.\n"
        f"Starting materials: {starting_materials}\n"
        f"Products: {products}\n"
        "Stoichiometry summary (atom counts):\n"
        f"  Reactants: {_format_counts(dict(sorted(start_counts.items())))}\n"
        f"  Products: {_format_counts(dict(sorted(product_counts.items())))}\n"
        f"  Missing atoms vs reactants: {_format_counts(deficit)}\n"
        f"  Excess atoms vs products: {_format_counts(surplus)}\n"
        f"{functional_group_section}"
        f"{missing_reagent_info}\n"
        "It is not certain that every product atom is accounted for. If you cannot "
        "map atoms with confidence, return null for the mapping and explain why.\n"
        "Consider that unmapped atoms may originate from missing reagents or form missing products.\n"
        "Label atoms using zero-based indices in the order implied by the canonical "
        "SMILES for each molecule.\n"
        "Return JSON with the following fields:\n"
        "  mapped_atoms: list|null — each item is {\"product_atom\": \"<product_smiles>#<index>\", "
        "\"source\": {\"molecule_index\": int, \"smiles\": str, \"atom_index\": int}, \"notes\": str}.\n"
        "  unmapped_atoms: list of strings describing atoms without confident assignments.\n"
        "  confidence: numeric confidence score between 0.0 and 1.0.\n"
        "  reasoning: brief explanation referencing reactive sites or symmetry considerations.\n"
        "  missing_reagent_considerations: optional notes about potential missing reagents or products.\n"
        "Always mention when symmetry or assumed spectator regions influenced the mapping.\n"
        "Include at least one example CXSMILES + '|mech:v1;...|' block if you recommend a mechanistic step to ensure downstream steps follow the required format."
    )
    few_shot_block = format_few_shot_block("attempt_atom_mapping")
    if few_shot_block:
        human_prompt += f"\n\n{few_shot_block}\n"

    llm_response: Optional[Dict[str, object]] = None
    raw_response: Optional[str] = None
    error: Optional[str] = None
    _atom_map_usage: Optional[Dict[str, int]] = None
    _use_forced_tools = adapter_supports_forced_tools(mapping_model)

    _mapping_user_key = _get_user_api_key_for_model(mapping_model)
    api_key = get_model_api_key(mapping_model, user_key=_mapping_user_key)
    if not api_key:
        provider_label = get_provider_label(mapping_model)
        error = f"{provider_label} API key not configured; unable to attempt atom mapping."
    else:
        try:
            llm_kwargs: Dict[str, Any] = {"model": mapping_model}
            if _supports_temperature_parameter(mapping_model):
                llm_kwargs["temperature"] = 0.0
            _apply_reasoning_kwargs(
                llm_kwargs,
                mapping_model,
                os.getenv("MECHANISTIC_ATOM_MAPPING_REASONING"),
            )
            _apply_output_token_cap(llm_kwargs, mapping_model)
            llm = get_chat_model(
                mapping_model,
                temperature=llm_kwargs.get("temperature"),
                model_kwargs=llm_kwargs.get("model_kwargs"),
                user_api_key=_mapping_user_key,
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": human_prompt},
            ]
            if _use_forced_tools:
                ai_message = llm.invoke(
                    messages,
                    tools=[ATOM_MAPPING_TOOL],
                    tool_choice=build_tool_choice("atom_mapping_result"),
                )
            else:
                ai_message = llm.invoke(messages)

            _atom_map_usage = getattr(ai_message, "usage", None)

            # Try to extract from forced tool call first.
            if _use_forced_tools and hasattr(ai_message, "tool_calls") and ai_message.tool_calls:
                try:
                    parsed_tc = json.loads(ai_message.tool_calls[0]["arguments"])
                    parsed_tc.pop("text", None)  # remove commentary field
                    llm_response = parsed_tc
                except (json.JSONDecodeError, KeyError, IndexError):
                    pass

            # Fall back to text parsing.
            if llm_response is None:
                raw_response = extract_text_content(ai_message)
                if raw_response:
                    try:
                        parsed = json.loads(raw_response)
                        if isinstance(parsed, dict):
                            llm_response = parsed
                    except json.JSONDecodeError:
                        pass
        except Exception as exc:  # pragma: no cover - network or API failures
            error = f"Atom mapping LLM call failed: {exc}"

    schema_validation: Optional[Dict[str, str]] = None
    if isinstance(llm_response, dict):
        try:
            validated_mapping = AtomMappingPayload.model_validate(llm_response)
            llm_response = validated_mapping.model_dump(exclude_none=True)
            schema_validation = {"status": "ok", "validator": "AtomMappingPayload"}
        except ValidationError as exc:
            schema_validation = {
                "status": "fallback",
                "validator": "AtomMappingPayload",
                "error": _summarise_validation_error(exc),
            }

    payload: Dict[str, object] = {
        "stoichiometry": stoichiometry,
        "deficit": deficit,
        "surplus": surplus,
        "mapping_model": mapping_model,
        "tool_calling_used": _use_forced_tools,
        "guidance": "Mappings use zero-based atom indices; treat spectator regions as conserved.",
    }
    payload["functional_groups"] = {
        "starting_materials": functional_groups_start,
        "products": functional_groups_products,
    }
    payload["functional_group_context"] = {
        "starting_materials": {"source": start_source},
        "products": {"source": product_source},
    }
    payload["functional_group_transformation"] = functional_group_transformation
    if llm_response is not None:
        payload["llm_response"] = llm_response
    if schema_validation:
        payload["schema_validation"] = schema_validation
    if raw_response is not None and llm_response is None:
        payload["raw_response"] = raw_response
    if error is not None:
        payload["error"] = error

    payload["bond_electron_guidance"] = {
        "format": _MECH_FORMAT_GUIDANCE,
        "example": _MECH_EXAMPLE,
    }
    if _atom_map_usage:
        payload["_llm_usage"] = _atom_map_usage

    return _serialise(payload)


# ---------------------------------------------------------------------------
# Deterministic atom-mapping validation via rdkit-agent atom-map check
# ---------------------------------------------------------------------------

def _classify_rdkit_cli_failure(trace: Dict[str, Any]) -> Optional[str]:
    """Map a failed ``_run_rdkit_cli_command`` trace to an error code.

    Returns ``None`` when the tool never executed (not installed, subprocess
    could not start, or timed out). Any other failure means the tool ran and
    rejected or could not process our input, which must be reported, not
    treated as "unavailable".
    """
    if "returncode" not in trace:
        return None
    returncode = trace.get("returncode")
    if returncode == 2:
        return "rdkit_cli_rejected_input"
    if returncode == 3:
        return "rdkit_cli_error"
    if "output" not in trace:
        return "rdkit_cli_unparseable_output"
    return "rdkit_cli_error"


def validate_atom_mapping_via_rdkit(
    *,
    starting_materials: List[str],
    products: List[str],
    mapped_atoms: Optional[List[Dict[str, Any]]],
    backend_config: Any = None,
) -> Optional["StepValidationResult"]:
    """Validate LLM-produced atom-map pairs deterministically.

    Two checks are produced:

    * ``atom_map_pairs_resolved`` (Python/RDKit): every ``mapped_atoms`` pair
      must name a real atom on both sides with matching element and no atom
      used twice. :func:`render_global_mapping` applies fresh map numbers to
      the pairs that resolve and drops the rest; any dropped pair fails.
    * ``atom_map_check`` (``rdkit-agent atom-map check``): the rendered mapped
      SMIRKS must parse (``valid``) and carry the same map numbers on both
      sides (``balanced``).

    Returns ``None`` only when rdkit-agent could not be executed at all (not
    installed, not resolvable, or timed out); that case is logged at WARNING.
    A CLI that runs but rejects the invocation (exit 2/3, non-JSON output, or
    an unexpected response shape) is reported as a *failed* check with an
    ``error_code`` and logged at ERROR, so a malformed call can never pass as
    "validated".
    """
    from .core.global_mapping_context import render_global_mapping
    from .core.types import StepValidationCheck, StepValidationResult

    if not mapped_atoms:
        return StepValidationResult(checks=[
            StepValidationCheck(
                name="atom_map_check",
                passed=True,
                details={"skipped": True, "reason": "no_mapped_atoms_provided"},
            )
        ])

    rendered = render_global_mapping(starting_materials, products, mapped_atoms)
    pairs_total = len(mapped_atoms)
    pairs_used = int(rendered.get("pairs_used") or 0)
    pairs_dropped = int(rendered.get("pairs_dropped") or 0)
    pairs_details: Dict[str, Any] = {
        "pairs_total": pairs_total,
        "pairs_used": pairs_used,
        "pairs_dropped": pairs_dropped,
    }
    pairs_ok = pairs_dropped == 0 and pairs_used > 0
    if not pairs_ok:
        pairs_details["error_code"] = "unresolvable_mapping_pairs"
        pairs_details["message"] = (
            f"{pairs_dropped} of {pairs_total} mapped_atoms pairs could not be resolved "
            "(unknown species, out-of-range index, element mismatch, or atom used twice)"
        )
    checks: List[StepValidationCheck] = [
        StepValidationCheck(name="atom_map_pairs_resolved", passed=pairs_ok, details=pairs_details),
    ]
    if pairs_used == 0:
        return StepValidationResult(checks=checks)

    mapped_smirks = (
        ".".join(rendered["mapped_starting_materials"])
        + ">>"
        + ".".join(rendered["mapped_products"])
    )
    trace = _run_rdkit_cli_command(
        command="atom-map",
        subcommand="check",
        args={"smirks": mapped_smirks},
        backend_config=backend_config,
    )

    if trace.get("status") != "ok":
        error_code = _classify_rdkit_cli_failure(trace)
        if error_code is None:
            logger.warning(
                "rdkit-agent atom-map check unavailable; atom-map validation skipped (%s)",
                trace.get("error") or trace.get("resolution_reason") or "unknown reason",
            )
            return None
        logger.error(
            "rdkit-agent atom-map check rejected invocation (%s, returncode=%s): %s",
            error_code,
            trace.get("returncode"),
            trace.get("error"),
        )
        checks.append(StepValidationCheck(
            name="atom_map_check",
            passed=False,
            details={
                "error_code": error_code,
                "returncode": trace.get("returncode"),
                "error": str(trace.get("error") or ""),
                "invocation": trace.get("invocation"),
                "mapped_smirks": mapped_smirks,
            },
        ))
        return StepValidationResult(checks=checks)

    output = trace.get("output") or {}
    valid = output.get("valid")
    balanced = output.get("balanced")
    if not isinstance(valid, bool) or not isinstance(balanced, bool):
        logger.error(
            "rdkit-agent atom-map check returned an unexpected response shape: %s",
            sorted(output.keys()) if isinstance(output, dict) else type(output).__name__,
        )
        checks.append(StepValidationCheck(
            name="atom_map_check",
            passed=False,
            details={
                "error_code": "rdkit_cli_unexpected_response",
                "response_keys": sorted(output.keys()) if isinstance(output, dict) else [],
                "mapped_smirks": mapped_smirks,
            },
        ))
        return StepValidationResult(checks=checks)

    checks.append(StepValidationCheck(
        name="atom_map_check",
        passed=valid and balanced,
        details={
            "valid": valid,
            "balanced": balanced,
            "mapped_smirks": mapped_smirks,
            "mapped_atoms": output.get("mapped_atoms"),
            "unmapped_atoms": output.get("unmapped_atoms"),
            "map_numbers_only_in_reactants": list(output.get("map_numbers_only_in_reactants") or [])[:20],
            "map_numbers_only_in_products": list(output.get("map_numbers_only_in_products") or [])[:20],
        },
    ))
    return StepValidationResult(checks=checks)


def _looks_like_smiles(s: str) -> bool:
    """Return True if *s* could plausibly be a SMILES string.

    Rejects plain English words regardless of capitalisation or trailing
    sentence punctuation (e.g. ``"group."``, ``"The"``, ``"classification"``).

    Key discriminators
    ------------------
    * Sentence-end punctuation (``.``, ``,``, ``;``, ``:`` etc.) stripped from
      both ends before testing — a leading/trailing ``.`` is never valid SMILES
      (the SMILES ``.`` separator must be *between* two components).
    * After stripping, if the core is purely alphabetic with **two or more
      consecutive lowercase letters** it is an English word, not a SMILES token.
      Valid unbracketed SMILES element symbols have at most one lowercase letter
      after an uppercase (``Cl``, ``Br``, ``Si`` …).
    * Any remaining non-alphabetic character (digit, bracket, ``=``, ``#`` …)
      signals a SMILES candidate and is allowed through.
    """
    import re

    if not s:
        return False

    core = s.strip().strip(".,;:!?")
    if not core or " " in core:
        return False

    lowered = core.lower()
    descriptor_tokens = {
        "acid",
        "acidic",
        "base",
        "basic",
        "neutral",
        "catalyst",
        "catalyzed",
        "catalysed",
        "reagent",
        "reactant",
        "product",
        "intermediate",
        "mechanism",
        "step",
    }
    if lowered in descriptor_tokens:
        return False

    # Reject pericyclic reaction notation like [4+2], [2+2], [3+3].
    # These are electron-count descriptors, never valid SMILES.
    if re.fullmatch(r"\[\d+\+\d+\]", core):
        return False

    # Reject parenthesised descriptive words like (diene), (dienophile), (solvent).
    # Real SMILES branch groups in parentheses contain atoms/bonds, not long English words.
    _inner_word = re.fullmatch(r"\(([A-Za-z]{4,})\)", core)
    if _inner_word and re.search(r"[a-z]{2,}", _inner_word.group(1)):
        return False

    # Reject natural-language hyphenated words such as "acid-catalyzed".
    if re.fullmatch(r"[A-Za-z-]+", core) and "-" in core and re.search(r"[a-z]{2,}", core):
        return False

    # Pure English words are not SMILES.
    if re.fullmatch(r"[A-Za-z]+", core) and re.search(r"[a-z]{2,}", core):
        return False

    # Structural punctuation/digits strongly indicate SMILES-like syntax.
    if re.search(r"[\d\[\]()=#@\\/\.:%*+]", core):
        return True

    # Allow explicit single bonds only when they connect plausible element tokens.
    if "-" in core:
        return bool(re.fullmatch(r"(?:[A-Z][a-z]?)(?:-(?:[A-Z][a-z]?))+", core))

    # Remaining alphabetic forms are plausible only if they don't look like words.
    return not bool(re.search(r"[a-z]{2,}", core))


def _clean_smiles_string(smiles: str) -> str:
    """Clean SMILES string by removing extra whitespace and common artifacts."""
    if not isinstance(smiles, str):
        return str(smiles)
    
    # Remove leading/trailing whitespace
    cleaned = smiles.strip()
    
    # Keep only the first line/token to avoid trailing explanations.
    lines = cleaned.split('\n')
    if lines:
        cleaned = lines[0].strip()
    if " " in cleaned:
        cleaned = cleaned.split(" ", 1)[0].strip()
    
    # Remove common artifacts that might be included
    cleaned = cleaned.replace('"', '').replace("'", '')

    # Remove any trailing punctuation or explanations
    # Keep only alphanumeric characters, brackets, parentheses, and common SMILES symbols
    cleaned = re.sub(r'[^A-Za-z0-9\[\]()=#@+\-\\/\.:%*]', '', cleaned)

    # Apply known LLM SMILES corrections (e.g. [H2O] → O)
    corrected, _ = _apply_smiles_correction(cleaned)
    return corrected


def _normalise_charged_brackets(smiles: str) -> Optional[str]:
    """Reorder bracketed charge expressions so the charge appears at the end."""

    if "[" not in smiles or "]" not in smiles:
        return None

    import re

    pattern = re.compile(r"\[([^\]]+)\]")
    changed = False

    def _reorder(match: re.Match[str]) -> str:
        nonlocal changed
        content = match.group(1)
        if "+" not in content and "-" not in content:
            return match.group(0)

        trailing_digits = ""
        base_content = content
        digit_match = re.search(r"(\d+)$", base_content)
        if digit_match and any(ch in "+-" for ch in base_content[: digit_match.start()]):
            trailing_digits = digit_match.group(1)
            base_content = base_content[: digit_match.start()]

        signs = "".join(ch for ch in base_content if ch in "+-")
        if not signs:
            return match.group(0)

        atoms = "".join(ch for ch in base_content if ch not in "+-")
        if not atoms:
            atoms = base_content.replace("+", "").replace("-", "")

        normalized = f"{atoms}{signs}{trailing_digits}"
        if normalized == content:
            return match.group(0)

        changed = True
        return f"[{normalized}]"

    normalised_smiles = pattern.sub(_reorder, smiles)
    return normalised_smiles if changed else None


def _attempt_repair_smiles_via_rdkit_cli(smiles: str, *, backend_config: Any = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """Try `rdkit-agent repair-smiles` and return canonical output when available."""

    metadata: Dict[str, Any] = {
        "requested": True,
        "command": None,
        "available": False,
        "timeout_seconds": 5.0,
    }

    command_value = "rdkit-agent"
    timeout_value = 5.0
    if isinstance(backend_config, dict):
        command_value = str(backend_config.get("rdkit_cli_command") or command_value)
        try:
            timeout_value = float(backend_config.get("rdkit_cli_timeout_seconds") or timeout_value)
        except Exception:
            timeout_value = 5.0
    else:
        command_value = str(getattr(backend_config, "rdkit_cli_command", command_value) or command_value)
        try:
            timeout_value = float(getattr(backend_config, "rdkit_cli_timeout_seconds", timeout_value) or timeout_value)
        except Exception:
            timeout_value = 5.0

    timeout_value = max(0.5, timeout_value)
    metadata["command"] = command_value
    metadata["timeout_seconds"] = timeout_value

    cfg = ChemistryBackendConfig.from_config(
        {
            "chemistry_backend": "rdkit_cli",
            "rdkit_cli_command": command_value,
            "rdkit_cli_timeout_seconds": timeout_value,
        }
    )
    resolution = resolve_rdkit_cli_command(cfg)
    command_parts = list(resolution.command_parts or [])
    metadata["resolution_source"] = resolution.source
    metadata["resolution_warning"] = resolution.warning
    metadata["resolution_rejected"] = bool(resolution.rejected)
    metadata["resolution_reason"] = resolution.rejection_reason

    metadata["available"] = bool(command_parts)
    if not command_parts:
        if resolution.rejected:
            metadata["error"] = str(
                resolution.rejection_reason or "rdkit-agent command rejected by source policy"
            )
        else:
            metadata["error"] = "rdkit-agent command not found"
        return None, metadata

    payload = {"input": str(smiles or "")}
    cmd = command_parts + ["repair-smiles", "--json", json.dumps(payload)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_value,
            check=False,
        )
    except Exception as exc:
        metadata["error"] = f"repair-smiles subprocess failed: {exc}"
        return None, metadata

    metadata["returncode"] = proc.returncode
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if stderr:
        metadata["stderr"] = stderr
    if proc.returncode != 0 and not stdout:
        metadata["error"] = f"repair-smiles failed: {stderr or f'exit_code={proc.returncode}'}"
        return None, metadata

    parsed: Optional[Dict[str, Any]] = None
    if stdout:
        try:
            loaded = json.loads(stdout)
            if isinstance(loaded, dict):
                parsed = loaded
        except Exception as exc:
            metadata["error"] = f"repair-smiles emitted invalid JSON: {exc}"
            return None, metadata
    if not parsed:
        metadata["error"] = "repair-smiles returned no JSON object"
        return None, metadata

    metadata["response"] = parsed
    candidate = parsed.get("canonical_smiles") or parsed.get("repaired_smiles")
    if isinstance(candidate, str) and candidate.strip():
        metadata["used"] = True
        return candidate.strip(), metadata

    metadata["used"] = False
    metadata["error"] = str(parsed.get("error") or "repair-smiles produced no canonical output")
    return None, metadata


def _canonicalise_candidate_smiles_python(smiles: str, *, backend_config: Any = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """Try to validate a SMILES string, applying gentle normalisations and recovery when helpful."""

    details: Dict[str, Any] = {"raw": smiles}

    # Apply common LLM correction map before any other processing.
    corrected, was_corrected = _apply_smiles_correction(smiles)
    if was_corrected:
        details["correction_applied"] = True
        details["original_raw"] = smiles
        smiles = corrected

    base_cleaned = _clean_smiles_string(smiles)
    details["raw_cleaned"] = base_cleaned

    if not base_cleaned:
        details["error"] = "SMILES empty after cleaning"
        return None, details

    if not _looks_like_smiles(base_cleaned):
        details["precheck_error"] = f"Invalid SMILES string: {base_cleaned}"
        repaired, repair_meta = _attempt_repair_smiles_via_rdkit_cli(base_cleaned, backend_config=backend_config)
        details["repair_smiles"] = repair_meta
        if repaired:
            details["validated"] = True
            details["repair_smiles_applied"] = True
            details["validated_from"] = "rdkit_cli:repair-smiles"
            details["canonical"] = repaired
            return repaired, details
        details["error"] = details["precheck_error"]
        return None, details

    attempts: List[str] = [base_cleaned]
    normalized = _normalise_charged_brackets(base_cleaned)
    if normalized and normalized not in attempts:
        attempts.append(normalized)
        details["normalized"] = normalized
        details["normalization_applied"] = "reordered_charge"

    # Try SMILES recovery for common LLM errors
    from mechanistic_agent.smiles_utils import attempt_smiles_recovery
    recovered = attempt_smiles_recovery(base_cleaned)
    if recovered and recovered not in attempts:
        attempts.append(recovered)
        details["recovered"] = recovered
        details["recovery_applied"] = "common_fixes"

    last_error: Optional[str] = None

    for attempt in attempts:
        try:
            mol = _mol_from_smiles(attempt)
        except ToolRuntimeError as exc:
            last_error = str(exc)
            continue
        except Exception as exc:  # pragma: no cover - defensive
            last_error = str(exc)
            continue

        canonical = _mol_to_extended_smiles(mol, canonical=True)
        details["cleaned"] = attempt
        if attempt != base_cleaned:
            details["validated_from"] = attempt
        else:
            details["validated_from"] = attempt
        details["canonical"] = canonical
        details["validated"] = True
        return canonical, details

    details["cleaned"] = base_cleaned
    repaired, repair_meta = _attempt_repair_smiles_via_rdkit_cli(base_cleaned, backend_config=backend_config)
    details["repair_smiles"] = repair_meta
    if repaired:
        details["validated"] = True
        details["repair_smiles_applied"] = True
        details["validated_from"] = "rdkit_cli:repair-smiles"
        details["canonical"] = repaired
        return repaired, details
    if last_error:
        details["error"] = last_error
    else:
        details["error"] = "Unable to validate SMILES string"
    return None, details


def _canonicalise_candidate_smiles(smiles: str, *, backend_config: Any = None) -> Tuple[Optional[str], Dict[str, Any]]:
    """Validate/canonicalise SMILES via configured chemistry backend with fallback."""

    def _python_path() -> Tuple[Optional[str], Dict[str, Any]]:
        return _canonicalise_candidate_smiles_python(smiles, backend_config=backend_config)

    def _signature_from_python(result: Tuple[Optional[str], Dict[str, Any]]) -> Tuple[Any, ...]:
        canonical, details = result
        info = details if isinstance(details, dict) else {}
        return (
            bool(canonical),
            str(canonical or ""),
            str(info.get("error_code") or ""),
            str(info.get("error") or ""),
        )

    def _signature_from_cli(output: Dict[str, Any]) -> Tuple[Any, ...]:
        failed = tuple(sorted(str(x) for x in (output.get("failed_check_names") or [])))
        return (bool(output.get("overall_pass")), failed)

    def _cli_to_result(output: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
        cli_mode = str(output.get("mode") or "smiles")
        if cli_mode != "smiles":
            # rdkit-agent <= 0.1.1 declares its progress flags as minimist
            # booleans, so they default to false and `check {"smiles": ...}` is
            # routed to state-progress mode. Its verdict then answers a different
            # question (it fails every SMILES with
            # state_progress_unchanged_starting_materials), so it must not mark a
            # species invalid: validate with RDKit in-process instead.
            mismatch = {
                "expected": "smiles",
                "got": cli_mode,
                "failed_checks": list(output.get("failed_check_names") or []),
            }
            canonical_py, details_py = _canonicalise_candidate_smiles_python(smiles, backend_config=backend_config)
            details_py = dict(details_py or {})
            details_py["rdkit_cli_mode_mismatch"] = mismatch
            if canonical_py:
                return canonical_py, details_py
            # RDKit could not parse it either (e.g. dative-bond metal complexes the
            # Python cleaner mangles): fall back to repair-smiles on the raw input,
            # as before, but never report the misrouted check's error code.
            repaired, repair_meta = _attempt_repair_smiles_via_rdkit_cli(smiles, backend_config=backend_config)
            details_py["repair_smiles"] = repair_meta
            if repaired:
                details_py.pop("error", None)
                details_py.update(
                    {
                        "canonical": repaired,
                        "validated": True,
                        "validated_from": "rdkit_cli:repair-smiles",
                        "repair_smiles_applied": True,
                    }
                )
                return repaired, details_py
            details_py.setdefault("error", "Unable to validate SMILES string")
            return None, details_py
        details: Dict[str, Any] = {
            "raw": smiles,
            "backend": "rdkit_cli",
            "validated": bool(output.get("overall_pass")),
            "failed_checks": list(output.get("failed_check_names") or []),
            "fix_suggestions": list(output.get("fix_suggestions") or []),
        }
        diagnostics = output.get("diagnostics")
        if isinstance(diagnostics, dict):
            details["diagnostics"] = diagnostics

        canonical: Optional[str] = None
        for check in output.get("checks") or []:
            if not isinstance(check, dict):
                continue
            if str(check.get("name") or "") != "canonicalization":
                continue
            if not bool(check.get("pass")):
                continue
            check_details = check.get("details") if isinstance(check.get("details"), dict) else {}
            maybe_canonical = check.get("canonical_smiles") or check_details.get("canonical_smiles")
            if isinstance(maybe_canonical, str) and maybe_canonical.strip():
                canonical = maybe_canonical.strip()
                break

        if canonical is None and bool(output.get("overall_pass")):
            corrected = output.get("corrected_values")
            if isinstance(corrected, dict):
                for key in ("alias_correction", "artifact_strip", "charge_reorder", "bare_ion_bracketing"):
                    value = corrected.get(key)
                    if isinstance(value, str) and value.strip():
                        canonical = value.strip()
                        break

        if canonical is None and bool(output.get("overall_pass")):
            if isinstance(diagnostics, dict):
                for key in ("working_smiles", "hardened", "raw_cleaned"):
                    value = diagnostics.get(key)
                    if isinstance(value, str) and value.strip():
                        canonical = value.strip()
                        break

        if canonical:
            details["canonical"] = canonical
            details["validated_from"] = canonical
            return canonical, details

        repaired, repair_meta = _attempt_repair_smiles_via_rdkit_cli(smiles, backend_config=backend_config)
        details["repair_smiles"] = repair_meta
        if repaired:
            details["canonical"] = repaired
            details["validated_from"] = "rdkit_cli:repair-smiles"
            details["repair_smiles_applied"] = True
            return repaired, details

        details["error"] = str(output.get("summary") or "Unable to validate SMILES string")
        failed = output.get("failed_checks")
        if isinstance(failed, list) and failed:
            first = failed[0] if isinstance(failed[0], dict) else {}
            if isinstance(first, dict):
                if isinstance(first.get("error_code"), str):
                    details["error_code"] = first.get("error_code")
                if isinstance(first.get("message"), str):
                    details["error"] = first.get("message")
        return None, details

    result, backend_meta = execute_chemistry_check(
        mode="smiles",
        payload={"smiles": str(smiles or "")},
        config=backend_config,
        python_callable=_python_path,
        cli_to_result=_cli_to_result,
        python_signature=_signature_from_python,
        cli_signature=_signature_from_cli,
    )
    canonical, details = result if isinstance(result, tuple) else (None, {"raw": smiles, "error": "smiles_backend_invalid_result"})
    details = dict(details or {})
    details["chemistry_backend"] = backend_meta
    if backend_meta.get("rdkit_cli_error") and "error" not in details:
        details["error"] = str(backend_meta.get("rdkit_cli_error"))
    return canonical, details


def validate_proposed_reagents(
    proposed_reactants: List[str],
    proposed_products: List[str], 
    starting_materials: List[str], 
    products: List[str]
) -> str:
    """Validate proposed reagents and byproducts by checking SMILES validity and atomic balance."""
    
    # Combine all proposed molecules for validation
    all_proposed = proposed_reactants + proposed_products
    
    # Clean and validate SMILES strings with RDKit
    valid_reactants: List[str] = []
    valid_products: List[str] = []
    invalid_molecules: List[Dict[str, str]] = []
    
    for molecule in proposed_reactants:
        try:
            # Clean the SMILES string first
            cleaned_molecule = _clean_smiles_string(molecule)
            
            if not cleaned_molecule:
                invalid_molecules.append({
                    "molecule": molecule,
                    "cleaned_molecule": cleaned_molecule,
                    "error": "Empty SMILES string after cleaning"
                })
                continue
                
            mol = _mol_from_smiles(cleaned_molecule)
            if mol is not None:
                valid_reactants.append(cleaned_molecule)
            else:
                invalid_molecules.append({
                    "molecule": molecule,
                    "cleaned_molecule": cleaned_molecule,
                    "error": "Invalid SMILES string"
                })
        except Exception as e:
            invalid_molecules.append({
                "molecule": molecule,
                "cleaned_molecule": _clean_smiles_string(molecule),
                "error": f"RDKit validation failed: {str(e)}"
            })
    
    for molecule in proposed_products:
        try:
            # Clean the SMILES string first
            cleaned_molecule = _clean_smiles_string(molecule)
            
            if not cleaned_molecule:
                invalid_molecules.append({
                    "molecule": molecule,
                    "cleaned_molecule": cleaned_molecule,
                    "error": "Empty SMILES string after cleaning"
                })
                continue
                
            mol = _mol_from_smiles(cleaned_molecule)
            if mol is not None:
                valid_products.append(cleaned_molecule)
            else:
                invalid_molecules.append({
                    "molecule": molecule,
                    "cleaned_molecule": cleaned_molecule,
                    "error": "Invalid SMILES string"
                })
        except Exception as e:
            invalid_molecules.append({
                "molecule": molecule,
                "cleaned_molecule": _clean_smiles_string(molecule),
                "error": f"RDKit validation failed: {str(e)}"
            })
    
    if not valid_reactants and not valid_products:
        return _serialise({
            "status": "failed",
            "reason": "No valid molecules provided",
            "invalid_reagents": invalid_molecules,
            "validation_details": "All proposed molecules failed SMILES validation"
        })
    
    # Check atomic balance with the new molecules
    extended_starting_materials = starting_materials + valid_reactants
    extended_products = products + valid_products
    from mechanistic_agent.balance import assess_balance_diagnostics

    diagnostics = assess_balance_diagnostics(
        extended_starting_materials,
        extended_products,
        include_hydrogens=True,
        left_label="reactants",
        right_label="products",
    )
    if diagnostics.get("classification") == "invalid_species":
        return _serialise({
            "status": "failed",
            "is_balanced": False,
            "valid_reactants": valid_reactants,
            "valid_products": valid_products,
            "valid_reagents": valid_reactants + valid_products,
            "invalid_reagents": invalid_molecules,
            "remaining_deficit": {},
            "remaining_surplus": {},
            "balance_diagnostics": diagnostics,
            "reason": str(diagnostics.get("error") or "Invalid species for atom balance"),
            "validation_details": "Atom balance could not be assessed because species remain invalid after repair",
        })
    deficit = diagnostics.get("deficit", {})
    surplus = diagnostics.get("surplus", {})
    is_balanced = bool(diagnostics.get("balanced"))

    return _serialise({
        "status": "success" if is_balanced else "partial",
        "is_balanced": is_balanced,
        "valid_reactants": valid_reactants,
        "valid_products": valid_products,
        "valid_reagents": valid_reactants + valid_products,  # For backward compatibility
        "invalid_reagents": invalid_molecules,
        "remaining_deficit": dict(deficit),
        "remaining_surplus": dict(surplus),
        "balance_diagnostics": diagnostics,
        "validation_details": "All molecules passed SMILES validation" if not invalid_molecules else f"{len(invalid_molecules)} molecules failed validation"
    })


def _normalise_condition_candidates(
    items: Optional[Iterable[Any]],
    *,
    default_role: Literal["acid", "base", "buffer"],
) -> List[Dict[str, Optional[str]]]:
    """Convert heterogeneous candidate entries into a canonical structure."""

    if not items:
        return []

    normalised: List[Dict[str, Optional[str]]] = []

    for item in items:
        if item is None:
            continue

        entry: Dict[str, Optional[str]] = {
            "name": None,
            "smiles": None,
            "role": default_role,
            "justification": None,
        }

        if isinstance(item, Mapping):
            name = item.get("name") or item.get("label") or item.get("identifier")
            smiles = item.get("smiles")
            role = item.get("role") or item.get("type")
            reason = (
                item.get("reason")
                or item.get("justification")
                or item.get("note")
            )

            if name is not None:
                entry["name"] = str(name)
            elif isinstance(smiles, str) and smiles.strip():
                entry["name"] = smiles.strip()

            if isinstance(smiles, str) and smiles.strip():
                entry["smiles"] = smiles.strip()

            if isinstance(role, str) and role.strip():
                entry["role"] = role.strip().lower()

            if reason is not None:
                entry["justification"] = str(reason)
        elif isinstance(item, str):
            entry["name"] = item.strip()
        else:
            entry["name"] = str(item)

        if any(entry.values()):
            normalised.append(entry)

    return normalised


def _summarise_validation_error(exc: ValidationError) -> str:
    """Return a compact one-line summary for Pydantic validation failures."""

    try:
        first = exc.errors()[0]
        loc = ".".join(str(part) for part in first.get("loc", []))
        msg = str(first.get("msg") or "validation error")
        if loc:
            return f"{loc}: {msg}"
        return msg
    except Exception:
        return str(exc)


def _validate_smiles_like_token(value: Any, *, field_name: str) -> str:
    """Validate that a value looks like a SMILES token."""

    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field_name} must be a non-empty SMILES string")
    if not _looks_like_smiles(text):
        raise ValueError(f"{field_name} is not SMILES-like: {text}")
    return text


def _validate_smiles_with_rdkit(smiles: str, *, field_name: str) -> Optional[str]:
    """Validate a SMILES token using the correction map, heuristic, and RDKit.

    Returns the canonical SMILES if valid, ``None`` if invalid.  Unlike
    :func:`_validate_smiles_like_token` (which raises), this returns ``None``
    for graceful per-item filtering.
    """
    text = str(smiles or "").strip()
    if not text:
        return None

    # Apply correction map first (e.g. [H2O] → O).
    corrected, _ = _apply_smiles_correction(text)
    text = corrected

    # Quick heuristic filter.
    if not _looks_like_smiles(text):
        return None

    # RDKit validation (only when available).
    if Chem is not None:
        try:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                return None
            canonical = Chem.MolToSmiles(mol)
            return canonical or text
        except Exception:
            return None

    # Fallback when RDKit is not available: accept heuristic-passing tokens.
    return text


def _normalise_chemistry_error_code(error_text: str) -> str:
    text = str(error_text or "").strip()
    if not text:
        return "unknown"
    lowered = text.lower()
    if "explicit valence" in lowered and "greater than permitted" in lowered:
        return "explicit_valence"
    if "can't kekulize" in lowered or "unkekulized" in lowered:
        return "kekulize_fail"
    if "non-ring atom" in lowered and "aromatic" in lowered:
        return "aromatic_non_ring"
    if "unclosed ring" in lowered:
        return "unclosed_ring"
    if (
        "smiles parse error" in lowered
        or "failed parsing smiles" in lowered
        or "could not parse" in lowered
    ):
        return "smiles_parse"
    if "invalid smiles" in lowered:
        return "smiles_parse"
    return "unknown"


def _validate_smiles_with_diagnostics(
    smiles: Any,
    *,
    field_name: str,
) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
    text = str(smiles or "").strip()
    if not text:
        return None, {
            "field": field_name,
            "code": "empty",
            "message": f"{field_name} is empty",
            "input": text,
        }

    corrected, _ = _apply_smiles_correction(text)
    text = corrected
    if not _looks_like_smiles(text):
        return None, {
            "field": field_name,
            "code": "not_smiles_like",
            "message": f"{field_name} is not SMILES-like: {text}",
            "input": text,
        }

    canonical, error = canonicalize_capture_error(text)
    if canonical:
        return canonical, None

    message = str(error or f"Invalid SMILES string: {text}")
    return None, {
        "field": field_name,
        "code": _normalise_chemistry_error_code(message),
        "message": message,
        "input": text,
    }


def _is_degenerate_intermediate_smiles(smiles: str) -> Tuple[bool, str]:
    text = str(smiles or "").strip()
    if not text:
        return True, "intermediate_empty"
    if "." in text.split(" |", 1)[0]:
        return True, "intermediate_disconnected_species"

    degenerate_exact = {
        "Cl",
        "Br",
        "F",
        "I",
        "[Cl-]",
        "[Br-]",
        "[F-]",
        "[I-]",
        "[OH-]",
        "[H+]",
        "[Na+]",
        "[K+]",
        "[Li+]",
        "[Mg+2]",
        "[Ca+2]",
        "[Zn+2]",
        "[HH]",
        "[O]",
    }
    if text in degenerate_exact:
        return True, "intermediate_degenerate_species"

    if Chem is None:
        return False, ""
    try:
        mol = _mol_from_smiles(text)
    except Exception:
        return True, "intermediate_invalid_smiles"

    # A species that holds a d-block metal is a real intermediate even with one
    # heavy atom: a surface or mononuclear hydride ([PdH2], [NiH2]) or the bare
    # metal a catalytic step returns ([Pd]). Rejecting them stopped every
    # hydrogenation and transfer-hydrogenolysis run at its first metal step.
    if any(atom.GetAtomicNum() in _D_BLOCK_ATOMIC_NUMBERS for atom in mol.GetAtoms()):
        return False, ""

    atom_count = int(mol.GetNumAtoms())
    heavy_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    if atom_count <= 1 or heavy_atoms <= 1:
        return True, "intermediate_degenerate_species"
    return False, ""


_D_BLOCK_ATOMIC_NUMBERS = frozenset([*range(21, 31), *range(39, 49), 57, *range(72, 81), 89, *range(104, 113)])


def _focal_fragment_of_ion_pair(smiles: str, current_state: Optional[List[str]] = None) -> str:
    """The fragment of a dotted intermediate that the step makes.

    A step's focal species is often an ion pair (``CC[NH+](CC)CC.[I-]`` after a
    base takes HI). It is one species to the chemist, so it is reduced to its
    heaviest fragment that the current state does not already hold (the
    heaviest fragment when it holds them all) instead of being refused as
    disconnected. A string without a dot is returned unchanged, and so is a
    dotted string with no charged fragment: several neutral molecules are not
    an ion pair and stay refused.
    """
    text = str(smiles or "").strip()
    core = text.split(" |", 1)[0]
    if "." not in core or Chem is None:
        return text
    from mechanistic_agent.species_identity import contains as _species_contains

    scored: List[Tuple[int, int, str]] = []
    any_charged = False
    for part in core.split("."):
        try:
            mol = Chem.MolFromSmiles(part)
        except Exception:
            mol = None
        if mol is None:
            return text
        any_charged = any_charged or any(atom.GetFormalCharge() for atom in mol.GetAtoms())
        heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
        is_new = 0 if (current_state and _species_contains(list(current_state), part)) else 1
        scored.append((is_new, heavy, part))
    if not any_charged:
        return text
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return scored[0][2]


def _validate_reaction_smirks_payload_python(reaction_smirks: Any) -> Tuple[bool, Optional[Dict[str, str]]]:
    text = str(reaction_smirks or "").strip()
    if not text:
        return False, {
            "field": "reaction_smirks",
            "code": "reaction_smirks_missing",
            "message": "reaction_smirks is missing",
            "input": text,
        }

    core, _ = split_cxsmiles_metadata(text)
    if ">>" not in core:
        return False, {
            "field": "reaction_smirks",
            "code": "reaction_smirks_missing_arrow",
            "message": "reaction_smirks must contain '>>'",
            "input": text,
        }

    reactants, products = core.split(">>", 1)
    side_map = {
        "reactants": reactants,
        "products": products,
    }
    for side_name, side_text in side_map.items():
        species_list = [str(item).strip() for item in str(side_text or "").split(".") if str(item).strip()]
        if not species_list:
            return False, {
                "field": "reaction_smirks",
                "code": f"reaction_smirks_{side_name}_empty",
                "message": f"reaction_smirks {side_name} side is empty",
                "input": text,
            }
        for species in species_list:
            unmapped = remove_mapping_and_canonicalize(species)
            canonical, diag = _validate_smiles_with_diagnostics(
                unmapped,
                field_name=f"reaction_smirks_{side_name}_species",
            )
            if not canonical:
                failure = dict(diag or {})
                failure["field"] = "reaction_smirks"
                failure["code"] = str(failure.get("code") or "reaction_smirks_invalid")
                failure["message"] = (
                    f"reaction_smirks {side_name} species invalid: {species}; "
                    f"{failure.get('message') or 'RDKit parse failure'}"
                )
                failure["input"] = species
                return False, failure
    return True, None


def _validate_reaction_smirks_payload(
    reaction_smirks: Any,
    *,
    backend_config: Any = None,
) -> Tuple[bool, Optional[Dict[str, str]]]:
    """Validate reaction_smirks using configured chemistry backend with Python fallback."""

    text = str(reaction_smirks or "").strip()

    def _python_path() -> Tuple[bool, Optional[Dict[str, str]]]:
        return _validate_reaction_smirks_payload_python(text)

    def _signature_from_python(result: Tuple[bool, Optional[Dict[str, str]]]) -> Tuple[Any, ...]:
        ok, diag = result
        if not isinstance(diag, dict):
            return (bool(ok), "", "")
        return (bool(ok), str(diag.get("code") or ""), str(diag.get("message") or ""))

    def _signature_from_cli(output: Dict[str, Any]) -> Tuple[Any, ...]:
        first_code = ""
        failed = output.get("failed_checks")
        if isinstance(failed, list) and failed:
            first = failed[0] if isinstance(failed[0], dict) else {}
            if isinstance(first, dict):
                first_code = str(first.get("error_code") or "")
        return (bool(output.get("overall_pass")), first_code, str(output.get("summary") or ""))

    def _cli_to_result(output: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, str]]]:
        if bool(output.get("overall_pass")):
            return True, None

        code = "reaction_smirks_invalid"
        message = str(output.get("summary") or "reaction_smirks validation failed")
        failed = output.get("failed_checks")
        if isinstance(failed, list) and failed:
            first = failed[0] if isinstance(failed[0], dict) else {}
            if isinstance(first, dict):
                first_code = first.get("error_code")
                first_message = first.get("message")
                if isinstance(first_code, str) and first_code.strip():
                    code = first_code.strip()
                if isinstance(first_message, str) and first_message.strip():
                    message = first_message.strip()

        diag: Dict[str, Any] = {
            "field": "reaction_smirks",
            "code": code,
            "message": message,
            "input": text,
            "failed_checks": list(output.get("failed_check_names") or []),
            "fix_suggestions": list(output.get("fix_suggestions") or []),
        }
        return False, diag  # type: ignore[return-value]

    result, backend_meta = execute_chemistry_check(
        mode="smirks",
        payload={"smirks": text},
        config=backend_config,
        python_callable=_python_path,
        cli_to_result=_cli_to_result,
        python_signature=_signature_from_python,
        cli_signature=_signature_from_cli,
    )
    ok, diag = result if isinstance(result, tuple) else (False, {"field": "reaction_smirks", "code": "reaction_smirks_invalid", "message": "invalid backend result", "input": text})
    if isinstance(diag, dict):
        payload_diag = dict(diag)
        payload_diag["chemistry_backend"] = backend_meta
        return bool(ok), payload_diag  # type: ignore[return-value]
    return bool(ok), diag


_RDKIT_CLI_ALLOWED_COMMANDS = {
    "repair-smiles",
    "edit",
    "check",
    "balance",
    "rings",
    "schema",
}
_RDKIT_CLI_ALLOWED_RUN_ON = {"initial", "retry"}
_RDKIT_CLI_EDIT_OPERATIONS = {"neutralize", "strip-maps", "sanitize", "add-h", "remove-h"}


def _validate_rdkit_cli_command_args(command: str, args: Any) -> Dict[str, Any]:
    if not isinstance(args, dict):
        raise ValueError("rdkit_cli command args must be a JSON object")
    payload = dict(args)
    cmd = str(command or "").strip().lower()
    if cmd == "repair-smiles":
        if not any(isinstance(payload.get(key), str) and str(payload.get(key)).strip() for key in ("input", "smiles")):
            molecules = payload.get("molecules")
            if not (isinstance(molecules, list) and any(isinstance(item, str) and item.strip() for item in molecules)):
                raise ValueError("repair-smiles args must include input|smiles string or molecules[]")
    elif cmd == "edit":
        smiles = payload.get("smiles")
        operation = str(payload.get("operation") or "").strip().lower()
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("edit args must include smiles")
        if operation not in _RDKIT_CLI_EDIT_OPERATIONS:
            raise ValueError("edit args operation must be one of neutralize|strip-maps|sanitize|add-h|remove-h")
    elif cmd == "balance":
        reactants = payload.get("reactants")
        products = payload.get("products")
        if not (isinstance(reactants, list) and isinstance(products, list)):
            raise ValueError("balance args must include reactants[] and products[]")
    elif cmd == "rings":
        has_smiles = isinstance(payload.get("smiles"), str) and str(payload.get("smiles")).strip()
        has_molecules = isinstance(payload.get("molecules"), list) and bool(payload.get("molecules"))
        if not has_smiles and not has_molecules:
            raise ValueError("rings args must include smiles or molecules[]")
    elif cmd == "schema":
        requested = payload.get("command")
        if requested is not None:
            requested_name = str(requested).strip()
            if requested_name and requested_name not in _RDKIT_CLI_ALLOWED_COMMANDS:
                raise ValueError("schema args command must be one of allowed rdkit_cli commands")
    elif cmd == "check":
        # check accepts several payload modes; require a non-empty dict at minimum.
        if not payload:
            raise ValueError("check args cannot be empty")
    else:
        raise ValueError(f"Unsupported rdkit_cli command: {command}")
    return payload


class RdkitCliCommandSpec(BaseModel):
    """Validated LLM-returned rdkit_cli command plan."""

    model_config = ConfigDict(extra="ignore")

    command: Literal["repair-smiles", "edit", "check", "balance", "rings", "schema"]
    args: Dict[str, Any] = Field(default_factory=dict)
    run_on: Literal["initial", "retry"] = "retry"
    apply_to: Optional[str] = None
    reason: Optional[str] = None

    @field_validator("args")
    @classmethod
    def _validate_args(cls, value: Dict[str, Any], info: Any) -> Dict[str, Any]:
        command = info.data.get("command") if isinstance(info.data, dict) else None
        if not command:
            return dict(value or {})
        return _validate_rdkit_cli_command_args(str(command), value)


_RDKIT_CLI_AVAILABLE_COMMANDS: Optional[set[str]] = None


def _run_rdkit_cli_command(
    *,
    command: str,
    args: Dict[str, Any],
    backend_config: Any = None,
    timeout_seconds: Optional[float] = None,
    subcommand: Optional[str] = None,
) -> Dict[str, Any]:
    """Invoke ``rdkit-agent <command> [<subcommand>] --json <args>``.

    ``subcommand`` is required by multi-verb commands such as ``atom-map``
    (``add | remove | check | list``); passing the verb inside the JSON payload
    is rejected by the CLI with exit code 2.
    """
    trace: Dict[str, Any] = {
        "command": command,
        "args": dict(args or {}),
        "status": "failed",
    }
    if subcommand:
        trace["subcommand"] = subcommand
    cfg = ChemistryBackendConfig.from_config(
        {
            "chemistry_backend": "rdkit_cli",
            "rdkit_cli_command": (
                backend_config.get("rdkit_cli_command")
                if isinstance(backend_config, dict)
                else getattr(backend_config, "rdkit_cli_command", "rdkit-agent")
            ),
            "rdkit_cli_timeout_seconds": (
                backend_config.get("rdkit_cli_timeout_seconds")
                if isinstance(backend_config, dict)
                else getattr(backend_config, "rdkit_cli_timeout_seconds", 5.0)
            ),
        }
    )
    resolution = resolve_rdkit_cli_command(cfg)
    trace["resolution_source"] = resolution.source
    trace["resolution_warning"] = resolution.warning
    trace["resolution_rejected"] = bool(resolution.rejected)
    trace["resolution_reason"] = resolution.rejection_reason
    if not resolution.command_parts:
        trace["error"] = str(resolution.rejection_reason or "rdkit_cli command unavailable")
        return trace

    timeout = (
        max(0.5, float(timeout_seconds))
        if timeout_seconds is not None
        else max(0.5, float(cfg.rdkit_cli_timeout_seconds))
    )
    cmd = list(resolution.command_parts) + [command]
    if subcommand:
        cmd.append(subcommand)
    cmd += ["--json", json.dumps(args)]
    trace["invocation"] = cmd
    trace["timeout_seconds"] = timeout
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        trace["error"] = f"rdkit_cli subprocess failed: {exc}"
        return trace

    trace["returncode"] = proc.returncode
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if stderr:
        trace["stderr"] = stderr
    parsed: Optional[Dict[str, Any]] = None
    if stdout:
        try:
            loaded = json.loads(stdout)
            if isinstance(loaded, dict):
                parsed = loaded
        except Exception:
            trace["stdout"] = stdout
    if parsed is not None:
        trace["output"] = parsed

    if proc.returncode in (0, 1):
        # validation commands may return 1 for expected failures while still returning structured JSON
        if parsed is not None:
            trace["status"] = "ok"
            return trace
        if proc.returncode == 0:
            trace["error"] = "rdkit_cli returned empty output"
            return trace

    trace["error"] = stderr or stdout or f"exit_code={proc.returncode}"
    return trace


def _load_rdkit_cli_available_commands(*, backend_config: Any = None) -> set[str]:
    global _RDKIT_CLI_AVAILABLE_COMMANDS
    if _RDKIT_CLI_AVAILABLE_COMMANDS is not None:
        return set(_RDKIT_CLI_AVAILABLE_COMMANDS)
    trace = _run_rdkit_cli_command(command="schema", args={}, backend_config=backend_config)
    commands: set[str] = set()
    output = trace.get("output")
    if isinstance(output, dict):
        listed = output.get("available_schemas")
        if isinstance(listed, list):
            commands = {str(item).strip() for item in listed if str(item).strip()}
    _RDKIT_CLI_AVAILABLE_COMMANDS = commands
    return set(commands)


def _extract_repaired_smiles(output: Dict[str, Any]) -> Optional[str]:
    for key in ("canonical_smiles", "repaired_smiles", "result_smiles"):
        value = output.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    best = output.get("best_candidate")
    if isinstance(best, dict):
        for key in ("canonical_smiles", "candidate"):
            value = best.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _apply_cli_value_to_path(
    *,
    container: Dict[str, Any],
    apply_to: str,
    value: str,
) -> Optional[Dict[str, str]]:
    text = str(apply_to or "").strip()
    if not text:
        return None
    if text == "intermediate_smiles":
        before = str(container.get("intermediate_smiles") or "")
        container["intermediate_smiles"] = value
        return {"apply_to": text, "before": before, "after": value}
    if text == "reaction_smirks":
        before = str(container.get("reaction_smirks") or "")
        container["reaction_smirks"] = value
        return {"apply_to": text, "before": before, "after": value}
    state_match = re.fullmatch(r"resulting_state\[(\d+)\]", text)
    if state_match:
        idx = int(state_match.group(1))
        state = list(container.get("resulting_state") or [])
        if 0 <= idx < len(state):
            before = str(state[idx])
            state[idx] = value
            container["resulting_state"] = state
            return {"apply_to": text, "before": before, "after": value}
    return None


def _execute_rdkit_cli_plan_for_candidate(
    *,
    candidate: Dict[str, Any],
    run_on: str,
    backend_config: Any = None,
) -> Dict[str, Any]:
    traces: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    applied_fixes: List[Dict[str, str]] = []
    raw_specs = candidate.get("rdkit_cli_commands")
    if not isinstance(raw_specs, list):
        return {
            "executed_cli_commands": traces,
            "cli_failures": failures,
            "cli_applied_fixes": applied_fixes,
        }

    available_commands = _load_rdkit_cli_available_commands(backend_config=backend_config)
    for index, raw_spec in enumerate(raw_specs):
        try:
            spec = (
                raw_spec
                if isinstance(raw_spec, RdkitCliCommandSpec)
                else RdkitCliCommandSpec.model_validate(raw_spec)
            )
        except ValidationError as exc:
            failure = {
                "index": index,
                "status": "failed",
                "error": _summarise_validation_error(exc),
            }
            traces.append(failure)
            failures.append(failure)
            continue
        if spec.run_on != run_on:
            continue
        if available_commands and spec.command not in available_commands:
            failure = {
                "index": index,
                "command": spec.command,
                "run_on": spec.run_on,
                "status": "failed",
                "error": "command_not_supported_by_cli",
            }
            traces.append(failure)
            failures.append(failure)
            continue

        trace = _run_rdkit_cli_command(
            command=spec.command,
            args=dict(spec.args or {}),
            backend_config=backend_config,
        )
        trace["index"] = index
        trace["run_on"] = spec.run_on
        trace["apply_to"] = spec.apply_to
        if spec.reason:
            trace["reason"] = spec.reason
        traces.append(trace)
        if trace.get("status") != "ok":
            failures.append(trace)
            continue

        output = trace.get("output") if isinstance(trace.get("output"), dict) else {}
        if spec.command in {"repair-smiles", "edit"} and output:
            fixed = _extract_repaired_smiles(output)
            target = str(spec.apply_to or "").strip()
            if fixed and target:
                applied = _apply_cli_value_to_path(container=candidate, apply_to=target, value=fixed)
                if applied:
                    applied["command"] = spec.command
                    applied_fixes.append(applied)

    return {
        "executed_cli_commands": traces,
        "cli_failures": failures,
        "cli_applied_fixes": applied_fixes,
    }


def _apply_cli_value_to_reagents(
    *,
    reactants: List[str],
    products: List[str],
    apply_to: str,
    value: str,
) -> Optional[Dict[str, str]]:
    target = str(apply_to or "").strip()
    if not target:
        return None
    reactant_match = re.fullmatch(r"missing_reactants\[(\d+)\]", target)
    if reactant_match:
        idx = int(reactant_match.group(1))
        if 0 <= idx < len(reactants):
            before = str(reactants[idx])
            reactants[idx] = value
            return {"apply_to": target, "before": before, "after": value}
        return None
    product_match = re.fullmatch(r"missing_products\[(\d+)\]", target)
    if product_match:
        idx = int(product_match.group(1))
        if 0 <= idx < len(products):
            before = str(products[idx])
            products[idx] = value
            return {"apply_to": target, "before": before, "after": value}
        return None
    return None


def _execute_rdkit_cli_plan_for_reagents(
    *,
    specs: List[Any],
    run_on: str,
    reactants: List[str],
    products: List[str],
    backend_config: Any = None,
) -> Dict[str, Any]:
    traces: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    applied_fixes: List[Dict[str, str]] = []
    available_commands = _load_rdkit_cli_available_commands(backend_config=backend_config)

    for index, raw_spec in enumerate(specs):
        try:
            spec = (
                raw_spec
                if isinstance(raw_spec, RdkitCliCommandSpec)
                else RdkitCliCommandSpec.model_validate(raw_spec)
            )
        except ValidationError as exc:
            failure = {
                "index": index,
                "status": "failed",
                "error": _summarise_validation_error(exc),
            }
            traces.append(failure)
            failures.append(failure)
            continue
        if spec.run_on != run_on:
            continue
        if available_commands and spec.command not in available_commands:
            failure = {
                "index": index,
                "command": spec.command,
                "run_on": spec.run_on,
                "status": "failed",
                "error": "command_not_supported_by_cli",
            }
            traces.append(failure)
            failures.append(failure)
            continue

        trace = _run_rdkit_cli_command(
            command=spec.command,
            args=dict(spec.args or {}),
            backend_config=backend_config,
        )
        trace["index"] = index
        trace["run_on"] = spec.run_on
        trace["apply_to"] = spec.apply_to
        if spec.reason:
            trace["reason"] = spec.reason
        traces.append(trace)
        if trace.get("status") != "ok":
            failures.append(trace)
            continue

        output = trace.get("output") if isinstance(trace.get("output"), dict) else {}
        if spec.command in {"repair-smiles", "edit"} and output:
            fixed = _extract_repaired_smiles(output)
            target = str(spec.apply_to or "").strip()
            if fixed and target:
                applied = _apply_cli_value_to_reagents(
                    reactants=reactants,
                    products=products,
                    apply_to=target,
                    value=fixed,
                )
                if applied:
                    applied["command"] = spec.command
                    applied_fixes.append(applied)

    return {
        "executed_cli_commands": traces,
        "cli_failures": failures,
        "cli_applied_fixes": applied_fixes,
    }


def _auto_repair_smiles_with_cli(
    smiles: str,
    *,
    backend_config: Any = None,
) -> Tuple[Optional[str], List[Dict[str, Any]], List[Dict[str, str]]]:
    traces: List[Dict[str, Any]] = []
    applied: List[Dict[str, str]] = []

    repair_trace = _run_rdkit_cli_command(
        command="repair-smiles",
        args={"input": str(smiles or "")},
        backend_config=backend_config,
    )
    traces.append(repair_trace)
    if repair_trace.get("status") == "ok" and isinstance(repair_trace.get("output"), dict):
        repaired = _extract_repaired_smiles(repair_trace["output"])
        if repaired:
            applied.append({"command": "repair-smiles", "before": str(smiles or ""), "after": repaired})
            return repaired, traces, applied

    edit_trace = _run_rdkit_cli_command(
        command="edit",
        args={"smiles": str(smiles or ""), "operation": "sanitize"},
        backend_config=backend_config,
    )
    traces.append(edit_trace)
    if edit_trace.get("status") == "ok" and isinstance(edit_trace.get("output"), dict):
        sanitized = _extract_repaired_smiles(edit_trace["output"])
        if sanitized:
            applied.append({"command": "edit", "before": str(smiles or ""), "after": sanitized})
            return sanitized, traces, applied

    return None, traces, applied


class ConditionCandidatePayload(BaseModel):
    """Structured candidate entry returned by condition assessment."""

    model_config = ConfigDict(extra="ignore")

    name: str
    smiles: Optional[str] = None
    role: Optional[str] = None
    justification: Optional[str] = None

    @field_validator("smiles")
    @classmethod
    def _validate_optional_smiles(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _validate_smiles_like_token(value, field_name="smiles")


class AssessConditionsPayload(BaseModel):
    """Structured payload for assess_initial_conditions."""

    model_config = ConfigDict(extra="ignore")

    environment: Literal["acidic", "basic", "neutral"]
    representative_ph: float
    ph_range: Optional[List[float]] = None
    justification: Optional[str] = None
    acid_candidates: List[ConditionCandidatePayload] = Field(default_factory=list)
    base_candidates: List[ConditionCandidatePayload] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class MissingReagentsPayload(BaseModel):
    """Structured payload for predict_missing_reagents."""

    model_config = ConfigDict(extra="ignore")

    missing_reactants: List[str] = Field(default_factory=list)
    missing_products: List[str] = Field(default_factory=list)
    rdkit_cli_commands: List[RdkitCliCommandSpec] = Field(default_factory=list)
    verification: Optional[Dict[str, Any]] = None
    notes: Optional[str] = None

    @field_validator("missing_reactants", "missing_products")
    @classmethod
    def _validate_missing_lists(cls, values: List[str]) -> List[str]:
        # Per-item filtering: drop invalid SMILES rather than rejecting the
        # entire payload.  The correction map (e.g. [H2O]→O) and RDKit are
        # used when available so that predictable LLM errors are auto-fixed.
        validated: List[str] = []
        for value in values:
            result = _validate_smiles_with_rdkit(value, field_name="missing_reagent")
            if result is not None:
                validated.append(result)
        return validated


class AtomMappingSourcePayload(BaseModel):
    """Source atom reference for atom mapping output."""

    model_config = ConfigDict(extra="ignore")

    molecule_index: int
    smiles: str
    atom_index: int


class AtomMappingItemPayload(BaseModel):
    """One mapped-atom record from atom mapping output."""

    model_config = ConfigDict(extra="ignore")

    product_atom: str
    source: Optional[AtomMappingSourcePayload] = None
    notes: Optional[str] = None


def _normalise_mapping_confidence(value: Any, *, default: float = 0.0) -> float:
    """Coerce legacy mapping confidence formats to a numeric score in [0.0, 1.0]."""
    if isinstance(value, (int, float)):
        numeric = float(value)
    elif isinstance(value, str):
        text = value.strip().lower()
        if not text:
            numeric = default
        elif text in {"high", "very_high", "strong"}:
            numeric = 0.9
        elif text in {"medium", "moderate"}:
            numeric = 0.6
        elif text in {"low", "weak"}:
            numeric = 0.3
        else:
            try:
                numeric = float(text)
            except ValueError:
                numeric = default
    else:
        numeric = default

    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return numeric


class AtomMappingPayload(BaseModel):
    """Structured payload for attempt_atom_mapping."""

    model_config = ConfigDict(extra="ignore")

    mapped_atoms: Optional[List[AtomMappingItemPayload]] = None
    unmapped_atoms: List[str] = Field(default_factory=list)
    confidence: float
    reasoning: str
    missing_reagent_considerations: Optional[str] = None

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: Any) -> float:
        return _normalise_mapping_confidence(value, default=0.0)


def _extract_representative_ph(data: Mapping[str, Any]) -> Optional[float]:
    """Return a numeric representative pH from LLM output when available."""

    for key in ("representative_ph", "target_ph", "estimated_ph", "ph_value"):
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, (int, float)):
            numeric = float(value)
            if 0.0 <= numeric <= 14.0:
                return numeric
        elif isinstance(value, str):
            try:
                numeric = float(value.strip())
            except ValueError:
                continue
            if 0.0 <= numeric <= 14.0:
                return numeric

    for key in ("ph_range", "recommended_range", "ph_window"):
        value = data.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                lower = float(value[0])
                upper = float(value[1])
            except (TypeError, ValueError):
                continue
            if 0.0 <= lower <= 14.0 and 0.0 <= upper <= 14.0:
                return (lower + upper) / 2.0

    return None


def assess_initial_conditions(
    starting_materials: List[str],
    products: List[str],
    observed_ph: Optional[float] = None,
    *,
    functional_groups_enabled: Optional[bool] = None,
) -> str:
    """Assess likely reaction conditions and compatible acids/bases via LLM."""

    condition_model = _resolve_step_model("initial_conditions", "MECHANISTIC_CONDITION_MODEL")

    report: Dict[str, Any] = {
        "status": "pending",
        "model_used": condition_model,
        "starting_materials": list(starting_materials),
        "products": list(products),
    }

    if observed_ph is not None:
        report["observed_ph"] = observed_ph

    fg_enabled = _functional_group_analysis_enabled(functional_groups_enabled)
    functional_groups_start: Dict[str, Dict[str, int]] = {}
    functional_groups_products: Dict[str, Dict[str, int]] = {}
    start_source = "functional group analysis disabled"
    product_source = "functional group analysis disabled"

    if fg_enabled:
        functional_groups_start, start_source = _retrieve_functional_group_context(starting_materials)
        functional_groups_products, product_source = _retrieve_functional_group_context(products)

        report["functional_group_context"] = {
            "starting_materials": functional_groups_start,
            "products": functional_groups_products,
            "starting_materials_source": start_source,
            "products_source": product_source,
        }
    functional_group_transformation = classify_functional_group_transformation(starting_materials, products)
    report["functional_group_transformation"] = functional_group_transformation

    _condition_user_key = _get_user_api_key_for_model(condition_model)
    api_key = get_model_api_key(condition_model, user_key=_condition_user_key)
    if not api_key:
        provider_label = get_provider_label(condition_model)
        report.update(
            {
                "status": "failed",
                "error": f"{provider_label} API key not configured; unable to assess conditions.",
            }
        )
        return _serialise(report)

    def _format_functional_groups(summary: Mapping[str, Mapping[str, int]]) -> str:
        lines: List[str] = []
        for smiles, groups in summary.items():
            reactive = [
                f"{label} (×{count})" if count > 1 else f"{label}"
                for label, count in sorted(groups.items())
                if count > 0
            ]
            if reactive:
                lines.append(f"  - {smiles}: {', '.join(reactive)}")
            else:
                lines.append(f"  - {smiles}: none detected")
        return "\n".join(lines) if lines else "  - none"

    functional_group_section = ""
    if fg_enabled:
        functional_group_section = (
            "Functional group compatibility checks:\n"
            f"Starting materials ({start_source}):\n{_format_functional_groups(functional_groups_start)}\n"
            f"Products ({product_source}):\n{_format_functional_groups(functional_groups_products)}\n"
            "Functional-group transformation summary:\n"
            f"  - Label: {functional_group_transformation.get('label')}\n"
        )
        if functional_group_transformation.get("uncertainty_note"):
            functional_group_section += (
                f"  - Uncertainty: {functional_group_transformation.get('uncertainty_note')}\n"
            )

    system_prompt = (
        "You are an expert synthetic chemist evaluating reaction media."
        " You receive the starting materials (reactant SMILES), target products (product SMILES),"
        " an optional user-supplied pH, and optional functional group compatibility data."
        " Use these inputs to determine the required reaction environment and suggest appropriate reagents.\n\n"
        " Determine whether the reaction should proceed under acidic, basic, or neutral"
        " conditions and supply a representative numeric pH."
        " Propose EITHER acid candidates (if acidic) OR base candidates (if basic) — never both."
        " Avoid reagents that would obviously destroy key functional groups."
        " Respond with compact JSON including:\n"
        "- environment: one of 'acidic', 'basic', or 'neutral'\n"
        "- representative_ph: single float between 0 and 14 (always include)\n"
        "- ph_range: optional [lower, upper]\n"
        "- justification: <=12 words summarising your reasoning\n"
        "- acid_candidates: list of <=3 entries only when environment is acidic; each entry has name, smiles, role, justification (<=10 words)\n"
        "- base_candidates: list of <=3 entries only when environment is basic; each entry has name, smiles, role, justification (<=10 words)\n"
        "- warnings: optional list of phrases, each <=10 words\n"
        "Answer with terse language; no additional commentary outside the JSON structure."
    )
    system_prompt = compose_system_prompt(
        call_name="assess_initial_conditions",
        dynamic_system_prompt=system_prompt,
    )

    human_lines = [
        "Assess reaction conditions for the following transformation.",
        f"Starting materials: {starting_materials}",
        f"Products: {products}",
    ]

    if observed_ph is not None:
        human_lines.append(f"User-supplied pH: {observed_ph}")

    if functional_group_section:
        human_lines.append("")
        human_lines.append(functional_group_section)

    human_lines.extend(
        [
            "",
            "Output JSON only. Always provide a numeric representative_ph even when you also provide a range.",
            "Ensure every candidate object includes name (string), optional smiles, role, and a ≤10 word justification.",
            "Keep the overall JSON compact; do not add narrative sentences.",
        ]
    )

    human_prompt = "\n".join(human_lines)
    few_shot_block = format_few_shot_block("assess_initial_conditions")
    if few_shot_block:
        human_prompt += f"\n\n{few_shot_block}\n"

    raw_response: Optional[str] = None
    _use_forced_tools = adapter_supports_forced_tools(condition_model)
    try:
        llm_kwargs: Dict[str, Any] = {"model": condition_model}
        if _supports_temperature_parameter(condition_model):
            llm_kwargs["temperature"] = 0.1
        _apply_reasoning_kwargs(
            llm_kwargs,
            condition_model,
            os.getenv("MECHANISTIC_CONDITION_REASONING"),
        )
        _apply_output_token_cap(llm_kwargs, condition_model)
        llm = get_chat_model(
            condition_model,
            temperature=llm_kwargs.get("temperature"),
            model_kwargs=llm_kwargs.get("model_kwargs"),
            user_api_key=_condition_user_key,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt},
        ]
        if _use_forced_tools:
            ai_message = llm.invoke(
                messages,
                tools=[ASSESS_CONDITIONS_TOOL],
                tool_choice=build_tool_choice("assess_conditions_result"),
            )
        else:
            ai_message = llm.invoke(messages)
        raw_response = extract_text_content(ai_message)
        _llm_usage = getattr(ai_message, "usage", None)
    except Exception as exc:
        report.update(
            {
                "status": "failed",
                "error": f"LLM call failed: {exc}",
            }
        )
        return _serialise(report)

    if _llm_usage:
        report["_llm_usage"] = _llm_usage

    # Extract structured result from tool call or fall back to text parsing.
    parsed: Optional[Dict[str, Any]] = None
    parse_error: Optional[str] = None

    if _use_forced_tools and hasattr(ai_message, "tool_calls") and ai_message.tool_calls:
        try:
            parsed = json.loads(ai_message.tool_calls[0]["arguments"])
            llm_commentary = parsed.pop("text", None)
            if llm_commentary:
                report["llm_commentary"] = llm_commentary
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            parse_error = f"Failed to parse forced tool call arguments: {exc}"

    if parsed is None:
        # Text-based fallback (OLMo, Gemini, or tool call extraction failed)
        if raw_response is None:
            report.update(
                {
                    "status": "failed",
                    "error": "LLM returned no content when assessing conditions.",
                }
            )
            return _serialise(report)

        report["raw_response"] = raw_response
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError:
            try:
                parsed = json.loads(raw_response.replace("'", '"'))
            except Exception as exc:
                parse_error = (
                    f"Unable to parse LLM response as JSON: {exc}"
                    if str(exc)
                    else "Unable to parse LLM response as JSON"
                )

        if isinstance(parsed, list) and parsed:
            if all(isinstance(item, Mapping) for item in parsed):
                first = parsed[0]
                if isinstance(first, Mapping):
                    parsed = dict(first)

    report["model_used"] = condition_model
    report["tool_calling_used"] = _use_forced_tools

    if not isinstance(parsed, Mapping):
        report.update(
            {
                "status": "failed",
                "parse_error": parse_error or "LLM response was not a JSON object.",
            }
        )
        return _serialise(report)

    parsed_dict = dict(parsed)
    try:
        validated_conditions = AssessConditionsPayload.model_validate(parsed_dict)
        parsed_dict = validated_conditions.model_dump(exclude_none=True)
        report["schema_validation"] = {"status": "ok", "validator": "AssessConditionsPayload"}
    except ValidationError as exc:
        report["schema_validation"] = {
            "status": "fallback",
            "validator": "AssessConditionsPayload",
            "error": _summarise_validation_error(exc),
        }

    environment = str(parsed_dict.get("environment", "")).strip().lower() or None
    if environment not in {"acidic", "basic", "neutral"}:
        environment = None

    representative_ph = _extract_representative_ph(parsed_dict)

    ph_range: Optional[List[float]] = None
    for key in ("ph_range", "recommended_range", "ph_window"):
        value = parsed_dict.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 2:
            try:
                low = float(value[0])
                high = float(value[1])
            except (TypeError, ValueError):
                continue
            ph_range = [low, high]
            break

    acid_candidates = _normalise_condition_candidates(
        parsed_dict.get("acid_candidates") or parsed_dict.get("acidic_additives"),
        default_role="acid",
    )
    base_candidates = _normalise_condition_candidates(
        parsed_dict.get("base_candidates") or parsed_dict.get("basic_additives"),
        default_role="base",
    )

    if acid_candidates and base_candidates:
        logger.warning(
            "assess_initial_conditions: LLM returned both acid_candidates and base_candidates; "
            "expected only one to be populated based on environment=%r. "
            "Both will be stored but downstream steps will select the appropriate list.",
            parsed_dict.get("environment"),
        )

    warnings: List[str] = []
    raw_warnings = parsed_dict.get("warnings")
    if isinstance(raw_warnings, (list, tuple)):
        warnings = [str(item) for item in raw_warnings if item]
    elif isinstance(raw_warnings, str) and raw_warnings.strip():
        warnings = [raw_warnings.strip()]

    justification = parsed_dict.get("justification") or parsed_dict.get("rationale")
    if isinstance(justification, (list, tuple)):
        justification = " ".join(str(item) for item in justification if item)
    elif justification is not None:
        justification = str(justification)

    report.update(
        {
            "status": "success",
            "environment": environment or "undetermined",
            "representative_ph": representative_ph,
            "ph_range": ph_range,
            "acid_candidates": acid_candidates,
            "base_candidates": base_candidates,
            "warnings": warnings,
            "justification": justification,
        }
    )

    _record_initial_condition_summary(starting_materials, products, report, "tool")

    return _serialise(report)


def predict_missing_reagents(
    starting_materials: List[str],
    products: List[str],
    conditions_guidance: Optional[str] = None,
    *,
    functional_groups_enabled: Optional[bool] = None,
) -> str:
    """Use an LLM to suggest reagents that resolve any stoichiometric imbalance."""

    start_counts = _atom_counter_with_hydrogens(starting_materials)
    product_counts = _atom_counter_with_hydrogens(products)

    deficit: Counter = Counter()
    for element, amount in product_counts.items():
        deficit[element] = max(amount - start_counts.get(element, 0), 0)

    surplus: Counter = Counter()
    for element, amount in start_counts.items():
        surplus[element] = max(amount - product_counts.get(element, 0), 0)

    deficit_atoms = {k: v for k, v in deficit.items() if v > 0}
    surplus_atoms = {k: v for k, v in surplus.items() if v > 0}

    fg_enabled = _functional_group_analysis_enabled(functional_groups_enabled)

    functional_groups_start: Dict[str, Dict[str, int]] = {}
    functional_groups_products: Dict[str, Dict[str, int]] = {}
    start_source = "functional group analysis disabled"
    product_source = "functional group analysis disabled"

    if fg_enabled:
        functional_groups_start, start_source = _retrieve_functional_group_context(starting_materials)
        functional_groups_products, product_source = _retrieve_functional_group_context(products)
    functional_group_transformation = classify_functional_group_transformation(starting_materials, products)

    conditions_context: Optional[Dict[str, Any]] = None
    conditions_source: Optional[str] = None
    conditions_guidance_parse_error: Optional[str] = None

    if conditions_guidance:
        parsed_conditions: Optional[Any] = None
        try:
            parsed_conditions = json.loads(conditions_guidance)
        except json.JSONDecodeError:
            try:
                parsed_conditions = json.loads(conditions_guidance.replace("'", '"'))
            except Exception as exc:
                conditions_guidance_parse_error = (
                    f"Unable to parse conditions_guidance JSON: {exc}"
                    if str(exc)
                    else "Unable to parse conditions_guidance JSON"
                )

        if isinstance(parsed_conditions, list) and parsed_conditions:
            if all(isinstance(item, Mapping) for item in parsed_conditions):
                candidate = parsed_conditions[0]
                if isinstance(candidate, Mapping):
                    parsed_conditions = dict(candidate)

        if isinstance(parsed_conditions, Mapping):
            conditions_context = dict(parsed_conditions)
            conditions_source = "provided"
        elif parsed_conditions is not None and conditions_guidance_parse_error is None:
            conditions_guidance_parse_error = "conditions_guidance was not a JSON object"

    if conditions_context is None:
        cached_context, cached_source = _retrieve_initial_condition_context(starting_materials, products)
        if cached_context:
            conditions_context = cached_context
            conditions_source = cached_source or "cached"

    def _format_functional_group_summary(summary: Dict[str, Dict[str, int]]) -> str:
        lines: List[str] = []
        for smiles, groups in summary.items():
            reactive_groups = [
                f"{label} (×{count})" if count > 1 else label
                for label, count in sorted(groups.items())
                if count > 0
            ]
            if reactive_groups:
                lines.append(f"    - {smiles}: {', '.join(reactive_groups)}")
            else:
                lines.append(f"    - {smiles}: none detected")
        return "\n".join(lines) if lines else "    - none"

    if fg_enabled:
        functional_group_section = (
            "Functional group analysis:\n"
            f"  Starting materials ({start_source}):\n{_format_functional_group_summary(functional_groups_start)}\n"
            f"  Products ({product_source}):\n{_format_functional_group_summary(functional_groups_products)}\n\n"
            "Functional-group transformation summary:\n"
            f"  - Label: {functional_group_transformation.get('label')}\n"
        )
        if functional_group_transformation.get("uncertainty_note"):
            functional_group_section += (
                f"  - Uncertainty: {functional_group_transformation.get('uncertainty_note')}\n\n"
            )
    else:
        functional_group_section = ""

    def _format_conditions_summary(context: Mapping[str, Any]) -> str:
        lines: List[str] = []
        environment = context.get("environment")
        if isinstance(environment, str) and environment.strip():
            lines.append(f"  • Preferred environment: {environment.strip()}")

        rep_ph = context.get("representative_ph")
        numeric_ph = None
        try:
            if rep_ph is not None:
                numeric_ph = float(rep_ph)
        except (TypeError, ValueError):
            numeric_ph = None
        if numeric_ph is None:
            numeric_ph = _extract_representative_ph(context)
        if numeric_ph is not None:
            lines.append(f"  • Representative pH ≈ {numeric_ph:.2f}")

        ph_range = context.get("ph_range")
        if isinstance(ph_range, (list, tuple)) and len(ph_range) == 2:
            try:
                lower = float(ph_range[0])
                upper = float(ph_range[1])
            except (TypeError, ValueError):
                lower = upper = None
            if lower is not None and upper is not None:
                lines.append(f"  • Suggested pH span: {lower:.2f} – {upper:.2f}")

        def _candidate_summary(items: Any, label: str) -> None:
            if not isinstance(items, (list, tuple)) or not items:
                return
            snippets: List[str] = []
            for item in items[:3]:
                if isinstance(item, Mapping):
                    name = str(item.get("name") or item.get("smiles") or "unknown").strip()
                    smiles = item.get("smiles")
                    reason = item.get("justification")
                    details = [name]
                    if isinstance(smiles, str) and smiles.strip() and smiles.strip() != name:
                        details.append(smiles.strip())
                    if isinstance(reason, str) and reason.strip():
                        details.append(reason.strip())
                    snippets.append("; ".join(details))
                elif item is not None:
                    snippets.append(str(item))
            if snippets:
                lines.append(f"  • {label}: " + "; ".join(snippets))

        _candidate_summary(context.get("acid_candidates"), "Acid supports")
        _candidate_summary(context.get("base_candidates"), "Base supports")

        warnings = context.get("warnings")
        if isinstance(warnings, (list, tuple)):
            filtered = [str(item).strip() for item in warnings if str(item).strip()]
            if filtered:
                lines.extend(f"  • Warning: {item}" for item in filtered)
        elif isinstance(warnings, str) and warnings.strip():
            lines.append(f"  • Warning: {warnings.strip()}")

        return "\n".join(lines) if lines else "  • No additional context provided"

    # Prepare context for LLM
    stoichiometry_context = {
        "starting_materials": starting_materials,
        "products": products,
        "atom_counts": {
            "reactants": dict(sorted(start_counts.items())),
            "products": dict(sorted(product_counts.items()))
        },
        "deficit": deficit_atoms,
        "surplus": surplus_atoms,
    }

    reagent_model = _resolve_step_model("missing_reagents", "MECHANISTIC_REAGENT_MODEL")

    report: Dict[str, Any] = {
        "analysis_context": stoichiometry_context,
        "atom_delta": deficit_atoms,
        "surplus_atoms": surplus_atoms,
        "model_used": reagent_model,
        "suggested_reagents": [],
    }

    def _attach_constraint_metadata(reactants: Sequence[str], products_out: Sequence[str]) -> None:
        bundle = _build_species_registry_and_constraints(
            starting_materials=starting_materials,
            products=products,
            conditions_context=conditions_context,
            missing_reactants=reactants,
            missing_products=products_out,
        )
        report.update(bundle)
        report["missing_reactants"] = list(bundle["participant_summary"]["missing_reactants"])
        report["missing_products"] = list(bundle["participant_summary"]["missing_products"])
        report["suggested_reactants"] = list(bundle["participant_summary"]["missing_reactants"])
        report["suggested_products"] = list(bundle["participant_summary"]["missing_products"])
        report["suggested_reagents"] = (
            list(bundle["participant_summary"]["missing_reactants"])
            + list(bundle["participant_summary"]["missing_products"])
        )

    if conditions_context:
        report["conditions_guidance"] = conditions_context
    if conditions_source:
        report["conditions_guidance_source"] = conditions_source
    if conditions_guidance_parse_error:
        report["conditions_guidance_parse_error"] = conditions_guidance_parse_error

    if not deficit_atoms and not surplus_atoms:
        _attach_constraint_metadata([], [])
        report.update(
            {
                "status": "balanced",
                "message": "Reaction is already atomically balanced; no additional reagents proposed.",
            }
        )
        return _serialise(report)

    if fg_enabled:
        report["functional_groups"] = {
            "starting_materials": functional_groups_start,
            "products": functional_groups_products,
            "starting_materials_source": start_source,
            "products_source": product_source,
        }
    report["functional_group_transformation"] = functional_group_transformation

    def _format_counts(counter: Dict[str, int]) -> str:
        if not counter:
            return "none"
        return ", ".join(f"{element}: {amount}" for element, amount in sorted(counter.items()))

    system_prompt = (
        "You are an expert organic chemist specializing in reaction stoichiometry and reagent selection. "
        "Analyze the supplied reaction and propose any missing reagents or byproducts required to balance the atomic counts. "
        "Follow this systematic plan to balance chemical equations:\n\n"
        "1. Start by considering the unbalanced equation: Envision writing the correct chemical formulas for the reactants (on the left) and products (on the right), separated by an arrow.\n"
        "2. Count the atoms: Tally the number of atoms for each element present on the reactant side and on the product side of the equation.\n"
        "3. Identify imbalances: Look for missing atoms (deficit) and excess atoms (surplus).\n"
        "4. Add missing reagents: For missing atoms in products, add reactants to the reactant side.\n"
        "5. Add missing byproducts: For excess atoms in reactants, add products (byproducts) to the product side.\n"
        "6. Never change the subscripts within a chemical formula, as this changes the substance itself.\n"
        "7. Balance one element at a time until all elements are balanced on both sides. Consider the symmetry of the reaction and places where two groups on one reagent might react. Consider both intermolecular reactions and intramolecular reactions.\n"
        "8. Balance elements that appear in only one reactant and one product first.\n"
        "9. Consider using elements in their elemental form (e.g., H₂, O₂).\n"
        "10. Balance hydrogen and oxygen last.\n"
        "11. VERIFY YOUR ANSWER: After proposing molecules, calculate the new atom counts:\n"
        "    - Reactant atoms = (starting_materials + missing_reactants)\n"
        "    - Product atoms = (products + missing_products)\n"
        "    - Verify that all elements balance exactly\n\n"
        "Key Rules:\n"
        "- Law of Conservation of Mass: The total number of atoms of each element must be equal on both sides of the equation.\n"
        "- Coefficients, not Subscripts: Only the coefficients (numbers in front of formulas) can be changed, not the subscripts (small numbers within formulas).\n"
        "- Whole Numbers: The coefficients in a balanced equation should be the simplest whole number ratio.\n"
        "- Excess atoms in reactants typically indicate missing byproducts (e.g., excess O often means missing H2O)\n"
        "- Missing atoms in products typically indicate missing reactants\n"
        "- Keep in mind that a common reason an organic reaction is unbalanced is incomplete consideration of acid/base pairs. For example, if an acid is listed only on one side of a reaction, consider whether the reaction will be balanced by adding the conjugate to the other side of the reaction. It is OK to have charges on reagents you add so long as the reaction remains balanced.\n\n"
        "Respond ONLY with valid JSON containing the keys 'missing_reactants' (list of SMILES for reactant side), 'missing_products' (list of SMILES for product side), optional 'verification' (showing your atom count calculations), and optional 'notes'. "
        "Return empty lists when no molecules are needed on that side."
    )
    system_prompt = compose_system_prompt(
        call_name="predict_missing_reagents",
        dynamic_system_prompt=system_prompt,
    )

    human_sections = [
        "Review the reaction details and propose missing molecules to balance the atomic counts.",
        f"Starting materials: {starting_materials}",
        f"Products: {products}",
        "Atomic stoichiometry analysis:",
        f"  Reactants: {_format_counts(dict(sorted(start_counts.items())))}",
        f"  Products: {_format_counts(dict(sorted(product_counts.items())))}",
        f"  Missing atoms (deficit): {_format_counts(deficit_atoms)}",
        f"  Excess atoms (surplus): {_format_counts(surplus_atoms)}",
        "",
        "Guidance:",
        "- For missing atoms (deficit): Add reactants to the reactant side",
        "- For excess atoms (surplus): Add products/byproducts to the product side",
        "- Example: If excess O=1, consider adding O (water, H2O) to products",
        "- Always verify your answer by calculating final atom counts",
    ]

    if conditions_context:
        human_sections.extend(
            [
                "",
                "Initial condition guidance from assess_initial_conditions (use as flexible context, not a hard constraint):",
                _format_conditions_summary(conditions_context),
                "If you choose reagents that deviate from this environment, briefly justify the adjustment in your notes.",
            ]
        )
    elif conditions_guidance_parse_error:
        human_sections.extend(
            [
                "",
                "A prior conditions_guidance payload could not be parsed; proceed using stoichiometry and functional group information alone.",
            ]
        )

    if fg_enabled and functional_group_section:
        human_sections.append(functional_group_section)

    human_sections.append(
        "List SMILES strings only; avoid names or commentary inside the list."
    )

    human_prompt = "\n".join(human_sections)
    few_shot_block = format_few_shot_block("predict_missing_reagents")
    if few_shot_block:
        human_prompt += f"\n\n{few_shot_block}\n"

    _reagent_user_key = _get_user_api_key_for_model(reagent_model)
    api_key = get_model_api_key(reagent_model, user_key=_reagent_user_key)
    if not api_key:
        provider_label = get_provider_label(reagent_model)
        _attach_constraint_metadata([], [])
        report.update(
            {
                "status": "failed",
                "error": f"{provider_label} API key not configured; unable to request reagent suggestions.",
            }
        )
        return _serialise(report)

    raw_response: Optional[str] = None
    _use_forced_tools = adapter_supports_forced_tools(reagent_model)
    try:
        llm_kwargs: Dict[str, Any] = {"model": reagent_model}
        if _supports_temperature_parameter(reagent_model):
            llm_kwargs["temperature"] = 0.1
        _apply_reasoning_kwargs(
            llm_kwargs,
            reagent_model,
            os.getenv("MECHANISTIC_MISSING_REAGENTS_REASONING"),
        )
        _apply_output_token_cap(llm_kwargs, reagent_model)
        llm = get_chat_model(
            reagent_model,
            temperature=llm_kwargs.get("temperature"),
            model_kwargs=llm_kwargs.get("model_kwargs"),
            user_api_key=_reagent_user_key,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": human_prompt},
        ]
        if _use_forced_tools:
            ai_message = llm.invoke(
                messages,
                tools=[MISSING_REAGENTS_TOOL],
                tool_choice=build_tool_choice("missing_reagents_result"),
            )
        else:
            ai_message = llm.invoke(messages)
        raw_response = extract_text_content(ai_message)
        _reagent_usage = getattr(ai_message, "usage", None)
    except Exception as exc:
        _attach_constraint_metadata([], [])
        report.update(
            {
                "status": "failed",
                "error": f"LLM call failed: {exc}",
            }
        )
        return _serialise(report)

    if _reagent_usage:
        report["_llm_usage"] = _reagent_usage
    report["tool_calling_used"] = _use_forced_tools

    # Extract structured result from tool call or fall back to text parsing.
    data: Any = None
    parse_error: Optional[str] = None

    if _use_forced_tools and hasattr(ai_message, "tool_calls") and ai_message.tool_calls:
        try:
            data = json.loads(ai_message.tool_calls[0]["arguments"])
            llm_commentary = data.pop("text", None)
            if llm_commentary:
                report["llm_commentary"] = llm_commentary
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            parse_error = f"Failed to parse forced tool call arguments: {exc}"

    if data is None:
        # Text-based fallback (OLMo, Gemini, or tool call extraction failed)
        if raw_response is None:
            _attach_constraint_metadata([], [])
            report.update(
                {
                    "status": "no_response",
                    "error": "LLM returned no content when asked for missing reagents.",
                }
            )
            return _serialise(report)

        report["raw_response"] = raw_response
        try:
            data = json.loads(raw_response)
        except json.JSONDecodeError:
            try:
                data = json.loads(raw_response.replace("'", '"'))
            except Exception as exc:
                data = None
                parse_error = (
                    f"Unable to parse LLM response as JSON: {exc}"
                    if str(exc)
                    else "Unable to parse LLM response as JSON"
                )

    parsed_reactants: List[str] = []
    parsed_products: List[str] = []
    parsed_cli_command_specs: List[Any] = []

    if isinstance(data, dict):
        data_dict = dict(data)
        try:
            validated_payload = MissingReagentsPayload.model_validate(data_dict)
            data_dict = validated_payload.model_dump(exclude_none=True)
            report["schema_validation"] = {"status": "ok", "validator": "MissingReagentsPayload"}
        except ValidationError as exc:
            report["schema_validation"] = {
                "status": "fallback",
                "validator": "MissingReagentsPayload",
                "error": _summarise_validation_error(exc),
            }

        # New format: separate reactants and products
        missing_reactants = data_dict.get("missing_reactants")
        missing_products = data_dict.get("missing_products")
        
        if isinstance(missing_reactants, list):
            parsed_reactants = [
                str(item).strip() for item in missing_reactants if isinstance(item, str) and str(item).strip()
            ]
        
        if isinstance(missing_products, list):
            parsed_products = [
                str(item).strip() for item in missing_products if isinstance(item, str) and str(item).strip()
            ]
        commands = data_dict.get("rdkit_cli_commands")
        if isinstance(commands, list):
            parsed_cli_command_specs = list(commands)
        
        # Backward compatibility: check for old "missing_reagents" format
        if not parsed_reactants and not parsed_products:
            candidates = data_dict.get("missing_reagents")
            if isinstance(candidates, list):
                parsed_reactants = [
                    str(item).strip() for item in candidates if isinstance(item, str) and str(item).strip()
                ]
            # No recognised list keys → treat as "no additions needed" rather than hard-failing.
            # The caller will see total_molecules==0 and return status:"success" with empty lists.

        notes = data_dict.get("notes")
        if isinstance(notes, str) and notes.strip():
            report["notes"] = notes.strip()

        verification = data_dict.get("verification")
        if isinstance(verification, dict):
            report["verification"] = verification
            
    elif isinstance(data, list):
        # Backward compatibility: treat list as missing_reagents
        parsed_reactants = [str(item).strip() for item in data if isinstance(item, str) and str(item).strip()]
    elif parse_error is None:
        parse_error = "LLM response was not a JSON object or list."

    if parse_error:
        report["parse_error"] = parse_error

    # Check if we have any molecules to validate
    total_molecules = len(parsed_reactants) + len(parsed_products)
    
    if total_molecules == 0 and not parse_error:
        # LLM returned empty lists - this is valid when no molecules are needed
        _attach_constraint_metadata([], [])
        report.update(
            {
                "status": "success",
                "message": "LLM determined no additional molecules are needed for this reaction.",
                "suggested_reagents": [],
            }
        )
        return _serialise(report)
    elif total_molecules == 0:
        _attach_constraint_metadata([], [])
        report.update(
            {
                "status": "failed",
                "error": "LLM did not return any SMILES strings to evaluate.",
            }
        )
        return _serialise(report)

    # Store the parsed molecules for reporting
    _attach_constraint_metadata(parsed_reactants, parsed_products)

    executed_cli_commands: List[Dict[str, Any]] = []
    cli_failures: List[Dict[str, Any]] = []
    cli_applied_fixes: List[Dict[str, str]] = []

    if parsed_cli_command_specs:
        initial_cli = _execute_rdkit_cli_plan_for_reagents(
            specs=parsed_cli_command_specs,
            run_on="initial",
            reactants=parsed_reactants,
            products=parsed_products,
            backend_config={"chemistry_backend": "rdkit_cli"},
        )
        executed_cli_commands.extend(initial_cli.get("executed_cli_commands") or [])
        cli_failures.extend(initial_cli.get("cli_failures") or [])
        cli_applied_fixes.extend(initial_cli.get("cli_applied_fixes") or [])
        _attach_constraint_metadata(parsed_reactants, parsed_products)

    # Validate proposed reagents with one retry opportunity.
    # If the first attempt fails due to invalid SMILES, re-prompt the LLM
    # with specific error feedback so it can correct the notation.
    _MAX_REAGENT_RETRIES = 2
    validation_payload: Optional[Dict[str, Any]] = None

    for _reagent_attempt in range(_MAX_REAGENT_RETRIES):
        try:
            validation_payload = json.loads(
                validate_proposed_reagents(parsed_reactants, parsed_products, starting_materials, products)
            )
        except Exception as exc:
            _attach_constraint_metadata(parsed_reactants, parsed_products)
            report.update(
                {
                    "status": "failed",
                    "error": f"Internal validation failed: {exc}",
                }
            )
            return _serialise(report)

        report["validation"] = validation_payload

        status = validation_payload.get("status")
        if status == "success" and validation_payload.get("is_balanced"):
            report.update(
                {
                    "status": "success",
                    "suggested_reagents": validation_payload.get("valid_reagents", parsed_reactants + parsed_products),
                    "message": "Proposed reagents validated and reaction is now balanced.",
                }
            )
            _attach_constraint_metadata(parsed_reactants, parsed_products)
            if _reagent_attempt > 0:
                report["reagent_retries"] = _reagent_attempt
            if executed_cli_commands:
                report["executed_cli_commands"] = executed_cli_commands
            if cli_failures:
                report["cli_failures"] = cli_failures
            if cli_applied_fixes:
                report["cli_applied_fixes"] = cli_applied_fixes
            return _serialise(report)

        # Check if a retry with error feedback could help.
        invalid_reagents = validation_payload.get("invalid_reagents", [])
        imbalance_detected = not bool(validation_payload.get("is_balanced"))
        can_retry = (
            _reagent_attempt < _MAX_REAGENT_RETRIES - 1
            and _use_forced_tools
            and (bool(invalid_reagents) or imbalance_detected)
        )
        if can_retry:
            retry_cli = _execute_rdkit_cli_plan_for_reagents(
                specs=parsed_cli_command_specs,
                run_on="retry",
                reactants=parsed_reactants,
                products=parsed_products,
                backend_config={"chemistry_backend": "rdkit_cli"},
            )
            executed_cli_commands.extend(retry_cli.get("executed_cli_commands") or [])
            cli_failures.extend(retry_cli.get("cli_failures") or [])
            cli_applied_fixes.extend(retry_cli.get("cli_applied_fixes") or [])

            balance_trace: Optional[Dict[str, Any]] = None
            if imbalance_detected:
                balance_trace = _run_rdkit_cli_command(
                    command="balance",
                    args={
                        "reactants": list(starting_materials) + list(parsed_reactants),
                        "products": list(products) + list(parsed_products),
                    },
                    backend_config={"chemistry_backend": "rdkit_cli"},
                )
                executed_cli_commands.append(balance_trace)
                if balance_trace.get("status") != "ok":
                    cli_failures.append(balance_trace)

            # Retry-first policy: apply deterministic auto-repair before asking the LLM again.
            repaired_any = False
            for inv in invalid_reagents:
                if not isinstance(inv, dict):
                    continue
                molecule = str(inv.get("cleaned_molecule") or inv.get("molecule") or "").strip()
                if not molecule:
                    continue
                repaired, auto_traces, auto_applied = _auto_repair_smiles_with_cli(
                    molecule,
                    backend_config={"chemistry_backend": "rdkit_cli"},
                )
                executed_cli_commands.extend(auto_traces)
                if repaired:
                    # Apply to first matching reagent occurrence.
                    applied = False
                    for i, current in enumerate(parsed_reactants):
                        if str(current).strip() == molecule:
                            parsed_reactants[i] = repaired
                            applied = True
                            break
                    if not applied:
                        for i, current in enumerate(parsed_products):
                            if str(current).strip() == molecule:
                                parsed_products[i] = repaired
                                applied = True
                                break
                    if applied:
                        repaired_any = True
                        cli_applied_fixes.extend(
                            [{"command": item.get("command", "auto"), "before": item.get("before", molecule), "after": item.get("after", repaired)} for item in auto_applied]
                            or [{"command": "auto-repair", "before": molecule, "after": repaired}]
                        )

            if repaired_any:
                _attach_constraint_metadata(parsed_reactants, parsed_products)
                continue

            # Build retry feedback for the LLM.
            retry_feedback_sections: List[str] = []
            if invalid_reagents:
                error_details: List[str] = []
                for inv in invalid_reagents:
                    mol = inv.get("molecule") or inv.get("cleaned_molecule") or "unknown"
                    err = inv.get("error", "validation failed")
                    error_details.append(f"  - '{mol}': {err}")
                retry_feedback_sections.append(
                    "Your previous response contained invalid SMILES strings:\n"
                    + "\n".join(error_details)
                    + "\nPlease correct these. Remember: water='O' (not '[H2O]'), "
                    "HCl='Cl', H2SO4='OS(=O)(=O)O'. Return RDKit-parseable SMILES only."
                )

            if imbalance_detected:
                remaining_deficit = validation_payload.get("remaining_deficit", {})
                remaining_surplus = validation_payload.get("remaining_surplus", {})
                balance_guidance = {
                    "remaining_deficit": remaining_deficit if isinstance(remaining_deficit, dict) else {},
                    "remaining_surplus": remaining_surplus if isinstance(remaining_surplus, dict) else {},
                }
                if balance_trace and isinstance(balance_trace.get("output"), dict):
                    report["balance_retry_diagnostics"] = balance_trace["output"]
                    rendered = json.dumps(balance_trace["output"], sort_keys=True)
                    if len(rendered) > 1600:
                        rendered = rendered[:1600] + "...(truncated)"
                    retry_feedback_sections.append(
                        "rdkit_cli balance diagnostics (use this to adjust missing_reactants/missing_products):\n"
                        + rendered
                    )
                else:
                    retry_feedback_sections.append(
                        "Current stoichiometry remains imbalanced. Remaining atom deltas:\n"
                        + json.dumps(balance_guidance, sort_keys=True)
                    )

            retry_addendum = "\n\n" + "\n\n".join(section for section in retry_feedback_sections if section)
            retry_human = human_prompt + retry_addendum
            report["reagent_retry_attempted"] = True

            try:
                retry_messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": retry_human},
                ]
                retry_response = llm.invoke(
                    retry_messages,
                    tools=[MISSING_REAGENTS_TOOL],
                    tool_choice=build_tool_choice("missing_reagents_result"),
                )
                # The retry is a second real model call; merge its token usage
                # into the step's usage total rather than discarding it, so the
                # LLM-call/token counter (and downstream cost) sees both calls.
                retry_usage = getattr(retry_response, "usage", None)
                if retry_usage:
                    merged_usage: Dict[str, Any] = dict(report.get("_llm_usage") or {})
                    update_usage_totals(merged_usage, retry_usage)
                    report["_llm_usage"] = merged_usage
                # Re-parse the retry response.
                retry_data: Any = None
                if hasattr(retry_response, "tool_calls") and retry_response.tool_calls:
                    try:
                        retry_data = json.loads(retry_response.tool_calls[0]["arguments"])
                        retry_data.pop("text", None)
                    except Exception:
                        pass
                if retry_data is None:
                    retry_raw = extract_text_content(retry_response)
                    if retry_raw:
                        try:
                            retry_data = json.loads(retry_raw)
                        except Exception:
                            pass

                if isinstance(retry_data, dict):
                    try:
                        retry_validated = MissingReagentsPayload.model_validate(retry_data)
                        retry_dict = retry_validated.model_dump(exclude_none=True)
                    except ValidationError:
                        retry_dict = retry_data
                    parsed_reactants = [
                        str(item).strip() for item in retry_dict.get("missing_reactants", [])
                        if isinstance(item, str) and str(item).strip()
                    ]
                    parsed_products = [
                        str(item).strip() for item in retry_dict.get("missing_products", [])
                        if isinstance(item, str) and str(item).strip()
                    ]
                    retry_commands = retry_dict.get("rdkit_cli_commands")
                    if isinstance(retry_commands, list):
                        parsed_cli_command_specs = list(retry_commands)
                    _attach_constraint_metadata(parsed_reactants, parsed_products)
                    continue  # Re-validate with corrected molecules.
            except Exception as retry_exc:
                report["reagent_retry_error"] = str(retry_exc)
            # If retry call itself failed, fall through to the abort path.

        # Final failure — no more retries.
        break

    # If we reach here, validation failed after all attempts.
    assert validation_payload is not None
    report.update(
        {
            "status": "failed",
            "error": validation_payload.get(
                "reason",
                "Proposed reagents did not yield a balanced reaction.",
            ),
        }
    )
    _attach_constraint_metadata(parsed_reactants, parsed_products)
    if _reagent_attempt > 0:
        report["reagent_retries"] = _reagent_attempt

    remaining_deficit = validation_payload.get("remaining_deficit", {})
    remaining_surplus = validation_payload.get("remaining_surplus", {})
    has_deficit = isinstance(remaining_deficit, dict) and bool(remaining_deficit)
    has_surplus = isinstance(remaining_surplus, dict) and bool(remaining_surplus)
    abort_severity = "hard" if has_deficit else "soft"
    report["abort_severity"] = abort_severity
    report["should_abort_mechanism"] = bool(has_deficit)
    report["balance_issues"] = {
        "remaining_deficit": remaining_deficit if isinstance(remaining_deficit, dict) else {},
        "remaining_surplus": remaining_surplus if isinstance(remaining_surplus, dict) else {},
    }
    if has_deficit:
        report["message"] = "Unable to balance required product-side atoms with suggested reagents; halt mechanism generation."
    elif has_surplus:
        report["message"] = "Suggested reagents leave surplus atoms; continuing with warning-level imbalance."
    else:
        report["message"] = "Suggested reagents could not be validated as balanced."

    if validation_payload.get("invalid_reagents"):
        report["invalid_reagents"] = validation_payload["invalid_reagents"]

    if executed_cli_commands:
        report["executed_cli_commands"] = executed_cli_commands
    if cli_failures:
        report["cli_failures"] = cli_failures
    if cli_applied_fixes:
        report["cli_applied_fixes"] = cli_applied_fixes

    return _serialise(report)


def predict_missing_reagents_for_candidate(
    *,
    current_state: List[str],
    resulting_state: List[str],
    failed_checks: Optional[List[str]] = None,
    validation_details: Optional[Dict[str, Any]] = None,
) -> str:
    """Scoped reagent/byproduct rescue for a single mechanism candidate.

    This delegates to ``predict_missing_reagents`` using the candidate step's
    ``current_state -> resulting_state`` transition as the balancing problem.
    """
    from mechanistic_agent.balance import assess_balance_diagnostics
    from mechanistic_agent.balance import merge_unique_species
    from skills.mechanistic.atom_balance_validation.validator import (
        BALANCE_POLICY,
        HYDROGEN_POLICY,
        INCLUDE_CHARGE,
        INCLUDE_HYDROGENS,
    )

    # Same counting policy as the atom-balance validator (all H + net charge): a
    # rescue that counts differently reports "balanced" for a step the validator
    # rejects (and vice versa), so nothing ever changes.
    balance_diagnostics = assess_balance_diagnostics(
        current_state,
        resulting_state,
        include_hydrogens=INCLUDE_HYDROGENS,
        include_charge=INCLUDE_CHARGE,
        left_label="current_state",
        right_label="resulting_state",
    )
    sanitized_current = [str(item) for item in balance_diagnostics.get("sanitized_left", [])]
    sanitized_resulting = [str(item) for item in balance_diagnostics.get("sanitized_right", [])]
    invalid_species = list(balance_diagnostics.get("invalid_species", []))
    if invalid_species or not sanitized_current or not sanitized_resulting:
        return _serialise(
            {
                "status": "failed",
                "error": "candidate_rescue_invalid_species",
                "invalid_species": invalid_species,
                "sanitized_current": sanitized_current,
                "sanitized_resulting": sanitized_resulting,
                "balance_diagnostics": balance_diagnostics,
                "add_reactants": [],
                "add_products": [],
            }
        )

    try:
        raw = predict_missing_reagents(
            starting_materials=sanitized_current,
            products=sanitized_resulting,
            conditions_guidance=json.dumps(
                {
                    "rescue_mode": True,
                    "failed_checks": list(failed_checks or []),
                    "validation_details": dict(validation_details or {}),
                    "balance_diagnostics": balance_diagnostics,
                }
            ),
        )
    except Exception as exc:
        return _serialise(
            {
                "status": "failed",
                "error": "candidate_rescue_exception",
                "message": str(exc),
                "add_reactants": [],
                "add_products": [],
            }
        )
    try:
        parsed = json.loads(raw)
    except Exception:
        return _serialise(
            {
                "status": "failed",
                "error": "candidate_rescue_parse_failure",
                "raw": raw,
                "add_reactants": [],
                "add_products": [],
            }
        )
    if not isinstance(parsed, dict):
        return _serialise(
            {
                "status": "failed",
                "error": "candidate_rescue_invalid_payload",
                "payload": parsed,
                "add_reactants": [],
                "add_products": [],
            }
        )

    raw_reactants = [
        str(item).strip()
        for item in parsed.get("suggested_reactants", [])
        if isinstance(item, str) and str(item).strip()
    ]
    raw_products = [
        str(item).strip()
        for item in parsed.get("suggested_products", [])
        if isinstance(item, str) and str(item).strip()
    ]

    def _normalise_species(smiles: str) -> str:
        canonical = _validate_smiles_with_rdkit(smiles, field_name="candidate_rescue_species")
        return str(canonical or smiles).strip()

    current_norm = {_normalise_species(item) for item in sanitized_current if str(item).strip()}
    resulting_norm = {_normalise_species(item) for item in sanitized_resulting if str(item).strip()}

    # Matches bare radical-atom SMILES like [N], [O], [C], [S] — no implicit H, no charge.
    # Charged ions ([Br-], [K+]) and protonated atoms ([NH4+]) are excluded by the pattern.
    _radical_atom_re = re.compile(r"^\[[A-Z][a-z]?\]$")

    def _sanitize_additions(
        items: List[str],
        *,
        cap: int,
        existing: set[str],
        side: str,
    ) -> Tuple[List[str], List[Dict[str, str]]]:
        kept: List[str] = []
        dropped: List[Dict[str, str]] = []
        seen: set[str] = set()
        for raw_item in items:
            value = _normalise_species(raw_item)
            if not value:
                continue
            # Reject reaction-SMILES strings that slipped through (> is not valid in molecule SMILES)
            if ">" in value:
                dropped.append({"species": value, "reason": "reaction_smiles_not_molecule", "side": side})
                continue
            # Reject bare radical atoms like [N], [O], [C] — chemically meaningless as byproducts
            if _radical_atom_re.match(value):
                dropped.append({"species": value, "reason": "bare_radical_atom", "side": side})
                continue
            if value in seen:
                dropped.append({"species": value, "reason": "duplicate_suggestion", "side": side})
                continue
            if value in existing:
                dropped.append({"species": value, "reason": "already_present", "side": side})
                seen.add(value)
                continue
            if len(kept) >= cap:
                dropped.append({"species": value, "reason": "cap_exceeded", "side": side})
                seen.add(value)
                continue
            kept.append(value)
            seen.add(value)
        return kept, dropped

    add_reactants, dropped_reactants = _sanitize_additions(
        raw_reactants,
        cap=2,
        existing=current_norm,
        side="reactant",
    )
    add_products, dropped_products = _sanitize_additions(
        raw_products,
        cap=2,
        existing=resulting_norm,
        side="product",
    )
    dropped_additions = dropped_reactants + dropped_products
    hint = None
    checks = set(failed_checks or [])
    if "mechanism_moves" in checks:
        hint = "Adjust the explicit mechanism moves so they match the bond changes in reaction_smirks."

    # The status describes the additions that survive the caps and filters
    # above, applied exactly as the coordinator applies them (merge_unique_species
    # onto the step's own states) and counted the way the validator counts them,
    # not the model's own claim: kept additions that still leave a residual are "partial".
    post_additions_balance = assess_balance_diagnostics(
        merge_unique_species([str(x) for x in current_state], add_reactants),
        merge_unique_species([str(x) for x in resulting_state], add_products),
        include_hydrogens=INCLUDE_HYDROGENS,
        include_charge=INCLUDE_CHARGE,
        left_label="current_state+add_reactants",
        right_label="resulting_state+add_products",
    )
    if add_reactants or add_products:
        status = "success" if post_additions_balance.get("balanced") else "partial"
    else:
        status = "balanced" if balance_diagnostics.get("balanced") else "no_additions"

    return _serialise(
        {
            "status": status,
            "model_status": str(parsed.get("status") or ""),
            "hydrogen_policy": HYDROGEN_POLICY,
            "balance_policy": BALANCE_POLICY,
            "post_additions_balance": {
                key: post_additions_balance.get(key)
                for key in ("balanced", "classification", "deficit", "surplus", "charge_delta", "error")
                if post_additions_balance.get(key) not in (None, {}, "")
            },
            "add_reactants": add_reactants,
            "add_products": add_products,
            "dropped_additions": dropped_additions,
            "balance_diagnostics": balance_diagnostics,
            "rescue_caps": {"reactants": 2, "products": 2},
            "dbe_adjustment_hint": hint,
            "source": "predict_missing_reagents",
            "raw": parsed,
        }
    )


def attempt_atom_mapping_for_step(
    *,
    current_state: List[str],
    resulting_state: List[str],
) -> str:
    """Map atoms between step-level reactant and product states for loop guidance."""
    raw = attempt_atom_mapping(current_state, resulting_state)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"status": "failed", "error": "step_mapping_parse_failure", "raw": raw}
    if not isinstance(parsed, dict):
        parsed = {"status": "failed", "error": "step_mapping_invalid_payload", "raw": parsed}

    mapped_atoms = parsed.get("llm_response", {}).get("mapped_atoms")
    if not isinstance(mapped_atoms, list):
        mapped_atoms = []
    compact = []
    lineage_by_species: Dict[str, Dict[str, Any]] = {}
    for item in mapped_atoms[:12]:
        if not isinstance(item, dict):
            continue
        product_atom = item.get("product_atom")
        src = item.get("source") if isinstance(item.get("source"), dict) else {}
        product_species = str(product_atom or "").split("#", 1)[0] if product_atom else ""
        source_species = str(src.get("smiles") or "").strip()
        if product_species:
            summary = lineage_by_species.setdefault(
                product_species,
                {
                    "product_species": product_species,
                    "source_species": [],
                    "mapped_atom_count": 0,
                },
            )
            if source_species and source_species not in summary["source_species"]:
                summary["source_species"].append(source_species)
            summary["mapped_atom_count"] += 1
        compact.append(
            {
                "product_atom": product_atom,
                "source_smiles": src.get("smiles"),
                "source_atom_index": src.get("atom_index"),
            }
        )
    raw_confidence = parsed.get("llm_response", {}).get("confidence")
    confidence = _normalise_mapping_confidence(raw_confidence, default=0.0)

    return _serialise(
        {
            "status": parsed.get("status", "success"),
            "confidence": confidence,
            "raw_confidence": raw_confidence,
            "current_state": list(current_state),
            "resulting_state": list(resulting_state),
            "compact_mapped_atoms": compact,
            "species_lineage_summary": list(lineage_by_species.values()),
            "unmapped_atoms": parsed.get("llm_response", {}).get("unmapped_atoms", []),
            "raw": parsed,
        }
    )


def select_reaction_type(
    *,
    starting_materials: List[str],
    products: List[str],
    balance_analysis: Optional[Dict[str, Any]] = None,
    functional_groups: Optional[Dict[str, Any]] = None,
    ph_recommendation: Optional[Dict[str, Any]] = None,
    initial_conditions: Optional[Dict[str, Any]] = None,
    missing_reagents: Optional[Dict[str, Any]] = None,
    atom_mapping: Optional[Dict[str, Any]] = None,
) -> str:
    """Map the reaction to one known mechanism type label or ``no_match``."""

    catalog = load_reaction_type_catalog_for_runtime()
    templates = list(catalog.get("templates") or [])
    taxonomy_by_label = dict(catalog.get("by_label") or {})
    taxonomy_by_id = dict(catalog.get("by_id") or {})
    choices = list_reaction_type_choices(catalog)

    reaction_type_model = _resolve_step_model(
        "reaction_type_mapping", "MECHANISTIC_REACTION_TYPE_MODEL"
    )
    user_api_key = _get_user_api_key_for_model(reaction_type_model)
    api_key = get_model_api_key(reaction_type_model, user_key=user_api_key)
    if not api_key:
        return _serialise(
            {
                "status": "fallback",
                "selected_label_exact": "no_match",
                "selected_type_id": None,
                "confidence": 0.0,
                "rationale": (
                    f"{get_provider_label(reaction_type_model)} API key not configured; "
                    "reaction type mapping skipped."
                ),
                "top_candidates": [],
                "selected_template": None,
                "available_reaction_type_count": len(templates),
                "model_used": reaction_type_model,
                "tool_calling_used": False,
            }
        )

    taxonomy_lines: List[str] = []
    for item in choices:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label_exact") or "").strip()
        type_id = str(item.get("type_id") or "").strip()
        template = taxonomy_by_id.get(type_id) or {}
        step_hint = int(template.get("suitable_step_count") or 0)
        group = str(item.get("canonical_group") or "").strip()
        taxonomy_lines.append(f"- {type_id}: {label} | group={group} | steps≈{step_hint}")

    system_prompt = (
        "You are an expert mechanistic chemist. Select the single best mechanism type from the "
        "provided taxonomy for the reaction. Use one exact label from the provided list, or "
        "return 'no_match' if none fit well. Do not invent new labels."
    )
    system_prompt = compose_system_prompt(
        call_name="select_reaction_type",
        dynamic_system_prompt=system_prompt,
    )

    context_payload = {
        "balance_analysis": balance_analysis or {},
        "functional_groups": functional_groups or {},
        "ph_recommendation": ph_recommendation or {},
        "initial_conditions": initial_conditions or {},
        "missing_reagents": missing_reagents or {},
        "atom_mapping": atom_mapping or {},
    }
    human_prompt = (
        "Map this reaction to one known mechanism type.\n\n"
        f"Starting materials: {starting_materials}\n"
        f"Products: {products}\n\n"
        "Context from prior analysis steps:\n"
        f"{json.dumps(context_payload, sort_keys=True)}\n\n"
        "Allowed taxonomy labels (exact text):\n"
        + "\n".join(taxonomy_lines)
        + "\n\nChoose one exact label or 'no_match'."
    )
    few_shot_block = format_few_shot_block("select_reaction_type")
    if few_shot_block:
        human_prompt += f"\n\n{few_shot_block}\n"

    use_forced_tools = adapter_supports_forced_tools(reaction_type_model)
    if not use_forced_tools:
        human_prompt += (
            "\n\nReturn JSON only with keys: selected_label_exact, selected_type_id, confidence, "
            "rationale, top_candidates."
        )

    model_used = reaction_type_model
    error_messages: List[str] = []
    response: Any = None
    usage: Optional[Dict[str, Any]] = None
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": human_prompt},
    ]

    try:
        llm_kwargs: Dict[str, Any] = {"model": reaction_type_model}
        _apply_reasoning_kwargs(
            llm_kwargs,
            reaction_type_model,
            os.getenv("MECHANISTIC_REACTION_TYPE_REASONING"),
        )
        _apply_output_token_cap(llm_kwargs, reaction_type_model)
        llm = get_chat_model(
            reaction_type_model,
            temperature=None,
            model_kwargs=llm_kwargs.get("model_kwargs"),
            user_api_key=user_api_key,
        )
        if use_forced_tools:
            response = llm.invoke(
                messages,
                tools=[REACTION_TYPE_SELECTION_TOOL],
                tool_choice=build_tool_choice("reaction_type_selection_result"),
            )
        else:
            response = llm.invoke(messages)
    except Exception as primary_error:
        error_messages.append(f"{reaction_type_model}: {primary_error}")
        if use_forced_tools:
            fallback_model = get_fallback_model(family=get_model_family(reaction_type_model))
            if fallback_model == reaction_type_model:
                fallback_model = get_fallback_model()
            if fallback_model != reaction_type_model:
                try:
                    fallback_user_key = _get_user_api_key_for_model(fallback_model)
                    fallback_kwargs: Dict[str, Any] = {"model": fallback_model}
                    _apply_output_token_cap(fallback_kwargs, fallback_model)
                    fallback_llm = get_chat_model(
                        fallback_model,
                        temperature=None,
                        model_kwargs=fallback_kwargs.get("model_kwargs"),
                        user_api_key=fallback_user_key,
                    )
                    response = fallback_llm.invoke(
                        messages,
                        tools=[REACTION_TYPE_SELECTION_TOOL],
                        tool_choice=build_tool_choice("reaction_type_selection_result"),
                    )
                    model_used = fallback_model
                except Exception as fallback_error:
                    error_messages.append(f"{fallback_model}: {fallback_error}")
                    response = None

    def _normalise_selection(parsed: ReactionTypeSelectionPayload) -> Dict[str, Any]:
        selected_label = str(parsed.selected_label_exact or "").strip()
        selected_type_id = parsed.selected_type_id
        if selected_label.lower() == "no_match":
            selected_label = "no_match"
            selected_type_id = None
        elif selected_label not in taxonomy_by_label and selected_type_id in taxonomy_by_id:
            selected_label = str(
                (taxonomy_by_id.get(selected_type_id) or {}).get("label_exact") or selected_label
            )
        elif selected_label not in taxonomy_by_label:
            for label in taxonomy_by_label:
                if label.casefold() == selected_label.casefold():
                    selected_label = label
                    break

        if selected_label != "no_match" and selected_label not in taxonomy_by_label:
            selected_label = "no_match"
            selected_type_id = None

        selected_template = (
            dict(taxonomy_by_label[selected_label])
            if selected_label != "no_match"
            else None
        )
        if selected_template is not None:
            selected_type_id = str(selected_template.get("type_id") or selected_type_id or "")

        top_candidates: List[Dict[str, Any]] = []
        for item in parsed.top_candidates[:3]:
            label = str(item.label_exact or "").strip()
            if not label:
                continue
            if label.lower() != "no_match" and label not in taxonomy_by_label:
                continue
            top_candidates.append(
                {
                    "label_exact": label,
                    "type_id": item.type_id,
                    "confidence": (
                        None if item.confidence is None else max(0.0, min(1.0, float(item.confidence)))
                    ),
                }
            )

        return {
            "selected_label_exact": selected_label,
            "selected_type_id": selected_type_id,
            "confidence": max(0.0, min(1.0, float(parsed.confidence))),
            "rationale": str(parsed.rationale or "").strip(),
            "top_candidates": top_candidates,
            "selected_template": (
                compact_template_for_prompt(selected_template)
                if selected_template is not None
                else None
            ),
        }

    try:
        if response is None:
            raise RuntimeError("; ".join(error_messages) if error_messages else "LLM returned no response")

        usage = getattr(response, "usage", None)
        raw_response_text = ""
        structured: Optional[Dict[str, Any]] = None
        schema_validation: Optional[Dict[str, str]] = None

        if use_forced_tools and hasattr(response, "tool_calls") and response.tool_calls:
            try:
                parsed_tc = json.loads(response.tool_calls[0]["arguments"])
                parsed_tc.pop("text", None)
                structured = _normalise_selection(
                    ReactionTypeSelectionPayload.model_validate(parsed_tc)
                )
                schema_validation = {
                    "status": "ok",
                    "validator": "ReactionTypeSelectionPayload",
                    "source": "tool_call",
                }
            except ValidationError as exc:
                schema_validation = {
                    "status": "fallback",
                    "validator": "ReactionTypeSelectionPayload",
                    "source": "tool_call",
                    "error": _summarise_validation_error(exc),
                }

        if structured is None:
            raw_response_text = extract_text_content(response) or ""
            if raw_response_text:
                try:
                    maybe_json = json.loads(raw_response_text)
                except json.JSONDecodeError:
                    maybe_json = None
                if isinstance(maybe_json, dict):
                    try:
                        structured = _normalise_selection(
                            ReactionTypeSelectionPayload.model_validate(maybe_json)
                        )
                        schema_validation = {
                            "status": "ok",
                            "validator": "ReactionTypeSelectionPayload",
                            "source": "text_json",
                        }
                    except ValidationError as exc:
                        schema_validation = {
                            "status": "fallback",
                            "validator": "ReactionTypeSelectionPayload",
                            "source": "text_json",
                            "error": _summarise_validation_error(exc),
                        }

        if structured is None:
            raw_text = (raw_response_text or "").strip()
            matched_label = None
            for label in taxonomy_by_label:
                if label and label in raw_text:
                    matched_label = label
                    break
            if matched_label is None and "no_match" in raw_text.lower():
                matched_label = "no_match"
            matched_label = matched_label or "no_match"
            template = taxonomy_by_label.get(matched_label) if matched_label != "no_match" else None
            structured = {
                "selected_label_exact": matched_label,
                "selected_type_id": (
                    str((template or {}).get("type_id") or "")
                    if template is not None
                    else None
                ),
                "confidence": 0.35,
                "rationale": "Fallback parse due to invalid structured response.",
                "top_candidates": [],
                "selected_template": (
                    compact_template_for_prompt(template) if template is not None else None
                ),
            }

        result: Dict[str, Any] = {
            "status": "success",
            "selected_label_exact": structured.get("selected_label_exact"),
            "selected_type_id": structured.get("selected_type_id"),
            "confidence": structured.get("confidence"),
            "rationale": structured.get("rationale"),
            "top_candidates": structured.get("top_candidates", []),
            "selected_template": structured.get("selected_template"),
            "available_reaction_type_count": len(templates),
            "taxonomy_labels": [str(item.get("label_exact") or "") for item in choices],
            "model_used": model_used,
            "tool_calling_used": use_forced_tools,
        }
        if raw_response_text:
            result["raw_response"] = raw_response_text
        if schema_validation:
            result["schema_validation"] = schema_validation
        if usage:
            result["_llm_usage"] = usage
        if error_messages and model_used != reaction_type_model:
            result["note"] = "; ".join(error_messages)
        return _serialise(result)
    except Exception as exc:
        fallback_result: Dict[str, Any] = {
            "status": "fallback",
            "selected_label_exact": "no_match",
            "selected_type_id": None,
            "confidence": 0.0,
            "rationale": f"Reaction type mapping fallback due to error: {exc}",
            "top_candidates": [],
            "selected_template": None,
            "available_reaction_type_count": len(templates),
            "model_used": model_used,
            "tool_calling_used": use_forced_tools,
            "error_details": error_messages,
        }
        # A real model call (primary or fallback-model) may have already
        # returned usage before a downstream parsing error was raised; do
        # not drop those tokens from the call/usage counter.
        if usage:
            fallback_result["_llm_usage"] = usage
        return _serialise(fallback_result)


def _score_protonation(smiles: str) -> Tuple[int, int]:
    """Score a SMILES string for acidic and basic character.
    
    Returns a tuple of (acid_score, base_score) where higher scores indicate
    stronger acidic or basic character.
    """
    _require_rdkit()
    
    mol = _mol_from_smiles(smiles)
    acid_score = 0
    base_score = 0
    
    # Common acidic functional groups
    acid_patterns = [
        # Carboxylic acids
        "[CX3](=[OX1])[OX2H1]",
        # Phenols
        "[cX3]1[cX3][cX3][cX3][cX3][cX3]1[OX2H1]",
        # Sulfonic acids
        "[SX4](=[OX1])(=[OX1])[OX2H1]",
        # Phosphoric acids
        "[PX4](=[OX1])([OX2H1])[OX2H1]",
        # Thiols (weak acids)
        "[SX2H1]",
    ]
    
    # Common basic functional groups
    base_patterns = [
        # Primary amines
        "[NX3H2]",
        # Secondary amines  
        "[NX3H1]",
        # Tertiary amines
        "[NX3H0]",
        # Pyridine-like nitrogens
        "[nX3]",
        # Guanidine
        "[NX3H1][CX3](=[NX3H1])[NX3H1]",
        # Simple ammonia/amine groups (more general)
        "[NX3]",
    ]
    
    for pattern in acid_patterns:
        try:
            matches = mol.GetSubstructMatches(Chem.MolFromSmarts(pattern))
            acid_score += len(matches)
        except Exception:
            continue
    
    for pattern in base_patterns:
        try:
            matches = mol.GetSubstructMatches(Chem.MolFromSmarts(pattern))
            base_score += len(matches)
        except Exception:
            continue
    
    return acid_score, base_score


def recommend_ph(starting_materials: List[str], products: List[str], fallback_ph: Optional[float]) -> str:
    """Estimate a pH window when none is supplied, optionally via Dimorphite-DL."""
    if fallback_ph is not None:
        return _serialise({
            "provided_ph": fallback_ph,
            "recommended": fallback_ph,
            "source": "user",
        })

    if _dimorphite_protonate_smiles is not None:  # pragma: no cover - depends on optional package
        # dimorphite_dl 2.0+ exposes protonate_smiles(smiles, ph_min, ph_max, ...)
        # -> list[str] of protonation-state SMILES variants observed across the
        # requested pH window, in place of the removed DimorphiteDL().protonate()
        # class API.
        protonation_profiles: Dict[str, List[str]] = {}
        for smiles_list in (starting_materials, products):
            for smiles in smiles_list:
                if smiles in protonation_profiles:
                    continue
                try:
                    variants = _dimorphite_protonate_smiles(smiles, ph_min=0.0, ph_max=14.0)
                    protonation_profiles[smiles] = list(variants)
                except Exception as exc:  # pragma: no cover - defensive
                    protonation_profiles[smiles] = [f"error: {exc}"]
        return _serialise({
            "recommended": "see_profiles",
            "source": "dimorphite_dl",
            "profiles": protonation_profiles,
        })

    # Fallback heuristic when Dimorphite-DL is unavailable.
    acid_score = 0
    base_score = 0
    for smiles in starting_materials + products:
        acids, bases = _score_protonation(smiles)
        acid_score += acids
        base_score += bases

    if acid_score > base_score:
        recommended = (2.0, 5.0)
        rationale = "acidic functional groups dominate"
    elif base_score > acid_score:
        recommended = (9.0, 12.0)
        rationale = "basic amine-like groups dominate"
    else:
        recommended = (6.0, 8.0)
        rationale = "no clear acid/base dominance"

    return _serialise({
        "recommended_range": recommended,
        "source": "heuristic",
        "acidic_score": acid_score,
        "basic_score": base_score,
        "rationale": rationale,
    })


# Priority order matters: specific subclasses go before broad parent classes
FUNCTIONAL_GROUPS = [
    # very specific / high-priority
    ("nitro", ("[N+](=O)[O-]",), True),
    ("acyl_halide", ("[CX3](=O)[F,Cl,Br,I]",), True),
    ("anhydride", ("[CX3](=O)O[CX3](=O)",), True),

    # sulfur(VI/IV)
    ("sulfonic_acid", ("[SX4](=O)(=O)[OX2H,OX1-]",), True),
    ("sulfonate_ester", ("[SX4](=O)(=O)[OX2][#6]",), True),
    ("sulfonamide", ("[SX4](=O)(=O)[NX3;H0,H1,H2]",), True),
    ("sulfone", ("[SX4](=O)(=O)([!O])[!O]",), True),
    ("sulfoxide", ("[SX3](=O)([!O])[!O]",), True),

    # carbonyl-derived
    ("carboxylic_acid", ("[CX3](=O)[OX2H,OX1-]",), True),
    ("thioester", ("[CX3](=O)[SX2][#6]",), True),
    ("carbamate", ("[NX3][CX3](=O)[OX2][#6]",), True),
    ("lactone", ("[OX2;R][CX3;R](=O)",), True),
    ("ester", ("[CX3](=O)[OX2][#6]",), True),

    ("imide", ("[CX3](=O)[NX3][CX3](=O)",), True),
    ("urea", ("[NX3][CX3](=O)[NX3]",), True),
    ("lactam", ("[NX3;R][CX3;R](=O)",), True),
    ("amide", ("[CX3](=O)[NX3;H0,H1,H2]",), True),

    ("aldehyde", ("[CX3H1](=O)[#6,#1]",), True),
    ("ketone", ("[#6][CX3](=O)[#6]",), True),

    # cumulenes / C=N / C#N family
    ("isocyanate", ("[NX2]=[CX2]=[OX1]",), True),
    ("isothiocyanate", ("[NX2]=[CX2]=[SX1]",), True),
    ("amidine", ("[NX3][CX3]=[NX2]",), True),
    ("guanidine", ("[NX3][CX3](=[NX2])[NX3]",), True),
    ("imine", ("[CX3]=[NX2]",), True),
    ("nitrile", ("[CX2]#N",), True),
    ("azo", ("[NX2]=[NX2]",), True),

    # sulfur(II)
    ("thiol", ("[SX2H][#6]",), True),
    ("disulfide", ("[SX2][SX2]",), True),
    ("sulfide", ("[SX2]([#6])[#6]",), True),

    # oxygen
    ("phenol", ("[OX2H]c",), True),
    ("alcohol", ("[OX2H][CX4]",), True),
    ("ether", ("[OD2]([#6])[#6]",), True),
    ("epoxide", ("[OX2r3]1[#6r3][#6r3]1",), True),

    # nitrogen
    ("quaternary_ammonium", ("[NX4+]",), True),
    ("ammonium", ("[NX3+;H3,H2,H1]",), True),
    (
        "amine",
        (
            "[NX3;H2,H1,H0;+0;!$(N-[C,S,P]=O);!$(N-[S](=O)(=O));!$(N=C);!$(N#*)]",
        ),
        True,
    ),

    # halides / boron — alkyl_halide: consume=False so C-Br matches when C is shared with alcohol (e.g. CC(O)Br)
    ("alkyl_halide", ("[CX4][F,Cl,Br,I]",), False),
    ("boronic_acid", ("[BX3]([OX2H])[OX2H]",), True),
    ("boronate_ester", ("[BX3]([OX2][#6])[OX2][#6]",), True),

    # overlapping scaffold/motif descriptors
    # keep these last and non-consuming
    ("aromatic_ring", ("a1aaaaa1",), False),  # benzene-like 6-membered aromatic ring
    ("alkene", ("[CX3]=[CX3]",), False),
    ("alkyne", ("[CX2]#[CX2]",), False),
]

_FUNCTIONAL_GROUP_LABELS: Dict[str, str] = {
    "acyl_halide": "acyl halide",
    "alcohol": "alcohol",
    "aldehyde": "aldehyde",
    "alkene": "alkene",
    "alkyl_halide": "alkyl halide",
    "alkyne": "alkyne",
    "amide": "amide",
    "amidine": "amidine",
    "amine": "amine",
    "ammonium": "ammonium",
    "anhydride": "anhydride",
    "aromatic_ring": "aromatic ring",
    "azo": "azo",
    "boronate_ester": "boronate ester",
    "boronic_acid": "boronic acid",
    "carbamate": "carbamate",
    "carboxylic_acid": "carboxylic acid",
    "disulfide": "disulfide",
    "epoxide": "epoxide",
    "ester": "ester",
    "ether": "ether",
    "guanidine": "guanidine",
    "imide": "imide",
    "imine": "imine",
    "isocyanate": "isocyanate",
    "isothiocyanate": "isothiocyanate",
    "ketone": "ketone",
    "lactam": "lactam",
    "lactone": "lactone",
    "nitrile": "nitrile",
    "nitro": "nitro",
    "phenol": "phenol",
    "quaternary_ammonium": "quaternary ammonium",
    "sulfide": "sulfide",
    "sulfonate_ester": "sulfonate ester",
    "sulfonamide": "sulfonamide",
    "sulfonic_acid": "sulfonic acid",
    "sulfone": "sulfone",
    "sulfoxide": "sulfoxide",
    "thioester": "thioester",
    "thiol": "thiol",
    "urea": "urea",
}

_FUNCTIONAL_GROUP_PRIORITY: Tuple[str, ...] = (
    "nitro",
    "acyl_halide",
    "anhydride",
    "sulfonic_acid",
    "sulfonate_ester",
    "sulfonamide",
    "sulfone",
    "sulfoxide",
    "carboxylic_acid",
    "thioester",
    "carbamate",
    "lactone",
    "ester",
    "imide",
    "urea",
    "lactam",
    "amide",
    "aldehyde",
    "ketone",
    "isocyanate",
    "isothiocyanate",
    "amidine",
    "guanidine",
    "imine",
    "nitrile",
    "azo",
    "thiol",
    "disulfide",
    "sulfide",
    "phenol",
    "alcohol",
    "ether",
    "epoxide",
    "quaternary_ammonium",
    "ammonium",
    "amine",
    "alkyl_halide",
    "boronic_acid",
    "boronate_ester",
    "aromatic_ring",
    "alkene",
    "alkyne",
)


_COMPILED_FG = None


@lru_cache(maxsize=1)
def _get_compiled_functional_groups() -> List[Tuple[str, List[Any], bool]]:
    """Compile SMARTS definitions once for functional-group fingerprinting.
    
    Returns list of (name, compiled_patterns_list, consume_flag) tuples.
    """
    global _COMPILED_FG
    if _COMPILED_FG is not None:
        return _COMPILED_FG

    _require_rdkit()
    compiled: List[Tuple[str, List[Any], bool]] = []
    for name, smarts_list, consume in FUNCTIONAL_GROUPS:
        compiled_patterns: List[Any] = []
        for smarts in smarts_list:
            try:
                pattern = Chem.MolFromSmarts(smarts)
            except Exception:
                pattern = None
            if pattern is not None:
                compiled_patterns.append(pattern)
        if compiled_patterns:
            compiled.append((name, compiled_patterns, consume))
        else:
            logger.warning("No valid SMARTS compiled for functional group '%s'", name)
    _COMPILED_FG = compiled
    return compiled


def _functional_group_fingerprint(smiles: Iterable[str]) -> Dict[str, Dict[str, int]]:
    """Return raw functional group counts for each SMILES string provided.
    
    Uses priority-based atom consumption: specific subclasses consume atoms
    before broad parent classes, preventing double-counting.
    """
    _require_rdkit()
    compiled_groups = _get_compiled_functional_groups()
    summary: Dict[str, Dict[str, int]] = {}
    
    for s in smiles:
        source_smiles = str(s or "").strip()
        candidate = _normalize_smiles_for_fg_matching(source_smiles)
        mol = _mol_from_smiles(candidate)
        if mol is None:
            continue
            
        claimed_atoms = set()
        matches_by_group = defaultdict(list)
        seen_atomsets_by_group = defaultdict(set)
        
        for name, patterns, consume in compiled_groups:
            for patt in patterns:
                for match in mol.GetSubstructMatches(patt, uniquify=True):
                    atomset = frozenset(match)
                    
                    # dedupe same atom set within a label
                    if atomset in seen_atomsets_by_group[name]:
                        continue
                    
                    # priority-based exclusion for consuming groups
                    if consume and (set(match) & claimed_atoms):
                        continue
                    
                    matches_by_group[name].append(match)
                    seen_atomsets_by_group[name].add(atomset)
                    
                    if consume:
                        claimed_atoms.update(match)
        
        # Convert to count dict
        counts: Dict[str, int] = {name: len(matches) for name, matches in matches_by_group.items()}
        summary[source_smiles] = counts
    
    return summary


def _normalize_smiles_for_fg_matching(smiles: str) -> str:
    """Strip atom maps before SMARTS matching while preserving broad parseability."""

    candidate = str(smiles or "").strip()
    if not candidate:
        return ""
    try:
        cleaned = remove_mapping_and_canonicalize(candidate)
    except Exception:
        cleaned = candidate
    cleaned = str(cleaned or "").strip()
    return cleaned or candidate


def find_functional_groups(smiles: str) -> Dict[str, List[Tuple[int, ...]]]:
    """
    Return accepted matches after priority-based atom consumption.

    Output format:
    {
        "amide": [(atom_idx1, atom_idx2, ...), ...],
        "aromatic_ring": [(...), (...)]
    }
    """
    _require_rdkit()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles}")

    compiled_groups = _get_compiled_functional_groups()
    claimed_atoms = set()
    matches_by_group = defaultdict(list)
    seen_atomsets_by_group = defaultdict(set)

    for name, patterns, consume in compiled_groups:
        for patt in patterns:
            for match in mol.GetSubstructMatches(patt, uniquify=True):
                atomset = frozenset(match)

                # dedupe same atom set within a label
                if atomset in seen_atomsets_by_group[name]:
                    continue

                # priority-based exclusion for consuming groups
                if consume and (set(match) & claimed_atoms):
                    continue

                matches_by_group[name].append(match)
                seen_atomsets_by_group[name].add(atomset)

                if consume:
                    claimed_atoms.update(match)

    return dict(matches_by_group)


def count_functional_groups(smiles: str) -> Dict[str, int]:
    """
    Count accepted matches after priority resolution.
    """
    found = find_functional_groups(smiles)
    return {name: len(matches) for name, matches in found.items()}


def _aggregate_functional_group_counts(summary: Mapping[str, Mapping[str, int]]) -> Dict[str, int]:
    totals: Counter = Counter()
    for groups in summary.values():
        for label, count in groups.items():
            totals[str(label)] += int(count or 0)
    return dict(totals)


def _ordered_functional_groups(labels: Iterable[str]) -> List[str]:
    preferred = {label: index for index, label in enumerate(_FUNCTIONAL_GROUP_PRIORITY)}
    return sorted(
        {str(label) for label in labels if str(label).strip()},
        key=lambda label: (preferred.get(label, len(preferred)), _FUNCTIONAL_GROUP_LABELS.get(label, label)),
    )


def _functional_group_display_name(label: str) -> str:
    return _FUNCTIONAL_GROUP_LABELS.get(label, str(label or "").replace("_", " "))


def _functional_group_transformation_candidates(consumed: Sequence[str], formed: Sequence[str]) -> List[str]:
    candidates: List[str] = []
    if consumed and formed:
        for left in consumed:
            for right in formed:
                phrase = f"{_functional_group_display_name(left)} -> {_functional_group_display_name(right)}"
                if phrase not in candidates:
                    candidates.append(phrase)
    elif formed:
        for right in formed:
            phrase = f"Formation of {_functional_group_display_name(right)}"
            if phrase not in candidates:
                candidates.append(phrase)
    elif consumed:
        for left in consumed:
            phrase = f"Loss of {_functional_group_display_name(left)}"
            if phrase not in candidates:
                candidates.append(phrase)
    return candidates


def classify_functional_group_transformation(
    starting_materials: Sequence[str],
    products: Sequence[str],
) -> Dict[str, Any]:
    """Describe the likely functional-group transformation for a reaction.

    This helper strips atom maps before matching SMARTS patterns so it is safe to
    use with mapped mechanism states and display-oriented example records.
    """

    start_clean = [item for item in (_normalize_smiles_for_fg_matching(s) for s in starting_materials) if item]
    product_clean = [item for item in (_normalize_smiles_for_fg_matching(s) for s in products) if item]

    start_summary = _functional_group_fingerprint(start_clean) if start_clean else {}
    product_summary = _functional_group_fingerprint(product_clean) if product_clean else {}
    start_counts = _aggregate_functional_group_counts(start_summary)
    product_counts = _aggregate_functional_group_counts(product_summary)

    all_groups = set(start_counts) | set(product_counts)
    consumed = _ordered_functional_groups(
        label for label in all_groups if start_counts.get(label, 0) > product_counts.get(label, 0)
    )
    formed = _ordered_functional_groups(
        label for label in all_groups if product_counts.get(label, 0) > start_counts.get(label, 0)
    )
    shared = _ordered_functional_groups(
        label
        for label in all_groups
        if start_counts.get(label, 0) > 0 and product_counts.get(label, 0) > 0
    )

    candidates = _functional_group_transformation_candidates(consumed, formed)
    uncertain = len(candidates) > 1 or (not candidates and len(shared) > 1)
    uncertainty_note = ""
    if len(candidates) > 1:
        uncertainty_note = (
            "Multiple functional-group transformations matched the stripped SMILES; "
            "treat the label as a best-effort description."
        )
    elif not candidates and len(shared) > 1:
        uncertainty_note = (
            "Multiple functional groups persist across the reaction, so the dominant "
            "transformation is unclear from SMARTS alone."
        )

    if candidates:
        label = candidates[0]
    elif shared:
        label = f"Retained {_functional_group_display_name(shared[0])}"
    else:
        label = "No clear functional-group change"

    llm_summary = f"Functional-group transformation label: {label}."
    if candidates and len(candidates) > 1:
        llm_summary += f" Alternatives: {', '.join(candidates[1:4])}."
    if uncertainty_note:
        llm_summary += f" {uncertainty_note}"

    return {
        "label": label,
        "label_candidates": candidates,
        "uncertain": uncertain,
        "uncertainty_note": uncertainty_note,
        "starting_materials_stripped": start_clean,
        "products_stripped": product_clean,
        "starting_group_counts": start_counts,
        "product_group_counts": product_counts,
        "consumed_groups": consumed,
        "formed_groups": formed,
        "shared_groups": shared,
        "llm_summary": llm_summary,
    }


_FUNCTIONAL_GROUP_HISTORY: deque[Tuple[Tuple[str, ...], Dict[str, Dict[str, int]], str]] = deque(maxlen=6)


def _record_functional_group_summary(
    smiles: Sequence[str], summary: Dict[str, Dict[str, int]], origin: str
) -> None:
    """Cache functional group fingerprints for reuse between tool calls."""

    snapshot = {sm: dict(groups) for sm, groups in summary.items()}
    _FUNCTIONAL_GROUP_HISTORY.append((tuple(smiles), snapshot, origin))


def _retrieve_functional_group_context(
    smiles: Sequence[str],
) -> Tuple[Dict[str, Dict[str, int]], str]:
    """Return cached functional group fingerprints when available."""

    smiles_list = list(smiles)
    if not smiles_list:
        return {}, "no molecules supplied"

    unique_smiles = list(dict.fromkeys(smiles_list))
    target_set = set(unique_smiles)

    aggregated: Dict[str, Dict[str, int]] = {}
    aggregated_origins: set[str] = set()

    for cached_smiles, summary, origin in reversed(_FUNCTIONAL_GROUP_HISTORY):
        available = set(summary.keys())
        if target_set.issubset(available):
            filtered = {sm: dict(summary[sm]) for sm in unique_smiles if sm in summary}
            source = (
                "from prior fingerprint_functional_groups tool call"
                if origin == "tool"
                else "from cached functional group analysis"
            )
            _record_functional_group_summary(unique_smiles, filtered, origin)
            return filtered, source

        used_entry = False
        for sm in unique_smiles:
            if sm in summary and sm not in aggregated:
                aggregated[sm] = dict(summary[sm])
                used_entry = True
        if used_entry:
            aggregated_origins.add(origin)
        if len(aggregated) == len(target_set):
            source = (
                "from prior fingerprint_functional_groups tool call"
                if aggregated_origins == {"tool"}
                else "from cached functional group analysis"
            )
            _record_functional_group_summary(unique_smiles, aggregated, "cached_combo")
            return aggregated, source

    computed = _functional_group_fingerprint(unique_smiles)
    _record_functional_group_summary(unique_smiles, computed, "computed")
    return computed, "computed directly for this atom mapping step"


_INITIAL_CONDITION_HISTORY: deque[Dict[str, Any]] = deque(maxlen=6)


def _record_initial_condition_summary(
    starting_materials: Sequence[str],
    products: Sequence[str],
    payload: Mapping[str, Any],
    source: str,
) -> None:
    """Store the latest initial condition assessment for reuse across tools."""

    try:
        canonical_payload: Dict[str, Any] = json.loads(_serialise(dict(payload)))
    except Exception:
        canonical_payload = dict(payload)

    entry = {
        "starting_materials": tuple(starting_materials),
        "products": tuple(products),
        "payload": canonical_payload,
        "source": source,
    }

    # Remove any existing entry for the same reaction snapshot
    existing_indices = [
        idx
        for idx, cached in enumerate(_INITIAL_CONDITION_HISTORY)
        if cached.get("starting_materials") == entry["starting_materials"]
        and cached.get("products") == entry["products"]
    ]
    for idx in reversed(existing_indices):
        try:
            del _INITIAL_CONDITION_HISTORY[idx]
        except IndexError:  # pragma: no cover - defensive removal
            continue

    _INITIAL_CONDITION_HISTORY.append(entry)


def _retrieve_initial_condition_context(
    starting_materials: Sequence[str],
    products: Sequence[str],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return the most recent initial condition payload if available."""

    target_reactants = tuple(starting_materials)
    target_products = tuple(products)

    for cached in reversed(_INITIAL_CONDITION_HISTORY):
        if (
            cached.get("starting_materials") == target_reactants
            and cached.get("products") == target_products
        ):
            payload = cached.get("payload")
            if isinstance(payload, dict):
                return dict(payload), str(cached.get("source", "cached"))
            break

    return None, "unavailable"


def fingerprint_functional_groups(smiles: List[str]) -> str:
    """Return a qualitative functional group summary for each SMILES."""
    result = _functional_group_fingerprint(smiles)
    _record_functional_group_summary(smiles, result, "tool")
    return _serialise({"functional_groups": result})


class MechanismIntermediate(BaseModel):
    """Structured representation of a single mechanistic intermediate."""

    model_config = ConfigDict(extra="ignore")

    smiles: str = Field(..., description="SMILES string for the proposed intermediate.")
    type: Optional[str] = Field(
        default=None, description="Optional short label describing the intermediate type."
    )
    note: Optional[str] = Field(
        default=None, description="Optional short rationale for the intermediate."
    )

    @field_validator("smiles")
    @classmethod
    def _validate_smiles(cls, value: str) -> str:
        text = str(value or "").strip()
        corrected, _ = _apply_smiles_correction(text)
        text = corrected
        if not _looks_like_smiles(text):
            raise ValueError(f"intermediate.smiles is not SMILES-like: {text}")
        if Chem is not None:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                raise ValueError(f"intermediate.smiles failed RDKit validation: {text}")
            return Chem.MolToSmiles(mol) or text
        return text


class MechanismStepCandidate(BaseModel):
    """Structured ranked candidate for multi-candidate mechanism proposals."""

    model_config = ConfigDict(extra="ignore")

    rank: int
    intermediate_smiles: str
    reaction_description: str
    reaction_smirks: Optional[str] = None
    electron_pushes: List[Dict[str, object]] = Field(default_factory=list)
    resulting_state: Optional[List[str]] = None
    rdkit_cli_commands: List[RdkitCliCommandSpec] = Field(default_factory=list)
    confidence: Optional[Literal["high", "medium", "low"]] = None
    template_alignment: Optional[Literal["aligned", "partial", "not_aligned", "unknown"]] = None
    template_alignment_reason: Optional[str] = None
    intermediate_type: Optional[str] = None
    note: Optional[str] = None

    @field_validator("intermediate_smiles")
    @classmethod
    def _validate_candidate_smiles(cls, value: str) -> str:
        text = str(value or "").strip()
        corrected, _ = _apply_smiles_correction(text)
        text = corrected
        if not _looks_like_smiles(text):
            raise ValueError(f"candidate.intermediate_smiles is not SMILES-like: {text}")
        if Chem is not None:
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                raise ValueError(f"candidate.intermediate_smiles failed RDKit validation: {text}")
            return Chem.MolToSmiles(mol) or text
        return text

    @field_validator("reaction_smirks")
    @classmethod
    def _validate_reaction_smirks(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        if not text:
            return None
        return text

    @field_validator("electron_pushes")
    @classmethod
    def _validate_electron_pushes(cls, value: List[Dict[str, object]]) -> List[Dict[str, object]]:
        try:
            return [move.as_dict() for move in normalize_electron_pushes(value)]
        except MechanismMoveFormatError:
            # A malformed one-electron push invalidates only this candidate:
            # keep the raw pushes so candidate validation rejects it later
            # instead of failing the whole response.
            return list(value or [])


class MechanismStepPrediction(BaseModel):
    """Structured output returned by the LLM when proposing the next step.

    Supports both the new ``candidates`` schema and the legacy
    ``intermediates`` list for backward compatibility.
    """

    model_config = ConfigDict(extra="ignore")

    classification: Literal["intermediate_step", "final_step"]
    candidates: List[MechanismStepCandidate] = Field(
        default_factory=list,
        description="Ranked mechanism candidates (new schema).",
    )
    intermediates: List[MechanismIntermediate] = Field(
        default_factory=list,
        description="Legacy intermediate list (backward compatibility).",
    )
    analysis: str = Field(
        ..., description="Brief explanation of the mechanistic reasoning for this step."
    )


class ReactionTypeTopCandidate(BaseModel):
    """Optional alternative reaction type candidate."""

    model_config = ConfigDict(extra="ignore")

    label_exact: str
    type_id: Optional[str] = None
    confidence: Optional[float] = None


class ReactionTypeSelectionPayload(BaseModel):
    """Structured payload for reaction type mapping."""

    model_config = ConfigDict(extra="ignore")

    selected_label_exact: str
    selected_type_id: Optional[str] = None
    confidence: float
    rationale: str
    top_candidates: List[ReactionTypeTopCandidate] = Field(default_factory=list)

    @field_validator("selected_label_exact")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError("selected_label_exact must be a non-empty string")
        return text

    @field_validator("confidence")
    @classmethod
    def _validate_confidence(cls, value: float) -> float:
        score = float(value)
        if score < 0.0:
            return 0.0
        if score > 1.0:
            return 1.0
        return score


def _d_block_metals_in(species: Optional[List[str]]) -> List[str]:
    """Sorted d-block element symbols present in ``species`` (empty for organic states)."""
    try:
        from mechanistic_agent.core.catalysis import metals_in

        found: set = set()
        for item in species or []:
            for fragment in str(item or "").split("."):
                if "[" in fragment:
                    found.update(metals_in(fragment))
        return sorted(found)
    except Exception:  # noqa: BLE001 - a missing hint must never break a proposal
        return []


def propose_intermediates(
    starting_materials: List[str],
    products: List[str],
    current_state: Optional[List[str]] = None,
    previous_intermediates: Optional[List[str]] = None,
    mapped_starting_materials: Optional[List[str]] = None,
    mapped_products: Optional[List[str]] = None,
    mapped_current_state: Optional[List[str]] = None,
    ph: Optional[float] = None,
    temperature: Optional[float] = None,
    step_index: Optional[int] = None,
    step_mapping_context: Optional[Dict[str, Any]] = None,
    template_guidance: Optional[Dict[str, Any]] = None,
    functional_groups_enabled: Optional[bool] = None,
    conversation: Optional[Dict[str, Any]] = None,
) -> str:
    """Use LLM to propose intermediates for the next mechanistic step.
    
    Analyzes the overall transformation, considers pH and temperature context,
    and determines if the final product is reached or if more intermediates are needed.

    ``conversation`` (threaded harnesses) carries ``prior_messages`` (the
    thread so far), ``turn_mode`` (``full`` or ``delta``), ``preamble`` (notes
    for this step) and ``last_guidance_sha``. The call then continues that
    thread, and the result carries ``thread_turn`` (the user and assistant
    text to append).
    """
    
    # Get the model to use
    intermediate_model = _resolve_step_model("intermediates", "MECHANISTIC_INTERMEDIATE_MODEL")
    
    # Prepare context
    if current_state is None:
        current_state = starting_materials.copy()
    
    if previous_intermediates is None:
        previous_intermediates = []

    if mapped_starting_materials is None:
        mapped_starting_materials = []
    if mapped_products is None:
        mapped_products = []
    if mapped_current_state is None:
        mapped_current_state = []

    compaction_notes: List[str] = []
    prompt_char_cap = _prompt_char_cap_for_model(intermediate_model)

    max_prev = max(2, int(os.getenv("MECHANISTIC_PREVIOUS_INTERMEDIATES_MAX", "12")))
    if len(previous_intermediates) > max_prev:
        dropped = len(previous_intermediates) - max_prev
        previous_intermediates = previous_intermediates[-max_prev:]
        compaction_notes.append(
            f"Compacted older intermediates: dropped {dropped}, kept {max_prev} most recent."
        )

    max_current_maps = max(2, int(os.getenv("MECHANISTIC_MAPPED_CURRENT_STATE_MAX", "8")))
    if len(mapped_current_state) > max_current_maps:
        dropped = len(mapped_current_state) - max_current_maps
        mapped_current_state = mapped_current_state[-max_current_maps:]
        compaction_notes.append(
            f"Compacted mapped current-state context: dropped {dropped}, kept {max_current_maps} most recent species."
        )

    def _compact_json_context(
        payload: Optional[Dict[str, Any]],
        *,
        label: str,
        max_chars: int,
    ) -> str:
        if not isinstance(payload, dict):
            return ""
        compact = dict(payload)
        if isinstance(compact.get("alignment_history"), list):
            history = list(compact.get("alignment_history") or [])
            keep = max(1, int(os.getenv("MECHANISTIC_ALIGNMENT_HISTORY_MAX", "4")))
            if len(history) > keep:
                compact["alignment_history"] = history[-keep:]
                compact["alignment_history_truncated"] = len(history) - keep
                compaction_notes.append(
                    f"Compacted {label}: dropped {len(history) - keep} older alignment history entries."
                )
        rendered = json.dumps(compact, sort_keys=True, separators=(",", ":"))
        if len(rendered) > max_chars:
            compaction_notes.append(
                f"Compacted {label}: trimmed verbose JSON context to fit prompt budget."
            )
            return rendered[: max(256, max_chars - 32)] + "...(truncated)"
        return rendered
    
    fg_enabled = _functional_group_analysis_enabled(functional_groups_enabled)

    if fg_enabled:
        functional_groups_start, start_source = _retrieve_functional_group_context(starting_materials)
        functional_groups_products, product_source = _retrieve_functional_group_context(products)
        functional_groups_current, current_source = _retrieve_functional_group_context(current_state)

        def _format_functional_group_summary(summary: Dict[str, Dict[str, int]]) -> str:
            lines: List[str] = []
            for smiles, groups in summary.items():
                reactive_groups = [
                    f"{label} (×{count})" if count > 1 else label
                    for label, count in sorted(groups.items())
                    if count > 0
                ]
                if reactive_groups:
                    lines.append(f"    - {smiles}: {', '.join(reactive_groups)}")
                else:
                    lines.append(f"    - {smiles}: none detected")
            return "\n".join(lines) if lines else "    - none"

        functional_group_section = (
            "Functional group analysis:\n"
            f"  Starting materials ({start_source}):\n{_format_functional_group_summary(functional_groups_start)}\n"
            f"  Target products ({product_source}):\n{_format_functional_group_summary(functional_groups_products)}\n"
            f"  Current state ({current_source}):\n{_format_functional_group_summary(functional_groups_current)}\n\n"
        )
    else:
        functional_group_section = ""
    
    # No-product mode: the targets are withheld, so the model decides when the mechanism is done.
    products_hidden = not products
    # Check if final products are already present (never "all of nothing" in no-product mode)
    final_products_present = bool(products) and all(product in current_state for product in products)
    
    # Pull reagent suggestions from the cached conditions assessment.
    conditions_context, _conditions_source = _retrieve_initial_condition_context(starting_materials, products)
    reagent_candidates: List[Dict[str, Any]] = []
    reagent_label: Optional[str] = None
    if conditions_context:
        cond_env = str(conditions_context.get("environment") or "").strip().lower()
        cond_ph = conditions_context.get("representative_ph")
        cond_acid = conditions_context.get("acid_candidates") or []
        cond_base = conditions_context.get("base_candidates") or []

        if cond_acid and cond_base:
            logger.warning(
                "propose_intermediates: conditions cache contains both acid_candidates and "
                "base_candidates (environment=%r, ph=%r). Selecting based on environment.",
                cond_env,
                cond_ph,
            )

        # Select candidates: acid for acidic env, base for basic env, neither for neutral / pH≈7.
        if cond_env == "acidic" and cond_acid:
            reagent_candidates = list(cond_acid)
            reagent_label = "Suggested acid reagents from conditions assessment"
        elif cond_env == "basic" and cond_base:
            reagent_candidates = list(cond_base)
            reagent_label = "Suggested base reagents from conditions assessment"
        else:
            # Neutral or pH ~7: include neither; also fall back to pH check when env is unset.
            try:
                ph_float = float(cond_ph) if cond_ph is not None else None
            except (TypeError, ValueError):
                ph_float = None
            if ph_float is not None and ph_float != 7.0:
                if ph_float < 7.0 and cond_acid:
                    reagent_candidates = list(cond_acid)
                    reagent_label = "Suggested acid reagents from conditions assessment"
                elif ph_float > 7.0 and cond_base:
                    reagent_candidates = list(cond_base)
                    reagent_label = "Suggested base reagents from conditions assessment"

    target_phrase = (
        "no target products (predict the major products of the reaction yourself)"
        if products_hidden
        else "the target products (product SMILES)"
    )
    final_phrase = (
        "'final_step' when the mechanism is complete, i.e. the major products have formed and no "
        "further elementary step is needed (return an empty candidate list if the current state "
        "already is the product state)"
        if products_hidden
        else "'final_step' when the target products have been reached"
    )
    system_prompt = (
        "You are an expert organic chemist specializing in reaction mechanism prediction. "
        f"You receive: the original starting materials (reactant SMILES), {target_phrase}, "
        "the current mechanistic state (SMILES of species present after the "
        "last accepted step), a list of previously accepted intermediates, pH, temperature, and "
        "the step index (how many mechanistic steps have been accepted so far). "
        "When optional atom-mapped context is provided, use those atom-map indices when writing "
        "reaction_smirks and electron_pushes. If no mapped context is provided, do not invent "
        "atom maps; prefer chemically plausible candidates and let downstream mapping/validation handle the rest. "
        "Use all of this context to determine whether additional mechanistic steps are required "
        "and to propose candidates for the next mechanism step.\n\n"
        "Provide a classification of the current state as either 'intermediate_step' when further "
        f"transformations are needed or {final_phrase}.\n\n"
        "For each candidate, provide:\n"
        "- A rank (1 = most likely, 2 = next, 3 = least likely)\n"
        "- The intermediate product as a SMILES string\n"
        "- A balanced reaction description (bonds broken/formed, electron movement)\n"
        "- Confidence level (high, medium, low)\n"
        "- Optional type annotation and mechanistic note\n\n"
        "Propose up to 3 ranked candidates when multiple plausible pathways exist. "
        "If only one pathway is clearly dominant, a single candidate is acceptable. "
        "If the mechanism is complete, return an empty candidates list.\n\n"
        "Include a concise analysis explaining the mechanistic logic behind your decision. When "
        "charged intermediates are involved, use bracket notation with explicit hydrogens and place "
        "the charge indicator at the end of the bracket (e.g., [OH+], [O-], [NH4+])."
    )
    system_prompt = compose_system_prompt(
        call_name="propose_mechanism_step",
        dynamic_system_prompt=system_prompt,
    )

    human_prompt = (
        f"Analyze this chemical reaction and propose the next mechanistic step.\n\n"
        f"Overall Transformation:\n"
        f"  Starting materials: {starting_materials}\n"
        + (
            "  Target products: not given; predict the major products from the starting materials "
            "and conditions, and declare 'final_step' once they have formed\n"
            if products_hidden
            else f"  Target products: {products}\n"
        )
        + f"  Current state: {current_state} "
        f"(species present after the last accepted step; equals starting materials at step 0)\n\n"
    )

    if ph is not None:
        human_prompt += f"Reaction conditions: pH = {ph}"
    if temperature is not None:
        human_prompt += f", Temperature = {temperature}°C"
    if ph is not None or temperature is not None:
        human_prompt += "\n\n"

    if step_index is not None:
        human_prompt += f"Step index: {step_index} (number of mechanistic steps accepted so far)\n\n"

    if mapped_starting_materials or mapped_products or mapped_current_state:
        human_prompt += (
            "Optional atom-mapped context for arrow-pushing notation. Use these atom-map indices if you provide "
            "reaction_smirks and electron_pushes:\n"
            f"  Atom-mapped starting materials: {mapped_starting_materials or []}\n"
            f"  Atom-mapped target products: {mapped_products or []}\n"
            f"  Atom-mapped current state: {mapped_current_state or []}\n\n"
        )

    human_prompt += functional_group_section

    if previous_intermediates:
        human_prompt += f"Previously accepted intermediates (do not repeat these): {previous_intermediates}\n\n"

    step_mapping_context_text = _compact_json_context(
        step_mapping_context,
        label="step_mapping_context",
        max_chars=max(1200, prompt_char_cap // 6),
    )
    if step_mapping_context_text:
        human_prompt += (
            "Recent atom-lineage context from the last accepted step (use to narrow plausible pathways):\n"
            f"{step_mapping_context_text}\n\n"
        )

    guidance_payload: Dict[str, Any] = dict(template_guidance or {})
    # Pop scratchpad_summary before JSON-rendering so it gets its own section.
    scratchpad_summary = str(guidance_payload.pop("scratchpad_summary", "") or "").strip()
    # Per-candidate validator feedback from the coordinator's retry_exhausted /
    # repeat-signature reproposal; rendered as its own section, not as JSON.
    raw_rejection_notes = guidance_payload.pop("rejection_notes", None)
    rejection_notes = [
        str(note).strip() for note in (raw_rejection_notes or []) if isinstance(note, str) and str(note).strip()
    ][:6] if isinstance(raw_rejection_notes, list) else []
    # Set by the coordinator when an unattended run abandoned a path and came back
    # to this state (second path): one paragraph, shown until this step is accepted.
    path_restart_note = str(guidance_payload.pop("path_restart_note", "") or "").strip()[:1200]
    rejection_notes_text = ""
    if rejection_notes:
        rejection_notes_text = (
            "VALIDATION FEEDBACK — every candidate you proposed for this step was rejected by the "
            "deterministic checks. The chemistry may be right; fix what is listed. resulting_state must "
            "be the whole current_state after the step: every species the reaction_smirks does not touch, "
            "with every duplicate copy, plus the SMIRKS products, so every element (hydrogens included) and the "
            "net charge balance exactly.\n"
            + "\n".join(f"- {note}" for note in rejection_notes)
        )
    if scratchpad_summary:
        human_prompt += (
            "Run history (avoid repeating failed approaches):\n"
            f"{scratchpad_summary}\n\n"
        )
    low_risk_mode = bool(guidance_payload.get("low_risk_mode"))
    retry_mode = bool(
        low_risk_mode
        or guidance_payload.get("smiles_error_context")
        or guidance_payload.get("incomplete_payload_reasons")
        or guidance_payload.get("avoid_failed_checks")
        or guidance_payload.get("retry_mode")
    )
    template_guidance_text = _compact_json_context(
        guidance_payload,
        label="template_guidance",
        max_chars=max(1200, prompt_char_cap // 6),
    )
    if low_risk_mode:
        human_prompt += (
            "LOW-RISK MODE: A prior proposal failed due to invalid species or non-executable chemistry.\n"
            "Return exactly one conservative forward step candidate.\n"
            "Requirements:\n"
            "  - every species must be RDKit-parseable SMILES\n"
            "  - include an explicit resulting_state with all retained and produced species\n"
            "  - prefer atom-balance consistency over speculative intermediates\n"
            "  - do not use shorthand aliases like CO2, H2O, HCl, or bare ions without brackets\n\n"
        )
    if template_guidance_text:
        guidance_strength = str(guidance_payload.get("guidance_strength") or "strong").strip().lower()
        guidance_blurb = (
            "The template may be followed when it aligns with observed chemistry and validation, "
            "but you may deviate whenever a different step is more chemically plausible."
        )
        if guidance_strength == "weak":
            guidance_blurb = (
                "Treat the template as a low-priority hint only. Prefer chemistry and validator-aligned "
                "step proposals when the template conflicts with plausible mechanism progression."
            )
        if not low_risk_mode:
            human_prompt += (
                "Optional deterministic harness guidance (advisory only, do NOT force-fit chemistry):\n"
                f"{guidance_blurb}\n"
                f"{template_guidance_text}\n\n"
            )

    # Incomplete-payload feedback from prior attempt (set by coordinator on reproposal)
    incomplete_payload_reasons = guidance_payload.get("incomplete_payload_reasons")
    if isinstance(incomplete_payload_reasons, list) and incomplete_payload_reasons:
        reason_str = ", ".join(str(r) for r in incomplete_payload_reasons)
        human_prompt += (
            "REPROPOSAL NOTICE — your previous candidates were rejected as structurally incomplete "
            f"({reason_str}). This means the validator could not find valid electron-push moves or "
            "a parseable reaction_smirks. Please ensure every candidate includes:\n"
            "  • reaction_smirks: CXSMILES/SMIRKS with a |mech:v1;...| block (e.g., "
            f"{_MECH_EXAMPLE})\n"
            "  • electron_pushes: at least one move object; for lone_pair moves include "
            "kind, source_atom, target_atom, electrons=2; for pi_bond/sigma_bond moves include "
            "kind, source_bond ([bondStart, bondEnd]), through_atom (must equal source_bond[1]), "
            "target_atom, electrons=2 (or 1 for fishhooks). radical/electron_transfer use source_atom, "
            "target_atom, electrons=1. Use rad:a>b or et:a>b; add :e1 to bond fishhook notation.\n\n"
        )

    if path_restart_note:
        human_prompt += path_restart_note + "\n\n"
    if rejection_notes_text:
        human_prompt += rejection_notes_text + "\n\n"

    # SMILES validation errors from prior attempt (set by coordinator on reproposal)
    smiles_error = guidance_payload.get("smiles_error_context")
    if smiles_error:
        human_prompt += (
            f"SMILES VALIDATION ERRORS from prior attempt:\n{smiles_error}\n"
            "Fix the specific structural problems above before reproposing.\n\n"
        )

    # Peer proposals appendix (decentralized topology, rounds 2+)
    peer_proposals = guidance_payload.get("peer_proposals")
    if isinstance(peer_proposals, list) and peer_proposals:
        peer_lines: List[str] = []
        for pp in peer_proposals[:9]:  # cap at 9 peer candidates
            if isinstance(pp, dict):
                smiles = str(pp.get("smiles") or "").strip()
                reaction = str(pp.get("reaction") or "").strip()
                if smiles:
                    line = smiles
                    if reaction:
                        line += f" — {reaction}"
                    peer_lines.append(f"  - {line}")
        if peer_lines:
            human_prompt += (
                "Other agents proposed the following candidates in the previous round:\n"
                + "\n".join(peer_lines)
                + "\nConsider these proposals when formulating your candidates. "
                "You may agree, refine, or propose alternatives.\n\n"
            )

    if reagent_candidates and reagent_label:
        def _fmt_reagent(item: Any) -> str:
            if isinstance(item, dict):
                parts = [str(item.get("name") or item.get("smiles") or "unknown")]
                if item.get("smiles"):
                    parts.append(str(item["smiles"]))
                if item.get("justification"):
                    parts.append(str(item["justification"]))
                return " — ".join(parts)
            return str(item)
        reagent_lines = "; ".join(_fmt_reagent(r) for r in reagent_candidates[:3])
        human_prompt += f"{reagent_label}: {reagent_lines}\n\n"
    
    if final_products_present:
        human_prompt += (
            f"ANALYSIS: All final products are already present in the current state.\n"
            f"This appears to be the final step of the mechanism.\n\n"
            f"Please confirm this is the final step and provide a brief summary of the transformation."
        )
    else:
        considerations = []
        if fg_enabled:
            considerations.append("The functional groups present and their reactivity")
        considerations.extend(
            [
                "The overall transformation pattern",
                "Common mechanistic steps for this type of reaction",
                "pH and temperature effects on reactivity",
                "Avoiding reverse reactions or previously explored intermediates",
            ]
        )
        human_prompt += (
            f"ANALYSIS: The reaction is not yet complete. Propose up to 3 ranked candidates "
            f"for the next mechanism step. Each candidate should include the intermediate "
            f"product (SMILES), a balanced description of the reaction step, reaction_smirks "
            f"(with '|mech:v1;...|' metadata), and electron_pushes.\n\n"
            f"Consider:\n"
            + "\n".join(f"{index + 1}. {item}" for index, item in enumerate(considerations))
            + "\n\n"
            "Rank candidates by likelihood (rank 1 = most likely). If only one pathway "
            "is clearly dominant, a single candidate is sufficient. Include a balanced "
            "reaction description for each candidate explaining bonds broken/formed. "
            "When atom balance appears inconsistent, include minimal additional reagents/byproducts in resulting_state. "
            "For each candidate provide reaction_smirks as CXSMILES/SMIRKS with a "
            "'|mech:v1;lp:a>b;pi:a-b>c;sigma:a-b>c|' block using atom-map indices and include "
            "electron_pushes entries with kind, target_atom, and either source_atom or source_bond/through_atom.\n\n"
            "When expressing charged intermediates, use bracket notation with explicit hydrogens: "
            "include 'H' if the bracketed atom is bonded to hydrogen (with a numeric count when more "
            "than one), followed by the charge sign (e.g., [NH4+], [OH-], [Ti+4]). Multiple charges can "
            "be shown with digits or repeated signs (e.g., [Co+3] or [Co+++])."
            " Ensure the charge sign appears at the end of the bracket after any atoms or hydrogens ("
            "e.g., [OH+], [C-], not [O+H])."
        )
    few_shot_block = format_few_shot_block("propose_mechanism_step")
    if few_shot_block:
        if len(human_prompt) + len(few_shot_block) <= prompt_char_cap:
            human_prompt += f"\n\n{few_shot_block}\n"
        else:
            compaction_notes.append(
                "Skipped older few-shot examples to preserve recent state and tool-call structure under prompt budget."
            )

    # For models that don't support tool calling, keep the JSON instruction.
    _use_forced_tools = adapter_supports_forced_tools(intermediate_model)
    if not _use_forced_tools:
        human_prompt += (
            "\n\nReturn JSON only with keys: "
            "classification ('intermediate_step' or 'final_step'), "
            "candidates (list of {rank, intermediate_smiles, reaction_description, confidence, "
            "template_alignment, template_alignment_reason, intermediate_type, note, reaction_smirks, electron_pushes, resulting_state}), "
            "and analysis (string)."
        )

    if len(human_prompt) > prompt_char_cap:
        # Preserve opening reaction context and final tool schema instructions; compact older middle context.
        head_keep = max(1500, int(prompt_char_cap * 0.45))
        tail_keep = max(2000, int(prompt_char_cap * 0.45))
        compact_notice = (
            "\n\n[context_compacted]\n"
            "Older context was truncated to keep prompt within provider limits. "
            "Most recent state and tool-call requirements were preserved.\n\n"
        )
        human_prompt = human_prompt[:head_keep] + compact_notice + human_prompt[-tail_keep:]
        compaction_notes.append(
            "Prompt exceeded provider cap; truncated older middle context and preserved tool-call instructions."
        )

    thread_mode: Optional[str] = None
    prior_messages: List[Dict[str, str]] = []
    guidance_sha = hashlib.sha256(template_guidance_text.encode("utf-8")).hexdigest()[:16] if template_guidance_text else ""
    if isinstance(conversation, dict):
        thread_mode = "delta" if conversation.get("turn_mode") == "delta" else "full"
        prior_messages = [
            {"role": str(m.get("role")), "content": str(m.get("content") or "")}
            for m in conversation.get("prior_messages") or []
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"}
        ]
        if thread_mode == "delta":
            delta_lines = [
                f"Next step (step index {step_index if step_index is not None else len(previous_intermediates)}: "
                "number of mechanistic steps accepted so far).",
                f"Current state: {current_state}",
            ]
            if mapped_current_state:
                delta_lines.append(f"Atom-mapped current state: {mapped_current_state}")
            if template_guidance_text and not low_risk_mode and guidance_sha != conversation.get("last_guidance_sha"):
                delta_lines.append(
                    "Updated harness guidance (advisory only, do NOT force-fit chemistry):\n" + template_guidance_text
                )
            if low_risk_mode:
                delta_lines.append(
                    "LOW-RISK MODE: return exactly one conservative forward step with RDKit-parseable SMILES "
                    "and an explicit resulting_state."
                )
            if isinstance(incomplete_payload_reasons, list) and incomplete_payload_reasons:
                delta_lines.append(
                    "REPROPOSAL NOTICE: the previous candidates were structurally incomplete ("
                    + ", ".join(str(r) for r in incomplete_payload_reasons)
                    + "). Every candidate needs reaction_smirks with a |mech:v1;...| block and electron_pushes."
                )
            if smiles_error:
                delta_lines.append(f"SMILES VALIDATION ERRORS from the prior attempt:\n{smiles_error}")
            if path_restart_note:
                delta_lines.append(path_restart_note)
            if rejection_notes_text:
                delta_lines.append(rejection_notes_text)
            if final_products_present:
                delta_lines.append("All target products are present in the current state; confirm whether this is the final step.")
            delta_lines.append(
                "Answer by calling `mechanism_step_proposal_result` as before: up to 3 ranked candidates, each with "
                "intermediate_smiles, resulting_state, reaction_smirks with its |mech:v1;...| block, and electron_pushes."
            )
            human_prompt = "\n".join(delta_lines)
        preamble = str(conversation.get("preamble") or "").strip()
        if preamble:
            human_prompt = f"{preamble}\n\n{human_prompt}"

    # Ask for metal_step_kind only when the state holds a transition metal; organic
    # states keep the base tool and prompt (PRD_catalysis_handling, metal_step_kind).
    state_metals = _d_block_metals_in(current_state)
    proposal_tool = build_mechanism_step_proposal_tool(include_metal_step_kind=bool(state_metals))
    if state_metals:
        human_prompt += (
            f"\n\nMETAL STEPS: the current state contains {', '.join(state_metals)}. For a candidate that "
            "makes or breaks a bond at the metal, set metal_step_kind to the elementary step "
            "(oxidative_addition, reductive_elimination, transmetalation, migratory_insertion, "
            "beta_hydride_elimination, ligand_association, ligand_dissociation, or other). Omit it for "
            "steps that leave the metal untouched. Oxidation states and electron counts are checked."
        )

    if compaction_notes:
        logger.warning(
            "propose_intermediates prompt compaction applied for model %s: %s",
            intermediate_model,
            " | ".join(compaction_notes[:4]),
        )

    _intermediate_user_key = _get_user_api_key_for_model(intermediate_model)
    api_key = get_model_api_key(intermediate_model, user_key=_intermediate_user_key)
    if not api_key:
        raise RuntimeError(
            f"{get_provider_label(intermediate_model)} API key not configured; "
            "unable to propose intermediates."
        )

    model_used = intermediate_model
    error_messages: List[str] = []
    response: Any = None

    try:
        llm_kwargs: Dict[str, Any] = {"model": intermediate_model}
        if _supports_temperature_parameter(intermediate_model):
            llm_kwargs["temperature"] = 0.3
        _apply_reasoning_kwargs(
            llm_kwargs,
            intermediate_model,
            os.getenv("MECHANISTIC_INTERMEDIATE_REASONING"),
        )
        _apply_output_token_cap(llm_kwargs, intermediate_model)
        llm = get_chat_model(
            intermediate_model,
            temperature=llm_kwargs.get("temperature"),
            model_kwargs=llm_kwargs.get("model_kwargs"),
            user_api_key=_intermediate_user_key,
        )
        messages = [
            {"role": "system", "content": system_prompt},
            *prior_messages,
            {"role": "user", "content": human_prompt},
        ]
        if _use_forced_tools:
            response = llm.invoke(
                messages,
                tools=[proposal_tool],
                tool_choice=build_tool_choice("mechanism_step_proposal_result"),
            )
        else:
            response = llm.invoke(messages)
    except Exception as primary_error:
        error_messages.append(f"{intermediate_model}: {primary_error}")
        # Try fallback model for tool-capable models.
        if _use_forced_tools:
            fallback_model = get_fallback_model(family=get_model_family(intermediate_model))
            if fallback_model == intermediate_model:
                fallback_model = get_fallback_model()
            if fallback_model != intermediate_model:
                try:
                    fallback_user_key = _get_user_api_key_for_model(fallback_model)
                    fallback_kwargs: Dict[str, Any] = {"model": fallback_model}
                    if _supports_temperature_parameter(fallback_model):
                        fallback_kwargs["temperature"] = llm_kwargs.get("temperature")
                    _apply_output_token_cap(fallback_kwargs, fallback_model)
                    fallback_llm = get_chat_model(
                        fallback_model,
                        temperature=fallback_kwargs.get("temperature"),
                        model_kwargs=fallback_kwargs.get("model_kwargs"),
                        user_api_key=fallback_user_key,
                    )
                    response = fallback_llm.invoke(
                        messages,
                        tools=[proposal_tool],
                        tool_choice=build_tool_choice("mechanism_step_proposal_result"),
                    )
                    model_used = fallback_model
                except Exception as fallback_error:
                    error_messages.append(f"{fallback_model}: {fallback_error}")
                    response = None

    def _thread_turn(answer_body: str) -> Dict[str, Any]:
        return {
            "mode": thread_mode,
            "user": human_prompt,
            "assistant": f"Called `mechanism_step_proposal_result` with:\n{answer_body}",
            "prompt_chars": sum(len(m["content"]) for m in messages),
            "message_count": len(messages),
            "guidance_sha": (
                guidance_sha
                if guidance_sha
                and not low_risk_mode
                and (thread_mode == "full" or "Updated harness guidance" in human_prompt)
                else ""
            ),
        }

    try:
        if response is None:
            aggregated_error = "; ".join(error_messages) if error_messages else "LLM returned no response"
            raise RuntimeError(aggregated_error)

        _intermediate_usage = getattr(response, "usage", None)

        raw_response_text = ""
        structured_payload: Optional[Dict[str, Any]] = None
        schema_validation: Optional[Dict[str, str]] = None

        # Try to extract from forced tool call first.
        if _use_forced_tools and hasattr(response, "tool_calls") and response.tool_calls:
            try:
                parsed_tc = json.loads(response.tool_calls[0]["arguments"])
                parsed_tc.pop("text", None)  # remove commentary field
                structured_payload = MechanismStepPrediction.model_validate(parsed_tc).model_dump()
                schema_validation = {"status": "ok", "validator": "MechanismStepPrediction", "source": "tool_call"}
                raw_response_text = json.dumps(structured_payload, indent=2)
            except ValidationError as exc:
                schema_validation = {
                    "status": "fallback",
                    "validator": "MechanismStepPrediction",
                    "source": "tool_call",
                    "error": _summarise_validation_error(exc),
                }
                structured_payload = None
            except Exception:
                structured_payload = None

        # Fall back to text parsing.
        if structured_payload is None:
            raw_response_text = extract_text_content(response) or ""
            if raw_response_text:
                try:
                    parsed = json.loads(raw_response_text)
                    if isinstance(parsed, dict):
                        structured_payload = MechanismStepPrediction.model_validate(parsed).model_dump()
                        schema_validation = {
                            "status": "ok",
                            "validator": "MechanismStepPrediction",
                            "source": "text_json",
                        }
                except ValidationError as exc:
                    if schema_validation is None:
                        schema_validation = {
                            "status": "fallback",
                            "validator": "MechanismStepPrediction",
                            "source": "text_json",
                            "error": _summarise_validation_error(exc),
                        }
                    structured_payload = None
                except Exception:
                    structured_payload = None

        if not raw_response_text and structured_payload is not None:
            raw_response_text = json.dumps(structured_payload, indent=2)

        if not structured_payload and raw_response_text:
            try:
                maybe_parsed = json.loads(raw_response_text)
            except json.JSONDecodeError:
                maybe_parsed = None
            if isinstance(maybe_parsed, dict):
                structured_payload = maybe_parsed

        def _salvage_from_raw(text: str) -> List[Dict[str, Any]]:
            import re

            if not text:
                return []

            candidates: List[Dict[str, Any]] = []

            fenced_json = re.findall(r"```json\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
            for block in fenced_json:
                try:
                    snippet = json.loads(block)
                except json.JSONDecodeError:
                    continue
                if isinstance(snippet, dict):
                    maybe_ranked = snippet.get("candidates")
                    if isinstance(maybe_ranked, list):
                        for item in maybe_ranked:
                            if not isinstance(item, dict):
                                continue
                            smiles = item.get("intermediate_smiles")
                            if not smiles:
                                continue
                            record = {
                                "smiles": str(smiles),
                                "rank": item.get("rank"),
                                "reaction_description": item.get("reaction_description"),
                                "confidence": item.get("confidence"),
                                "type": item.get("intermediate_type"),
                                "note": item.get("note"),
                                "source": "json_block",
                            }
                            candidates.append(record)
                    maybe_items = snippet.get("intermediates")
                    if isinstance(maybe_items, list):
                        for item in maybe_items:
                            if isinstance(item, dict):
                                record = dict(item)
                            else:
                                record = {"smiles": str(item)}
                            record.setdefault("source", "json_block")
                            candidates.append(record)
                elif isinstance(snippet, list):
                    for item in snippet:
                        if isinstance(item, dict):
                            record = dict(item)
                        else:
                            record = {"smiles": str(item)}
                        record.setdefault("source", "json_block")
                        candidates.append(record)

            labelled_pattern = re.compile(
                r"(?i)smiles?\s*[:\-]\s*([A-Za-z0-9@+\-\[\]()=#\\/\.:%*]+)"
            )
            for match in labelled_pattern.finditer(text):
                candidate_smiles = match.group(1)
                if not _looks_like_smiles(candidate_smiles):
                    continue
                candidates.append(
                    {
                        "smiles": candidate_smiles,
                        "source": "labelled_line",
                    }
                )

            generic_pattern = re.compile(r'[A-Za-z0-9@+\-\[\]()=#\\/\.:%*]+')
            for token in generic_pattern.findall(text):
                if len(token) <= 2:
                    continue
                if not _looks_like_smiles(token):
                    continue
                lowered = token.lower()
                if lowered.startswith((
                    "ph", "temperature", "step", "analysis",
                    "diene", "dienophile", "cycloadd", "pericycl", "concerted",
                    "retro", "suprafacial", "antarafacial",
                )):
                    continue
                # Skip tokens that are substrings of common chemistry prose.
                if any(kw in lowered for kw in (
                    "catalyz", "protona", "deprotona", "nucleophil",
                    "electrophil", "eliminat", "rearrang", "substitut",
                    "cycloaddition", "pericyclic", "orbital", "suprafacial",
                    "frontier", "homo", "lumo",
                )):
                    continue
                candidates.append({"smiles": token, "source": "regex_scan"})

            deduped: List[Dict[str, Any]] = []
            seen_tokens: set[str] = set()
            for candidate in candidates:
                smiles_value = candidate.get("smiles")
                if not smiles_value:
                    continue
                if smiles_value in seen_tokens:
                    continue
                seen_tokens.add(smiles_value)
                deduped.append(candidate)

            return deduped

        candidate_specs: List[Dict[str, Any]] = []
        rejected_candidates: List[Dict[str, Any]] = []
        # Track ranked candidates from the new multi-candidate schema.
        ranked_candidates: List[Dict[str, Any]] = []
        executed_cli_commands: List[Dict[str, Any]] = []
        cli_failures: List[Dict[str, Any]] = []
        cli_applied_fixes: List[Dict[str, str]] = []

        def _record_cli_payload(payload: Dict[str, Any]) -> None:
            executed_cli_commands.extend(payload.get("executed_cli_commands") or [])
            cli_failures.extend(payload.get("cli_failures") or [])
            cli_applied_fixes.extend(payload.get("cli_applied_fixes") or [])

        def _candidate_ready_for_execution_payload(item: Dict[str, Any]) -> Tuple[bool, str]:
            plan_run_on = "retry" if retry_mode else "initial"
            _record_cli_payload(
                _execute_rdkit_cli_plan_for_candidate(
                    candidate=item,
                    run_on=plan_run_on,
                    backend_config={"chemistry_backend": "rdkit_cli"},
                )
            )

            canonical_intermediate, intermediate_diag = _validate_smiles_with_diagnostics(
                item.get("intermediate_smiles"),
                field_name="candidate.intermediate_smiles",
            )
            if not canonical_intermediate and retry_mode:
                diag_code = (
                    str(intermediate_diag.get("code"))
                    if isinstance(intermediate_diag, dict)
                    else "smiles_parse"
                )
                source_smiles = str(item.get("intermediate_smiles") or "")
                repaired, auto_traces, auto_applied = _auto_repair_smiles_with_cli(
                    source_smiles,
                    backend_config={"chemistry_backend": "rdkit_cli"},
                )
                executed_cli_commands.extend(auto_traces)
                if repaired:
                    item["intermediate_smiles"] = repaired
                    for applied in auto_applied:
                        cli_applied_fixes.append(
                            {
                                "command": str(applied.get("command") or "auto-repair"),
                                "apply_to": "intermediate_smiles",
                                "before": str(applied.get("before") or source_smiles),
                                "after": str(applied.get("after") or repaired),
                            }
                        )
                    canonical_intermediate, intermediate_diag = _validate_smiles_with_diagnostics(
                        repaired,
                        field_name="candidate.intermediate_smiles",
                    )
                if diag_code in {"kekulize_fail", "aromatic_non_ring", "unclosed_ring"}:
                    ring_trace = _run_rdkit_cli_command(
                        command="rings",
                        args={"smiles": source_smiles},
                        backend_config={"chemistry_backend": "rdkit_cli"},
                    )
                    executed_cli_commands.append(ring_trace)
                    if ring_trace.get("status") != "ok":
                        cli_failures.append(ring_trace)
            if not canonical_intermediate:
                item["validation_error"] = intermediate_diag
                item["chemistry_error_code"] = (
                    intermediate_diag.get("code") if isinstance(intermediate_diag, dict) else "smiles_parse"
                )
                return False, "intermediate_smiles_invalid"
            focal_intermediate = _focal_fragment_of_ion_pair(canonical_intermediate, list(current_state or []))
            if focal_intermediate != canonical_intermediate:
                item["intermediate_ion_pair"] = canonical_intermediate
                canonical_intermediate = focal_intermediate
            is_degenerate, degenerate_reason = _is_degenerate_intermediate_smiles(canonical_intermediate)
            if is_degenerate:
                item["chemistry_error_code"] = degenerate_reason
                item["validation_error"] = {
                    "field": "candidate.intermediate_smiles",
                    "code": degenerate_reason,
                    "message": f"Degenerate intermediate rejected: {canonical_intermediate}",
                    "input": canonical_intermediate,
                }
                return False, degenerate_reason
            item["intermediate_smiles"] = canonical_intermediate

            resulting_state_raw = item.get("resulting_state")
            if resulting_state_raw is not None:
                if not isinstance(resulting_state_raw, list):
                    item["validation_error"] = {
                        "field": "candidate.resulting_state",
                        "code": "resulting_state_not_list",
                        "message": "resulting_state must be an array of SMILES",
                        "input": str(resulting_state_raw),
                    }
                    item["chemistry_error_code"] = "resulting_state_not_list"
                    return False, "resulting_state_invalid"
                validated_state: List[str] = []
                seen_state: set[str] = set()
                # Radical steps keep multiplicities (Cl-Cl -> 2 Cl.); pair steps,
                # including ones next to an untouched radical spectator, keep
                # the historical de-duplication.
                keep_duplicates = pushes_include_one_electron(item.get("electron_pushes")) or requires_radical_validation(
                    [],
                    states=[list(current_state or []), [str(x) for x in resulting_state_raw]],
                    reaction_smirks=str(item.get("reaction_smirks") or ""),
                )
                for idx, species in enumerate(resulting_state_raw):
                    canonical_species, species_diag = _validate_smiles_with_diagnostics(
                        species,
                        field_name=f"candidate.resulting_state[{idx}]",
                    )
                    if not canonical_species and retry_mode:
                        repaired_species, auto_traces, auto_applied = _auto_repair_smiles_with_cli(
                            str(species or ""),
                            backend_config={"chemistry_backend": "rdkit_cli"},
                        )
                        executed_cli_commands.extend(auto_traces)
                        if repaired_species:
                            for applied in auto_applied:
                                cli_applied_fixes.append(
                                    {
                                        "command": str(applied.get("command") or "auto-repair"),
                                        "apply_to": f"resulting_state[{idx}]",
                                        "before": str(applied.get("before") or species),
                                        "after": str(applied.get("after") or repaired_species),
                                    }
                                )
                            canonical_species, species_diag = _validate_smiles_with_diagnostics(
                                repaired_species,
                                field_name=f"candidate.resulting_state[{idx}]",
                            )
                    if not canonical_species:
                        item["validation_error"] = species_diag
                        item["chemistry_error_code"] = (
                            species_diag.get("code") if isinstance(species_diag, dict) else "smiles_parse"
                        )
                        return False, "resulting_state_invalid"
                    if canonical_species in seen_state and not keep_duplicates:
                        continue
                    seen_state.add(canonical_species)
                    validated_state.append(canonical_species)
                item["resulting_state"] = validated_state

            # Mechanical notation slips, fixed before anything reads the SMIRKS: a bracket
            # that double-counts an explicit mapped hydrogen, and a pure proton transfer
            # drawn with the hydrogen folded (core/smirks_repair.py).
            hydrogen_fixed, hydrogen_changes = repair_explicit_hydrogen_counts(item.get("reaction_smirks"))
            if hydrogen_changes:
                item["reaction_smirks_as_proposed"] = item.get("reaction_smirks")
                item["reaction_smirks"] = hydrogen_fixed
                item["smirks_hydrogen_repair"] = hydrogen_changes
            proton_transfer = explicit_proton_transfer(item.get("reaction_smirks"), item.get("electron_pushes"))
            if proton_transfer:
                item.setdefault("reaction_smirks_as_proposed", item.get("reaction_smirks"))
                item["electron_pushes_as_proposed"] = item.get("electron_pushes")
                item["reaction_smirks"] = proton_transfer["reaction_smirks"]
                item["electron_pushes"] = proton_transfer["electron_pushes"]
                item["proton_transfer_rewrite"] = {
                    key: proton_transfer[key] for key in ("donor", "acceptor", "hydrogen")
                }
            repaired, repair_reason = repair_candidate_reaction_smirks(
                reaction_smirks=item.get("reaction_smirks"),
                electron_pushes=item.get("electron_pushes"),
            )
            if not repaired:
                # Keep what was refused, so a rejected proposal can be diagnosed.
                item["validation_error"] = {
                    "field": "reaction_smirks",
                    "code": repair_reason or "reaction_smirks_invalid",
                    "message": f"reaction_smirks could not be normalised ({repair_reason or 'invalid'})",
                    "input": str(item.get("reaction_smirks") or "")[:600],
                }
                return False, repair_reason or "reaction_smirks_invalid"
            item["reaction_smirks"] = repaired
            if repair_reason:
                item["mechanism_move_repair"] = repair_reason
            # Proposal-time filtering should only reject malformed SMIRKS payloads.
            # Full mechanism-step progression checks happen later in deterministic
            # validation, where current/resulting state context is available.
            reaction_ok, reaction_diag = _validate_reaction_smirks_payload(
                repaired,
                backend_config={"chemistry_backend": "python"},
            )
            if not reaction_ok:
                item["validation_error"] = reaction_diag
                item["chemistry_error_code"] = (
                    reaction_diag.get("code") if isinstance(reaction_diag, dict) else "reaction_smirks_invalid"
                )
                return False, "reaction_smirks_invalid"
            dbe_entries = synthesize_dbe_entries(item.get("electron_pushes"))
            if dbe_entries:
                item["dbe_repair"] = "synthesized_dbe_from_electron_pushes"
                item["inferred_dbe"] = dbe_entries

            try:
                valid_pushes = normalize_electron_pushes(item.get("electron_pushes"))
            except MechanismMoveFormatError:
                valid_pushes = []
            if not valid_pushes:
                return False, "invalid_electron_pushes"

            if retry_mode:
                resulting_for_check = list(item.get("resulting_state") or [])
                if not resulting_for_check and canonical_intermediate:
                    resulting_for_check = list(current_state)
                    if canonical_intermediate not in resulting_for_check:
                        resulting_for_check.append(canonical_intermediate)
                dbe_payload = str(item.get("inferred_dbe") or "")
                check_trace = _run_rdkit_cli_command(
                    command="check",
                    args={
                        "mechanism_step": True,
                        "current_state": list(current_state),
                        "resulting_state": resulting_for_check,
                        "resulting_state_changed": bool(resulting_for_check != list(current_state)),
                        "unchanged_starting_materials_detected": False,
                        "bond_electron_validation": {"valid": True, "message": "retry_preflight"},
                        "dbe": dbe_payload,
                    },
                    backend_config={"chemistry_backend": "rdkit_cli"},
                )
                executed_cli_commands.append(check_trace)
                if check_trace.get("status") != "ok":
                    cli_failures.append(check_trace)
                else:
                    output = check_trace.get("output")
                    if isinstance(output, dict) and output.get("overall_pass") is False:
                        item["cli_retry_check"] = {
                            "failed_check_names": list(output.get("failed_check_names") or []),
                            "fix_suggestions": list(output.get("fix_suggestions") or []),
                        }
            return True, ""
        if structured_payload:
            # New schema: candidates[] with rank, intermediate_smiles, reaction_description
            maybe_candidates = structured_payload.get("candidates")
            if isinstance(maybe_candidates, list) and maybe_candidates:
                for item in maybe_candidates:
                    if not isinstance(item, dict):
                        continue
                    smiles = item.get("intermediate_smiles")
                    if not smiles:
                        continue
                    ready, reject_reason = _candidate_ready_for_execution_payload(item)
                    if not ready:
                        rejected_candidates.append(
                            {
                                "rank": item.get("rank"),
                                "intermediate_smiles": smiles,
                                "reason": reject_reason,
                                "mechanism_move_repair": item.get("mechanism_move_repair"),
                                "dbe_repair": item.get("dbe_repair"),
                                "chemistry_error_code": item.get("chemistry_error_code"),
                                "validation_error": item.get("validation_error"),
                            }
                        )
                        continue
                    ranked_candidates.append(item)
                    candidate_specs.append(
                        {
                            "smiles": smiles,
                            "type": item.get("intermediate_type"),
                            "note": item.get("note"),
                            "rank": item.get("rank"),
                            "reaction_description": item.get("reaction_description"),
                            "confidence": item.get("confidence"),
                            "template_alignment": item.get("template_alignment"),
                            "template_alignment_reason": item.get("template_alignment_reason"),
                            "reaction_smirks": item.get("reaction_smirks"),
                            "electron_pushes": item.get("electron_pushes"),
                            "resulting_state": item.get("resulting_state"),
                            "mechanism_move_repair": item.get("mechanism_move_repair"),
                            "dbe_repair": item.get("dbe_repair"),
                            "inferred_dbe": item.get("inferred_dbe"),
                            "rdkit_cli_commands": item.get("rdkit_cli_commands"),
                            "cli_retry_check": item.get("cli_retry_check"),
                            "source": "model_json",
                        }
                    )

            # Legacy schema: intermediates[] with smiles, type, note
            if not candidate_specs:
                maybe_intermediates = structured_payload.get("intermediates")
                if isinstance(maybe_intermediates, list):
                    for item in maybe_intermediates:
                        if isinstance(item, dict):
                            candidate_specs.append(
                                {
                                    "smiles": item.get("smiles"),
                                    "type": item.get("type"),
                                    "note": item.get("note"),
                                    "source": "model_json",
                                }
                            )
                        elif item is not None:
                            candidate_specs.append(
                                {
                                    "smiles": str(item),
                                    "source": "model_json",
                                }
                            )

        # Only salvage from raw text when structured parsing actually failed.
        # If structured_payload was successfully parsed (even with empty
        # candidates/intermediates), the LLM intentionally returned no
        # candidates — do not regex-mine the analysis text.
        _structured_parse_succeeded = (
            structured_payload is not None
            and schema_validation is not None
            and schema_validation.get("status") == "ok"
        )
        if not candidate_specs and not _structured_parse_succeeded:
            candidate_specs.extend(_salvage_from_raw(raw_response_text))

        validated_intermediates: List[str] = []
        intermediate_records: List[Dict[str, Any]] = []
        invalid_intermediates: List[Dict[str, Any]] = []

        processed_signatures: set[str] = set()
        raw_fallbacks: List[str] = []
        rdkit_errors: List[str] = []

        def _handle_candidate(smiles: Optional[str], metadata: Dict[str, Any]) -> None:
            if not smiles:
                return

            canonical, details = _canonicalise_candidate_smiles(smiles)
            details["source"] = metadata.get("source", "unknown")
            if metadata.get("type"):
                details["type"] = metadata["type"]
            if metadata.get("note"):
                details["note"] = metadata["note"]

            signature_candidates = [
                details.get("canonical"),
                details.get("cleaned"),
                details.get("normalized"),
                details.get("raw_cleaned"),
            ]
            for signature in signature_candidates:
                if isinstance(signature, str) and signature in processed_signatures:
                    return

            if canonical:
                intermediate_records.append(details)
                if canonical not in validated_intermediates:
                    validated_intermediates.append(canonical)
            else:
                invalid_intermediates.append(details)
                fallback_smiles = (
                    details.get("normalized")
                    or details.get("raw_cleaned")
                    or details.get("raw")
                )
                if isinstance(fallback_smiles, str) and fallback_smiles:
                    if fallback_smiles not in raw_fallbacks:
                        raw_fallbacks.append(fallback_smiles)
                error_text = details.get("error")
                if isinstance(error_text, str) and error_text:
                    rdkit_errors.append(error_text)

            for signature in signature_candidates:
                if isinstance(signature, str):
                    processed_signatures.add(signature)

        for candidate in candidate_specs:
            _handle_candidate(candidate.get("smiles"), candidate)

        declared_final_empty = (
            products_hidden
            and isinstance(structured_payload, dict)
            and str(structured_payload.get("classification") or "").lower().startswith("final")
        )
        if not validated_intermediates and not raw_fallbacks and not rejected_candidates and not declared_final_empty:
            raise RuntimeError("LLM did not return a valid intermediate SMILES string")

        step_classification = "intermediate_step"
        classification_value: Optional[str] = None
        if structured_payload:
            raw_classification = structured_payload.get("classification")
            if isinstance(raw_classification, str):
                classification_value = raw_classification
        if classification_value:
            if classification_value.lower().startswith("final"):
                step_classification = "final_step"
        elif final_products_present or "final step" in raw_response_text.lower():
            step_classification = "final_step"

        analysis_text = None
        if structured_payload and isinstance(structured_payload.get("analysis"), str):
            analysis_text = structured_payload["analysis"]
        if not analysis_text:
            analysis_text = raw_response_text

        executable_candidate_count = len(ranked_candidates)
        has_executable_candidates = executable_candidate_count > 0
        has_validated_intermediates = bool(validated_intermediates)
        has_validated = has_validated_intermediates and has_executable_candidates
        chosen_intermediates: List[str]
        status_value = "success"
        message_text: Optional[str] = None
        validation_status = "validated" if has_validated else "unvalidated"
        
        if has_validated:
            chosen_intermediates = validated_intermediates[:2]
            message_text = f"Proposed {len(validated_intermediates)} validated intermediate(s) for next step"
        else:
            status_value = "warning"
            if has_validated_intermediates and not has_executable_candidates:
                chosen_intermediates = []
                message_text = (
                    "Intermediate SMILES were valid, but candidate payload was non-executable "
                    "(missing/invalid reaction_smirks or electron_pushes). Requesting reproposal."
                )
            else:
                chosen_intermediates = raw_fallbacks[:2]
                message_text = (
                    "No intermediates passed RDKit validation; providing raw LLM proposals for review"
                )

        result: Dict[str, Any] = {
            "status": status_value,
            "step_classification": step_classification,
            "proposed_intermediates": chosen_intermediates,
            "llm_reasoning": analysis_text,
            "raw_response": raw_response_text,
            "final_products_present": final_products_present,
            "current_state": current_state,
            "model_used": model_used,
            "tool_calling_used": _use_forced_tools,
            "validation_status": validation_status,
            "executable_candidate_count": executable_candidate_count,
            "has_executable_candidates": has_executable_candidates,
        }
        if executed_cli_commands:
            result["executed_cli_commands"] = executed_cli_commands
        if cli_failures:
            result["cli_failures"] = cli_failures
        if cli_applied_fixes:
            result["cli_applied_fixes"] = cli_applied_fixes

        # Include ranked candidates from multi-candidate schema.
        if ranked_candidates:
            result["candidates"] = ranked_candidates
        if rejected_candidates:
            result["rejected_candidates"] = rejected_candidates[:10]

        if structured_payload is not None:
            result["structured_response"] = structured_payload
        if schema_validation is not None:
            result["schema_validation"] = schema_validation

        result["validated_intermediates"] = intermediate_records[:5]
        if invalid_intermediates:
            result["invalid_intermediates"] = invalid_intermediates[:10]
        if raw_fallbacks:
            result["raw_intermediates"] = raw_fallbacks[:5]
        if rdkit_errors:
            result["rdkit_errors"] = rdkit_errors[:5]

        result["intermediate_count"] = len(chosen_intermediates)

        if step_classification == "final_step":
            result["message"] = "Final products reached - mechanism complete"
        else:
            result["message"] = message_text
        if compaction_notes:
            prior_msg = str(result.get("message") or "").strip()
            compact_msg = "Prompt context was compacted (older context omitted)."
            result["message"] = f"{prior_msg} {compact_msg}".strip()

        if error_messages and model_used != intermediate_model:
            result["note"] = "; ".join(error_messages)
        if not has_validated and invalid_intermediates:
            first_error = invalid_intermediates[0].get("error")
            if first_error and result.get("note"):
                result["note"] += f" | RDKit validation failed: {first_error}"
            elif first_error:
                result["note"] = f"RDKit validation failed: {first_error}"
        if _intermediate_usage:
            result["_llm_usage"] = _intermediate_usage
        if compaction_notes:
            result["prompt_compacted"] = True
            result["compaction_warning"] = (
                "Prompt context was compacted to respect model token limits. Older context may be omitted."
            )
            result["compaction_notes"] = compaction_notes[:8]
        if thread_mode is not None:
            answer_body = (
                json.dumps(structured_payload, sort_keys=True)
                if isinstance(structured_payload, dict)
                else (raw_response_text or "")
            )
            result["thread_turn"] = _thread_turn(answer_body)

        return _serialise(result)
        
    except Exception as e:
        # Fallback to heuristic approach if LLM fails
        _require_rdkit()
        seen: set[str] = set()
        if current_state:
            seen.update(current_state)
        if previous_intermediates:
            seen.update(previous_intermediates)

        intermediates: List[Dict[str, object]] = []

        def _append_candidate(entry: Dict[str, object]) -> None:
            smiles_value = entry.get("smiles")
            if not smiles_value:
                return
            try:
                canonical = _mol_to_extended_smiles(
                    _mol_from_smiles(str(smiles_value)), canonical=True
                )
            except Exception:
                return
            is_degenerate, _degenerate_reason = _is_degenerate_intermediate_smiles(canonical)
            if is_degenerate:
                return
            if canonical in seen:
                return
            candidate = dict(entry)
            candidate["smiles"] = canonical
            intermediates.append(candidate)
            seen.add(canonical)

        for sm in starting_materials:
            mol = _mol_from_smiles(sm)
            for atom in mol.GetAtoms():
                if atom.GetDegree() >= 3 and atom.GetHybridization() == Chem.HybridizationType.SP3:
                    radical = Chem.RWMol(mol)
                    radical.RemoveAtom(atom.GetIdx())
                    radical_smiles = _mol_to_extended_smiles(
                        radical.GetMol(), canonical=True
                    )
                    if radical_smiles in seen:
                        continue
                    intermediates.append(
                        {
                            "derived_from": sm,
                            "type": "radical_fragment",
                            "smiles": radical_smiles,
                        }
                    )
                    seen.add(radical_smiles)
                    break

        start_counts = _atom_counter(starting_materials)
        product_counts = _atom_counter(products)
        delta: Dict[str, int] = {}
        all_elements = set(start_counts) | set(product_counts)
        for element in all_elements:
            delta[element] = product_counts.get(element, 0) - start_counts.get(element, 0)

        if delta.get("O", 0) > 0:
            _append_candidate(
                {
                    "type": "oxygen_source",
                    "smiles": "[O]",
                    "note": "Oxygen insertion suggested by product deficit",
                }
            )
        if delta.get("H", 0) < 0:
            _append_candidate(
                {
                    "type": "hydrogen_byproduct",
                    "smiles": "[HH]",
                    "note": "Excess hydrogen may leave as hydrogen gas",
                }
            )

        if previous_intermediates:
            for prior in reversed(previous_intermediates):
                _append_candidate(
                    {
                        "type": "recovered_intermediate",
                        "smiles": prior,
                        "note": "Reusing prior intermediate after LLM failure",
                    }
                )
                if len(intermediates) >= 5:
                    break

        current_counts = _atom_counter(current_state) if current_state else Counter()
        outstanding: Dict[str, int] = {}
        for element in set(product_counts) | set(current_counts):
            outstanding[element] = product_counts.get(element, 0) - current_counts.get(element, 0)

        element_templates: Dict[str, Dict[str, object]] = {
            "O": {
                "smiles": "[O]",
                "type": "oxygen_source",
                "note": "Products contain more oxygen than current state",
            },
            "H": {
                "smiles": "[OH3+]",
                "type": "proton_source",
                "note": "Products require additional hydrogen; consider hydronium-mediated transfer",
            },
            "N": {
                "smiles": "[NH4+]",
                "type": "ammonium_source",
                "note": "Nitrogen deficit suggests ammonium-like intermediate",
            },
            "Cl": {
                "smiles": "Cl",
                "type": "halide_source",
                "note": "Halogen balance indicates chloride participation",
            },
            "Br": {
                "smiles": "Br",
                "type": "halide_source",
                "note": "Halogen balance indicates bromide participation",
            },
            "F": {
                "smiles": "F",
                "type": "halide_source",
                "note": "Halogen balance indicates fluoride participation",
            },
            "I": {
                "smiles": "I",
                "type": "halide_source",
                "note": "Halogen balance indicates iodide participation",
            },
        }

        for element, amount in sorted(outstanding.items(), key=lambda item: item[1], reverse=True):
            if amount <= 0:
                continue
            template = element_templates.get(element)
            if template:
                _append_candidate(template)
            else:
                _append_candidate(
                    {
                        "type": "atom_balance_hint",
                        "smiles": element,
                        "note": f"Products require {amount} additional {element} atom(s)",
                    }
                )
            if len(intermediates) >= 5:
                break

        for product in products:
            if len(intermediates) >= 5:
                break
            _append_candidate(
                {
                    "type": "product_candidate",
                    "smiles": product,
                    "note": "Target product not yet present; treating as terminal intermediate",
                }
            )
        
        fallback_payload = {
            "status": "fallback",
            "step_classification": "intermediate_step",
            "intermediates": intermediates[:5],
            "non_executable_fallback": True,
            "error": f"LLM call failed: {str(e)}",
            "message": "Using heuristic fallback due to LLM error",
        }
        if response is None:
            # No model answered (provider or bridge-responder outage), as opposed to
            # an answer that could not be used. The coordinator ends the run as
            # inference_unavailable instead of counting this as a bad proposal.
            fallback_payload["no_model_response"] = True
        if compaction_notes:
            fallback_payload["prompt_compacted"] = True
            fallback_payload["compaction_warning"] = (
                "Prompt context was compacted to respect model token limits. Older context may be omitted."
            )
            fallback_payload["compaction_notes"] = compaction_notes[:8]
        if error_messages:
            fallback_payload["error_details"] = error_messages
        if thread_mode is not None and response is not None:
            tool_calls = getattr(response, "tool_calls", None) or []
            if tool_calls and isinstance(tool_calls[0], dict):
                answer_body = str(tool_calls[0].get("arguments") or "")
            else:
                answer_body = extract_text_content(response) or ""
            fallback_payload["thread_turn"] = _thread_turn(answer_body)
        return _serialise(fallback_payload)


def predict_mechanistic_step(
    step_index: int,
    current_state: List[str],
    target_products: List[str],
    electron_pushes: List[Dict[str, object]],
    reaction_smirks: Optional[str] = None,
    predicted_intermediate: Optional[str] = None,
    resulting_state: Optional[List[str]] = None,
    previous_intermediates: Optional[List[str]] = None,
    note: Optional[str] = None,
    starting_materials: Optional[List[str]] = None,
    allowed_extra_species: Optional[List[str]] = None,
) -> str:
    """Validate and record a single mechanistic electron-pushing step.

    Parameters
    ----------
    step_index:
        Zero-based index indicating the position of this step in the overall
        mechanism.
    current_state:
        Ordered list of species (SMILES) present prior to the step.
    target_products:
        Target products used to determine whether this step reaches the final
        outcome.
    electron_pushes:
        A list describing each explicit arrow-pushing move. Prefer the new
        schema with ``kind`` plus ``source_atom`` or ``source_bond`` and
        ``target_atom``; legacy ``start_atom``/``end_atom`` lone-pair entries
        are still accepted as a compatibility fallback.
    reaction_smirks:
        CXSMILES/SMIRKS representation of the step. LLM-facing paths should use
        a ``|mech:v1;...|`` block; deterministic validation will continue using
        `dbe` internally and may infer it from the explicit moves.
    predicted_intermediate:
        The intermediate produced by this step, if any.
    resulting_state:
        Optional explicit list of species after the step. When omitted the tool
        will append ``predicted_intermediate`` to ``current_state`` if supplied.
    previous_intermediates:
        A history of intermediates encountered so far used to guard against
        accidental reverse steps.
    note:
        Free-form explanatory text carried alongside the structured payload.
    starting_materials:
        Original starting materials used to detect unchanged returns and prevent
        no-change steps in the mechanism.
    """

    if step_index < 0:
        raise ValueError("step_index must be at least 0")
    if not electron_pushes:
        raise ValueError("At least one electron push must be provided")

    normalized_moves = normalize_electron_pushes(electron_pushes)
    # Strict radical checking only for explicit one-electron moves (in the
    # pushes or the mech block) or a radical species the step changes or
    # touches; never from H-less bracket atoms in a core-only SMIRKS or an
    # untouched radical spectator.
    _metadata_moves = extract_mechanism_moves(str(reaction_smirks or ""))[1] if reaction_smirks else []
    radical_step = requires_radical_validation(
        list(normalized_moves) + list(_metadata_moves),
        states=[
            list(current_state or []),
            list(resulting_state or []) + ([str(predicted_intermediate)] if predicted_intermediate else []),
        ],
        reaction_smirks=str(reaction_smirks or ""),
    )
    cleaned_pushes = [move.as_dict() for move in normalized_moves]
    if not cleaned_pushes:
        raise ValueError("At least one valid explicit electron push must be provided")

    raw_intermediate = predicted_intermediate
    intermediate_details: Dict[str, Any] = {}
    predicted_intermediate = None

    if raw_intermediate is not None:
        canonical, details = _canonicalise_candidate_smiles(str(raw_intermediate))
        intermediate_details.update(details)
        if canonical is not None:
            predicted_intermediate = canonical
        else:
            fallback_intermediate = (
                details.get("normalized")
                or details.get("raw_cleaned")
                or details.get("raw")
            )
            if (
                isinstance(fallback_intermediate, str)
                and fallback_intermediate
                and _looks_like_smiles(fallback_intermediate)
            ):
                predicted_intermediate = fallback_intermediate
                intermediate_details["validated"] = False
                intermediate_details["fallback_used"] = True

    def _dedupe_species(items: List[str]) -> List[str]:
        seen: set[str] = set()
        deduped: List[str] = []
        for raw in items:
            token = str(raw).strip()
            if not token:
                continue
            signature = token
            if Chem is not None:
                try:
                    mol = Chem.MolFromSmiles(token)
                    if mol is not None:
                        signature = Chem.MolToSmiles(mol) or token
                except Exception:
                    signature = token
            if signature in seen:
                continue
            seen.add(signature)
            deduped.append(token)
        return deduped

    def _intermediate_missing(state: List[str]) -> bool:
        # Compare on the species key, not the string: the canonical form of a
        # radical carries a CXSMILES ``|^1:n|`` tag the model's state does not,
        # and a radical step is not deduped below, so a string test appended a
        # second copy and broke atom balance.
        if not predicted_intermediate or predicted_intermediate in state:
            return False
        from mechanistic_agent.species_identity import contains as _species_contains

        return not _species_contains(state, str(predicted_intermediate))

    resulting: List[str]
    if resulting_state is None:
        resulting = list(current_state)
    else:
        resulting = [str(item) for item in resulting_state]
    if _intermediate_missing(resulting):
        resulting.append(predicted_intermediate)
    resulting_state = resulting if radical_step else _dedupe_species(resulting)

    visited: set[str] = set(previous_intermediates or [])
    is_reverse = False
    if predicted_intermediate and predicted_intermediate in visited:
        is_reverse = True

    resulting_set = set(resulting_state)
    current_set = set(current_state)
    resulting_state_changed = resulting_set != current_set

    # Check for unchanged starting materials
    is_unchanged_starting_materials = False
    if starting_materials:
        starting_set = set(starting_materials)
        if starting_set == resulting_set:
            is_unchanged_starting_materials = True
    if not resulting_state_changed:
        is_unchanged_starting_materials = True

    target_state = assess_target_product_state(
        current_state=current_state,
        resulting_state=resulting_state,
        target_products=target_products,
        starting_materials=starting_materials,
        allowed_extra_species=allowed_extra_species,
    )
    contains_products = bool(target_state["contains_target_product"])

    raw_reaction_smirks: Optional[str] = None
    reaction_smirks_core: Optional[str] = None
    bond_electron_validation: Dict[str, Any] = {}
    bond_electron_deltas_serialised: List[Dict[str, object]] = []

    if reaction_smirks is not None:
        raw_reaction_smirks = str(reaction_smirks).strip()
        if raw_reaction_smirks:
            mech_core, moves, mech_details = extract_mechanism_moves(raw_reaction_smirks)
            core, deltas, details = _extract_dbe_or_infer(raw_reaction_smirks, electron_pushes=cleaned_pushes)
            reaction_smirks_core = core
            actual_bond_deltas = reaction_bond_deltas(mech_core or core)
            implied_deltas = implied_bond_deltas(moves)
            bond_electron_validation = {
                "valid": details.get("error") is None,
                "message": "Delta bond-electron entries parsed successfully"
                if details.get("error") is None
                else None,
            }
            if deltas:
                bond_electron_deltas_serialised = [delta.as_dict() for delta in deltas]
            if details.get("metadata"):
                bond_electron_validation["metadata"] = details["metadata"]
            if details.get("dbe"):
                bond_electron_validation["dbe"] = details["dbe"]
            if details.get("total_delta") is not None:
                bond_electron_validation["total_delta"] = details["total_delta"]
            if mech_details.get("mech"):
                bond_electron_validation["mech"] = mech_details["mech"]
            if mech_details.get("moves"):
                bond_electron_validation["moves"] = mech_details["moves"]
            if details.get("source"):
                bond_electron_validation["dbe_source"] = details["source"]
            if implied_deltas:
                bond_electron_validation["expected_bond_deltas_from_moves"] = implied_deltas
                bond_electron_validation["observed_bond_deltas"] = actual_bond_deltas
            if mech_details.get("error"):
                bond_electron_validation["mech_warning"] = mech_details["error"]
            if details.get("error"):
                bond_electron_validation["valid"] = False
                bond_electron_validation["error"] = details["error"]
            if radical_step:
                strict = validate_radical_moves(core, normalized_moves)
                # A mech block, when present, must agree with the pushes
                # (bond order insensitive); without one the pushes stand alone.
                if mech_details.get("mech") is not None and (mech_details.get("error") or not moves_agree(moves, normalized_moves)):
                    strict = {"valid": False, "error": "Radical mech metadata and electron_pushes must agree"}
                elif not radical_states_match(core, current_state, resulting_state):
                    strict = {"valid": False, "error": "Mapped radical reaction does not match current/resulting state species and multiplicities"}
                bond_electron_validation.update(strict)
                if strict["valid"]:
                    bond_electron_validation.pop("error", None)
        else:
            bond_electron_validation = {
                "valid": False,
                "error": "reaction_smirks was provided but is empty after stripping whitespace",
            }
    else:
        bond_electron_validation = {
            "valid": False,
            "error": "reaction_smirks not provided; supply reaction_smirks plus electron_pushes or dbe metadata",
        }

    payload: Dict[str, object] = {
        "step_index": step_index,
        "current_state": current_state,
        "resulting_state": resulting_state,
        "predicted_intermediate": predicted_intermediate,
        "electron_pushes": cleaned_pushes,
        "contains_target_product": contains_products,
        "matched_target_products": list(target_state["matched_target_products"]),
        "matched_primary_target_products": list(target_state["matched_primary_target_products"]),
        "primary_target_products": list(target_state["primary_target_products"]),
        "productive_target_products": list(target_state["productive_target_products"]),
        "spectator_target_products": list(target_state["spectator_target_products"]),
        "reverse_reaction_detected": is_reverse,
        "unchanged_starting_materials_detected": is_unchanged_starting_materials,
        "resulting_state_changed": resulting_state_changed,
    }
    payload["bond_electron_validation"] = bond_electron_validation
    if bond_electron_deltas_serialised:
        payload["bond_electron_deltas"] = bond_electron_deltas_serialised
    if reaction_smirks_core:
        payload["reaction_smirks"] = reaction_smirks_core
    if raw_reaction_smirks:
        payload["raw_reaction_smirks"] = raw_reaction_smirks
    if not bond_electron_validation.get("valid"):
        payload["bond_electron_guidance"] = {
            "format": _MECH_FORMAT_GUIDANCE,
            "example": _MECH_EXAMPLE,
        }
    if note:
        payload["note"] = note
    if intermediate_details:
        payload["intermediate_details"] = intermediate_details

    status: str = "accepted"
    reason: Optional[str] = None

    if is_reverse:
        status = "rejected"
        reason = "Intermediate was previously observed; treated as reverse reaction"
    elif is_unchanged_starting_materials and not contains_products:
        status = "rejected"
        reason = "Resulting state matches current state; propose a different mechanistic step"
    elif not contains_products:
        if not predicted_intermediate:
            status = "rejected"
            reason = "No intermediate SMILES provided; supply a valid intermediate for forward progress"
        elif not resulting_state_changed:
            status = "rejected"
            reason = "Resulting state unchanged; provide an intermediate distinct from the current state"

    if (
        status == "accepted"
        and not bond_electron_validation.get("valid", False)
        and bond_electron_validation.get("error")
    ):
        status = "accepted_with_warnings"
        bond_electron_validation["level"] = "warning"
    elif bond_electron_validation.get("valid"):
        bond_electron_validation["level"] = "ok"

    payload["status"] = status
    if reason:
        payload["reason"] = reason

    return _serialise(payload)


TOOLKIT = [
    ToolDescriptor(
        name="analyse_balance",
        description="Check atomic balance between starting materials and products.",
        func=analyse_balance,
    ),
    ToolDescriptor(
        name="fingerprint_functional_groups",
        description="Summarise functional groups present in the provided SMILES list.",
        func=fingerprint_functional_groups,
    ),
    ToolDescriptor(
        name="assess_initial_conditions",
        description="Estimate a compatible acidic/basic environment and suggest supportive additives.",
        func=assess_initial_conditions,
    ),
    ToolDescriptor(
        name="predict_missing_reagents",
        description="Use LLM to analyze reaction and suggest missing starting materials and/or products based on stoichiometry and functional groups.",
        func=predict_missing_reagents,
    ),
    ToolDescriptor(
        name="attempt_atom_mapping",
        description="Use an LLM to infer likely atom-to-atom mappings between reactants and products.",
        func=attempt_atom_mapping,
    ),
    ToolDescriptor(
        name="select_reaction_type",
        description="Use an LLM to map the reaction into a known mechanism taxonomy label or no_match.",
        func=select_reaction_type,
    ),
    ToolDescriptor(
        name="recommend_ph",
        description="Recommend pH if none provided, using Dimorphite-DL when available.",
        func=recommend_ph,
    ),
    ToolDescriptor(
        name="propose_intermediates",
        description="Use LLM to analyze reaction state and propose next intermediates or determine if final products are reached.",
        func=propose_intermediates,
    ),
    ToolDescriptor(
        name="predict_mechanistic_step",
        description="Validate a single electron-pushing step within the mechanism loop. REQUIRED: electron_pushes (explicit move objects with kind/source/target fields), step_index, current_state, target_products, reaction_smirks (CXSMILES/SMIRKS plus '|mech:v1;...|'). Optional: predicted_intermediate, resulting_state, previous_intermediates, note, starting_materials.",
        func=predict_mechanistic_step,
    ),
]


__all__ = ["TOOLKIT"]
