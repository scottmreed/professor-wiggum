"""Turn a step validation into retry feedback for the proposer.

Shared by the run coordinator (where the proposer is the harness's own model)
and :mod:`mechanistic_agent.public_api` (where the proposer is an outside host
model, for example a ChatGPT or Grok user reaching ChemIllusion over MCP).
Both must give the proposer the same words for the same failure.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

_VALIDATOR_HINTS: Dict[str, str] = {
    "atom_balance": (
        "Ensure current_state and resulting_state conserve atom counts; include expected "
        "counterions/byproducts and proton transfer species when required."
    ),
    "dbe_metadata": (
        "Ensure reaction_smirks contains parseable |mech:v1;...| metadata and that "
        "bond/electron deltas are consistent with electron_pushes."
    ),
    "state_progress": (
        "Ensure resulting_state is not identical to current_state and reflects forward "
        "mechanistic progress toward target products."
    ),
}


def retry_feedback_for_validation(validation_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Failed and warning checks, one guidance string, and per-check hints."""
    failed_checks: List[str] = []
    guidance_parts: List[str] = []
    warning_checks: List[str] = []
    validator_hints: Dict[str, str] = {}
    checks = validation_payload.get("checks")
    if isinstance(checks, list):
        for check in checks:
            if not isinstance(check, dict):
                continue
            name = str(check.get("name") or "unknown")
            details = check.get("details")
            if check.get("passed") is True:
                if isinstance(details, dict) and bool(details.get("warning_only")):
                    warning_checks.append(name)
                    warnings = details.get("warnings")
                    if isinstance(warnings, list):
                        for warning in warnings:
                            if isinstance(warning, str) and warning.strip():
                                guidance_parts.append(f"{name}: {warning.strip()}")
                                break
                    elif isinstance(warnings, str) and warnings.strip():
                        guidance_parts.append(f"{name}: {warnings.strip()}")
                    if bool(details.get("retry_recommended")):
                        guidance_parts.append(
                            f"{name}: retry recommended with explicit spectator/byproduct carry-through."
                        )
                continue
            failed_checks.append(name)
            if isinstance(details, dict):
                error_code = details.get("error_code")
                fix_suggestions = details.get("fix_suggestions")
                if isinstance(error_code, str) and error_code.strip():
                    guidance_parts.append(f"{name} [{error_code.strip()}]")
                if isinstance(fix_suggestions, list):
                    for suggestion in fix_suggestions:
                        if isinstance(suggestion, str) and suggestion.strip():
                            guidance_parts.append(f"{name}: {suggestion.strip()}")
                            break
                error_text = details.get("error") or details.get("message")
                if isinstance(error_text, str) and error_text.strip():
                    # Provide specific guidance for SMILES validation errors
                    if "Invalid SMILES" in error_text:
                        guidance_parts.append(f"{name}: Invalid SMILES detected - ensure all chemical structures are valid and parseable by RDKit. Avoid excessive radicals, unclosed rings, and invalid atom symbols.")
                    elif "balance_check_failed" in error_text:
                        guidance_parts.append(f"{name}: Atom balance analysis failed - check that all SMILES strings are properly formatted and represent valid chemical structures.")
                    else:
                        guidance_parts.append(f"{name}: {error_text.strip()}")
            if name in _VALIDATOR_HINTS:
                validator_hints[name] = _VALIDATOR_HINTS[name]
    return {
        "failed_checks": failed_checks,
        "warning_checks": warning_checks,
        "guidance": "; ".join(guidance_parts) if guidance_parts else "",
        "validator_hints": validator_hints,
    }


def validation_signature(validation_payload: Dict[str, Any]) -> str:
    """Short hash of the failed checks, to spot a proposer repeating one failure."""
    checks = validation_payload.get("checks")
    compact: List[Dict[str, Any]] = []
    if isinstance(checks, list):
        for check in checks:
            if not isinstance(check, dict):
                continue
            if bool(check.get("passed")):
                continue
            details = check.get("details") if isinstance(check.get("details"), dict) else {}
            compact.append(
                {
                    "name": str(check.get("name") or ""),
                    "error": str(details.get("error") or ""),
                    "message": str(details.get("message") or ""),
                    "total_delta": details.get("total_delta"),
                    "balanced": details.get("balanced"),
                }
            )
    payload = json.dumps(compact, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


__all__ = ["retry_feedback_for_validation", "validation_signature"]
