"""Explicit run coordinator for the local-first mechanistic runtime."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mechanistic_agent.model_registry import get_default_model
from mechanistic_agent.smiles_utils import canonicalize_if_valid, strip_atom_mapping_list

from . import model_context
from .arrow_push import predict_arrow_push_annotation
from .scratchpad import (
    append_backtrack as _scratchpad_backtrack,
    append_failed_path as _scratchpad_failed_path,
    append_step_accepted as _scratchpad_step_accepted,
    append_validation_retry as _scratchpad_validation_retry,
    init_scratchpad as _scratchpad_init,
    read_scratchpad_summary,
)
from .baseline_runner import BaselineRunner
from .db import RunStore
from .global_mapping_context import (
    MAPPED_SPECIES_CONTEXT_KEY,
    mapped_current_state_for,
    render_global_mapping,
    summarize_global_mapping,
)
from .mechanism_moves import normalize_electron_pushes, repair_candidate_reaction_smirks
from .reaction_type_templates import (
    compact_template_for_prompt,
    example_mapping_for_reaction_id,
    load_reaction_type_catalog_for_runtime,
    suggest_reaction_type_for_example,
)
from .subagents import (
    BalanceAgent,
    ConditionsAgent,
    FunctionalGroupsAgent,
    IntermediateAgent,
    MappingAgent,
    MechanismAgent,
    MissingReagentsAgent,
    ReactionTypeAgent,
    ReflectionAgent,
    _extract_step_cost,
)
from .tool_executor import ToolExecutor
from .call_recorder import close_call_context, current_call_context, open_call_context
from .conversation_thread import ConversationThread
from . import arrow_count as _arrow_count
from .bond_electron import build_bond_electron_view
from .reaction_focus import build_reaction_focus
from .proton_transfer import (
    available_shuttles,
    choose_proton_transfer_preference,
    classify_proton_transfer,
)
from .provenance import (
    assign_candidate_ids,
    new_candidate_set_id,
    planned_provenance,
    resolve_step_provenance,
)
from .types import (
    DEFAULT_MAX_RUNTIME_SECONDS,
    CATALYTIC_MAX_STEPS,
    DEFAULT_MAX_STEPS,
    BranchCandidate,
    BranchPoint,
    FailedPath,
    HarnessConfig,
    ModuleSpec,
    RunConfig,
    RunInput,
    RunMode,
    RunState,
    StepResult,
    TemplateGuidanceState,
    TopologyProfile,
    StepValidationCheck,
    normalize_loop_state_mapping,
    StepValidationResult,
)
from .validators import ALL_VALIDATOR_IDS, validate_mechanism_step_output
from .step_feedback import retry_feedback_for_validation, validation_signature


@dataclass
class _LoopContext:
    """Per-loop budgets and notes that a backtrack or a path restart resets."""

    reproposals_by_step: Dict[int, int]
    reproposal_hints: Dict[int, Dict[str, Any]]
    prevalidation_signatures: Dict[int, frozenset]
    # The state the loop started from: where a path restart returns to.
    entry: Dict[str, Any]
    restart_notes: Dict[int, str] = field(default_factory=dict)
    # Steps accepted as a last-resort flagged advance on the current path.
    last_resort_steps: Dict[int, bool] = field(default_factory=dict)
    # Consecutive proposals that no model answered (provider or responder outage).
    no_response_streak: int = 0
    reset_clock: bool = False
    completed: bool = False

    def forget_after(self, step_index: int) -> None:
        """Drop the budgets, hints and notes of every step after ``step_index``
        accepted steps, so the next attempt at those steps starts fresh."""
        for table in (
            self.reproposals_by_step,
            self.reproposal_hints,
            self.prevalidation_signatures,
            self.restart_notes,
            self.last_resort_steps,
        ):
            for key in [k for k in table if k > step_index]:
                del table[key]


class _RunPaused(Exception):
    """Raised when a run is intentionally paused awaiting user decision."""


class RunCoordinator:
    """Coordinates run execution through deterministic and LLM-backed subagents."""

    def __init__(self, store: RunStore) -> None:
        self.store = store
        executor = ToolExecutor()
        self.balance_agent = BalanceAgent(executor)
        self.conditions_agent = ConditionsAgent(executor)
        self.functional_groups_agent = FunctionalGroupsAgent(executor)
        self.missing_reagents_agent = MissingReagentsAgent(executor)
        self.mapping_agent = MappingAgent(executor)
        self.reaction_type_agent = ReactionTypeAgent(executor)
        self.intermediate_agent = IntermediateAgent(executor)
        self.mechanism_agent = MechanismAgent(executor)
        self.reflection_agent = ReflectionAgent()
        # Per-run cache of candidate-rescue results keyed by failure signature so
        # the same imbalance is never re-asked of the model within one run.
        self._rescue_cache: Dict[str, Dict[str, StepResult]] = {}
        self._agent_registry: Dict[str, Any] = {
            "BalanceAgent": self.balance_agent,
            "ConditionsAgent": self.conditions_agent,
            "FunctionalGroupsAgent": self.functional_groups_agent,
            "MissingReagentsAgent": self.missing_reagents_agent,
            "MappingAgent": self.mapping_agent,
            "ReactionTypeAgent": self.reaction_type_agent,
            "IntermediateAgent": self.intermediate_agent,
            "MechanismAgent": self.mechanism_agent,
            "ReflectionAgent": self.reflection_agent,
        }

    @property
    def _base_dir(self):
        """Resolve Mechanistic repo root (code + committed assets).

        Returns ``None`` when the store is a test mock without ``db_path``.
        """
        db_path = getattr(self.store, "db_path", None)
        if db_path is None:
            return None
        from mechanistic_agent.data_paths import repo_root

        return repo_root()

    def _trace_data_root(self):
        db_path = getattr(self.store, "db_path", None)
        if db_path is None:
            return None
        from pathlib import Path

        from mechanistic_agent.data_paths import data_root_for_db

        return data_root_for_db(Path(db_path))

    def _scratchpad_root(self):
        return self._trace_data_root() or self._base_dir

    def _resolve_harness(self, state: RunState) -> HarnessConfig:
        """Resolve harness config from run config, falling back to default."""
        from .registries import HarnessRegistry
        from pathlib import Path
        base_dir = Path(__file__).resolve().parents[2]
        registry = HarnessRegistry(base_dir / "harness_versions")
        return registry.resolve_from_run_config(state.run_config)

    def _enabled_validators(self, harness: HarnessConfig) -> set[str]:
        """Return the set of enabled validator module IDs from harness."""
        return {
            m.id for m in harness.post_step_modules
            if m.enabled and m.group_key == "validators"
        }

    @staticmethod
    def _coerce_bool(value: Any, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "1", "yes", "y", "on"}:
                return True
            if lowered in {"false", "0", "no", "n", "off"}:
                return False
        return default

    @staticmethod
    def _coerce_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _coerce_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _coerce_literal(value: Any, allowed: set[str], default: str) -> str:
        normalized = str(value or "").strip().lower()
        if normalized in allowed:
            return normalized
        return default

    def _build_state(self, run_row: Dict[str, Any]) -> RunState:
        payload = run_row.get("input_payload", {})
        config = run_row.get("config", {})

        hide_products = self._coerce_bool(config.get("hide_products", False), False)
        run_input = RunInput(
            starting_materials=list(payload.get("starting_materials") or []),
            # No-product mode: nothing downstream (prompts, mapping, completion) sees the targets.
            products=[] if hide_products else list(payload.get("products") or []),
            temperature_celsius=float(payload.get("temperature_celsius", 25.0)),
            ph=payload.get("ph"),
            example_id=str(payload.get("example_id") or "").strip() or None,
            catalysts=[
                str(s)
                for s in list(payload.get("catalysts") or []) + list(config.get("resolved_catalysts") or [])
                if str(s or "").strip()
            ],
        )
        max_steps, max_steps_source = self._resolve_max_steps(
            config, run_input.starting_materials, run_input.catalysts
        )
        run_config = RunConfig(
            model=str(config.get("model") or get_default_model()),
            model_name=str(config.get("model_name") or config.get("model") or get_default_model()),
            model_family=str(config.get("model_family") or "openai"),
            step_models=dict(config.get("step_models") or {}),
            step_reasoning=dict(config.get("step_reasoning") or {}),
            thinking_level=config.get("thinking_level"),
            reasoning_level=config.get("reasoning_level"),
            optional_llm_tools=list(config.get("optional_llm_tools") or []),
            functional_groups_enabled=self._coerce_bool(
                config.get("functional_groups_enabled", True),
                True,
            ),
            intermediate_prediction_enabled=self._coerce_bool(
                config.get("intermediate_prediction_enabled", True),
                True,
            ),
            max_steps=max_steps,
            max_steps_source=max_steps_source,
            hide_products=hide_products,
            max_runtime_seconds=self._coerce_float(config.get("max_runtime_seconds", DEFAULT_MAX_RUNTIME_SECONDS), DEFAULT_MAX_RUNTIME_SECONDS),
            api_keys=dict(config.get("api_keys") or {}),
            retry_same_candidate_max=self._coerce_int(config.get("retry_same_candidate_max", 1), 1),
            max_reproposals_per_step=self._coerce_int(config.get("max_reproposals_per_step", 4), 4),
            reproposal_on_repeat_failure=self._coerce_bool(
                config.get("reproposal_on_repeat_failure", True),
                True,
            ),
            reproposal_on_retry_exhausted=self._coerce_bool(
                config.get("reproposal_on_retry_exhausted", True),
                True,
            ),
            unattended=self._coerce_bool(config.get("unattended", False), False),
            zero_data_retention=self._coerce_bool(config.get("zero_data_retention", False), False),
            max_path_restarts=max(0, self._coerce_int(config.get("max_path_restarts", 1), 1)),
            restart_on_poor_audit=self._coerce_bool(config.get("restart_on_poor_audit", False), False),
            max_last_resort_advances=max(0, self._coerce_int(config.get("max_last_resort_advances", 2), 2)),
            max_total_runtime_seconds=(
                self._coerce_float(config.get("max_total_runtime_seconds"), 0.0) or None
                if config.get("max_total_runtime_seconds") is not None
                else None
            ),
            spectator_carry_enabled=self._coerce_bool(config.get("spectator_carry_enabled", True), True),
            stereo_carry_enabled=self._coerce_bool(config.get("stereo_carry_enabled", False), False),
            notation_gate_enabled=self._coerce_bool(config.get("notation_gate_enabled", True), True),
            candidate_rescue_enabled=self._coerce_bool(config.get("candidate_rescue_enabled", True), True),
            step_mapping_enabled=self._coerce_bool(config.get("step_mapping_enabled", True), True),
            arrow_push_annotation_enabled=self._coerce_bool(
                config.get("arrow_push_annotation_enabled", True),
                True,
            ),
            dbe_policy=self._coerce_literal(config.get("dbe_policy"), {"strict", "soft"}, "soft"),  # type: ignore[arg-type]
            chemistry_backend=self._coerce_literal(
                config.get("chemistry_backend"),
                {"auto", "rdkit_cli", "python"},
                "auto",
            ),  # type: ignore[arg-type]
            chemistry_backend_parity=self._coerce_bool(
                config.get("chemistry_backend_parity", False),
                False,
            ),
            rdkit_cli_command=str(config.get("rdkit_cli_command") or "rdkit_cli"),
            rdkit_cli_timeout_seconds=self._coerce_float(
                config.get("rdkit_cli_timeout_seconds", 5.0),
                5.0,
            ),
            reaction_template_policy=self._coerce_literal(
                config.get("reaction_template_policy"),
                {"off", "auto"},
                "auto",
            ),  # type: ignore[arg-type]
            reaction_template_confidence_threshold=self._coerce_float(
                config.get("reaction_template_confidence_threshold", 0.65),
                0.65,
            ),
            reaction_template_margin_threshold=self._coerce_float(
                config.get("reaction_template_margin_threshold", 0.10),
                0.10,
            ),
            reaction_template_disable_step_window=self._coerce_int(
                config.get("reaction_template_disable_step_window", 3),
                3,
            ),
            reaction_template_disable_consecutive_mismatch=self._coerce_int(
                config.get("reaction_template_disable_consecutive_mismatch", 2),
                2,
            ),
            orchestration_mode=self._coerce_literal(
                config.get("orchestration_mode"),
                {"standard", "ralph"},
                "standard",
            ),  # type: ignore[arg-type]
            coordination_topology=self._coerce_literal(
                config.get("coordination_topology"),
                {"sas", "centralized_mas", "independent_mas", "decentralized_mas"},
                "centralized_mas",
            ),  # type: ignore[arg-type]
            harness_name=str(config.get("harness_name") or "default"),
            harness_config_path=(
                str(config.get("harness_config_path"))
                if config.get("harness_config_path")
                else None
            ),
            harness_strategy=self._coerce_literal(
                config.get("harness_strategy"),
                {"latest", "portfolio", "mutate"},
                "latest",
            ),  # type: ignore[arg-type]
            harness_list=(
                [
                    str(item).strip()
                    for item in (config.get("harness_list") or [])
                    if str(item).strip()
                ]
                if isinstance(config.get("harness_list"), list)
                else []
            ),
            max_iterations=max(0, self._coerce_int(config.get("max_iterations", 0), 0)),
            completion_promise="target_products_reached && flow_node:run_complete",
            ralph_max_runtime_seconds=self._coerce_float(
                config.get("ralph_max_runtime_seconds", 6000.0),
                6000.0,
            ),
            max_cost_usd=(
                self._coerce_float(config.get("max_cost_usd"), 0.0)
                if config.get("max_cost_usd") is not None
                else None
            ),
            repeat_failure_signature_limit=max(
                1,
                self._coerce_int(config.get("repeat_failure_signature_limit", 2), 2),
            ),
            adaptive_harness_mode=self._coerce_literal(
                config.get("adaptive_harness_mode")
                or (
                    "conservative"
                    if str(config.get("harness_name") or "default").strip() == "adaptive_default"
                    else "off"
                ),
                {"off", "conservative"},
                "off",
            ),  # type: ignore[arg-type]
            babysit_mode=self._coerce_literal(
                config.get("babysit_mode"),
                {"off", "advisory"},
                "off",
            ),  # type: ignore[arg-type]
            allow_validator_mutation=self._coerce_bool(
                config.get("allow_validator_mutation", False),
                False,
            ),
            mutation_lane=(
                str(config.get("mutation_lane")).strip().lower()
                if str(config.get("mutation_lane") or "").strip().lower()
                in {"topology", "harness", "prompt", "few_shot"}
                else None
            ),
            ralph_parent_run_id=(
                str(config.get("ralph_parent_run_id"))
                if config.get("ralph_parent_run_id")
                else None
            ),
            proceed_on_validation_failure=self._coerce_bool(
                config.get("proceed_on_validation_failure", False),
                False,
            ),
            proceed_only_on_arrow_push_failure=self._coerce_bool(
                config.get("proceed_only_on_arrow_push_failure", True),
                True,
            ),
            balance_mode=(
                self._coerce_balance_mode(config.get("balance_mode"))
            ),
            metal_center_policy=self._coerce_literal(
                config.get("metal_center_policy"),
                {"off", "soft", "strict"},
                "soft",
            ),
            runtime_trace_enabled=self._coerce_bool(
                config.get("runtime_trace_enabled", False),
                False,
            ),
            runtime_trace_label=(
                str(config.get("runtime_trace_label")).strip()
                if config.get("runtime_trace_label")
                else None
            ),
            example_reaction_type_bypass=(
                self._coerce_bool(config.get("example_reaction_type_bypass"), True)
                if config.get("example_reaction_type_bypass") is not None
                else None
            ),
        )
        mode: RunMode = str(run_row.get("mode") or "unverified")  # type: ignore[assignment]

        state = RunState(
            run_id=run_row["id"],
            mode=mode,
            run_input=run_input,
            run_config=run_config,
        )
        state.initialise()
        boundary = payload.get("input_boundary") if isinstance(payload.get("input_boundary"), dict) else {}
        state.mapped_seed_species = [str(s) for s in (boundary.get("original_starting_materials") or [])]
        self._hydrate_state_from_outputs(state)
        return state

    def _hydrate_state_from_outputs(self, state: RunState) -> None:
        outputs = self.store.list_step_outputs(state.run_id)
        mechanism_rows = [
            row
            for row in outputs
            if row.get("step_name") == "mechanism_synthesis"
            and isinstance(row.get("validation"), dict)
            and bool(row["validation"].get("passed"))
        ]
        mechanism_rows.sort(
            key=lambda row: (int(row.get("attempt") or 0), int(row.get("retry_index") or 0))
        )
        if not mechanism_rows:
            # No passed step outputs: nothing else to hydrate (unchanged), but a
            # resume snapshot, if one exists, is still authoritative.
            self._restore_resume_state(state)
            return

        latest = mechanism_rows[-1]
        latest_output = latest.get("output") or {}
        resulting_state = latest_output.get("resulting_state")
        if isinstance(resulting_state, list) and resulting_state:
            state.current_state = [str(item) for item in resulting_state]

        state.step_index = max(int(latest.get("attempt") or 0), state.step_index)

        intermediates: List[str] = []
        for row in mechanism_rows:
            output = row.get("output") or {}
            intermediate = output.get("predicted_intermediate")
            if isinstance(intermediate, str) and intermediate and intermediate not in intermediates:
                intermediates.append(intermediate)
        state.previous_intermediates = intermediates

        step_mapping_rows = [
            row
            for row in outputs
            if row.get("step_name") == "step_atom_mapping"
        ]
        if step_mapping_rows:
            step_mapping_rows.sort(
                key=lambda row: (int(row.get("attempt") or 0), int(row.get("retry_index") or 0))
            )
            latest_mapping = step_mapping_rows[-1].get("output") or {}
            if isinstance(latest_mapping, dict):
                state.latest_step_mapping = {
                    "step_index": int(step_mapping_rows[-1].get("attempt") or 0),
                    "current_state": list(latest_mapping.get("current_state") or []),
                    "resulting_state": list(latest_mapping.get("resulting_state") or []),
                    "mapped_atoms": list(latest_mapping.get("compact_mapped_atoms") or [])[:12],
                    "species_lineage_summary": list(latest_mapping.get("species_lineage_summary") or [])[:8],
                    "unmapped_atoms": list(latest_mapping.get("unmapped_atoms") or [])[:12],
                    "confidence": latest_mapping.get("confidence"),
                }

        reaction_type_rows = [
            row
            for row in outputs
            if row.get("step_name") == "reaction_type_mapping"
        ]
        if reaction_type_rows:
            reaction_type_rows.sort(
                key=lambda row: (int(row.get("attempt") or 0), int(row.get("retry_index") or 0))
            )
            latest_reaction_type = reaction_type_rows[-1].get("output") or {}
            if isinstance(latest_reaction_type, dict):
                self._apply_reaction_type_selection(
                    state,
                    latest_reaction_type,
                    emit_event=False,
                )

        # Branch points (with their untried alternatives) and the mapped loop
        # state come from the latest ``run_resume_state`` snapshot when one
        # exists; older runs fall back to event replay (no alternatives).
        restored_resume_state = self._restore_resume_state(state)

        # Reconstruct branch points and failed paths from stored events.
        events = self.store.list_events(state.run_id) if hasattr(self.store, "list_events") else []
        for ev in events:
            ev_type = ev.get("event_type") or ""
            payload = ev.get("payload") or {}
            if ev_type == "branch_point_created" and not restored_resume_state:
                bp = BranchPoint(
                    step_index=int(payload.get("step_index") or 0),
                    current_state=list(payload.get("current_state") or []),
                    previous_intermediates=list(payload.get("previous_intermediates") or []),
                    template_guidance_snapshot=(
                        dict(payload.get("template_guidance_snapshot") or {})
                        if isinstance(payload.get("template_guidance_snapshot"), dict)
                        else None
                    ),
                )
                # Legacy runs (no run_resume_state rows): the alternatives were
                # never persisted, so only the branch point's existence survives.
                state.branch_points.append(bp)
            elif ev_type == "failed_path_recorded":
                fp = FailedPath(
                    branch_step_index=int(payload.get("branch_step_index") or 0),
                    candidate_rank=int(payload.get("candidate_rank") or 0),
                    steps_taken=list(payload.get("steps_taken") or []),
                    failure_reason=str(payload.get("failure_reason") or ""),
                )
                state.failed_paths.append(fp)
            elif ev_type == "template_guidance_state_updated":
                if isinstance(payload, dict):
                    state.template_guidance_state = TemplateGuidanceState.from_dict(payload)

    # ------------------------------------------------------------------
    # Resume-state persistence (PRD §9.4 blocker 3, §10.12-10.13)
    # ------------------------------------------------------------------

    RESUME_STATE_SCHEMA = "run_resume_state.v1"

    @staticmethod
    def _snapshot_next_id(snapshot: Any) -> int:
        if not isinstance(snapshot, dict):
            return 0
        try:
            return int((snapshot.get("allocator") or {}).get("next_id") or 0)
        except (TypeError, ValueError):
            return 0

    def _mapped_id_high_water(self, state: RunState) -> int:
        marks = [int(state.mapped_id_high_water or 0), self._snapshot_next_id(state.mapped_loop_state)]
        marks.extend(self._snapshot_next_id(snap) for snap in state.mapped_state_history.values())
        return max(marks)

    def _resume_state_payload(self, state: RunState) -> Dict[str, Any]:
        state.mapped_id_high_water = self._mapped_id_high_water(state)
        return {
            "schema": self.RESUME_STATE_SCHEMA,
            "step_index": state.step_index,
            "current_state": list(state.current_state),
            "previous_intermediates": list(state.previous_intermediates),
            "branch_points": [bp.to_persisted_dict() for bp in state.branch_points],
            "mapped_loop_state": state.mapped_loop_state,
            "mapped_state_history": {
                str(k): v for k, v in sorted(state.mapped_state_history.items())
            },
            "mapped_id_high_water": state.mapped_id_high_water,
            "conversation_thread": (
                state.conversation_thread.to_dict()
                if isinstance(state.conversation_thread, ConversationThread)
                else None
            ),
        }

    def _persist_resume_state(self, state: RunState, kind: str) -> None:
        """Snapshot branch points + mapped loop state so resume restores them.

        Persistence only: never alters the run's path and never raises into
        the loop.
        """
        recorder = getattr(self.store, "record_run_resume_state", None)
        if not callable(recorder):
            return
        try:
            recorder(
                state.run_id,
                kind=kind,
                step_index=state.step_index,
                payload=self._resume_state_payload(state),
            )
        except Exception as exc:  # pragma: no cover - defensive
            self._trace(
                state,
                f"RESUME_STATE_PERSIST_FAILED kind={kind} error={type(exc).__name__}: {exc}",
            )

    def _restore_resume_state(self, state: RunState) -> bool:
        """Restore the latest resume snapshot onto ``state``. Returns True if found."""
        loader = getattr(self.store, "get_latest_run_resume_state", None)
        if not callable(loader):
            return False
        try:
            row = loader(state.run_id)
        except Exception:  # pragma: no cover - defensive
            return False
        payload = row.get("payload") if isinstance(row, dict) else None
        if not isinstance(payload, dict) or payload.get("schema") != self.RESUME_STATE_SCHEMA:
            return False

        # Loop cursor as of the last applied candidate. Exact, unlike the
        # step-output heuristic above, which cannot see which candidate was
        # chosen after a backtrack or among parallel candidates.
        if isinstance(payload.get("current_state"), list):
            state.current_state = [str(s) for s in payload["current_state"]]
        if isinstance(payload.get("previous_intermediates"), list):
            state.previous_intermediates = [str(s) for s in payload["previous_intermediates"]]
        try:
            state.step_index = int(payload.get("step_index") or 0)
        except (TypeError, ValueError):
            pass

        state.branch_points = [
            BranchPoint.from_persisted_dict(bp)
            for bp in (payload.get("branch_points") or [])
            if isinstance(bp, dict)
        ]

        history_raw = payload.get("mapped_state_history")
        history: Dict[int, Dict[str, Any]] = {}
        if isinstance(history_raw, dict):
            for key, snap in history_raw.items():
                try:
                    history[int(key)] = dict(snap)
                except (TypeError, ValueError):
                    continue
        state.mapped_state_history = history
        mapped = payload.get("mapped_loop_state")
        state.mapped_loop_state = dict(mapped) if isinstance(mapped, dict) else None
        if isinstance(payload.get("conversation_thread"), dict):
            state.conversation_thread = ConversationThread.from_dict(payload["conversation_thread"])
        try:
            stored_mark = int(payload.get("mapped_id_high_water") or 0)
        except (TypeError, ValueError):
            stored_mark = 0
        state.mapped_id_high_water = max(stored_mark, self._mapped_id_high_water(state))
        # The allocator only advances: carry the run-wide high-water mark into
        # the live snapshot's allocator so no id issued before the pause (on
        # any path) is reissued after resume.
        if state.mapped_loop_state is not None and state.mapped_id_high_water:
            allocator = dict(state.mapped_loop_state.get("allocator") or {})
            allocator["next_id"] = max(
                self._snapshot_next_id(state.mapped_loop_state), state.mapped_id_high_water
            )
            state.mapped_loop_state["allocator"] = allocator
        return True

    def _consume_resumed_alternative(self, state: RunState, candidate: BranchCandidate) -> BranchCandidate:
        """Mark the last-chance alternative as taken on its restored branch point.

        Mirrors ``_backtrack``'s bookkeeping (pop, exhaust, drop later branch
        points, update chosen) for the ``last_chance_backtrack`` resume path so
        the alternative is not offered twice and the remaining ones stay
        reachable. Returns the persisted candidate (with its validation
        summary) when it matches; otherwise the candidate unchanged.
        """
        peek = self._peek_next_alternative(state)
        if peek is None:
            return candidate
        bp, alt = peek
        if (
            bp.step_index != state.step_index
            or alt.rank != candidate.rank
            or alt.intermediate_smiles != candidate.intermediate_smiles
        ):
            return candidate
        index = state.branch_points.index(bp)
        taken = bp.alternatives.pop(0)
        if not bp.alternatives:
            bp.exhausted = True
        state.branch_points = state.branch_points[: index + 1]
        bp.chosen_candidate = taken
        return taken

    def _record_branch_point(
        self,
        state: RunState,
        chosen: BranchCandidate,
        alternatives: List[BranchCandidate],
    ) -> BranchPoint:
        """Store a branch point (Step D) and persist it with its alternatives."""
        bp = BranchPoint(
            step_index=state.step_index,
            current_state=list(state.current_state),
            previous_intermediates=list(state.previous_intermediates),
            template_guidance_snapshot=(
                state.template_guidance_state.as_dict()
                if state.template_guidance_state is not None
                else None
            ),
            chosen_candidate=chosen,
            alternatives=alternatives,
        )
        state.branch_points.append(bp)
        self.store.append_event(
            state.run_id,
            "branch_point_created",
            {
                "step_index": state.step_index,
                "current_state": list(state.current_state),
                "previous_intermediates": list(state.previous_intermediates),
                "template_guidance_snapshot": (
                    bp.template_guidance_snapshot if bp.template_guidance_snapshot is not None else {}
                ),
                "chosen_rank": chosen.rank,
                "chosen_candidate_id": chosen.candidate_id,
                "alternative_count": len(alternatives),
                "alternative_ranks": [a.rank for a in alternatives],
                "alternative_candidate_ids": [a.candidate_id for a in alternatives],
            },
        )
        self._persist_resume_state(state, "branch_point")
        return bp

    def _step_model(self, state: RunState, step_name: str) -> Optional[str]:
        return state.run_config.step_models.get(step_name, state.run_config.model)

    def _step_reasoning(self, state: RunState, step_name: str) -> Optional[str]:
        return state.run_config.step_reasoning.get(step_name)

    @staticmethod
    def _runtime_trace_enabled(state: RunState) -> bool:
        return bool(getattr(state.run_config, "runtime_trace_enabled", False))

    @staticmethod
    def _trace_run_label(state: RunState) -> str:
        label = str(getattr(state.run_config, "runtime_trace_label", "") or "").strip()
        if label:
            return label
        return str(state.run_id or "")[:8]

    @staticmethod
    def _short_text(value: Any, limit: int = 120) -> str:
        text = str(value or "").strip()
        text = re.sub(r"\s+", " ", text)
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 3)] + "..."

    def _short_smiles_list(self, values: Any, *, limit: int = 3) -> str:
        if not isinstance(values, list):
            return ""
        items = [self._short_text(item, 48) for item in values if str(item or "").strip()]
        if not items:
            return ""
        head = items[:limit]
        suffix = ""
        if len(items) > limit:
            suffix = f", +{len(items) - limit} more"
        return "[" + ", ".join(head) + suffix + "]"

    def _summarize_candidate(self, candidate: Dict[str, Any]) -> str:
        rank = int(candidate.get("rank") or 0)
        smiles = self._short_text(candidate.get("intermediate_smiles"), 64) or "n/a"
        smirks = self._short_text(candidate.get("reaction_smirks"), 96)
        pushes = candidate.get("electron_pushes")
        push_count = len(pushes) if isinstance(pushes, list) else 0
        parts = [f"rank={rank}", f"smiles={smiles}"]
        if smirks:
            parts.append(f"smirks={smirks}")
        if push_count:
            parts.append(f"pushes={push_count}")
        resulting = self._short_smiles_list(candidate.get("resulting_state"))
        if resulting:
            parts.append(f"resulting={resulting}")
        return " ".join(parts)

    def _summarize_validation_details(self, details: Any) -> str:
        if not isinstance(details, dict):
            return ""
        parts: List[str] = []
        for key in ("code", "message", "error", "field", "summary"):
            value = details.get(key)
            if value:
                parts.append(f"{key}={self._short_text(value, 96)}")
        chemistry_backend = details.get("chemistry_backend")
        if isinstance(chemistry_backend, dict):
            backend_used = str(chemistry_backend.get("backend_used") or "").strip()
            if backend_used:
                parts.append(f"backend={backend_used}")
            fallback_reason = str(chemistry_backend.get("fallback_reason") or "").strip()
            if fallback_reason:
                parts.append(f"fallback={fallback_reason}")
            rdkit_cli_error_code = str(chemistry_backend.get("rdkit_cli_error_code") or "").strip()
            if rdkit_cli_error_code:
                parts.append(f"rdkit_cli_error={rdkit_cli_error_code}")
        invalid_smiles = details.get("invalid_smiles")
        if isinstance(invalid_smiles, list) and invalid_smiles:
            parts.append(f"invalid_smiles={self._short_smiles_list(invalid_smiles, limit=2)}")
        return " ".join(parts[:5])

    def _summarize_validation(self, validation: Optional[Dict[str, Any]]) -> str:
        if not isinstance(validation, dict):
            return ""
        checks = validation.get("checks")
        if not isinstance(checks, list):
            return "validation=pass" if validation.get("passed") else "validation=fail"
        failed = []
        for item in checks:
            if not isinstance(item, dict):
                continue
            if item.get("passed"):
                continue
            name = str(item.get("name") or "").strip()
            detail = self._summarize_validation_details(item.get("details"))
            failed.append(f"{name}({detail})" if detail else name)
        if validation.get("passed"):
            return "validation=pass"
        if failed:
            return "validation=fail " + "; ".join(failed[:3])
        return "validation=fail"

    def _summarize_step_output(
        self,
        step_name: str,
        output: Dict[str, Any],
        *,
        validation: Optional[Dict[str, Any]] = None,
    ) -> str:
        parts: List[str] = []
        if step_name == "balance_analysis":
            deficits = output.get("remaining_deficit")
            if isinstance(deficits, dict) and deficits:
                parts.append(f"deficit={self._short_text(json.dumps(deficits, sort_keys=True), 96)}")
        elif step_name == "initial_conditions":
            env = self._short_text(output.get("environment"), 24)
            acid = self._short_smiles_list([item.get("smiles") for item in output.get("acid_candidates", []) if isinstance(item, dict)])
            base = self._short_smiles_list([item.get("smiles") for item in output.get("base_candidates", []) if isinstance(item, dict)])
            if env:
                parts.append(f"environment={env}")
            if acid:
                parts.append(f"acid={acid}")
            if base:
                parts.append(f"base={base}")
        elif step_name == "missing_reagents":
            reactants = self._short_smiles_list(output.get("missing_reactants") or output.get("missing_reagents"))
            products = self._short_smiles_list(output.get("missing_products"))
            if reactants:
                parts.append(f"missing_reactants={reactants}")
            if products:
                parts.append(f"missing_products={products}")
        elif step_name in {"atom_mapping", "step_atom_mapping"}:
            for key in ("mapped_reaction", "reaction_smirks", "mapping"):
                value = self._short_text(output.get(key), 120)
                if value:
                    parts.append(f"{key}={value}")
                    break
        elif step_name == "reaction_type_mapping":
            selected = self._short_text(output.get("selected_label_exact"), 48)
            confidence = output.get("confidence")
            if selected:
                parts.append(f"selected={selected}")
            if isinstance(confidence, (int, float)):
                parts.append(f"confidence={float(confidence):.2f}")
        elif step_name == "mechanism_step_proposal":
            candidates = output.get("candidates")
            rejected = output.get("rejected_candidates")
            topology = self._short_text(output.get("topology"), 32)
            if topology:
                parts.append(f"topology={topology}")
            if isinstance(candidates, list):
                parts.append(f"candidates={len(candidates)}")
                if candidates:
                    parts.append(
                        " | ".join(
                            self._summarize_candidate(dict(item))
                            for item in candidates[:3]
                            if isinstance(item, dict)
                        )
                    )
            if isinstance(rejected, list) and rejected:
                parts.append(f"rejected={len(rejected)}")
        elif step_name == "mechanism_synthesis":
            predicted = self._short_text(output.get("predicted_intermediate"), 64)
            smirks = self._short_text(output.get("reaction_smirks") or output.get("raw_reaction_smirks"), 120)
            pushes = output.get("electron_pushes")
            push_count = len(pushes) if isinstance(pushes, list) else 0
            current = self._short_smiles_list(output.get("current_state"))
            resulting = self._short_smiles_list(output.get("resulting_state"))
            if predicted:
                parts.append(f"predicted={predicted}")
            if smirks:
                parts.append(f"smirks={smirks}")
            parts.append(f"pushes={push_count}")
            if current:
                parts.append(f"current={current}")
            if resulting:
                parts.append(f"resulting={resulting}")
            if output.get("contains_target_product") is not None:
                parts.append(f"contains_target={bool(output.get('contains_target_product'))}")
        elif step_name == "candidate_rescue":
            status = self._short_text(output.get("status"), 32)
            error = self._short_text(output.get("error"), 64)
            add_reactants = self._short_smiles_list(output.get("add_reactants"))
            add_products = self._short_smiles_list(output.get("add_products"))
            if status:
                parts.append(f"status={status}")
            if error:
                parts.append(f"error={error}")
            if add_reactants:
                parts.append(f"add_reactants={add_reactants}")
            if add_products:
                parts.append(f"add_products={add_products}")
        elif step_name in ALL_VALIDATOR_IDS:
            passed = output.get("passed")
            if passed is not None:
                parts.append(f"passed={bool(passed)}")
            detail = self._summarize_validation_details(output.get("details"))
            if detail:
                parts.append(detail)

        validation_summary = self._summarize_validation(validation)
        if validation_summary:
            parts.append(validation_summary)
        return " ".join(part for part in parts if part).strip()

    def _trace(
        self,
        state: RunState,
        message: str,
        *,
        step_name: Optional[str] = None,
        attempt: Optional[int] = None,
        retry_index: Optional[int] = None,
    ) -> None:
        if not self._runtime_trace_enabled(state):
            return
        prefix_parts = [f"TRACE[{self._trace_run_label(state)}"]
        if step_name:
            prefix_parts.append(f"step={step_name}")
        if attempt is not None:
            prefix_parts.append(f"attempt={attempt}")
        if retry_index is not None:
            prefix_parts.append(f"retry={retry_index}")
        prefix = " ".join(prefix_parts) + "]"
        print(f"{prefix} {message}", flush=True)

    def _record_step(self, state: RunState, result: StepResult) -> None:
        validation_payload = result.validation.as_dict() if result.validation else None
        # Provenance is normalized by the actual engine (Observatory PRD §12.3):
        # deterministic/human steps never inherit the run's fallback model, and
        # ``output.model_used`` (provider fallback inside tools.py) wins over
        # the configured model.
        live_ctx = current_call_context()
        live_calls = None
        if live_ctx is not None and live_ctx.step_name == result.step_name and live_ctx.run_id == state.run_id:
            live_calls = list(live_ctx.calls)
            close_call_context()
        provenance = resolve_step_provenance(
            result,
            configured_model=self._step_model(state, result.step_name),
            configured_reasoning=self._step_reasoning(state, result.step_name),
            live_calls=live_calls,
        )
        resolved_model = provenance.resolved_model
        resolved_reasoning = provenance.resolved_reasoning
        live_call_ids = {c.call_id for c in (live_calls or [])}
        self.store.record_step_output(
            run_id=state.run_id,
            step_name=result.step_name,
            attempt=result.attempt,
            retry_index=result.retry_index,
            source=result.source,
            model=resolved_model,
            reasoning_level=resolved_reasoning,
            tool_name=result.tool_name,
            output=result.output,
            validation=validation_payload,
            accepted_bool=None,
            usage=result.token_usage,
            cost=result.cost,
        )
        # Call-level events first so the step_output summary can point at them
        # (PRD §13, derived "M0a" path).
        for call in provenance.calls:
            if call.call_id in live_call_ids:
                continue  # already emitted live by the RecordingChatAdapter
            self.store.append_event(
                state.run_id,
                "inference_call_completed" if call.status == "completed" else "inference_call_failed",
                call.to_dict(),
                step_name=result.step_name,
            )
        self.store.append_event(
            state.run_id,
            "step_output",
            {
                "step_name": result.step_name,
                "tool_name": result.tool_name,
                "attempt": result.attempt,
                "retry_index": result.retry_index,
                "source": result.source,
                "output": result.output,
                "validation": validation_payload,
                "provenance": provenance.as_dict(),
            },
            step_name=result.step_name,
        )
        trace_score: Optional[float] = None
        if isinstance(validation_payload, dict):
            trace_score = 1.0 if bool(validation_payload.get("passed")) else 0.0
        prompt_version_id = self.store.resolve_run_step_prompt_id(
            run_id=state.run_id,
            step_name=result.step_name,
            attempt=result.attempt,
        )
        model_version_id: Optional[str] = None
        if result.source in ("llm", "jev") and resolved_model:
            model_version_id = self.store.upsert_model_version(
                model_name=resolved_model,
                reasoning_level=resolved_reasoning,
            )
        # Calculate step duration
        step_key = f"{result.step_name}_{result.attempt}_{result.retry_index}"
        start_time = state.step_start_times.get(step_key)
        captured_at = time.time()
        duration_seconds = captured_at - start_time if start_time else None

        # Format duration in human readable format
        duration_human = None
        if duration_seconds is not None:
            if duration_seconds < 60:
                duration_human = f"{duration_seconds:.1f}s"
            elif duration_seconds < 3600:
                minutes = int(duration_seconds // 60)
                seconds = duration_seconds % 60
                duration_human = f"{minutes}m {seconds:.1f}s"
            else:
                hours = int(duration_seconds // 3600)
                minutes = int((duration_seconds % 3600) // 60)
                duration_human = f"{hours}h {minutes}m"

        self.store.add_trace_record(
            run_id=state.run_id,
            step_name=result.step_name,
            model=resolved_model,
            reasoning_level=resolved_reasoning,
            prompt_version_id=prompt_version_id,
            model_version_id=model_version_id,
            score=trace_score,
            source="run",
            trace={
                "tool_name": result.tool_name,
                "attempt": result.attempt,
                "retry_index": result.retry_index,
                "output": result.output,
                "validation": validation_payload,
                "captured_at": captured_at,
                "duration_seconds": duration_seconds,
                "duration_human": duration_human,
                "token_usage": result.token_usage,
                "cost": result.cost,
            },
        )

        validation = validation_payload
        if isinstance(validation, dict) and validation.get("passed") is False:
            self.store.append_event(
                state.run_id,
                "step_failed",
                {
                    "step_name": result.step_name,
                    "attempt": result.attempt,
                    "retry_index": result.retry_index,
                    "validation": validation,
                },
                step_name=result.step_name,
            )
        else:
            self.store.append_event(
                state.run_id,
                "step_completed",
                {
                    "step_name": result.step_name,
                    "attempt": result.attempt,
                    "retry_index": result.retry_index,
                },
                step_name=result.step_name,
            )
        duration_text = f" duration={duration_seconds:.2f}s" if duration_seconds is not None else ""
        summary = self._summarize_step_output(
            result.step_name,
            result.output if isinstance(result.output, dict) else {},
            validation=validation_payload,
        )
        self._trace(
            state,
            f"DONE tool={result.tool_name} source={result.source}{duration_text} {summary}".strip(),
            step_name=result.step_name,
            attempt=result.attempt,
            retry_index=result.retry_index,
        )

    def _mark_step_started(
        self,
        state: RunState,
        *,
        step_name: str,
        tool_name: str,
        attempt: int = 1,
        retry_index: int = 0,
    ) -> None:
        start_time = time.time()
        state.step_start_times[f"{step_name}_{attempt}_{retry_index}"] = start_time
        policy = getattr(state, "decision_policy", None)
        jev_cfg = getattr(state, "jev_config", None)
        planned = planned_provenance(
            step_name,
            step_models=state.run_config.step_models,
            default_model=state.run_config.model,
            step_reasoning=state.run_config.step_reasoning,
            reaction_type_policy=str(getattr(policy, "reaction_type", "llm") or "llm"),
            jev_model=getattr(jev_cfg, "model", None),
        )
        self.store.append_event(
            state.run_id,
            "step_started",
            {
                "step_name": step_name,
                "tool_name": tool_name,
                "attempt": attempt,
                "retry_index": retry_index,
                "start_time": start_time,
                **planned,
            },
            step_name=step_name,
        )
        # Live call recording for this step (Observatory PRD §13 M0b): any chat
        # adapter obtained until _record_step() closes the context emits
        # inference_call_started/completed/failed with measured latency.
        run_id = state.run_id

        def _sink(event_type: str, payload: Dict[str, Any], *, step_name: Optional[str] = None) -> None:
            self.store.append_event(run_id, event_type, payload, step_name=step_name)

        open_call_context(
            run_id=run_id,
            step_name=step_name,
            attempt=attempt,
            retry_index=retry_index,
            sink=_sink,
            planned_model=planned.get("planned_model"),
            planned_reasoning=planned.get("planned_reasoning"),
        )
        context_parts = [f"START tool={tool_name}"]
        if step_name in {"mechanism_step_proposal", "mechanism_synthesis"}:
            current = self._short_smiles_list(state.current_state)
            targets = self._short_smiles_list(state.run_input.products)
            if current:
                context_parts.append(f"current={current}")
            if targets:
                context_parts.append(f"targets={targets}")
        self._trace(
            state,
            " ".join(context_parts),
            step_name=step_name,
            attempt=attempt,
            retry_index=retry_index,
        )

    def _existing_steps(self, run_id: str) -> set[str]:
        outputs = self.store.list_step_outputs(run_id)
        return {str(row.get("step_name") or "") for row in outputs}

    def _latest_output_by_step(self, run_id: str, step_name: str) -> Optional[Dict[str, Any]]:
        rows = [
            row
            for row in self.store.list_step_outputs(run_id)
            if row.get("step_name") == step_name
        ]
        if not rows:
            return None
        rows.sort(key=lambda row: (int(row.get("attempt") or 0), int(row.get("retry_index") or 0)))
        output = rows[-1].get("output")
        return dict(output) if isinstance(output, dict) else None

    def _initial_context_by_step(self, state: RunState) -> Dict[str, Optional[Dict[str, Any]]]:
        return {
            "balance_analysis": self._latest_output_by_step(state.run_id, "balance_analysis"),
            "functional_groups": self._latest_output_by_step(state.run_id, "functional_groups"),
            "ph_recommendation": self._latest_output_by_step(state.run_id, "ph_recommendation"),
            "initial_conditions": self._latest_output_by_step(state.run_id, "initial_conditions"),
            "missing_reagents": self._latest_output_by_step(state.run_id, "missing_reagents"),
            "atom_mapping": self._latest_output_by_step(state.run_id, "atom_mapping"),
        }

    def _emit_template_guidance_state(self, state: RunState) -> None:
        if state.template_guidance_state is None:
            return
        self.store.append_event(
            state.run_id,
            "template_guidance_state_updated",
            state.template_guidance_state.as_dict(),
        )

    @staticmethod
    def _selection_confidence_gap(output: Dict[str, Any]) -> Optional[float]:
        selected = output.get("selected_label_exact")
        selected_label = str(selected or "").strip()
        selected_conf = float(output.get("confidence") or 0.0)
        top_candidates = output.get("top_candidates")
        if not isinstance(top_candidates, list) or not top_candidates:
            return None

        selected_in_top = False
        best_alt: Optional[float] = None
        for row in top_candidates:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label_exact") or "").strip()
            confidence = row.get("confidence")
            if not isinstance(confidence, (int, float)):
                continue
            score = float(confidence)
            if selected_label and label == selected_label:
                selected_in_top = True
                continue
            if best_alt is None or score > best_alt:
                best_alt = score

        # When selected label is absent from top_candidates, treat selected_conf as top-1.
        if best_alt is None:
            return None
        if not selected_in_top and selected_label and selected_label != "no_match":
            return max(0.0, selected_conf - best_alt)
        return max(0.0, selected_conf - best_alt)

    @staticmethod
    def _guidance_mode_for_selection(
        *,
        confidence: float,
        confidence_threshold: float,
        confidence_gap: Optional[float],
        margin_threshold: float,
    ) -> Tuple[str, Optional[str]]:
        if confidence < confidence_threshold:
            return "disabled", f"selection_confidence_below_threshold_{confidence_threshold:.2f}"
        if confidence_gap is not None and confidence_gap < margin_threshold:
            return "weak", f"selection_confidence_gap_below_margin_{margin_threshold:.2f}"
        return "active", None

    def _apply_reaction_type_selection(
        self,
        state: RunState,
        output: Dict[str, Any],
        *,
        emit_event: bool,
    ) -> None:
        state.reaction_type_selection = {
            "selected_label_exact": output.get("selected_label_exact"),
            "selected_type_id": output.get("selected_type_id"),
            "confidence": output.get("confidence"),
            "rationale": output.get("rationale"),
            "top_candidates": list(output.get("top_candidates") or []),
        }
        selected_template = output.get("selected_template")
        state.selected_reaction_template = (
            dict(selected_template) if isinstance(selected_template, dict) else None
        )
        selected_label = str(output.get("selected_label_exact") or "").strip()
        selected_type_id = str(output.get("selected_type_id") or "").strip() or None
        confidence = float(output.get("confidence") or 0.0)
        from mechanistic_agent.decisions.policies import resolve_reaction_type_gates

        # LLM selections use the RunConfig gates; Jev selections use the
        # harness jev.thresholds when set, else the same RunConfig gates.
        gates = resolve_reaction_type_gates(
            decision_engine=str(output.get("decision_engine") or "") or None,
            jev=getattr(state, "jev_config", None),
            run_confidence_threshold=state.run_config.reaction_template_confidence_threshold,
            run_margin_threshold=state.run_config.reaction_template_margin_threshold,
        )
        confidence_threshold = float(gates["confidence_threshold"])
        margin_threshold = float(gates["margin_threshold"])
        confidence_gap = self._selection_confidence_gap(output)

        if selected_label and selected_label != "no_match" and state.selected_reaction_template:
            guidance_mode, disable_reason = self._guidance_mode_for_selection(
                confidence=confidence,
                confidence_threshold=confidence_threshold,
                confidence_gap=confidence_gap,
                margin_threshold=margin_threshold,
            )
            decision_reason = disable_reason or "selection_passed_thresholds"
            state.template_guidance_state = TemplateGuidanceState(
                mode=guidance_mode,  # type: ignore[arg-type]
                selected_type_id=selected_type_id,
                selected_label_exact=selected_label,
                selection_confidence=confidence,
                selection_confidence_gap=confidence_gap,
                selection_confidence_threshold=confidence_threshold,
                selection_margin_threshold=margin_threshold,
                suitable_step_count=int(
                    state.selected_reaction_template.get("suitable_step_count") or 0
                ),
                current_template_step_index=1,
                completed_steps_count=0,
                alignment_history=[],
                disable_reason=disable_reason,
                selection_decision_reason=decision_reason,
            )
        elif selected_label == "no_match":
            state.template_guidance_state = TemplateGuidanceState(
                mode="no_match",
                selection_confidence=confidence,
                selection_confidence_gap=confidence_gap,
                selection_confidence_threshold=confidence_threshold,
                selection_margin_threshold=margin_threshold,
                selection_decision_reason="no_template_match",
            )
            state.selected_reaction_template = None
        else:
            state.template_guidance_state = TemplateGuidanceState(
                mode="disabled",
                selection_confidence=confidence,
                selection_confidence_gap=confidence_gap,
                selection_confidence_threshold=confidence_threshold,
                selection_margin_threshold=margin_threshold,
                disable_reason="invalid_template_selection",
                selection_decision_reason="invalid_template_selection",
            )
            state.selected_reaction_template = None

        if emit_event:
            self._emit_template_guidance_state(state)

    def _build_template_guidance_payload(self, state: RunState) -> Optional[Dict[str, Any]]:
        guidance_state = state.template_guidance_state
        if guidance_state is None or guidance_state.mode not in {"active", "weak"}:
            return None
        template = state.selected_reaction_template
        if not isinstance(template, dict):
            return None
        guidance_strength = "strong" if guidance_state.mode == "active" else "weak"
        confidence_gap = None
        if isinstance(state.reaction_type_selection, dict):
            confidence_gap = self._selection_confidence_gap(state.reaction_type_selection)

        history = list(guidance_state.alignment_history or [])
        recent = history[-3:]
        alignment_summary = "no prior alignment signal"
        if recent:
            alignment_summary = "; ".join(
                f"step {int(item.get('step_index') or 0)}: {item.get('alignment')}"
                for item in recent
            )

        steps = []
        for item in list(template.get("generic_mechanism_steps") or [])[:8]:
            if not isinstance(item, dict):
                continue
            steps.append(
                {
                    "step_index": int(item.get("step_index") or 0),
                    "reaction_generic": str(item.get("reaction_generic") or ""),
                    "note": str(item.get("note") or ""),
                }
            )

        return {
            "selected_type_id": guidance_state.selected_type_id,
            "selected_label_exact": guidance_state.selected_label_exact,
            "selection_confidence": guidance_state.selection_confidence,
            "confidence_gap": confidence_gap,
            "guidance_strength": guidance_strength,
            "suitable_step_count": guidance_state.suitable_step_count,
            "current_template_step_index": guidance_state.current_template_step_index,
            "completed_steps_count": guidance_state.completed_steps_count,
            "alignment_summary": alignment_summary,
            "recent_alignment": recent,
            "template_steps": steps,
            "advisory_only": True,
        }

    @staticmethod
    def _merge_unique_species(base: List[str], additions: List[str]) -> List[str]:
        # Shared with the candidate rescue so its status describes what is applied here.
        from mechanistic_agent.balance import merge_unique_species

        return merge_unique_species(base, additions)

    @staticmethod
    def _constraint_replacements_for_species(
        species: str,
        proposal_constraints: Dict[str, Any],
    ) -> List[str]:
        replacements: List[str] = []
        for pair in proposal_constraints.get("conjugate_pairs") or []:
            if not isinstance(pair, dict):
                continue
            left = str(pair.get("left") or "").strip()
            right = str(pair.get("right") or "").strip()
            if species == left and right:
                replacements.append(right)
            elif species == right and left:
                replacements.append(left)
        deduped: List[str] = []
        seen: set[str] = set()
        for item in replacements:
            if item in seen:
                continue
            deduped.append(item)
            seen.add(item)
        return deduped

    @staticmethod
    def _canonicalize_constraint_species_list(items: Any) -> List[str]:
        canonical: List[str] = []
        seen: set[str] = set()
        if not isinstance(items, list):
            return canonical
        for item in items:
            text = str(item or "").strip()
            if not text:
                continue
            normalized = canonicalize_if_valid(text) or text
            if normalized in seen:
                continue
            canonical.append(normalized)
            seen.add(normalized)
        return canonical

    def _build_proposal_constraint_guidance(self, state: RunState) -> Optional[Dict[str, Any]]:
        missing_output = self._latest_output_by_step(state.run_id, "missing_reagents") or {}
        proposal_constraints = (
            dict(missing_output.get("proposal_constraints") or {})
            if isinstance(missing_output.get("proposal_constraints"), dict)
            else {}
        )
        species_registry = [
            dict(item)
            for item in (missing_output.get("species_registry") or [])
            if isinstance(item, dict)
        ]
        participant_summary = (
            dict(missing_output.get("participant_summary") or {})
            if isinstance(missing_output.get("participant_summary"), dict)
            else {}
        )

        if state.selected_reaction_template and isinstance(state.selected_reaction_template, dict):
            raw_byproducts = state.selected_reaction_template.get("canonical_byproducts") or []
            canonical_byproducts = self._canonicalize_constraint_species_list(
                [str(item) for item in raw_byproducts if isinstance(item, str)]
            )
            proposal_constraints["canonical_byproducts"] = self._merge_unique_species(
                self._canonicalize_constraint_species_list(
                    list(proposal_constraints.get("canonical_byproducts") or [])
                ),
                canonical_byproducts,
            )
            proposal_constraints["allowed_generated_species"] = self._merge_unique_species(
                self._canonicalize_constraint_species_list(
                    list(proposal_constraints.get("allowed_generated_species") or [])
                ),
                canonical_byproducts,
            )

        # attempt_atom_mapping nests confidence under llm_response; see
        # global_mapping_context.summarize_global_mapping.
        atom_mapping_summary = summarize_global_mapping(
            self._latest_output_by_step(state.run_id, "atom_mapping")
        )

        if not proposal_constraints and not species_registry and not participant_summary and not atom_mapping_summary:
            return None

        return {
            "proposal_constraints": proposal_constraints,
            "species_registry": species_registry[:12],
            "participant_summary": participant_summary,
            "atom_mapping_summary": atom_mapping_summary,
        }

    def _build_global_mapping_species_context(self, state: RunState) -> Optional[Dict[str, List[str]]]:
        """Atom-mapped SMILES rendered from the global ``atom_mapping`` output.

        Returns the ``mapped_starting_materials`` / ``mapped_products`` /
        ``mapped_current_state`` arguments for ``propose_intermediates``, or
        ``None`` when the module did not run or no mapped pair is usable.
        """
        output = self._latest_output_by_step(state.run_id, "atom_mapping")
        if not isinstance(output, dict):
            return None
        llm_response = output.get("llm_response")
        if not isinstance(llm_response, dict):
            return None
        # Render on the same map-free canonical SMILES the mapping LLM saw.
        starting = strip_atom_mapping_list(list(state.run_input.starting_materials))
        products = strip_atom_mapping_list(list(state.run_input.products))
        rendered = render_global_mapping(starting, products, llm_response.get("mapped_atoms"))
        mapped_starting = list(rendered.get("mapped_starting_materials") or [])
        mapped_products = list(rendered.get("mapped_products") or [])
        if not mapped_starting and not mapped_products:
            return None
        return {
            "mapped_starting_materials": mapped_starting,
            "mapped_products": mapped_products,
            "mapped_current_state": mapped_current_state_for(
                list(state.current_state), starting, mapped_starting
            ),
        }

    def _apply_candidate_constraint_repairs(
        self,
        state: RunState,
        candidate: Dict[str, Any],
        proposal_constraints: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[str]]:
        resulting_state = candidate.get("resulting_state")
        if not isinstance(resulting_state, list):
            return dict(candidate), []

        repaired = dict(candidate)
        repaired_state = [str(item) for item in resulting_state if str(item).strip()]
        repair_notes: List[str] = []
        persistent_species = set(
            self._canonicalize_constraint_species_list(
                list(proposal_constraints.get("persistent_species") or [])
            )
            + self._canonicalize_constraint_species_list(
                list(proposal_constraints.get("spectator_species") or [])
            )
            + self._canonicalize_constraint_species_list(
                list(proposal_constraints.get("counterion_species") or [])
            )
        )

        for species in list(state.current_state):
            if species not in persistent_species:
                continue
            if species in repaired_state:
                continue
            replacements = self._constraint_replacements_for_species(species, proposal_constraints)
            if replacements and any(item in repaired_state for item in replacements):
                continue
            repaired_state.append(species)
            repair_notes.append(f"carried_persistent_species:{species}")

        if repair_notes:
            repaired["resulting_state"] = repaired_state
            repaired["constraint_repairs"] = list(repair_notes)
        return repaired, repair_notes

    def _prevalidate_candidate_against_constraints(
        self,
        state: RunState,
        candidate: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        guidance = self._build_proposal_constraint_guidance(state)
        if not isinstance(guidance, dict):
            return dict(candidate), None
        proposal_constraints = guidance.get("proposal_constraints")
        if not isinstance(proposal_constraints, dict) or not proposal_constraints:
            return dict(candidate), None

        # Declared spectators / additives may remain in the final state without
        # blocking the all-targets-reached completion check.
        try:
            state.allowed_extra_species = self._canonicalize_constraint_species_list(
                list(proposal_constraints.get("condition_support_species") or [])
                + list(proposal_constraints.get("persistent_species") or [])
                + list(proposal_constraints.get("spectator_species") or [])
                + list(proposal_constraints.get("counterion_species") or [])
            )
        except Exception:
            pass

        repaired_candidate, repair_notes = self._apply_candidate_constraint_repairs(
            state,
            candidate,
            proposal_constraints,
        )
        resulting_state = repaired_candidate.get("resulting_state")
        if not isinstance(resulting_state, list):
            return repaired_candidate, None

        current_state = [str(item) for item in state.current_state if str(item).strip()]
        resulting_clean = [str(item) for item in resulting_state if str(item).strip()]
        introduced = [item for item in resulting_clean if item not in current_state]
        forbidden_new = set(
            self._canonicalize_constraint_species_list(
                list(proposal_constraints.get("forbidden_new_species") or [])
            )
        )
        violating_species = sorted(item for item in introduced if item in forbidden_new)
        if violating_species:
            return repaired_candidate, {
                "reason": "forbidden_new_species",
                "species": violating_species,
                "environment": proposal_constraints.get("environment"),
                "repair_notes": repair_notes,
            }

        persistent_missing: List[str] = []
        for species in self._canonicalize_constraint_species_list(
            list(proposal_constraints.get("persistent_species") or [])
        ):
            if species not in current_state:
                continue
            if species in resulting_clean:
                continue
            replacements = self._constraint_replacements_for_species(species, proposal_constraints)
            if replacements and any(item in resulting_clean for item in replacements):
                continue
            persistent_missing.append(species)

        if persistent_missing:
            return repaired_candidate, {
                "reason": "persistent_species_removed",
                "species": persistent_missing,
                "environment": proposal_constraints.get("environment"),
                "repair_notes": repair_notes,
            }

        return repaired_candidate, None

    @staticmethod
    def _build_example_mapping_output(
        *,
        mapping: Dict[str, Any],
        catalog: Dict[str, Any],
        reason: str,
        example_id: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        selected_type_id = str(mapping.get("mechanism_type_id") or mapping.get("selected_type_id") or "").strip()
        selected_label = str(mapping.get("mechanism_type_label") or mapping.get("selected_label_exact") or "").strip()
        by_id = dict(catalog.get("by_id") or {})
        by_label = dict(catalog.get("by_label") or {})

        template = None
        if selected_type_id and selected_type_id in by_id:
            template = by_id[selected_type_id]
        elif selected_label and selected_label in by_label:
            template = by_label[selected_label]
            selected_type_id = str(template.get("type_id") or "")
            selected_label = str(template.get("label_exact") or selected_label)
        if not isinstance(template, dict):
            return None

        confidence_raw = mapping.get("confidence")
        confidence = 0.99
        if isinstance(confidence_raw, (int, float)):
            confidence = max(0.0, min(1.0, float(confidence_raw)))

        rationale_text = str(mapping.get("rationale") or "").strip()
        if not rationale_text:
            rationale_text = reason

        return {
            "status": "success",
            "selected_label_exact": selected_label,
            "selected_type_id": selected_type_id,
            "confidence": confidence,
            "rationale": rationale_text,
            "top_candidates": [
                {
                    "label_exact": selected_label,
                    "type_id": selected_type_id,
                    "confidence": confidence,
                }
            ],
            "selected_template": compact_template_for_prompt(template),
            "available_reaction_type_count": len(list(catalog.get("templates") or [])),
            "model_used": "deterministic_example_mapping",
            "tool_calling_used": False,
            "example_id": example_id,
        }

    # RunConfig keys a harness may default via ``run_config_defaults``.
    _HARNESS_RUN_CONFIG_DEFAULT_KEYS: frozenset = frozenset(
        {
            "proceed_on_validation_failure",
            "proceed_only_on_arrow_push_failure",
            "balance_mode",
            "metal_center_policy",
            "candidate_rescue_enabled",
            "retry_same_candidate_max",
            "max_reproposals_per_step",
            "repeat_failure_signature_limit",
            "reproposal_on_retry_exhausted",
            "spectator_carry_enabled",
            "stereo_carry_enabled",
            "notation_gate_enabled",
            "max_path_restarts",
            "restart_on_poor_audit",
            "max_last_resort_advances",
        }
    )

    def _apply_harness_run_config_defaults(
        self,
        state: RunState,
        harness: Optional[HarnessConfig],
        *,
        raw_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply ``harness.run_config_defaults`` for keys the run left unset.

        Explicit per-run values (present in the stored run config) always win;
        the harness only fills gaps. Returns the applied overrides so callers
        and tests can inspect them.

        Per-candidate retry budget (``retry_same_candidate_max``), highest
        precedence first:

        1. an explicit run value (run config key, ``--retry-same-candidate-max``
           on the CLI, ``retry_same_candidate_max`` in the API request);
        2. ``run_config_defaults.retry_same_candidate_max`` in harness.json;
        3. ``loop_module.max_retries_per_candidate`` in harness.json;
        4. the ``RunConfig`` dataclass default (1).
        """
        if harness is None:
            return {}
        explicit = raw_config if isinstance(raw_config, dict) else {}
        applied: Dict[str, Any] = {}
        sources: Dict[str, str] = {}
        for key, value in dict(getattr(harness, "run_config_defaults", None) or {}).items():
            if key not in self._HARNESS_RUN_CONFIG_DEFAULT_KEYS:
                continue
            if key in explicit and explicit.get(key) is not None:
                continue
            current = getattr(state.run_config, key, None)
            if key == "balance_mode":
                coerced: Any = self._coerce_balance_mode(value)
            elif key == "metal_center_policy":
                coerced = self._coerce_literal(value, {"off", "soft", "strict"}, "soft")
            elif isinstance(current, bool):
                coerced = self._coerce_bool(value, current)
            elif isinstance(current, int):
                coerced = self._coerce_int(value, current)
            else:
                coerced = value
            setattr(state.run_config, key, coerced)
            applied[key] = coerced
            sources[key] = "run_config_defaults"

        retry_key = "retry_same_candidate_max"
        loop_module = getattr(harness, "loop_module", None)
        loop_retries = loop_module.get("max_retries_per_candidate") if isinstance(loop_module, dict) else None
        if (
            retry_key not in applied
            and explicit.get(retry_key) is None
            and loop_retries is not None
        ):
            coerced_retries = max(1, self._coerce_int(loop_retries, state.run_config.retry_same_candidate_max))
            state.run_config.retry_same_candidate_max = coerced_retries
            applied[retry_key] = coerced_retries
            sources[retry_key] = "loop_module.max_retries_per_candidate"
        if applied:
            self.store.append_event(
                state.run_id,
                "harness_run_config_defaults_applied",
                {"harness": getattr(harness, "name", None), "applied": applied, "sources": sources},
            )
        return applied

    def _run_initial_phase(self, state: RunState, harness: Optional[HarnessConfig] = None) -> None:
        """Run pre-loop analysis modules. Driven by harness config when provided."""
        if harness is not None:
            self._configure_decision_policy(state, harness)
            self._ensure_conversation_thread(state, harness)
        existing = self._existing_steps(state.run_id)
        context: Dict[str, Optional[Dict[str, Any]]] = {}

        if harness is None:
            # Backward-compatible path: run the legacy hardcoded sequence.
            self._run_initial_phase_legacy(state, existing)
            return

        # Iterate over enabled pre-loop modules from harness config.
        processed_groups: set[str] = set()
        for module in harness.enabled_pre_loop():
            # Skip already-completed steps (for resume).
            if module.step_name in existing and module.group_key not in ("conditions_pair",):
                # Load existing output into context for downstream modules.
                context[module.id] = self._latest_output_by_step_name(state.run_id, module.step_name)
                continue

            # Handle grouped modules (conditions_pair dispatches once).
            if module.group_key and module.group_key in processed_groups:
                continue

            if module.group_key == "conditions_pair":
                # ConditionsAgent returns both ph_recommendation and initial_conditions.
                group_modules = [
                    m for m in harness.enabled_pre_loop() if m.group_key == "conditions_pair"
                ]
                group_step_names = {m.step_name for m in group_modules}
                if not group_step_names.issubset(existing):
                    for gm in group_modules:
                        self._mark_step_started(state, step_name=gm.step_name, tool_name=gm.tool_name)
                    conditions_results = self.conditions_agent.run(state)
                    for conditions_result in conditions_results:
                        if conditions_result.step_name not in existing:
                            self._record_step(state, conditions_result)
                            context[conditions_result.step_name] = conditions_result.output
                # Load from DB for downstream.
                for gm in group_modules:
                    if gm.id not in context:
                        context[gm.id] = self._latest_output_by_step_name(state.run_id, gm.step_name)
                processed_groups.add("conditions_pair")
                continue

            result = self._dispatch_pre_loop_module(state, module, context, existing)
            if result is not None:
                self._handle_module_side_effects(state, module, result)

        # If reaction_type_mapping is disabled, set template guidance to disabled.
        rtm_enabled = any(
            m.id in {"reaction_type_mapping", "unified_preanalysis"} and m.enabled
            for m in harness.pre_loop_modules
        )
        if not rtm_enabled:
            state.template_guidance_state = TemplateGuidanceState(
                mode="disabled",
                disable_reason="reaction_type_mapping_disabled_in_harness",
            )
            self._emit_template_guidance_state(state)

    def _dispatch_pre_loop_module(
        self,
        state: RunState,
        module: ModuleSpec,
        context: Dict[str, Optional[Dict[str, Any]]],
        existing: set[str],
    ) -> Optional[StepResult]:
        """Dispatch a single pre-loop module to its agent."""
        if module.step_name in existing:
            context[module.id] = self._latest_output_by_step_name(state.run_id, module.step_name)
            return None

        self._mark_step_started(state, step_name=module.step_name, tool_name=module.tool_name)

        if module.id == "balance_analysis":
            result = self.balance_agent.run(state)
        elif module.id == "functional_groups":
            result = self.functional_groups_agent.run(state)
        elif module.id == "ph_recommendation" and module.group_key != "conditions_pair":
            result = StepResult(
                step_name="ph_recommendation",
                tool_name="recommend_ph",
                output=self.conditions_agent.executor.run_ph_recommendation(
                    state.run_input.starting_materials,
                    state.run_input.products,
                    state.run_input.ph,
                ),
                source="deterministic",
            )
        elif module.id == "unified_preanalysis":
            result = self._run_unified_preanalysis(state, context, existing)
        elif module.id == "missing_reagents":
            latest_initial = context.get("initial_conditions")
            result = self.missing_reagents_agent.run(state, latest_initial)
        elif module.id == "atom_mapping":
            result = self.mapping_agent.run(state)
        elif module.id == "reaction_type_mapping":
            result = self._run_reaction_type_module(state, context)
        elif module.id == "inject_canonical_byproducts":
            result = self._run_inject_canonical_byproducts(state, context)
        elif module.custom:
            result = self._run_custom_module(state, module, context)
        else:
            agent = self._agent_registry.get(module.agent_class)
            if agent and hasattr(agent, "run"):
                result = agent.run(state)
            else:
                return None

        self._record_step(state, result)
        context[module.id] = result.output
        return result

    def _run_reaction_type_module(
        self,
        state: RunState,
        context: Dict[str, Optional[Dict[str, Any]]],
    ) -> StepResult:
        """Run reaction type mapping with catalog lookup and fallback logic."""
        catalog = load_reaction_type_catalog_for_runtime()
        # Build context from whatever prior steps have run.
        full_context = self._initial_context_by_step(state)
        # Merge in anything from harness context not already in full_context.
        for key, val in context.items():
            if key not in full_context and val is not None:
                full_context[key] = val

        reaction_type_result = self._select_reaction_type_result(state, catalog, full_context)
        output = reaction_type_result.output or {}
        self._apply_reaction_type_selection(state, output, emit_event=True)
        return reaction_type_result

    @staticmethod
    def _threaded_config(harness: Optional[HarnessConfig]) -> Optional[Dict[str, Any]]:
        loop_module = (harness.loop_module or {}) if harness is not None else {}
        if str(loop_module.get("conversation_mode") or "").strip().lower() != "threaded":
            return None
        cfg = loop_module.get("thread")
        return dict(cfg) if isinstance(cfg, dict) else {}

    def _ensure_conversation_thread(self, state: RunState, harness: Optional[HarnessConfig]) -> None:
        cfg = self._threaded_config(harness)
        if cfg is None or isinstance(state.conversation_thread, ConversationThread):
            return
        thread = ConversationThread(
            max_prompt_chars=int(cfg.get("max_prompt_chars") or 120_000),
            keep_last_steps=int(cfg.get("keep_last_steps") if cfg.get("keep_last_steps") is not None else 2),
        )
        thread.set_root([])
        state.conversation_thread = thread

    def _derive_preanalysis_sections(
        self,
        state: RunState,
        answer: Dict[str, Any],
        sections: List[str],
        context: Dict[str, Optional[Dict[str, Any]]],
    ) -> Dict[str, StepResult]:
        """Replay each section through its old tool; no model is called here."""
        from mechanistic_agent.llm import preset_tool_answers
        from mechanistic_agent.unified_preanalysis import section_presets

        executor = self.conditions_agent.executor
        run_input = state.run_input
        derived: Dict[str, StepResult] = {}

        def _step(step_name: str, tool_name: str, output: Dict[str, Any], validation: Any = None) -> StepResult:
            output = dict(output or {})
            output.pop("_llm_usage", None)
            output["derived_from"] = "unified_preanalysis"
            return StepResult(
                step_name=step_name,
                tool_name=tool_name,
                output=output,
                source="deterministic",
                validation=validation,
            )

        with preset_tool_answers(section_presets(answer, sections)):
            conditions = executor.run_conditions(
                run_input.starting_materials,
                run_input.products,
                run_input.ph,
                functional_groups_enabled=state.run_config.functional_groups_enabled,
            )
            derived["conditions"] = _step("initial_conditions", "assess_initial_conditions", conditions)
            if "missing_reagents" in sections:
                reagents = self.missing_reagents_agent.run(state, conditions)
                derived["missing_reagents"] = _step("missing_reagents", "predict_missing_reagents", reagents.output)
            if "atom_mapping" in sections:
                mapping = self.mapping_agent.run(state)
                derived["atom_mapping"] = _step(
                    "atom_mapping", "attempt_atom_mapping", mapping.output, mapping.validation
                )
            reaction_type = executor.run_reaction_type_mapping(
                starting=run_input.starting_materials,
                products=run_input.products,
                balance_analysis=context.get("balance_analysis"),
                functional_groups=context.get("functional_groups"),
                ph_recommendation=context.get("ph_recommendation"),
                initial_conditions=conditions,
                missing_reagents=derived["missing_reagents"].output if "missing_reagents" in derived else None,
                atom_mapping=derived["atom_mapping"].output if "atom_mapping" in derived else None,
            )
            derived["reaction_type"] = _step("reaction_type_mapping", "select_reaction_type", reaction_type)
        return derived

    def _run_unified_preanalysis(
        self,
        state: RunState,
        context: Dict[str, Optional[Dict[str, Any]]],
        existing: set[str],
    ) -> StepResult:
        """One LLM call for conditions, reagents, mapping and reaction type (threaded_unified)."""
        from mechanistic_agent import unified_preanalysis as up
        from mechanistic_agent.model_registry import update_usage_totals

        from .preanalysis_checks import check_sections, failed_sections, has_hard_failure

        run_input = state.run_input
        hidden = not run_input.products
        sections = up.sections_for(hidden)
        for key in ("balance_analysis", "functional_groups", "ph_recommendation"):
            if context.get(key) is None:
                context[key] = self._latest_output_by_step_name(state.run_id, key)
        # Ask about a metal's role only when it cannot be inferred: a catalyst written over the
        # arrow or a Pd/Pt/Ni/... species is not asked about (core/catalysis.py).
        from .catalysis import unclear_metal_species

        try:
            unclear_metals = unclear_metal_species(run_input.starting_materials, run_input.catalysts)
        except Exception:  # noqa: BLE001 - never block pre-analysis on a role heuristic
            unclear_metals = []
        user_prompt = up.build_user_prompt(
            starting_materials=list(run_input.starting_materials),
            products=list(run_input.products),
            products_hidden=hidden,
            context=context,
            user_ph=run_input.ph,
            temperature=run_input.temperature_celsius,
            unclear_metals=unclear_metals,
        )
        system = {"role": "system", "content": up.build_system_prompt()}
        first_user = {"role": "user", "content": user_prompt}

        usage_total: Dict[str, int] = {}
        call = up.call_model([system, first_user], products_hidden=hidden, ask_metal_roles=bool(unclear_metals))
        if isinstance(call.get("usage"), dict):
            update_usage_totals(usage_total, call["usage"])
        answer: Dict[str, Any] = dict(call.get("answer") or {})
        derived = self._derive_preanalysis_sections(state, answer, sections, context)
        checks = check_sections({k: v.output for k, v in derived.items()}, sections, answer)
        failures = failed_sections(checks)
        if call.get("answer") is None:
            failures = {"response": [str(call.get("error") or "no tool call")]}
        first_checks = checks
        repaired = False
        if failures:
            if call.get("answer") is None:
                repair_messages = [system, first_user]
            else:
                repair_messages = [
                    system,
                    first_user,
                    {"role": "assistant", "content": up.assistant_turn_text(answer)},
                    {"role": "user", "content": up.repair_prompt(failures)},
                ]
            repair = up.call_model(repair_messages, products_hidden=hidden, ask_metal_roles=bool(unclear_metals))
            if isinstance(repair.get("usage"), dict):
                update_usage_totals(usage_total, repair["usage"])
            repaired_answer = repair.get("answer")
            if isinstance(repaired_answer, dict):
                repaired = True
                if call.get("answer") is None:
                    answer = dict(repaired_answer)
                else:
                    for section in failures:
                        if section in repaired_answer:
                            answer[section] = repaired_answer[section]
                derived = self._derive_preanalysis_sections(state, answer, sections, context)
                checks = check_sections({k: v.output for k, v in derived.items()}, sections, answer)
                failures = failed_sections(checks)
        all_passed = not failures and bool(answer)
        if unclear_metals:
            self._apply_metal_roles(state, unclear_metals, answer.get("metal_roles"))

        for section in sections:
            result = derived.get(section)
            if result is None or result.step_name in existing:
                continue
            self._record_step(state, result)
            context[result.step_name] = result.output
        rt_output = derived["reaction_type"].output if "reaction_type" in derived else {}
        self._apply_reaction_type_selection(state, rt_output or {}, emit_event=True)

        thread = state.conversation_thread
        if isinstance(thread, ConversationThread):
            if all_passed:
                thread.set_root([first_user, {"role": "assistant", "content": up.assistant_turn_text(answer)}])
            else:
                thread.set_root([])
                self.store.append_event(
                    state.run_id,
                    "thread_root_reset",
                    {"reason": "preanalysis_checks_failed", "failed_sections": sorted(failures)},
                    step_name=up.STEP_NAME,
                )

        self.store.append_event(
            state.run_id,
            "unified_preanalysis_checks",
            {
                "sections": sections,
                "first_checks": first_checks,
                "final_checks": checks,
                "repaired": repaired,
                "passed": all_passed,
            },
            step_name=up.STEP_NAME,
        )
        output: Dict[str, Any] = {
            "status": "success" if all_passed else ("failed" if not answer else "partial"),
            "answer": answer,
            "sections": sections,
            "checks": checks,
            "repaired": repaired,
            "thread_root": bool(all_passed and isinstance(thread, ConversationThread)),
            "model_used": call.get("model_used"),
            "prompt_chars": len(system["content"]) + len(user_prompt),
        }
        if call.get("error") and not answer:
            output["error"] = call["error"]
        model = state.run_config.step_models.get("initial_conditions", state.run_config.model)
        usage, cost = _extract_step_cost({"_llm_usage": usage_total} if usage_total else {}, model)
        result = StepResult(
            step_name=up.STEP_NAME,
            tool_name=up.CALL_NAME,
            output=output,
            source="llm",
            token_usage=usage,
            cost=cost,
        )

        if has_hard_failure(checks) and "missing_reagents" in derived:
            self._record_step(state, result)
            existing.add(up.STEP_NAME)
            self._handle_module_side_effects(
                state,
                ModuleSpec(id="missing_reagents", label="Predict Missing Reagents", kind="llm", phase="pre_loop"),
                derived["missing_reagents"],
            )
        return result

    def _apply_metal_roles(self, state: RunState, unclear: List[str], roles: Any) -> List[str]:
        """Adopt the pre-analysis answer for metal species whose role was unclear.

        A species answered ``catalyst`` or ``precatalyst`` becomes a declared catalyst: it is
        added to ``run_input.catalysts`` and stored in the run config as
        ``resolved_catalysts`` (so a resume keeps it), the audit checks its regeneration, and
        an unset step cap rises to ``CATALYTIC_MAX_STEPS``. Emits ``metal_roles_resolved``.
        """
        from .catalysis import species_key

        by_key = {species_key(s): s for s in unclear}
        answered: List[Dict[str, Any]] = []
        resolved: List[str] = []
        for item in roles if isinstance(roles, list) else []:
            if not isinstance(item, dict):
                continue
            key = species_key(str(item.get("smiles") or ""))
            role = str(item.get("role") or "").strip().lower()
            if key not in by_key or not role:
                continue
            answered.append({"smiles": by_key[key], "role": role, "justification": item.get("justification")})
            if role in {"catalyst", "precatalyst"} and by_key[key] not in resolved:
                resolved.append(by_key[key])
        if resolved:
            for smiles in resolved:
                if smiles not in state.run_input.catalysts:
                    state.run_input.catalysts.append(smiles)
            try:
                row = self.store.get_run_row(state.run_id) or {}
                config = dict(row.get("config") or {})
                config["resolved_catalysts"] = sorted(set(config.get("resolved_catalysts") or []) | set(resolved))
                self.store.update_run_config(state.run_id, config)
            except Exception:  # noqa: BLE001 - the in-memory state still carries the role
                pass
            if state.run_config.max_steps_source == "default":
                state.run_config.max_steps = CATALYTIC_MAX_STEPS
                state.run_config.max_steps_source = "catalytic"
        self.store.append_event(
            state.run_id,
            "metal_roles_resolved",
            {
                "asked": list(unclear),
                "answered": answered,
                "unanswered": [s for k, s in by_key.items() if s not in {a["smiles"] for a in answered}],
                "resolved_catalysts": resolved,
                "max_steps": state.run_config.max_steps,
                "max_steps_source": state.run_config.max_steps_source,
            },
            step_name="unified_preanalysis",
        )
        return resolved

    def _select_reaction_type_result(
        self,
        state: RunState,
        catalog: Dict[str, Any],
        context: Dict[str, Any],
    ) -> StepResult:
        """Reaction-type selection shared by the harness and legacy pre-loop paths.

        When the run has an ``example_id`` and the example bypass is enabled
        (default, today's behaviour), the curated label is used without a model
        call, and a ``no_match`` from the model is replaced by the example
        heuristic. Comparison runs disable the bypass (PRD §7.3) via the run
        config key ``example_reaction_type_bypass``, the env var
        ``MECHANISTIC_EXAMPLE_REACTION_TYPE_BYPASS`` or the harness
        ``decision_policy.example_reaction_type_bypass``.
        """
        example_id = state.run_input.example_id
        bypass_enabled, bypass_source = self._example_reaction_type_bypass(state)
        use_example = bool(example_id) and bypass_enabled

        mapped_output: Optional[Dict[str, Any]] = None
        if use_example:
            mapping = example_mapping_for_reaction_id(catalog, example_id)
            if isinstance(mapping, dict):
                mapped_output = self._build_example_mapping_output(
                    mapping=mapping,
                    catalog=catalog,
                    reason="Deterministic mapping from reaction_type_templates example_mappings.",
                    example_id=example_id,
                )

        if mapped_output is not None:
            reaction_type_result = StepResult(
                step_name="reaction_type_mapping",
                tool_name="select_reaction_type",
                output=mapped_output,
                source="deterministic",
            )
        else:
            reaction_type_result = self.reaction_type_agent.run(
                state,
                balance_analysis=context.get("balance_analysis"),
                functional_groups=context.get("functional_groups"),
                ph_recommendation=context.get("ph_recommendation"),
                initial_conditions=context.get("initial_conditions"),
                missing_reagents=context.get("missing_reagents"),
                atom_mapping=context.get("atom_mapping"),
            )
            output = reaction_type_result.output or {}
            selected_label = str(output.get("selected_label_exact") or "").strip().lower()
            if use_example and selected_label == "no_match":
                fallback_mapping = suggest_reaction_type_for_example(
                    catalog,
                    starting_materials=list(state.run_input.starting_materials),
                    products=list(state.run_input.products),
                )
                if isinstance(fallback_mapping, dict):
                    mapped_output = self._build_example_mapping_output(
                        mapping=fallback_mapping,
                        catalog=catalog,
                        reason="Example fallback heuristic applied after no_match selection.",
                        example_id=example_id,
                    )
                    if isinstance(mapped_output, dict):
                        # Keep the model's decision trace; the call still happened.
                        for key in ("decision_trace", "decision_engine", "jev_fallback"):
                            if key in output:
                                mapped_output[key] = output[key]
                        reaction_type_result.output = mapped_output

        if example_id:
            reaction_type_result.output = dict(reaction_type_result.output or {})
            reaction_type_result.output["example_reaction_type_bypass"] = {
                "enabled": bypass_enabled,
                "source": bypass_source,
            }
        return reaction_type_result

    def _run_inject_canonical_byproducts(
        self,
        state: RunState,
        context: Dict[str, Optional[Dict[str, Any]]],
    ) -> StepResult:
        """Inject canonical byproducts from the selected reaction template.

        Reads the canonical_byproducts list from the template that reaction_type_mapping
        selected, and returns them as a missing_reagents-compatible StepResult.  The
        step_name is intentionally set to 'missing_reagents' so that downstream consumers
        (mechanism proposer prompt context, atom-balance validators) find the data via the
        standard 'missing_reagents' step output lookup.
        """
        rtm_output = context.get("reaction_type_mapping") or {}
        type_id = str(rtm_output.get("selected_type_id") or "").strip()

        byproducts: List[str] = []
        source_note = "no_template_selected"
        if type_id:
            try:
                catalog = load_reaction_type_catalog_for_runtime()
                template = (catalog.get("by_id") or {}).get(type_id)
                if isinstance(template, dict):
                    raw = template.get("canonical_byproducts")
                    if isinstance(raw, list):
                        byproducts = [str(s) for s in raw if isinstance(s, str) and str(s).strip()]
                    source_note = f"template:{type_id}"
            except Exception:
                source_note = "catalog_load_error"

        output = {
            "missing_reactants": [],
            "missing_products": byproducts,
            "status": "ok",
            "source": "inject_canonical_byproducts",
            "notes": source_note,
        }
        return StepResult(
            step_name="missing_reagents",
            tool_name="inject_canonical_byproducts",
            output=output,
            source="deterministic",
        )

    def _run_custom_module(
        self,
        state: RunState,
        module: ModuleSpec,
        context: Dict[str, Optional[Dict[str, Any]]],
    ) -> StepResult:
        """Execute a custom user-defined module (LLM or deterministic)."""
        input_data: Dict[str, Any] = {}
        for dep_id in module.inputs:
            if dep_id in context and context[dep_id] is not None:
                input_data[dep_id] = context[dep_id]

        if module.kind == "deterministic" and module.code_text:
            namespace: Dict[str, Any] = {"inputs": input_data, "output": {}}
            exec(module.code_text, {"__builtins__": __builtins__}, namespace)  # noqa: S102
            return StepResult(
                step_name=module.step_name or module.id,
                tool_name=module.id,
                output=namespace.get("output") or {},
                source="deterministic",
            )

        # Custom LLM modules are a future extension; placeholder.
        return StepResult(
            step_name=module.step_name or module.id,
            tool_name=module.id,
            output={"status": "custom_module_placeholder", "inputs": list(input_data.keys())},
            source="llm" if module.kind == "llm" else "deterministic",
        )

    def _handle_module_side_effects(
        self,
        state: RunState,
        module: ModuleSpec,
        result: StepResult,
    ) -> None:
        """Handle module-specific post-dispatch side effects."""
        if module.id == "missing_reagents":
            missing_output = result.output or {}
            if bool(missing_output.get("should_abort_mechanism")):
                pause_payload = {
                    "reason": "missing_reagents_unbalanced_abort",
                    "attempt": 0,
                    "has_alternative": False,
                    "details": {"message": missing_output.get("message")},
                }
                pause_id = self.store.create_run_pause(
                    run_id=state.run_id,
                    reason="missing_reagents_unbalanced_abort",
                    details=pause_payload,
                )
                state.paused = True
                self.store.set_run_status(state.run_id, "paused")
                self.store.append_event(
                    state.run_id,
                    "run_paused",
                    {**pause_payload, "pause_id": pause_id},
                    step_name="missing_reagents",
                )
                raise _RunPaused()
            if str(missing_output.get("status") or "").lower() == "failed":
                self.store.append_event(
                    state.run_id,
                    "missing_reagents_warning",
                    {
                        "attempt": 0,
                        "status": missing_output.get("status"),
                        "error": missing_output.get("error"),
                        "message": missing_output.get("message"),
                        "abort_severity": missing_output.get("abort_severity"),
                        "balance_issues": missing_output.get("balance_issues") or {},
                    },
                    step_name="missing_reagents",
                )

    def _latest_output_by_step_name(
        self, run_id: str, step_name: str
    ) -> Optional[Dict[str, Any]]:
        """Retrieve the latest output for a given step_name from the store."""
        for item in self.store.list_step_outputs(run_id):
            if item.get("step_name") == step_name:
                return item.get("output")
        return None

    def _run_initial_phase_legacy(self, state: RunState, existing: set[str]) -> None:
        """Legacy hardcoded initial phase for backward compatibility."""
        if "balance_analysis" not in existing:
            self._mark_step_started(state, step_name="balance_analysis", tool_name="analyse_balance")
            result = self.balance_agent.run(state)
            self._record_step(state, result)

        if state.run_config.functional_groups_enabled and "functional_groups" not in existing:
            self._mark_step_started(
                state,
                step_name="functional_groups",
                tool_name="fingerprint_functional_groups",
            )
            fg_result = self.functional_groups_agent.run(state)
            self._record_step(state, fg_result)

        if "ph_recommendation" not in existing or "initial_conditions" not in existing:
            self._mark_step_started(state, step_name="ph_recommendation", tool_name="recommend_ph")
            self._mark_step_started(state, step_name="initial_conditions", tool_name="assess_initial_conditions")
            conditions_results = self.conditions_agent.run(state)
            for conditions_result in conditions_results:
                if conditions_result.step_name in existing:
                    continue
                self._record_step(state, conditions_result)

        latest_initial = None
        existing_outputs = self.store.list_step_outputs(state.run_id)
        for item in existing_outputs:
            if item.get("step_name") == "initial_conditions":
                latest_initial = item.get("output")

        optional_tools = set(state.run_config.optional_llm_tools)
        if state.run_config.hide_products:
            # Both tools balance reactants against the target products, which are withheld.
            optional_tools -= {"predict_missing_reagents", "attempt_atom_mapping"}
        if "predict_missing_reagents" in optional_tools and "missing_reagents" not in existing:
            self._mark_step_started(
                state,
                step_name="missing_reagents",
                tool_name="predict_missing_reagents",
            )
            missing_result = self.missing_reagents_agent.run(state, latest_initial)
            self._record_step(state, missing_result)
            missing_output = missing_result.output or {}
            if bool(missing_output.get("should_abort_mechanism")):
                pause_payload = {
                    "reason": "missing_reagents_unbalanced_abort",
                    "attempt": 0,
                    "has_alternative": False,
                    "details": {"message": missing_output.get("message")},
                }
                pause_id = self.store.create_run_pause(
                    run_id=state.run_id,
                    reason="missing_reagents_unbalanced_abort",
                    details=pause_payload,
                )
                state.paused = True
                self.store.set_run_status(state.run_id, "paused")
                self.store.append_event(
                    state.run_id,
                    "run_paused",
                    {**pause_payload, "pause_id": pause_id},
                    step_name="missing_reagents",
                )
                raise _RunPaused()
            if str(missing_output.get("status") or "").lower() == "failed":
                self.store.append_event(
                    state.run_id,
                    "missing_reagents_warning",
                    {
                        "attempt": 0,
                        "status": missing_output.get("status"),
                        "error": missing_output.get("error"),
                        "message": missing_output.get("message"),
                        "abort_severity": missing_output.get("abort_severity"),
                        "balance_issues": missing_output.get("balance_issues") or {},
                    },
                    step_name="missing_reagents",
                )

        if "attempt_atom_mapping" in optional_tools and "atom_mapping" not in existing:
            self._mark_step_started(
                state,
                step_name="atom_mapping",
                tool_name="attempt_atom_mapping",
            )
            mapping_result = self.mapping_agent.run(state)
            self._record_step(state, mapping_result)

        existing = self._existing_steps(state.run_id)
        if (
            state.run_config.reaction_template_policy != "off"
            and "reaction_type_mapping" not in existing
        ):
            catalog = load_reaction_type_catalog_for_runtime()
            context = self._initial_context_by_step(state)
            self._mark_step_started(
                state,
                step_name="reaction_type_mapping",
                tool_name="select_reaction_type",
            )
            reaction_type_result = self._select_reaction_type_result(state, catalog, context)
            self._record_step(state, reaction_type_result)
            output = reaction_type_result.output or {}
            self._apply_reaction_type_selection(state, output, emit_event=True)
        elif state.run_config.reaction_template_policy == "off":
            state.template_guidance_state = TemplateGuidanceState(
                mode="disabled",
                disable_reason="reaction_template_policy_off",
            )
            self._emit_template_guidance_state(state)

    @staticmethod
    def _retry_feedback_for_validation(validation_payload: Dict[str, Any]) -> Dict[str, Any]:
        return retry_feedback_for_validation(validation_payload)

    @staticmethod
    def _validation_signature(validation_payload: Dict[str, Any]) -> str:
        return validation_signature(validation_payload)

    def _attempt_candidate_rescue(
        self,
        state: RunState,
        *,
        mechanism_result: StepResult,
        failed_checks: List[str],
        candidate_rank: Any,
    ) -> Optional[StepResult]:
        if not state.run_config.candidate_rescue_enabled:
            return None
        if not any(name in {"atom_balance", "dbe_metadata"} for name in failed_checks):
            return None
        output = mechanism_result.output or {}
        current_state = [str(x) for x in output.get("current_state") or []]
        resulting_state = [str(x) for x in output.get("resulting_state") or []]
        if not current_state or not resulting_state:
            return None

        cache_key = self._rescue_cache_key(
            current_state=current_state,
            resulting_state=resulting_state,
            failed_checks=failed_checks,
        )
        run_cache = getattr(self, "_rescue_cache", None)
        if run_cache is None:
            run_cache = {}
            self._rescue_cache = run_cache
        cached = run_cache.get(state.run_id, {}).get(cache_key)
        if cached is not None:
            self.store.append_event(
                state.run_id,
                "candidate_rescue_cache_hit",
                {
                    "attempt": state.step_index + 1,
                    "candidate_rank": candidate_rank,
                    "failed_checks": failed_checks,
                    "cache_key": cache_key,
                },
                step_name="candidate_rescue",
            )
            return cached

        self.store.append_event(
            state.run_id,
            "candidate_rescue_started",
            {
                "attempt": state.step_index + 1,
                "candidate_rank": candidate_rank,
                "failed_checks": failed_checks,
            },
            step_name="candidate_rescue",
        )
        self._mark_step_started(
            state,
            step_name="candidate_rescue",
            tool_name="predict_missing_reagents_for_candidate",
            attempt=state.step_index + 1,
        )
        rescue_result = self.missing_reagents_agent.rescue_candidate(
            state,
            current_state=current_state,
            resulting_state=resulting_state,
            failed_checks=failed_checks,
            validation_details=mechanism_result.validation.as_dict() if mechanism_result.validation else {},
        )
        # The rescue often settles deterministically (e.g. ``no_additions``) without a
        # chat-model request; such a step must not carry the run's configured model.
        rescue_ctx = current_call_context()
        if (
            rescue_ctx is not None
            and rescue_ctx.step_name == "candidate_rescue"
            and rescue_ctx.run_id == state.run_id
            and not rescue_ctx.calls
            and not (rescue_result.output or {}).get("model_used")
        ):
            rescue_result.source = "deterministic"
        self._record_step(state, rescue_result)
        rescue_output = rescue_result.output or {}
        if str(rescue_output.get("error") or "") == "candidate_rescue_invalid_species":
            self.store.append_event(
                state.run_id,
                "invalid_species_in_rescue_input",
                {
                    "attempt": state.step_index + 1,
                    "candidate_rank": candidate_rank,
                    "invalid_species": list(rescue_output.get("invalid_species") or []),
                    "current_state_size": len(current_state),
                    "resulting_state_size": len(resulting_state),
                    "balance_diagnostics": rescue_output.get("balance_diagnostics") or {},
                },
                step_name="candidate_rescue",
            )
            self.store.append_event(
                state.run_id,
                "rescue_skipped_due_to_invalid_species",
                {
                    "attempt": state.step_index + 1,
                    "candidate_rank": candidate_rank,
                    "invalid_species": list(rescue_output.get("invalid_species") or []),
                },
                step_name="candidate_rescue",
            )
        self.store.append_event(
            state.run_id,
            "candidate_rescue_completed",
            {
                "attempt": state.step_index + 1,
                "candidate_rank": candidate_rank,
                "status": (rescue_result.output or {}).get("status"),
                "add_reactants": (rescue_result.output or {}).get("add_reactants", []),
                "add_products": (rescue_result.output or {}).get("add_products", []),
            },
            step_name="candidate_rescue",
        )
        run_cache.setdefault(state.run_id, {})[cache_key] = rescue_result
        return rescue_result

    @staticmethod
    def _rescue_cache_key(
        *,
        current_state: List[str],
        resulting_state: List[str],
        failed_checks: List[str],
    ) -> str:
        """Stable signature of a rescue request: same species delta + same failed checks."""
        payload = {
            "current": sorted(str(x) for x in current_state),
            "resulting": sorted(str(x) for x in resulting_state),
            "failed_checks": sorted(str(x) for x in failed_checks or []),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def _record_validation_checks(
        self,
        state: RunState,
        *,
        mechanism_result: Optional[StepResult] = None,
        validation_result: Optional[StepValidationResult] = None,
        attempt: Optional[int] = None,
        retry_index: Optional[int] = None,
    ) -> None:
        validation = validation_result
        recorded_attempt = attempt
        recorded_retry = retry_index

        if mechanism_result is not None:
            validation = mechanism_result.validation
            recorded_attempt = mechanism_result.attempt
            recorded_retry = mechanism_result.retry_index

        if not validation:
            return

        mapping = {
            "dbe_metadata": "bond_electron_validation",
            "atom_balance": "atom_balance_validation",
            "state_progress": "state_progress_validation",
        }
        for check in validation.checks:
            step_name = mapping.get(check.name)
            if not step_name:
                continue
            self._update_chemistry_backend_telemetry(state, check)
            self._mark_step_started(
                state,
                step_name=step_name,
                tool_name=step_name,
                attempt=recorded_attempt,
                retry_index=recorded_retry,
            )
            result = StepResult(
                step_name=step_name,
                tool_name=step_name,
                output={"check": check.name, "passed": check.passed, "details": check.details},
                attempt=recorded_attempt,
                retry_index=recorded_retry,
                source="deterministic",
                validation=StepValidationResult(checks=[StepValidationCheck(name=check.name, passed=check.passed, details=check.details)]),
            )
            self._record_step(state, result)

    def _update_chemistry_backend_telemetry(self, state: RunState, check: StepValidationCheck) -> None:
        details = check.details if isinstance(check.details, dict) else {}
        backend_meta = details.get("chemistry_backend")
        if not isinstance(backend_meta, dict):
            return

        telemetry = state.adaptive_runtime_state.setdefault(
            "chemistry_backend_telemetry",
            {
                "calls": 0,
                "backend_used_counts": {},
                "backend_requested_counts": {},
                "fallback_count": 0,
                "fallback_reasons": {},
                "rdkit_cli_error_counts": {},
                "first_rdkit_cli_error": None,
            },
        )
        telemetry["calls"] = int(telemetry.get("calls") or 0) + 1

        backend_used = str(backend_meta.get("backend_used") or "python")
        used_counts = telemetry.setdefault("backend_used_counts", {})
        used_counts[backend_used] = int(used_counts.get(backend_used) or 0) + 1

        backend_requested = str(backend_meta.get("backend_requested") or "auto")
        requested_counts = telemetry.setdefault("backend_requested_counts", {})
        requested_counts[backend_requested] = int(requested_counts.get(backend_requested) or 0) + 1

        fallback_used = bool(backend_meta.get("fallback_used"))
        if fallback_used:
            telemetry["fallback_count"] = int(telemetry.get("fallback_count") or 0) + 1
            fallback_reason = str(backend_meta.get("fallback_reason") or "unknown")
            fallback_reasons = telemetry.setdefault("fallback_reasons", {})
            fallback_reasons[fallback_reason] = int(fallback_reasons.get(fallback_reason) or 0) + 1

        rdkit_cli_error_code = str(backend_meta.get("rdkit_cli_error_code") or "").strip()
        rdkit_cli_error = str(backend_meta.get("rdkit_cli_error") or "").strip()
        error_key = rdkit_cli_error_code or (rdkit_cli_error[:120] if rdkit_cli_error else "")
        if error_key:
            error_counts = telemetry.setdefault("rdkit_cli_error_counts", {})
            error_counts[error_key] = int(error_counts.get(error_key) or 0) + 1
            if telemetry.get("first_rdkit_cli_error") is None:
                telemetry["first_rdkit_cli_error"] = {
                    "code": rdkit_cli_error_code or None,
                    "message": rdkit_cli_error or None,
                    "check": check.name,
                }
            self.store.append_event(
                state.run_id,
                "chemistry_backend_error",
                {
                    "check": check.name,
                    "backend_requested": backend_requested,
                    "backend_used": backend_used,
                    "fallback_used": fallback_used,
                    "fallback_reason": backend_meta.get("fallback_reason"),
                    "rdkit_cli_error_code": rdkit_cli_error_code or None,
                    "rdkit_cli_error": rdkit_cli_error or None,
                },
                step_name=check.name,
            )
        if bool(details.get("warning_only")):
            warnings = details.get("warnings")
            warning_text = ""
            if isinstance(warnings, list):
                warning_text = next(
                    (str(item).strip() for item in warnings if isinstance(item, str) and item.strip()),
                    "",
                )
            elif isinstance(warnings, str):
                warning_text = warnings.strip()
            self.store.append_event(
                state.run_id,
                "chemistry_backend_soft_warning",
                {
                    "check": check.name,
                    "backend_requested": backend_requested,
                    "backend_used": backend_used,
                    "fallback_used": fallback_used,
                    "fallback_reason": backend_meta.get("fallback_reason"),
                    "rdkit_cli_error_code": rdkit_cli_error_code or None,
                    "rdkit_cli_error": rdkit_cli_error or None,
                    "warning": warning_text or None,
                    "soft_pass_reason": details.get("soft_pass_reason"),
                    "retry_recommended": bool(details.get("retry_recommended")),
                    "known_soft_pass": bool(details.get("known_soft_pass")),
                },
                step_name=check.name,
            )

        if fallback_used:
            self.store.append_event(
                state.run_id,
                "chemistry_backend_fallback",
                {
                    "check": check.name,
                    "backend_requested": backend_requested,
                    "backend_used": backend_used,
                    "fallback_reason": backend_meta.get("fallback_reason"),
                    "rdkit_cli_error_code": rdkit_cli_error_code or None,
                },
                step_name=check.name,
            )

    def _emit_chemistry_backend_summary_event(self, state: RunState) -> None:
        telemetry = state.adaptive_runtime_state.get("chemistry_backend_telemetry")
        if not isinstance(telemetry, dict):
            return
        if telemetry.get("_emitted"):
            return
        payload = {
            "calls": int(telemetry.get("calls") or 0),
            "backend_used_counts": dict(telemetry.get("backend_used_counts") or {}),
            "backend_requested_counts": dict(telemetry.get("backend_requested_counts") or {}),
            "fallback_count": int(telemetry.get("fallback_count") or 0),
            "fallback_reasons": dict(telemetry.get("fallback_reasons") or {}),
            "rdkit_cli_error_counts": dict(telemetry.get("rdkit_cli_error_counts") or {}),
            "first_rdkit_cli_error": telemetry.get("first_rdkit_cli_error"),
        }
        self.store.append_event(
            state.run_id,
            "chemistry_backend_summary",
            payload,
            step_name="mechanism_synthesis",
        )
        telemetry["_emitted"] = True

    def _record_arrow_push_annotation(
        self,
        state: RunState,
        *,
        mechanism_output: Dict[str, Any],
        attempt: int,
        retry_index: int,
        candidate_rank: Optional[int],
        source: str,
    ) -> None:
        if not state.run_config.arrow_push_annotation_enabled:
            return
        if not isinstance(mechanism_output, dict):
            return

        current_state = [str(item) for item in mechanism_output.get("current_state") or []]
        resulting_state = [str(item) for item in mechanism_output.get("resulting_state") or []]
        if not current_state or not resulting_state:
            return

        try:
            prediction = predict_arrow_push_annotation(
                current_state=current_state,
                resulting_state=resulting_state,
                reaction_smirks=str(mechanism_output.get("reaction_smirks") or ""),
                raw_reaction_smirks=str(mechanism_output.get("raw_reaction_smirks") or ""),
                electron_pushes=mechanism_output.get("electron_pushes"),
                step_index=int(mechanism_output.get("step_index") or attempt),
                candidate_rank=candidate_rank,
            )
            self.store.record_arrow_push_annotation(
                run_id=state.run_id,
                step_index=int(prediction.get("step_index") or attempt),
                attempt=attempt,
                retry_index=retry_index,
                candidate_rank=candidate_rank,
                source=source,
                prediction=prediction,
            )
        except Exception:
            # Annotation is best-effort and must not affect mechanism execution.
            return

    # ── Proceed-on-failure helpers ────────────────────────────────────────

    @staticmethod
    def _is_arrow_push_only_failure(
        failed_checks: List[str],
        last_validation: Dict[str, Any],
        incomplete_reasons: List[str],
    ) -> bool:
        """Return True when the only failures are arrow-push / DBE related.

        Arrow-push failures come from ``bond_electron_validation`` (dbe_metadata check)
        or from the incomplete-candidate path where ``reaction_smirks`` or
        ``electron_pushes`` are missing/invalid.
        """
        arrow_incomplete_reasons = {
            "missing_reaction_smirks",
            "missing_electron_pushes",
            "reaction_smirks_invalid_mech_block",
            "reaction_smirks_missing_mech_block",
            "invalid_electron_pushes",
        }
        if any(r in arrow_incomplete_reasons for r in (incomplete_reasons or [])):
            # Even if there are non-arrow reasons, arrow-push-only means we only
            # have arrow-push reasons.
            non_arrow_reasons = [r for r in (incomplete_reasons or []) if r not in arrow_incomplete_reasons]
            if not non_arrow_reasons:
                return True

        if failed_checks:
            non_arrow_checks = [c for c in failed_checks if c not in {"dbe_metadata", "bond_electron_validation"}]
            if not non_arrow_checks:
                # Only DBE/bond_electron checks failed.
                return True
        return False

    def _best_soft_candidate(
        self,
        candidates: List[Dict[str, Any]],
        candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]],
        proposal_output: Dict[str, Any],
        soft_reason: str = "proceed_on_validation_failure",
    ) -> Optional[BranchCandidate]:
        """Pick the best available candidate for a soft-advance step.

        Priority: candidate that has a valid intermediate_smiles with passing
        atom_balance/state_progress, regardless of bond_electron / reaction_smirks.
        Falls back to the rank-1 candidate from the proposal.
        """
        best_smiles: Optional[str] = None
        best_resulting: Optional[List[str]] = None
        best_output: Optional[Dict[str, Any]] = None

        for candidate_data, attempt_result in candidate_attempts:
            smiles = str(candidate_data.get("intermediate_smiles") or "").strip()
            if not smiles:
                continue
            last_validation = attempt_result.get("last_validation") or {}
            if not last_validation:
                continue
            checks = last_validation.get("checks") or []
            # Accept if atom_balance and state_progress pass (even if dbe fails).
            atom_ok = any(
                c.get("name") == "atom_balance" and c.get("passed")
                for c in checks
                if isinstance(c, dict)
            )
            state_ok = any(
                c.get("name") == "state_progress" and c.get("passed")
                for c in checks
                if isinstance(c, dict)
            )
            if atom_ok and state_ok and best_smiles is None:
                # Find the corresponding mechanism_output for this candidate.
                step_outputs = attempt_result.get("mechanism_output") or {}
                if not isinstance(step_outputs, dict):
                    step_outputs = {}
                resulting = step_outputs.get("resulting_state") or []
                if resulting:
                    best_smiles = smiles
                    best_resulting = list(resulting)
                    best_output = dict(step_outputs)

        # Fallback: use rank-1 candidate from proposal output as soft step.
        if best_smiles is None:
            for candidate_data, _ in candidate_attempts:
                smiles = str(candidate_data.get("intermediate_smiles") or "").strip()
                if smiles:
                    best_smiles = smiles
                    best_resulting = list(candidate_data.get("resulting_state") or [])
                    break

        if not best_smiles:
            return None

        if best_output is None:
            best_output = {}

        return BranchCandidate(
            rank=99,
            intermediate_smiles=best_smiles,
            intermediate_output={},
            mechanism_output={
                **(best_output or {}),
                "soft_advance": True,
                "soft_advance_reason": soft_reason,
                "contains_target_product": bool((best_output or {}).get("contains_target_product")),
            },
            resulting_state=best_resulting or [],
            validation_summary={
                "passed": False,
                "soft_advance": True,
                "checks": [],
            },
        )

    def _balance_reagent_pool(self, state: RunState) -> Dict[str, str]:
        """Species a step may carry as whole excess equivalents (SMILES -> source):
        the starting materials plus the acids/bases assess_initial_conditions listed."""
        pool: Dict[str, str] = {}
        for smiles in state.run_input.starting_materials or []:
            if str(smiles or "").strip():
                pool.setdefault(str(smiles).strip(), "starting_material")
        try:
            conditions = self._latest_output_by_step(state.run_id, "initial_conditions") or {}
        except Exception:  # the pool only widens reconciliation; never fail a validation over it
            conditions = {}
        for key, default_role in (("acid_candidates", "acid"), ("base_candidates", "base")):
            for item in conditions.get(key) or []:
                if not isinstance(item, dict) or not str(item.get("smiles") or "").strip():
                    continue
                role = str(item.get("role") or default_role).strip() or default_role
                pool.setdefault(str(item["smiles"]).strip(), f"initial_conditions:{role}")
        return pool

    def _proton_shuttles(self, state: RunState, current_state: Optional[List[str]] = None) -> Dict[str, str]:
        """Proton shuttles available in the reaction (skeleton key -> SMILES): the
        current state, the starting materials and the acid/base pool, plus their
        conjugates (same skeleton)."""
        try:
            pool = list(self._balance_reagent_pool(state))
        except Exception:  # never fail a step over the preference
            pool = []
        state_species = state.current_state if current_state is None else current_state
        return available_shuttles(state_species, state.run_input.starting_materials or [], pool)

    def _proton_transfer_info(
        self,
        state: RunState,
        current_state: List[str],
        resulting_state: List[str],
        reaction_smirks: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        try:
            info = classify_proton_transfer(
                current_state,
                resulting_state,
                reaction_smirks=reaction_smirks,
                shuttles=self._proton_shuttles(state, current_state),
            )
        except Exception:  # pragma: no cover - defensive; annotation only
            return None
        return {
            "is_proton_transfer": bool(info.get("is_proton_transfer")),
            "mode": info.get("mode"),
            "shuttle": info.get("shuttle"),
            "shuttle_available": bool(info.get("shuttle_available")),
        }

    def _apply_proton_transfer_preference(
        self,
        state: RunState,
        validated: List[BranchCandidate],
    ) -> List[BranchCandidate]:
        """Deterministic tie-break over rank-sorted, fully validated candidates.

        When the top candidate is an intramolecular proton shift and a lower-ranked
        validated candidate is an intermolecular transfer through a shuttle available
        in the reaction with the same heavy-atom outcome, the intermolecular one is
        moved to the front and the intramolecular one stays as the branch
        alternative. Different outcomes or failed candidates are never promoted.
        """
        if len(validated) < 2:
            return validated
        current = list(state.current_state)
        try:
            decision = choose_proton_transfer_preference(
                current,
                [list(c.resulting_state or []) for c in validated],
                shuttles=self._proton_shuttles(state, current),
                reaction_smirks=[(c.mechanism_output or {}).get("reaction_smirks") for c in validated],
            )
        except Exception:  # pragma: no cover - defensive; keep the rank order
            return validated
        if decision is None:
            return validated
        chosen_index = int(decision["chosen_index"])
        chosen = validated[chosen_index]
        displaced = validated[int(decision["displaced_index"])]
        self.store.append_event(
            state.run_id,
            "proton_transfer_preference_applied",
            {
                "step_index": state.step_index + 1,
                "chosen_candidate_id": chosen.candidate_id,
                "chosen_rank": chosen.rank,
                "chosen_mode": decision["chosen"].get("mode"),
                "displaced_candidate_id": displaced.candidate_id,
                "displaced_rank": displaced.rank,
                "displaced_mode": decision["displaced"].get("mode"),
                "shuttle": decision.get("shuttle"),
                "reason": "equivalent_intermolecular_proton_transfer",
            },
            step_name="mechanism_synthesis",
        )
        return [chosen] + [c for idx, c in enumerate(validated) if idx != chosen_index]

    def _apply_arrow_count_preference(
        self,
        state: RunState,
        validated: List[BranchCandidate],
        *,
        proton_preference_applied: bool = False,
    ) -> List[BranchCandidate]:
        """Deterministic tie-break over rank-sorted, fully validated candidates.

        Among candidates with the same outcome up to resonance as the top one
        (``arrow_count.outcome_key``), the one whose mapped SMIRKS needs the fewest
        two-electron arrows (``ceil(BE_L1 / 4)``) goes first; equal arrows → fewer
        charged atoms; equal on both → rank order. The displaced candidate stays as
        the branch alternative.

        It runs after ``_apply_proton_transfer_preference`` and does nothing when
        that one fired this step, so each step has at most one deterministic
        reorder. It never rejects, filters, adds or changes a candidate: the
        result is a permutation of ``validated``. It is a no-op outside
        unverified mode, with fewer than two candidates, when any candidate is a
        soft advance or did not pass validation, and on any internal exception.
        """
        if proton_preference_applied or state.mode != "unverified" or len(validated) < 2:
            return validated
        try:
            for candidate in validated:
                summary = candidate.validation_summary or {}
                if summary.get("passed") is False or summary.get("soft_advance") or (
                    (candidate.mechanism_output or {}).get("soft_advance")
                ):
                    return validated
            arrows = [
                _arrow_count.candidate_arrow_count(
                    (c.mechanism_output or {}).get("reaction_smirks"),
                    list(c.resulting_state or []),
                    list(state.current_state or []),
                )
                for c in validated
            ]
            decision = _arrow_count.choose_arrow_count_preference(
                [list(c.resulting_state or []) for c in validated], arrows
            )
            if decision is None:
                return validated
            chosen_index = int(decision["chosen_index"])
            chosen = validated[chosen_index]
            displaced = validated[int(decision["displaced_index"])]
            reordered = [chosen] + [c for idx, c in enumerate(validated) if idx != chosen_index]
            self.store.append_event(
                state.run_id,
                "arrow_count_preference_applied",
                {
                    "step_index": state.step_index + 1,
                    "chosen_candidate_id": chosen.candidate_id,
                    "chosen_rank": chosen.rank,
                    "displaced_candidate_id": displaced.candidate_id,
                    "displaced_rank": displaced.rank,
                    "chosen_arrows": decision["chosen_arrows"],
                    "displaced_arrows": decision["displaced_arrows"],
                    "chosen_charged_atoms": decision["chosen_charged_atoms"],
                    "displaced_charged_atoms": decision["displaced_charged_atoms"],
                    "outcome_key": decision["outcome_key"],
                    "outcome_key_version": _arrow_count.OUTCOME_KEY_VERSION,
                    "reason": decision["reason"],
                },
                step_name="mechanism_synthesis",
            )
            return reordered
        except Exception:  # never fail or change a step over the preference
            return validated

    @staticmethod
    def _excess_reagent_for_candidate(candidate: BranchCandidate) -> Optional[Dict[str, Any]]:
        for check in (candidate.validation_summary or {}).get("checks") or []:
            if isinstance(check, dict) and check.get("name") == "atom_balance":
                details = check.get("details") if isinstance(check.get("details"), dict) else {}
                record = details.get("excess_reagent_reconciled")
                return dict(record) if isinstance(record, dict) else None
        return None

    @staticmethod
    def _balance_flag_for_candidate(candidate: BranchCandidate) -> Optional[Dict[str, Any]]:
        """Flag payload for a step accepted with a deferred atom-balance failure."""
        output = candidate.mechanism_output or {}
        if str(output.get("soft_advance_reason") or "") != "balance_pending":
            return None
        validation = output.get("balance_pending_validation")
        error: Optional[str] = None
        if isinstance(validation, dict):
            for check in validation.get("checks") or []:
                if isinstance(check, dict) and check.get("name") == "atom_balance" and not check.get("passed"):
                    details = check.get("details") if isinstance(check.get("details"), dict) else {}
                    error = str(details.get("error") or check.get("message") or "") or None
                    break
        flag: Dict[str, Any] = {
            "reason": "balance_pending",
            "failed_checks": ["atom_balance"],
            "error": error,
        }
        if output.get("soft_advance_last_resort"):
            # Taken because nothing else was left, in a balance mode that would not
            # have deferred this residual.
            flag["last_resort"] = True
        return flag

    @staticmethod
    def _validation_check_passed(validation: Dict[str, Any], check_name: str) -> bool:
        checks = validation.get("checks") if isinstance(validation, dict) else None
        if not isinstance(checks, list):
            return False
        return any(
            isinstance(check, dict)
            and str(check.get("name") or "") == check_name
            and bool(check.get("passed"))
            for check in checks
        )

    def _restore_spare_equivalents(
        self,
        state: RunState,
        mechanism_result: StepResult,
        enabled_validators: Any,
    ) -> None:
        """Bookkeeping repair: when a step's only failure is atom balance and the whole imbalance is
        spare equivalents of starting-material species left out of (or duplicated into) the
        resulting state, each still present, carry those spares forward and re-validate.

        FlowER states list duplicate reagent/spectator copies (three BH3, two NaOH, two THF); a
        proposal that writes each species once is not a chemistry error. Anything else, including a
        proton residual on top, is left to the normal balance rules."""
        from .mechanism_audit import canonical, spare_equivalents_residual

        validation = mechanism_result.validation
        if validation is None or validation.passed:
            return
        if {c.name for c in validation.checks if not c.passed} != {"atom_balance"}:
            return
        output = mechanism_result.output or {}
        current = [str(x) for x in output.get("current_state") or []]
        resulting = [str(x) for x in output.get("resulting_state") or []]
        pool = self._balance_reagent_pool(state)
        spare = spare_equivalents_residual(current, resulting, pool)
        if spare is None or spare.get("proton_residual"):
            return
        repaired = list(resulting) + [smiles for smiles, n in spare["dropped"].items() for _ in range(int(n))]
        for smiles, n in spare["added"].items():
            for _ in range(int(n)):
                for idx, item in enumerate(repaired):
                    try:
                        same = canonical(item) == smiles
                    except Exception:  # noqa: BLE001
                        same = False
                    if same:
                        del repaired[idx]
                        break
        candidate_output = {**output, "resulting_state": repaired, "spare_equivalents_restored": spare}
        revalidated = validate_mechanism_step_output(
            candidate_output,
            dbe_policy=state.run_config.dbe_policy,
            enabled_validators=enabled_validators,
            run_config=state.run_config,
            reagent_pool=pool,
        )
        if not revalidated.passed:
            return
        mechanism_result.output = candidate_output
        mechanism_result.validation = revalidated
        self.store.append_event(
            state.run_id,
            "spare_equivalents_restored",
            {"step_index": state.step_index + 1, "dropped": spare["dropped"], "added": spare["added"]},
            step_name="mechanism_synthesis",
        )

    @classmethod
    def _resolve_max_steps(
        cls,
        config: Dict[str, Any],
        starting_materials: List[str],
        declared_catalysts: Optional[List[str]] = None,
    ) -> Tuple[int, str]:
        """Explicit ``max_steps`` wins; otherwise CATALYTIC_MAX_STEPS for a run whose starting
        pool holds a transition-metal catalyst, else DEFAULT_MAX_STEPS."""
        explicit = config.get("max_steps")
        if explicit is not None:
            return cls._coerce_int(explicit, DEFAULT_MAX_STEPS), "explicit"
        try:
            from .catalysis import is_catalytic_run

            if is_catalytic_run(starting_materials or [], declared_catalysts or []):
                return CATALYTIC_MAX_STEPS, "catalytic"
        except Exception:  # noqa: BLE001 - fall back to the default cap
            pass
        return DEFAULT_MAX_STEPS, "default"

    @staticmethod
    def _coerce_balance_mode(value: Any) -> str:
        """``strict`` (default), ``deferred`` (any atom-balance-only failure may be flagged) or
        ``proton_deferred`` (only a residual of whole protons may be flagged)."""
        mode = str(value or "").strip().lower()
        return mode if mode in {"deferred", "proton_deferred"} else "strict"

    @staticmethod
    def _proton_only_residual(mechanism_output: Dict[str, Any]) -> bool:
        """The step's current -> resulting imbalance is n whole protons (H and charge together),
        i.e. a proton donor or acceptor the state did not carry. Heavy atoms must balance."""
        from .mechanism_audit import _InvalidSpecies, _composition_of, _delta, _is_proton_only, _species

        try:
            delta = _delta(
                _composition_of(_species(mechanism_output.get("current_state") or [])),
                _composition_of(_species(mechanism_output.get("resulting_state") or [])),
            )
        except (_InvalidSpecies, Exception):  # noqa: BLE001
            return False
        return _is_proton_only(delta)

    def _best_balance_pending_candidate(
        self,
        *,
        candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]],
        proton_only: bool = False,
    ) -> Optional[BranchCandidate]:
        for candidate_data, attempt_result in candidate_attempts:
            validation = attempt_result.get("last_validation")
            if not isinstance(validation, dict) or not validation:
                continue
            failed_checks = {str(item) for item in attempt_result.get("failed_checks") or []}
            if failed_checks != {"atom_balance"}:
                continue
            if not self._validation_check_passed(validation, "state_progress"):
                continue

            mechanism_output = attempt_result.get("mechanism_output")
            if not isinstance(mechanism_output, dict) or not mechanism_output:
                continue
            resulting_state = [str(item) for item in mechanism_output.get("resulting_state") or []]
            if not resulting_state:
                continue
            if proton_only and not self._proton_only_residual(mechanism_output):
                continue  # proton_deferred: heavy-atom or non-proton residuals stay rejected

            contains_target = bool(mechanism_output.get("contains_target_product"))
            current_state = [str(item) for item in mechanism_output.get("current_state") or []]
            advances_state = bool(resulting_state) and set(resulting_state) != set(current_state)
            if not contains_target and not advances_state:
                continue

            smiles = str(candidate_data.get("intermediate_smiles") or "").strip()
            if not smiles:
                continue

            return BranchCandidate(
                rank=int(candidate_data.get("rank") or 0),
                intermediate_smiles=smiles,
                intermediate_output=dict(candidate_data),
                mechanism_output={
                    **mechanism_output,
                    "soft_advance": True,
                    "soft_advance_reason": "balance_pending",
                    "balance_pending_validation": validation,
                },
                resulting_state=resulting_state,
                validation_summary=validation,
            )
        return None

    def _record_balance_pending_advance(
        self,
        state: RunState,
        candidate: BranchCandidate,
        failed_checks: Sequence[str],
        *,
        last_resort: bool = False,
    ) -> None:
        """Event and step row for a step accepted with its atom balance still open."""
        extra = {"last_resort": True, "balance_mode": state.run_config.balance_mode} if last_resort else {}
        self.store.append_event(
            state.run_id,
            "mechanism_step_soft_advance",
            {
                "step_index": state.step_index + 1,
                "reason": "balance_pending",
                "failed_checks": list(failed_checks),
                "soft_intermediate_smiles": candidate.intermediate_smiles,
                "soft_resulting_state": list(candidate.resulting_state),
                "balance_pending_validation": candidate.validation_summary,
                **extra,
            },
            step_name="mechanism_synthesis",
        )
        soft_validation = StepValidationResult(
            checks=[
                StepValidationCheck(
                    name="soft_advance",
                    passed=False,
                    details={
                        "reason": "balance_pending",
                        "failed_checks": list(failed_checks),
                        "validation": dict(candidate.validation_summary or {}),
                        **extra,
                    },
                )
            ]
        )
        soft_step = StepResult(
            step_name="mechanism_synthesis",
            tool_name="predict_mechanistic_step",
            output={
                **(candidate.mechanism_output or {}),
                "soft_advance": True,
                "soft_advance_reason": "balance_pending",
                "failed_checks": list(failed_checks),
                "balance_pending_validation": dict(candidate.validation_summary or {}),
            },
            attempt=state.step_index + 1,
            retry_index=0,
            source="deterministic",
            validation=soft_validation,
        )
        self._record_step(state, soft_step)

    def _pause_for_retry_exhaustion(
        self,
        state: RunState,
        *,
        attempt: int,
        last_validation: Dict[str, Any],
        failed_checks: Optional[List[str]] = None,
        validation_signature: Optional[str] = None,
        candidate_rank: Optional[int] = None,
        rescue_attempted: bool = False,
        rescue_outcome: str = "none",
    ) -> None:
        pause_payload = {
            "reason": "mechanism_retry_exhausted",
            "attempt": attempt,
            "max_retries": max(1, int(state.run_config.retry_same_candidate_max or 1)),
            "validation": last_validation,
            "has_alternative": False,
            "failed_checks": failed_checks or [],
            "validation_signature": validation_signature or "",
            "candidate_rank": candidate_rank,
            "rescue_attempted": rescue_attempted,
            "rescue_outcome": rescue_outcome,
        }
        pause_id = self.store.create_run_pause(
            run_id=state.run_id,
            reason="mechanism_retry_exhausted",
            details=pause_payload,
        )
        state.paused = True
        self.store.set_run_status(state.run_id, "paused")
        self.store.append_event(
            state.run_id,
            "mechanism_retry_exhausted",
            {
                **pause_payload,
                "pause_id": pause_id,
            },
            step_name="mechanism_synthesis",
        )
        self.store.append_event(
            state.run_id,
            "run_paused",
            {
                "pause_id": pause_id,
                "reason": "mechanism_retry_exhausted",
                "attempt": attempt,
                "has_alternative": False,
            },
            step_name="mechanism_synthesis",
        )
        raise _RunPaused()

    def _extract_candidates_from_proposal(
        self, proposal_output: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Extract ranked candidate dicts from a proposal output.

        Handles both the new ``candidates[]`` schema and the legacy
        ``intermediates[]`` / ``proposed_intermediates[]`` formats.
        """
        # New multi-candidate schema
        candidates = proposal_output.get("candidates")
        if isinstance(candidates, list) and candidates:
            return sorted(candidates, key=lambda c: int(c.get("rank") or 99))

        # Legacy: build single-candidate list from old fields
        legacy: List[Dict[str, Any]] = []
        proposed = proposal_output.get("proposed_intermediates")
        if isinstance(proposed, list):
            for idx, smiles in enumerate(proposed):
                if isinstance(smiles, str) and smiles.strip():
                    legacy.append({"rank": idx + 1, "intermediate_smiles": smiles, "reaction_description": ""})

        if not legacy:
            intermediates = proposal_output.get("intermediates")
            if isinstance(intermediates, list):
                for idx, item in enumerate(intermediates):
                    if isinstance(item, dict) and item.get("smiles"):
                        legacy.append({
                            "rank": idx + 1,
                            "intermediate_smiles": str(item["smiles"]),
                            "reaction_description": item.get("note", ""),
                        })
        return legacy

    @staticmethod
    def _parse_candidate_pushes(candidate: Dict[str, Any]) -> List[Tuple[int, int, int]]:
        pushes = candidate.get("electron_pushes")
        if not isinstance(pushes, list) or not pushes:
            return []
        try:
            normalized = normalize_electron_pushes(pushes)
        except Exception:
            normalized = []
        if normalized:
            parsed_pushes: List[Tuple[int, int, int]] = []
            for move in normalized:
                if move.kind == "lone_pair" and move.source_atom is not None:
                    parsed_pushes.append((int(move.source_atom), int(move.target_atom), 2))
                    continue
                # Any other atom-sourced move (``et:`` electron transfer, ``rad:``
                # radical contribution) is complete without a bond. Dropping them
                # left a step made only of such moves (Li or Zn giving one
                # electron to a substrate) with no pushes, and the candidate was
                # rejected as ``invalid_electron_pushes``.
                if move.source_atom is not None and move.bond_start is None and move.bond_end is None:
                    parsed_pushes.append(
                        (int(move.source_atom), int(move.target_atom), int(move.electrons or 2))
                    )
                    continue
                source_ref = move.through_atom if move.through_atom is not None else move.bond_end
                if source_ref is None:
                    continue
                parsed_pushes.append((int(source_ref), int(move.target_atom), 2))
            if parsed_pushes:
                candidate["electron_pushes"] = [move.as_dict() for move in normalized]
                return parsed_pushes
        parsed_pushes: List[Tuple[int, int, int]] = []
        for push in pushes:
            if not isinstance(push, dict):
                continue
            start_raw = push.get("start_atom")
            end_raw = push.get("end_atom")
            if start_raw is None or end_raw is None:
                continue
            start_match = re.search(r"\d+", str(start_raw))
            end_match = re.search(r"\d+", str(end_raw))
            if start_match is None or end_match is None:
                continue
            electrons = push.get("electrons")
            try:
                electrons_int = int(electrons)
            except (TypeError, ValueError):
                continue
            if electrons_int in {1, 2}:
                parsed_pushes.append((int(start_match.group(0)), int(end_match.group(0)), electrons_int))
        return parsed_pushes

    @classmethod
    def _candidate_ready_for_execution(cls, candidate: Dict[str, Any]) -> Tuple[bool, str]:
        repaired_reaction_smirks, error_reason = repair_candidate_reaction_smirks(
            reaction_smirks=candidate.get("reaction_smirks"),
            electron_pushes=candidate.get("electron_pushes"),
        )
        if not repaired_reaction_smirks:
            return False, error_reason
        candidate["reaction_smirks"] = repaired_reaction_smirks

        pushes = cls._parse_candidate_pushes(candidate)
        if not pushes:
            return False, "invalid_electron_pushes"
        return True, ""

    @staticmethod
    def _validation_error_strings(validation_payload: Dict[str, Any]) -> List[str]:
        texts: List[str] = []
        for check in list(validation_payload.get("checks") or []):
            if not isinstance(check, dict):
                continue
            details = check.get("details")
            if not isinstance(details, dict):
                continue
            for key in ("error", "message"):
                value = details.get(key)
                if isinstance(value, str) and value.strip():
                    texts.append(value.strip())
        return texts

    @staticmethod
    def _normalise_chemistry_error_code(error_text: str) -> Optional[str]:
        text = str(error_text or "").strip()
        if not text:
            return None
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
            or "invalid smiles" in lowered
        ):
            return "smiles_parse"
        return None

    @classmethod
    def _extract_chemistry_error_codes(cls, errors: List[str]) -> List[str]:
        ordered: List[str] = []
        for error in errors:
            code = cls._normalise_chemistry_error_code(error)
            if not code:
                continue
            if code in ordered:
                continue
            ordered.append(code)
        return ordered

    @staticmethod
    def _runtime_guard_window(
        max_runtime_seconds: float,
        *,
        fraction: float = 0.08,
        min_seconds: float = 0.01,
        max_seconds: float = 30.0,
    ) -> float:
        return min(max_seconds, max(min_seconds, float(max_runtime_seconds) * float(fraction)))

    def _runtime_budget_guard_triggered(
        self,
        state: RunState,
        *,
        loop_start: Optional[float],
        step_name: str,
        fraction: float,
    ) -> bool:
        if loop_start is None:
            return False
        elapsed = time.monotonic() - float(loop_start)
        remaining = float(state.run_config.max_runtime_seconds) - float(elapsed)
        guard_seconds = self._runtime_guard_window(
            state.run_config.max_runtime_seconds,
            fraction=fraction,
        )
        if remaining > guard_seconds:
            return False
        self.store.append_event(
            state.run_id,
            "runtime_budget_guard_triggered",
            {
                "step_index": state.step_index + 1,
                "step_name": step_name,
                "elapsed_seconds": elapsed,
                "remaining_seconds": max(0.0, remaining),
                "guard_seconds": guard_seconds,
                "max_runtime_seconds": state.run_config.max_runtime_seconds,
            },
        )
        return True

    def _summarize_proposal_quality(
        self,
        *,
        attempt: int,
        candidates: List[Dict[str, Any]],
        rejected_candidate_count: int,
        candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    ) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "attempt": attempt,
            "candidate_count": len(candidates),
            "rejected_candidate_count": int(rejected_candidate_count),
            "incomplete_candidate_count": 0,
            "failed_candidate_count": 0,
            "execution_exception_count": 0,
            "invalid_smiles_count": 0,
            "rdkit_parse_error_count": 0,
            "rdkit_valence_error_count": 0,
            "kekulize_error_count": 0,
            "aromatic_non_ring_error_count": 0,
            "unclosed_ring_error_count": 0,
            "structurally_off_template_count": 0,
            "first_invalid_detail": None,
            "first_chemistry_error_code": None,
            "chemistry_error_codes": {},
        }
        for candidate, attempt_result in candidate_attempts:
            if str(candidate.get("template_alignment") or "").strip() == "not_aligned":
                summary["structurally_off_template_count"] += 1
            status = str(attempt_result.get("status") or "")
            if status == "validated":
                continue
            reason = str(attempt_result.get("reason") or "").strip()
            if status == "incomplete":
                summary["incomplete_candidate_count"] += 1
                if summary["first_invalid_detail"] is None and reason:
                    summary["first_invalid_detail"] = reason
                continue
            summary["failed_candidate_count"] += 1
            if reason in {"candidate_execution_exception", "mechanism_validation_exception"}:
                summary["execution_exception_count"] += 1
                if summary["first_invalid_detail"] is None:
                    summary["first_invalid_detail"] = reason
            validation_payload = attempt_result.get("last_validation")
            if not isinstance(validation_payload, dict):
                validation_payload = {}
            texts = self._validation_error_strings(validation_payload)
            chemistry_error_codes = self._extract_chemistry_error_codes(texts)
            for code in chemistry_error_codes:
                summary["chemistry_error_codes"][code] = int(summary["chemistry_error_codes"].get(code, 0)) + 1
            if summary["first_chemistry_error_code"] is None and chemistry_error_codes:
                summary["first_chemistry_error_code"] = chemistry_error_codes[0]
            joined = " ".join(texts)
            has_parse = bool(
                re.search(r"SMILES Parse Error|Failed parsing SMILES|could not parse", joined)
            )
            has_valence = bool(re.search(r"Explicit valence .* greater than permitted", joined))
            if chemistry_error_codes:
                summary["invalid_smiles_count"] += 1
                if summary["first_invalid_detail"] is None and texts:
                    summary["first_invalid_detail"] = texts[0]
            elif has_parse or has_valence:
                summary["invalid_smiles_count"] += 1
                if summary["first_invalid_detail"] is None and texts:
                    summary["first_invalid_detail"] = texts[0]
            if has_parse:
                summary["rdkit_parse_error_count"] += 1
            if has_valence:
                summary["rdkit_valence_error_count"] += 1
            if "kekulize_fail" in chemistry_error_codes:
                summary["kekulize_error_count"] += 1
            if "aromatic_non_ring" in chemistry_error_codes:
                summary["aromatic_non_ring_error_count"] += 1
            if "unclosed_ring" in chemistry_error_codes:
                summary["unclosed_ring_error_count"] += 1
            if summary["first_invalid_detail"] is None and texts:
                summary["first_invalid_detail"] = texts[0]
            elif summary["first_invalid_detail"] is None and reason:
                summary["first_invalid_detail"] = reason

        total = len(candidates)
        summary["all_candidates_incomplete"] = total > 0 and summary["incomplete_candidate_count"] == total
        summary["all_candidates_invalid_smiles"] = total > 0 and summary["invalid_smiles_count"] == total
        summary["all_candidates_invalid_valence"] = total > 0 and summary["rdkit_valence_error_count"] == total
        summary["all_candidates_unassessable"] = total > 0 and (
            summary["incomplete_candidate_count"] + summary["invalid_smiles_count"] == total
        )
        summary["all_candidates_not_aligned"] = (
            total > 0 and summary["structurally_off_template_count"] == total
        )
        return summary

    def _record_template_guidance_preaccept_observation(
        self,
        state: RunState,
        *,
        attempt: int,
        alignment: str,
        reason: str,
        proposal_quality_summary: Dict[str, Any],
    ) -> None:
        guidance = state.template_guidance_state
        if guidance is None or guidance.mode not in {"active", "weak"}:
            return
        observation = {
            "step_index": attempt,
            "alignment": alignment,
            "reason": reason,
            "source": "preaccept",
        }
        guidance.alignment_history.append(observation)
        self.store.append_event(
            state.run_id,
            "template_guidance_preaccept_observation",
            {
                "attempt": attempt,
                "alignment": alignment,
                "reason": reason,
                "proposal_quality_summary": dict(proposal_quality_summary),
            },
            step_name="mechanism_step_proposal",
        )
        self._emit_template_guidance_state(state)

    def _emit_candidate_validation_result(
        self,
        state: RunState,
        *,
        candidate: Dict[str, Any],
        mechanism_output: Dict[str, Any],
        validation_payload: Dict[str, Any],
        retry_index: int,
    ) -> None:
        """``candidate_validation_result`` (Observatory PRD §16.4): chemistry delta
        projections for one validated or rejected candidate, keyed by candidate_id.
        Projection failures are reported in the event, never raised into the loop."""
        output = mechanism_output if isinstance(mechanism_output, dict) else {}
        smirks = str(output.get("reaction_smirks") or candidate.get("reaction_smirks") or "")
        checks = validation_payload.get("checks") if isinstance(validation_payload, dict) else None
        failed_checks = [
            str(c.get("name"))
            for c in (checks or [])
            if isinstance(c, dict) and c.get("passed") is False
        ]
        focus: Dict[str, Any] = {}
        view: Dict[str, Any] = {}
        projection_error: Optional[str] = None
        try:
            focus = build_reaction_focus(
                smirks,
                electron_pushes=output.get("electron_pushes") or candidate.get("electron_pushes"),
                bond_electron_deltas=output.get("bond_electron_deltas"),
                source_state_id=f"s{state.step_index}",
                target_state_id=f"s{state.step_index + 1}",
            )
            view = build_bond_electron_view(smirks, atom_ids=focus.get("matrix_atom_ids") or None)
        except Exception as exc:  # pragma: no cover - defensive
            projection_error = f"{type(exc).__name__}: {exc}"
        payload = {
            "event_schema_version": "mechanism_observatory_event.v1",
            "step_index": state.step_index + 1,
            "attempt": state.step_index + 1,
            "retry_index": retry_index,
            "candidate_id": candidate.get("candidate_id"),
            "candidate_rank": candidate.get("rank"),
            "accepted": bool(validation_payload.get("passed")) if isinstance(validation_payload, dict) else False,
            "validation": validation_payload,
            "failed_checks": failed_checks,
            "reaction_smirks": smirks or None,
            "current_state": [str(s) for s in (output.get("current_state") or state.current_state or [])],
            "resulting_state": [str(s) for s in (output.get("resulting_state") or [])],
            "predicted_intermediate": candidate.get("intermediate_smiles"),
            "reaction_focus": focus,
            "bond_electron_view": view,
            "smirks_state_agreement": output.get("smirks_state_agreement"),
            "projection_error": projection_error,
        }
        metal_center = next(
            (
                c.get("details")
                for c in (checks or [])
                if isinstance(c, dict) and c.get("name") == "metal_center"
            ),
            None,
        )
        payload["metal_center"] = metal_center
        if isinstance(metal_center, dict):
            try:
                self.store.append_event(
                    state.run_id,
                    "metal_center_check",
                    {
                        "step_index": state.step_index + 1,
                        "retry_index": retry_index,
                        "candidate_id": candidate.get("candidate_id"),
                        "candidate_rank": candidate.get("rank"),
                        "passed": not any(
                            isinstance(c, dict) and c.get("name") == "metal_center" and c.get("passed") is False
                            for c in (checks or [])
                        ),
                        **metal_center,
                    },
                    step_name="mechanism_synthesis",
                )
            except Exception:  # pragma: no cover - defensive
                pass
        payload["proton_transfer"] = self._proton_transfer_info(
            state,
            payload["current_state"],
            payload["resulting_state"],
            smirks or None,
        )
        try:
            self.store.append_event(state.run_id, "candidate_validation_result", payload, step_name="mechanism_synthesis")
        except Exception:  # pragma: no cover - defensive
            pass

    def _try_candidate_with_retries(
        self,
        state: RunState,
        candidate: Dict[str, Any],
        proposal_output: Dict[str, Any],
        enabled_validators: Optional[set[str]] = None,
        loop_start: Optional[float] = None,
        allow_rescue: bool = True,
        notation_gate: bool = False,
    ) -> Dict[str, Any]:
        """Validate a single candidate with up to 3 retry attempts.

        ``notation_gate=True`` (the first proposal round of a step) lets the
        notation checks fail the candidate (``_notation_checks``); later rounds
        only report them.

        ``allow_rescue=False`` validates the candidate without spending a
        candidate-rescue LLM call (used for lower-ranked alternates once a
        higher-ranked candidate has already validated).

        Returns a dict with keys:
        - ``status``: ``validated`` | ``failed`` | ``incomplete``
        - ``branch_candidate``: BranchCandidate when validated
        - ``last_validation``: latest validation payload for failures
        """
        smiles = candidate.get("intermediate_smiles", "")
        ready, incomplete_reason = self._candidate_ready_for_execution(candidate)
        if not ready:
            self.store.append_event(
                state.run_id,
                "mechanism_candidate_incomplete",
                {
                    "attempt": state.step_index + 1,
                    "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                    "candidate_smiles": smiles,
                    "reason": incomplete_reason,
                },
                step_name="mechanism_step_proposal",
            )
            return {
                "status": "incomplete",
                "branch_candidate": None,
                "last_validation": None,
                "reason": incomplete_reason,
            }

        candidate, constraint_violation = self._prevalidate_candidate_against_constraints(
            state,
            candidate,
        )
        smiles = candidate.get("intermediate_smiles", "")
        if constraint_violation is not None:
            self.store.append_event(
                state.run_id,
                "mechanism_candidate_constraint_rejected",
                {
                    "attempt": state.step_index + 1,
                    "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                    "candidate_smiles": smiles,
                    "details": dict(constraint_violation),
                },
                step_name="mechanism_step_proposal",
            )
            validation_payload = {
                "passed": False,
                "checks": [
                    {
                        "name": "proposal_constraints",
                        "passed": False,
                        "details": dict(constraint_violation),
                    }
                ],
            }
            return {
                "status": "failed",
                "branch_candidate": None,
                "last_validation": validation_payload,
                "reason": str(constraint_violation.get("reason") or "proposal_constraints"),
                "failed_checks": ["proposal_constraints"],
                "validation_signature": self._validation_signature(validation_payload),
                "candidate_rank": int(candidate.get("rank") or 0),
                "rescue_attempted": False,
                "rescue_outcome": "not_applicable",
            }

        # Build a scoped intermediate output for MechanismAgent
        scoped_output: Dict[str, Any] = {
            **proposal_output,
            "selected_candidate": dict(candidate),
            "intermediates": [{"smiles": smiles}],
        }

        retry_feedback: Optional[Dict[str, Any]] = None
        last_validation: Dict[str, Any] = {}
        last_failed_checks: List[str] = []
        last_signature: str = ""
        repeated_signatures: Dict[str, int] = {}
        rescue_attempted = False
        rescue_outcome = "none"
        rescue_validation_summary: Dict[str, Any] = {}
        last_mechanism_output: Dict[str, Any] = {}
        previous_signature = ""
        previous_output_fingerprint = ""

        max_retries = max(1, int(state.run_config.retry_same_candidate_max or 1))
        for retry_index in range(max_retries):
            self._trace(
                state,
                (
                    f"CANDIDATE rank={int(candidate.get('rank') or 0)} "
                    f"smiles={self._short_text(smiles, 64) or 'n/a'} "
                    f"smirks={self._short_text(candidate.get('reaction_smirks'), 120) or 'n/a'} "
                    f"retry_budget={retry_index + 1}/{max_retries}"
                ),
                step_name="mechanism_synthesis",
                attempt=state.step_index + 1,
                retry_index=retry_index,
            )
            self._mark_step_started(
                state,
                step_name="mechanism_synthesis",
                tool_name="predict_mechanistic_step",
                attempt=state.step_index + 1,
                retry_index=retry_index,
            )

            try:
                mechanism_result = self.mechanism_agent.run(
                    state,
                    scoped_output,
                    retry_feedback=retry_feedback,
                )
            except Exception as exc:
                self.store.append_event(
                    state.run_id,
                    "mechanism_candidate_execution_exception",
                    {
                        "attempt": state.step_index + 1,
                        "retry_index": retry_index,
                        "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                        "candidate_smiles": smiles,
                        "error": str(exc),
                    },
                    step_name="mechanism_synthesis",
                )
                return {
                    "status": "failed",
                    "branch_candidate": None,
                    "last_validation": {},
                    "reason": "candidate_execution_exception",
                    "failed_checks": [],
                    "validation_signature": "",
                    "candidate_rank": int(candidate.get("rank") or 0),
                    "rescue_attempted": rescue_attempted,
                    "rescue_outcome": rescue_outcome,
                }
            mechanism_result.attempt = state.step_index + 1
            mechanism_result.retry_index = retry_index
            self._carry_dropped_spectators(state, candidate, mechanism_result, retry_index=retry_index)
            self._attach_metal_step_kind(candidate, mechanism_result)
            last_mechanism_output = dict(mechanism_result.output or {})
            try:
                mechanism_result.validation = validate_mechanism_step_output(
                    mechanism_result.output,
                    dbe_policy=state.run_config.dbe_policy,
                    enabled_validators=enabled_validators,
                    run_config=state.run_config,
                    reagent_pool=self._balance_reagent_pool(state),
                )
                self._restore_spare_equivalents(state, mechanism_result, enabled_validators)
                self._notation_checks(
                    state, candidate, mechanism_result, enforce=notation_gate, retry_index=retry_index
                )
            except Exception as exc:
                self.store.append_event(
                    state.run_id,
                    "mechanism_validation_exception",
                    {
                        "attempt": state.step_index + 1,
                        "retry_index": retry_index,
                        "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                        "candidate_smiles": smiles,
                        "error": str(exc),
                    },
                    step_name="mechanism_synthesis",
                )
                return {
                    "status": "failed",
                    "branch_candidate": None,
                    "last_validation": {},
                    "reason": "mechanism_validation_exception",
                    "failed_checks": [],
                    "validation_signature": "",
                    "candidate_rank": int(candidate.get("rank") or 0),
                    "rescue_attempted": rescue_attempted,
                    "rescue_outcome": rescue_outcome,
                    "mechanism_output": last_mechanism_output,
                }
            self._record_step(state, mechanism_result)
            self._record_validation_checks(state, mechanism_result=mechanism_result)

            validation_payload = mechanism_result.validation.as_dict()
            self._emit_candidate_validation_result(
                state,
                candidate=candidate,
                mechanism_output=mechanism_result.output,
                validation_payload=validation_payload,
                retry_index=retry_index,
            )
            last_validation = validation_payload
            retry_feedback = self._retry_feedback_for_validation(validation_payload)
            last_failed_checks = list(retry_feedback.get("failed_checks", []))
            last_signature = self._validation_signature(validation_payload)
            repeated_signatures[last_signature] = repeated_signatures.get(last_signature, 0) + 1
            invalid_species_errors = [
                text
                for text in self._validation_error_strings(validation_payload)
                if "Invalid SMILES" in text or "Invalid SMILES strings" in text
            ]
            if invalid_species_errors:
                self.store.append_event(
                    state.run_id,
                    "invalid_species_in_candidate",
                    {
                        "attempt": state.step_index + 1,
                        "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                        "candidate_smiles": smiles,
                        "errors": invalid_species_errors,
                    },
                    step_name="mechanism_synthesis",
                )

            if validation_payload.get("passed"):
                self._record_arrow_push_annotation(
                    state,
                    mechanism_output=mechanism_result.output,
                    attempt=state.step_index + 1,
                    retry_index=retry_index,
                    candidate_rank=int(candidate.get("rank") or 0),
                    source="mechanism_loop",
                )
                return {
                    "status": "validated",
                    "branch_candidate": BranchCandidate(
                        rank=int(candidate.get("rank") or 0),
                        intermediate_smiles=smiles,
                        intermediate_output=candidate,
                        mechanism_output=mechanism_result.output,
                        resulting_state=list(mechanism_result.output.get("resulting_state") or []),
                        validation_summary=validation_payload,
                    ),
                    "last_validation": validation_payload,
                    "reason": "",
                    "failed_checks": [],
                    "validation_signature": "",
                    "candidate_rank": int(candidate.get("rank") or 0),
                    "rescue_attempted": rescue_attempted,
                    "rescue_outcome": rescue_outcome,
                }

            rescue_result: Optional[StepResult] = None
            if not allow_rescue:
                # A higher-ranked candidate already validated for this step;
                # alternates are validated for branch points only and must not
                # spend an LLM rescue call.
                rescue_outcome = "skipped_alternate"
                self.store.append_event(
                    state.run_id,
                    "candidate_rescue_skipped_alternate",
                    {
                        "attempt": state.step_index + 1,
                        "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                        "failed_checks": list(last_failed_checks),
                    },
                    step_name="candidate_rescue",
                )
            elif self._runtime_budget_guard_triggered(
                state,
                loop_start=loop_start,
                step_name="candidate_rescue",
                fraction=0.08,
            ):
                rescue_outcome = "skipped_runtime_guard"
                self.store.append_event(
                    state.run_id,
                    "candidate_rescue_skipped_runtime_guard",
                    {
                        "attempt": state.step_index + 1,
                        "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                    },
                    step_name="candidate_rescue",
                )
            else:
                rescue_result = self._attempt_candidate_rescue(
                    state,
                    mechanism_result=mechanism_result,
                    failed_checks=last_failed_checks,
                    candidate_rank=candidate.get("rank"),
                )
            if rescue_result is not None:
                rescue_attempted = True
                rescue_output = rescue_result.output or {}
                add_reactants = [str(x) for x in rescue_output.get("add_reactants") or []]
                add_products = [str(x) for x in rescue_output.get("add_products") or []]
                error_code = str(rescue_output.get("error") or "")
                if error_code == "candidate_rescue_invalid_species":
                    rescue_outcome = "invalid_species"
                elif error_code == "candidate_rescue_exception":
                    rescue_outcome = "exception"
                if add_reactants or add_products:
                    rescue_outcome = "applied"
                    maybe_output = dict(mechanism_result.output or {})
                    base_current = [str(x) for x in maybe_output.get("current_state") or []]
                    base_resulting = [str(x) for x in maybe_output.get("resulting_state") or []]
                    # Reagents are consumed from the current side; byproducts are added to resulting side.
                    maybe_output["current_state"] = self._merge_unique_species(base_current, add_reactants)
                    maybe_output["resulting_state"] = self._merge_unique_species(base_resulting, add_products)
                    maybe_output["rescue_additions"] = {
                        "add_reactants": add_reactants,
                        "add_products": add_products,
                        "dbe_adjustment_hint": rescue_output.get("dbe_adjustment_hint"),
                    }
                    self._carry_into_output(
                        state, candidate, maybe_output, retry_index=retry_index, after_rescue=True
                    )
                    self._carry_stereo_into_output(state, candidate, maybe_output, retry_index=retry_index)
                    rescued_validation_result = validate_mechanism_step_output(
                        maybe_output,
                        dbe_policy=state.run_config.dbe_policy,
                        enabled_validators=enabled_validators,
                        run_config=state.run_config,
                        reagent_pool=self._balance_reagent_pool(state),
                    )
                    rescued_validation = rescued_validation_result.as_dict()
                    if rescued_validation.get("passed"):
                        # Persist a successful mechanism_synthesis row so terminal
                        # completion gates count rescue-validated candidates.
                        rescued_step_result = StepResult(
                            step_name="mechanism_synthesis",
                            tool_name="predict_mechanistic_step",
                            output=maybe_output,
                            model=mechanism_result.model,
                            reasoning_level=mechanism_result.reasoning_level,
                            attempt=state.step_index + 1,
                            retry_index=retry_index,
                            source=mechanism_result.source,
                            validation=rescued_validation_result,
                            token_usage=mechanism_result.token_usage,
                            cost=mechanism_result.cost,
                        )
                        self._record_step(state, rescued_step_result)
                        self._record_validation_checks(
                            state,
                            validation_result=rescued_validation_result,
                            attempt=state.step_index + 1,
                            retry_index=retry_index,
                        )
                        self._record_arrow_push_annotation(
                            state,
                            mechanism_output=maybe_output,
                            attempt=state.step_index + 1,
                            retry_index=retry_index,
                            candidate_rank=int(candidate.get("rank") or 0),
                            source="mechanism_loop_rescue",
                        )
                        rescue_outcome = "validated"
                        self.store.append_event(
                            state.run_id,
                            "candidate_rescue_completed",
                            {
                                "attempt": state.step_index + 1,
                                "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                                "status": "validated",
                            },
                            step_name="candidate_rescue",
                        )
                        return {
                            "status": "validated",
                            "branch_candidate": BranchCandidate(
                                rank=int(candidate.get("rank") or 0),
                                intermediate_smiles=smiles,
                                intermediate_output=candidate,
                                mechanism_output=maybe_output,
                                resulting_state=list(maybe_output.get("resulting_state") or []),
                                validation_summary=rescued_validation,
                            ),
                            "last_validation": rescued_validation,
                            "reason": "",
                            "failed_checks": [],
                            "validation_signature": "",
                            "candidate_rank": int(candidate.get("rank") or 0),
                            "rescue_attempted": rescue_attempted,
                            "rescue_outcome": rescue_outcome,
                            "mechanism_output": maybe_output,
                        }
                    # The additions WERE applied (maybe_output above) and the step
                    # still fails: record the post-rescue verdict so the residual is
                    # visible (the retry-failed event below carries the pre-rescue one).
                    rescue_outcome = "applied_still_failing"
                    rescue_atom = next(
                        (
                            c
                            for c in rescued_validation.get("checks") or []
                            if isinstance(c, dict) and c.get("name") == "atom_balance"
                        ),
                        {},
                    )
                    rescue_atom_details = rescue_atom.get("details") if isinstance(rescue_atom.get("details"), dict) else {}
                    rescue_validation_summary = {
                        "added": list(add_reactants) + list(add_products),
                        "add_reactants": list(add_reactants),
                        "add_products": list(add_products),
                        "failed_checks": [
                            str(c.get("name"))
                            for c in rescued_validation.get("checks") or []
                            if isinstance(c, dict) and not c.get("passed")
                        ],
                        "deficit": dict(rescue_atom_details.get("deficit") or {}),
                        "surplus": dict(rescue_atom_details.get("surplus") or {}),
                        "rescue_status": rescue_output.get("status"),
                    }
                    self.store.append_event(
                        state.run_id,
                        "candidate_rescue_revalidation_failed",
                        {
                            "attempt": state.step_index + 1,
                            "retry_index": retry_index,
                            "candidate_rank": candidate.get("rank"),
                            "candidate_id": candidate.get("candidate_id"),
                            **rescue_validation_summary,
                            "resulting_state": list(maybe_output.get("resulting_state") or []),
                        },
                        step_name="candidate_rescue",
                    )
                else:
                    rescue_outcome = rescue_outcome if rescue_outcome == "invalid_species" else "no_changes"

            self.store.append_event(
                state.run_id,
                "mechanism_retry_failed",
                {
                    "attempt": state.step_index + 1,
                    "retry_index": retry_index,
                    "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                    "candidate_smiles": smiles,
                    "failed_checks": last_failed_checks,
                    "validator_hints": dict(retry_feedback.get("validator_hints", {})),
                    "validation_signature": last_signature,
                    "rescue_attempted": rescue_attempted,
                    "rescue_outcome": rescue_outcome,
                    **({"rescue_validation": rescue_validation_summary} if rescue_validation_summary else {}),
                    "chemistry_error_codes": self._extract_chemistry_error_codes(
                        self._validation_error_strings(validation_payload)
                    ),
                    "validation": validation_payload,
                },
                step_name="mechanism_synthesis",
            )
            self._trace(
                state,
                (
                    f"RETRY_FAILED rank={int(candidate.get('rank') or 0)} "
                    f"failed_checks={','.join(last_failed_checks) or 'none'} "
                    f"signature={self._short_text(last_signature, 80) or 'n/a'} "
                    f"rescue={rescue_outcome}"
                ),
                step_name="mechanism_synthesis",
                attempt=state.step_index + 1,
                retry_index=retry_index,
            )
            trace_root = self._scratchpad_root()
            _scratchpad_validation_retry(
                trace_root,
                state.run_id,
                step_index=state.step_index + 1,
                retry_index=retry_index,
                failed_checks=last_failed_checks,
            )

            # Deterministic repeat: the step tool and validators are deterministic
            # and the rescue is cached, so a retry that reproduces the previous
            # attempt's output and validation signature carries no information.
            # Stop retrying THIS candidate (no forced reproposal): the loop moves
            # on to the next candidate and then the normal soft-advance ->
            # retry_exhausted reproposal -> last-chance/pause sequence.
            output_fingerprint = json.dumps(
                {
                    "current": sorted(str(x) for x in last_mechanism_output.get("current_state") or []),
                    "resulting": sorted(str(x) for x in last_mechanism_output.get("resulting_state") or []),
                    "smirks": str(last_mechanism_output.get("reaction_smirks") or ""),
                },
                sort_keys=True,
            )
            if (
                retry_index > 0
                and last_signature
                and last_signature == previous_signature
                and output_fingerprint == previous_output_fingerprint
            ):
                self.store.append_event(
                    state.run_id,
                    "mechanism_retry_stopped_deterministic",
                    {
                        "attempt": state.step_index + 1,
                        "retry_index": retry_index,
                        "candidate_rank": candidate.get("rank"),
                        "candidate_id": candidate.get("candidate_id"),
                        "validation_signature": last_signature,
                        "failed_checks": list(last_failed_checks),
                        "rescue_outcome": rescue_outcome,
                        "max_retries": max_retries,
                    },
                    step_name="mechanism_synthesis",
                )
                return {
                    "status": "failed",
                    "branch_candidate": None,
                    "last_validation": last_validation,
                    "reason": "deterministic_repeat",
                    "failed_checks": last_failed_checks,
                    "validation_signature": last_signature,
                    "candidate_rank": int(candidate.get("rank") or 0),
                    "rescue_attempted": rescue_attempted,
                    "rescue_outcome": rescue_outcome,
                    "rescue_validation": rescue_validation_summary,
                    "mechanism_output": last_mechanism_output,
                }
            previous_signature = last_signature
            previous_output_fingerprint = output_fingerprint

            repeat_failure_signature_limit = max(
                2,
                int(state.run_config.repeat_failure_signature_limit or 2),
            )
            repeat_count = repeated_signatures.get(last_signature, 0)
            if (
                state.run_config.reproposal_on_repeat_failure
                and bool(last_signature)
                and repeat_count >= repeat_failure_signature_limit
            ):
                return {
                    "status": "failed",
                    "branch_candidate": None,
                    "last_validation": last_validation,
                    "reason": "repeat_failure_signature",
                    "force_reproposal": True,
                    "failed_checks": last_failed_checks,
                    "validation_signature": last_signature,
                    "repeat_failure_signature_limit": repeat_failure_signature_limit,
                    "candidate_rank": int(candidate.get("rank") or 0),
                    "rescue_attempted": rescue_attempted,
                    "rescue_outcome": rescue_outcome,
                    "rescue_validation": rescue_validation_summary,
                    "mechanism_output": last_mechanism_output,
                }

            if retry_index < max_retries - 1:
                self.store.append_event(
                    state.run_id,
                    "mechanism_retry_started",
                    {
                        "attempt": state.step_index + 1,
                        "retry_index": retry_index + 1,
                        "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                        "retry_guidance": retry_feedback.get("guidance", ""),
                        "validator_hints": dict(retry_feedback.get("validator_hints", {})),
                    },
                    step_name="mechanism_synthesis",
                )
                self._trace(
                    state,
                    (
                        f"RETRY_NEXT rank={int(candidate.get('rank') or 0)} "
                        f"next_retry={retry_index + 1} "
                        f"failed_checks={','.join(last_failed_checks) or 'none'} "
                        f"guidance={self._short_text(retry_feedback.get('guidance'), 120) or 'n/a'}"
                    ),
                    step_name="mechanism_synthesis",
                    attempt=state.step_index + 1,
                    retry_index=retry_index + 1,
                )

        return {
            "status": "failed",
            "branch_candidate": None,
            "last_validation": last_validation,
            "reason": "",
            "failed_checks": last_failed_checks,
            "validation_signature": last_signature,
            "candidate_rank": int(candidate.get("rank") or 0),
            "rescue_attempted": rescue_attempted,
            "rescue_outcome": rescue_outcome,
            "rescue_validation": rescue_validation_summary,
            "mechanism_output": last_mechanism_output,
        }

    @staticmethod
    def _rejection_notes(
        candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]],
        *,
        limit: int = 6,
    ) -> List[str]:
        """One concise error note per rejected candidate, for the reproposal turn."""
        from .spectators import rejection_note

        notes: List[str] = []
        for candidate, attempt in candidate_attempts:
            if not isinstance(candidate, dict) or not isinstance(attempt, dict):
                continue
            if str(attempt.get("status") or "") == "validated":
                continue
            try:
                note = rejection_note(candidate, attempt)
            except Exception:  # noqa: BLE001
                note = f"rank {candidate.get('rank')}: failed {', '.join(attempt.get('failed_checks') or []) or 'validation'}"
            if note and note not in notes:
                notes.append(note)
        return notes[:limit]

    @staticmethod
    def _attach_metal_step_kind(candidate: Dict[str, Any], mechanism_result: StepResult) -> None:
        """Copy the proposal's optional ``metal_step_kind`` onto the step output for validation."""
        kind = str((candidate or {}).get("metal_step_kind") or "").strip().lower()
        if kind and isinstance(mechanism_result.output, dict):
            mechanism_result.output["metal_step_kind"] = kind

    def _carry_dropped_spectators(
        self,
        state: RunState,
        candidate: Dict[str, Any],
        mechanism_result: StepResult,
        *,
        retry_index: int = 0,
    ) -> Optional[List[str]]:
        """Re-add current-state species the SMIRKS does not touch and the model dropped.

        Applied to the step output (after the step tool, which collapses duplicate
        species) and only when the repair alone makes the step fully
        balanced (``core/spectators.carry_spectators``). Unverified runs only.
        """
        output = mechanism_result.output if isinstance(mechanism_result.output, dict) else None
        carried = self._carry_into_output(state, candidate, output, retry_index=retry_index)
        self._carry_stereo_into_output(state, candidate, output, retry_index=retry_index)
        return carried

    def _notation_checks(
        self,
        state: RunState,
        candidate: Dict[str, Any],
        mechanism_result: StepResult,
        *,
        enforce: bool,
        retry_index: int = 0,
    ) -> None:
        """Two checks on how a step is written, after the validators have run.

        * ``stereo_retained``: the result was drawn with no stereo descriptor at
          all although the previous state defined two or more and the centres
          are still there (and the stereo carry could not restore them).
        * ``smirks_reactants``: the SMIRKS reacts a whole species the reaction
          does not have: not in the current state under any spelling
          (``smirks_state.classify_reactants``), not a protonation state of a
          held species and not a listed reagent.

        Each finding is reported as ``notation_check``. With ``enforce`` (the
        first proposal round of a step, ``notation_gate_enabled``) it is also
        added to the validation as a failed check, so the candidate is rejected
        and the next proposal carries the note; a later round accepts the step
        and keeps the report. Unverified runs only; never raises.
        """
        if state.mode != "unverified":
            return
        output = mechanism_result.output if isinstance(mechanism_result.output, dict) else None
        validation = mechanism_result.validation
        if not output or validation is None:
            return
        enforce = bool(enforce and getattr(state.run_config, "notation_gate_enabled", True))
        findings: List[Tuple[str, Dict[str, Any]]] = []
        try:
            flattened = output.get("stereo_flattened")
            if isinstance(flattened, dict):
                lost = int((flattened.get("before") or {}).get("defined") or 0)
                findings.append(
                    (
                        "stereo_retained",
                        {
                            **flattened,
                            "message": (
                                f"resulting_state drops all {lost} stereo descriptors of current_state; "
                                "keep @/@@ and / \\ on every atom and bond this step does not change"
                            ),
                        },
                    )
                )
            smirks = str(
                output.get("raw_reaction_smirks") or output.get("reaction_smirks") or candidate.get("reaction_smirks") or ""
            )
            current = [str(x) for x in output.get("current_state") or []]
            if smirks and current:
                from mechanistic_agent.smirks_state import classify_reactants

                placed = classify_reactants(current, smirks, pool=list(self._balance_reagent_pool(state)))
                if placed:
                    output["smirks_reactants"] = placed["reactants"]
                    if placed["absent"]:
                        shown = ", ".join(str(item)[:70] for item in placed["absent"][:2])
                        findings.append(
                            (
                                "smirks_reactants",
                                {
                                    "absent": list(placed["absent"]),
                                    "message": (
                                        f"reaction_smirks reacts {shown}, which current_state does not hold; "
                                        "write the reactants as the species in current_state (or a listed reagent)"
                                    ),
                                },
                            )
                        )
        except Exception:  # noqa: BLE001 - a notation report must never break a step
            return
        for name, details in findings:
            self.store.append_event(
                state.run_id,
                "notation_check",
                {
                    "attempt": state.step_index + 1,
                    "retry_index": retry_index,
                    "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                    "check": name,
                    "enforced": enforce,
                    "details": details,
                },
                step_name="mechanism_synthesis",
            )
            if enforce:
                validation.checks.append(StepValidationCheck(name=name, passed=False, details=dict(details)))

    def _carry_stereo_into_output(
        self,
        state: RunState,
        candidate: Dict[str, Any],
        output: Optional[Dict[str, Any]],
        *,
        retry_index: int = 0,
    ) -> None:
        """Restore stereo descriptors the model dropped from atoms the step does not
        touch (``core/stereo_carry.carry_stereo``), in place, when
        ``stereo_carry_enabled`` is set. Unverified runs only.

        A defined element that ends up undefined is reported as ``stereo_dropped``
        whether or not the repair is enabled; a step is never failed here."""
        if state.mode != "unverified":
            return
        repair_enabled = bool(getattr(state.run_config, "stereo_carry_enabled", False))
        if not output:
            return
        current = [str(x) for x in output.get("current_state") or []]
        resulting = [str(x) for x in output.get("resulting_state") or []]
        if not current or not resulting:
            return
        try:
            from .stereo_carry import carry_stereo, stereo_counts

            before = stereo_counts(current)
            if not before["defined"]:
                return
            proposed = stereo_counts(resulting)
            repair = carry_stereo(current, resulting) if repair_enabled and proposed["undefined"] else None
            base = {
                "attempt": state.step_index + 1,
                "retry_index": retry_index,
                "candidate_rank": candidate.get("rank"),
                "candidate_id": candidate.get("candidate_id"),
            }
            if repair:
                output["resulting_state"] = list(repair["resulting_state"])
                output["stereo_carried"] = list(repair["restored"])
                output.setdefault("resulting_state_as_proposed", resulting)
                # A product drawn without its stereo did not match a stereo-defined
                # target; with the descriptors back it may.
                if state.run_input.products and not output.get("contains_target_product"):
                    from mechanistic_agent.smiles_utils import assess_target_product_state

                    target_state = assess_target_product_state(
                        current_state=current,
                        resulting_state=list(repair["resulting_state"]),
                        target_products=list(state.run_input.products),
                        starting_materials=list(state.run_input.starting_materials or []),
                        allowed_extra_species=list(getattr(state, "allowed_extra_species", None) or []),
                    )
                    if target_state.get("contains_target_product"):
                        output["contains_target_product"] = True
                self.store.append_event(
                    state.run_id,
                    "stereo_carried",
                    {
                        **base,
                        "restored": list(repair["restored"]),
                        "resulting_state_as_proposed": resulting,
                        "resulting_state": list(repair["resulting_state"]),
                        "contains_target_product": bool(output.get("contains_target_product")),
                    },
                    step_name="mechanism_synthesis",
                )
            after = stereo_counts([str(x) for x in output.get("resulting_state") or []])
            output.pop("stereo_flattened", None)
            if before["defined"] >= 2 and after["defined"] == 0 and after["undefined"] >= 2:
                # Every descriptor is gone while the centres are still there: the
                # result was drawn flat (``_notation_checks`` sends it back once).
                output["stereo_flattened"] = {"before": before, "after": after}
            if after["defined"] < before["defined"] and after["undefined"] > before["undefined"]:
                self.store.append_event(
                    state.run_id,
                    "stereo_dropped",
                    {**base, "level": "warning", "before": before, "after": after},
                    step_name="mechanism_synthesis",
                )
        except Exception:  # noqa: BLE001 - a bookkeeping repair must never break a step
            return

    def _carry_into_output(
        self,
        state: RunState,
        candidate: Dict[str, Any],
        output: Optional[Dict[str, Any]],
        *,
        retry_index: int = 0,
        after_rescue: bool = False,
    ) -> Optional[List[str]]:
        """Run the spectator carry on a step output dict, in place.

        Also called on a rescued step (``after_rescue``): the rescue adds the
        reagent the SMIRKS needs, so only then are all SMIRKS reactants in the
        current state and the carry can restore what the model dropped.
        """
        if state.mode != "unverified" or not state.run_config.spectator_carry_enabled:
            return None
        if not output:
            return None
        smirks = str(output.get("reaction_smirks") or candidate.get("reaction_smirks") or "")
        current = [str(x) for x in output.get("current_state") or []]
        resulting = [str(x) for x in output.get("resulting_state") or []]
        if not smirks or not current or not resulting:
            return None
        from .spectators import carry_spectators

        try:
            repair = carry_spectators(current, resulting, smirks)
        except Exception:  # noqa: BLE001 - a bookkeeping repair must never break a step
            return None
        if not repair:
            return None
        carried = list(repair["carried"])
        output["resulting_state"] = list(repair["resulting_state"])
        output["spectators_carried"] = [str(x) for x in output.get("spectators_carried") or []] + carried
        output.setdefault("resulting_state_as_proposed", resulting)
        self.store.append_event(
            state.run_id,
            "spectators_carried",
            {
                "attempt": state.step_index + 1,
                "retry_index": retry_index,
                "candidate_rank": candidate.get("rank"),
                "candidate_id": candidate.get("candidate_id"),
                "carried": carried,
                "resulting_state_as_proposed": resulting,
                "resulting_state": list(repair["resulting_state"]),
                "after_rescue": bool(after_rescue),
            },
            step_name="mechanism_synthesis",
        )
        return carried

    @staticmethod
    def _configure_decision_policy(state: RunState, harness: Optional[HarnessConfig]) -> None:
        """Copy ``decision_policy`` and ``jev`` from the harness onto the run state (PRD §17)."""
        cfg = harness if harness is not None else HarnessConfig()
        state.decision_policy = copy.deepcopy(cfg.decision_policy)
        state.jev_config = copy.deepcopy(cfg.jev)

    @staticmethod
    def _example_reaction_type_bypass(state: RunState) -> Tuple[bool, str]:
        """Whether the curated example_id reaction-type shortcut may run, and why."""
        from mechanistic_agent.decisions.policies import resolve_example_bypass

        return resolve_example_bypass(
            run_value=state.run_config.example_reaction_type_bypass,
            policy=state.decision_policy,
        )

    @staticmethod
    def _configure_loop_state_mapping(state: RunState, harness: Optional[HarnessConfig]) -> None:
        """Copy the persistent-identity harness flags onto the run state (PRD §9)."""
        cfg = harness if harness is not None else HarnessConfig()
        state.loop_state_mapping = normalize_loop_state_mapping(getattr(cfg, "loop_state_mapping", "stripped"))
        state.record_smirks_state_agreement = bool(getattr(cfg, "record_smirks_state_agreement", True))

    def _record_smirks_state_agreement(
        self,
        state: RunState,
        candidate: BranchCandidate,
        previous_state: List[str],
    ) -> None:
        """Execute the chosen candidate on the mapped loop state and record the
        SMIRKS-vs-stated-state agreement in its validation summary.

        Recording only: acceptance, retries and branching are unaffected, and
        any executor error is captured in the record instead of raised.
        """
        if not (state.record_smirks_state_agreement or state.loop_state_mapping == "mapped"):
            return
        resulting = candidate.resulting_state
        if not isinstance(resulting, list) or not resulting:
            return
        mechanism_output = candidate.mechanism_output or {}
        intermediate_output = candidate.intermediate_output or {}
        reaction_smirks = str(
            mechanism_output.get("reaction_smirks") or intermediate_output.get("reaction_smirks") or ""
        ).strip()
        electron_pushes = mechanism_output.get("electron_pushes") or intermediate_output.get("electron_pushes")
        try:
            from .mapped_state import advance_mapped_loop_state

            snapshot, record = advance_mapped_loop_state(
                state.mapped_loop_state,
                previous_state=previous_state,
                stated_resulting_state=[str(s) for s in resulting],
                reaction_smirks=reaction_smirks or None,
                electron_pushes=electron_pushes,
                history=state.mapped_state_history,
                step_index=state.step_index,
                seed_species=state.mapped_seed_species if state.step_index == 0 else None,
            )
            state.mapped_loop_state = snapshot
        except Exception as exc:  # pragma: no cover - defensive, never blocks a step
            state.mapped_loop_state = None
            record = {
                "smirks_state_agreement": None,
                "executed": False,
                "failure_category": "executor_exception",
                "error": f"{type(exc).__name__}: {exc}",
                "blocking": False,
            }
        record["loop_state_mapping"] = state.loop_state_mapping
        summary = dict(candidate.validation_summary or {})
        summary["smirks_state_agreement"] = record
        candidate.validation_summary = summary

    @staticmethod
    def _atom_identity_payload(state: RunState, candidate: BranchCandidate) -> Optional[Dict[str, Any]]:
        """``atom_identity.v1`` for an accepted step (Observatory PRD §11).

        Built from the mapped loop state advanced by ``_record_smirks_state_agreement``
        (persistent ids, map numbers, elements) plus that record's identity
        counters. ``identity_source`` is ``persistent`` only when the loop itself
        runs on the mapped state; in the default ``stripped`` mode the ids are
        derived by re-executing the accepted candidate, so per-step candidate
        map numbers (``a<map>`` in ReactionFocus) are not guaranteed to match.
        Returns ``None`` when no mapped state is available (legacy / failure).
        """
        snapshot = getattr(state, "mapped_loop_state", None)
        if not isinstance(snapshot, dict):
            return None
        record = (candidate.validation_summary or {}).get("smirks_state_agreement")
        record = record if isinstance(record, dict) else {}
        atoms: List[Dict[str, Any]] = []
        for raw in snapshot.get("records") or []:
            if not isinstance(raw, dict):
                continue
            try:
                atoms.append({
                    "pid": int(raw.get("pid")),
                    "map_number": int(raw.get("map_number")),
                    "element": str(raw.get("element") or ""),
                    "component": int(raw.get("component", 0) or 0),
                })
            except (TypeError, ValueError):
                continue
        return {
            "schema_version": "atom_identity.v1",
            "identity_source": "persistent" if getattr(state, "loop_state_mapping", "stripped") == "mapped" else "derived",
            "mapped_species": [str(x) for x in (snapshot.get("species") or [])],
            "atoms": atoms,
            "preserved_id_count": record.get("preserved_id_count"),
            "new_ids": [int(x) for x in (record.get("new_ids") or []) if isinstance(x, (int, float, str)) and str(x).lstrip("-").isdigit()],
            "lost_ids": [int(x) for x in (record.get("lost_ids") or []) if isinstance(x, (int, float, str)) and str(x).lstrip("-").isdigit()],
            "identity_resynced": bool(record.get("identity_resynced")) if record else None,
            "smirks_state_agreement": record.get("smirks_state_agreement"),
            "executed": record.get("executed"),
        }

    def _apply_candidate(
        self,
        state: RunState,
        candidate: BranchCandidate,
        *,
        resume_state_kind: str = "accepted_step",
        backtrack_note: Optional[str] = None,
    ) -> None:
        """Apply a validated candidate to the run state."""
        if resume_state_kind == "backtrack" and isinstance(state.conversation_thread, ConversationThread):
            # The alternative came from the proposal for step bp+1: keep that exchange, drop the dead end.
            dropped = state.conversation_thread.fork_to_step(state.step_index + 1)
            self.store.append_event(
                state.run_id,
                "thread_forked",
                {"to_step": state.step_index + 1, "dropped_turns": dropped, "reason": "backtrack"},
                step_name="mechanism_synthesis",
            )
        previous_state = list(state.current_state)
        self._record_smirks_state_agreement(state, candidate, previous_state)
        resulting = candidate.resulting_state
        if isinstance(resulting, list) and resulting:
            state.current_state = [str(s) for s in resulting]
        if candidate.intermediate_smiles and candidate.intermediate_smiles not in state.previous_intermediates:
            state.previous_intermediates.append(candidate.intermediate_smiles)
        state.step_index += 1

        guidance = state.template_guidance_state
        if guidance is not None:
            guidance.completed_steps_count = max(0, int(guidance.completed_steps_count or 0)) + 1
            if guidance.mode in {"active", "weak"}:
                alignment = str(
                    (candidate.intermediate_output or {}).get("template_alignment") or "unknown"
                ).strip() or "unknown"
                reason = str(
                    (candidate.intermediate_output or {}).get("template_alignment_reason") or ""
                ).strip()
                guidance.alignment_history.append(
                    {
                        "step_index": state.step_index,
                        "alignment": alignment,
                        "reason": reason,
                    }
                )
                if alignment in {"aligned", "partial"}:
                    next_index = guidance.current_template_step_index + 1
                    max_steps = int(guidance.suitable_step_count or 0)
                    guidance.current_template_step_index = (
                        min(next_index, max_steps) if max_steps > 0 else next_index
                    )
                disable_window = max(1, int(state.run_config.reaction_template_disable_step_window or 3))
                disable_consecutive = max(
                    1, int(state.run_config.reaction_template_disable_consecutive_mismatch or 2)
                )
                recent = guidance.alignment_history[-disable_consecutive:]
                if (
                    state.step_index <= disable_window
                    and len(recent) >= disable_consecutive
                    and all(item.get("alignment") == "not_aligned" for item in recent)
                ):
                    guidance.mode = "disabled"
                    guidance.disable_reason = "early_consecutive_template_mismatch"
            self._emit_template_guidance_state(state)

        soft_advance = bool(
            (candidate.validation_summary or {}).get("soft_advance")
            or (candidate.mechanism_output or {}).get("soft_advance")
        )
        if soft_advance:
            acceptance_kind = "soft_advance"
        elif resume_state_kind == "backtrack":
            acceptance_kind = "backtrack_alternative"
        else:
            acceptance_kind = "validated"
        proton_transfer = self._proton_transfer_info(
            state,
            previous_state,
            list(state.current_state),
            (candidate.mechanism_output or {}).get("reaction_smirks"),
        )
        self.store.append_event(
            state.run_id,
            "mechanism_step_accepted",
            {
                "step_index": state.step_index,
                "candidate_rank": candidate.rank,
                "candidate_id": candidate.candidate_id,
                "acceptance_kind": acceptance_kind,
                "atom_identity": self._atom_identity_payload(state, candidate),
                "current_state": previous_state,
                "resulting_state": list(state.current_state),
                "predicted_intermediate": candidate.intermediate_smiles,
                "contains_target_product": bool((candidate.mechanism_output or {}).get("contains_target_product")),
                "validation_summary": dict(candidate.validation_summary or {}),
                "reaction_smirks": (candidate.mechanism_output or {}).get("reaction_smirks"),
                "electron_pushes": list((candidate.mechanism_output or {}).get("electron_pushes") or []),
                "rescue_additions": dict((candidate.mechanism_output or {}).get("rescue_additions") or {}),
                "balance_flag": self._balance_flag_for_candidate(candidate),
                "excess_reagent_reconciled": self._excess_reagent_for_candidate(candidate),
                "proton_transfer_mode": (proton_transfer or {}).get("mode"),
                "proton_transfer": proton_transfer,
            },
            step_name="mechanism_synthesis",
        )
        self._trace(
            state,
            (
                f"ACCEPT rank={candidate.rank} intermediate={self._short_text(candidate.intermediate_smiles, 64) or 'n/a'} "
                f"resulting={self._short_smiles_list(state.current_state)}"
            ),
            step_name="mechanism_synthesis",
            attempt=state.step_index,
            retry_index=0,
        )
        _scratchpad_step_accepted(
            self._scratchpad_root(),
            state.run_id,
            step_index=state.step_index,
            intermediate_smiles=candidate.intermediate_smiles,
            resulting_state=list(state.current_state),
            candidate_rank=candidate.rank,
        )
        self._thread_on_accept(state, candidate, backtrack_note=backtrack_note)
        self._persist_resume_state(state, resume_state_kind)

    def _collect_failed_path_steps(self, state: RunState, from_step_index: int) -> List[Dict[str, Any]]:
        """Gather mechanism step outputs from the DB for steps after *from_step_index*."""
        outputs = self.store.list_step_outputs(state.run_id)
        steps: List[Dict[str, Any]] = []
        for row in outputs:
            if row.get("step_name") != "mechanism_synthesis":
                continue
            attempt = int(row.get("attempt") or 0)
            if attempt > from_step_index:
                steps.append({
                    "attempt": attempt,
                    "output": row.get("output"),
                    "validation": row.get("validation"),
                })
        return steps

    def _take_alternative(self, state: RunState) -> Optional[int]:
        """Revert to the most recent branch point with an untried alternative.

        Records the current failed path for the UI, reverts ``current_state``,
        ``previous_intermediates`` and ``step_index`` to the branch point snapshot
        (a clean slate), and queues the alternative in
        ``state.pending_resume_candidate`` with its note in ``pending_resume_meta``.
        Returns the branch step index, or ``None`` when no alternative remains.
        """
        for i in range(len(state.branch_points) - 1, -1, -1):
            bp = state.branch_points[i]
            if bp.exhausted or not bp.alternatives:
                continue

            # Record the failed path for UI display
            failed_steps = self._collect_failed_path_steps(state, bp.step_index)
            chosen_rank = bp.chosen_candidate.rank if bp.chosen_candidate else -1
            state.failed_paths.append(FailedPath(
                branch_step_index=bp.step_index,
                candidate_rank=chosen_rank,
                steps_taken=failed_steps,
                failure_reason="validation_retry_exhausted",
            ))

            self.store.append_event(
                state.run_id,
                "failed_path_recorded",
                {
                    "branch_step_index": bp.step_index,
                    "candidate_rank": chosen_rank,
                    "candidate_id": bp.chosen_candidate.candidate_id if bp.chosen_candidate else None,
                    "steps_in_path": len(failed_steps),
                },
            )
            _scratchpad_failed_path(
                self._scratchpad_root(),
                state.run_id,
                branch_step_index=bp.step_index,
                candidate_rank=chosen_rank,
                steps_taken=len(failed_steps),
                reason="validation_retry_exhausted",
            )

            # Pop the next alternative
            next_alt = bp.alternatives.pop(0)
            if not bp.alternatives:
                bp.exhausted = True

            # CLEAN SLATE: revert state to the snapshot at this branch point
            dead_end_step = max(
                [bp.step_index + 1, state.step_index + 1, *[int(s.get("attempt") or 0) for s in failed_steps]]
            )
            state.current_state = list(bp.current_state)
            state.previous_intermediates = list(bp.previous_intermediates)
            state.step_index = bp.step_index
            if bp.template_guidance_snapshot is not None:
                state.template_guidance_state = TemplateGuidanceState.from_dict(
                    bp.template_guidance_snapshot
                )
                self._emit_template_guidance_state(state)

            # Remove branch points created after this one (belong to failed path)
            state.branch_points = state.branch_points[: i + 1]

            # Update the chosen candidate at this branch point
            bp.chosen_candidate = next_alt

            state.pending_resume_candidate = next_alt
            state.pending_resume_meta = {
                "note": (
                    f"Backtracked: the path through your rank {chosen_rank} candidate for step "
                    f"{bp.step_index + 1} dead-ended at step {dead_end_step} (validation retries exhausted)."
                ),
                "remaining_alternatives": len(bp.alternatives),
                "failed_path_steps": len(failed_steps),
            }
            return bp.step_index

        return None

    def _apply_taken_alternative(self, state: RunState) -> BranchCandidate:
        """Apply the alternative queued by ``_take_alternative``.

        The ``backtrack`` event goes out before the acceptance so that readers
        drop the dead-end steps first and then see the alternative accepted."""
        next_alt = state.pending_resume_candidate
        meta = dict(state.pending_resume_meta or {})
        state.pending_resume_candidate = None
        state.pending_resume_meta = None
        assert next_alt is not None
        reverted_to = state.step_index
        self.store.append_event(
            state.run_id,
            "backtrack",
            {
                "reverted_to_step": reverted_to,
                "alternative_rank": next_alt.rank,
                "candidate_id": next_alt.candidate_id,
                "intermediate": next_alt.intermediate_smiles,
                "remaining_alternatives": int(meta.get("remaining_alternatives") or 0),
            },
        )
        self._apply_candidate(
            state,
            next_alt,
            resume_state_kind="backtrack",
            backtrack_note=meta.get("note"),
        )
        self._trace(
            state,
            (
                f"BACKTRACK reverted_to_step={reverted_to} "
                f"alt_rank={next_alt.rank} "
                f"intermediate={self._short_text(next_alt.intermediate_smiles, 64) or 'n/a'} "
                f"remaining_alternatives={int(meta.get('remaining_alternatives') or 0)}"
            ),
            step_name="mechanism_synthesis",
            attempt=reverted_to + 1,
            retry_index=0,
        )
        _scratchpad_backtrack(
            self._scratchpad_root(),
            state.run_id,
            reverted_to_step=reverted_to,
            alternative_rank=next_alt.rank,
            failed_path_steps=int(meta.get("failed_path_steps") or 0),
            failure_reason="validation_retry_exhausted",
        )
        return next_alt

    def _backtrack(self, state: RunState) -> bool:
        """Revert to the most recent branch point with untried alternatives and
        apply the next one. Returns ``False`` if no options remain."""
        if self._take_alternative(state) is None:
            return False
        self._apply_taken_alternative(state)
        return True

    # ------------------------------------------------------------------
    # Second path (RunConfig.unattended): nobody resumes a paused eval, bridge or
    # embedded run, so a dead end takes a stored alternative, then restarts the
    # path from the start of the loop, and at the end keeps the better path.
    # ------------------------------------------------------------------

    _GRADE_ORDER = {"exact": 3, "reconciled": 2, "approximate": 1}

    def _all_events(self, run_id: str) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        after_seq = 0
        while True:
            batch = self.store.list_events(run_id, after_seq=after_seq, limit=500)
            events.extend(batch)
            if len(batch) < 500:
                break
            after_seq = int(batch[-1].get("seq") or after_seq)
        return events

    def _path_record(self, state: RunState, *, completed: bool) -> Dict[str, Any]:
        """The path the run is on now: its accepted-step payloads and audit summary."""
        from mechanistic_agent.core.mechanism_audit import (
            audit_mechanism,
            chosen_path_from_events,
            step_for_audit,
        )

        payloads = chosen_path_from_events(self._all_events(state.run_id))
        audit: Dict[str, Any] = {}
        if payloads:
            try:
                audit = audit_mechanism(
                    starting=[str(item) for item in state.run_input.starting_materials or []],
                    targets=[str(item) for item in state.run_input.products or []],
                    steps=[step_for_audit(p) for p in payloads],
                    reagent_pool=self._balance_reagent_pool(state),
                    declared_catalysts=list(state.run_input.catalysts or []),
                    path_complete=completed,
                )
            except Exception:  # noqa: BLE001 - a comparison aid must never break the run
                audit = {}
        return {
            "payloads": payloads,
            "completed": bool(completed),
            "grade": str(audit.get("grade") or ""),
            "balanced": bool(audit.get("balanced")),
            "net_left": audit.get("net_left") or {},
            "net_right": audit.get("net_right") or {},
            "flagged": sum(1 for p in payloads if p.get("balance_flag")),
            "steps": len(payloads),
            "current_state": list(state.current_state),
            "previous_intermediates": list(state.previous_intermediates),
            "step_index": int(state.step_index),
        }

    @classmethod
    def _path_rank(cls, record: Mapping[str, Any]) -> Tuple[int, int, int, int]:
        """Higher is better. A finished path beats an unfinished one; finished
        paths compare by audit grade, then fewer flagged steps, then fewer steps;
        unfinished ones by how far they got, then fewer flagged steps."""
        flagged = int(record.get("flagged") or 0)
        steps = int(record.get("steps") or 0)
        if record.get("completed"):
            return (1, cls._GRADE_ORDER.get(str(record.get("grade") or ""), 0), -flagged, -steps)
        return (0, steps, -flagged, 0)

    @staticmethod
    def _path_summary(record: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "completed": bool(record.get("completed")),
            "grade": record.get("grade") or None,
            "balanced": bool(record.get("balanced")),
            "steps": int(record.get("steps") or 0),
            "flagged": int(record.get("flagged") or 0),
        }

    @staticmethod
    def _restart_note(
        record: Mapping[str, Any], *, reason: str, fork_step: int, dead_end_step: int, failed_checks: Sequence[str]
    ) -> str:
        payloads = list(record.get("payloads") or [])
        first = next((p for p in payloads if int(p.get("step_index") or 0) == fork_step + 1), {})
        first_step = str(first.get("reaction_smirks") or first.get("predicted_intermediate") or "").split(" |", 1)[0]
        if reason == "poor_audit":

            def _side(counts: Any) -> str:
                items = dict(counts or {})
                return ", ".join(f"{n} x {s}" if int(n) > 1 else str(s) for s, n in sorted(items.items())) or "nothing"

            problem = (
                f"it finished after {int(record.get('steps') or 0)} steps, but its overall equation does not "
                f"balance (unaccounted on the reactant side: {_side(record.get('net_left'))}; on the product "
                f"side: {_side(record.get('net_right'))})"
            )
        else:
            checks = ", ".join(str(c) for c in failed_checks if str(c).strip())
            problem = (
                f"after {max(0, dead_end_step - 1 - fork_step)} accepted steps, no step {dead_end_step} passed "
                f"the checks" + (f" (failed: {checks})" if checks else "")
            )
        note = f"NEW ATTEMPT - the previous path from this state was abandoned: {problem}."
        if first_step:
            note += f" That path began with: {first_step[:300]}."
        note += (
            " You are back at the state shown above. Reconsider the route as a whole and, where another "
            f"step {fork_step + 1} is chemically reasonable, start differently."
        )
        return note

    def _restart_path(
        self,
        state: RunState,
        ctx: "_LoopContext",
        *,
        reason: str,
        failed_checks: Sequence[str] = (),
        record: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Abandon the current path and return to the state the loop started from."""
        entry = ctx.entry
        fork_step = int(entry["step_index"])
        dead_end_step = state.step_index + 1
        if record is None:
            record = self._path_record(state, completed=False)
        if state.best_path is None or self._path_rank(record) > self._path_rank(state.best_path):
            state.best_path = record
        steps_abandoned = max(0, state.step_index - fork_step)
        first = next(
            (p for p in record["payloads"] if int(p.get("step_index") or 0) == fork_step + 1), {}
        )
        failed_steps = self._collect_failed_path_steps(state, fork_step)
        first_rank = int(first.get("candidate_rank") or -1)
        state.failed_paths.append(FailedPath(
            branch_step_index=fork_step,
            candidate_rank=first_rank,
            steps_taken=failed_steps,
            failure_reason=f"path_restart:{reason}",
        ))
        self.store.append_event(
            state.run_id,
            "failed_path_recorded",
            {
                "branch_step_index": fork_step,
                "candidate_rank": first_rank,
                "candidate_id": first.get("candidate_id"),
                "steps_in_path": steps_abandoned,
                "reason": f"path_restart:{reason}",
            },
        )

        state.current_state = list(entry["current_state"])
        state.previous_intermediates = list(entry["previous_intermediates"])
        state.step_index = fork_step
        state.declared_complete = False
        state.pending_resume_candidate = None
        state.pending_resume_meta = None
        if entry.get("template_guidance") is not None:
            state.template_guidance_state = TemplateGuidanceState.from_dict(entry["template_guidance"])
            self._emit_template_guidance_state(state)
        state.branch_points = [bp for bp in state.branch_points if bp.step_index < fork_step]
        if isinstance(state.conversation_thread, ConversationThread):
            dropped = state.conversation_thread.fork_to_step(fork_step)
            self.store.append_event(
                state.run_id,
                "thread_forked",
                {"to_step": fork_step, "dropped_turns": dropped, "reason": "path_restart"},
                step_name="mechanism_step_proposal",
            )

        state.path_restarts += 1
        ctx.forget_after(fork_step)
        note = self._restart_note(
            record, reason=reason, fork_step=fork_step, dead_end_step=dead_end_step, failed_checks=failed_checks
        )
        ctx.restart_notes[fork_step + 1] = note
        ctx.reset_clock = True
        self.store.append_event(
            state.run_id,
            "path_restarted",
            {
                "from_step": fork_step,
                "reason": reason,
                "restart_count": state.path_restarts,
                "max_path_restarts": int(state.run_config.max_path_restarts),
                "dead_end_step": dead_end_step,
                "steps_abandoned": steps_abandoned,
                "failed_checks": [str(c) for c in failed_checks],
                "abandoned_path": self._path_summary(record),
                "note": note,
            },
            step_name="mechanism_synthesis",
        )
        self._trace(
            state,
            f"PATH_RESTART from_step={fork_step} reason={reason} restart={state.path_restarts} "
            f"abandoned_steps={steps_abandoned}",
            step_name="mechanism_synthesis",
            attempt=fork_step + 1,
            retry_index=0,
        )

    def _second_path_enabled(self, state: RunState) -> bool:
        return bool(getattr(state.run_config, "unattended", False)) and state.mode == "unverified"

    def _restart_available(self, state: RunState, ctx: "_LoopContext") -> bool:
        return (
            state.path_restarts < max(0, int(state.run_config.max_path_restarts))
            and state.step_index > int(ctx.entry["step_index"])
        )

    def _last_resort_candidate(
        self,
        state: RunState,
        ctx: "_LoopContext",
        candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]],
    ) -> Optional[BranchCandidate]:
        """The flagged advance an unattended run takes when nothing else is left.

        Every candidate failed, the reproposals are spent, no stored alternative
        remains and the path cannot be restarted. A candidate whose only failed check
        is atom balance (bond/electron and state progress pass) is then accepted as a
        flagged step whatever ``balance_mode`` says, so the path can finish and the
        audit can settle or report the flag. At most ``max_last_resort_advances`` per
        path; any other failure still ends the run."""
        if not self._second_path_enabled(state) or state.stop_requested:
            return None
        limit = max(0, int(getattr(state.run_config, "max_last_resort_advances", 0) or 0))
        if len(ctx.last_resort_steps) >= limit:
            return None
        if self._peek_next_alternative(state) is not None or self._restart_available(state, ctx):
            return None
        candidate = self._best_balance_pending_candidate(candidate_attempts=candidate_attempts, proton_only=False)
        if candidate is None:
            return None
        candidate.mechanism_output["soft_advance_last_resort"] = True
        ctx.last_resort_steps[state.step_index + 1] = True
        return candidate

    def _second_path(
        self,
        state: RunState,
        ctx: "_LoopContext",
        *,
        reason: str,
        failed_checks: Sequence[str] = (),
    ) -> str:
        """What an unattended run does at a dead end, before it fails or pauses.

        ``"continue"``: a stored alternative was queued or the path was restarted,
        and the loop goes on. ``"finish"``: no attempt is left and an earlier path
        that had finished was restored as the run's result. ``""``: nothing more to
        try (an earlier unfinished path that got further has been restored as the
        result); the caller ends the run as it did before."""
        if not self._second_path_enabled(state) or state.stop_requested:
            return ""
        try:
            fork = self._take_alternative(state)
            if fork is not None:
                ctx.forget_after(fork)
                return "continue"
            if self._restart_available(state, ctx):
                self._restart_path(state, ctx, reason=reason, failed_checks=failed_checks)
                return "continue"
            return "finish" if self._settle_paths(state, completed=False) == "finish" else ""
        except Exception as exc:  # noqa: BLE001 - never worse than the old dead end
            self.store.append_event(
                state.run_id,
                "second_path_error",
                {"reason": reason, "error": f"{type(exc).__name__}: {exc}", "step_index": state.step_index + 1},
                step_name="mechanism_synthesis",
            )
            return ""

    def _restart_on_poor_audit(self, state: RunState, ctx: "_LoopContext") -> bool:
        """Opt-in (``restart_on_poor_audit``): a path the model declared finished whose
        overall equation does not balance (products hidden, so nothing else tells a
        wrong route from a right one) gets one restart; the better of the two paths
        is kept at the end."""
        if not (
            self._second_path_enabled(state)
            and state.run_config.hide_products
            and getattr(state.run_config, "restart_on_poor_audit", False)
        ):
            return False
        if state.path_restarts >= max(0, int(state.run_config.max_path_restarts)):
            return False
        if state.step_index <= int(ctx.entry["step_index"]):
            return False
        try:
            record = self._path_record(state, completed=True)
            if record["grade"] != "approximate" or record["balanced"]:
                return False
            self._restart_path(state, ctx, reason="poor_audit", record=record)
            return True
        except Exception as exc:  # noqa: BLE001
            self.store.append_event(
                state.run_id,
                "second_path_error",
                {"reason": "poor_audit", "error": f"{type(exc).__name__}: {exc}", "step_index": state.step_index},
                step_name="mechanism_synthesis",
            )
            return False

    def _settle_paths(self, state: RunState, *, completed: bool) -> str:
        """Keep the better of the current path and the best earlier one.

        When the earlier path wins, its accepted steps are written to the log again
        (``restored: true``) so that every reader of the log (audit, scoring,
        observatory) sees it as the final path, and the run state is put back on
        it. Returns ``"finish"`` when a finished earlier path was restored,
        ``"restored"`` for an unfinished one, ``""`` when the current path stays."""
        best = state.best_path
        if not best:
            return ""
        state.best_path = None
        current = self._path_record(state, completed=completed)
        keep_earlier = self._path_rank(best) > self._path_rank(current)
        self.store.append_event(
            state.run_id,
            "path_selected",
            {
                "kept": "earlier" if keep_earlier else "latest",
                "earlier": self._path_summary(best),
                "latest": self._path_summary(current),
            },
            step_name="mechanism_synthesis",
        )
        if not keep_earlier:
            return ""
        latest_first = next(iter(current["payloads"]), {})
        self.store.append_event(
            state.run_id,
            "failed_path_recorded",
            {
                "branch_step_index": 0,
                "candidate_rank": int(latest_first.get("candidate_rank") or -1),
                "candidate_id": latest_first.get("candidate_id"),
                "steps_in_path": int(current["steps"]),
                "reason": "path_not_selected",
            },
        )
        # A re-acceptance at step k drops every later step, so writing the earlier
        # path's steps in order leaves exactly that path. With no steps to write
        # there is nothing to restore.
        for payload in best["payloads"]:
            self.store.append_event(
                state.run_id,
                "mechanism_step_accepted",
                {**payload, "restored": True},
                step_name="mechanism_synthesis",
            )
        state.current_state = list(best["current_state"])
        state.previous_intermediates = list(best["previous_intermediates"])
        state.step_index = int(best["step_index"])
        if best["completed"]:
            state.declared_complete = True
            self.store.append_event(
                state.run_id,
                "mechanism_declared_complete",
                {"step_index": state.step_index, "restored": True},
                step_name="completion_check",
            )
            return "finish"
        return "restored"

    def _peek_next_alternative(
        self, state: RunState
    ) -> Optional[Tuple["BranchPoint", "BranchCandidate"]]:
        """Return (branch_point, candidate) for the next viable alternative, or None."""
        for i in range(len(state.branch_points) - 1, -1, -1):
            bp = state.branch_points[i]
            if not bp.exhausted and bp.alternatives:
                return bp, bp.alternatives[0]
        return None

    def _pause_for_last_chance(
        self,
        state: RunState,
        bp: "BranchPoint",
        alt: "BranchCandidate",
        *,
        attempt: int,
    ) -> None:
        """Pause with the last viable alternative stored for resume.

        Records the current failed path, then pauses with reason='last_chance_backtrack'
        and the alternative candidate serialised into pause details for replay on resume.
        """
        failed_steps = self._collect_failed_path_steps(state, bp.step_index)
        chosen_rank = bp.chosen_candidate.rank if bp.chosen_candidate else -1
        state.failed_paths.append(FailedPath(
            branch_step_index=bp.step_index,
            candidate_rank=chosen_rank,
            steps_taken=failed_steps,
            failure_reason="validation_retry_exhausted",
        ))
        self.store.append_event(
            state.run_id,
            "failed_path_recorded",
            {
                "branch_step_index": bp.step_index,
                "candidate_rank": chosen_rank,
                "steps_in_path": len(failed_steps),
            },
        )

        pause_payload: Dict[str, Any] = {
            "reason": "last_chance_backtrack",
            "attempt": attempt,
            "has_alternative": True,
            "pending_alternative": {
                "rank": alt.rank,
                "intermediate_smiles": alt.intermediate_smiles,
                "intermediate_output": dict(alt.intermediate_output),
                "mechanism_output": dict(alt.mechanism_output),
                "resulting_state": list(alt.resulting_state),
            },
            "revert_to_step": bp.step_index,
            "revert_current_state": list(bp.current_state),
            "revert_previous_intermediates": list(bp.previous_intermediates),
            "revert_template_guidance_state": (
                dict(bp.template_guidance_snapshot)
                if isinstance(bp.template_guidance_snapshot, dict)
                else None
            ),
        }
        pause_id = self.store.create_run_pause(
            run_id=state.run_id,
            reason="last_chance_backtrack",
            details=pause_payload,
        )
        state.paused = True
        self.store.set_run_status(state.run_id, "paused")
        self.store.append_event(
            state.run_id,
            "mechanism_retry_exhausted",
            {**pause_payload, "pause_id": pause_id},
            step_name="mechanism_synthesis",
        )
        self.store.append_event(
            state.run_id,
            "run_paused",
            {
                "pause_id": pause_id,
                "reason": "last_chance_backtrack",
                "attempt": attempt,
                "has_alternative": True,
            },
            step_name="mechanism_synthesis",
        )
        raise _RunPaused()

    # ------------------------------------------------------------------
    # Topology-aware proposal strategies
    # ------------------------------------------------------------------

    def _propose_for_topology(
        self,
        state: RunState,
        harness: Optional[HarnessConfig],
        proposal_hints: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Dispatch proposal to the appropriate topology strategy.

        Returns (proposal_output, candidates) regardless of topology.
        """
        topology = state.run_config.coordination_topology
        profile = harness.get_topology_profile(topology) if harness else TopologyProfile()
        template_guidance = self._build_template_guidance_payload(state)
        constraint_guidance = self._build_proposal_constraint_guidance(state)
        if constraint_guidance and isinstance(constraint_guidance, dict):
            merged = dict(template_guidance or {})
            merged.update(constraint_guidance)
            template_guidance = merged
        if proposal_hints and isinstance(proposal_hints, dict):
            merged = dict(template_guidance or {})
            merged.update(proposal_hints)
            template_guidance = merged
        # Carried to IntermediateAgent, which pops it into the explicit
        # mapped_* arguments of propose_intermediates (never JSON-rendered).
        mapped_species_context = self._build_global_mapping_species_context(state)
        if mapped_species_context:
            merged = dict(template_guidance or {})
            merged[MAPPED_SPECIES_CONTEXT_KEY] = mapped_species_context
            template_guidance = merged

        # Inject condensed scratchpad summary so the LLM can avoid
        # repeating failed approaches without seeing full branch/backtrack detail.
        scratchpad_summary = read_scratchpad_summary(self._scratchpad_root(), state.run_id)
        if scratchpad_summary:
            merged = dict(template_guidance or {})
            merged["scratchpad_summary"] = scratchpad_summary
            template_guidance = merged

        self.store.append_event(
            state.run_id,
            "topology_dispatch",
            {
                "topology": topology,
                "agent_count": profile.agent_count,
                "max_candidates_per_agent": profile.max_candidates_per_agent,
                "peer_rounds": profile.peer_rounds,
                "aggregation_mode": profile.aggregation_mode,
            },
            step_name="mechanism_step_proposal",
        )

        if topology == "sas":
            return self._propose_sas(state, profile, template_guidance)
        elif topology == "independent_mas":
            return self._propose_independent(state, profile, template_guidance)
        elif topology == "decentralized_mas":
            return self._propose_decentralized(state, profile, template_guidance)
        else:  # centralized_mas (default / current behavior)
            return self._propose_centralized(state, profile, template_guidance)

    def _single_proposal_call(
        self,
        state: RunState,
        template_guidance: Optional[Dict[str, Any]],
        *,
        record: bool = True,
    ) -> Tuple[Optional["StepResult"], Dict[str, Any]]:
        """Execute one IntermediateAgent.run() call and optionally record it.

        With a conversation thread (threaded harness) and ``record=True`` the
        call continues the thread; parallel topologies stay stateless.
        """
        proposal_result = None
        proposal_output: Dict[str, Any] = {}
        if state.run_config.intermediate_prediction_enabled:
            if record:
                self._mark_step_started(
                    state,
                    step_name="mechanism_step_proposal",
                    tool_name="propose_mechanism_step",
                    attempt=state.step_index + 1,
                )
            thread = state.conversation_thread if record else None
            conversation = self._thread_conversation(state) if isinstance(thread, ConversationThread) else None
            try:
                if conversation is not None:
                    proposal_result = self.intermediate_agent.run(
                        state,
                        template_guidance=template_guidance,
                        conversation=conversation,
                    )
                else:
                    proposal_result = self.intermediate_agent.run(
                        state,
                        template_guidance=template_guidance,
                    )
            except TypeError:
                proposal_result = self.intermediate_agent.run(state)  # type: ignore[misc]
            if conversation is not None:
                proposal_result = self._thread_absorb_turn(state, proposal_result, template_guidance)
            proposal_result.attempt = state.step_index + 1
            if record:
                self._record_step(state, proposal_result)
            proposal_output = proposal_result.output if proposal_result else {}
        return proposal_result, proposal_output

    # ------------------------------------------------------------------
    # Conversation thread (loop_module.conversation_mode = "threaded")
    # ------------------------------------------------------------------

    def _thread_conversation(self, state: RunState) -> Dict[str, Any]:
        """Rewind to the last accepted step, compact if needed, build the turn request."""
        thread: ConversationThread = state.conversation_thread
        step = state.step_index + 1
        dropped = thread.fork_to_step(state.step_index)
        if dropped:
            self.store.append_event(
                state.run_id,
                "thread_forked",
                {"to_step": state.step_index, "dropped_turns": dropped, "reason": "reproposal"},
                step_name="mechanism_step_proposal",
            )
        if thread.should_compact():
            before = thread.char_size()
            if thread.compact():
                self.store.append_event(
                    state.run_id,
                    "thread_compacted",
                    {
                        "step": step,
                        "chars_before": before,
                        "chars_after": thread.char_size(),
                        "compacted_through": thread.compacted_through,
                    },
                    step_name="mechanism_step_proposal",
                )
        return {
            "prior_messages": thread.messages(),
            "turn_mode": "full" if thread.needs_full_prompt() else "delta",
            "preamble": thread.preamble(step),
            "last_guidance_sha": thread.last_guidance_sha(),
        }

    def _thread_absorb_turn(
        self,
        state: RunState,
        proposal_result: StepResult,
        template_guidance: Optional[Dict[str, Any]],
    ) -> StepResult:
        """Append the turn to the thread, or retry the step stateless when there is none."""
        thread: ConversationThread = state.conversation_thread
        step = state.step_index + 1
        output = proposal_result.output if isinstance(proposal_result.output, dict) else {}
        turn = output.pop("thread_turn", None)
        if isinstance(turn, dict) and turn.get("user") and turn.get("assistant"):
            thread.append_exchange(
                step,
                str(turn["user"]),
                str(turn["assistant"]),
                full=turn.get("mode") == "full",
                guidance_sha=str(turn.get("guidance_sha") or ""),
            )
            meta = {
                "step": step,
                "mode": turn.get("mode"),
                "prompt_chars": turn.get("prompt_chars"),
                "message_count": turn.get("message_count"),
                "thread_chars": thread.char_size(),
            }
            output["thread"] = meta
            self.store.append_event(state.run_id, "thread_turn_appended", meta, step_name="mechanism_step_proposal")
            return proposal_result
        self.store.append_event(
            state.run_id,
            "thread_fallback",
            {
                "step": step,
                "status": output.get("status"),
                "error": str(output.get("error") or "")[:500],
            },
            step_name="mechanism_step_proposal",
        )
        return self.intermediate_agent.run(state, template_guidance=template_guidance)

    @staticmethod
    def _short_list_text(values: List[str], limit: int = 600) -> str:
        text = json.dumps([str(v) for v in values])
        return text if len(text) <= limit else text[: limit - 1] + "…"

    def _thread_on_accept(
        self,
        state: RunState,
        candidate: BranchCandidate,
        *,
        backtrack_note: Optional[str] = None,
    ) -> None:
        thread = state.conversation_thread
        if not isinstance(thread, ConversationThread):
            return
        step = state.step_index
        smirks = str((candidate.mechanism_output or {}).get("reaction_smirks") or "")
        if len(smirks) > 300:
            smirks = smirks[:299] + "…"
        state_text = self._short_list_text(list(state.current_state))
        summary = (
            f"Step {step} (your rank {candidate.rank}): intermediate {candidate.intermediate_smiles or 'n/a'}; "
            f"SMIRKS {smirks or 'n/a'}; state after: {state_text}"
        )
        applied = (
            f"Your rank {candidate.rank} candidate for step {step} passed validation and was applied "
            f"(intermediate {candidate.intermediate_smiles or 'n/a'}). The current state is now {state_text}."
        )
        thread.on_accept(
            step,
            rank=candidate.rank,
            summary=summary,
            next_note=f"{backtrack_note} {applied}".strip() if backtrack_note else applied,
        )

    _PREVALIDATION_FIXES: Dict[str, str] = {
        "intermediate_degenerate_species": (
            "a bare ion or a one-heavy-atom molecule cannot be the focal intermediate; give the species "
            "that changes in this step and keep small by-products in resulting_state"
        ),
        "intermediate_disconnected_species": (
            "give one connected species as intermediate_smiles; list the others in resulting_state"
        ),
        "intermediate_smiles_invalid": "intermediate_smiles did not parse; rewrite it as valid SMILES",
        "resulting_state_invalid": "resulting_state must be a list of valid SMILES",
    }

    @classmethod
    def _prevalidation_rejection_notes(cls, rejected: Any, *, limit: int = 6) -> List[str]:
        """One line per candidate the proposal tool refused before validation.

        ``"<species>: <reason code> - <what to change>"``. Without it the model
        was told only that its proposal "had no executable candidates" and
        re-sent the same step every round.
        """
        notes: List[str] = []
        for item in list(rejected or [])[:limit]:
            if not isinstance(item, dict):
                continue
            error = item.get("validation_error") if isinstance(item.get("validation_error"), dict) else {}
            species = str(item.get("intermediate_smiles") or error.get("input") or "?").strip()
            if len(species) > 80:
                species = species[:79] + "…"
            reason = str(item.get("reason") or item.get("chemistry_error_code") or error.get("code") or "rejected")
            fix = cls._PREVALIDATION_FIXES.get(reason)
            if fix is None:
                message = str(error.get("message") or "").strip()
                if reason.startswith("reaction_smirks"):
                    fix = "reaction_smirks was not usable" + (f" ({message[:160]})" if message else "")
                    fix += "; map every atom that changes and keep both sides parseable"
                else:
                    fix = message[:200] or "rewrite this candidate"
            notes.append(f"{species}: {reason} - {fix}")
        return notes

    @staticmethod
    def _prevalidation_rejection_signature(rejected: Any) -> frozenset:
        """What a round's refused candidates were, to spot an identical next round."""
        from mechanistic_agent.species_identity import species_key

        signature = set()
        for item in list(rejected or []):
            if not isinstance(item, dict):
                continue
            error = item.get("validation_error") if isinstance(item.get("validation_error"), dict) else {}
            species = str(item.get("intermediate_smiles") or error.get("input") or "")
            reason = str(item.get("reason") or item.get("chemistry_error_code") or "")
            signature.add((species_key(species) or species, reason))
        return frozenset(signature)

    def _thread_record_failed_round(
        self,
        state: RunState,
        candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]],
        proposal_quality_summary: Dict[str, Any],
        rejected_candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Turn a rejected proposal round into avoid notes for the step's next turn."""
        thread = state.conversation_thread
        if not isinstance(thread, ConversationThread):
            return
        step = state.step_index + 1
        notes: List[str] = []
        for candidate, attempt in candidate_attempts:
            failed = list(attempt.get("failed_checks") or [])
            reason = ", ".join(str(c) for c in failed) or str(attempt.get("reason") or attempt.get("status") or "rejected")
            smirks = str(candidate.get("reaction_smirks") or "")
            label = candidate.get("intermediate_smiles") or "?"
            notes.append(f"{label}" + (f" via {smirks[:140]}" if smirks else "") + f" — failed: {reason}")
        prevalidation_notes = self._prevalidation_rejection_notes(rejected_candidates)
        if not candidate_attempts and prevalidation_notes:
            notes.extend(prevalidation_notes)
        elif not candidate_attempts:
            rejected = int(proposal_quality_summary.get("rejected_candidate_count") or 0)
            notes.append(
                "previous proposal had no executable candidates"
                + (f" ({rejected} rejected before validation)" if rejected else " (empty or unparseable)")
            )
        for note in notes:
            thread.add_avoid(step, note)

    @staticmethod
    def _aggregate_usage_cost_from_results(
        results: List[Tuple[int, Optional["StepResult"]]],
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, int]], Optional[Dict[str, float]]]:
        """Aggregate per-agent usage/cost metadata from proposal calls."""
        from mechanistic_agent.model_registry import update_cost_totals, update_usage_totals

        per_agent: List[Dict[str, Any]] = []
        usage_totals: Dict[str, int] = {}
        cost_totals: Dict[str, float] = {}
        for agent_idx, result in results:
            usage = result.token_usage if result else None
            cost = result.cost if result else None
            per_agent.append({"agent_idx": agent_idx, "usage": usage, "cost": cost})
            if isinstance(usage, dict):
                update_usage_totals(usage_totals, usage)
            if isinstance(cost, dict):
                update_cost_totals(cost_totals, cost)
        return per_agent, (usage_totals or None), (cost_totals or None)

    def _propose_sas(
        self,
        state: RunState,
        profile: TopologyProfile,
        template_guidance: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Single Agent System: one call, top-1 candidate only."""
        _, proposal_output = self._single_proposal_call(state, template_guidance)
        candidates = self._extract_candidates_from_proposal(proposal_output)
        # SAS: keep only the top-ranked candidate
        if candidates:
            candidates = candidates[:1]
        return proposal_output, candidates

    def _propose_centralized(
        self,
        state: RunState,
        profile: TopologyProfile,
        template_guidance: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Centralized MAS: current behavior extracted as-is."""
        _, proposal_output = self._single_proposal_call(state, template_guidance)
        candidates = self._extract_candidates_from_proposal(proposal_output)
        return proposal_output, candidates

    def _propose_independent(
        self,
        state: RunState,
        profile: TopologyProfile,
        template_guidance: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Independent MAS: N parallel calls, synthesis-only merge."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        agent_count = max(1, profile.agent_count)

        # Record step start once for the overall proposal
        self._mark_step_started(
            state,
            step_name="mechanism_step_proposal",
            tool_name="propose_mechanism_step",
            attempt=state.step_index + 1,
        )

        def _call_agent(agent_idx: int) -> Tuple[int, Optional["StepResult"]]:
            try:
                result = self.intermediate_agent.run(
                    state, template_guidance=template_guidance,
                )
            except TypeError:
                result = self.intermediate_agent.run(state)  # type: ignore[misc]
            if result is not None:
                result.attempt = state.step_index + 1
            return agent_idx, result

        results: List[Tuple[int, Optional["StepResult"]]] = []
        with ThreadPoolExecutor(max_workers=agent_count) as pool:
            futures = {pool.submit(model_context.carry_zero_data_retention(_call_agent), i): i for i in range(agent_count)}
            for f in as_completed(futures):
                results.append(f.result())

        results.sort(key=lambda r: r[0])

        # Merge candidate pools
        merged_candidates: List[Dict[str, Any]] = []
        first_output: Dict[str, Any] = {}
        for agent_idx, step_result in results:
            output = step_result.output if step_result else {}
            if not first_output:
                first_output = output
            self.store.append_event(
                state.run_id,
                "independent_agent_result",
                {"agent_idx": agent_idx, "candidate_count": len(self._extract_candidates_from_proposal(output))},
                step_name="mechanism_step_proposal",
            )
            for c in self._extract_candidates_from_proposal(output):
                c["source_agent"] = agent_idx
                merged_candidates.append(c)

        # Interleave by original rank then agent index
        merged_candidates.sort(key=lambda c: (c.get("rank", 99), c.get("source_agent", 0)))
        for i, c in enumerate(merged_candidates):
            c["rank"] = i + 1

        per_agent_usage_cost, aggregated_usage, aggregated_cost = self._aggregate_usage_cost_from_results(results)

        # Record a synthetic step result from the first agent's output
        if first_output:
            merged_output = dict(first_output)
            merged_output["candidates"] = merged_candidates
            merged_output["topology"] = "independent_mas"
            merged_output["agent_count"] = len(results)
            merged_output["agent_usage_cost"] = per_agent_usage_cost
            merged_output["aggregated_usage_cost"] = {
                "usage": aggregated_usage,
                "cost": aggregated_cost,
            }
            result_record = StepResult(
                step_name="mechanism_step_proposal",
                tool_name="propose_mechanism_step",
                output=merged_output,
                source="llm",
                attempt=state.step_index + 1,
                token_usage=aggregated_usage,
                cost=aggregated_cost,
            )
            self._record_step(state, result_record)
        else:
            merged_output = {
                "candidates": merged_candidates,
                "topology": "independent_mas",
                "agent_count": len(results),
                "agent_usage_cost": per_agent_usage_cost,
                "aggregated_usage_cost": {
                    "usage": aggregated_usage,
                    "cost": aggregated_cost,
                },
            }

        return merged_output, merged_candidates

    def _propose_decentralized(
        self,
        state: RunState,
        profile: TopologyProfile,
        template_guidance: Optional[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Decentralized MAS: N agents x D rounds with peer summaries, consensus merge."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        agent_count = max(1, profile.agent_count)
        rounds = max(1, profile.peer_rounds)

        self._mark_step_started(
            state,
            step_name="mechanism_step_proposal",
            tool_name="propose_mechanism_step",
            attempt=state.step_index + 1,
        )

        round_outputs: List[List[Dict[str, Any]]] = [[] for _ in range(agent_count)]
        all_results: List[Tuple[int, Optional["StepResult"], int]] = []
        first_output: Dict[str, Any] = {}

        for d in range(rounds):
            peer_summaries = self._build_peer_summaries(round_outputs, d) if d > 0 else None

            def _call(agent_idx: int, peer_ctx: Optional[List[List[Dict[str, Any]]]]) -> Tuple[int, Optional["StepResult"]]:
                tg = dict(template_guidance or {})
                if peer_ctx and agent_idx < len(peer_ctx):
                    tg["peer_proposals"] = peer_ctx[agent_idx]
                try:
                    result = self.intermediate_agent.run(state, template_guidance=tg)
                except TypeError:
                    result = self.intermediate_agent.run(state)  # type: ignore[misc]
                if result is not None:
                    result.attempt = state.step_index + 1
                return agent_idx, result

            round_results: List[Tuple[int, Optional["StepResult"]]] = []
            with ThreadPoolExecutor(max_workers=agent_count) as pool:
                futures = {
                    pool.submit(model_context.carry_zero_data_retention(_call), i, peer_summaries): i
                    for i in range(agent_count)
                }
                for f in as_completed(futures):
                    round_results.append(f.result())

            for agent_idx, step_result in round_results:
                output = step_result.output if step_result else {}
                if not first_output:
                    first_output = output
                all_results.append((agent_idx, step_result, d + 1))
                round_outputs[agent_idx] = self._extract_candidates_from_proposal(output)
                self.store.append_event(
                    state.run_id,
                    "independent_agent_result",
                    {"agent_idx": agent_idx, "round": d + 1, "candidate_count": len(round_outputs[agent_idx])},
                    step_name="mechanism_step_proposal",
                )

            self.store.append_event(
                state.run_id,
                "peer_round_complete",
                {"round": d + 1, "total_rounds": rounds, "agents": agent_count},
                step_name="mechanism_step_proposal",
            )

        # Consensus merge from final round
        merged = self._consensus_merge(round_outputs, profile)

        self.store.append_event(
            state.run_id,
            "consensus_merge_result",
            {"candidate_count": len(merged), "agents": agent_count, "rounds": rounds},
            step_name="mechanism_step_proposal",
        )

        # Record synthetic step result
        merged_output = dict(first_output) if first_output else {}
        merged_output["candidates"] = merged
        merged_output["topology"] = "decentralized_mas"
        merged_output["agent_count"] = agent_count
        merged_output["peer_rounds"] = rounds

        agg_input = [(agent_idx, result) for agent_idx, result, _ in all_results]
        per_agent_usage_cost, aggregated_usage, aggregated_cost = self._aggregate_usage_cost_from_results(agg_input)
        if all_results:
            # Round is included only in decentralized mode to disambiguate repeated agent indexes.
            for i, (_, _, round_idx) in enumerate(all_results):
                per_agent_usage_cost[i]["round"] = round_idx
        merged_output["agent_usage_cost"] = per_agent_usage_cost
        merged_output["aggregated_usage_cost"] = {
            "usage": aggregated_usage,
            "cost": aggregated_cost,
        }

        if first_output:
            result_record = StepResult(
                step_name="mechanism_step_proposal",
                tool_name="propose_mechanism_step",
                output=merged_output,
                source="llm",
                attempt=state.step_index + 1,
                token_usage=aggregated_usage,
                cost=aggregated_cost,
            )
            self._record_step(state, result_record)

        return merged_output, merged

    @staticmethod
    def _build_peer_summaries(
        round_outputs: List[List[Dict[str, Any]]],
        current_round: int,
    ) -> List[List[Dict[str, Any]]]:
        """Build per-agent peer context from other agents' prior-round candidates."""
        agent_count = len(round_outputs)
        summaries: List[List[Dict[str, Any]]] = []
        for agent_idx in range(agent_count):
            peer_items: List[Dict[str, Any]] = []
            for other_idx in range(agent_count):
                if other_idx == agent_idx:
                    continue
                for c in round_outputs[other_idx]:
                    peer_items.append({
                        "smiles": c.get("intermediate_smiles", ""),
                        "reaction": c.get("reaction_description", ""),
                        "rank": c.get("rank", 99),
                        "agent": other_idx,
                    })
            summaries.append(peer_items)
        return summaries

    @staticmethod
    def _consensus_merge(
        round_outputs: List[List[Dict[str, Any]]],
        profile: TopologyProfile,
    ) -> List[Dict[str, Any]]:
        """Merge final-round candidates with consensus bonus."""
        key_field = profile.consensus_key or "reaction_smirks"
        fallback_field = profile.consensus_fallback_key or "intermediate_smiles"

        # Collect all final-round candidates with source agent
        all_candidates: List[Dict[str, Any]] = []
        for agent_idx, candidates in enumerate(round_outputs):
            for c in candidates:
                entry = dict(c)
                entry["source_agent"] = agent_idx
                all_candidates.append(entry)

        if not all_candidates:
            return []

        # Group by consensus key
        from collections import Counter
        key_support: Counter = Counter()
        for c in all_candidates:
            consensus_val = str(c.get(key_field) or c.get(fallback_field) or "").strip()
            if consensus_val:
                key_support[consensus_val] += 1

        # Assign consensus bonus: candidates with 2+ agent support get lower rank
        for c in all_candidates:
            consensus_val = str(c.get(key_field) or c.get(fallback_field) or "").strip()
            support = key_support.get(consensus_val, 1)
            original_rank = c.get("rank", 99)
            # Consensus bonus: subtract 100 * (support - 1) so multi-agent consensus sorts first
            c["_sort_key"] = (-(support - 1), original_rank, c.get("source_agent", 0))

        all_candidates.sort(key=lambda c: c["_sort_key"])

        # De-duplicate by consensus key (keep first/best)
        seen_keys: set = set()
        merged: List[Dict[str, Any]] = []
        for c in all_candidates:
            consensus_val = str(c.get(key_field) or c.get(fallback_field) or "").strip()
            if consensus_val and consensus_val in seen_keys:
                continue
            if consensus_val:
                seen_keys.add(consensus_val)
            c.pop("_sort_key", None)
            c["rank"] = len(merged) + 1
            merged.append(c)

        return merged

    @staticmethod
    def _adaptive_enabled(state: RunState) -> bool:
        return str(state.run_config.adaptive_harness_mode or "off") == "conservative"

    @staticmethod
    def _adaptive_state(state: RunState) -> Dict[str, Any]:
        runtime = state.adaptive_runtime_state
        if not runtime:
            runtime.update(
                {
                    "mode": "standard",
                    "reason": None,
                    "activated_step": None,
                    "fallback_attempted_steps": [],
                    "failure_counts": {},
                }
            )
        return runtime

    def _activate_low_risk_mode(
        self,
        state: RunState,
        *,
        reason: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        runtime = self._adaptive_state(state)
        if runtime.get("mode") == "low_risk":
            return
        runtime["mode"] = "low_risk"
        runtime["reason"] = reason
        runtime["activated_step"] = state.step_index + 1
        state.run_config.coordination_topology = "sas"
        state.run_config.candidate_rescue_enabled = False
        if state.template_guidance_state is not None:
            state.template_guidance_state = TemplateGuidanceState(
                mode="disabled",
                disable_reason=f"adaptive_low_risk:{reason}",
            )
            self._emit_template_guidance_state(state)
        self.store.append_event(
            state.run_id,
            "adaptive_harness_mode_changed",
            {
                "mode": "low_risk",
                "reason": reason,
                "activated_step": state.step_index + 1,
                "coordination_topology": "sas",
                "candidate_rescue_enabled": False,
                "step_mapping_enabled": state.run_config.step_mapping_enabled,
                "details": dict(details or {}),
            },
        )

    def _classify_failure_for_adaptation(
        self,
        *,
        state: RunState,
        proposal_output: Dict[str, Any],
        proposal_quality_summary: Dict[str, Any],
        all_candidates_rejected: bool,
        had_repeat_signature_failure: bool,
        last_failed_checks: List[str],
        last_rescue_outcome: str,
    ) -> Optional[str]:
        runtime = self._adaptive_state(state)
        failure_counts = runtime.setdefault("failure_counts", {})
        step_key = str(state.step_index + 1)
        per_step = failure_counts.setdefault(step_key, {})

        classification: Optional[str] = None
        if last_rescue_outcome == "invalid_species":
            classification = "rescue_invalid_species"
        elif had_repeat_signature_failure:
            classification = "repeat_signature_loop"
        elif proposal_quality_summary.get("candidate_count", 0) == 0 or bool(proposal_output.get("non_executable_fallback")):
            classification = "proposal_empty"
        elif proposal_quality_summary.get("all_candidates_invalid_smiles") or proposal_quality_summary.get("all_candidates_unassessable"):
            classification = "proposal_invalid_smiles"
        elif proposal_quality_summary.get("execution_exception_count", 0) > 0:
            classification = "candidate_execution_exception"
        elif (
            proposal_quality_summary.get("failed_candidate_count", 0) > 0
            and not proposal_quality_summary.get("invalid_smiles_count")
            and not proposal_quality_summary.get("incomplete_candidate_count")
            and not all_candidates_rejected
            and last_failed_checks
            and set(last_failed_checks) == {"atom_balance"}
        ):
            classification = "atom_balance_dead_end"

        if classification:
            per_step[classification] = int(per_step.get(classification, 0)) + 1
            self.store.append_event(
                state.run_id,
                "failure_classified",
                {
                    "step_index": state.step_index + 1,
                    "failure_class": classification,
                    "count_for_step": per_step[classification],
                },
                step_name="mechanism_step_proposal",
            )
        return classification

    def _fallback_candidate_from_remaining_mechanism(
        self,
        state: RunState,
        *,
        timeout: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if state.run_config.hide_products:
            return None  # the remaining-mechanism fallback needs target products
        runner = BaselineRunner()
        result = runner.run_case(
            list(state.run_input.starting_materials),
            list(state.run_input.products),
            state.run_config.model,
            thinking_level=state.run_config.thinking_level,
            api_keys=state.run_config.api_keys,
            temperature_celsius=state.run_input.temperature_celsius,
            ph=state.run_input.ph,
            timeout=float(timeout or 90.0),
            current_state=list(state.current_state),
            accepted_path_summary=list(state.previous_intermediates),
        )
        if result.get("error"):
            self.store.append_event(
                state.run_id,
                "remaining_mechanism_fallback_failed",
                {
                    "step_index": state.step_index + 1,
                    "error": str(result.get("error") or ""),
                },
                step_name="mechanism_step_proposal",
            )
            return None
        raw_steps = list(result.get("raw_steps") or [])
        if not raw_steps:
            self.store.append_event(
                state.run_id,
                "remaining_mechanism_fallback_failed",
                {
                    "step_index": state.step_index + 1,
                    "error": "no_remaining_steps_returned",
                },
                step_name="mechanism_step_proposal",
            )
            return None
        first_step = dict(raw_steps[0] or {})
        resulting_state = [str(item) for item in first_step.get("resulting_state") or [] if str(item).strip()]
        predicted = str(first_step.get("predicted_intermediate") or "").strip()
        if not predicted and resulting_state:
            predicted = resulting_state[0]
        candidate = {
            "rank": 1,
            "intermediate_smiles": predicted,
            "reaction_description": str(first_step.get("step_label") or "remaining_mechanism_fallback"),
            "reaction_smirks": str(first_step.get("reaction_smirks") or ""),
            "electron_pushes": list(first_step.get("electron_pushes") or []),
            "resulting_state": resulting_state,
            "note": "Generated by remaining mechanism fallback.",
            "source": "remaining_mechanism_fallback",
        }
        self.store.append_event(
            state.run_id,
            "remaining_mechanism_fallback_generated",
            {
                "step_index": state.step_index + 1,
                "candidate_smiles": predicted,
                "resulting_state_size": len(resulting_state),
            },
            step_name="mechanism_step_proposal",
        )
        return candidate

    def _run_mechanism_loop(
        self,
        state: RunState,
        stop_event: threading.Event,
        harness: Optional[HarnessConfig] = None,
    ) -> None:
        start = time.monotonic()
        max_steps = max(1, state.run_config.max_steps)
        reproposals_by_step: Dict[int, int] = {}
        reproposal_hints: Dict[int, Dict[str, Any]] = {}
        # Last round's pre-validation rejections per step: an identical next
        # round (after the model was told why) ends the reproposals early.
        prevalidation_signatures: Dict[int, frozenset] = {}
        self._configure_loop_state_mapping(state, harness)
        # Second path (unattended runs): where a restart returns to, and the
        # tables it resets. Each path gets max_runtime_seconds; the run as a
        # whole is bounded by max_total_runtime_seconds (default: twice that).
        ctx = _LoopContext(
            reproposals_by_step=reproposals_by_step,
            reproposal_hints=reproposal_hints,
            prevalidation_signatures=prevalidation_signatures,
            entry={
                "current_state": list(state.current_state),
                "previous_intermediates": list(state.previous_intermediates),
                "step_index": int(state.step_index),
                "template_guidance": (
                    state.template_guidance_state.as_dict()
                    if state.template_guidance_state is not None
                    else None
                ),
            },
        )
        total_start = start
        max_total_runtime = float(
            state.run_config.max_total_runtime_seconds
            or 2.0 * float(state.run_config.max_runtime_seconds)
        )

        while state.step_index < max_steps:
            if stop_event.is_set() or state.stop_requested:
                break
            if ctx.reset_clock:
                start = time.monotonic()
                ctx.reset_clock = False
            # Set by this iteration's proposal only: an alternative applied from a
            # branch point carries no declaration of its own (and the name was
            # unbound when a resumed run applied one on its first iteration).
            declared_final = False

            self.store.append_event(
                state.run_id,
                "loop_iteration_started",
                {"step_index": state.step_index + 1},
            )

            elapsed = time.monotonic() - start
            total_elapsed = time.monotonic() - total_start
            if elapsed > state.run_config.max_runtime_seconds or total_elapsed > max_total_runtime:
                self.store.append_event(
                    state.run_id,
                    "runtime_limit",
                    {
                        "max_runtime_seconds": state.run_config.max_runtime_seconds,
                        "elapsed_seconds": elapsed,
                        **(
                            {"max_total_runtime_seconds": max_total_runtime, "total_elapsed_seconds": total_elapsed}
                            if state.path_restarts
                            else {}
                        ),
                    },
                )
                break

            if state.pending_resume_candidate is not None and state.pending_resume_meta is not None:
                # --- Second path: the alternative the coordinator took itself ---
                chosen = self._apply_taken_alternative(state)
            # --- Resume path: apply the stored alternative from a last_chance pause ---
            elif state.pending_resume_candidate is not None:
                chosen = state.pending_resume_candidate
                state.pending_resume_candidate = None
                self.store.append_event(
                    state.run_id,
                    "backtrack",
                    {
                        "reverted_to_step": state.step_index,
                        "alternative_rank": chosen.rank,
                        "candidate_id": chosen.candidate_id,
                        "intermediate": chosen.intermediate_smiles,
                        "remaining_alternatives": 0,
                        "resumed_from_pause": True,
                    },
                )
                self._apply_candidate(state, chosen, resume_state_kind="backtrack")
            else:
                # --- Step A: Propose mechanism step candidates (topology-aware) ---
                proposal_hints = dict(reproposal_hints.get(state.step_index + 1) or {})
                restart_note = ctx.restart_notes.get(state.step_index + 1)
                if restart_note:
                    proposal_hints["path_restart_note"] = restart_note
                if self._adaptive_enabled(state) and self._adaptive_state(state).get("mode") == "low_risk":
                    proposal_hints.update(
                        {
                            "low_risk_mode": True,
                            "require_explicit_resulting_state": True,
                            "require_balance_consistency": True,
                            "max_candidates": 1,
                        }
                    )
                try:
                    proposal_output, candidates = self._propose_for_topology(
                        state,
                        harness,
                        proposal_hints=proposal_hints or None,
                    )
                except Exception as exc:
                    self.store.append_event(
                        state.run_id,
                        "proposal_dispatch_exception",
                        {
                            "step_index": state.step_index + 1,
                            "coordination_topology": state.run_config.coordination_topology,
                            "error": str(exc),
                        },
                        step_name="mechanism_step_proposal",
                    )
                    # A provider error on a second path must not cost the run a
                    # path that had already finished.
                    if state.best_path is not None and state.best_path.get("completed"):
                        if self._settle_paths(state, completed=False) == "finish":
                            ctx.completed = True
                            break
                    self.store.set_run_status(state.run_id, "failed")
                    self.store.append_event(
                        state.run_id,
                        "run_failed",
                        {
                            "reason": "proposal_dispatch_exception",
                            "step_index": state.step_index + 1,
                            "coordination_topology": state.run_config.coordination_topology,
                            "error": str(exc),
                        },
                    )
                    return
                # No model answered at all (provider or bridge-responder outage). That
                # is not a bad proposal: asking again only waits out the outage's
                # timeouts, and the run must not be read as a model failure. One more
                # try, then the run ends with its own reason.
                if proposal_output.get("no_model_response"):
                    ctx.no_response_streak += 1
                    if ctx.no_response_streak >= 2:
                        if state.best_path is not None and state.best_path.get("completed"):
                            if self._settle_paths(state, completed=False) == "finish":
                                ctx.completed = True
                                break
                        self.store.set_run_status(state.run_id, "failed")
                        self.store.append_event(
                            state.run_id,
                            "run_failed",
                            {
                                "reason": "inference_unavailable",
                                "step_index": state.step_index + 1,
                                "consecutive_unanswered_proposals": ctx.no_response_streak,
                                "error": str(proposal_output.get("error") or "")[:1000],
                            },
                        )
                        print(
                            f"WARNING no model answer: run={state.run_id} step={state.step_index + 1} "
                            f"error={str(proposal_output.get('error') or '')[:300]}",
                            file=sys.stderr,
                        )
                        return
                else:
                    ctx.no_response_streak = 0
                rejected_candidates = proposal_output.get("rejected_candidates")
                rejected_candidate_count = (
                    len(rejected_candidates)
                    if isinstance(rejected_candidates, list)
                    else 0
                )
                all_candidates_rejected = not candidates and rejected_candidate_count > 0
                assign_candidate_ids(candidates, step_number=state.step_index + 1)
                self.store.append_event(
                    state.run_id,
                    "mechanism_candidates_proposed",
                    {
                        "event_schema_version": "mechanism_observatory_event.v1",
                        "step_index": state.step_index + 1,
                        "proposal_round": int(reproposals_by_step.get(state.step_index + 1, 0)) + 1,
                        "candidate_set_id": new_candidate_set_id(state.step_index + 1),
                        "current_state": list(state.current_state),
                        "coordination_topology": state.run_config.coordination_topology,
                        "rejected_candidate_count": rejected_candidate_count,
                        "candidates": [
                            {
                                "candidate_id": c.get("candidate_id"),
                                "rank": c.get("rank"),
                                "intermediate_smiles": c.get("intermediate_smiles"),
                                "reaction_smirks": c.get("reaction_smirks"),
                                "reaction_description": c.get("reaction_description"),
                                "resulting_state": c.get("resulting_state"),
                            }
                            for c in candidates
                            if isinstance(c, dict)
                        ],
                    },
                    step_name="mechanism_step_proposal",
                )

                # No-product mode: the model, not a product match, ends the mechanism.
                declared_final = (
                    state.run_config.hide_products
                    and str(proposal_output.get("step_classification") or "") == "final_step"
                )
                if declared_final and not candidates and state.step_index > 0:
                    if self._restart_on_poor_audit(state, ctx):
                        continue
                    ctx.completed = True
                    state.declared_complete = True
                    self.store.append_event(
                        state.run_id,
                        "mechanism_declared_complete",
                        {"step_index": state.step_index, "with_final_step": False},
                        step_name="completion_check",
                    )
                    break

                # --- Step B: Validate each candidate (up to 3 retries per candidate) ---
                validated: List[BranchCandidate] = []
                had_incomplete_candidate = False
                had_retryable_failure = False
                had_repeat_signature_failure = False
                incomplete_reasons: List[str] = []
                last_failed_validation: Dict[str, Any] = {}
                last_failed_checks: List[str] = []
                last_validation_signature = ""
                last_repeat_failure_signature_limit = max(
                    2,
                    int(state.run_config.repeat_failure_signature_limit or 2),
                )
                last_candidate_rank: Optional[int] = None
                last_rescue_attempted = False
                last_rescue_outcome = "none"
                candidate_attempts: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                for candidate in candidates:
                    _ev = self._enabled_validators(harness) if harness else None
                    try:
                        attempt_result = self._try_candidate_with_retries(
                            state,
                            candidate,
                            proposal_output,
                            enabled_validators=_ev,
                            loop_start=start,
                            # Once a candidate has validated, alternates are only
                            # checked for branch points: no rescue LLM calls.
                            allow_rescue=not validated,
                            # One round per step: a model that repeats the slip
                            # is not held back a second time.
                            notation_gate=int(reproposals_by_step.get(state.step_index + 1, 0)) == 0,
                        )
                    except Exception as exc:
                        attempt_result = {
                            "status": "failed",
                            "branch_candidate": None,
                            "last_validation": {},
                            "reason": "candidate_execution_exception",
                            "failed_checks": [],
                            "validation_signature": "",
                            "candidate_rank": int(candidate.get("rank") or 0),
                            "rescue_attempted": False,
                            "rescue_outcome": "none",
                        }
                        self.store.append_event(
                            state.run_id,
                            "mechanism_candidate_uncaught_exception",
                            {
                                "attempt": state.step_index + 1,
                                "candidate_rank": candidate.get("rank"),
                    "candidate_id": candidate.get("candidate_id"),
                                "candidate_smiles": candidate.get("intermediate_smiles"),
                                "error": str(exc),
                            },
                            step_name="mechanism_synthesis",
                        )
                    candidate_attempts.append((dict(candidate), dict(attempt_result)))
                    status = str(attempt_result.get("status") or "")
                    if status == "validated":
                        branch_candidate = attempt_result.get("branch_candidate")
                        if isinstance(branch_candidate, BranchCandidate):
                            validated.append(branch_candidate)
                    elif status == "incomplete":
                        had_incomplete_candidate = True
                        reason = str(attempt_result.get("reason") or "")
                        if reason and reason not in incomplete_reasons:
                            incomplete_reasons.append(reason)
                    else:
                        had_retryable_failure = True
                        if bool(attempt_result.get("force_reproposal")):
                            had_repeat_signature_failure = True
                        maybe_validation = attempt_result.get("last_validation")
                        if isinstance(maybe_validation, dict) and maybe_validation:
                            last_failed_validation = maybe_validation
                        last_failed_checks = list(attempt_result.get("failed_checks") or [])
                        last_validation_signature = str(attempt_result.get("validation_signature") or "")
                        maybe_repeat_limit = attempt_result.get("repeat_failure_signature_limit")
                        if isinstance(maybe_repeat_limit, int):
                            last_repeat_failure_signature_limit = max(2, maybe_repeat_limit)
                        maybe_rank = attempt_result.get("candidate_rank")
                        if isinstance(maybe_rank, int):
                            last_candidate_rank = maybe_rank
                        last_rescue_attempted = bool(attempt_result.get("rescue_attempted"))
                        last_rescue_outcome = str(attempt_result.get("rescue_outcome") or "none")
                proposal_quality_summary = self._summarize_proposal_quality(
                    attempt=state.step_index + 1,
                    candidates=candidates,
                    rejected_candidate_count=rejected_candidate_count,
                    candidate_attempts=candidate_attempts,
                )
                self.store.append_event(
                    state.run_id,
                    "proposal_quality_summary",
                    proposal_quality_summary,
                    step_name="mechanism_step_proposal",
                )
                if not validated:
                    self._thread_record_failed_round(
                        state,
                        candidate_attempts,
                        proposal_quality_summary,
                        rejected_candidates=[
                            item for item in (proposal_output.get("rejected_candidates") or []) if isinstance(item, dict)
                        ] if isinstance(proposal_output, dict) else None,
                    )

                step_number = state.step_index + 1
                proposal_hint_payload = reproposal_hints.get(step_number, {}) or {}

                # Extract SMILES error context from validation failures for reproposal
                smiles_error_context = None
                if isinstance(proposal_quality_summary, dict):
                    first_invalid_detail = proposal_quality_summary.get("first_invalid_detail")
                    if first_invalid_detail and "rdkit_errors" in str(first_invalid_detail):
                        # Extract RDKit error messages from the validation details
                        import json
                        try:
                            if isinstance(first_invalid_detail, dict) and "rdkit_errors" in first_invalid_detail:
                                rdkit_errors = first_invalid_detail["rdkit_errors"]
                                if isinstance(rdkit_errors, dict) and rdkit_errors:
                                    error_lines = []
                                    for smiles, error in rdkit_errors.items():
                                        error_lines.append(f"{smiles}: {error}")
                                    smiles_error_context = "\n".join(error_lines)
                        except (json.JSONDecodeError, KeyError, TypeError):
                            pass  # Fall back to no error context if parsing fails

                failure_class: Optional[str] = None
                if not validated and self._adaptive_enabled(state):
                    runtime = self._adaptive_state(state)
                    failure_class = self._classify_failure_for_adaptation(
                        state=state,
                        proposal_output=proposal_output,
                        proposal_quality_summary=proposal_quality_summary,
                        all_candidates_rejected=all_candidates_rejected,
                        had_repeat_signature_failure=had_repeat_signature_failure,
                        last_failed_checks=last_failed_checks,
                        last_rescue_outcome=last_rescue_outcome,
                    )
                    should_activate_low_risk = False
                    if failure_class in {
                        "proposal_empty",
                        "proposal_invalid_smiles",
                        "repeat_signature_loop",
                        "rescue_invalid_species",
                        "candidate_execution_exception",
                    }:
                        should_activate_low_risk = True
                    elif failure_class == "atom_balance_dead_end":
                        per_step_failures = (
                            runtime.get("failure_counts", {})
                            .get(str(step_number), {})
                        )
                        atom_balance_failures = int(per_step_failures.get("atom_balance_dead_end", 0))
                        should_activate_low_risk = atom_balance_failures >= 2
                        if atom_balance_failures < 2 and runtime.get("mode") != "low_risk":
                            reproposal_hints[step_number] = {
                                **proposal_hint_payload,
                                "prior_failure_class": failure_class,
                                "require_explicit_resulting_state": True,
                                "require_balance_consistency": True,
                                "avoid_failed_checks": list(last_failed_checks),
                                "smiles_error_context": smiles_error_context,
                            }
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_requested",
                                {
                                    "attempt": step_number,
                                    "reason": "atom_balance_dead_end",
                                    "reproposal_count": int(atom_balance_failures),
                                    "failed_checks": list(last_failed_checks),
                                },
                                step_name="mechanism_step_proposal",
                            )
                            continue

                    if should_activate_low_risk and runtime.get("mode") != "low_risk":
                        self._activate_low_risk_mode(
                            state,
                            reason=str(failure_class or "adaptive_low_risk"),
                            details={
                                "proposal_quality_summary": proposal_quality_summary,
                                "failed_checks": list(last_failed_checks),
                            },
                        )
                        reproposal_hints[step_number] = {
                            **proposal_hint_payload,
                            "low_risk_mode": True,
                            "prior_failure_class": failure_class,
                            "require_explicit_resulting_state": True,
                            "require_balance_consistency": True,
                            "max_candidates": 1,
                        }
                        continue

                    if runtime.get("mode") == "low_risk":
                        fallback_steps = runtime.setdefault("fallback_attempted_steps", [])
                        if step_number not in fallback_steps and failure_class:
                            fallback_steps.append(step_number)
                            fallback_candidate = self._fallback_candidate_from_remaining_mechanism(
                                state,
                                timeout=min(
                                    90.0,
                                    max(15.0, state.run_config.max_runtime_seconds / 3.0),
                                ),
                            )
                            if fallback_candidate is not None:
                                _ev = self._enabled_validators(harness) if harness else None
                                fallback_attempt = self._try_candidate_with_retries(
                                    state,
                                    fallback_candidate,
                                    {
                                        "classification": "intermediate_step",
                                        "analysis": "remaining_mechanism_fallback",
                                        "selected_candidate": fallback_candidate,
                                    },
                                    enabled_validators=_ev,
                                    loop_start=start,
                                )
                                candidate_attempts.append((dict(fallback_candidate), dict(fallback_attempt)))
                                if str(fallback_attempt.get("status") or "") == "validated":
                                    branch_candidate = fallback_attempt.get("branch_candidate")
                                    if isinstance(branch_candidate, BranchCandidate):
                                        validated.append(branch_candidate)
                                        reproposal_hints.pop(step_number, None)
                                else:
                                    maybe_validation = fallback_attempt.get("last_validation")
                                    if isinstance(maybe_validation, dict) and maybe_validation:
                                        last_failed_validation = maybe_validation
                                    last_failed_checks = list(fallback_attempt.get("failed_checks") or last_failed_checks)
                                    last_validation_signature = str(
                                        fallback_attempt.get("validation_signature") or last_validation_signature
                                    )
                                    last_candidate_rank = 1
                                    last_rescue_attempted = bool(fallback_attempt.get("rescue_attempted"))
                                    last_rescue_outcome = str(
                                        fallback_attempt.get("rescue_outcome") or last_rescue_outcome
                                    )

                # --- Step C: Handle validation results ---
                if not validated:
                    if proposal_quality_summary.get("all_candidates_unassessable"):
                        self._record_template_guidance_preaccept_observation(
                            state,
                            attempt=state.step_index + 1,
                            alignment="unassessable",
                            reason=(
                                "All proposed candidates were incomplete or chemically invalid before "
                                "any candidate could be accepted."
                            ),
                            proposal_quality_summary=proposal_quality_summary,
                        )
                    elif proposal_quality_summary.get("all_candidates_not_aligned"):
                        self._record_template_guidance_preaccept_observation(
                            state,
                            attempt=state.step_index + 1,
                            alignment="not_aligned",
                            reason="All proposed candidates were structurally off-template before acceptance.",
                            proposal_quality_summary=proposal_quality_summary,
                        )
                    # A repeat-signature failure no longer short-circuits here: it is
                    # handled after the soft-advance options, by the same reproposal
                    # (with avoid_signatures + rejection notes) -> last-chance/pause
                    # sequence as retry_exhausted, and never ends the run as failed.
                    if proposal_quality_summary.get("candidate_count", 0) == 0 and not all_candidates_rejected:
                        step_key = state.step_index + 1
                        reproposals_by_step[step_key] = reproposals_by_step.get(step_key, 0) + 1
                        current_reproposals = reproposals_by_step[step_key]
                        reproposal_hints[step_key] = {
                            "require_reaction_smirks": True,
                            "require_electron_pushes": True,
                            "smiles_error_context": smiles_error_context,
                            "non_executable_fallback": bool(proposal_output.get("non_executable_fallback")),
                        }
                        self.store.append_event(
                            state.run_id,
                            "mechanism_reproposal_requested",
                            {
                                "attempt": state.step_index + 1,
                                "reason": "incomplete_candidate_payload",
                                "candidate_count": 0,
                                "reproposal_count": current_reproposals,
                                "non_executable_fallback": bool(proposal_output.get("non_executable_fallback")),
                            },
                            step_name="mechanism_step_proposal",
                        )
                        if current_reproposals >= max(1, int(state.run_config.max_reproposals_per_step or 4)):
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_limit_reached",
                                {
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "max_reproposals_per_step": max(
                                        1, int(state.run_config.max_reproposals_per_step or 4)
                                    ),
                                    "reason": "incomplete_candidate_payload",
                                    "candidate_count": 0,
                                    "non_executable_fallback": bool(proposal_output.get("non_executable_fallback")),
                                },
                                step_name="mechanism_step_proposal",
                            )
                            second = self._second_path(state, ctx, reason="proposal_incomplete_loop")
                            if second == "continue":
                                continue
                            if second == "finish":
                                ctx.completed = True
                                break
                            self.store.set_run_status(state.run_id, "failed")
                            self.store.append_event(
                                state.run_id,
                                "run_failed",
                                {
                                    "reason": "proposal_incomplete_loop",
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "last_reproposal_reason": "incomplete_candidate_payload",
                                    "candidate_count": 0,
                                    "non_executable_fallback": bool(proposal_output.get("non_executable_fallback")),
                                    "proposal_quality_summary": proposal_quality_summary,
                                },
                            )
                            return
                        continue
                    if all_candidates_rejected:
                        step_key = state.step_index + 1
                        reproposals_by_step[step_key] = reproposals_by_step.get(step_key, 0) + 1
                        current_reproposals = reproposals_by_step[step_key]
                        rejected_items = [
                            item for item in (proposal_output.get("rejected_candidates") or []) if isinstance(item, dict)
                        ] if isinstance(proposal_output, dict) else []
                        prevalidation_notes = self._prevalidation_rejection_notes(rejected_items)
                        rejection_signature = self._prevalidation_rejection_signature(rejected_items)
                        identical_round = bool(rejection_signature) and (
                            prevalidation_signatures.get(step_key) == rejection_signature
                        )
                        prevalidation_signatures[step_key] = rejection_signature
                        if prevalidation_notes:
                            reproposal_hints[step_key] = {"rejection_notes": prevalidation_notes}
                        self.store.append_event(
                            state.run_id,
                            "mechanism_reproposal_requested",
                            {
                                "attempt": state.step_index + 1,
                                "reason": "all_candidates_rejected",
                                "candidate_count": len(candidates),
                                "rejected_candidate_count": rejected_candidate_count,
                                "reproposal_count": current_reproposals,
                                "rejection_notes": prevalidation_notes,
                                "identical_to_previous_round": identical_round,
                            },
                            step_name="mechanism_step_proposal",
                        )
                        if identical_round or current_reproposals >= max(
                            1, int(state.run_config.max_reproposals_per_step or 4)
                        ):
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_limit_reached",
                                {
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "max_reproposals_per_step": max(
                                        1, int(state.run_config.max_reproposals_per_step or 4)
                                    ),
                                    "reason": "all_candidates_rejected",
                                    "candidate_count": len(candidates),
                                    "rejected_candidate_count": rejected_candidate_count,
                                },
                                step_name="mechanism_step_proposal",
                            )
                            second = self._second_path(state, ctx, reason="proposal_all_candidates_rejected")
                            if second == "continue":
                                continue
                            if second == "finish":
                                ctx.completed = True
                                break
                            self.store.set_run_status(state.run_id, "failed")
                            self.store.append_event(
                                state.run_id,
                                "run_failed",
                                {
                                    "reason": "proposal_all_candidates_rejected",
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "last_reproposal_reason": "all_candidates_rejected",
                                    "candidate_count": len(candidates),
                                    "rejected_candidate_count": rejected_candidate_count,
                                },
                            )
                            return
                        continue
                    if proposal_quality_summary.get("all_candidates_invalid_valence"):
                        step_key = state.step_index + 1
                        reproposals_by_step[step_key] = reproposals_by_step.get(step_key, 0) + 1
                        current_reproposals = reproposals_by_step[step_key]
                        self.store.append_event(
                            state.run_id,
                            "mechanism_reproposal_requested",
                            {
                                "attempt": state.step_index + 1,
                                "reason": "proposal_invalid_valence_loop",
                                "candidate_count": len(candidates),
                                "reproposal_count": current_reproposals,
                                "proposal_quality_summary": proposal_quality_summary,
                            },
                            step_name="mechanism_step_proposal",
                        )
                        if current_reproposals >= max(1, int(state.run_config.max_reproposals_per_step or 4)):
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_limit_reached",
                                {
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "max_reproposals_per_step": max(
                                        1, int(state.run_config.max_reproposals_per_step or 4)
                                    ),
                                    "reason": "proposal_invalid_valence_loop",
                                    "candidate_count": len(candidates),
                                    "proposal_quality_summary": proposal_quality_summary,
                                },
                                step_name="mechanism_step_proposal",
                            )
                            second = self._second_path(state, ctx, reason="proposal_invalid_valence_loop")
                            if second == "continue":
                                continue
                            if second == "finish":
                                ctx.completed = True
                                break
                            self.store.set_run_status(state.run_id, "failed")
                            self.store.append_event(
                                state.run_id,
                                "run_failed",
                                {
                                    "reason": "proposal_invalid_valence_loop",
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "last_reproposal_reason": "proposal_invalid_valence_loop",
                                    "candidate_count": len(candidates),
                                    "proposal_quality_summary": proposal_quality_summary,
                                },
                            )
                            return
                        continue
                    if proposal_quality_summary.get("all_candidates_invalid_smiles"):
                        step_key = state.step_index + 1
                        reproposals_by_step[step_key] = reproposals_by_step.get(step_key, 0) + 1
                        current_reproposals = reproposals_by_step[step_key]
                        self.store.append_event(
                            state.run_id,
                            "mechanism_reproposal_requested",
                            {
                                "attempt": state.step_index + 1,
                                "reason": "proposal_invalid_smiles_loop",
                                "candidate_count": len(candidates),
                                "reproposal_count": current_reproposals,
                                "proposal_quality_summary": proposal_quality_summary,
                            },
                            step_name="mechanism_step_proposal",
                        )
                        if current_reproposals >= max(1, int(state.run_config.max_reproposals_per_step or 4)):
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_limit_reached",
                                {
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "max_reproposals_per_step": max(
                                        1, int(state.run_config.max_reproposals_per_step or 4)
                                    ),
                                    "reason": "proposal_invalid_smiles_loop",
                                    "candidate_count": len(candidates),
                                    "proposal_quality_summary": proposal_quality_summary,
                                },
                                step_name="mechanism_step_proposal",
                            )
                            second = self._second_path(state, ctx, reason="proposal_invalid_smiles_loop")
                            if second == "continue":
                                continue
                            if second == "finish":
                                ctx.completed = True
                                break
                            self.store.set_run_status(state.run_id, "failed")
                            self.store.append_event(
                                state.run_id,
                                "run_failed",
                                {
                                    "reason": "proposal_invalid_smiles_loop",
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "last_reproposal_reason": "proposal_invalid_smiles_loop",
                                    "candidate_count": len(candidates),
                                    "proposal_quality_summary": proposal_quality_summary,
                                },
                            )
                            return
                        continue
                    # If all candidates were structurally incomplete, request a
                    # fresh proposal instead of retrying deterministic failures.
                    if had_incomplete_candidate and not had_retryable_failure:
                        step_key = state.step_index + 1
                        reproposals_by_step[step_key] = reproposals_by_step.get(step_key, 0) + 1
                        current_reproposals = reproposals_by_step[step_key]
                        reproposal_hints[step_key] = {
                            "incomplete_payload_reasons": list(incomplete_reasons),
                            "require_reaction_smirks": True,
                            "require_electron_pushes": True,
                            "smiles_error_context": smiles_error_context,
                        }
                        self.store.append_event(
                            state.run_id,
                            "mechanism_reproposal_requested",
                            {
                                "attempt": state.step_index + 1,
                                "reason": "incomplete_candidate_payload",
                                "candidate_count": len(candidates),
                                "reproposal_count": current_reproposals,
                                "incomplete_payload_reasons": list(incomplete_reasons),
                            },
                            step_name="mechanism_step_proposal",
                        )
                        if current_reproposals >= max(1, int(state.run_config.max_reproposals_per_step or 4)):
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_limit_reached",
                                {
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "max_reproposals_per_step": max(
                                        1, int(state.run_config.max_reproposals_per_step or 4)
                                    ),
                                    "reason": "incomplete_candidate_payload",
                                    "candidate_count": len(candidates),
                                },
                                step_name="mechanism_step_proposal",
                            )
                            second = self._second_path(state, ctx, reason="proposal_incomplete_loop")
                            if second == "continue":
                                continue
                            if second == "finish":
                                ctx.completed = True
                                break
                            self.store.set_run_status(state.run_id, "failed")
                            self.store.append_event(
                                state.run_id,
                                "run_failed",
                                {
                                    "reason": "proposal_incomplete_loop",
                                    "step_index": state.step_index + 1,
                                    "reproposal_count": current_reproposals,
                                    "last_reproposal_reason": "incomplete_candidate_payload",
                                    "candidate_count": len(candidates),
                                    "proposal_quality_summary": proposal_quality_summary,
                                },
                            )
                            return
                        continue
                    # ── Deferred atom-balance soft-advance (unverified only) ─────
                    # With balance_mode == "deferred" (or the broader
                    # proceed_on_validation_failure), a candidate whose ONLY failed
                    # check is atom balance — bond/electron and state progress pass —
                    # is accepted as a flagged step. The post-loop mechanism audit
                    # then resolves the flag from the whole mechanism (catalysts,
                    # conjugate pairs, missing reagents) or fails the run. Any other
                    # failure is never deferred, so validation stays the arbiter.
                    if state.mode == "unverified" and (
                        state.run_config.proceed_on_validation_failure
                        or state.run_config.balance_mode in {"deferred", "proton_deferred"}
                    ):
                        balance_pending_candidate = self._best_balance_pending_candidate(
                            candidate_attempts=candidate_attempts,
                            proton_only=(
                                state.run_config.balance_mode == "proton_deferred"
                                and not state.run_config.proceed_on_validation_failure
                            ),
                        )
                        if balance_pending_candidate is not None:
                            self._record_balance_pending_advance(
                                state, balance_pending_candidate, last_failed_checks
                            )
                            chosen = balance_pending_candidate
                            validated = [chosen]

                    # ── Proceed-on-failure: generic soft-advance when configured ──
                    # When proceed_on_validation_failure is enabled, instead of
                    # pausing/failing we accept the best available candidate as a
                    # "soft" step (validation_passed = False, marked for post-loop
                    # re-evaluation) and continue the harness.
                    if not validated and state.mode != "verified" and state.run_config.proceed_on_validation_failure:
                        can_proceed = True
                        if state.run_config.proceed_only_on_arrow_push_failure:
                            can_proceed = self._is_arrow_push_only_failure(
                                failed_checks=last_failed_checks,
                                last_validation=last_failed_validation,
                                incomplete_reasons=incomplete_reasons,
                            )
                        if can_proceed:
                            soft_candidate = self._best_soft_candidate(
                                candidates=candidates,
                                candidate_attempts=candidate_attempts,
                                proposal_output=proposal_output,
                                soft_reason="proceed_on_validation_failure",
                            )
                            if soft_candidate is not None:
                                self.store.append_event(
                                    state.run_id,
                                    "mechanism_step_soft_advance",
                                    {
                                        "step_index": state.step_index + 1,
                                        "reason": "proceed_on_validation_failure",
                                        "only_arrow_push": state.run_config.proceed_only_on_arrow_push_failure,
                                        "failed_checks": last_failed_checks,
                                        "incomplete_reasons": list(incomplete_reasons),
                                        "soft_intermediate_smiles": soft_candidate.intermediate_smiles,
                                        "soft_resulting_state": list(soft_candidate.resulting_state),
                                    },
                                    step_name="mechanism_synthesis",
                                )
                                # Persist a step_output row for this soft step so
                                # it appears in step_outputs and the post-loop
                                # re-evaluation phase can find it.
                                soft_validation = StepValidationResult(
                                    checks=[
                                        StepValidationCheck(
                                            name="soft_advance",
                                            passed=False,
                                            details={
                                                "reason": "proceed_on_validation_failure",
                                                "failed_checks": list(last_failed_checks),
                                                "incomplete_reasons": list(incomplete_reasons),
                                            },
                                        )
                                    ]
                                )
                                soft_step = StepResult(
                                    step_name="mechanism_synthesis",
                                    tool_name="predict_mechanistic_step",
                                    output={
                                        **(soft_candidate.mechanism_output or {}),
                                        "soft_advance": True,
                                        "soft_advance_reason": "proceed_on_validation_failure",
                                        "failed_checks": list(last_failed_checks),
                                        "incomplete_reasons": list(incomplete_reasons),
                                    },
                                    attempt=state.step_index + 1,
                                    retry_index=0,
                                    source="deterministic",
                                    validation=soft_validation,
                                )
                                self._record_step(state, soft_step)
                                chosen = soft_candidate
                                validated = [chosen]
                                # Fall through to Steps D-G with soft candidate.
                                # The post-loop re-evaluation phase will attempt to
                                # fix these steps after the run completes.
                    # ── Re-propose the step before pausing (unverified only) ─────
                    # Every candidate of this proposal failed after its retries and
                    # rescue. In an eval or bridge run a pause is terminal (no one
                    # resumes it), so first ask for a fresh proposal for the same
                    # step: the thread forks back to the last accepted step and the
                    # next turn carries one concise error note per rejected
                    # candidate. Pause only once max_reproposals_per_step is spent.
                    if (
                        not validated
                        and state.mode == "unverified"
                        and candidate_attempts
                        and (
                            state.run_config.reproposal_on_retry_exhausted
                            or had_repeat_signature_failure
                        )
                    ):
                        step_key = state.step_index + 1
                        max_reproposals = max(1, int(state.run_config.max_reproposals_per_step or 4))
                        used_reproposals = int(reproposals_by_step.get(step_key, 0))
                        rejection_notes = self._rejection_notes(candidate_attempts)
                        reproposal_reason = (
                            "repeat_failure_signature" if had_repeat_signature_failure else "retry_exhausted"
                        )
                        if used_reproposals < max_reproposals:
                            reproposals_by_step[step_key] = used_reproposals + 1
                            reproposal_hints[step_key] = {
                                "rejection_notes": rejection_notes,
                                "avoid_failed_checks": list(last_failed_checks),
                                "smiles_error_context": smiles_error_context,
                            }
                            if had_repeat_signature_failure and last_validation_signature:
                                reproposal_hints[step_key]["avoid_signatures"] = [last_validation_signature]
                            self.store.append_event(
                                state.run_id,
                                "mechanism_reproposal_requested",
                                {
                                    "attempt": step_key,
                                    "reason": reproposal_reason,
                                    "validation_signature": last_validation_signature,
                                    "repeat_failure_signature_limit": last_repeat_failure_signature_limit,
                                    "candidate_rank": last_candidate_rank,
                                    "reproposal_count": used_reproposals + 1,
                                    "max_reproposals_per_step": max_reproposals,
                                    "failed_checks": list(last_failed_checks),
                                    "candidate_ids": [
                                        c.get("candidate_id") for c, _a in candidate_attempts if isinstance(c, dict)
                                    ],
                                    "rejection_notes": rejection_notes,
                                    "rescue_outcome": last_rescue_outcome,
                                },
                                step_name="mechanism_step_proposal",
                            )
                            self._trace(
                                state,
                                (
                                    f"REPROPOSE step={step_key} reason={reproposal_reason} "
                                    f"round={used_reproposals + 1}/{max_reproposals}"
                                ),
                                step_name="mechanism_step_proposal",
                                attempt=step_key,
                            )
                            continue
                        self.store.append_event(
                            state.run_id,
                            "mechanism_reproposal_limit_reached",
                            {
                                "step_index": step_key,
                                "reproposal_count": used_reproposals,
                                "max_reproposals_per_step": max_reproposals,
                                "reason": reproposal_reason,
                                "failed_checks": list(last_failed_checks),
                                "rejection_notes": rejection_notes,
                                "next": "pause",
                            },
                            step_name="mechanism_step_proposal",
                        )

                    if not validated:
                        # Nothing else to try (no alternative, no restart left): an
                        # unattended run advances on a candidate that fails only
                        # atom balance, flagged for the audit.
                        last_resort = self._last_resort_candidate(state, ctx, candidate_attempts)
                        if last_resort is not None:
                            self._record_balance_pending_advance(
                                state, last_resort, last_failed_checks, last_resort=True
                            )
                            chosen = last_resort
                            validated = [chosen]

                    if not validated:
                        # An unattended run takes the alternative or restarts the
                        # path itself; nobody would resume the pause.
                        second = self._second_path(
                            state, ctx, reason="retry_exhausted", failed_checks=last_failed_checks
                        )
                        if second == "continue":
                            continue
                        if second == "finish":
                            ctx.completed = True
                            break
                        # No candidate passed — pause for user decision.
                        # If a branch point with an alternative exists, offer it as last chance.
                        alt_result = self._peek_next_alternative(state)
                        if alt_result is not None:
                            alt_bp, alt_candidate = alt_result
                            self._pause_for_last_chance(
                                state,
                                alt_bp,
                                alt_candidate,
                                attempt=state.step_index + 1,
                            )
                        # No alternatives remain — dead end.
                        self._pause_for_retry_exhaustion(
                            state,
                            attempt=state.step_index + 1,
                            last_validation=last_failed_validation,
                            failed_checks=last_failed_checks,
                            validation_signature=last_validation_signature,
                            candidate_rank=last_candidate_rank,
                            rescue_attempted=last_rescue_attempted,
                            rescue_outcome=last_rescue_outcome,
                        )

                # Sort by rank and pick the top-ranked validated candidate
                validated.sort(key=lambda bc: bc.rank)
                # Prefer an equivalent intermolecular proton transfer through an
                # available shuttle over a top-ranked intramolecular shift.
                ranked_top = validated[0] if validated else None
                validated = self._apply_proton_transfer_preference(state, validated)
                # Then prefer the fewest-arrow candidate with the same outcome up
                # to resonance — skipped when the proton preference reordered.
                validated = self._apply_arrow_count_preference(
                    state,
                    validated,
                    proton_preference_applied=bool(validated) and validated[0] is not ranked_top,
                )
                chosen = validated[0]
                alternatives = validated[1:]
                reproposal_hints.pop(state.step_index + 1, None)
                ctx.restart_notes.pop(state.step_index + 1, None)

                # --- Step D: Store branch point if alternatives exist ---
                if alternatives:
                    self._record_branch_point(state, chosen, alternatives)

                # --- Step E: Apply the chosen candidate ---
                self._apply_candidate(state, chosen)

            # --- Step F: Post-step modules (reflection, step mapping, etc.) ---
            self._run_post_step_modules(state, chosen, harness, loop_start=start)

            # --- Step G: Completion check ---
            contains_target = bool(chosen.mechanism_output.get("contains_target_product"))
            self.store.append_event(
                state.run_id,
                "completion_check",
                {
                    "step_index": state.step_index,
                    "contains_target_product": contains_target,
                    "validation_passed": not bool(chosen.mechanism_output.get("soft_advance")),
                },
                step_name="completion_check",
            )
            if contains_target:
                ctx.completed = True
                self.store.append_event(
                    state.run_id,
                    "target_products_detected",
                    {"step_index": state.step_index},
                    step_name="mechanism_synthesis",
                )
                break
            if declared_final:
                if self._restart_on_poor_audit(state, ctx):
                    continue
                ctx.completed = True
                state.declared_complete = True
                self.store.append_event(
                    state.run_id,
                    "mechanism_declared_complete",
                    {"step_index": state.step_index, "with_final_step": True},
                    step_name="completion_check",
                )
                break

            self.store.append_event(
                state.run_id,
                "loop_iteration_completed",
                {"step_index": state.step_index},
            )

        # The loop is over. When the run took more than one path, the better one
        # becomes its result (a finished path beats one cut off by a limit).
        if state.best_path is not None:
            try:
                self._settle_paths(state, completed=ctx.completed)
            except Exception as exc:  # noqa: BLE001
                self.store.append_event(
                    state.run_id,
                    "second_path_error",
                    {"reason": "settle", "error": f"{type(exc).__name__}: {exc}"},
                    step_name="mechanism_synthesis",
                )

    # ── Post-loop phase ──────────────────────────────────────────────────

    def _run_post_loop_phase(
        self,
        state: RunState,
        harness: Optional[HarnessConfig] = None,
    ) -> None:
        """Execute post_loop modules after the mechanism loop finishes.

        Currently dispatches the ``past_failure_reevaluation`` module, which
        attempts to validate/fix soft-accepted (proceed-on-failure) steps using
        the context of later successful steps.
        """
        if harness is None:
            return
        enabled_post_loop = harness.enabled_post_loop()
        if not enabled_post_loop:
            return

        self.store.append_event(
            state.run_id,
            "post_loop_phase_started",
            {"module_count": len(enabled_post_loop)},
        )

        for module in enabled_post_loop:
            if module.id == "past_failure_reevaluation":
                self._run_past_failure_reevaluation(state)
            elif module.custom:
                context: Dict[str, Any] = {}
                result = self._run_custom_module(state, module, context)
                result.attempt = 0
                self._record_step(state, result)

        self.store.append_event(
            state.run_id,
            "post_loop_phase_completed",
            {"module_count": len(enabled_post_loop)},
        )

    def _accepted_mechanism_rows(self, run_id: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for row in self.store.list_step_outputs(run_id):
            if row.get("step_name") != "mechanism_synthesis":
                continue
            output = row.get("output")
            if not isinstance(output, dict):
                continue
            validation = row.get("validation") if isinstance(row.get("validation"), dict) else {}
            if bool(validation.get("passed")):
                rows.append(row)
                continue
            if bool(output.get("soft_advance")) and str(output.get("soft_advance_reason") or "") == "balance_pending":
                rows.append(row)
        rows.sort(key=lambda item: (int(item.get("attempt") or 0), int(item.get("retry_index") or 0)))
        return rows

    def _chosen_path_steps(self, run_id: str) -> List[Dict[str, Any]]:
        """The accepted path the run actually took (not untaken branch alternatives),
        as audit steps. Rescue additions come from the accepted event, or — for runs
        recorded before events carried them — from the matching synthesis row."""
        from mechanistic_agent.core.mechanism_audit import chosen_path_from_events, step_for_audit

        events: List[Dict[str, Any]] = []
        after_seq = 0
        while True:
            batch = self.store.list_events(run_id, after_seq=after_seq, limit=500)
            events.extend(batch)
            if len(batch) < 500:
                break
            after_seq = int(batch[-1].get("seq") or after_seq)

        rows = self._accepted_mechanism_rows(run_id)
        steps: List[Dict[str, Any]] = []
        for payload in chosen_path_from_events(events):
            fallback: Dict[str, Any] = {}
            if not payload.get("rescue_additions"):
                wanted = sorted(str(item) for item in payload.get("resulting_state") or [])
                for row in rows:
                    output = row.get("output") if isinstance(row.get("output"), dict) else {}
                    if (
                        int(row.get("attempt") or 0) == int(payload.get("step_index") or 0)
                        and sorted(str(item) for item in output.get("resulting_state") or []) == wanted
                        and isinstance(output.get("rescue_additions"), dict)
                    ):
                        fallback = dict(output["rescue_additions"])
                        break
            steps.append(step_for_audit(payload, fallback_additions=fallback))
        return steps

    def _run_already_failed(self, state: RunState) -> bool:
        """True when the mechanism loop ended the run as failed before the audit."""
        getter = getattr(self.store, "get_run_row", None)
        if getter is None:
            return False
        try:
            row = getter(state.run_id) or {}
        except Exception:  # noqa: BLE001 - the audit must not depend on this lookup
            return False
        return str(dict(row).get("status") or "") == "failed"

    def _audit_stopped_path(self, state: RunState) -> None:
        """Audit the accepted steps of a run that paused before finishing.

        A paused run used to carry no audit at all, so a report could not tell a
        clean partial path from a broken one. The audit is marked incomplete and
        no reconciliation call is made; a resumed run emits its own final audit
        later, and readers take the last one."""
        from mechanistic_agent.core.mechanism_audit import audit_mechanism

        try:
            path_steps = self._chosen_path_steps(state.run_id)
            if not path_steps:
                return
            final_state = [str(item) for item in path_steps[-1].get("resulting_state") or state.current_state or []]
            audit = audit_mechanism(
                starting=[str(item) for item in state.run_input.starting_materials or []],
                targets=[str(item) for item in state.run_input.products or []],
                steps=path_steps,
                final_state=final_state,
                reagent_pool=self._balance_reagent_pool(state),
                declared_catalysts=list(state.run_input.catalysts or []),
                path_complete=False,
            )
            self.store.append_event(
                state.run_id,
                "mechanism_audit",
                audit,
                step_name="overall_balance_reconciliation",
            )
        except Exception:  # noqa: BLE001 - a diagnostic must never break the pause
            return

    def _run_overall_balance_reconciliation(self, state: RunState) -> None:
        from mechanistic_agent.balance import assess_balance_diagnostics
        from mechanistic_agent.core.mechanism_audit import audit_mechanism, unapplied_products

        path_steps = self._chosen_path_steps(state.run_id)
        final_state = list(state.current_state or [])
        if path_steps and path_steps[-1].get("resulting_state"):
            final_state = [str(item) for item in path_steps[-1]["resulting_state"]]

        # Count-preserving: a catalyst added mid-path that is the same species as a
        # starting material (a second AcOH) is a second equivalent, not a duplicate.
        left_species = [str(item) for item in state.run_input.starting_materials or []]
        right_species = list(final_state)
        for step in path_steps:
            additions = step.get("rescue_additions") or {}
            left_species.extend(str(item) for item in additions.get("add_reactants") or [])
            # add_products are already in the accepted resulting state (and so in the
            # final state when they survive); only ones a record kept apart count here.
            right_species.extend(unapplied_products(step))

        path_complete = not self._run_already_failed(state)
        audit = audit_mechanism(
            starting=[str(item) for item in state.run_input.starting_materials or []],
            targets=[str(item) for item in state.run_input.products or []],
            steps=path_steps,
            final_state=final_state,
            reagent_pool=self._balance_reagent_pool(state),
            declared_catalysts=list(state.run_input.catalysts or []),
            path_complete=path_complete,
        )
        self.store.append_event(
            state.run_id,
            "mechanism_audit",
            audit,
            step_name="overall_balance_reconciliation",
        )
        accepted_rows = path_steps

        initial_diagnostics = assess_balance_diagnostics(
            left_species,
            right_species,
            include_hydrogens=True,
            backend_config=state.run_config,
            left_label="overall_left",
            right_label="overall_right",
        )

        add_reactants: List[str] = []
        add_products: List[str] = []
        reconciliation_step_output: Dict[str, Any] = {
            "status": "not_needed" if initial_diagnostics.get("balanced") else "pending",
            "accepted_step_count": len(accepted_rows),
            "initial_left_species": list(left_species),
            "initial_right_species": list(right_species),
            "initial_balance": initial_diagnostics,
        }
        final_diagnostics = dict(initial_diagnostics)
        grade = "exact" if bool(initial_diagnostics.get("balanced")) else str(initial_diagnostics.get("classification") or "approximate")
        if bool(initial_diagnostics.get("balanced")) and audit.get("grade") == "reconciled":
            # Balanced only because of catalysts / recorded additions / resolved flags.
            grade = "reconciled"
        # The residual is exactly n protons from an acid/base catalyst whose conjugate
        # was not carried in the state, n whole equivalents of a pool species used in
        # excess (TFA as the solvent, or a second Grignard a later step consumed), or a
        # small species a step stopped carrying (a leaving water, a spare K+
        # counter-ion): reconciled by the audit, no LLM.
        audit_reconciled = (
            bool(
                audit.get("proton_reconciled")
                or audit.get("excess_reagent_reconciled")
                or audit.get("excess_equivalents_consumed")
                or audit.get("dropped_species")
            )
            and audit.get("grade") == "reconciled"
        )
        if audit_reconciled:
            grade = "reconciled"

        if (
            state.mode == "unverified"
            # A run that already failed has no finished equation to reconcile: asking
            # the model for missing reagents of a partial path spends a call for nothing.
            and path_complete
            and not audit_reconciled
            and not bool(initial_diagnostics.get("balanced"))
            and str(initial_diagnostics.get("classification") or "") != "invalid_species"
        ):
            self.store.append_event(
                state.run_id,
                "overall_balance_reconciliation_started",
                {
                    "accepted_step_count": len(accepted_rows),
                    "initial_balance": initial_diagnostics,
                },
                step_name="overall_balance_reconciliation",
            )
            rescue_output = self.missing_reagents_agent.executor.run_missing_reagents(
                starting=left_species,
                products=right_species,
                conditions_guidance={
                    "rescue_mode": True,
                    "overall_balance_reconciliation": True,
                    "accepted_step_count": len(accepted_rows),
                    "final_state": final_state,
                },
            )
            add_reactants = [str(item) for item in rescue_output.get("missing_reactants") or rescue_output.get("suggested_reactants") or []]
            add_products = [str(item) for item in rescue_output.get("missing_products") or rescue_output.get("suggested_products") or []]
            reconciled_left = list(left_species) + add_reactants
            reconciled_right = list(right_species) + add_products
            final_diagnostics = assess_balance_diagnostics(
                reconciled_left,
                reconciled_right,
                include_hydrogens=True,
                backend_config=state.run_config,
                left_label="overall_left",
                right_label="overall_right",
            )
            reconciliation_step_output = {
                **reconciliation_step_output,
                **rescue_output,
                "status": str(rescue_output.get("status") or "completed"),
                "add_reactants": add_reactants,
                "add_products": add_products,
                "reconciled_left_species": reconciled_left,
                "reconciled_right_species": reconciled_right,
                "final_balance": final_diagnostics,
            }
            if bool(final_diagnostics.get("balanced")) and (add_reactants or add_products):
                grade = "reconciled"
            elif str(final_diagnostics.get("classification") or "") == "invalid_species":
                grade = "invalid_species"
            else:
                grade = "approximate"

            reconciliation_step = StepResult(
                step_name="overall_balance_reconciliation",
                tool_name="predict_missing_reagents",
                output=reconciliation_step_output,
                source="llm",
            )
            self._record_step(state, reconciliation_step)
        elif str(initial_diagnostics.get("classification") or "") == "invalid_species":
            grade = "invalid_species"
        elif not bool(initial_diagnostics.get("balanced")) and not audit_reconciled:
            grade = "approximate"

        overall_balance = {
            "grade": grade,
            "balanced": bool(final_diagnostics.get("balanced")) or audit_reconciled,
            "accepted_step_count": len(accepted_rows),
            "initial_balance": initial_diagnostics,
            "final_balance": final_diagnostics,
            "add_reactants": add_reactants,
            "add_products": add_products,
            "final_state": final_state,
            "audit": audit,
        }
        self.store.append_event(
            state.run_id,
            "overall_balance_reconciled",
            overall_balance,
            step_name="overall_balance_reconciliation",
        )

    def _run_past_failure_reevaluation(self, state: RunState) -> None:
        """Re-evaluate soft-accepted mechanism steps after the loop completes.

        For each step_output row where ``output.soft_advance == True``, this
        method attempts to re-run the deterministic validators (atom_balance,
        state_progress) with any corrections that can be inferred from the
        subsequent accepted steps. If the step now passes validation it is
        marked with ``reevaluated_passed = True`` in its output so the
        completion logic can count it.

        Algorithm
        ---------
        1. Collect all soft-advance rows from step_outputs in attempt order.
        2. For each soft row, build a corrected ``resulting_state`` from the
           *next* validated step's ``current_state`` snapshot (i.e. what the
           harness had when the following step started).  If the atom balance
           passes with that state, mark the step corrected.
        3. Persist an updated step_output row and an event for observability.
        """
        step_outputs = self.store.list_step_outputs(state.run_id)
        soft_rows = [
            row for row in step_outputs
            if row.get("step_name") == "mechanism_synthesis"
            and isinstance(row.get("output"), dict)
            and bool((row.get("output") or {}).get("soft_advance"))
        ]
        if not soft_rows:
            return

        soft_rows.sort(key=lambda r: (int(r.get("attempt") or 0), int(r.get("retry_index") or 0)))

        # Build a list of confirmed mechanism states (from fully-validated steps).
        validated_rows = [
            row for row in step_outputs
            if row.get("step_name") == "mechanism_synthesis"
            and isinstance(row.get("validation"), dict)
            and bool((row.get("validation") or {}).get("passed"))
        ]
        validated_rows.sort(
            key=lambda r: (int(r.get("attempt") or 0), int(r.get("retry_index") or 0))
        )

        self.store.append_event(
            state.run_id,
            "past_failure_reevaluation_started",
            {
                "soft_step_count": len(soft_rows),
                "validated_step_count": len(validated_rows),
            },
            step_name="past_failure_reevaluation",
        )

        fixed_count = 0
        for soft_row in soft_rows:
            soft_attempt = int(soft_row.get("attempt") or 0)
            soft_output = dict(soft_row.get("output") or {})
            soft_smiles = str(soft_output.get("intermediate_smiles") or "").strip()
            soft_resulting = list(soft_output.get("resulting_state") or [])

            # Strategy: find the next validated step that has a higher attempt index.
            # Use the current_state of that next step as the corrected resulting_state.
            next_validated = next(
                (
                    r for r in validated_rows
                    if int(r.get("attempt") or 0) > soft_attempt
                ),
                None,
            )

            corrected_resulting: Optional[List[str]] = None
            if next_validated is not None:
                next_output = dict(next_validated.get("output") or {})
                prev_state = list(next_output.get("current_state") or [])
                if prev_state:
                    corrected_resulting = prev_state

            candidate_resulting = corrected_resulting or soft_resulting
            if not candidate_resulting:
                continue

            # Re-run atom_balance and state_progress validators.
            current_state_for_step = list(
                soft_output.get("current_state") or state.run_input.starting_materials or []
            )
            validation_payload: Dict[str, Any] = {
                "current_state": current_state_for_step,
                "intermediate_smiles": soft_smiles,
                "resulting_state": candidate_resulting,
                "reaction_smirks": "",
                "electron_pushes": [],
            }
            validation_result = validate_mechanism_step_output(
                validation_payload,
                dbe_policy="soft",
                enabled_validators={"atom_balance_validation", "state_progress_validation"},
                run_config=state.run_config,
            )
            passed = validation_result.passed if validation_result else False

            # Update the soft step output with reevaluation result.
            updated_output = {
                **soft_output,
                "reevaluated": True,
                "reevaluated_passed": passed,
                "reevaluated_resulting_state": candidate_resulting,
                "reevaluated_from_next_step_attempt": int(next_validated.get("attempt") or 0)
                if next_validated
                else None,
            }
            if passed:
                updated_output["soft_advance"] = False
                fixed_count += 1

            self.store.append_event(
                state.run_id,
                "past_failure_step_reevaluated",
                {
                    "soft_attempt": soft_attempt,
                    "reevaluated_passed": passed,
                    "corrected_resulting_state": candidate_resulting,
                    "original_soft_smiles": soft_smiles,
                },
                step_name="past_failure_reevaluation",
            )

            # Persist updated step_output using the store's upsert method.
            self.store.upsert_step_output(
                run_id=state.run_id,
                step_name="mechanism_synthesis",
                attempt=soft_attempt,
                retry_index=int(soft_row.get("retry_index") or 0),
                output=updated_output,
                validation={"passed": passed, "soft_advance_reevaluated": True},
                source="deterministic",
            )

        self.store.append_event(
            state.run_id,
            "past_failure_reevaluation_completed",
            {
                "soft_step_count": len(soft_rows),
                "fixed_count": fixed_count,
                "remaining_unfixed": len(soft_rows) - fixed_count,
            },
            step_name="past_failure_reevaluation",
        )

    def _run_post_step_modules(
        self,
        state: RunState,
        chosen: BranchCandidate,
        harness: Optional[HarnessConfig] = None,
        loop_start: Optional[float] = None,
    ) -> None:
        """Run post-step modules after a validated mechanism step."""
        if harness is not None:
            enabled_post = [
                m for m in harness.enabled_post_step()
                if m.group_key != "validators"  # Validators run during _try_candidate_with_retries
            ]
        else:
            enabled_post = None

        if enabled_post is not None:
            for module in enabled_post:
                if module.id == "reflection":
                    self._mark_step_started(
                        state,
                        step_name="reflection",
                        tool_name="reflection_agent",
                        attempt=state.step_index,
                    )
                    reflection = self.reflection_agent.run(state, chosen.mechanism_output)
                    reflection.attempt = state.step_index
                    self._record_step(state, reflection)
                elif module.id == "step_atom_mapping":
                    if self._runtime_budget_guard_triggered(
                        state,
                        loop_start=loop_start,
                        step_name="step_atom_mapping",
                        fraction=0.10,
                    ):
                        self.store.append_event(
                            state.run_id,
                            "step_mapping_skipped_runtime_guard",
                            {"step_index": state.step_index},
                            step_name="step_atom_mapping",
                        )
                        continue
                    self._run_step_mapping(state, chosen)
                elif module.custom:
                    context: Dict[str, Any] = {"mechanism_output": chosen.mechanism_output}
                    custom_result = self._run_custom_module(state, module, context)
                    custom_result.attempt = state.step_index
                    self._record_step(state, custom_result)
        else:
            # Legacy path: reflection always, step_mapping if enabled.
            self._mark_step_started(
                state,
                step_name="reflection",
                tool_name="reflection_agent",
                attempt=state.step_index,
            )
            reflection = self.reflection_agent.run(state, chosen.mechanism_output)
            reflection.attempt = state.step_index
            self._record_step(state, reflection)
            if state.run_config.step_mapping_enabled:
                if self._runtime_budget_guard_triggered(
                    state,
                    loop_start=loop_start,
                    step_name="step_atom_mapping",
                    fraction=0.10,
                ):
                    self.store.append_event(
                        state.run_id,
                        "step_mapping_skipped_runtime_guard",
                        {"step_index": state.step_index},
                        step_name="step_atom_mapping",
                    )
                    return
                self._run_step_mapping(state, chosen)

    def _run_step_mapping(self, state: RunState, chosen: BranchCandidate) -> None:
        """Run step atom mapping for the chosen candidate."""
        mapping_current = [str(x) for x in (chosen.mechanism_output or {}).get("current_state") or []]
        mapping_resulting = [str(x) for x in (chosen.mechanism_output or {}).get("resulting_state") or []]
        if mapping_current and mapping_resulting:
            self._mark_step_started(
                state,
                step_name="step_atom_mapping",
                tool_name="attempt_atom_mapping_for_step",
                attempt=state.step_index,
            )
            step_mapping = self.mapping_agent.run_step_mapping(
                state,
                current_state=mapping_current,
                resulting_state=mapping_resulting,
            )
            step_mapping.attempt = state.step_index
            self._record_step(state, step_mapping)
            compact = (step_mapping.output or {}).get("compact_mapped_atoms") or []
            state.latest_step_mapping = {
                "step_index": state.step_index,
                "current_state": list((step_mapping.output or {}).get("current_state") or mapping_current),
                "resulting_state": list((step_mapping.output or {}).get("resulting_state") or mapping_resulting),
                "mapped_atoms": compact[:12],
                "species_lineage_summary": list((step_mapping.output or {}).get("species_lineage_summary") or [])[:8],
                "unmapped_atoms": (step_mapping.output or {}).get("unmapped_atoms", [])[:12],
                "confidence": (step_mapping.output or {}).get("confidence"),
            }
            self.store.append_event(
                state.run_id,
                "step_mapping_generated",
                {
                    "step_index": state.step_index,
                    "mapped_atom_count": len(compact),
                    "confidence": (step_mapping.output or {}).get("confidence"),
                },
                step_name="step_atom_mapping",
            )

    def execute_run(self, run_id: str, stop_event: threading.Event) -> None:
        # A step that raised before _record_step() would leave its live
        # call-recording context open on this thread; never let it outlive
        # the run (Observatory PRD §13 M0b).
        close_call_context()
        try:
            self._execute_run_inner(run_id, stop_event)
        finally:
            close_call_context()

    def _emit_step_cap_reached(self, state: RunState) -> bool:
        """Record and loudly log a run that ended because it used every allowed step."""
        cap = max(1, int(state.run_config.max_steps or DEFAULT_MAX_STEPS))
        steps = int(state.step_index or 0)
        if steps < cap:
            return False
        case_id = (
            str(getattr(state.run_config, "runtime_trace_label", "") or "").strip()
            or str(getattr(state.run_input, "example_id", "") or "").strip()
            or None
        )
        self.store.append_event(
            state.run_id,
            "step_cap_reached",
            {
                "cap": cap,
                "steps": steps,
                "run_id": state.run_id,
                "case_id": case_id,
                "cap_source": state.run_config.max_steps_source,
                "catalysis_step_cap_reached": state.run_config.max_steps_source == "catalytic",
            },
        )
        line = f"WARNING step cap reached: run={state.run_id} case={case_id or '-'} cap={cap} steps={steps}"
        # Printed (not logged) so it shows in eval/bridge logs whatever the
        # logging configuration; exactly one line per capped run.
        try:
            print(line, file=sys.stderr, flush=True)
        except Exception:  # pragma: no cover - stderr closed
            pass
        return True

    def _execute_run_inner(self, run_id: str, stop_event: threading.Event) -> None:
        run_row = self.store.get_run_row(run_id)
        if run_row is None:
            return

        state = self._build_state(run_row)

        # Ralph mode is an outer orchestration loop that spawns full child attempts.
        if (
            state.run_config.orchestration_mode == "ralph"
            and not state.run_config.ralph_parent_run_id
        ):
            prior_status = str(run_row.get("status") or "pending")
            self.store.set_run_status(run_id, "running")
            if prior_status == "paused":
                self.store.append_event(
                    run_id,
                    "run_resumed",
                    {
                        "mode": state.mode,
                        "input": asdict(state.run_input),
                        "config": asdict(state.run_config),
                        "resume_step_index": state.step_index,
                    },
                )
            else:
                self.store.append_event(
                    run_id,
                    "run_started",
                    {
                        "mode": state.mode,
                        "input": asdict(state.run_input),
                        "config": asdict(state.run_config),
                    },
                )
            try:
                from .ralph_orchestrator import RalphOrchestrator

                RalphOrchestrator(store=self.store, coordinator=self).run(
                    parent_run_id=run_id,
                    parent_row=run_row,
                    state=state,
                    stop_event=stop_event,
                )
                return
            except Exception as exc:  # pragma: no cover - defensive
                self.store.set_run_status(run_id, "failed")
                self.store.append_event(
                    run_id,
                    "run_failed",
                    {"reason": "ralph_uncaught_exception", "error": str(exc)},
                )
                return

        harness = self._resolve_harness(state)
        self._apply_harness_run_config_defaults(
            state,
            harness,
            raw_config=run_row.get("config") if isinstance(run_row.get("config"), dict) else {},
        )
        self._configure_decision_policy(state, harness)

        # Set thread-local model context so tool functions can read model config.
        model_context.set_run_context(
            step_models=state.run_config.step_models,
            step_reasoning=state.run_config.step_reasoning,
            active_model=state.run_config.model,
            model_family=state.run_config.model_family,
            reasoning_level=state.run_config.reasoning_level,
            api_keys=state.run_config.api_keys,
            few_shot_policies=harness.few_shot_policies_by_call(),
            zero_data_retention=state.run_config.zero_data_retention,
        )

        prior_status = str(run_row.get("status") or "pending")
        self.store.set_run_status(run_id, "running")
        self._trace(
            state,
            (
                f"RUN_START mode={state.mode} topology={state.run_config.coordination_topology} "
                f"starting={self._short_smiles_list(state.run_input.starting_materials)} "
                f"products={self._short_smiles_list(state.run_input.products)}"
            ),
        )
        if prior_status == "paused":
            # If resuming from a last_chance_backtrack pause with decision="continue",
            # reconstruct the pending alternative and revert state to the branch point.
            latest_pause = self.store.get_latest_run_pause(run_id)
            if (
                latest_pause
                and latest_pause.get("reason") == "last_chance_backtrack"
                and latest_pause.get("decision") == "continue"
            ):
                details = latest_pause.get("details") or {}
                alt_data = details.get("pending_alternative") or {}
                if alt_data:
                    state.pending_resume_candidate = BranchCandidate(
                        rank=int(alt_data.get("rank") or 99),
                        intermediate_smiles=str(alt_data.get("intermediate_smiles") or ""),
                        intermediate_output=dict(alt_data.get("intermediate_output") or {}),
                        mechanism_output=dict(alt_data.get("mechanism_output") or {}),
                        resulting_state=list(alt_data.get("resulting_state") or []),
                    )
                    state.current_state = list(details.get("revert_current_state") or state.current_state)
                    state.previous_intermediates = list(
                        details.get("revert_previous_intermediates") or state.previous_intermediates
                    )
                    state.step_index = int(details.get("revert_to_step") or state.step_index)
                    # With persisted alternatives, take this one off its branch
                    # point exactly as _backtrack would (no-op for legacy runs).
                    state.pending_resume_candidate = self._consume_resumed_alternative(
                        state, state.pending_resume_candidate
                    )
                    revert_template_guidance = details.get("revert_template_guidance_state")
                    if isinstance(revert_template_guidance, dict):
                        state.template_guidance_state = TemplateGuidanceState.from_dict(
                            revert_template_guidance
                        )
                        self._emit_template_guidance_state(state)

            self.store.append_event(
                run_id,
                "run_resumed",
                {
                    "mode": state.mode,
                    "input": asdict(state.run_input),
                    "config": asdict(state.run_config),
                    "resume_step_index": state.step_index,
                },
            )
        else:
            self.store.append_event(
                run_id,
                "run_started",
                {
                    "mode": state.mode,
                    "input": asdict(state.run_input),
                    "config": asdict(state.run_config),
                },
            )
            _scratchpad_init(
                self._scratchpad_root(),
                run_id,
                state.run_input.starting_materials,
                state.run_input.products,
            )

        try:
            self._run_initial_phase(state, harness)

            if state.mode == "verified":
                self.store.append_event(
                    run_id,
                    "awaiting_manual_steps",
                    {"next_step_index": state.step_index + 1},
                )
                # verified mode now requires human step submission and validation.
                self.store.set_run_status(run_id, "running")
                return

            self._run_mechanism_loop(state, stop_event, harness)

            if not state.paused:
                # Run post-loop phase (e.g. past-failure re-evaluation) before
                # making final pass/fail judgement.
                self._run_post_loop_phase(state, harness)
                if not state.paused and state.mode == "unverified":
                    self._run_overall_balance_reconciliation(state)

            if state.paused:
                if state.mode == "unverified":
                    self._audit_stopped_path(state)
                return
            if hasattr(self.store, "get_run_row"):
                post_loop = self.store.get_run_row(run_id)  # type: ignore[attr-defined]
                if isinstance(post_loop, dict) and str(post_loop.get("status") or "") in {"failed", "completed", "stopped"}:
                    return

            if stop_event.is_set() or state.stop_requested:
                self.store.set_run_status(run_id, "stopped")
                self.store.append_event(run_id, "run_stopped", {"reason": "stop_requested"})
                return

            events = self.store.list_events(run_id)
            reached_runtime_limit = any(
                str(event.get("event_type") or "") == "runtime_limit"
                for event in events
            )
            step_outputs = self.store.list_step_outputs(run_id)
            mechanism_steps = [
                row
                for row in step_outputs
                if row.get("step_name") == "mechanism_synthesis"
                and isinstance(row.get("validation"), dict)
                and bool(row["validation"].get("passed"))
            ]
            all_accepted_steps = self._accepted_mechanism_rows(run_id)

            if not all_accepted_steps and not mechanism_steps:
                # No valid steps at all — check if we have only soft steps to at
                # least count the attempt for diagnostics.
                soft_only = [
                    row
                    for row in step_outputs
                    if row.get("step_name") == "mechanism_synthesis"
                    and isinstance(row.get("output"), dict)
                    and bool((row.get("output") or {}).get("soft_advance"))
                ]
                if not soft_only:
                    self.store.set_run_status(run_id, "failed")
                    self.store.append_event(
                        run_id,
                        "run_failed",
                        {
                            "reason": (
                                "runtime_limit_reached"
                                if reached_runtime_limit
                                else "no_valid_mechanism_steps_generated"
                            )
                        },
                    )
                    return
                # Has only unvalidated soft steps — still treat as failed but
                # include count for diagnostics.
                self.store.set_run_status(run_id, "failed")
                self.store.append_event(
                    run_id,
                    "run_failed",
                    {
                        "reason": "no_validated_mechanism_steps",
                        "soft_advance_steps": len(soft_only),
                    },
                )
                return

            if not mechanism_steps and not all_accepted_steps:
                self.store.set_run_status(run_id, "failed")
                self.store.append_event(
                    run_id,
                    "run_failed",
                    {
                        "reason": (
                            "runtime_limit_reached"
                            if reached_runtime_limit
                            else "no_valid_mechanism_steps_generated"
                        )
                    },
                )
                return

            has_completion = state.declared_complete or any(
                bool((row.get("output") or {}).get("contains_target_product"))
                for row in all_accepted_steps
            )
            if has_completion:
                self.store.set_run_status(run_id, "completed")
                self.store.append_event(
                    run_id,
                    "run_completed",
                    {
                        "mode": state.mode,
                        "mechanism_steps": len(mechanism_steps),
                        "validated_only": len(all_accepted_steps) == len(mechanism_steps),
                    },
                )
                return

            cap_reached = (not reached_runtime_limit) and self._emit_step_cap_reached(state)
            self.store.set_run_status(run_id, "failed")
            self.store.append_event(
                run_id,
                "run_failed",
                {
                    "reason": (
                        "runtime_limit_reached"
                        if reached_runtime_limit
                        else "completion_not_reached_within_limits"
                    ),
                    "validated_mechanism_steps": len(mechanism_steps),
                    "step_cap_reached": bool(cap_reached),
                },
            )
        except _RunPaused:
            return
        except Exception as exc:  # pragma: no cover - defensive
            self.store.set_run_status(run_id, "failed")
            self.store.append_event(
                run_id,
                "run_failed",
                {
                    "reason": "uncaught_exception",
                    "error": str(exc),
                    "step_index": state.step_index + 1,
                    "phase": "coordinator_execute",
                },
            )
        finally:
            try:
                terminal_row = self.store.get_run_row(run_id)
                terminal_status = str((terminal_row or {}).get("status") or "")
                self._trace(
                    state,
                    f"RUN_END status={terminal_status or 'unknown'} final_state={self._short_smiles_list(state.current_state)}",
                )
                if terminal_status in {"completed", "failed", "stopped"}:
                    self._emit_chemistry_backend_summary_event(state)
            except Exception:
                # Telemetry summary must never break run completion/failure handling.
                pass
            model_context.clear_run_context()


class RunManager:
    """Background execution manager for run coordinator threads."""

    def __init__(self, coordinator: RunCoordinator) -> None:
        self.coordinator = coordinator
        self._threads: Dict[str, threading.Thread] = {}
        self._stops: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def start(self, run_id: str) -> None:
        with self._lock:
            existing = self._threads.get(run_id)
            if existing and existing.is_alive():
                return
            stop_event = threading.Event()
            thread = threading.Thread(
                target=self.coordinator.execute_run,
                args=(run_id, stop_event),
                daemon=True,
            )
            self._stops[run_id] = stop_event
            self._threads[run_id] = thread
            thread.start()

    def stop(self, run_id: str) -> bool:
        with self._lock:
            stop_event = self._stops.get(run_id)
            if stop_event is None:
                return False
            stop_event.set()
            return True

    def is_running(self, run_id: str) -> bool:
        with self._lock:
            thread = self._threads.get(run_id)
            return bool(thread and thread.is_alive())
