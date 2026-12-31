"""Typed contracts for the local-first mechanistic runtime."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple


# Harness for new runs that name none (CLI run/eval, API, runtime). Stored runs without a
# harness_name ran on "default" and still resolve there. scripts/chemillusion_runtime_bump.py
# reads this line as ChemIllusion's product harness.
PRIMARY_HARNESS = "threaded_unified"

# Mechanism step cap for runs that set none (CLI run/eval/baseline, API, embedded runtime).
# ChemIllusion clamps product runs to the same 14 (MAX_STEPS_LIMIT in its
# backend/app/schemas/mechanism_submission.py).
DEFAULT_MAX_STEPS = 14
# Step cap for a run whose starting pool holds a transition-metal catalyst and that sets
# no max_steps (core/catalysis.py; PRD_catalysis_handling R4.1). Covers ~95% of FlowER
# Pd mechanisms (87% fit in 14).
CATALYTIC_MAX_STEPS = 22
# Wall-clock limit per run for runs that set none (raised from 1200 s with the 14-step cap so a
# full-length run is not cut off by time first; ChemIllusion sends no runtime and inherits it).
DEFAULT_MAX_RUNTIME_SECONDS = 1800.0

RunMode = Literal["verified", "unverified"]
RunStatus = Literal["pending", "running", "paused", "completed", "failed", "stopped"]
TemplateGuidanceMode = Literal["active", "weak", "disabled", "no_match"]
ModuleKind = Literal["llm", "deterministic", "decision", "text_completion"]
ModulePhase = Literal["pre_loop", "post_step", "loop", "post_loop"]
FewShotSelectionStrategy = Literal["top_score", "most_recent", "first"]
# Quality levels for a few-shot example's source run.
# clean  — no soft-advance steps, no validation failures
# soft   — had soft-advance steps (e.g. atom_balance failures proceeded)
# failed — run ended in failure before completion (partial trace)
FewShotRunQuality = Literal["clean", "soft", "failed"]
# Numeric weights used when sorting few-shot examples.
FEWSHOT_QUALITY_WEIGHT: dict = {"clean": 0.0, "soft": -0.15, "failed": -0.30}
OrchestrationMode = Literal["standard", "ralph"]
CoordinationTopology = Literal["sas", "centralized_mas", "independent_mas", "decentralized_mas"]
AdaptiveHarnessMode = Literal["off", "conservative"]
HarnessStrategy = Literal["latest", "portfolio", "mutate"]
BabysitMode = Literal["off", "advisory"]
RalphLane = Literal["topology", "harness", "prompt", "few_shot"]
RalphStopReason = Literal[
    "completed",
    "max_iterations",
    "max_runtime_seconds",
    "max_cost_usd",
    "repeat_failure_signature_limit",
    "no_mutation_actions_remaining",
    "manual_stop",
    "unsafe_validator_state",
    "run_failed",
]


@dataclass(slots=True)
class StepValidationCheck:
    """A single deterministic check outcome."""

    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StepValidationResult:
    """Validation result for a step output."""

    checks: List[StepValidationCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [
                {"name": check.name, "passed": check.passed, "details": check.details}
                for check in self.checks
            ],
        }


@dataclass(slots=True)
class StepResult:
    """Normalized step output recorded for a run."""

    step_name: str
    tool_name: str
    output: Dict[str, Any]
    model: Optional[str] = None
    reasoning_level: Optional[str] = None
    attempt: int = 1
    retry_index: int = 0
    # "jev" = answered by a decision model (counted separately in call_summary).
    source: Literal["llm", "human", "deterministic", "jev"] = "llm"
    validation: Optional[StepValidationResult] = None
    token_usage: Optional[Dict[str, int]] = None
    cost: Optional[Dict[str, float]] = None


@dataclass(slots=True)
class VerificationDecision:
    """Human decision for a step in verified mode."""

    run_id: str
    step_name: str
    decision: Literal["accept", "reject"]
    rationale: Optional[str] = None
    decided_by: Optional[str] = None
    attempt: Optional[int] = None


@dataclass(slots=True)
class FeedbackRecord:
    """Feedback payload for step/run outcomes."""

    run_id: str
    step_name: Optional[str]
    rating: Optional[int]
    label: Optional[str]
    comment: Optional[str]
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class BranchCandidate:
    """A validated candidate at a branch point."""

    rank: int
    intermediate_smiles: str
    intermediate_output: Dict[str, Any] = field(default_factory=dict)
    mechanism_output: Dict[str, Any] = field(default_factory=dict)
    resulting_state: List[str] = field(default_factory=list)
    validation_summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def candidate_id(self) -> Optional[str]:
        """Stable id assigned at proposal time (Observatory PRD §13.4).

        Lives in ``intermediate_output`` (the proposal dict) so it survives
        ``to_persisted_dict`` round trips without a schema change.
        """
        value = (self.intermediate_output or {}).get("candidate_id")
        return str(value) if isinstance(value, str) and value.strip() else None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "intermediate_smiles": self.intermediate_smiles,
            "resulting_state": self.resulting_state,
        }

    def to_persisted_dict(self) -> Dict[str, Any]:
        """Full JSON-safe form (everything ``_backtrack`` needs to re-apply it)."""
        return {
            "rank": self.rank,
            "intermediate_smiles": self.intermediate_smiles,
            "intermediate_output": dict(self.intermediate_output or {}),
            "mechanism_output": dict(self.mechanism_output or {}),
            "resulting_state": list(self.resulting_state or []),
            "validation_summary": dict(self.validation_summary or {}),
        }

    @classmethod
    def from_persisted_dict(cls, data: Dict[str, Any]) -> "BranchCandidate":
        payload = dict(data or {})
        return cls(
            rank=int(payload.get("rank") or 0),
            intermediate_smiles=str(payload.get("intermediate_smiles") or ""),
            intermediate_output=dict(payload.get("intermediate_output") or {}),
            mechanism_output=dict(payload.get("mechanism_output") or {}),
            resulting_state=[str(s) for s in (payload.get("resulting_state") or [])],
            validation_summary=dict(payload.get("validation_summary") or {}),
        )


@dataclass(slots=True)
class BranchPoint:
    """Records a step where multiple validated candidates existed."""

    step_index: int
    current_state: List[str] = field(default_factory=list)
    previous_intermediates: List[str] = field(default_factory=list)
    template_guidance_snapshot: Optional[Dict[str, Any]] = None
    chosen_candidate: Optional[BranchCandidate] = None
    alternatives: List[BranchCandidate] = field(default_factory=list)
    exhausted: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "current_state": self.current_state,
            "chosen_rank": self.chosen_candidate.rank if self.chosen_candidate else None,
            "alternative_count": len(self.alternatives),
            "has_template_guidance_snapshot": bool(self.template_guidance_snapshot),
            "exhausted": self.exhausted,
        }

    def to_persisted_dict(self) -> Dict[str, Any]:
        """Full JSON-safe form including the untried alternatives (resume)."""
        return {
            "step_index": self.step_index,
            "current_state": list(self.current_state),
            "previous_intermediates": list(self.previous_intermediates),
            "template_guidance_snapshot": (
                dict(self.template_guidance_snapshot)
                if isinstance(self.template_guidance_snapshot, dict)
                else None
            ),
            "chosen_candidate": (
                self.chosen_candidate.to_persisted_dict() if self.chosen_candidate is not None else None
            ),
            "alternatives": [alt.to_persisted_dict() for alt in self.alternatives],
            "exhausted": self.exhausted,
        }

    @classmethod
    def from_persisted_dict(cls, data: Dict[str, Any]) -> "BranchPoint":
        payload = dict(data or {})
        chosen = payload.get("chosen_candidate")
        guidance = payload.get("template_guidance_snapshot")
        return cls(
            step_index=int(payload.get("step_index") or 0),
            current_state=[str(s) for s in (payload.get("current_state") or [])],
            previous_intermediates=[str(s) for s in (payload.get("previous_intermediates") or [])],
            template_guidance_snapshot=dict(guidance) if isinstance(guidance, dict) else None,
            chosen_candidate=BranchCandidate.from_persisted_dict(chosen) if isinstance(chosen, dict) else None,
            alternatives=[
                BranchCandidate.from_persisted_dict(alt)
                for alt in (payload.get("alternatives") or [])
                if isinstance(alt, dict)
            ],
            exhausted=bool(payload.get("exhausted")),
        )


@dataclass(slots=True)
class FailedPath:
    """Records a failed exploration path for UI display."""

    branch_step_index: int
    candidate_rank: int
    steps_taken: List[Dict[str, Any]] = field(default_factory=list)
    failure_reason: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "branch_step_index": self.branch_step_index,
            "candidate_rank": self.candidate_rank,
            "steps_taken": self.steps_taken,
            "failure_reason": self.failure_reason,
        }


@dataclass(slots=True)
class FewShotSelectionConfig:
    """Harness-controlled policy for selecting active few-shot examples."""

    enabled: bool = True
    max_examples: int = 4
    selection_strategy: FewShotSelectionStrategy = "top_score"
    min_score: Optional[float] = None
    # Prefer examples from clean runs (no soft-advance steps).
    # When True, clean examples rank above soft/failed ones.  When there are
    # fewer than `min_clean_for_preference` clean examples available, the
    # preference is relaxed and all examples are considered together so the
    # pool is never artificially starved early in the system's life.
    prefer_clean_traces: bool = True
    min_clean_for_preference: int = 2

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "enabled": self.enabled,
            "max_examples": self.max_examples,
            "selection_strategy": self.selection_strategy,
            "prefer_clean_traces": self.prefer_clean_traces,
            "min_clean_for_preference": self.min_clean_for_preference,
        }
        if self.min_score is not None:
            payload["min_score"] = self.min_score
        return payload

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "FewShotSelectionConfig":
        payload = dict(data or {})
        raw_strategy = str(payload.get("selection_strategy") or "top_score").strip().lower()
        strategy: FewShotSelectionStrategy = "top_score"
        if raw_strategy in {"top_score", "most_recent", "first"}:
            strategy = raw_strategy  # type: ignore[assignment]

        raw_max_examples = payload.get("max_examples", 4)
        try:
            max_examples = max(0, int(raw_max_examples))
        except (TypeError, ValueError):
            max_examples = 4

        min_score = payload.get("min_score")
        try:
            min_score_value = float(min_score) if min_score is not None else None
        except (TypeError, ValueError):
            min_score_value = None

        raw_min_clean = payload.get("min_clean_for_preference", 2)
        try:
            min_clean = max(0, int(raw_min_clean))
        except (TypeError, ValueError):
            min_clean = 2

        return cls(
            enabled=bool(payload.get("enabled", True)),
            max_examples=max_examples,
            selection_strategy=strategy,
            min_score=min_score_value,
            prefer_clean_traces=bool(payload.get("prefer_clean_traces", True)),
            min_clean_for_preference=min_clean,
        )


@dataclass(slots=True)
class TopologyProfile:
    """Configuration for a coordination topology strategy."""

    agent_count: int = 1
    max_candidates_per_agent: int = 3
    peer_rounds: int = 0
    aggregation_mode: str = "orchestrator_select"
    consensus_key: str = "reaction_smirks"
    consensus_fallback_key: str = "intermediate_smiles"
    description: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "agent_count": self.agent_count,
            "max_candidates_per_agent": self.max_candidates_per_agent,
            "peer_rounds": self.peer_rounds,
            "aggregation_mode": self.aggregation_mode,
            "consensus_key": self.consensus_key,
            "consensus_fallback_key": self.consensus_fallback_key,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TopologyProfile":
        d = dict(data or {})
        return cls(
            agent_count=max(1, int(d.get("agent_count") or 1)),
            max_candidates_per_agent=max(1, int(d.get("max_candidates_per_agent") or 3)),
            peer_rounds=max(0, int(d.get("peer_rounds") or 0)),
            aggregation_mode=str(d.get("aggregation_mode") or "orchestrator_select"),
            consensus_key=str(d.get("consensus_key") or "reaction_smirks"),
            consensus_fallback_key=str(d.get("consensus_fallback_key") or "intermediate_smiles"),
            description=str(d.get("description") or ""),
        )


@dataclass(slots=True)
class ModuleSpec:
    """Specification for a single pipeline module in the harness."""

    id: str
    label: str
    kind: ModuleKind
    phase: ModulePhase
    enabled: bool = True
    step: int = 0
    agent_class: str = ""
    tool_function: str = ""
    step_name: str = ""
    tool_name: str = ""
    validator_skill: Optional[str] = None
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    movable: bool = True
    removable: bool = True
    config_gate: Optional[str] = None
    prompt_call_name: Optional[str] = None
    group_key: Optional[str] = None
    description: str = ""
    io_schema: Optional[Dict[str, Any]] = None
    custom: bool = False
    prompt_text: Optional[str] = None
    code_text: Optional[str] = None
    few_shot: Optional[FewShotSelectionConfig] = None

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "step": self.step,
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "phase": self.phase,
            "enabled": self.enabled,
            "agent_class": self.agent_class,
            "tool_function": self.tool_function,
            "step_name": self.step_name,
            "tool_name": self.tool_name,
            "validator_skill": self.validator_skill,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "movable": self.movable,
            "removable": self.removable,
            "config_gate": self.config_gate,
            "prompt_call_name": self.prompt_call_name,
            "group_key": self.group_key,
            "description": self.description,
        }
        if self.io_schema is not None:
            d["io_schema"] = self.io_schema
        if self.custom:
            d["custom"] = True
        if self.prompt_text is not None:
            d["prompt_text"] = self.prompt_text
        if self.code_text is not None:
            d["code_text"] = self.code_text
        if self.few_shot is not None:
            d["few_shot"] = self.few_shot.as_dict()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModuleSpec":
        return cls(
            id=str(data.get("id") or ""),
            label=str(data.get("label") or ""),
            kind=str(data.get("kind") or "deterministic"),  # type: ignore[arg-type]
            phase=str(data.get("phase") or "pre_loop"),  # type: ignore[arg-type]
            enabled=bool(data.get("enabled", True)),
            step=int(data.get("step") or 0),
            agent_class=str(data.get("agent_class") or ""),
            tool_function=str(data.get("tool_function") or ""),
            step_name=str(data.get("step_name") or data.get("id") or ""),
            tool_name=str(data.get("tool_name") or ""),
            validator_skill=data.get("validator_skill"),
            inputs=list(data.get("inputs") or []),
            outputs=list(data.get("outputs") or []),
            movable=bool(data.get("movable", True)),
            removable=bool(data.get("removable", True)),
            config_gate=data.get("config_gate"),
            prompt_call_name=data.get("prompt_call_name"),
            group_key=data.get("group_key"),
            description=str(data.get("description") or ""),
            io_schema=data.get("io_schema"),
            custom=bool(data.get("custom", False)),
            prompt_text=data.get("prompt_text"),
            code_text=data.get("code_text"),
            few_shot=FewShotSelectionConfig.from_dict(data.get("few_shot")) if data.get("few_shot") is not None else None,
        )


LOOP_STATE_MAPPING_MODES = ("stripped", "mapped")


def normalize_loop_state_mapping(value: Any) -> str:
    """Return a valid ``loop_state_mapping`` mode; unknown values fall back to stripped."""
    text = str(value or "").strip().lower()
    return text if text in LOOP_STATE_MAPPING_MODES else "stripped"


def _coerce_flag(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


# ---------------------------------------------------------------------------
# Decision policy (PRD §17). Only ``reaction_type`` is wired today; the other
# keys are accepted, validated and round-tripped so harness files can carry
# them, but the runtime ignores them until their milestone lands.
# ---------------------------------------------------------------------------
DECISION_POLICY_ENUMS: Dict[str, Tuple[str, ...]] = {
    "conditions": ("llm", "jev"),
    "global_mapping": ("llm", "rdkit_jev_llm_fallback", "disabled"),
    "step_mapping": ("llm", "identity_rdkit_jev_llm_fallback", "disabled"),
    "reaction_type": ("llm", "jev"),
    "missing_reagents_gate": ("balance_only", "balance_plus_noul"),
    "candidate_ranker": ("generator", "consensus", "jev", "llm_judge"),
}
DECISION_POLICY_WIRED_KEYS: Tuple[str, ...] = ("reaction_type",)
SHADOW_RANKERS = ("generator", "consensus", "jev", "llm_judge")
JEV_THRESHOLD_KEYS: Tuple[str, ...] = (
    "mapping_accept_probability",
    "mapping_min_margin",
    "reaction_type_active_probability",
    "reaction_type_min_margin",
    "missing_chemistry_noul",
)
JEV_FALLBACK_MODES: Tuple[str, ...] = ("llm", "no_match")


def _coerce_enum(value: Any, allowed: Tuple[str, ...], default: str) -> str:
    text = str(value or "").strip().lower()
    return text if text in allowed else default


@dataclass(slots=True)
class DecisionPolicy:
    """Which engine answers each bounded decision (PRD §17).

    Defaults reproduce today's production behaviour. ``loop_state_mapping``
    stays a top-level harness field (it predates this block).
    """

    conditions: str = "llm"
    global_mapping: str = "llm"
    step_mapping: str = "llm"
    reaction_type: str = "llm"
    missing_reagents_gate: str = "balance_only"
    candidate_ranker: str = "generator"
    shadow_rankers: List[str] = field(default_factory=list)
    # When True (today's behaviour) a run whose example_id has a curated
    # reaction-type label skips the model and uses the label. Comparison runs
    # (Jev vs LLM) must set it False; a run config key
    # ``example_reaction_type_bypass`` or the env var
    # MECHANISTIC_EXAMPLE_REACTION_TYPE_BYPASS overrides it per run.
    example_reaction_type_bypass: bool = True

    def as_dict(self) -> Dict[str, Any]:
        """Non-default keys only, so default harness files save unchanged."""
        default = DecisionPolicy()
        out: Dict[str, Any] = {}
        for key in DECISION_POLICY_ENUMS:
            value = getattr(self, key)
            if value != getattr(default, key):
                out[key] = value
        if self.shadow_rankers:
            out["shadow_rankers"] = list(self.shadow_rankers)
        if self.example_reaction_type_bypass is not True:
            out["example_reaction_type_bypass"] = False
        return out

    @classmethod
    def from_dict(cls, data: Any) -> "DecisionPolicy":
        data = data if isinstance(data, dict) else {}
        kwargs: Dict[str, Any] = {}
        defaults = cls()
        for key, allowed in DECISION_POLICY_ENUMS.items():
            kwargs[key] = _coerce_enum(data.get(key), allowed, getattr(defaults, key))
        raw_shadow = data.get("shadow_rankers")
        shadow: List[str] = []
        if isinstance(raw_shadow, list):
            for item in raw_shadow:
                text = str(item or "").strip().lower()
                if text in SHADOW_RANKERS and text not in shadow:
                    shadow.append(text)
        kwargs["shadow_rankers"] = shadow
        kwargs["example_reaction_type_bypass"] = _coerce_flag(
            data.get("example_reaction_type_bypass"), True
        )
        return cls(**kwargs)


def _coerce_threshold(value: Any) -> Optional[float]:
    """Threshold in [0, 1], or None (observational / unset)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number < 0.0 or number > 1.0:  # NaN or out of range
        return None
    return number


@dataclass(slots=True)
class JevConfig:
    """Jev decision-model settings (PRD §17). All thresholds default to None.

    ``None`` means observational: the decision is recorded and the existing
    RunConfig gates apply. Thresholds are per question and per Jev version and
    must come from Phase D calibration, never be copied across questions.
    """

    model: Optional[str] = None  # catalog id; None = catalog default decision model
    reaction_type_top_n: int = 5
    mapping_max_options: int = 6
    mapping_hard_max_options: int = 12
    timeout_seconds: float = 30.0
    # What reaction-type selection does when the Jev call fails: "llm" calls
    # the existing LLM selector, "no_match" disables template guidance.
    fallback: str = "llm"
    thresholds: Dict[str, Optional[float]] = field(
        default_factory=lambda: {key: None for key in JEV_THRESHOLD_KEYS}
    )

    def as_dict(self) -> Dict[str, Any]:
        default = JevConfig()
        out: Dict[str, Any] = {}
        for key in (
            "model",
            "reaction_type_top_n",
            "mapping_max_options",
            "mapping_hard_max_options",
            "timeout_seconds",
            "fallback",
        ):
            value = getattr(self, key)
            if value != getattr(default, key):
                out[key] = value
        if any(value is not None for value in self.thresholds.values()) or set(
            self.thresholds
        ) != set(JEV_THRESHOLD_KEYS):
            out["thresholds"] = dict(self.thresholds)
        return out

    def is_default(self) -> bool:
        return not self.as_dict()

    @classmethod
    def from_dict(cls, data: Any) -> "JevConfig":
        data = data if isinstance(data, dict) else {}
        defaults = cls()

        def _pos_int(key: str) -> int:
            try:
                return max(1, int(data.get(key, getattr(defaults, key))))
            except (TypeError, ValueError):
                return getattr(defaults, key)

        try:
            timeout = float(data.get("timeout_seconds", defaults.timeout_seconds))
            if timeout <= 0:
                timeout = defaults.timeout_seconds
        except (TypeError, ValueError):
            timeout = defaults.timeout_seconds
        thresholds: Dict[str, Optional[float]] = {key: None for key in JEV_THRESHOLD_KEYS}
        raw_thresholds = data.get("thresholds")
        if isinstance(raw_thresholds, dict):
            for key, value in raw_thresholds.items():
                thresholds[str(key)] = _coerce_threshold(value)
        model = data.get("model")
        return cls(
            model=str(model).strip() if isinstance(model, str) and model.strip() else None,
            reaction_type_top_n=_pos_int("reaction_type_top_n"),
            mapping_max_options=_pos_int("mapping_max_options"),
            mapping_hard_max_options=_pos_int("mapping_hard_max_options"),
            timeout_seconds=timeout,
            fallback=_coerce_enum(data.get("fallback"), JEV_FALLBACK_MODES, defaults.fallback),
            thresholds=thresholds,
        )


@dataclass(slots=True)
class HarnessConfig:
    """Complete harness pipeline definition.

    schema_version "2.0" adds explicit step ordering, loop_module, validator_skill
    references per module, tool_calling_mode, and a human-readable execution_note.
    """

    version: str = ""
    name: str = "default"
    schema_version: str = "2.0"
    description: str = ""
    tool_calling_mode: str = "forced"
    execution_note: str = ""
    pre_loop_modules: List[ModuleSpec] = field(default_factory=list)
    loop_module: Optional[Dict[str, Any]] = None
    post_step_modules: List[ModuleSpec] = field(default_factory=list)
    post_loop_modules: List[ModuleSpec] = field(default_factory=list)
    few_shot_defaults: FewShotSelectionConfig = field(default_factory=FewShotSelectionConfig)
    topology_profiles: Dict[str, TopologyProfile] = field(default_factory=dict)
    # Harness-level RunConfig defaults (e.g. proceed_on_validation_failure).
    # Applied by the coordinator only for keys the run's own config leaves unset.
    run_config_defaults: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Loop-state atom mapping (PRD §9.2). "stripped" (default, production
    # behaviour): the proposal LLM sees map-stripped current_state. "mapped":
    # the coordinator keeps a persistently mapped copy and the proposal LLM
    # receives mapped SMILES (pre-loop inputs stay stripped). Enabling
    # "mapped" is a prompt-input change and needs eval-tier evidence.
    loop_state_mapping: str = "stripped"
    # Record (never enforce) whether executing the chosen candidate's SMIRKS on
    # the mapped loop state reproduces its stated resulting_state (§16.8).
    record_smirks_state_agreement: bool = True
    # Which engine answers each bounded decision, and Jev settings (PRD §17).
    # Both are written only when non-default.
    decision_policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    jev: JevConfig = field(default_factory=JevConfig)

    def as_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "schema_version": self.schema_version,
            "description": self.description,
            "tool_calling_mode": self.tool_calling_mode,
            "execution_note": self.execution_note,
            "pre_loop_modules": [m.as_dict() for m in self.pre_loop_modules],
            "loop_module": self.loop_module,
            "post_step_modules": [m.as_dict() for m in self.post_step_modules],
            "few_shot_defaults": self.few_shot_defaults.as_dict(),
            "metadata": dict(self.metadata),
        }
        if self.post_loop_modules:
            d["post_loop_modules"] = [m.as_dict() for m in self.post_loop_modules]
        if self.topology_profiles:
            d["topology_profiles"] = {k: v.as_dict() for k, v in self.topology_profiles.items()}
        if self.run_config_defaults:
            d["run_config_defaults"] = dict(self.run_config_defaults)
        # Emitted only when non-default so existing harness.json files are
        # saved unchanged; from_dict reads them either way.
        if self.loop_state_mapping != "stripped":
            d["loop_state_mapping"] = self.loop_state_mapping
        if not self.record_smirks_state_agreement:
            d["record_smirks_state_agreement"] = False
        decision_policy = self.decision_policy.as_dict()
        if decision_policy:
            d["decision_policy"] = decision_policy
        jev = self.jev.as_dict()
        if jev:
            d["jev"] = jev
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarnessConfig":
        raw_profiles = data.get("topology_profiles") or {}
        profiles: Dict[str, TopologyProfile] = {}
        if isinstance(raw_profiles, dict):
            for key, val in raw_profiles.items():
                if isinstance(val, dict):
                    profiles[str(key)] = TopologyProfile.from_dict(val)
        return cls(
            version=str(data.get("version") or ""),
            name=str(data.get("name") or "default"),
            schema_version=str(data.get("schema_version") or "1.0"),
            description=str(data.get("description") or ""),
            tool_calling_mode=str(data.get("tool_calling_mode") or "forced"),
            execution_note=str(data.get("execution_note") or ""),
            pre_loop_modules=[
                ModuleSpec.from_dict(m) for m in (data.get("pre_loop_modules") or [])
            ],
            loop_module=data.get("loop_module"),
            post_step_modules=[
                ModuleSpec.from_dict(m) for m in (data.get("post_step_modules") or [])
            ],
            post_loop_modules=[
                ModuleSpec.from_dict(m) for m in (data.get("post_loop_modules") or [])
            ],
            few_shot_defaults=FewShotSelectionConfig.from_dict(data.get("few_shot_defaults")),
            topology_profiles=profiles,
            run_config_defaults=(
                dict(data.get("run_config_defaults"))
                if isinstance(data.get("run_config_defaults"), dict)
                else {}
            ),
            metadata=dict(data.get("metadata") or {}),
            loop_state_mapping=normalize_loop_state_mapping(data.get("loop_state_mapping")),
            record_smirks_state_agreement=_coerce_flag(data.get("record_smirks_state_agreement"), True),
            decision_policy=DecisionPolicy.from_dict(data.get("decision_policy")),
            jev=JevConfig.from_dict(data.get("jev")),
        )

    def get_topology_profile(self, topology: str) -> TopologyProfile:
        """Return the profile for a topology, falling back to centralized_mas defaults."""
        if topology in self.topology_profiles:
            return self.topology_profiles[topology]
        if "centralized_mas" in self.topology_profiles:
            return self.topology_profiles["centralized_mas"]
        return TopologyProfile()

    def all_modules(self) -> List[ModuleSpec]:
        """Return all modules across all phases."""
        return list(self.pre_loop_modules) + list(self.post_step_modules) + list(self.post_loop_modules)

    def enabled_pre_loop(self) -> List[ModuleSpec]:
        return [m for m in self.pre_loop_modules if m.enabled]

    def enabled_post_step(self) -> List[ModuleSpec]:
        return [m for m in self.post_step_modules if m.enabled]

    def enabled_post_loop(self) -> List[ModuleSpec]:
        return [m for m in self.post_loop_modules if m.enabled]

    def few_shot_policy_for_call(self, call_name: str) -> FewShotSelectionConfig:
        """Resolve the active few-shot policy for a prompt call in this harness."""
        normalized_call_name = str(call_name or "").strip()
        if not normalized_call_name:
            return self.few_shot_defaults

        for module in self.pre_loop_modules + self.post_step_modules:
            if module.prompt_call_name == normalized_call_name:
                return module.few_shot or self.few_shot_defaults

        loop_module = self.loop_module or {}
        if str(loop_module.get("prompt_call_name") or "").strip() == normalized_call_name:
            if isinstance(loop_module.get("few_shot"), dict):
                return FewShotSelectionConfig.from_dict(loop_module.get("few_shot"))
            return self.few_shot_defaults

        return self.few_shot_defaults

    def few_shot_policies_by_call(self) -> Dict[str, Dict[str, Any]]:
        """Return a serializable call_name -> policy map for runtime prompt selection."""
        policies: Dict[str, Dict[str, Any]] = {}
        for module in self.pre_loop_modules + self.post_step_modules:
            if module.prompt_call_name:
                policies[module.prompt_call_name] = (module.few_shot or self.few_shot_defaults).as_dict()
        loop_module = self.loop_module or {}
        loop_call_name = str(loop_module.get("prompt_call_name") or "").strip()
        if loop_call_name:
            if isinstance(loop_module.get("few_shot"), dict):
                policies[loop_call_name] = FewShotSelectionConfig.from_dict(loop_module.get("few_shot")).as_dict()
            else:
                policies[loop_call_name] = self.few_shot_defaults.as_dict()
        return policies


@dataclass(slots=True)
class RunConfig:
    """Per-run configuration persisted in storage."""

    model: str
    model_name: Optional[str] = None
    model_family: str = "openai"
    step_models: Dict[str, str] = field(default_factory=dict)
    step_reasoning: Dict[str, str] = field(default_factory=dict)
    thinking_level: Optional[str] = None
    reasoning_level: Optional[str] = None
    optional_llm_tools: List[str] = field(default_factory=list)
    functional_groups_enabled: bool = True
    intermediate_prediction_enabled: bool = True
    # Step cap (DEFAULT_MAX_STEPS); a run that uses every step emits step_cap_reached.
    max_steps: int = DEFAULT_MAX_STEPS
    # Where max_steps came from: "explicit" (run config), "catalytic" (CATALYTIC_MAX_STEPS
    # for an unset cap on a catalytic run) or "default" (DEFAULT_MAX_STEPS).
    max_steps_source: str = "default"
    # No-product mode: target products are withheld from every LLM call and the run ends when
    # the model declares the mechanism complete (products stay in input_payload for scoring).
    hide_products: bool = False
    max_runtime_seconds: float = DEFAULT_MAX_RUNTIME_SECONDS
    api_keys: Dict[str, str] = field(default_factory=dict)
    retry_same_candidate_max: int = 1
    max_reproposals_per_step: int = 4
    reproposal_on_repeat_failure: bool = True
    # When every candidate of a proposal fails, ask for a fresh proposal for the
    # same step (thread forked to the last accepted step) with one error note per
    # rejected candidate, up to max_reproposals_per_step, before pausing.
    reproposal_on_retry_exhausted: bool = True
    # Nobody resumes a paused eval, bridge or embedded run. With unattended=True a
    # dead end takes a stored alternative, then restarts the path from the start of
    # the loop (up to max_path_restarts times), instead of pausing or failing at
    # once (coordinator "second path"). Interactive runs keep the pause.
    unattended: bool = False
    # Provider calls may only use OpenRouter zero-data-retention endpoints; any other
    # route, fallback models included, is refused (llm.ZeroDataRetentionError).
    zero_data_retention: bool = False
    max_path_restarts: int = 1
    # When no alternative and no restart is left, an unattended run accepts a
    # candidate whose only failed check is atom balance as a flagged step, whatever
    # balance_mode says, so the path can finish and the audit can settle or report
    # the flag. At most this many per path; 0 turns it off.
    max_last_resort_advances: int = 2
    # Products hidden only: also restart a path the model declared finished when
    # its overall equation does not balance, and keep the better-graded path. Off
    # by default, on for experiments (main.py eval --restart-on-poor-audit). On the
    # stored CbyD dev100 harness runs 14 of 86 finished paths met the condition, 7
    # of them with the correct product; the audit now credits excess equivalents
    # that a later step consumed, which resolves 9 of the 14, including all 7.
    restart_on_poor_audit: bool = False
    # Each path gets max_runtime_seconds; this bounds the whole run. None = twice that.
    max_total_runtime_seconds: Optional[float] = None
    # Before validation, carry current-state species that the SMIRKS does not
    # touch and the model dropped from resulting_state, when that alone makes
    # the step heavy-atom balanced (core/spectators.py).
    spectator_carry_enabled: bool = True
    # Restore stereo descriptors the model dropped from atoms a step does not
    # touch (core/stereo_carry.py). It never rejects a step. Off here, on in the
    # ``threaded_unified`` harness defaults since 2026-12-08. An offline replay of
    # the stored CbyD dev100 harness runs restores something in few steps and
    # changes no final product, but that is a floor: a replay cannot pass the
    # restored stereo on to later steps, which were recorded without it. A drop
    # is reported as ``stereo_dropped`` either way.
    stereo_carry_enabled: bool = False
    # On the first proposal round of a step, reject a candidate that draws its
    # result with no stereo at all, or whose SMIRKS reacts a whole species the
    # reaction does not have, and say so in the next proposal. Later rounds
    # accept and only report (``notation_check``), so the cost is at most one
    # extra proposal per step (Coordinator._notation_checks).
    notation_gate_enabled: bool = True
    candidate_rescue_enabled: bool = True
    step_mapping_enabled: bool = True
    arrow_push_annotation_enabled: bool = True
    dbe_policy: Literal["strict", "soft"] = "soft"
    chemistry_backend: Literal["auto", "rdkit_cli", "rdkit_agent", "python"] = "auto"
    chemistry_backend_parity: bool = False
    rdkit_cli_command: str = "rdkit-agent"
    rdkit_cli_timeout_seconds: float = 5.0
    reaction_template_policy: Literal["off", "auto"] = "auto"
    reaction_template_confidence_threshold: float = 0.65
    reaction_template_margin_threshold: float = 0.10
    reaction_template_disable_step_window: int = 3
    reaction_template_disable_consecutive_mismatch: int = 2
    orchestration_mode: OrchestrationMode = "standard"
    coordination_topology: CoordinationTopology = "centralized_mas"
    harness_name: str = "default"
    harness_config_path: Optional[str] = None
    harness_strategy: HarnessStrategy = "latest"
    harness_list: List[str] = field(default_factory=list)
    max_iterations: int = 0
    completion_promise: str = "target_products_reached && flow_node:run_complete"
    ralph_max_runtime_seconds: float = 6000.0
    max_cost_usd: Optional[float] = 2.0
    repeat_failure_signature_limit: int = 2
    adaptive_harness_mode: AdaptiveHarnessMode = "off"
    babysit_mode: BabysitMode = "off"
    allow_validator_mutation: bool = False
    mutation_lane: Optional[RalphLane] = None
    ralph_parent_run_id: Optional[str] = None
    # Deterministic validation is the arbiter (SOUL Guardrail 1): a step that
    # fails validation is not accepted unless the run or harness opts in.
    proceed_on_validation_failure: bool = False
    proceed_only_on_arrow_push_failure: bool = False
    # "strict": an atom-balance failure rejects the step. "deferred": a step whose
    # only failed check is atom balance is accepted with a balance flag and resolved
    # (or failed) by the post-loop mechanism audit once the whole path is known.
    # "proton_deferred": only a residual of whole protons (H and charge together) may be
    # flagged; any heavy-atom or other residual is rejected as under "strict".
    balance_mode: str = "strict"
    # Metal-centre bookkeeping (skills/mechanistic/metal_center_validation): "soft"
    # fails only impossible metal states, "strict" also fails a declared
    # metal_step_kind whose OS/electron deltas disagree, "off" skips the check.
    # It runs only on steps that change a d-block metal species.
    metal_center_policy: str = "soft"
    runtime_trace_enabled: bool = False
    runtime_trace_label: Optional[str] = None
    # Per-run override of the harness decision_policy.example_reaction_type_bypass
    # (None = use env MECHANISTIC_EXAMPLE_REACTION_TYPE_BYPASS, then the harness).
    example_reaction_type_bypass: Optional[bool] = None


@dataclass(slots=True)
class RalphConfig:
    """Outer-loop orchestration controls for Ralph mode."""

    max_iterations: int = 0
    completion_promise: str = "target_products_reached && flow_node:run_complete"
    max_runtime_seconds: float = 6000.0
    max_cost_usd: Optional[float] = 2.0
    repeat_failure_signature_limit: int = 2
    harness_strategy: HarnessStrategy = "latest"
    harness_list: List[str] = field(default_factory=list)
    babysit_mode: BabysitMode = "off"
    allow_validator_mutation: bool = False
    mutation_lane: Optional[RalphLane] = None


@dataclass(slots=True)
class OvernightRalphConfig:
    """Program-level configuration for overnight Ralph hill-climbing."""

    eval_slice_id: str = "default"
    eval_slice_size: int = 10
    eval_case_ids: List[str] = field(default_factory=list)
    max_experiments: int = 20
    max_cost_usd: float = 15.0
    acceptance_threshold_pct: float = 0.02
    allowed_lanes: List[RalphLane] = field(default_factory=lambda: ["topology", "harness"])
    program_path: str = "ralph_program.md"
    # "random" keeps the blind lane mutators; "llm" asks mutation_model (default:
    # the run model) to propose one trace-conditioned edit per experiment.
    mutation_proposer: str = "random"
    mutation_model: Optional[str] = None
    mutation_budget_per_night: Dict[str, Any] = field(default_factory=dict)
    frozen_surfaces: List[str] = field(default_factory=list)
    anti_overfitting_rules: Dict[str, Any] = field(default_factory=dict)
    rollback_rules: Dict[str, Any] = field(default_factory=dict)
    stop_conditions: Dict[str, Any] = field(default_factory=dict)
    trace_artifact_requirements: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MicroEvalResult:
    """Aggregated metrics for one frozen-slice micro evaluation."""

    eval_slice_id: str
    case_count: int
    completion_pct: float
    validator_pass_pct: float
    avg_retries: float
    avg_backtracks: float
    token_cost_usd: float
    median_steps_to_completion: float
    completed_runs: int = 0
    validator_pass_runs: int = 0


@dataclass(slots=True)
class ExperimentRecord:
    """One overnight Ralph mutation/evaluation attempt."""

    parent_checkpoint_sha: str
    mutated_asset_path: str
    mutation_lane: RalphLane
    mutation_summary: str
    eval_slice_id: str
    completion_pct: float
    validator_pass_pct: float
    avg_retries: float
    avg_backtracks: float
    token_cost_usd: float
    keep: bool
    revert_reason: Optional[str] = None
    timestamp: float = 0.0
    experiment_id: Optional[str] = None


@dataclass(slots=True)
class RalphAttemptState:
    """One completed Ralph outer-loop attempt."""

    attempt_index: int
    child_run_id: str
    harness_name: str
    harness_sha: str
    parent_harness_sha: str
    mutation_actions: List[Dict[str, Any]] = field(default_factory=list)
    diff_summary: Dict[str, Any] = field(default_factory=dict)
    stop_reason: Optional[str] = None
    completion_promise_met: bool = False
    cost_usd: float = 0.0


@dataclass(slots=True)
class RunInput:
    """User-provided reaction input payload."""

    starting_materials: List[str]
    products: List[str]
    temperature_celsius: float = 25.0
    ph: Optional[float] = None
    example_id: Optional[str] = None
    # Species declared as catalysts: written over the reaction arrow
    # (``CreateRunRequest.catalysts``) or confirmed by the pre-analysis call. They are also
    # in ``starting_materials``; this list only fixes their role (core/catalysis.py).
    catalysts: List[str] = field(default_factory=list)


@dataclass(slots=True)
class TemplateGuidanceState:
    """Runtime state for optional reaction-template guidance."""

    mode: TemplateGuidanceMode = "no_match"
    selected_type_id: Optional[str] = None
    selected_label_exact: Optional[str] = None
    selection_confidence: float = 0.0
    selection_confidence_gap: Optional[float] = None
    selection_confidence_threshold: Optional[float] = None
    selection_margin_threshold: Optional[float] = None
    suitable_step_count: Optional[int] = None
    current_template_step_index: int = 1
    completed_steps_count: int = 0
    alignment_history: List[Dict[str, Any]] = field(default_factory=list)
    disable_reason: Optional[str] = None
    selection_decision_reason: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "selected_type_id": self.selected_type_id,
            "selected_label_exact": self.selected_label_exact,
            "selection_confidence": self.selection_confidence,
            "selection_confidence_gap": self.selection_confidence_gap,
            "selection_confidence_threshold": self.selection_confidence_threshold,
            "selection_margin_threshold": self.selection_margin_threshold,
            "suitable_step_count": self.suitable_step_count,
            "current_template_step_index": self.current_template_step_index,
            "completed_steps_count": self.completed_steps_count,
            "alignment_history": [dict(item) for item in self.alignment_history],
            "disable_reason": self.disable_reason,
            "selection_decision_reason": self.selection_decision_reason,
        }

    @classmethod
    def from_dict(cls, payload: Optional[Dict[str, Any]]) -> "TemplateGuidanceState":
        data = dict(payload or {})
        history = data.get("alignment_history")
        return cls(
            mode=str(data.get("mode") or "no_match"),  # type: ignore[arg-type]
            selected_type_id=data.get("selected_type_id"),
            selected_label_exact=data.get("selected_label_exact"),
            selection_confidence=float(data.get("selection_confidence") or 0.0),
            selection_confidence_gap=(
                float(data["selection_confidence_gap"])
                if data.get("selection_confidence_gap") is not None
                else None
            ),
            selection_confidence_threshold=(
                float(data["selection_confidence_threshold"])
                if data.get("selection_confidence_threshold") is not None
                else None
            ),
            selection_margin_threshold=(
                float(data["selection_margin_threshold"])
                if data.get("selection_margin_threshold") is not None
                else None
            ),
            suitable_step_count=(
                int(data["suitable_step_count"])
                if data.get("suitable_step_count") is not None
                else None
            ),
            current_template_step_index=max(1, int(data.get("current_template_step_index") or 1)),
            completed_steps_count=max(0, int(data.get("completed_steps_count") or 0)),
            alignment_history=(
                [dict(item) for item in history if isinstance(item, dict)]
                if isinstance(history, list)
                else []
            ),
            disable_reason=data.get("disable_reason"),
            selection_decision_reason=data.get("selection_decision_reason"),
        )


@dataclass(slots=True)
class RunState:
    """Mutable in-memory state for active run execution."""

    run_id: str
    mode: RunMode
    run_input: RunInput
    run_config: RunConfig
    current_state: List[str] = field(default_factory=list)
    previous_intermediates: List[str] = field(default_factory=list)
    step_index: int = 0
    declared_complete: bool = False
    stop_requested: bool = False
    awaiting_verification: bool = False
    paused: bool = False
    branch_points: List[BranchPoint] = field(default_factory=list)
    failed_paths: List[FailedPath] = field(default_factory=list)
    pending_resume_candidate: Optional["BranchCandidate"] = None
    # Set with pending_resume_candidate when the coordinator took the alternative
    # itself (unattended run): the note for the model and the alternatives left.
    pending_resume_meta: Optional[Dict[str, Any]] = None
    # Second path (unattended runs): restarts used, and the best earlier path
    # (accepted-step payloads plus its audit summary) kept for comparison.
    path_restarts: int = 0
    best_path: Optional[Dict[str, Any]] = None
    latest_step_mapping: Optional[Dict[str, Any]] = None
    reaction_type_selection: Optional[Dict[str, Any]] = None
    template_guidance_state: Optional[TemplateGuidanceState] = None
    selected_reaction_template: Optional[Dict[str, Any]] = None
    step_start_times: Dict[str, float] = field(default_factory=dict)
    adaptive_runtime_state: Dict[str, Any] = field(default_factory=dict)
    # Declared spectators / condition additives that may remain in the final
    # state without blocking the "all targets reached, nothing extra" check.
    allowed_extra_species: List[str] = field(default_factory=list)
    # Persistent atom identity (PRD §9, mapped_state.py). Set from the harness
    # at loop start. ``mapped_loop_state`` is a MappedState snapshot matching
    # ``current_state``; ``mapped_state_history`` keeps the pre-step snapshot per
    # step_index so backtracking restores exact ids. Both are persisted with
    # the branch points in ``run_resume_state`` (coordinator
    # ``_persist_resume_state``) and restored on resume.
    loop_state_mapping: str = "stripped"
    record_smirks_state_agreement: bool = False
    mapped_seed_species: List[str] = field(default_factory=list)
    mapped_loop_state: Optional[Dict[str, Any]] = None
    mapped_state_history: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    # Highest persistent-atom-id high-water mark (allocator ``next_id``) seen
    # on this run, persisted so a resumed allocator never reissues an id.
    mapped_id_high_water: int = 0
    # Decision policy and Jev settings, copied from the harness at run start
    # (PRD §17). Defaults reproduce today's behaviour.
    decision_policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    jev_config: JevConfig = field(default_factory=JevConfig)
    # ConversationThread when the harness loop_module sets
    # conversation_mode="threaded"; None means stateless proposals.
    conversation_thread: Any = None

    def initialise(self) -> None:
        if not self.current_state:
            self.current_state = list(self.run_input.starting_materials)
