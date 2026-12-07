# Proposed updates to `manuscript/mechanistic_manuscript.rtf`

The manuscript was last changed on 2026-09-23 (`e324e89`). Since then the primary harness has
changed (`threaded_unified`, 2026-10-16), the benchmark and scoring have been replaced, and
several subsystems were added. The replacement paragraphs below are written for journal
readers. Every factual claim names the source of truth in the repo so it can be checked
before submission.

---

## 1. What kind of system it is under Kim et al. (ref. [9])

**Short answer: a single-agent system (SAS) with an external, deterministic verifier. It is
not a multi-agent system.**

Kim et al. (arXiv:2512.08296, §3.1) define an agent system as S = (A, E, C, Ω). When |A| = 1
it is a SAS; when |A| > 1 it is a MAS. Their centralized MAS is *n* LLM sub-agents plus an LLM
orchestrator over *r* rounds. They state that tool use, self-reflection and chain-of-thought
remain SAS.

How the current default fits that definition:

| Component | What it does now | Classification under Kim et al. |
|---|---|---|
| `unified_preanalysis` | **One** forced call that returns conditions, missing reagents, atom map and reaction type together. It replaces four separate calls. | One agent, one call |
| `mechanism_step_proposal` | One call per step returning up to 3 ranked candidates (`max_candidates: 3`). The calls form **one continuous conversation thread** (`conversation_mode: "threaded"`), with rewind, branch forks and compaction. | One agent with one memory stream: SAS |
| Candidate selection | RDKit validators (bond/electron, atom balance, state progress), retry, rescue and backtracking. No LLM picks among the candidates. | Deterministic orchestration policy Ω and verifier, not an agent |
| Candidate rescue | A separate stateless call, run only after a candidate fails | Sequential self-correction (SAS) |
| Ralph outer loop | Reruns whole harness variants in sequence | Restarts of a SAS, not concurrent agents |

The code calls the default topology `centralized_mas` (`RunConfig.coordination_topology`,
`core/types.py:867`). Its profile is `agent_count: 1, max_candidates_per_agent: 3,
aggregation_mode: "orchestrator_select"`. Under Kim's definition that is **SAS with best-of-3
sampling**. The "orchestrator" is the deterministic coordinator, not an LLM. The adaptive
low-risk mode (`_activate_low_risk_mode`) even switches a struggling run to `sas` (top-1).

`independent_mas` (3 parallel calls) and `decentralized_mas` (3 agents × 2 debate rounds) are
still implemented. However, they are not the default, they are not threaded, and no current
published result uses them.

**Recommendations:**
- Stop describing the harness as a testbed for the four Kim topologies. Describe it as a SAS
  whose verification is deterministic.
- Rename `centralized_mas` → `sas_best_of_k` (code and docs), or at least footnote the
  mapping.
- Keep the multi-agent topologies as an optional, unevaluated extension.

The paper's own findings support this choice, and the manuscript can say so:
1. **Sequential tasks:** "all multi-agent variants universally degrade performance on tasks
   requiring sequential constraint satisfaction" (−39% to −70% on planning). A mechanism is a
   sequential constraint-satisfaction problem.
2. **Capability saturation:** extra agents give negative returns once single-agent accuracy
   is above ~45%. On hard10 with products hidden, the one-shot Opus 5.5 baseline already
   scores 900/1000.
3. **Error amplification:** centralized verification contains errors (4.4×) where independent
   agents amplify them (17.2×). Our validators provide that "validation bottleneck" without
   paying the coordination overhead in LLM calls.
4. **Measured cost:** `threaded_unified` matches `jev_reaction_type` on quality (938.5 vs
   938.0, hard10, products hidden, Opus 5.5 low) with **8.1 vs 18.6 LLM calls per case**
   (eval runs `051534e7…` + `a5076735…`, `scripts/compare_harness_runs.py`).

### Replacement text: abstract, last two sentences of paragraph 3 (line 8)

> In the taxonomy of Kim et al., the harness is a single-agent system (SAS): one model
> proposes, and a deterministic RDKit verification layer accepts, rejects, retries or
> backtracks. Each mechanism step is a single forced tool call that returns up to three
> ranked candidate steps. Successive calls continue one conversation thread, so the model
> keeps a single memory of the accepted path. Verification is centralized but
> deterministic, which gives the error containment that Kim et al. attribute to centralized
> coordination without the coordination overhead of extra LLM agents. This matches their
> finding that multi-agent variants degrade sequential constraint-satisfaction tasks. [9]
> Independent and decentralized multi-agent proposal topologies remain available as
> run-time options for comparison.

### Replacement text: "Propose Next Mechanism Step" (line 40), last three sentences

> Proposals form a single conversation thread across the run
> (`loop_module.conversation_mode = "threaded"`). The first turn carries the full prompt;
> later turns send only the step index, the current state, changed guidance and the reasons
> earlier candidates were rejected. When every candidate for a step fails, the thread is
> rewound to the last accepted step, and the rejected exchange is kept only as a short "avoid"
> note. A backtrack forks the thread to the branch point. Past 120,000 characters the thread
> is compacted to a summary of the accepted path plus the last two steps. In the terms of
> Kim et al. this is a single agent with one memory stream (SAS) sampling three candidates
> per call. [9] Parallel (independent) and peer-debate (decentralized) proposal topologies
> are implemented but are stateless and are not used by the default harness.

---

## 2. Pre-loop modules (lines 27–37): four LLM modules became one call

Keep the four subsections as descriptions of *what* is decided. Add this paragraph after
"Map To Reaction Type":

> **Unified pre-analysis.** In the primary harness (`threaded_unified`), conditions, missing
> reagents, atom mapping and reaction type are returned by one forced call
> (`unified_preanalysis`; with the product hidden, only conditions and reaction type). Each
> section is replayed through the original tool so it is parsed and validated unchanged, and
> then checked deterministically:
> - pH must lie in 0–14;
> - the reagents must leave no element deficit;
> - the atom map must pass `rdkit-agent atom-map check`;
> - the reaction-type label must be an exact taxonomy label or `no_match`.
>
> A failed section gets one repair turn. This exchange becomes the root of the proposal
> thread.

---

## 3. Methods additions (new short subsections after "Backtrack", line 62)

- **Deferred balance and the mechanism audit:**
  - `balance_mode = proton_deferred`: a step whose only imbalance is whole protons may be
    accepted, flagged.
  - After the loop, `mechanism_audit.v1` reconciles the chosen path: catalysts, conjugate
    acid/base pairs, dropped small species and excess reagent equivalents. It also grades
    the path `reconciled` / `approximate`.
- **Deterministic tie-breaks among validated candidates:**
  - prefer an intermolecular proton transfer through an available shuttle;
  - otherwise prefer the candidate that needs the fewest two-electron arrows for the same
    outcome up to resonance (arrow count = ⌈‖ΔBE‖₁/4⌉ in the bond–electron matrix).
- **Spectator carry and reproposal:**
  - species the model dropped are re-appended only when that alone balances the step;
  - an exhausted step is reproposed with validation feedback (at most 4 per step) before the
    run pauses.
- **Step cap:** 14 steps, or 22 when a transition-metal catalyst is present.
- **Transition-metal catalysis:**
  - covered by the shared `organometallic_chem` package: house SMILES conventions and an MLX
    electron counter (OS, dⁿ, VE);
  - a `metal_center` check, active only when a d-block species changes;
  - inferred catalyst roles;
  - a catalyst-regeneration audit and a catalytic-cycle projection.
- **Main-group radical steps:** fishhook arrows, with radical validation only when a radical
  species changes.
- **Provenance:** every step records the engine that actually ran it (LLM, deterministic or
  human) and the model that answered, including provider fallbacks.

---

## 4. Versioning section (line 87)

- "schema `2.0`" → "schema `2.1`, which adds `topology_profiles`, `run_config_defaults` and
  the loop module's `conversation_mode`/`thread` settings".
- "The default harness … LLM-based conditions/reagent/mapping steps" → "The primary harness,
  `threaded_unified` (`PRIMARY_HARNESS` in `core/types.py`), runs deterministic balance,
  functional-group and pH analysis, then one unified pre-analysis call, then the threaded
  proposal loop with deterministic validation and reflection."

---

## 5. Benchmark, tiers and scoring (lines 93 and 103): these are out of date

Replace line 93's tier sentence:

> The fixed eval tiers are defined in `training_data/eval_tiers.json` as 100 easy (1–2
> step), 40 medium (3 step) and 112 hard (4–10 step) reactions derived from FlowER training
> mechanisms. They are append-only and run as 10-case slices.

Replace line 103 in full:

> **Evaluation and leaderboard.** Development tiers are drawn from FlowER training mechanisms
> (`training_data/flower_mechanisms_100.json`, `eval_tiers.json`). A separate leaderboard
> holdout is generated from the FlowER *test* split and kept isolated: it is rejected by
> development runsets and by harness evolution, and published only as aggregates. Every
> mechanism is scored with the same rubric, whether it comes from the harness or from a
> harness-free one-shot baseline: `quality_v2`, a 1000-point score over six deterministic
> 0–1 axes.
> - product correct;
> - step connectivity;
> - balanced and progressing;
> - arrows consistent with SMIRKS;
> - electron conservation in the bond–electron matrix;
> - agreement with the reference event order, ignoring proton shuttles.
>
> Score = 1000 × (0.2·product + 0.3·connectivity + 0.5·mean step quality). A case passes when
> every step is valid and connected, mass and charge close, and the score is at least 700.
> Harness and baseline runs at the same model and thinking level are reported side by side.
> On 10 hard reactions with products hidden, Claude Opus 5.5 scores 938 with the harness and
> 900 as a one-shot baseline. With products given, the harness adds +31 for Opus 5.5 and +171
> for Sonnet 5.5, but −51 for Haiku 5.5 (`LEADERBOARD.md#harness-vs-baseline`).

Delete:
- "350 reactions from the PMechDB dataset";
- the 0.0–1.0 weighted rubric and its "≥0.70" pass rule;
- "HumanBenchmark-derived tiers" (abstract, line 8) → "FlowER-derived tiers";
- "PMechDB-derived benchmark" (line 8) → "FlowER-derived benchmark".

---

## 6. Collaboration and evidence (section 1.2): two additions

- **Keyless bridge responders:**
  - blind model runs can be answered by sandboxed subagents that see only the model input;
  - a mandatory transcript audit marks each run `clean`, `procedural` or `contaminated`, and
    contaminated runs are excluded from the leaderboard and from evidence gates.
- **Product build:**
  - a token-gated runtime (`create_runtime_app`) exposes only the run, observatory and
    rendering routes;
  - it runs in-process in ChemIllusion at a pinned commit, and a workflow opens a pinned-bump
    PR only when harness code or frontier results change.

---

## 7. Figure 1 and the appendix

- **Figure 1:** redraw the pre-loop as three deterministic modules → one unified
  pre-analysis call. Draw the loop as one threaded proposal agent → deterministic validators
  → accept / retry / repropose / backtrack.
- **Appendix Part 1:** say which prompt excerpts belong to the legacy `default` harness and
  add the `unified_preanalysis` skill (`skills/mechanistic/unified_preanalysis/SKILL.md`).

---

## 8. References

- [9] Kim et al. now has more authors (Yun Liu was added) and a v3 (8 Apr 2026). Update the
  author list and cite arXiv:2512.08296v3.
- FlowER is already ref. [1] (Joung et al., *Nature* 2025). Cite [1] wherever the benchmark
  is described as FlowER-derived.
