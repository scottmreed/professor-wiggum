# Harness Loop Patch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the `threaded_unified` loop accept, record and finish correct mechanisms that it now rejects or abandons for bookkeeping reasons.

**Architecture:** One species-identity module answers "same species" and "how many copies" for every consumer. Targeted fixes then sit on top of it: filter widening, an additions record on accepted steps that the scorer honours, and an automatic second path for unattended runs.

**Tech Stack:** Python 3, RDKit, pytest (`PYTHONPATH=. python -m pytest tests/fast -q`).

**Spec:** `docs/superpowers/specs/2026-12-08-harness-loop-patch-design.md`

## Global Constraints

- Nothing in `mechanistic_agent/core/baseline_runner.py` or `skills/mechanistic/baseline_mechanism/` changes. Baseline scores on stored runs must be identical before and after.
- No change under `organometallic_chem/` (shared conventions with ChemIllusion).
- No prompt or few-shot text changes in phases 1–3 (those are evidence-gated). The stereo prompt sentence is its own PR.
- Regression fixtures use CbyD `dev` cases only.
- Every relaxation is recorded on the step event; none is silent.
- Verified mode and interactive (not unattended) runs keep today's pause behaviour.

## Review Focus

- A model that lists the same species twice by mistake: the step must still fail atom balance, not be "repaired" into balance.
- A salt whose counter-ion is genuinely lost in a step: fragment-level matching must not hide it; atom balance still fails.
- A resumed run stored before this change (deduped states, no `additions_pending`): replay and scoring must still work.
- A second path that also dead-ends: the run ends once, with both paths recorded, and does not loop.
- An interactive UI run: still pauses on `last_chance_backtrack`.

---

## File map

| File | Role |
|---|---|
| `mechanistic_agent/species_identity.py` (new) | `species_key`, `fragments`, `contains`, `count` |
| `mechanistic_agent/tools.py` | intermediate append by key; degenerate filter; `et:` from metals |
| `mechanistic_agent/core/spectators.py` | fragment-level multisets; restores collapsed product copies |
| `mechanistic_agent/core/coordinator.py` | carry after rescue; rejection notes; second path; `additions_pending` |
| `mechanistic_agent/core/mechanism_audit.py` | `ledger`; failed-run cap |
| `mechanistic_agent/quality_scoring.py` | `QualityStep.additions` applied before step checks |
| `mechanistic_agent/cbyd/run_report.py` | no code change expected; verified by replay |
| `mechanistic_agent/core/types.py` | `RunConfig.unattended`, `max_path_restarts`, `max_total_runtime_seconds` |
| `tests/fast/test_species_identity.py`, `test_loop_patch_regressions.py`, `test_additions_ledger.py`, `test_second_path.py` (new) | tests |

---

## Phase 1 — species identity, widened acceptance, informative rejection

### Task 1: species identity module

**Files:** Create `mechanistic_agent/species_identity.py`; Test `tests/fast/test_species_identity.py`.

**Interfaces — Produces:**
- `species_key(smiles: str) -> Optional[str]`: canonical SMILES of one species, atom maps and any `|...|` CX block removed, explicit H folded; `None` if unparseable.
- `fragments(state: Iterable[str]) -> Optional[Counter]`: counts of `species_key` over every dot-separated fragment; `None` if any species is unparseable.
- `contains(state, species) -> bool`: every fragment of `species` is in `fragments(state)` with enough copies.
- `count(state, species) -> int`.

- [ ] Tests: `species_key("C[CH]C |^1:1|") == species_key("C[CH]C")`; `fragments(["[BH4-].[Li+]", "[Li+]"]) == Counter({key("[BH4-]"): 1, key("[Li+]"): 2})`; `contains(["[BH4-].[Li+]"], "[BH4-]")`; `not contains(["[Li+]"], "[Li+].[Li+]")`; mapped and unmapped spellings share a key; unparseable returns `None`.
- [ ] Implement, run, commit.

### Task 2: radical intermediate is not appended twice

**Files:** Modify `mechanistic_agent/tools.py` (`predict_mechanistic_step`, the two `predicted_intermediate not in resulting` tests); Test `tests/fast/test_loop_patch_regressions.py`.

- [ ] Test `test_birch_first_step_keeps_one_radical_anion`: call `predict_mechanistic_step` with current state `["COc1cccc(CCN)c1","N","[Li]"]`, the stored Birch SMIRKS (`…|mech:v1;et:12>5;pi:5-6>6:e1|`), `predicted_intermediate="COC1=C[CH-][CH]C(CCN)=C1 |^1:5|"` and `resulting_state=["COC1=C[CH-][CH]C(CCN)=C1","[Li+]","N"]`; assert the returned `resulting_state` has 3 entries. Same shape for dithionite homolysis (two `O=[S][O-]` stay two) and the Ti(III) epoxide opening.
- [ ] Replace the string test with `species_identity.contains(resulting, predicted_intermediate)`.
- [ ] Run, commit.

### Task 3: degenerate filter widening

**Files:** Modify `mechanistic_agent/tools.py` (`_is_degenerate_intermediate_smiles` and its caller near `canonical_intermediate`); Test same file as Task 2.

- [ ] Tests: `[PdH2]`, `[NiH2]`, `[PdH-]`, `[Pd]` → not degenerate; `[Cl-]`, `[HH]`, `[Na+]`, `O` → degenerate; `"CC[NH+](CC)CC.[I-]"` → not rejected, and the caller's focal species is `CC[NH+](CC)CC`.
- [ ] Implement: a species containing an atom whose atomic number is in `radical_validation._D_BLOCK` is never degenerate; a dotted intermediate is reduced to its heaviest fragment that `species_identity.contains(current_state, fragment)` is false for (fall back to the heaviest fragment), instead of returning `intermediate_disconnected_species`.
- [ ] Run, commit.

### Task 4: spectator carry at fragment level, and after rescue

**Files:** Modify `mechanistic_agent/core/spectators.py`, `mechanistic_agent/core/coordinator.py` (`_carry_spectators` call after rescue additions are merged); Test `tests/fast/test_loop_patch_regressions.py`, existing `tests/fast/test_spectator*.py` stay green.

- [ ] Tests from stored dev100 steps: TBAF second desilylation (free `[F-]` in SMIRKS, salt in state, second `TBSF` and `Bu4N+` collapsed) → `carry_spectators` returns a balanced state; LiBH4 second hydride (`[BH4-].[Li+]` salt) → balanced; a step that truly loses a counter-ion → `None`; a state where the model listed a spectator twice → `None` (no repair that removes species).
- [ ] `_canonical_multiset` counts fragments (`species_identity.fragments`). `carry_spectators` appends the missing fragments (original current-state string when one matches exactly, else the canonical fragment) and still requires composition equality with the current state.
- [ ] In the coordinator, re-run the carry on the rescued step (current + `add_reactants`, resulting + `add_products`) before it is re-validated.
- [ ] Run, commit.

### Task 5: electron transfer from a metal atom

**Files:** Modify `mechanistic_agent/tools.py` (payload check that returns `invalid_electron_pushes`) and/or `core/radical_validation.py`; Test same regressions file.

- [ ] Reproduce with the stored Zn → iminium candidate (`|mech:v1;et:40>6|`) and the Birch `et:12>4` candidate; assert the candidate is executable.
- [ ] Fix the narrowest check that rejects a lone `et:` whose source is a neutral metal atom. Run, commit.

### Task 6: informative rejection

**Files:** Modify `mechanistic_agent/core/coordinator.py` (`all_candidates_rejected` branch, `_thread_record_failed_round`); Test `tests/fast/test_loop_patch_regressions.py`.

**Interfaces — Produces:** `RunCoordinator._prevalidation_rejection_notes(rejected: List[Dict]) -> List[str]`, one line per rejected candidate: `"<species>: <reason code> — <fix>"`.

- [ ] Tests: notes for `intermediate_degenerate_species`, `reaction_smirks_invalid`; `_thread_record_failed_round` with rejected candidates writes those lines, not the fixed sentence; two consecutive rounds with the same rejected `(species_key, reason)` set stop further reproposals for the step.
- [ ] Implement, run, commit.

### Task 7: audit on a failed run

**Files:** Modify `mechanistic_agent/core/coordinator.py` (`_run_overall_balance_reconciliation` caller) and `core/mechanism_audit.py`; Test `tests/fast/test_mechanism_audit*.py`.

- [ ] `audit_mechanism(..., path_complete: bool = True)`; when false: `path_complete: False`, `targets_reached: False`, grade capped at `approximate`. The coordinator passes `False` for a run that failed or paused.
- [ ] Run full fast suite, commit.

## Phase 2 — additions ledger

### Task 8: `additions_pending` on acceptance, ledger in the audit

**Files:** `core/coordinator.py` (acceptance payload), `core/mechanism_audit.py`; Test `tests/fast/test_additions_ledger.py`.

**Interfaces — Produces:** `mechanism_audit.classify_addition(species: str, pool: Iterable[str], state: Iterable[str]) -> str` returning `pool`, `ubiquitous` or `invented`; audit key `ledger: [{step_index, species, side, source, closed}]` with `closed` in `consumed`, `returned`, `unused`.

- [ ] Tests: water is `ubiquitous`; a second TFA is `pool`; `C=[N+]=[N-]` with no diazomethane in the pool is `invented`; water added at step 2 and released at step 4 closes as `returned`; an `invented` unreturned addition grades `approximate`.
- [ ] Implement, run, commit.

### Task 9: quality_v1 applies additions

**Files:** `mechanistic_agent/quality_scoring.py`; Test `tests/fast/test_additions_ledger.py`.

- [ ] `QualityStep` gains `additions: Mapping[str, List[str]]` (default empty); `steps_from_snapshot` fills it from the accepted event's `rescue_additions`; `_atom_balanced` and `_smirks_matches_states` compare `current + add_reactants` with `resulting + add_products`; the scored step lists `additions`.
- [ ] Tests: the stored Amphidinolide TBAF step 2 (water rescue) scores `valid`; a baseline step list scores byte-identically before and after.
- [ ] Offline replay: re-score both dev100 harness eval runs and both baseline runs; record the before/after step-validity counts in the PR description. Commit.

## Phase 3 — automatic second path

### Task 10: config and budgets

**Files:** `core/types.py`, `core/coordinator.py` (config coercion), `main.py` (`eval` sets `unattended`), `mechanistic_agent/runtime` (embedded runtime sets it); Test `tests/fast/test_second_path.py`.

- [ ] `RunConfig.unattended: bool = False`, `max_path_restarts: int = 1`, `max_total_runtime_seconds: Optional[float] = None` (None → 2 × `max_runtime_seconds`).

### Task 11: backtrack and restart instead of pause

**Files:** `core/coordinator.py` (`_run_mechanism_loop` exhaustion block, `_backtrack`); Test `tests/fast/test_second_path.py`.

- [ ] Scripted-proposal tests: (a) alternative exists → `backtrack` event, run continues; (b) no alternative → `path_restarted` `{from_step, reason, restart_count}`, thread forked, note present in the next turn; (c) restart budget spent and only atom balance fails → `soft_advance` with `balance_flag`; (d) `unattended=False` → still `run_paused` / `last_chance_backtrack`; (e) reproposal counters for steps after the fork are cleared; (f) a second dead end ends the run once.
- [ ] Implement in the order of spec §5.5. Run, commit.

### Task 12: restart on a poor audit, keep the better path

- [ ] Test: path 1 completes `approximate`/unbalanced, path 2 completes `exact` → `path_selected` keeps path 2; reversed grades keep path 1.
- [ ] Implement, run full fast suite, commit.

## Phase 4 — stereo carry

### Task 13: soft stereo check and repair

**Files:** new `mechanistic_agent/core/stereo_carry.py`, `core/coordinator.py`; Test `tests/fast/test_stereo_carry.py`.

- [ ] Tests from stored dev100 steps (Deoxoapodine step 4, Ovalicin step 2): `stereo_dropped` detected; a species equal up to stereo is restored and `stereo_carried` emitted; a step that legitimately destroys a centre in the mapped core is left alone; the check never fails a step.

## Status (2026-12-08)

Executed on branch `fix/harness-loop-species-identity`. What was built, where it differs from
this plan and why, and the offline measurements are in the spec, section 11 ("As built").

| Task | Status |
|---|---|
| 1 Species identity module | Done |
| 2 Radical intermediate not appended twice | Done |
| 3 Degenerate filter widening | Done (ion pairs only; neutral dotted strings still refused) |
| 4 Spectator carry at fragment level, and after rescue | Done (`_dedupe_species` kept) |
| 5 Electron transfer from a metal atom | Done (generic: every atom-sourced one-electron move) |
| 6 Informative rejection | Done |
| 7 Audit on a failed run | Done (paused runs audited too; no reconciliation call on a failed run) |
| 8 Additions ledger | Done as reporting only: no `additions_pending`, no grade tightening; double-counted `add_products` fixed |
| 9 quality_v1 applies additions | Done (`add_reactants` only); offline replay recorded in the spec |
| 10 Config and budgets | Done (`unattended`, `max_path_restarts`, `max_total_runtime_seconds`; set by `main.py eval`, opt-in on the API) |
| 11 Backtrack and restart instead of pause | Done for (a), (b), (d), (e), (f) and the proposal-phase exits; (c) flagged advance built after the 2026-12-08 decision (spec section 12) |
| 12 Restart on a poor audit | Done, opt-in (`restart_on_poor_audit`, default off) |
| 13 Stereo carry | Done, opt-in (`stereo_carry_enabled`, default off); `stereo_dropped` always reported |

## Evidence (after the code)

- Full fast suite green on each phase.
- Live runs (`medium`, `hard10`, CbyD dev100 harness arm) need model calls and are run only on request; the spec lists the pre-registered checks.
