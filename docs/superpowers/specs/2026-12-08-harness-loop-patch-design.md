# Harness loop patch: species identity, widened acceptance, addition ledger, automatic second path

Date: 2026-12-08. Status: proposed, not approved. Harness: `threaded_unified`.

Line numbers refer to `feat/cbyd-run-report` at `4c47b5b`, the code that produced the runs below.

## 1. Why

On the CbyD dev100 product-blind run (Opus 5.5, thinking low, eval runs `055a161f…` + `d7fcde61…`
against baselines `bfd62e05…` + `a9bab91e…`) the harness did not beat the one-shot baseline on
product prediction and took about three times as long.

The traces show that most harness losses are not chemistry errors by the model. They are the
harness rejecting or mis-recording correct chemistry:

- 14 of 100 harness runs stopped without finishing. On those 14 the baseline matched the recorded
  structure in 10 and the harness in 4. On the 86 that finished, the harness led 62 to 53.
- Every one of the 14 stops traces to a bookkeeping cause listed in section 3. None is a case
  where the model had no valid step to offer.
- The harness's own scorer marks 44 of 343 accepted steps invalid (baseline: 32 of 329). 21 of the
  30 atom-balance failures are a rescue-added water or methanol that the scorer does not see.

The goal is to patch the loop so that a correct mechanism is accepted, recorded as valid and
finished. The one-shot baseline is a control and is out of scope: nothing here touches
`baseline_runner.py`, the `baseline_mechanism` prompt or what the baseline is given.

## 2. Goals, non-goals, anti-goals

**Goals**

1. No run ends without an answer because of a species-identity or filter error.
2. Radical, single-electron-transfer and heterogeneous-metal steps that are chemically right pass.
3. A step that needs a species the state does not hold (solvent, a further reagent equivalent,
   work-up water) passes, and the species is accounted for over the whole path.
4. A dead end leads to an automatic second path from a fork point, with fresh budgets.
5. The in-loop validators, the audit and quality_v1 agree on whether a step is valid.

**Non-goals**

- Any change to the baseline arm.
- A new harness architecture. The propose → validate → accept loop stays.
- Rate laws, surface science or a real model of a heterogeneous catalyst.
- CbyD input changes. Three are noted in section 9 as a separate decision because they change
  what both arms see.

**Anti-goals**

- Widening that lets a wrong step pass. Each widening below is limited to a named residual shape
  and is recorded on the step, so the audit can still grade the path `approximate`.
- Hiding failures. A run that used a relaxation must say so in its events and its audit.
- Tuning on anything but the `dev` split. The regression fixtures come from dev100 only.

## 3. Findings

### 3.1 Why the 14 runs stopped

| Runs | Cause | Where |
|---|---|---|
| 3 (Pd/C + formate, Pd(OH)2/H2, Raney Ni/H2) | Metal hydrides (`[PdH-]`, `[PdH+]`, `[PdH2]`, `[NiH2]`) and bare `[Pd]` rejected as "degenerate": any species with one heavy atom is refused. 18 rejections in all. | `_is_degenerate_intermediate_smiles`, `tools.py:2259` |
| 2 (Heck with Et3N, HCl/dioxane) | The step's focal species was an ion pair (`CC[NH+](CC)CC.[I-]`) and any dotted intermediate is refused. Both runs had 3 accepted steps and only the closing acid–base step left. 8 rejections in all. | same function, `"." in text` |
| 3 (Birch, dithionite, Cp2TiCl) | A radical appears twice in the resulting state, once as written and once with its `\|^1:n\|` tag, so atom balance fails. Reproduced with `predict_mechanistic_step` alone. | `tools.py:7113`: `predicted_intermediate not in resulting` is a string test, and radical steps skip `_dedupe_species` (`tools.py:7115`) |
| 4 (TBAF ×3 silyl groups, LiBH4, NaBH(OMe)3, allylMgBr work-up) | A second copy of a species is lost. Non-radical steps run `_dedupe_species`, so a second `TBSF`, `BH3`, `Bu4N+` or `HOMgBr` collapses into the first and the step comes up short by exactly that species. In three of the four the reagent also sits in the state as a salt (`[BH4-].[Li+]`) while the SMIRKS uses the free ion, so the spectator carry declines to repair it. | `tools.py:7115`; `core/spectators.py` reactant match |
| 2 (Zn/H2SO4, NaOMe then HOAc) | `incomplete_candidate_payload` four times: an `et:` push from a bulk metal atom read as invalid, and a heuristic fallback after an LLM error. | `tools.py:6507`, `coordinator.py:3460` |

Seven of these are the first live runs of the radical path. The radical release note says the
medium tier "carries no radical cases; radical capability is covered by the deterministic
contract tests" (`docs/benchmarks/2026-11-radical-support.md`). The contract tests pass the
intermediate in the same spelling as the state, so they never hit the string mismatch.

### 3.2 Rejection carries no information

After a pre-validation rejection the reproposal gets no hints: the `all_candidates_rejected`
branch (`coordinator.py:6112`) sets none, and the thread's avoid note is the fixed text
"previous proposal had no executable candidates (1 rejected before validation)"
(`_thread_record_failed_round`, `coordinator.py:5129`). The model is never told which species was
refused or why. In the Pd/C, Raney Ni, Birch and dithionite runs it re-proposed the identical step
every round until `max_reproposals_per_step` ran out.

### 3.3 Rescue additions: the audit counts them, the scorer does not

- `audit_mechanism` adds every step's `rescue_additions` to the net equation and grades the path
  `reconciled` when it balances (`core/mechanism_audit.py:349–356`, `:472–477`). The accounting
  over several steps that we want already exists at this level.
- `steps_from_snapshot` builds each `QualityStep` from `current_state` and `resulting_state` only
  (`quality_scoring.py:728`). `_atom_balanced` and `_smirks_matches_states` then see water appear
  from nowhere and mark the step invalid.
- `cbyd/run_report.path_invalid` treats `step_validity < 1` as an invalid path. So 9 of the 13
  harness-only exact matches were reported as "exact product, invalid path".
- 23 steps were accepted through rescue additions: water 11, methanol 2, `[H+]` 2, others 8.

### 3.4 The re-check process

The user's question was whether a second attempt is cut short because steps are counted in total.

- **Step count: not the problem.** `_backtrack` sets `state.step_index = bp.step_index`
  (`coordinator.py:4758`) and the loop tests `state.step_index < max_steps` (`:5672`). The cap is
  on path depth, and a second path starts from the fork's depth.
- **The second attempt never starts.** `_backtrack` has no caller on this branch or on `main`.
  When every candidate of a step fails and a branch alternative exists, the loop calls
  `_pause_for_last_chance` (`:6527`), which pauses for a human "continue". In an eval, bridge or
  product run nobody resumes, so the pause is the end. Across the 100 runs: 40 branch points
  created, 0 `backtrack` events, 1 run ended on `last_chance_backtrack`.
- **Budgets would not reset anyway.** `reproposals_by_step` (`:5668`) is keyed by step number and
  lives for the whole loop, so a second path reaching step k would inherit what the first path
  spent there. `max_runtime_seconds` is one clock for all paths.
- **Alternatives are scarce.** Only about one accepted step in nine had a second validated
  candidate, and a backtrack can only return to those.
- **Amathaspiramide did not dead-end.** All 9 steps validated first time with one candidate each;
  the run completed on the wrong reaction (a Nef-type hydrolysis of the nitro group instead of
  aminal hydrolysis). The only signal was the audit: grade `approximate`, with nitrous acid left
  over in the net equation. Today nothing acts on that grade.

### 3.5 Smaller findings

- Stereo: 11 harness answers have the right structure with stereo descriptors missing (baseline
  4). The model drops them while rewriting the state mid-path. No validator looks at stereo and
  the proposal prompt does not mention it.
- A failed run can carry an audit that says `grade: exact, targets_reached: true` (the Pd/C run),
  because the audit runs on whatever path exists.

## 4. Approaches

**A. Fix each failure where it shows.** Exempt metals in the degenerate filter, compare the
radical intermediate by canonical key, stop deduping, teach the scorer about additions, call
`_backtrack`. Smallest diff. It leaves three different notions of "same species" in the tool, the
spectator carry and the validators, which is how these bugs arose.

**B. One species-identity layer, then the fixes on top (chosen).** A single helper answers "is
this species in this state" and "how many copies", ignoring the radical tag and salt pairing, and
every consumer uses it. The targeted fixes in A then become short. More files touched once,
fewer special cases afterwards.

**C. Make the loop permissive and let the audit judge.** Accept any step that parses and grade at
the end. Rejected: it gives up the per-step feedback that produced the 14 reproposal recoveries,
and it turns the audit into the only safeguard.

B is chosen because seven of the fourteen stops are species-identity errors and a patch at each
site would leave the next site to fail the same way.

## 5. Design

### 5.1 Species identity (`mechanistic_agent/species_identity.py`, new)

One module, RDKit only, used by the step tool, the spectator carry, the atom-balance validator,
the rescue and quality_v1.

- `species_key(smiles)`: canonical SMILES with atom maps removed, radical count kept in the key
  and the `|^1:n|` text tag dropped. `X` and `X |^1:5|` have the same key.
- `fragments(state)`: a `Counter` of `species_key` over dot-separated fragments. `[BH4-].[Li+]`
  counts as one `[BH4-]` and one `[Li+]`.
- `contains(state, species)` and `count(state, species)` on that counter.

State lists keep the spelling the model wrote; only comparisons change.

Consequences:

- `predict_mechanistic_step` appends `predicted_intermediate` only when `contains` is false. This
  removes the radical duplicate.
- `_dedupe_species` no longer runs on `resulting_state`. A state is a multiset. Two copies of a
  product stay two copies.
- The spectator carry matches SMIRKS reactants with `contains`, so a free ion matches its salt.
  It also restores a dropped copy of a species that the SMIRKS produces and that the current state
  already held (the second `HOMgBr`).
- When the model writes a duplicate product once (it lists species as a set), the carry adds the
  missing copy if that alone balances the step, and records it in `spectators_carried` as today.

### 5.2 Widened acceptance for metals and ion pairs

In `_is_degenerate_intermediate_smiles`:

- A species containing a d-block metal is never degenerate. `[PdH2]`, `[NiH2]`, `[PdH-]` and
  `[Pd]` pass. The exact list of bare halides, alkali cations, `[HH]` and `[O]` is unchanged.
- A dotted intermediate is not refused. The focal species becomes the fragment with the most
  heavy atoms that differs from the current state; the full dotted string still goes into the
  resulting state.

Convention for heterogeneous catalysts, stated in the proposal prompt's existing METAL STEPS line
and in `docs/PRD_catalysis_handling.md`: the surface is drawn as one metal atom. H2 on Pd/C is
`[HH] + [Pd] → [PdH2]`, then hydride and proton delivery, returning `[Pd]`. The support (`[C]`)
is a spectator. Under `metal_center_policy: soft` these states are possible (Pd(II), 14 e) and
pass; `catalyst_regeneration` already accepts return to the starting species. No change to
`organometallic_chem/` or `STEP_DELTAS`, so no conventions bump for ChemIllusion.

Safeguard: a path that uses a metal hydride must return the metal to a starting or earlier form by
the end, or the audit's existing `unregenerated_catalyst` finding grades it `approximate`.

### 5.3 Radical and single-electron steps

- The duplicate is fixed by 5.1.
- `et:` from a neutral metal atom (Li, Na, K, Zn, Mg, Sm, Ti(III)) to a substrate atom is a valid
  push on its own. The builder first reproduces the three stored `invalid_electron_pushes`
  rejections, then fixes the check at `tools.py:6507` / `coordinator.py:3460`.
- Dissolving-metal and SET safeguard: the strict radical electron inventory still runs. What
  changes is which species count as the same, not how electrons are counted.
- New live-shaped tests feed the model's own spelling (state without the tag, intermediate with
  it) so the contract tests cover what a run actually sends.

### 5.4 Additions ledger

A rescue addition or a drawn reagent equivalent lets the step pass and is settled over the path.

Step level:

- A step whose only failed check is atom balance, and that balances once its `rescue_additions`
  are applied, is accepted with `acceptance_kind = validated` and a new
  `additions_pending: {add_reactants, add_products, source}` on `mechanism_step_accepted`.
- `source` is one of `pool` (a starting material or a conditions acid/base candidate: a further
  equivalent), `ubiquitous` (water, hydronium, hydroxide, `[H+]`, and the alcohol matching an
  alkoxide or ester already present) or `invented` (anything else).
- `pool` and `ubiquitous` additions need nothing more at the step. An `invented` addition is
  accepted only as `soft_advance` with a `balance_flag`, as an unbalanced step is today under
  `balance_mode: deferred`.

Path level, in `audit_mechanism`:

- The audit already nets additions. It gains a `ledger` listing each addition with its step, its
  source and how it closed: `consumed` (it appears in the net equation as a reagent), `returned`
  (added at step k and released at step m, so it cancels as a catalyst or shuttle) or `unused`
  (today's `unused_addition` finding).
- Grade rules stay: balanced with additions is `reconciled`; any `invented` addition that is not
  `returned` or any unresolved flag is `approximate`.
- The overall reaction reported for the run lists consumed additions as reagents, so the balanced
  equation is honest about needing, say, one water.

Scorer:

- `QualityStep` carries `additions`. `_atom_balanced` and `_smirks_matches_states` apply them
  before comparing. A step that is valid only with additions scores as valid and is listed under
  a new `steps[].additions`.
- `quality_v1` `reagents_and_solvent` already penalises closure problems; an `invented`,
  unreturned addition is counted there, not in `step_validity`.
- Baseline steps have no `rescue_additions`, so their scores do not move. Baseline scoring code
  paths are otherwise untouched.

### 5.5 Automatic second path

Applies to unverified runs. Verified mode and the `last_chance_backtrack` pause for interactive
UI runs stay as they are, behind a new `RunConfig.unattended` flag that `main.py eval`, the bridge
and the embedded runtime set to true and the web UI leaves false.

Triggers, in order, when a step is exhausted (reproposals spent, no soft advance applies):

1. **Backtrack.** If a branch point has an untried alternative, call `_backtrack` (wire the
   existing function in place of the pause).
2. **Restart from a fork.** If none has, restart from the latest step whose proposal the model
   itself marked below high confidence, else from step 0. The thread forks to that step and the
   next turn carries a note: the species and step where the first path stopped, the failed checks,
   and "choose a different step here". This is a fresh proposal, not a stored alternative.
3. **Flagged advance.** If the restart budget is spent and the best failing candidate fails only
   atom balance, accept it as `soft_advance` with a `balance_flag` so the path finishes and the
   audit grades it. If it fails bond/electron or state progress, the run fails as today.

A fourth trigger covers a path that finishes but is wrong, like Amathaspiramide:

4. **Restart on a poor audit.** When the model declares `final_step` and the audit grade is
   `approximate` with an unbalanced net equation, run trigger 2 once. Both paths are audited and
   the run keeps the one with the better grade (`exact` > `reconciled` > `approximate`), then
   fewer flagged steps, then fewer steps. The other is recorded with `failed_path_recorded`.

Budgets:

- `RunConfig.max_path_restarts`, default 1 for unattended runs. Backtracks to stored alternatives
  do not count against it.
- On any backtrack or restart, `reproposals_by_step` and `reproposal_hints` are cleared for every
  step after the fork.
- `step_index` already resets to the fork. `max_steps` keeps meaning path depth.
- Runtime: each path gets the full `max_runtime_seconds`; a new `max_total_runtime_seconds`
  (default 2× that) bounds the run.

Events: `backtrack` (existing), new `path_restarted` `{from_step, reason, restart_count}` and
`path_selected` `{kept, dropped, grades}`. `/observatory` already shows failed paths.

### 5.6 Informative rejection

- The `all_candidates_rejected` branch sets `reproposal_hints[step]["rejection_notes"]` from
  `proposal_output["rejected_candidates"]`: species, reason code and a one-line fix, for example
  "`[Cl-]`: a bare halide cannot be the focal intermediate; give the organic species that changes".
- `_thread_record_failed_round` writes the same per-candidate text into the avoid note in place of
  the fixed sentence.
- If a reproposal's candidates have the same `species_key` and reason as the previous round, the
  loop skips the remaining rounds for that step and goes to 5.5. Four identical rounds cost
  30–100 s per stopped run.

### 5.7 Stereo carry (lower priority)

- New soft check after the step tool: the count of defined stereocentres and stereo double bonds
  on atoms outside the mapped reaction core must not drop from the current state to the resulting
  state. When it drops and the species is otherwise the same up to stereo, the harness restores
  the current-state descriptors (as the spectator carry restores species) and emits
  `stereo_carried`. When it cannot restore them, it emits `stereo_dropped` as a warning. It never
  rejects a step.
- One sentence in the `propose_mechanism_step` prompt asking for stereo to be kept on untouched
  centres. This is a prompt change and needs approved evidence traces, so it ships separately.

### 5.8 Audit on failed runs

`mechanism_audit` on a run that failed or paused sets `targets_reached: false` and
`path_complete: false`, and its grade is capped at `approximate`.

## 6. Order of work

| Phase | Content | Depends on |
|---|---|---|
| 1 | 5.1 species identity; 5.2 filter widening; 5.3 radical/SET; 5.6 informative rejection; 5.8 | — |
| 2 | 5.4 additions ledger in the acceptance event, the audit and quality_v1; `run_report.path_invalid` reads the new step validity | 1 |
| 3 | 5.5 automatic second path | 1 |
| 4 | 5.7 stereo carry, then the prompt sentence as its own PR | 1 |

Each phase is its own PR. Phases 2 and 3 are independent of each other.

## 7. Testing and evidence

Fast tests (`tests/fast/`), written first:

- `test_species_identity.py`: radical tag, salt vs ions, duplicate counts.
- Regression fixtures from the 14 stopped dev100 runs: the stored current state and candidate of
  each failing step replayed through `predict_mechanistic_step` and the validators, expecting
  acceptance. Structures come from the `dev` split, which is the tunable one; none from
  `calibration` or the sealed holdout.
- Degenerate filter: metal hydrides and ion pairs pass, `[Cl-]` and `[HH]` still fail.
- Ledger: a water-rescued step scores valid in quality_v1 and `reconciled` in the audit; an
  `invented` unreturned addition grades `approximate`; baseline step scoring is byte-identical on
  the stored baseline runs.
- Second path: scripted proposals where path 1 dead-ends at step 3 and path 2 completes; assert
  `backtrack` or `path_restarted`, cleared reproposal budgets, depth-based step cap, and that an
  interactive (not unattended) run still pauses.
- Poor-audit restart keeps the better-graded path.

Offline replay before any live run: re-score the stored dev100 harness runs with the new
quality_v1 and audit. Expected: the +H2O/+MeOH invalid steps become valid, and no baseline number
changes.

Live evidence, per `docs/change_evidence_policy.md` (validators and coordinator wiring: fast tests
plus improvement on `medium`, `hard` preferred; CODEOWNERS review for validator changes):

- `medium` and `hard10` with `threaded_unified`, same model and thinking level as the current
  reference rows.
- CbyD dev100, harness arm only, re-run on the same 100 cases. Pre-registered checks: stopped
  runs ≤ 3 of 100 (was 14); no-answer 0 (was 3); structure match on the 14 formerly stopped cases
  ≥ 8 (baseline 10, harness 4); wall time per case not above the current 97 s.
- The baseline arm is not re-run. Its stored results are the control.

## 8. Risks

- **Multiset states change stored-run comparisons.** Old runs deduped; replay tools must read both.
  `chosen_path_from_events` and the audit already count species, so the risk is in the step tool's
  callers and the UI state view.
- **Salt-agnostic matching could hide a real counter-ion error.** Atom balance still counts every
  atom and the net charge, so a lost counter-ion still fails; only membership tests change.
- **Second path doubles cost on hard cases.** Bounded by `max_path_restarts = 1` and the total
  runtime cap. Expected on roughly the 11% of runs that grade `approximate` plus the stops.
- **Flagged advance could finish a wrong path.** It is limited to atom-balance-only failures and
  always leaves an unresolved flag unless the path later settles it, so such a run cannot pass.
- **ChemIllusion.** These are harness-engine changes, so the runtime-bump workflow will open its
  PR after merge. `unattended` must be set by the embedded runtime, and `additions_pending`,
  `path_restarted` and `path_selected` are additive event fields.

## 9. Separate decisions (not part of this patch)

These change the CbyD blind input and therefore both arms. They are listed so the benchmark
owner can decide; the patch does not depend on them.

- The export lists a salt and its ions together (`[K+]`, `[OH-]`, `[K+].[OH-]`).
- Runs show 25 °C when the source says reflux, because the run input defaults the temperature.
- Solvents are withheld, so there is no proton source and anions look like final products.
- The report's "wrong stereo" label also covers charge-only mismatches (5 harness, 12 baseline).

## 10. Left to the builder

- Exact names of helper functions and event fields beyond those given.
- Whether `species_identity` wraps or replaces `_canonicalise_candidate_smiles` for the key.
- The wording of rejection notes.
- How the restart note is phrased in the thread.

## 11. As built (2026-12-08)

Branch `fix/harness-loop-species-identity`. This section records where the code differs from
sections 5 to 7 and why. Where they disagree, this section is what the code does.

### 11.1 Corrections from the design review

| Section | The design said | What is true, and what was built |
|---|---|---|
| 5.4 | The scorer applies `add_reactants` and `add_products`. | The coordinator already merges `add_products` into the accepted `resulting_state` (5 of 5 stored events); `add_reactants` are not in the recorded `current_state` (21 of 21). The scorer applies `add_reactants` only. |
| 5.4 | The audit already nets additions. | It counted `add_products` twice (once in the state, once as an addition). Fixed with `mechanism_audit.unapplied_products`: an added product counts only when the step's resulting state does not hold it. Four stored events are affected. |
| 5.3 | The metal path refuses `et:` moves. | `_parse_candidate_pushes` dropped every atom-sourced one-electron move, metal or not. Fixed there. |
| 5.5 | Second-path triggers hang off the pause. | 7 of the 14 stops ended as `run_failed` while still proposing and never reached the pause. The five proposal-phase exits call the same second path. |
| 5.8 | Failed runs get an audit that looks finished. | Failed runs do; paused runs got no audit at all. Both now get one with `path_complete: false`. A failed run no longer makes the reconciliation model call. |
| 3.4 | `threaded_unified` runs `balance_mode: deferred`. | It runs `proton_deferred`. |

### 11.2 Deliberate differences

- **`_dedupe_species` is kept (5.1).** The step tool still collapses duplicate species. The
  fragment-level spectator carry restores a collapsed copy when that balances the step, which is
  the case that stopped runs. Removing the dedupe changes every step output and is not needed.
- **Ion pairs only (5.2).** A dotted intermediate is reduced to its focal fragment only when a
  fragment is charged. Several neutral molecules are still refused as disconnected.
- **Additions never tighten a grade (5.4).** The design downgraded a step with an `invented`
  addition to `soft_advance` and graded an unreturned invented addition `approximate`. Under
  `proton_deferred` that would reject steps that pass today. As built: acceptance is unchanged,
  the audit gains a `ledger` (`source` = `pool` / `ubiquitous` / `invented`; `closed` =
  `consumed` / `returned` / `unused` / `released`) and an `invented_reagent` finding, and grade
  rules stay as they were. No `additions_pending` field was added: `rescue_additions` on the
  acceptance event already carries it.
- **Scoring changed in place, no new version (5.4).** A baseline step that writes a reagent into
  its `current_state` is balanced and judged by the reagents and connectivity checks. A harness
  step that got the same reagent through a rescue was scored on the state before the rescue and
  failed balance. Folding `add_reactants` into the scored state gives both arms the same
  treatment. Baseline steps carry no additions: 0 of 100 baseline cases change.
- **Restart goes to the start of the loop (5.5).** Proposals carry no confidence field, so "the
  latest low-confidence step" has nothing to read. A restart returns to the state the loop
  started in, which is also what "start back with a better initial step" asks for. A path with
  no accepted step is not restarted: the reproposals already covered it.
- **No flagged advance at the end (5.5, trigger 3).** Not built. Whether a new soft advance may
  override `balance_mode` is an open decision.
- **Poor-audit restart is opt-in (5.5, trigger 4).** Built as `RunConfig.restart_on_poor_audit`,
  default off. On the stored dev100 harness runs 14 of 86 finished paths end `approximate` and
  unbalanced; 7 of those have the exactly correct product, 3 the wrong constitution. Keeping the
  better-graded path could trade a correct product for a tidier wrong one.
- **Restored paths are written to the log again (5.5).** When an earlier path is kept, its
  `mechanism_step_accepted` events are appended again with `restored: true`. Every reader then
  sees the right final path with no special case. `chosen_path_from_events` and `/observatory`
  also drop the steps after a `path_restarted`.
- **`unattended` is set by `main.py eval` only.** `CreateRunRequest.unattended` lets an API or
  embedded host opt in. The API runsets wait `max_runtime_seconds + 30` for a run, which a
  restart can exceed, so they are unchanged. ChemIllusion is unchanged until it opts in.
- **Stereo carry is opt-in (5.7).** Built and tested (`core/stereo_carry.py`,
  `RunConfig.stereo_carry_enabled`, default off). On the stored dev100 harness paths it restores
  something in 8 of 343 steps and changes no final product. The harness loses stereo in 11
  products against the baseline's 4, but almost always at a centre the reaction creates or
  reacts at, which only the model can assign. `stereo_dropped` is reported either way. The
  lever for that gap is the prompt sentence in 5.7, which is evidence-gated and not in this patch.
- **Fixtures are hand-built analogues (7).** No CbyD structure is in the tests.

### 11.3 Also fixed on the way

- `declared_final` was unbound when a resumed run applied a stored alternative on its first loop
  iteration, and stale when an alternative followed a failed final-step proposal.
- `_backtrack` emitted `backtrack` after the alternative's acceptance; `/observatory` would then
  have dropped the alternative it had just accepted. The event now goes first.
- `scoring.extract_accepted_path` and the CbyD run report read every acceptance event. They now
  read the final path. No stored run has a repeated step index (0 of 394), so no stored score moves.

### 11.4 Measured offline (no model calls)

| Check | Result |
|---|---|
| Fast suite, `origin/main` | 1594 passed, 22 skipped |
| Stored dev100 harness runs re-scored (additions applied) | valid steps 299 → 315 of 343; 19 of 100 cases change; mean quality_v1 729.8 → 732.0 |
| Stored dev100 baseline runs re-scored | 0 of 100 cases change |
| Stored runs with a repeated acceptance index | 0 of 394 |
| Stereo carry on stored harness paths | 8 of 343 steps restored; strict product matches 46 → 46 |
| Finished harness paths that are `approximate` and unbalanced | 14 of 86 (7 with the correct product) |

Not measured: whether the 14 stopped runs now finish. That needs model calls (section 7).

### 11.5 Open decisions

Answered on 2026-12-08: see section 12.

1. Flagged advance at the end of the restart budget (trigger 3): may it override `balance_mode`?
2. Turn `restart_on_poor_audit` on for an experiment, given the 7-of-14 result?
3. Keep the in-place scoring change, or publish it as a new scoring version? Harness records
   published before it would score a rescued step lower than records published after.
4. Should the embedded runtime (ChemIllusion) and the API runsets run unattended?
5. Stereo: ship the prompt sentence through the evidence gate?

## 12. Decisions on 11.5 and what the first reruns showed (2026-12-08)

### 12.1 Decisions

| 11.5 item | Decision | Built |
|---|---|---|
| 1. Flagged advance may override `balance_mode` | Yes | `Coordinator._last_resort_candidate`: when no stored alternative and no restart is left, a candidate whose only failed check is atom balance is accepted as `soft_advance` with `balance_flag.last_resort`. At most `max_last_resort_advances` per path (default 2, 0 = off). A restart is always tried first. |
| 2. `restart_on_poor_audit` for an experiment | Yes | `main.py eval --restart-on-poor-audit`, recorded in the eval run's metadata. Still off by default. |
| 3. Scoring change in place or a new version | Plan re-runs and re-scores of old data, starting small | 12.4 |
| 4. Embedded runtime and API runsets unattended | Yes, ChemIllusion too | `EmbeddedMechanismRuntime.create_run` defaults `unattended` to true. The API runsets and the verification job set it and wait twice `max_runtime_seconds`. ChemIllusion branch `agent/wiggum-unattended-runs` sends `unattended: true` and allowlists `path_restarted`, `path_selected` and `restored` in exported replays. |
| 5. Stereo prompt sentence | No | Nothing. Stereo carry stays opt-in. |

### 12.2 Reruns of four stopped cases

Four of the 14 stopped dev100 cases were rerun on the branch (eval runs `90918c3a`, `cb44b39e`,
`1c3fa0b1`, `df7fd463`; Opus 5.5 low, headless responder). All four paused on main and all four
finish on the branch. Every run logged `spectators_carried` and none logged `path_restarted`, so
the identity and carry fixes did the work and the second path has not yet run live. One case
(`cbyd_30e1d3b3`) now reaches the exact product; the other three finish with the product they
were already heading for (two wrong constitution, one wrong stereo). Four single samples chosen
as most repairable support no quality claim.

### 12.3 Lessons from those reruns, and what was changed

1. **A correct path was graded `approximate`.** `cbyd_30e1d3b3` uses two equivalents of the
   Grignard (one deprotonates N–H, one adds) where the pool lists one. The step validator passed
   step 1 with the second equivalent as excess, but once a later step consumed it the net
   equation held one whole Grignard too many and the net-level rule, which wants the excess
   intact, could not see it. `mechanism_audit._drawn_spare_equivalents` now credits spare
   equivalents that validated steps drew in to the starting side when they close the net equation
   exactly or leave only protons (`excess_equivalents_consumed`, grade `reconciled`).
   On the stored dev100 harness runs this resolves 9 of the 14 finished paths that graded
   `approximate`, including all 7 with the correct product (water, methanol, ammonia, HF, HCl used
   in excess). That is also the set `restart_on_poor_audit` would have restarted, so the
   experiment in decision 2 is now much less likely to trade away a correct answer.
2. **An outage looked like a model failure.** Six earlier reruns had no model answer: the headless
   responder ran the first `claude` on `PATH`, an old install that rejects `--model`. Each request
   was retried four times (about 215 s), the proposal tool then tried its fallback model, and the
   run ended as `proposal_incomplete_loop`, the same reason a model that omits SMIRKS gets. Now:
   two unanswered proposals in a row end the run as `inference_unavailable`; `main.py eval` warns
   about such cases; the responder exits 78 at once on a CLI that cannot run the command and
   `bridge-serve` does not retry it; `--check` reports the binary and version before a run.
3. **Finishing is not correctness.** Three of the four repaired runs still end on the wrong
   product. The loop patch removes stops; it does not change which reaction the model picks.
   The remaining gap to the baseline has to be measured on the full paired dev100.

Not changed: the fallback model. A bridge run whose responder fails still tries the catalog
fallback (`gpt-4o`), which fails on the missing key in a few hundred milliseconds. It is noise in
the event log, not a cost.

### 12.4 Re-scoring and re-running old data: start small

What changed in scoring on this branch, both applied in place under `quality_v1`/`quality_v2`:
rescue `add_reactants` are folded into the scored state (11.2), and the closure audit credits
consumed excess equivalents of a starting material (12.3).

Measured offline, nothing written:

| Stored runs | Cases | Scores that move | Effect |
|---|---|---|---|
| dev100 harness, additions folded in | 100 | 19 | mean quality_v1 729.8 → 732.0 |
| dev100 harness, consumed-excess rule | 100 | 2 | one case passes that did not |
| dev100 baseline, both changes | 100 | 0 | none |
| Four November before/after sets (resonance, radical), all changes | 40 | 3 | +74 quality_v1 points each, pass false → true; quality_v2 unchanged in all 40 |

In the November sets the same case moves in both arms of the resonance pair, so that comparison
is unchanged; in the radical pair only the "before" arm moves, which narrows its mean gap by 7.4
points.

Limits found:

- The eval runs behind the October leaderboard records (`results/runs/2026-09-29…` to
  `2026-10-11…`) are not in this checkout's store (`../wiggum-data`), and published records carry
  no steps. Those records can only be re-scored from the store that produced them, or re-run.
- The CbyD `invalid_path` label reads the run's own audit for harness runs and the scorer's
  closure for baseline runs. The run's audit uses the wider reagent pool (starting materials plus
  the conditions step's acid/base candidates), so the consumed-excess rule reaches further for
  the harness than for the baseline. 49 of 50 baseline paths in each dev100 half grade
  `approximate` in the closure today.

Plan, smallest first:

1. Done: dry-run re-score of everything re-scorable in the local store (table above).
2. Rerun the other ten stopped dev100 cases on the branch, with `--restart-on-poor-audit` off.
   These include the five all-rejected and two incomplete-proposal stops, which are the cases
   that should exercise the second path and the last-resort advance.
3. Paired dev100 on the branch, harness arm only (the baseline arm is unchanged code and its
   stored runs stand): about 1.5–2.5 hours in parallel through the headless responder. Compare
   with yesterday's harness numbers under the new scoring, both arms re-scored from the store.
4. Same 100 cases with `--restart-on-poor-audit`, to see how often it fires and what it keeps.
5. Medium tier, for the evidence gate.
6. Only then decide about the published board: re-run the October hard10 pairs on the branch, or
   find their store and re-score. Until then the board keeps its numbers, and any new record is
   published with a note that rescued steps are scored with their additions.

## 13. Four updates before the stress-20 run (2026-12-08)

Fourteen reruns of stopped dev100 cases finished on the branch without the second path or the
last-resort advance firing once. What they showed instead is notation and bookkeeping: steps the
harness accepts that the scorer cannot credit, proposals refused for a mechanical slip, and
stereo drawn flat. Four updates followed. None changes a prompt, and the baseline arm's
generation is untouched; the scorer changes apply to both arms.

### 13.1 What was built

| # | Update | Where | Effect measured offline |
|---|---|---|---|
| 1 | The SMIRKS and the state are compared species by species, tolerant of spelling: a species drawn flat matches the state's stereoisomer, a covalent alkali-metal bond is the ion pair. A harness step's recorded extra reagent equivalents (`excess_reagent_reconciled`, positive count) count for its balance and SMIRKS checks, and are judged as an introduced reagent. | `mechanistic_agent/smirks_state.py`, `quality_scoring.py` | dev100 harness: valid steps 315 → 329 of 343, passes 29 → 33, mean quality_v1 733.1 → 736.0, quality_v2 793 → 806; no case loses points. Baseline: valid 296 → 300 of 329, mean 702.8 → 703.2, no case loses points. |
| 1 | Harness gate `smirks_reactants`: a SMIRKS that reacts a whole species the reaction does not have fails the candidate on the first proposal round of a step. | `Coordinator._notation_checks` | Would fire on 0 of 343 stored dev100 steps and 0 of 73 rerun steps. |
| 2 | `repair_explicit_hydrogen_counts`: a bracket that double-counts an explicit mapped hydrogen is lowered. | `core/smirks_repair.py`, called in `tools.propose_intermediates` | Repairs 5 of the 8 proposals refused before validation in the reruns (the other three: a core-only aromatic fragment, `[HH]`, a bad `mech` block). |
| 2 | `explicit_proton_transfer`: a folded pure proton transfer is rewritten with the hydrogen mapped and its two arrows. | same | Applies to 35 of 343 stored dev100 steps with no step turning invalid, and to 9 of 73 rerun steps, 5 of which turn valid (the Birch case). |
| 3 | Stereo carry on in `threaded_unified`; gate `stereo_retained` for a result drawn with no stereo at all. | `harness.json`, `Coordinator._notation_checks` | The gate would fire on 3 of 343 stored dev100 steps and 1 of 73 rerun steps. |
| 4 | The strict electron inventory counts metals and heavier main-group elements. | `core/radical_validation.py` | Baseline arrows failures 11 → 9 on dev100; reruns 15 → 13. |

### 13.2 Design choices

- **The gates cost at most one proposal per step.** They are enforced only while the step has
  used no reproposal, and are a report (`notation_check`, `enforced: false`) afterwards. A model
  that repeats the slip is accepted on the next round, so a gate cannot by itself create a dead
  end. The 20-case run is where their real firing rate and their effect are measured.
- **The reactant gate only fails what is unambiguous.** A reactant is `absent` only if it is a
  whole species of two or more heavy atoms, holds no metal, and matches nothing in the state
  under any spelling, no protonation state of a held species, and no listed reagent.
- **Recorded equivalents are checked, not trusted.** The scorer adds them to the state only when
  they do balance the step, keeps the path's closure on the bare states (folding them into the
  state turned two reconciled closures approximate), and counts the reagent as an introduction
  under `reagents_and_solvent`, as it does for a species a baseline step writes into its state.
- **The stereo carry result of section 11.4 was a floor.** An offline replay cannot pass restored
  stereo on to later steps, which were recorded without it. In the reruns one step that drew
  three centres flat is fully restorable; one that drew four flat is not, and is what the gate
  is for.

### 13.3 What these do not fix

- **Incomplete arrows on metal steps.** With metals counted, the strict inventory reads the
  reruns' metal steps and still fails most of them for a real reason: a one-electron reduction
  of an arene or iminium drawn with one arrow where the resonance shift needs more, or an atom
  abstraction with two of its three fishhooks. Only the model can supply those arrows, which is
  prompt territory and evidence-gated.
- **Core-only fragments with a wrong hydrogen count** (`[CH2:10]` for an atom that has one
  hydrogen): seven steps of one dev100 case still fail `smirks_matches_states`.
- **Stereo at a new or reacting centre**: only the model can assign it.
- **Salts listed twice in the CbyD blind inputs** (49 of 100 dev100 cases give a salt and also
  its ions): an input-builder change that would alter both arms' inputs, left for a decision.

### 13.4 The stress-20 set

`evals/cbyd/cbyd_v1/templates/dev_A_stress20.json` in the data checkout: 20 tier-A `dev` cases
not in dev100, chosen from the model-visible inputs only, in seven categories (metal electron
transfer, organometallic with an acidic hydrogen, stereo-rich substrate, Pd coupling, salt or
base alkylation, aqueous hydrolysis, tin or AIBN radical). It is a probe of these updates and of
the second path, not the evidence gate, which still needs the full dev100 harness arm and the
medium tier.
