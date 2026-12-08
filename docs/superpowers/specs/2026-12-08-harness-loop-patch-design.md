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
