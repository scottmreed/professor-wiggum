# Mechanistic Agent - Runtime Notes

This repository now runs on a local-first architecture:

- Runtime orchestration: explicit coordinator/state machine in `mechanistic_agent/core/`
- API service boundary: FastAPI app in `mechanistic_agent/api/`
- UI: static HTML/JS/CSS in `mechanistic_agent/ui/`
- Persistence: SQLite database at `data/mechanistic.db` (default: sibling **wiggum-data** checkout — see [docs/DATA_SETUP.md](docs/DATA_SETUP.md))
- Curated assets:
  - `skills/mechanistic/` (LLM prompts, few-shot files, and deterministic validators — formerly `prompt_versions/`)
  - `skills/project/` (project-level skills used outside mechanism prediction)
  - `traces/` (run traces + PR evidence traces, including per-run scratchpad files)
  - `harness_versions/` (per-harness subdirectories with `harness.json`)

## Local data checkout (forkers)

Bulk/runtime data defaults to sibling **`../wiggum-data`** when that directory exists.
Forks and CI without a separate checkout keep the legacy in-repo layout (`data/`,
`traces/runs/`, etc.) automatically.

Set `MECHANISTIC_DATA_DIR` to point anywhere you prefer. Details:
[docs/DATA_SETUP.md](docs/DATA_SETUP.md).

## Verified vs Unverified

- `unverified`: runtime can auto-generate mechanism steps and validates each step. This is the only mode offered in the **web UI**; use it for interactive runs.
- `verified`: runtime requires user-submitted mechanistic steps, then validates each step deterministically. **Verified mode is available only via CLI and API**, not from the main web UI. Use it for benchmark authoring and scripted flows (e.g. `python main.py run --mode verified --starting "CCO" --products "CC=O"` and submit steps via `POST /api/runs/{id}/mechanism_steps`).

## Key Endpoints

- Runs: `POST /api/runs`, `POST /api/runs/{id}/start`, `POST /api/runs/{id}/stop`, `POST /api/runs/{id}/resume`
- Verified step submission: `POST /api/runs/{id}/mechanism_steps`
- Snapshot/flow/events: `GET /api/runs/{id}`, `GET /api/runs/{id}/flow`, `GET /api/runs/{id}/events`
- Observatory replay projection: `GET /api/runs/{id}/observatory` (accepted path, candidate sets with statuses, validation results with focus/BE payloads, branch points, backtracks, provenance — derived from events only; `mechanism_observatory.v1`)
- Examples/progress: `GET /api/examples`, `GET /api/examples/progress`
- Memory: `GET /api/memory`, `POST /api/memory/query`, `POST /api/memory/items`
- Traces/curation: `GET /api/traces`, `POST /api/traces/{trace_id}/approve`, `POST /api/curation/export`, `GET /api/curation/exports`
- Evals: `POST /api/evals/runset`, `GET /api/evals/leaderboard` (returns overall + per-subagent quality/pass scores)

## Run Provenance Events (Observatory M0)

Every step's engine and model are recorded by the actual engine, not the run's configured fallback model (`mechanistic_agent/core/provenance.py`, PRD `docs/PRD_live_mechanism_observatory_chemillusion.md` §12–§13).

- `step_started` carries `planned_engine` (`llm` / `jev` / `deterministic` / `human`), `planned_model`, `planned_reasoning`.
- `inference_call_started` / `inference_call_completed` / `inference_call_failed` are emitted live per chat-model request (`mechanistic_agent/core/call_recorder.py`): `_mark_step_started` opens a per-thread call context and `llm.get_chat_model` returns a recording proxy while it is open, so latency is measured and a `tools.py` fallback-model retry appears as a second call with `fallback_from_call_id`. Outside a run step `get_chat_model` returns the bare adapter. Jev calls are derived from `output.decision_trace` (`DecisionRecord`); a swallowed provider error (`output.status` in `failed|fallback` with `output.error`) on a step with no live record is a failed call. `_record_step` never emits a call twice.
- Step cost (`_extract_step_cost`) is priced against `output.model_used` when the tool reports it, so a provider fallback is billed to the model that answered.
- `step_output.provenance` summarizes `engine`, `resolved_model` (from `output.model_used` first, so provider fallbacks are visible), `resolved_reasoning`, `primary_call_id`, `call_ids`, `model_fallback`, `fallback_chain`.
- Deterministic and human steps store `model = NULL` in `step_outputs`; `LLM_STEP_KEYS` in `config.py` is a model-selection key set and must not be used to infer provenance.
- Candidates get a `candidate_id` (`c<step>-r<rank>-<hex>`) at proposal time; `mechanism_candidates_proposed` lists them, and `mechanism_candidate_*`, `mechanism_retry_*`, `candidate_rescue_*`, `branch_point_created`, `backtrack`, `failed_path_recorded` carry it.
- `mechanism_step_accepted.atom_identity` (`atom_identity.v1`) carries the mapped loop state after the step (persistent `pid`, `map_number`, `element` per atom, `mapped_species`, preserved/new/lost counters, `identity_source` = `persistent` only under `loop_state_mapping: mapped`, else `derived`); `/observatory` projects it into `atom_lineage` and the UI shows an Atom lineage table.
- `mechanism_step_accepted` carries `acceptance_kind` (`validated` / `soft_advance` / `backtrack_alternative`). Accepted is not the same as validated: `proceed_on_validation_failure` produces `soft_advance` acceptances with `validation_summary.passed == false`.
- `candidate_validation_result` is emitted after the validators for every candidate attempt (validated or rejected) with `candidate_id`, `accepted`, `failed_checks`, a `reaction_focus.v1` mask (`mechanistic_agent/core/reaction_focus.py`: core/context/unchanged atom ids as `a<map>`, changed bonds/charges/hydrogens/lone pairs) and a `bond_electron_view.v1` (`core/bond_electron.py`, convention `ugi_flower_kekule_v1`: off-diagonal = 2 × Kekulé bond order, diagonal = non-bonding electrons with H folded in, `electron_delta_sum`, `conserved`). Both are deterministic projections of the mapped reaction SMIRKS; failures land in `projection_error`, never in the step.
- The UI's **Mechanism search** panel (`renderObservatory` in `ui/app.js`) is fed by `GET /api/runs/{id}/observatory`; each candidate row expands to its focus summary and `BE(t) | ΔBE | BE(t+1)` tables, spine states show structure thumbnails via `POST /api/molecules/render`; `/?run=<id>` re-attaches the page to an existing run for replay.
- `GET /api/runs/{id}` exposes `provenance` (`steps` per step name, `inventory.models_by_engine`), derived only from persisted events so a reload reproduces the live answer. All Observatory payloads carry `event_schema_version = mechanism_observatory_event.v1`.

## Mechanism Runtime (product build)

`mechanistic_agent/api/runtime_app.py::create_runtime_app` re-mounts only the product routes from `create_app` (`RUNTIME_ALLOWED_PATHS`: `/api/runs` create/start/stop/resume/get, `/events`, `/flow`, `/observatory`, `/mechanism_steps`, `/steps/{step_name}/verify`, `/api/molecules/render`) plus two runtime-only routes, `/healthz` (open) and `/v1/mechanism/version` (release manifest). Everything else — evals, leaderboard, examples, traces, curation, memory, harness editing, RAlph, the UI — is not mounted. All routes except `/healthz` require `Authorization: Bearer $MECHANISTIC_RUNTIME_TOKEN`; with the token unset the app returns 503 (fail closed). Build/run with `Dockerfile.runtime` (`uvicorn mechanistic_agent.api.runtime_app:create_runtime_app --factory`); `.dockerignore` keeps `training_data/leaderboard_holdout/`, local data, traces and `.env*` out of the image. Adding a product route means adding it to the allow-list; renaming a research route the allow-list references fails at import.

Embedding (no HTTP): `mechanistic_agent.runtime.EmbeddedMechanismRuntime(base_dir, work_dir, event_sink)` — `create_run(dict)`, blocking `execute(run_id, stop_event=)`, `observatory(run_id)`, `manifest()`. `CreateRunRequest.zero_data_retention` restricts every provider call of the run (chat and Jev) to OpenRouter zero-data-retention endpoints and refuses any other route, fallback models included (`llm.ZeroDataRetentionError`); it lives in the thread-local `core/model_context.py`, so work handed to a thread pool must be wrapped in `carry_zero_data_retention`. ChemIllusion checks that the field exists before it sends a private account's run. `RunStore(db_path, event_sink=callable)` mirrors every event (after commit, `list_events` row shape) so a host product can keep the durable log; `create_app(base, db_path=, event_sink=)` passes both through and exposes `app.state.store/coordinator/run_manager/registry`.

## Mechanism Quality Rubric (`quality_v2`, built on `quality_v1`)

- **Published score is `quality_v2`** (`mechanistic_agent/quality_v2.py`, [docs/scoring_quality_v2.md](docs/scoring_quality_v2.md)): six 0–1 axes (product correct, step connectivity, balanced+progressing, arrows+SMIRKS, electron conservation, matches reference), `score = 1000 × (0.2·product + 0.3·connectivity + 0.5·mean step quality)`, step axes averaged over the steps made, 0-step cases count 0 everywhere and are reported as failed starts. Connectivity ignores ≤1-heavy-atom species and inert solvents, compares by neutral parent, and breaks a link when a path-made species vanishes or a species appears that is neither in the starting pool nor made earlier. `score_snapshot_quality` attaches it as `quality["quality_v2"]`; records carry `scoring: quality_v2`, `summary.axes/polygon_area/failed_starts`, and keep the v1 summary under `quality_v1`. The paired harness-vs-baseline section renders one radar SVG per pair to `results/radar/`.
- The `quality_v1` details below still compute every step check that v2 reuses.

- **One score for every run type.** Harness and harness-free baseline runs, API or bridge, get one 1000-point score from `mechanistic_agent/quality_scoring.py` ([docs/scoring_quality_v1.md](docs/scoring_quality_v1.md)). It is computed from the accepted path alone (states, SMIRKS, arrows), with the same deterministic checks for every run type.
- **Components:**

  | Component | Points |
  |---|---|
  | step validity | 250 |
  | sequence vs FlowER, proton-shuttle agnostic | 200 |
  | electron conservation | 100 |
  | proton sources/sinks | 100 |
  | protonation states vs conditions from the starting materials | 100 |
  | reagents & solvent, including mass/charge closure | 100 |
  | efficiency (no circular states or excess heavy-atom steps) | 100 |
  | intermolecular proton transfer when a shuttle is available | 50 |

- **No speed or product points when the product is supplied.** The product is then a gate: missing a target halves the score and blocks a pass.
- **No-product mode (`--hide-products`; `CreateRunRequest.hide_products` for the API and the embedded runtime, where `products` may then be empty):**
  - The run state gets no products, so no prompt, mapping or completion check sees them, and the run ends when the model declares `final_step`.
  - The main product, in any protonation state, earns 300 points, and the eight components share the other 700.
  - `mechanism_points` (the eight components on 1000, before any product gate or product points) and `product_correct` compare runs across modes.
- **Rescue additions:** a harness step is scored on the state it was validated on: the recorded `current_state` plus the rescue `add_reactants` (`quality_scoring._with_added_reactants`; the added products are already in `resulting_state`). The scored step lists them under `additions`. An introduced species is then judged like one a baseline step writes into its state (reagents and connectivity checks). Baseline steps carry no additions.
- **Where it's stored:** `eval` / `baseline` and the API runsets store `summary.quality` per case. Baselines also store `baseline_steps`, so they can be re-scored. `rescore-quality --eval-run-id <id> [--apply]` scores stored runs.
- **Publishing:** records get `scoring: quality_v2` (v1 summary under `quality_v1`), with the old numbers kept under `legacy`. Records still at `scoring: quality_v1` render under **Legacy scores** until re-published. Records that cannot be re-checked stay `scoring: legacy` and render under **Legacy scores**. The DB case score (`scoring_version` v1–v3) is unchanged and still drives the internal dev leaderboard.
- **Thinking parity:** compare harness and baseline at the same `--thinking-level`. Bridge runs dispatch to `.claude/agents/bridge-model-<level>.md` (`effort` frontmatter), or set `RESPONDER_EFFORT` for the headless responder.

## Published Results and the Public Leaderboard

- Eval runs stay in the local SQLite store until published. `python main.py publish-results --eval-run-id <id> [--open-pr]` (or `eval ... --publish [--open-pr]`) exports one run to `results/runs/<date>_<run_group>.json` (`wiggum.published_eval_run@1`: model, declared bridge origin, harness, tier, 1000-pt rubric from `scoring.graded_to_points`, per-case rows, hardest solved mechanism) plus `results/mechanisms/*.png` (`flower_rendering.render_mechanism_png`), then regenerates `LEADERBOARD.md` and the README `<!-- leaderboard:start/end -->` block from every committed record (`mechanistic_agent/results_publish.py`). `--regenerate-only` rebuilds the boards without the DB.
- `--tier <easy|medium|hard>` labels runs on a custom slice of a tier (an eval set built from tier cases carries no tier).
- Harness and baseline records that share an eval set, product mode (`products_hidden`) and thinking level are paired: `LEADERBOARD.md#harness-vs-baseline` and the README `<!-- harness-vs-baseline:start/end -->` block show them side by side, with each arm's Mechanism score and the Mechanism Δ.
- `--combine` publishes several eval runs of one tier as a single record (a tier resumed after an outage; later runs win per case; the record's `sources` lists which cases came from which run).
- Ground-truth replays are refused; `leaderboard_holdout` runs publish aggregates only (no per-case rows or mechanisms).
- `--open-pr` branches from `origin/main`, commits only `results/`, `LEADERBOARD.md`, `README.md`, pushes, and opens a PR; it never merges.
- Legacy Clawdiators material and the official-holdout Arena table live in `docs/legacy/clawdiators_leaderboard.md` (`update-leaderboard-artifacts`). Curriculum status is generated into `curriculum/STATUS.md` (`curriculum render-readme`), not the README.

## ChemIllusion Runtime Sync

ChemIllusion (`scottmreed/chem-art-generator`, private) runs this runtime in-process from a pinned checkout, set by `ARG WIGGUM_RUNTIME_REF=<sha>` in its `backend/Dockerfile.api`. Its product model and harness are `PRODUCT_MODEL` and `PRODUCT_HARNESS` in `backend/app/services/mechanism_predictor/product_model.py`. Both are constants, not settings, so no Railway variable can override them, and the process below is the only thing that changes them. ChemIllusion sends `PRODUCT_HARNESS` as `harness_name` on every run, records it on the run, and refuses run creation (503) when the pinned checkout has no `harness_versions/<name>/harness.json`.

`.github/workflows/chemillusion-runtime-bump.yml` is the last step of a Wiggum change: it runs once the change lands on `main`. `scripts/chemillusion_runtime_bump.py` then opens or refreshes one PR in ChemIllusion (branch `bot/wiggum-runtime-bump`), but only in these cases:
- **Harness change:** `harness_versions/`, shared prompts or few-shots in `skills/mechanistic/`, the frontier model's own lane under `models/<slug>/`, or harness engine code (`mechanistic_agent/core/` minus storage, eval and evolution tooling, plus `tools.py`, `tool_schemas.py`, `llm.py`, `smiles_utils.py`, `prompt_assets.py`).
- **Frontier improvement:** the frontier model's best published harness score in `results/runs/` on the medium or hard tier beats its score at the pin.
- **New frontier model:** one model now leads both medium and hard. The PR then also rewrites `PRODUCT_MODEL`.
- **Frontier harness change:** the frontier harness differs from `PRODUCT_HARNESS`. The PR then also rewrites `PRODUCT_HARNESS`, and this reason alone opens the PR even when the pin does not move.

Other models' lanes and results, docs, and leaderboard or CLI code never trigger it. The frontier model is the new leader if there is one, otherwise the product model. The frontier harness is `PRIMARY_HARNESS` in `mechanistic_agent/core/types.py` at the ref; that declaration is a maintainer decision and overrides the results. Without it, the frontier harness is the `harness` field of the frontier model's best medium and hard records in `results/runs/` (baseline and holdout records skipped, records without `harness` ignored); when the medium and hard leaders differ, the hard one's harness wins. Either way it is adopted only if `harness_versions/<name>/harness.json` exists at the ref. A `product_model.py` without `PRODUCT_HARNESS` is left alone and the PR body says so. Any `harness_versions/` change, including one to the frontier harness, is a harness change. The PR body and title show the harness. The PR is never auto-merged, because the evidence gate still decides what ships; merging it redeploys through Railway. The workflow needs the repository secret `CHEMILLUSION_REPO_TOKEN` (Contents + Pull requests read/write on chem-art-generator); without it the job only writes the manual bump to its summary. Whitespace in the secret (such as a pasted trailing newline, which breaks the clone URL) is stripped before use. To dry-run locally: `python scripts/chemillusion_runtime_bump.py --chemillusion-dir <checkout>`. Pinned builds drop `.git`, so `/v1/mechanism/version` and the embedded manifest read `git_sha` from `MECHANISTIC_RUNTIME_GIT_SHA`, or from the `RUNTIME_GIT_SHA` file at the checkout root.

## Keyless Bridge Responders

- Blind-subagent bridge runs use `scripts/bridge_responder.py` and the `.claude/skills/bridge-responder/SKILL.md` protocol. After the runs, the mandatory `audit --transcripts <session tasks dir> [--mark]` classifies every subagent tool call as clean, procedural or contaminated. `--mark` writes `responder_integrity` to the run's `config.origin` and the eval run's `metadata`. The leaderboard, the prompt-evidence gate and `results_publish` then skip contaminated runs (`agent_bridge.origin_integrity_contaminated`). Bridge requests carry a top-level `context` (`run_id`/`step_name`) for attribution, never inside `model_input`.

- **No model answer is not a bad proposal.** When no model answers a proposal (provider or responder outage), `tools.propose_intermediates` marks its fallback output `no_model_response`; after two in a row the coordinator ends the run as `run_failed` / `inference_unavailable` instead of spending the reproposal budget, and `main.py eval` warns `no model answer (inference_unavailable): k/total cases` on stderr and returns `inference_unavailable` in its JSON result. Rerun those cases; they say nothing about the model or harness.
- **Headless responder CLI.** `scripts/bridge_headless_responder.py` runs `CLAUDE_BIN`, else the first `claude` on `PATH` (which can be an old install that rejects `--model`). Set `CLAUDE_BIN`, and check with `python scripts/bridge_headless_responder.py --check` (prints the binary and version, exit 78 if unusable). A CLI that cannot run the command exits 78 at once; `bridge-serve` then writes the error response without retrying.

## Leaderboard Holdout Isolation

- The train-derived eval/sample artifacts remain the user-facing development surface:
  - `training_data/eval_set.json`
  - `training_data/eval_tiers.json`
  - `training_data/flower_mechanisms_100.json`
- To create and run **custom eval sets without FlowER data**, see [docs/custom_eval_sets.md](docs/custom_eval_sets.md) (author JSON, import via `POST /api/eval_sets/import_template`, then run with `--eval-set-id` or the runset API).
- The CbyD product-blind benchmark ([docs/cbyd_benchmark.md](docs/cbyd_benchmark.md), `mechanistic_agent/cbyd/`, `scripts/cbyd_benchmark.py`) is an auxiliary external-literature suite, never a leaderboard tier. Its sealed `test_holdout` split is never imported into the DB; the exporter refuses it without `--official-run-reason` and `--actor` and logs each opening.
- The leaderboard holdout suite is generated from `FlowER ... /test.txt` and stored separately under:
  - `training_data/leaderboard_holdout/`
- Holdout eval sets are marked `purpose=leaderboard_holdout` and hidden from UI example/eval menus.
- `POST /api/evals/runset` and `POST /api/evals/baseline-runset` reject holdout eval sets.
- Only official ranking flows use holdout:
  - `POST /api/evals/official-runset`
  - `GET /api/evals/leaderboard/official`
- `scripts/evolve_harness.py` explicitly rejects holdout eval sets to prevent tuning on leaderboard data.
- The reaction novelty index (`scripts/build_reaction_novelty_index.py` → `reaction_novelty_index.npz`, a GitHub Release asset named in `novelty_index/manifest.json`) holds test-split rows only as split labels, 64-bit InChIKey-based keys and 256-bit fingerprints: no structures, no mechanisms, no FlowER ids. Its loader (`mechanistic_agent/novelty_index.py`) answers only `{split, kind}` and similarities. The reference mechanism library (`flower_train_mechanisms.v2.sqlite`, format `train_mechanisms.v2`, from `--with-mechanisms` or `scripts/compact_reference_mechanisms.py` from a v1 `.sqlite[.gz]`) is **train only**: the builder refuses non-train rows, the converter refuses a non-train v1 input, and the loader refuses a library whose `meta.split` is not `train`. Neither is ever written under `training_data/`, and tuning tools never load either. The shared recipe is `mechanistic_agent/reaction_signatures.py` (see `training_data/REGENERATE.md`, "Reaction novelty index").

## Step Cap

- `DEFAULT_MAX_STEPS = 14` (`core/types.py`) is the mechanism step cap for a run that sets none. `CATALYTIC_MAX_STEPS = 22` replaces it when the starting materials hold a transition-metal catalyst (`core/catalysis.is_catalytic_run`). `RunCoordinator._resolve_max_steps` decides: an explicit `max_steps` always wins. `POST /api/runs`, the embedded runtime (`CreateRunRequest.max_steps`, default `None`) and `main.py run` (`--max-steps`, default unset) store `max_steps` only when given. `main.py eval` and the API runsets keep an explicit 14. `RunConfig.max_steps_source` is `explicit`, `catalytic` or `default`. ChemIllusion clamps organic product runs to 14 (`MAX_STEPS_LIMIT`) and runs whose starting materials include a transition-metal catalyst to 22 (`MAX_CATALYTIC_STEPS_LIMIT`, `backend/app/services/mechanism_predictor/catalysis.py`, which calls `is_catalytic_run` from the pinned runtime). It also sends the submission's catalyst role to Wiggum as starting materials and draws `/observatory` `catalytic_cycle` with its shared cycle renderer when `renderable`, labelled as predicted.
- A run that uses every allowed step without completing still fails with `completion_not_reached_within_limits`, but first emits `step_cap_reached` `{cap, steps, run_id, case_id, cap_source, catalysis_step_cap_reached}` (case id = `runtime_trace_label`, else `example_id`), sets `run_failed.step_cap_reached = true`, and prints `WARNING step cap reached: run=<id> case=<case> cap=<n> steps=<n>` to stderr. `main.py eval` prints `Step cap (<n>) reached: <k>/<total> cases — <ids>` at the end and returns `step_cap_reached` in its JSON result.

## Catalysis and the Shared Organometallic Package

Plan and status: [docs/PRD_catalysis_handling.md](docs/PRD_catalysis_handling.md).

- **`organometallic_chem/`** is the shared package, RDKit-only and importing nothing from Wiggum. It holds ChemIllusion's house SMILES conventions and lint (`organometallic_smiles`), the covalent MLX counter (`organometallic_electron_count`: OS, d^n, VE, CN, `STEP_DELTAS`) and the `catalytic_cycle` validator, extracted from chem-art-generator `c46cef522` with their tests (`tests/fast/test_organometallic_*.py`, `test_catalytic_cycle.py`). `__version__` and `HOUSE_CONVENTIONS = "v1"` are its API; a conventions change is a major bump.
- **Notation bridge** (`organometallic_chem/notation.py`): models and FlowER draw M–L bonds covalently; the house convention is dative. `to_house_convention` rewrites over-valent neutral N/P/As/O/S/Se donors on a d-block metal to `D->[M]` and `[M]C#O` to `[O+]#[C-]->[M]`, keeping atom maps. Ambiguous forms are reported in `ambiguous` and never guessed: η2-alkene drawn as a metallacyclopropane, carbene carbon, bridging donor, more than one metal. `to_covalent` is the inverse. On 10,000 FlowER train TM species: 99.6% round trip, 99.4% clean, all clean ones count.
- **Radicals:** a donor atom bonded to a d-block metal is never counted as a radical (`core/radical_validation._is_metal_bound`). Covalent Pd–PR3 had sent 22% of correct Pd steps to strict radical validation. The strict electron inventory (`validate_radical_moves`) counts metals (s-block, d-block, lanthanides) and the heavier main-group elements (Al, Ga, Ge, As, Se, In, Sn, Sb, Te, Pb, Bi): a metal's nonbonding electrons are its outer electrons minus charge and bonds, and any of them may leave singly or as a pair, because RDKit gives `[Zn]` or `[Ti]` no radical count. A dissolving-metal or tin-radical step with complete arrows now validates; one with a missing fishhook fails with the real reason instead of `supports main-group organic atoms only`.
- **`metal_center` check** (`skills/mechanistic/metal_center_validation/`): runs only when a step changes a d-block species, so organic validation is unchanged. `RunConfig.metal_center_policy` is `off` | `soft` (default) | `strict`, or set by harness `run_config_defaults`. `soft` fails only impossible metal states (OS out of range, more than 18 e for groups 8–10). `strict` also fails a proposal's optional `metal_step_kind` whose (ΔOS, ΔVE) disagrees with `STEP_DELTAS`. The field is requested only when the current state holds a d-block metal: `tools.propose_intermediates` then uses `build_mechanism_step_proposal_tool(include_metal_step_kind=True)` and appends one METAL STEPS line (full and threaded turns). Organic states get `MECHANISM_STEP_PROPOSAL_TOOL` unchanged, identical to the pre-catalysis schema. Results go to the `metal_center_check` event, `candidate_validation_result.metal_center` and `/observatory` `accepted_path[].metal_center`.
- **Catalyst tracking** (`core/catalysis.py`):
  - `identify_catalysts(starting, declared)` gives a role without asking when it is clear. `declared` means written over the arrow: `CreateRunRequest.catalysts` / `main.py run --catalysts`, merged into `starting_materials` and kept in `input_payload.catalysts`. Declared species include metal-free organocatalysts. `metal_class` covers Pd/Pt/Ni/Rh/Ru/Ir/Au/Os/Mo/W/Re. Every other d-block species is `unknown`.
  - Only `unknown` metals are asked about: `unclear_metal_species` makes the `threaded_unified` pre-analysis add an optional top-level `metal_roles` answer to its tool and one prompt line. Without unclear metals, the tool and prompt are unchanged. `Coordinator._apply_metal_roles` adopts `catalyst`/`precatalyst` answers into `run_input.catalysts` and the run config's `resolved_catalysts` (so a resume keeps them), raises an unset cap to 22, and emits `metal_roles_resolved`. Legacy harnesses never ask, so their unclear metals stay `unknown`.
  - `mechanism_audit.catalyst_regeneration` (`catalyst_regeneration.v1`, given the declared catalysts) counts a catalyst as regenerated via `starting_species`, `active_form` (seen earlier on the path) or `same_oxidation_state`. A declared organocatalyst must reappear itself. An unregenerated `catalyst` adds an `unregenerated_catalyst` finding and grades the audit `approximate`.
  - Completion (`assess_target_product_state`) tolerates catalyst forms, released PR3/CO, B/Sn/Zn/Si coupling by-products and single-atom halide/alkali ions, and drops them from the productive targets. This applies only when the pool holds a d-block species.
- **Cycle projection:** `/observatory` `catalytic_cycle` (`catalytic_cycle_projection.v1`) is the accepted path in the house `catalytic_cycle` spec shape: `preamble`, `cycle`, `closed`, `validation_errors`, `renderable`, and `provenance.source = "predicted"`. `renderable` means closed and accepted by `validate_catalytic_cycle`.
- **Scoring:** quality_v1 `_targets_reached` drops catalyst forms from the targets, so a Pd complex is never the "main product". `skeleton_alignment` cuts dative M–L bonds before keying, so ligand association and dissociation are agnostic like proton shuttles. `quality["metal_center"]` (metal steps, consistent share, catalyst regenerated) is a diagnostic and never part of points.
- **Data:** `scripts/build_catalysis_dataset.py` (train only) writes `training_data/catalysis_development/`. It holds 34 transition-metal cases stratified by coupling family. The organocatalysis slice (a regenerated, identically mapped metal-free species whose heavy-atom bonds change) is empty: FlowER has no covalent organocatalysis. FlowER groups that do not chain (`state_discontinuity`) are skipped and counted.
- **Catalysis holdout (reserve):** `scripts/build_catalysis_holdout.py` reads FlowER `test.txt` only (through the test lookup cache) and writes `holdout_dir()/catalysis/eval_set_catalysis_holdout.json` plus a report: metal-active mechanisms of at most 22 steps, at most `--per-family-band` (default 5) per coupling family × step band (3–4, 5–8, 9–22): 30 cases from the current test split, all Pd or Ru, because copper, Negishi and other-metal mechanisms there fail conversion. Cases have `flower_test_` ids, `purpose = leaderboard_holdout` and the tag `leaderboard_holdout`. It is **not** a leaderboard tier: no tier file, eval-set map, DB eval set or board references it. The script prints counts only, never structures.

## Chemistry Backend Soft Passes

- `eval-runset-official` now defaults to `--max-runtime 600` seconds per case.
- When the `rdkit-agent` backend reports `rdkit_cli_error_code=atom_balance_invalid_species` but the Python atom-balance validator still passes, treat that condition as a **known soft pass**.
- Known soft passes must emit warning-level telemetry/events and may recommend a retry or re-proposal, but they must **not** fail the step by themselves.
- The Python validator remains authoritative for atom-balance pass/fail; `rdkit_cli` invalid-species reports are advisory unless the Python validator also fails.

## Deferred Balance and the Mechanism Audit

- `RunConfig.balance_mode`: `strict` (dataclass default) rejects any step that fails atom balance; `proton_deferred` (the `jev_reaction_type` harness default since 2026-10-05) defers only a residual of whole protons (H and charge together) and rejects every other imbalance as `strict` does; `deferred` (set by `run_config_defaults` in the `default` harness) accepts a step whose **only** failed check is atom balance — bond/electron and state progress must pass — as a flagged step. Fully validated candidates always win; a flagged step is taken only when none validate. `mechanism_step_accepted` then carries `acceptance_kind = soft_advance` and `balance_flag` (`{reason: balance_pending, failed_checks, error}`), plus `reaction_smirks`, `electron_pushes`, `rescue_additions` on every acceptance.
- After the loop, `_run_overall_balance_reconciliation` builds the **chosen path** from `mechanism_step_accepted` events (`mechanism_audit.chosen_path_from_events`: a re-acceptance at step k drops steps > k, so untaken branch alternatives never count) and keeps species counts (a catalyst added mid-path that equals a starting material is a second equivalent). It emits `mechanism_audit` (`core/mechanism_audit.py`, `mechanism_audit.v1`, pure RDKit): net equation after cancelling catalysts/spectators, conjugate acid/base pairs by neutral parent, per-flag resolution (`resolved_catalyst` / `resolved_conjugate_pair` / `resolved_by_path` / `unresolved`), efficiency findings (`undo_step`, `repeated_state`, `mergeable_proton_transfers`, `unused_addition`), and a grade. The LLM missing-reagent rescue runs only when the chosen path is still unbalanced. `overall_balance.grade` is `reconciled` when balance depends on catalysts / additions / resolved flags; an unresolved flag leaves it `approximate`, so the case cannot pass. `/observatory` exposes `mechanism_audit` and each accepted step's `balance_flag`.
- Proton bookkeeping: a net residual of exactly n protons (H and charge together) with a proton donor/acceptor in the pool is an acid/base catalyst whose conjugate was not carried in the state (e.g. acid catalysis drawn without the acid, ending in product + H3O+). The audit sets `proton_reconciled`, adds an `unaccounted_proton` finding and grades `reconciled`; the coordinator skips the LLM rescue. A heavy-atom residual is never reconciled this way. Likewise a flagged step that stopped carrying a small species (at most one heavy atom: water, hydroxide, halide — e.g. a leaving water never added to the state) is resolved as `dropped_species` (`resolved_dropped_species`); a dropped organic fragment stays `unresolved`. The coordinator skips the LLM rescue for a resolved `dropped_species` too.
- Excess reagent equivalents: a reagent used in excess (TFA as the solvent of a Boc deprotection) is often drawn as a second molecule that the pool holds only one of. When atom balance is a step's **only** failed check and the residual is exactly n whole equivalents of one pool species (`mechanism_audit.excess_reagent_equivalents`), `validate_mechanism_step_output(reagent_pool=...)` passes the check and records `excess_reagent_reconciled` (`species`, signed `count`, `source`, `proton_residual`) in its details. The step is accepted as `validated` in every balance mode, with `excess_reagent_reconciled` on `mechanism_step_accepted` and no `balance_flag`. The pool (`coordinator._balance_reagent_pool`) is the starting materials plus the `assess_initial_conditions` acid/base candidates. Guards: the species, or a conjugate of it, must be carried intact on the excess side; hydrogen and charge beyond the equivalents must be zero or exactly n protons; a step that drops equivalents must leave at least one behind. Any other heavy-atom residual still fails or flags. The audit mirrors this at the net level (surplus only — a listed reagent that vanishes is a deficit): `excess_reagent_reconciled`, an `excess_reagent` finding, grade `reconciled`, and the coordinator skips the LLM rescue. Per-step records are listed in `excess_reagent_steps`. A validated step that **dropped** a spare equivalent (negative `count`) leaves the net equation short those copies. When the species is small (at most one heavy atom: a K+/Na+ counter-ion, a halide, HCl, water) and the net residual is exactly those copies, plus at most n protons, the audit resolves it as `dropped_species` with the dropping `steps` and grades `reconciled`. The step's recorded `excess_reagent_reconciled` is used, or it is recomputed from bare states, as quality_v1 does. Example: K2CO3 deprotonation drawn with one of the two K+. A dropped spare of a larger reagent (a second TFA) stays a deficit, and so does a species whose last copy vanishes. A validated step that **drew in** a spare equivalent (positive `count`) which a later step then consumed (a second Grignard that deprotonates N–H before the first adds; methanol as solvent and reagent) leaves atoms the starting side never listed, and the net-level rule cannot see them because the equivalent is no longer intact. The audit credits those copies to the starting side when they close the net equation exactly, or leave only n protons: `excess_equivalents_consumed` (`species`, `count`, `steps`), an `excess_reagent` finding with `consumed: true`, grade `reconciled`, no LLM rescue. On the stored CbyD dev100 harness runs this resolves 9 of the 14 finished paths that graded `approximate`, including all 7 with the correct product.
- Additions ledger: rescue `add_products` are counted once (`mechanism_audit.unapplied_products`: only when the step's resulting state does not already hold them). The audit's `ledger` lists every rescue addition with `side`, `source` (`classify_addition`: `pool` = a starting material, conditions reagent or conjugate of one; `ubiquitous` = water, hydronium, hydroxide, `[H+]`, or the alcohol of an alkoxy group in the state; `invented` = anything else) and `closed` (`consumed`, `returned`, `unused`, `released`). An invented reagent the path consumes adds an `invented_reagent` finding. The ledger reports only: grade rules are unchanged.
- Incomplete paths: `audit_mechanism(path_complete=False)` sets `path_complete: false`, `targets_reached: false`, a `path_incomplete` finding and a grade of at most `approximate`. The coordinator passes it for a run that already failed (no reconciliation model call is then made) and emits the same audit for a paused unverified run (`_audit_stopped_path`). Readers take the last `mechanism_audit` event.
- Completion (`smiles_utils.assess_target_product_state`): leftover proton carriers (H2O, H3O+, OH-, H+) and conjugate acid/base forms of targets, starting materials or allowed species are reported in `tolerated_species` and do not block `contains_target_product`; any other extra species still does. A small target (at most one heavy atom) present only as its conjugate (H3O+ for a water target) counts as reached and is reported in `targets_as_conjugate`; larger products must match exactly (a protonated product still needs its deprotonation step).

## Atom-Map Validation

- `MappingAgent` validates LLM `mapped_atoms` pairs deterministically after every `atom_mapping` / `step_atom_mapping` call (`validate_atom_mapping_via_rdkit` in `mechanistic_agent/tools.py`).
- Pairs are rendered to a mapped SMIRKS with `render_global_mapping` (`core/global_mapping_context.py`); a pair that names a missing atom, mismatched element, or reuses an atom fails `atom_map_pairs_resolved`.
- The rendered SMIRKS is then checked with `rdkit-agent atom-map check --json '{"smirks": ...}'` (`atom_map_check`: `valid` and `balanced` must both be true).
- Any failed check clamps the mapping `confidence` to 0.3 before it reaches prompts and scoring. A CLI that runs but rejects the invocation (exit 2/3, non-JSON, unexpected shape) is a **failed** check with an `error_code`; only a CLI that cannot execute at all (missing, timeout) skips validation, and the step output records `atom_map_validation.skipped = true`.

## Threaded Unified Harness (`threaded_unified`)

Design: `docs/superpowers/specs/2026-10-16-threaded-unified-harness-design.md`. The primary harness since 2026-10-16 (`PRIMARY_HARNESS` in `core/types.py`): new CLI `run`/`eval`, API and runtime runs that name no harness use it, and ChemIllusion runs it as `PRODUCT_HARNESS`. Stored runs without `harness_name` ran on `default` and still resolve there; overnight Ralph and the official holdout runset still default to `default`. Evidence: hard10, products hidden, Opus 5.5 low, headless responder — quality_v2 938.5 vs 938.0 for `jev_reaction_type` and 899.7 for the one-shot baseline, at 8.1 LLM calls per case vs 18.6 (eval runs `051534e7…` + `a5076735…`; `scripts/compare_harness_runs.py`).

- **One pre-analysis call.** The `unified_preanalysis` module (`mechanistic_agent/unified_preanalysis.py`, skill `skills/mechanistic/unified_preanalysis/`) makes one forced call to `unified_preanalysis_result`. Its sections are `conditions`, `missing_reagents`, `atom_mapping` and `reaction_type`; with hidden products only `conditions` and `reaction_type` are asked for. Each section holds the arguments of the old tool. It replaces `initial_conditions`, `missing_reagents`, `atom_mapping` and the Jev reaction-type decision.
- **Replay through the old tools.** Inside `llm.preset_tool_answers`, `get_chat_model` returns single-use stored answers, so the old tools parse and validate each section unchanged. The old step names are recorded with `source = deterministic` and `derived_from = unified_preanalysis`; the model, usage and cost sit on the `unified_preanalysis` step.
- **Checks.** `core/preanalysis_checks.py` checks each section: conditions parse with pH 0–14; reagents leave no deficit (a hard failure pauses the run as `missing_reagents` does); the atom-map check passes; the reaction-type label is an exact taxonomy label or `no_match` (an invented label fails). Failed sections get one repair turn. The `unified_preanalysis_checks` event carries the first and final results.
- **Threaded proposals.** With `loop_module.conversation_mode = "threaded"`, recorded single-call proposals (`sas`, `centralized_mas`) continue one chat (`core/conversation_thread.py`, `conversation_thread.v1`, persisted in the resume state). When all pre-analysis checks pass, the pre-analysis exchange is the root; otherwise the root is empty (`thread_root_reset`). The first turn carries the full proposal prompt; later turns send the step index, the state, changed guidance and the reproposal notices.
- **Rewind.** A reproposal forks the thread back to the last accepted step (`thread_forked`, reason `reproposal`). The rejected exchange is dropped and kept only as an avoid note ("Already rejected for this step…", at most 6 notes of 300 characters). A backtrack forks to the branch step (reason `backtrack`) and the next turn opens with a backtrack note. An answer that fails parsing still enters the thread so that it can be forked away.
- **Compaction.** Past `thread.max_prompt_chars` (120000), the thread keeps the root, a summary of the accepted path and the last `keep_last_steps` (2) steps (`thread_compacted`). A proposal that returns no response is rerun stateless (`thread_fallback`).
- **Off in this harness:** `step_atom_mapping` and the example reaction-type bypass. Candidate rescue stays a separate stateless call. Parallel topologies stay stateless.

## Skill and Prompt Architecture

All mechanistic prediction assets live under `skills/mechanistic/`, split from project-level skills in `skills/project/`.

### Mechanistic Skills (`skills/mechanistic/`)

Each subdirectory is a self-contained skill with a unified `SKILL.md`:

| Directory | Kind | Files |
|-----------|------|-------|
| `base_system/` | `shared_base` | `SKILL.md` (shared base system prompt) |
| `assess_initial_conditions/` | `llm` | `SKILL.md`, `few_shot.jsonl` |
| `predict_missing_reagents/` | `llm` | `SKILL.md`, `few_shot.jsonl` |
| `attempt_atom_mapping/` | `llm` | `SKILL.md`, `few_shot.jsonl` |
| `select_reaction_type/` | `llm` | `SKILL.md`, `few_shot.jsonl` |
| `propose_mechanism_step/` | `llm` | `SKILL.md`, `few_shot.jsonl` |
| `evaluate_run_judge/` | `llm` | `SKILL.md`, `few_shot.jsonl` |
| `baseline_mechanism/` | `llm` | `SKILL.md` |
| `bond_electron_validation/` | `deterministic` | `SKILL.md`, `validator.py` |
| `atom_balance_validation/` | `deterministic` | `SKILL.md`, `validator.py` |
| `state_progress_validation/` | `deterministic` | `SKILL.md`, `validator.py` |

**SKILL.md format**: Each file has YAML frontmatter (`skill_type`, `call_name`, `kind`, `phase`, `steps`, `version`), a human-readable description with I/O schema, and for LLM skills a prompt section delimited by `<!-- PROMPT_START -->` / `<!-- PROMPT_END -->` markers. The file is self-contained — a developer can read one file to understand and use the skill standalone.

**Deterministic validator skills** (`bond_electron_validation`, `atom_balance_validation`, `state_progress_validation`): The ground truth implementation is `validator.py` in each skill directory. `mechanistic_agent/core/validators.py` is a thin dispatcher that imports from these. Harness-specific validator overrides live in `harness_versions/<harness>/patches/<skill_name>.py`.

### Project Skills (`skills/project/`)

Skills used outside mechanism prediction: `base_runtime/`, `prepare_inputs/`, `scoring/`. These are human-facing documentation artifacts, not invoked during prediction.

### Prompt/Trace Evidence Gate

- Prompt text is embedded in `skills/mechanistic/<call_name>/SKILL.md` between the `<!-- PROMPT_START -->` / `<!-- PROMPT_END -->` markers.
- Few-shot examples live in `skills/mechanistic/<call_name>/few_shot.jsonl` (same directory as the skill).
- Run traces are written under `traces/runs/`.
- PR evidence traces are written under `traces/evidence/<call_name>/<prompt_bundle_sha>/`.
- Any PR changing `skills/mechanistic/<call_name>/(SKILL.md|few_shot.jsonl)` must include approved, linked evidence per changed call.
- Local validation: `PYTHONPATH=. python scripts/validate_prompt_trace_evidence.py --call <call_name>`.

## Subagent Architecture

Every LLM-calling step in the harness is a **subagent** — a named, independently scoreable unit defined in `mechanistic_agent/core/subagents.py`. A subagent either wraps a deterministic algorithm or an LLM call with a fixed OpenAI-format tool schema.

The nine canonical subagents are:

| Subagent class | Step name(s) | Kind |
|----------------|-------------|------|
| `BalanceAgent` | `balance_analysis` | deterministic |
| `ConditionsAgent` | `ph_recommendation`, `initial_conditions` | deterministic + llm |
| `FunctionalGroupsAgent` | `functional_groups` | deterministic |
| `MissingReagentsAgent` | `missing_reagents` | llm |
| `MappingAgent` | `atom_mapping`, `step_atom_mapping` | llm |
| `ReactionTypeAgent` | `reaction_type_mapping` | llm |
| `IntermediateAgent` | `mechanism_step_proposal` | llm |
| `MechanismAgent` | `mechanism_synthesis` | deterministic |
| `ReflectionAgent` | `reflection` | deterministic |

Post-step validators (`bond_electron_validation`, `atom_balance_validation`, `state_progress_validation`) run after every mechanism loop iteration and are scored alongside the canonical subagents in the eval leaderboard per-subagent breakdown.

## Forced Tool Calling Convention

LLM-backed subagents use **forced tool calling** to get structured responses. Key conventions:

- **Tool schemas** live in `mechanistic_agent/tool_schemas.py` — one OpenAI-format schema per LLM-backed subagent. Current schemas: `ASSESS_CONDITIONS_TOOL`, `MISSING_REAGENTS_TOOL`, `ATOM_MAPPING_TOOL`, `INTERMEDIATES_TOOL`, `MECHANISM_STEP_PROPOSAL_TOOL`, `REACTION_TYPE_SELECTION_TOOL`, `PREDICT_FULL_MECHANISM_TOOL`, and `HARNESS_MUTATION_TOOL` (used by the opt-in LLM harness-mutation proposer of overnight Ralph, `mechanistic_agent/core/llm_mutator.py`, not by a runtime subagent).
- **Routing**: Use `adapter_supports_forced_tools(model_name)` from `llm.py` to check if the adapter supports forced tools at runtime. Only OLMo falls back to text-based JSON parsing.
- **`text` field**: Every tool schema includes a `text` property (not required) so verbose models can provide reasoning without disrupting structured output. Extract and log it separately from the structured fields.
- **Gemini**: Uses `_GeminiChatAdapter` which converts OpenAI-format schemas via `_openai_tools_to_gemini()` and calls `generate_content()` with `ToolConfig(function_calling_config=FunctionCallingConfig(mode=FunctionCallingConfigMode.ANY, ...))` from the `google-genai` SDK.
- **Models that reject forced `tool_choice`** (Claude Opus 5.5+; catalog `forced_tool_choice: false`): `llm.steer_forced_tool_choice` turns a named-tool/`required` choice into `auto` and appends "Answer only by calling the `<tool>` tool …" to the last user message, in both the OpenRouter and direct-Anthropic adapters; the returned tool-call name is validated downstream as before. Their catalog `reasoning.levels` must not contain a `thinking.type: disabled` level (thinking cannot be turned off; `effort` is the only control, default `medium`). Check with `model_registry.model_supports_forced_tool_choice`. `llm.invoke_with_tool_push` wraps both adapters: if the reply has no call to the named tool it retries once with a much harder instruction; if that also fails it raises `ForcedToolCallUnavailableError` (`error_code = tool_call_missing`, human-readable `str(exc)`), which `tools.py` records as the step's `error` and the call recorder logs as `inference_call_failed` — grep `tool_call_missing` in run events to find prompts that need adjusting for such models.
- **Fallback**: Always maintain a text-based fallback path. OLMo prompts already include the expected JSON schema to encourage structured output.
- **New LLM-backed subagents** should follow this pattern: define a schema in `tool_schemas.py`, check `adapter_supports_forced_tools()`, and implement both tool-call and text-fallback paths.

### Deterministic subagents (no LLM call)

- `predict_mechanistic_step` — purely deterministic validation, no LLM call
- `validate_mechanism_step_output` — deterministic RDKit validation, no LLM call
- `analyse_balance`, `fingerprint_functional_groups`, `recommend_ph` — deterministic
- OLMo (`allenai/olmo-3.1-32b-instruct`) — `supports_tools: false` in registry, falls back to prompted text responses

### Mechanism Loop Flow

Within the mechanism loop, only **IntermediateAgent** (`mechanism_step_proposal` subagent) makes an LLM call. The subsequent subagents — **MechanismAgent** (`predict_mechanistic_step`), the three validation subagents (bond/electron, atom balance, state progress), and **ReflectionAgent** (`reflection`) — are all deterministic.

**Topology-aware proposals**: The coordinator dispatches proposal calls based on `coordination_topology` in `CreateRunRequest` (default: `centralized_mas`). The topology profile determines how many agent calls are made, how many candidates each returns, and how results are aggregated:

| Topology | Calls | Candidates | Aggregation |
|---|---|---|---|
| `sas` | 1 | 1 | top-1 only |
| `centralized_mas` | 1 | up to 3 | orchestrator selects |
| `independent_mas` | 3 parallel | 2 each | interleaved by rank |
| `decentralized_mas` | 3 × 2 rounds | 2 each | consensus merge |

In `decentralized_mas` mode, each agent receives summaries of the other agents' prior-round candidates (injected as `peer_proposals` in the prompt) before proposing in round 2+. Results are merged by consensus: candidates supported by 2+ agents rank above single-agent candidates.

All candidates from any topology are validated independently (up to 3 retries each) by the same post-step validators. The topology only affects Step A (proposal); Steps B–G (validation, branching, application, post-step, completion) are topology-invariant.

**Input mapping boundary**: User-entered reactions do not need to be pre-mapped. Before each LLM-backed tool call, atom-map labels are stripped and the SMILES are canonicalized. Deterministic mechanism validation still keeps mapped `reaction_smirks` and `electron_pushes` intact where explicit move notation is required.

**Branch points**: When multiple candidates pass validation, the top-ranked candidate is used and the alternatives are stored as branch points. This enables backtracking if later steps fail.

**Deterministic tie-breaks over validated candidates** (unverified runs; at most one per step). Both only reorder the rank-sorted list of fully validated candidates. They never reject, filter, add or change a candidate, never touch a validator, retry, reproposal or pause, never change `acceptance_kind`, and keep every displaced candidate as the branch alternative.
1. **Proton-transfer preference** (`Coordinator._apply_proton_transfer_preference`, `core/proton_transfer.py`): an intermolecular proton transfer through an available shuttle beats a top-ranked intramolecular shift with the same heavy-atom outcome (`proton_transfer_preference_applied`).
2. **Arrow-count preference** (`Coordinator._apply_arrow_count_preference`, `core/arrow_count.py`, ported from ChemIllusion): runs only when (1) did not fire. Among candidates with the same outcome **up to resonance** as the top one (multiset of `resonance_key`s over species with ≥2 heavy atoms, `resonance_multiset_heavy_ge2.v1`), the one whose mapped `reaction_smirks` needs the fewest two-electron arrows goes first. The arrow count is `ceil(BE_L1 / 4)` in the `ugi_flower_kekule_v1` convention of `core/bond_electron.py`, computed sparsely from the parsed atoms and bonds (diagonal cells plus each bonded pair once, plus 2 per hydrogen gained or lost by a mapped heavy atom, since the convention folds unmapped H into the diagonal; a proton transfer is 2 arrows), never `len(electron_pushes)`. Ties go to fewer charged atoms, then rank. Only a fully mapped, whole-species step that describes the candidate's own step is measured (`candidate_arrow_count`). Both sides must carry the same maps with every heavy atom mapped. The SMIRKS products (≥2 heavy atoms) must be in `resulting_state` up to resonance. The SMIRKS reactants must be in the current state up to resonance, so pushing from another contributor is allowed. Any other candidate (no SMIRKS, unparseable, under-mapped, core-only) takes no part and keeps its rank. On the stored runs most SMIRKS are core-only, so the preference rarely has a measurement. It is a no-op with one candidate, in verified mode, when any candidate is a soft advance, and on any internal exception. It emits `arrow_count_preference_applied` (`chosen_*`/`displaced_*` candidate id, rank, arrows and charged atoms, `outcome_key`, `reason` = `fewer_arrows_same_outcome` or `fewer_charged_atoms_same_arrows`). Example: alkylating an enolate takes 3 arrows from the O⁻ form and 2 from the carbanion form.
- `mechanistic_agent/resonance.py` (`resonance_key`, `same_up_to_resonance`, `match_species`; `connectivity_h_per_atom_net_charge_radicals.v1`) names a species independently of the drawn contributor: heavy-atom connectivity, H per atom, net charge and radicals. Tautomers and isomers get different keys. It is stricter than `skeleton_alignment`'s proton-transfer-agnostic key, which stays as it is.

**Retry flow**: If validation of a single candidate fails and retries remain, the retry gate routes back to Validate Mechanism Step with retry_feedback injected. Each candidate gets its own retry budget, `RunConfig.retry_same_candidate_max`, resolved in this order (highest first): an explicit run value (stored run config key, `--retry-same-candidate-max` on `main.py run`/`eval`, `retry_same_candidate_max` in `POST /api/runs`); `run_config_defaults.retry_same_candidate_max` in harness.json; `loop_module.max_retries_per_candidate` in harness.json (3 in `default`/`threaded_unified`); the dataclass default 1. The API and the API runsets leave the field unset so the harness decides; `harness_run_config_defaults_applied.sources` names where the value came from. The step tool, the validators and the (cached) rescue are deterministic, so a retry that reproduces the previous attempt's output and validation signature stops that candidate (`mechanism_retry_stopped_deterministic`, reason `deterministic_repeat`) without forcing a reproposal; the loop moves on to the next candidate and then to the soft-advance → reproposal → pause sequence below.

**Atom balance policy** (`skills/mechanistic/atom_balance_validation/validator.py`, `BALANCE_POLICY`): every element including all hydrogens (explicit and implicit) on both sides, plus net formal charge, within the one `atom_balance` check. A bare `[H+]` that ends up bonded balances; a proton, hydride or H2 that appears or vanishes fails, and so does a step that changes the net charge. Because the charge is part of `atom_balance`, a proton residual (H and charge together) is still deferred by `balance_mode = proton_deferred`, and any atom-balance-only failure by `deferred`. The candidate rescue (status and prompt diagnostics) and the spectator carry use the same policy; the rdkit-agent check counts heavy atoms only and its verdict is replaced by the Python one (kept as `backend_atom_balance_passed`).

**Species identity** (`mechanistic_agent/species_identity.py`): species are compared as fragment multisets of canonical, map-free SMILES. A salt is its ions, copies are counted, and the CXSMILES radical tag (`|^1:n|`) is not part of the key. `predict_mechanistic_step` uses it to decide whether the predicted intermediate is already in the resulting state, so a radical written with its tag is not appended a second time.

**Spectator carry** (`core/spectators.py`, unverified runs, `RunConfig.spectator_carry_enabled`, default on): after the step tool runs and before validation, current-state species that the candidate's `reaction_smirks` does not touch and that the model dropped from `resulting_state` are appended back — only when every SMIRKS reactant is in the current state, every SMIRKS product is in the stated result, and the repair alone balances the step under the atom-balance policy above. It works on fragments: a whole current-state string is carried when all its fragments are missing, otherwise the missing fragments one by one, which covers a dropped counter-ion and a second copy that the step tool collapsed. It runs again on a rescued step (`after_rescue: true`), because only then are all SMIRKS reactants in the current state. Emits `spectators_carried`; the step output keeps `spectators_carried` and `resulting_state_as_proposed`.

**Stereo carry** (`core/stereo_carry.py`, unverified runs, `RunConfig.stereo_carry_enabled`, off in the dataclass, **on in `threaded_unified`** since 2026-12-08): restores `@`/`@@` and `/`/`\` descriptors the model dropped from atoms the step does not touch (the atom and all its neighbours have a counterpart in a current-state molecule with the same element, charge, hydrogens and bonds; the atom map is a full match or a completed MCS). A centre the step makes or reacts at is never assigned. Emits `stereo_carried` and re-checks `contains_target_product`. A defined element that ends up undefined is reported as `stereo_dropped` whether or not the repair is on. It never rejects a step.

**Notation checks** (`Coordinator._notation_checks`, unverified runs, `RunConfig.notation_gate_enabled`, default on): two checks on how a step is written, run after the validators. `stereo_retained` fails a result drawn with no stereo descriptor at all when the previous state defined two or more, the centres are still there and the stereo carry could not restore them (`output.stereo_flattened`). `smirks_reactants` fails a SMIRKS that reacts a whole species the reaction does not have: `mechanistic_agent/smirks_state.classify_reactants` places each reactant as `state` (held, where a species drawn without stereo matches the state's stereoisomer and a covalent alkali-metal bond is the ion pair), `resonance`, `conjugate`, `pool` (a `_balance_reagent_pool` reagent or its conjugate), `small` (at most one heavy atom), `fragment` (a reacting core or a metal centre) or `absent`, and only `absent` fails. Both are enforced on the **first proposal round of a step only**: the candidate is rejected, the reproposal's VALIDATION FEEDBACK carries the instruction, and later rounds accept the step, so the cost is at most one reproposal per step. Every finding is a `notation_check` event (`check`, `enforced`, `details`); the step output keeps `smirks_reactants`. On the stored CbyD dev100 harness steps the gates would fire on 3 of 343 (stereo) and 0 of 343 (reactants).

**SMIRKS repairs** (`core/smirks_repair.py`, in `tools.propose_intermediates` before the SMIRKS is read): `repair_explicit_hydrogen_counts` lowers the bracket hydrogen count of an over-valent atom that also carries an explicit mapped hydrogen (`[CH:10]([H:18])(…)` with four other bonds, `[NH2-:13][H:14]`), the slip behind 5 of the 8 proposals rejected before validation in the 14 CbyD reruns; the candidate keeps `smirks_hydrogen_repair` and `reaction_smirks_as_proposed`. `explicit_proton_transfer` rewrites a pure proton transfer drawn with the hydrogen folded into both brackets (every heavy atom mapped, no heavy-atom bond change, one donor losing H and charge, one acceptor gaining them, no radical change, no `mech` block) with the hydrogen as a new mapped atom and the two arrows `lp:<acceptor>><H>` and `sigma:<H>-<donor>><donor>`; the candidate keeps `proton_transfer_rewrite` and `electron_pushes_as_proposed`. The strict radical inventory refuses the folded form (`map transferred H explicitly`), which had left five correct steps of one Birch reduction rated invalid. Hydrogen-atom, hydride and pi-bond protonation steps are left alone. A candidate refused for its `mech` block or pushes now records the refused SMIRKS in `validation_error`.

**Pre-validation filters** (`tools.py`): a species holding a d-block atom is never a `degenerate` intermediate (a metal hydride is one heavy atom). An ion-pair intermediate (a dotted string with a charged fragment) is reduced to the fragment the step makes, kept in `intermediate_ion_pair`; several neutral molecules are still `intermediate_disconnected_species`. `_parse_candidate_pushes` keeps atom-sourced one-electron moves (`et:`, `rad:`).

**Rescue re-validation**: rescue additions are applied to the step before it is re-validated. When the re-validated step still fails, `candidate_rescue_revalidation_failed` records the additions and the post-rescue deficit/surplus, `mechanism_retry_failed.rescue_validation` repeats it, and `rescue_outcome` is `applied_still_failing`. The rescue's `status` is computed from the additions it kept (after its caps and filters) applied exactly as the coordinator applies them (`balance.merge_unique_species`), with the model's own claim in `model_status`.

**Reproposal before pausing** (unverified runs, `RunConfig.reproposal_on_retry_exhausted`, default on): when every candidate of a proposal has failed (after its retries and rescue) and no soft advance applies, the coordinator requests a fresh proposal for the same step (`mechanism_reproposal_requested`, reason `retry_exhausted`, or `repeat_failure_signature` with `avoid_signatures` when a candidate repeated a non-consecutive failure signature) instead of pausing. Soft advances (`balance_mode` deferral, `proceed_on_validation_failure`) are tried first, for both reasons. In the threaded harness the thread forks back to the last accepted step as for any reproposal. The next turn carries `rejection_notes` — one line per rejected candidate with its failed checks, the element deficit/surplus, dropped spectators, unexpected species and any rescue residual — rendered as a VALIDATION FEEDBACK section (full and delta turns). Reproposals share the per-step budget `max_reproposals_per_step` (default 4) with the other reproposal reasons; once it is spent, `mechanism_reproposal_limit_reached` (with the reason and `next: pause`) is emitted and the run pauses (`last_chance_backtrack` or `mechanism_retry_exhausted`) for both reasons; the repeat-signature path no longer ends the run as `run_failed` / `proposal_repeat_failure_loop`. Verified mode never enters this loop; human-submitted steps are unaffected. A proposal whose candidates were all refused before validation (`all_candidates_rejected`) gets the same treatment: one note per refused candidate saying what to fix (`_prevalidation_rejection_notes`), and a next round that is refused for the same reasons ends the reproposals early (`identical_to_previous_round`).

**Backtracking and the second path**: when every candidate for a step has failed and the reproposals are spent, an interactive run pauses (`last_chance_backtrack` with the next untried alternative, or `mechanism_retry_exhausted`); resuming applies the alternative. State is reverted to the branch point snapshot (current_state, previous_intermediates, step_index) providing a **clean slate** — no trace of the failed path is passed to the LLM.

Nobody resumes an eval, so with `RunConfig.unattended` the coordinator acts instead. It is set by `main.py eval`, the API runsets and the verification job (which wait twice `max_runtime_seconds`), and `EmbeddedMechanismRuntime.create_run` unless the host passes `unattended: false`; ChemIllusion also sends it. `POST /api/runs` and the web UI leave it off unless `CreateRunRequest.unattended` is given. The coordinator then acts (`Coordinator._second_path`), at the retry-exhausted dead end and at the five proposal-phase `run_failed` exits alike:
1. **Stored alternative** (`_take_alternative` + `_apply_taken_alternative`): the most recent branch point with an untried alternative; `backtrack` is emitted before the alternative's acceptance. `max_steps` counts path depth, and the reproposal budgets, hints and pre-validation signatures of every step after the fork are cleared.
2. **Path restart** (`_restart_path`): with no alternative left and at least one accepted step, return to the state the loop started in, up to `max_path_restarts` (default 1). The first proposal after it carries a `path_restart_note` ("NEW ATTEMPT - …": where the path stopped and how it began). Emits `path_restarted` `{from_step, reason, restart_count, dead_end_step, steps_abandoned}`. Each path gets `max_runtime_seconds`; the run is bounded by `max_total_runtime_seconds` (default twice that).
3. **Keep the better path** (`_settle_paths`, `path_selected`): finished over unfinished, then audit grade, fewer flagged steps, fewer steps; unfinished paths by accepted steps. When the earlier path wins, its `mechanism_step_accepted` events are appended again with `restored: true`, so every reader sees it as the final path.
4. **Last-resort flagged advance** (`Coordinator._last_resort_candidate`): when no stored alternative and no restart is left, a candidate whose **only** failed check is atom balance (bond/electron and state progress pass) is accepted as `soft_advance`, whatever `balance_mode` says, so the path can finish and the audit can settle or report the flag. `mechanism_step_soft_advance` and the step's `balance_flag` carry `last_resort: true`. At most `max_last_resort_advances` per path (default 2; 0 turns it off). An unresolved flag still grades the audit `approximate`, so such a run cannot pass.
5. **Poor-audit restart** (`restart_on_poor_audit`, default **off**, products hidden only; `main.py eval --restart-on-poor-audit` for experiments, recorded in the eval run's metadata): a path the model declares finished whose audit is `approximate` and unbalanced gets the one restart.

`mechanism_audit.chosen_path_from_events` (used by the audit, quality scoring, `scoring.extract_accepted_path` and the CbyD run report) and `/observatory` (`path_restarts`, `path_selected`) drop the steps a restart abandoned. Verified runs never enter the second path.

**Failed path display**: Failed paths are recorded in the event log and displayed to the user with red styling in the UI. The user can see all paths explored, but only the successful path contributes to the LLM context.

**Completion flow**: When validation passes, the retry gate routes to the "Target Products Reached?" decision. If **yes** (target products found in resulting state), the run completes. If **no**, control passes through Collect Validation Warnings and loops back to Propose Next Mechanism Step for the next step. If no branch points remain and all candidates fail, the run pauses for user decision.

## Development

```bash
# Run the fast, free test suite
make test

# Run the full test suite including LLM tests
make test-llm

# Start the server
python main.py serve
```

Tests are split into two suites:
- `tests/fast/`: The free test suite and go-to for making updates and PR approval.
- `tests/llm/`: The LLM-calling test suite that requires API keys. Includes `test_eval_tiers.py` for running eval tier regression tests (easy/medium/hard) against the default FlowER-derived tiers.

RDKit is required for deterministic chemistry validators.

### Frontend Development

The UI consists of static HTML/JS/CSS files served from `mechanistic_agent/ui/`. During development, browsers aggressively cache JavaScript files, which can make testing changes frustrating.

**Cache Busting Strategy:**
- The main app script (`app.js`) includes a timestamp-based version parameter: `<script src="/ui/app.js?v=1734472800000" type="module"></script>`
- When making changes to `app.js`, update the timestamp to a new Unix timestamp (milliseconds since epoch) to force browsers to fetch the updated file
- Example: Change `1734472800000` to `1734472900000` (or use current timestamp from `date +%s%3N`)
- This ensures changes appear immediately without requiring users to disable browser cache or perform hard refreshes

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Three doors: report a chemistry failure (issue), report a software bug or idea (issue), or submit code (PR with fast tests only).

Behavior-changing changes (prompts, few-shots, models, validators, harness) are evidence-gated internally before merge: each change type has a required eval tier and, for prompt changes, approved linked evidence traces. The policy is in [docs/change_evidence_policy.md](docs/change_evidence_policy.md); ready-made agent prompts for common maintainer scenarios are in [docs/agent_playbooks.md](docs/agent_playbooks.md). PR approval is based on eval tier improvement, not the result of a single reaction.

## Project Soul and Evolution Philosophy

See [SOUL.md](SOUL.md) for the philosophy behind how this system evolves. Key points:

- The long-term goal is **zero-human-input evolution**: runs generate evidence, evidence gates prompt changes, better prompts produce better runs.
- Deterministic chemistry validation (RDKit) is the final arbiter — LLM confidence does not override it.
- Prompt changes without approved trace evidence do not merge.
- The model catalog (`model_pricing.json`) is the single source of truth for model capabilities and pricing.
- The default eval set (`training_data/eval_set.json`, generated from `training_data/flower_mechanisms_100.json`) and eval tiers (`training_data/eval_tiers.json`: 100 easy / 40 medium / 112 hard case IDs with 1-2 / 3 / 4-10 step bands, append-only, run as 10-case slices; see `docs/eval_tiers.md`) are the memory of what the system cares about. PR approval gates on eval tier scores, not individual reaction results.

The system is currently at **Stage 0** (human approves traces, opens PRs). Stages 1–4 move progressively toward automated approval, automated PR generation, and fully autonomous merge. All guardrails are designed to make Stage 4 safe.

# Mechanistic Agent - Cursor Rules

## Project Overview
This is a local-first AI agent for chemical reaction mechanism prediction with evolutionary capabilities. The architecture supports two execution modes (verified/unverified), subagent orchestration, versioned prompt and skill assets in `skills/mechanistic/`, trace evidence gates in `traces/`, and future external validators without redesign. Built with FastAPI backend, SQLite persistence, and static HTML/JS/CSS frontend.

## Architecture Vision
A tool that evolves over time with use:
- **Verified Mode**: Requires user-submitted mechanistic steps with deterministic validation
- **Unverified Mode**: Auto-generates mechanism steps with validation
- **Hybrid Storage**: Local SQLite runtime records + repo-versioned skills/traces evidence artifacts
- **Performance Tracking**: Leaderboard and evidence surfaces for model + harness version performance
- **Evolutionary Learning**: Human feedback through PRs changing prompts, memories, or harness
- **Harness workflow**: one built-in default harness plus PR-editable saved harness variants under `harness_versions/`
- **Preloaded Examples**: Provisional verified steps for all dropdown examples as initial eval set
- **Eval Tiers**: PR gating via tiered eval (easy/medium/hard) from HumanBenchmark-derived data

## Virtual Environment Setup
**CRITICAL**: Always use a virtual environment to avoid dependency conflicts.

### Quick Setup Commands
```bash
# Navigate to project directory
cd /Users/scottreed/PycharmProjects/Mechanistic

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Verify setup
python -c "from mechanistic_agent.config import ReactionInputs; print('✅ Setup complete')"
```

### Environment Activation
Before running any Python commands, always activate the virtual environment:
```bash
# Activate virtual environment
source .venv/bin/activate

# Verify activation
which python  # Should show .venv/bin/python
```

### Required Environment Variables
```bash
# Set OpenAI API key (required)
export OPENAI_API_KEY=sk-your-api-key-here

# Optional: Enable auto-approval for headless operation
export MECHANISTIC_AUTO_APPROVE=1
```

### Cursor Remote Node Bootstrap Note
If Cursor Remote repeatedly fails while installing `exec-daemon` with:

`Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'extensionless' imported from /workspace/`

the failure is in the remote Node bootstrap environment (typically a global `NODE_OPTIONS` preload), not in Mechanistic's Python runtime.

Use this in the remote shell before reopening Cursor:
```bash
echo "$NODE_OPTIONS"
unset NODE_OPTIONS
```

If your environment requires that preload, install the missing package in the workspace:
```bash
npm install --save-dev extensionless
```

See `docs/cursor_remote_bootstrap.md` for the full checklist.

## Project Structure
```
.
├── main.py                          # Typer CLI entrypoint with run/serve commands
├── mechanistic_agent/
│   ├── __init__.py                 # Package initialization
│   ├── config.py                   # Reaction input dataclasses
│   ├── tools.py                    # RDKit/Dimorphite tool implementations
│   ├── scoring.py                  # Deterministic mechanism scoring for leaderboard/evals
│   ├── model_registry.py           # Model selection and pricing
│   ├── core/                       # Local-first runtime orchestration
│   │   ├── __init__.py            # Core exports
│   │   ├── coordinator.py         # RunCoordinator state machine
│   │   ├── db.py                   # SQLite persistence layer
│   │   ├── registries.py           # Versioned prompt/skill/memory management
│   │   ├── model_selection.py      # Model strategy selection
│   │   ├── subagents.py            # Subagent orchestration
│   │   ├── validators.py           # Deterministic validation (RDKit-based)
│   │   ├── external_validation.py  # Future external validator registry
│   │   └── types.py                # Core type definitions
│   ├── api/                        # FastAPI service boundary
│   │   ├── __init__.py            # API exports
│   │   ├── app.py                  # FastAPI application with all endpoints
│   │   └── schemas.py              # API request/response schemas
│   └── ui/                         # Static HTML/JS/CSS frontend
│       ├── index.html              # Main UI with verified/unverified modes
│       ├── app.js                  # Frontend logic and API integration
│       └── styles.css              # UI styling
├── skills/                         # Versioned skill definitions (PR-editable)
│   ├── project/                    # Project-level skills (outside mechanism prediction)
│   │   ├── base_runtime/SKILL.md
│   │   ├── prepare_inputs/SKILL.md
│   │   └── scoring/SKILL.md
│   └── mechanistic/                # Mechanistic prediction assets (replaces prompt_versions/)
│       ├── base_system/SKILL.md    # Shared base system prompt
│       ├── assess_initial_conditions/
│       │   ├── SKILL.md            # Description + I/O + tool schema + prompt text
│       │   └── few_shot.jsonl
│       ├── <other_llm_skills>/     # Same structure per LLM call
│       ├── bond_electron_validation/
│       │   ├── SKILL.md            # Algorithm description + standalone usage
│       │   └── validator.py        # Ground truth implementation
│       └── <other_validators>/     # Same structure per deterministic validator
├── harness_versions/                # Pipeline config files (PR-editable)
│   ├── default/
│   │   ├── harness.json            # Schema v2: human-readable + machine-executable
│   │   └── patches/                # Optional harness-specific validator overrides
│   └── no_tools_baseline/
│       └── harness.json            # Control experiment: tool_calling_mode = "none"
├── data/                           # Local SQLite + baseline artifacts
│   ├── mechanistic.db              # Local SQLite database
├── training_data/                  # Eval dataset and user-provided reactions
│   ├── flower_mechanisms_100.json  # Repo-tracked default FlowER mechanism menu + eval source
│   ├── eval_set.json               # Default FlowER-derived eval benchmark
│   ├── eval_tiers.json             # Tiered eval definitions: 100 easy / 40 medium / 112 hard IDs (1-2 / 3 / 4-10 steps), append-only
│   ├── local_legacy/               # Ignored local-only HumanBenchmark + old built-in example files
│   └── my_reactions_template.json  # Minimal template for hand-authored reactions
├── traces/                         # Run traces + PR evidence traces
├── pyproject.toml                  # Project configuration
├── requirements.txt                # Python dependencies
├── AGENTS.md                       # Runtime documentation
└── .cursorrules                    # This file
```

## Key Features

### Execution Modes
- **Verified Mode**: User submits mechanistic steps via API/UI, deterministic validation with RDKit
- **Unverified Mode**: Auto-generates mechanism steps, validates each step

### Core Components
1. **RunCoordinator** (`core/coordinator.py`): State machine orchestrating runs with explicit workflow control
2. **RunStore** (`core/db.py`): SQLite persistence for runs, traces, evaluations, and assets
3. **RegistrySet** (`core/registries.py`): Versioned management of prompt/skill/memory files
4. **Subagent Orchestration** (`core/subagents.py`): Distributed execution of mechanism steps
5. **Deterministic Validators** (`core/validators.py`): RDKit-based validation for mechanism steps
6. **FastAPI Service** (`api/app.py`): REST endpoints for runs, verification, memory, traces, evals
7. **Static Web UI** (`ui/`): HTML/JS/CSS interface with verified/unverified mode selection
8. **Evaluation Scoring** (`scoring.py`): Deterministic mechanism scoring for eval runs and leaderboard generation

### Harness Configuration

Each harness lives in its own subdirectory under `harness_versions/` with a single authoritative `harness.json`:

```
harness_versions/
├── default/
│   ├── harness.json              # schema v2 — human-readable + machine-executable
│   └── patches/                  # optional: harness-specific validator overrides
│       └── <validator_name>.py   # Python module override for ground truth in skills/
└── no_tools_baseline/            # control experiment: no tool calls
    └── harness.json
```

**Schema v2.1 fields** (current default):
- `schema_version: "2.1"` — backward-compat: `"2.0"` harnesses load without `topology_profiles` (defaults to centralized_mas behavior)
- `tool_calling_mode: "forced" | "auto" | "none"` — `"none"` enables no-tools control experiments
- `execution_note` — documents that array order = execution sequence (implicit → explicit)
- `step` integer on each module (1-based explicit ordering)
- `loop_module` — documents the main proposal step (previously hardcoded in coordinator)
- `validator_skill` on deterministic modules — references `skills/mechanistic/<name>/`
- `topology_profiles` — optional map from topology name to `TopologyProfile` config (see **Coordination Topology** below)
- `metadata.changelog` — human-readable change history for the harness

**Module pipeline:**
- **Pre-loop modules** (run once): balance_analysis, functional_groups, ph_recommendation, initial_conditions, missing_reagents, atom_mapping, reaction_type_mapping
- **Loop module**: mechanism_step_proposal (LLM, forced tool call)
- **Post-step modules** (run after each mechanism step): bond_electron_validation, atom_balance_validation, state_progress_validation, reflection, step_atom_mapping
- Each module has: `id`, `label`, `kind` (llm/deterministic/text_completion), `movable`, `removable`, `enabled`, `config_gate`, `step`
- Legacy `RunConfig` flags (`functional_groups_enabled`, `optional_llm_tools`, etc.) map to module enablement via `config_gate`
- The UI Pipeline Editor allows removing, reordering, and adding modules
- New harness variants for eval-backed PRs: add a subdirectory under `harness_versions/` with `harness.json`

**Patch system for validators:** When a harness needs a variant of a deterministic validator (e.g. soft DBE policy as default), add `harness_versions/<harness>/patches/<validator_name>.py`. `HarnessRegistry.load_validator()` checks for a patch first, falls back to `skills/mechanistic/<validator>/validator.py`.

### Coordination Topology

`coordination_topology` is a harness-level knob set at run time via `CreateRunRequest.coordination_topology` (default: `centralized_mas`). It controls how the coordinator calls IntermediateAgent during the mechanism loop proposal step and how results are aggregated.

**TopologyProfile config fields** (inside `topology_profiles` in `harness.json`):

| Field | Type | Meaning |
|---|---|---|
| `agent_count` | int | Number of independent agent calls per loop iteration |
| `max_candidates_per_agent` | int | Max candidates each agent call returns |
| `peer_rounds` | int | Number of debate rounds (0 = no peer context); only used by `decentralized_mas` |
| `aggregation_mode` | str | `"none"` / `"orchestrator_select"` / `"synthesis_only"` / `"consensus"` |
| `consensus_key` | str | Primary field for consensus grouping (default: `reaction_smirks`) |
| `consensus_fallback_key` | str | Secondary grouping field when primary is absent (default: `intermediate_smiles`) |

**Harness JSON example** (`topology_profiles` section):
```json
"topology_profiles": {
  "sas": {
    "agent_count": 1, "max_candidates_per_agent": 1, "peer_rounds": 0,
    "aggregation_mode": "none"
  },
  "centralized_mas": {
    "agent_count": 1, "max_candidates_per_agent": 3, "peer_rounds": 0,
    "aggregation_mode": "orchestrator_select"
  },
  "independent_mas": {
    "agent_count": 3, "max_candidates_per_agent": 2, "peer_rounds": 0,
    "aggregation_mode": "synthesis_only"
  },
  "decentralized_mas": {
    "agent_count": 3, "max_candidates_per_agent": 2, "peer_rounds": 2,
    "aggregation_mode": "consensus",
    "consensus_key": "reaction_smirks",
    "consensus_fallback_key": "intermediate_smiles"
  }
}
```

Harnesses without a `topology_profiles` section (schema v2.0) automatically fall back to `centralized_mas` defaults. To experiment with topology, set `coordination_topology` in the run request — no harness change is needed unless you want to tune per-harness defaults.

**API endpoints:**
- `GET /api/harness/config` (query param `name`, defaults to `default`) — load a harness config
- `POST /api/harness/config` — save a modified harness config
- `GET /api/harness/configs` — list available harness config files

### Evolutionary Architecture
- **Versioned Assets**: Prompt call assets, skills, memories, and harness configs are versioned files editable via PRs
- **Hybrid Storage**: Local SQLite for runtime data + repo artifacts for prompt/traces evidence
- **Feedback Loop**: Human feedback through git PRs modifying prompt bases/few-shot, memories, or harness configs
- **Performance Tracking**: Leaderboard comparing model+harness versions
- **Preloaded Examples**: Dropdown examples serve as initial evaluation set with provisional verified steps

## Development Guidelines

### Running Commands
Always ensure virtual environment is active:
```bash
# Activate environment first
source .venv/bin/activate

# CLI commands
python main.py --help                    # Show CLI help
python main.py run --help               # Show run command help
python main.py serve --help             # Show serve command help

# Run a single mechanistic prediction
python main.py run --starting "CCO" --products "CC=O"

# Run in verified mode (requires user input for steps)
python main.py run --mode verified --starting "CCO" --products "CC=O"

# Start the FastAPI server with web UI
python main.py serve --host 127.0.0.1 --port 8010
```

### Testing
```bash
# Activate environment
source .venv/bin/activate

# Run the fast, free test suite
make test

# Run the full test suite including LLM tests
make test-llm

# Test basic functionality
python -c "from mechanistic_agent.config import ReactionInputs; print('✅ Import successful')"

# Test CLI
mechanistic-agent --help
```

### Dependencies
- **Core**: pydantic, typer, fastapi, uvicorn, sqlalchemy
- **Chemical**: rdkit (install via conda), dimorphite-dl
- **Development**: pytest, ruff, mypy, httpx

### Common Issues & Solutions

#### Virtual Environment Not Active
```bash
# Check if active
which python  # Should show .venv/bin/python

# If not active, activate
source .venv/bin/activate
```

#### Import Errors
```bash
# Ensure in project directory
pwd  # Should show /Users/scottreed/PycharmProjects/Mechanistic

# Reinstall package
pip install -e . --force-reinstall
```

#### RDKit Issues
```bash
# Install via conda (recommended)
conda install -c conda-forge rdkit

# Or via pip
pip install rdkit-pypi
```

## File-Specific Notes

### Core Runtime (mechanistic_agent/core/)
- **`coordinator.py`**: RunCoordinator state machine orchestrating verified/unverified execution
- **`db.py`**: SQLite persistence layer for runs, traces, evaluations, and versioned assets
- **`registries.py`**: Management of versioned prompt/skills/memory files with SHA256 tracking
- **`subagents.py`**: Orchestration of distributed mechanism step execution
- **`validators.py`**: RDKit-based deterministic validation for mechanism steps
- **`model_selection.py`**: Single-model selection that derives a uniform step map from one exact model ID plus optional low/high thinking
- **`external_validation.py`**: Registry pattern for future external validators

### API Layer (mechanistic_agent/api/)
- **`app.py`**: FastAPI application with REST endpoints for runs, verification, memory, traces, evals
- **`schemas.py`**: Pydantic schemas for API request/response validation

### UI Layer (mechanistic_agent/ui/)
- **`index.html`**: Static HTML interface with verified/unverified mode selection
- **`app.js`**: Frontend logic handling API integration and real-time updates
- **`styles.css`**: Modern CSS styling for the web interface

### Configuration & Tools
- **`config.py`**: Reaction input dataclasses with validation
- **`tools.py`**: RDKit/Dimorphite chemical analysis tools + LLM-powered tools with forced tool calling
- **`tool_schemas.py`**: OpenAI-format tool schemas for forced tool calling (text field convention)
- **`scoring.py`**: Deterministic evaluation scoring and leaderboard quality metrics
- **`model_registry.py`**: Model selection and pricing information

### Versioned Assets (Repository Root)
- **`skills/mechanistic/`**: Versioned prompt and few-shot assets (formerly `prompt_versions/`), changed via evidence-gated PRs
- **`skills/`**: Versioned skill definitions for capabilities
- **`traces/runs/<run_id>/scratchpad.md`**: Run-scoped scratchpad for mechanism history (ephemeral, created per run)
- **`data/`**: Hybrid storage with SQLite + baseline evaluation artifacts

## Quick Start
```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Set API key
export OPENAI_API_KEY=sk-your-api-key-here

# 3. Start the web server
python main.py serve

# 4. Or run a single prediction
python main.py run --starting "CCO" --products "CC=O"

# 5. Run in verified mode (web UI required for step submission)
python main.py run --mode verified --starting "CCO" --products "CC=O"
```

## API Endpoints
When running `python main.py serve`, the following REST endpoints are available:

### Run Management
- `POST /api/runs` - Create new run
- `POST /api/runs/{id}/start` - Start run execution
- `POST /api/runs/{id}/stop` - Stop running run
- `POST /api/runs/{id}/resume` - Resume paused run

### Verified Mode
- `POST /api/runs/{id}/mechanism_steps` - Submit user-verified mechanism steps

### Monitoring & Snapshots
- `GET /api/runs/{id}` - Get run snapshot
- `GET /api/runs/{id}/flow` - Get workflow state
- `GET /api/runs/{id}/events` - Get run events

### Memory & Learning
- `GET /api/memory` - Query memory artifacts
- `POST /api/memory/query` - Semantic search memory
- `POST /api/memory/items` - Add memory items

### Evaluation & Performance
- `GET /api/traces` - Get evaluation traces
- `POST /api/traces/{trace_id}/approve` - Approve traces for learning
- `POST /api/evals/runset` - Run evaluation set
- `GET /api/evals/leaderboard` - Get performance leaderboard

## Adding Your Own Reactions

### How the dropdown is populated

At startup the server loads FlowER-backed examples from `training_data/flower_mechanisms_100.json`
for the default dropdown. The UI groups them by exact step count rather than by source.

Legacy built-in examples and HumanBenchmark artifacts should live only under ignored
`training_data/local_legacy/` paths so they stay off the menu by default.

### Quickstart: add your own reactions

**Option A — hand-write a JSON file** (simplest)

```bash
# Copy the minimal template
cp training_data/my_reactions_template.json training_data/my_project.json
# Edit it, then restart the server — your reactions appear in the dropdown.
python main.py serve
```

Minimum required fields per entry:
```json
[
  {
    "id": "my_unique_slug",
    "name": "My reaction name",
    "starting_materials": ["CCO", "CC(=O)O"],
    "products": ["CCOC(=O)C", "O"]
  }
]
```

For the full template including `run_config` overrides and `verified_mechanism`
seed steps, see `templates/test_case_template.json`.

**Option B — convert an Excel/CSV file** (for bulk datasets)

Use `scripts/convert_training_data.py` to convert a spreadsheet of reaction
SMILES into ready-to-use train/test JSON sets.  Input column must contain
`reactants>>products` SMILES (atom-mapping labels are auto-stripped):

```bash
source .venv/bin/activate

# Regenerate the bundled train/test sets from the included Excel file
python scripts/convert_training_data.py

# Convert your own file (80/20 split by default)
python scripts/convert_training_data.py --excel my_reactions.xlsx

# Custom column names, split ratio, and seed
python scripts/convert_training_data.py \
    --excel my_reactions.xlsx \
    --reaction-col smiles_column \
    --class-col reaction_type \
    --steps-col num_steps \
    --score-col expert_score \
    --train-frac 0.9 --seed 0

python scripts/convert_training_data.py --help   # all options
```

Output files land in `training_data/` and are picked up automatically.

**Option C — import via API** (auto-converts names/InChI to SMILES)

```bash
curl -X POST http://127.0.0.1:8010/api/eval_sets/import_template \
     -H "Content-Type: application/json" \
     -d @training_data/my_reactions_template.json
```

### Running a reaction (dry-run or real)

1. Start the server: `python main.py serve`
2. Open `http://127.0.0.1:8010/ui/`
3. Choose a reaction from the **Select example** dropdown
4. Optional: enable **Display atom numbers** to overlay RDKit atom indices on the rendered molecule cards
5. Optionally enable **Dry Run** (results are discarded after review)
6. Click **Start Run**

For systematic evaluation against the eval set:
```bash
curl -X POST http://127.0.0.1:8010/api/evals/runset \
     -H "Content-Type: application/json" \
     -d '{"eval_set_id": "eval_set", "model_family": "openai"}'
```

For harness-free baseline leaderboard rows without starting the API server:
```bash
python main.py baseline --all-tiers --model anthropic/claude-opus-4.6 --thinking-level high
```

Tier mode uses `training_data/baseline_tier_eval_set_map.json` to resolve
`easy`/`medium`/`hard` eval set IDs and writes run groups:
`harness_free_baseline_easy`, `harness_free_baseline_medium`,
`harness_free_baseline_hard`.
Tier case IDs default to `training_data/baseline_tiers_clawdiator.json`
(fallback: `training_data/eval_tiers.json`).

For harness eval leaderboard rows across all tiers without starting the API server:
```bash
python main.py eval --eval-set-id eval_set --all-tiers --model anthropic/claude-opus-4.6 --thinking-level low
```

In `--all-tiers` mode, `--eval-set-id` is ignored and eval-set IDs come from
`training_data/baseline_tier_eval_set_map.json`.

For single-tier development leaderboard runs, `python main.py eval --tier ...`
now uses the policy-driven planner documented in
`docs/development_leaderboard_routes.md`. The planner:

- compares within exact `model + thinking`
- reads route policy from `training_data/development_leaderboard_policy.json`
- treats `training_data/eval_tiers.json` and
  `training_data/baseline_tiers_clawdiator.json` as synchronized views, with
  the active per-tier source selected by policy
- offers `same`, `extend`, `next`, or `custom` routes and persists planner
  metadata on eval runs
- is bypassed for `--all-tiers`, `baseline`, and `eval-runset-official`

See `training_data/README.md` for full details.

## Important Notes
- Always activate virtual environment before running commands
- RDKit installation via conda is recommended over pip
- FastAPI server serves static UI automatically at http://127.0.0.1:8010
- Verified mode requires user step submission via API/UI endpoints
- Unverified mode auto-generates and validates mechanism steps
- Hybrid storage: local SQLite for runtime + repo artifacts for baselines
- Evolutionary design: prompt assets, skills, memories editable via PRs
- Performance tracking via evaluation harness and leaderboard
- Check `AGENTS.md` for comprehensive runtime documentation


## Cursor Cloud specific instructions

### Service overview

This is a single-process Python application (FastAPI + static UI). No Docker, no external database server (SQLite is embedded). The only service to run is `python main.py serve --host 127.0.0.1 --port 8010`.

### Environment activation

Always activate the venv before any Python command: `source .venv/bin/activate`.

### Gotchas

- **Test status**: `make test` runs successfully with 408 passing tests (no failures).

## Cursor Cloud specific instructions

### Service overview

This is a single-process Python application (FastAPI + static UI). No Docker, no external database server (SQLite is embedded). The only service to run is `python main.py serve --host 127.0.0.1 --port 8010`.

### Environment activation

Always activate the venv before any Python command: `source .venv/bin/activate`.

### Gotchas

- **`pip install -e .` fails on `rdkit-pypi`**: The `pyproject.toml` lists `rdkit-pypi>=2022.9.5` but the current PyPI package is named `rdkit`. Use `pip install -e . --no-deps` after installing `requirements.txt` (which correctly installs `rdkit`).
- **Test symlink**: `tests/fast/test_model_registry.py` resolves `mechanistic_agent/model_registry.py` relative to `tests/`, so a symlink `tests/mechanistic_agent -> ../mechanistic_agent` must exist. The update script creates it.
- **Pre-existing test failures**: 10 tests in `make test` fail due to missing `training_data/eval_set.json` / `eval_tiers.json` files and API signature mismatches in `test_model_selection.py` and `test_functional_group_context.py`. These are pre-existing in the repo and not caused by the environment setup.
- **UI root path**: The web UI is served at `http://127.0.0.1:8010/` (root), not `/ui/`. Static assets (CSS/JS) are mounted at `/ui/`.
- **LLM tests require API keys**: `make test-llm` needs `OPENAI_API_KEY`. The fast suite (`make test`) does not need any API keys.
- **Lint**: `ruff check .` is the linter. Configuration is in `pyproject.toml` (`line-length = 100`).
