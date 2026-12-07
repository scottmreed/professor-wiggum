# CbyD product-blind benchmark (auxiliary, external literature)

Chemistry by Design (CbyD; https://github.com/chemistry-by-design/cbyd, CC BY 4.0;
Williams et al., arXiv:2611.24996, 2026) holds 3,502 total-synthesis routes and
56,640 one-step synthetic transformations. Each transformation is an **endpoint pair**
(reactants, recorded product, an automatic atom map, extracted conditions). It is
**not** an elementary mechanism: CbyD has no arrows.

So this benchmark asks Wiggum to predict the mechanism and the product **without seeing
the product**, then scores:

- the **product** against CbyD's recorded one (`cbyd_quality_v1`, strict and relaxed
  side by side), and
- the run's **own** internal validity (step validity, continuity, net change), passed
  through as the run reports it.

It never scores fidelity to a reference mechanism (`mechanism_reference` is always
`null`, status `not_available_in_source`), and it never replaces the official
leaderboard, its tiers or its FlowER holdouts. Under
[change_evidence_policy.md](change_evidence_policy.md) this is eval plumbing (Infra
Exception); a harness change still needs its required official tier.

Design and full roadmap (M0–M6, review ladder L0–L5, ChemIllusion/FearOfGnomes
handoff): ChemIllusion
`docs/superpowers/specs/2026-12-07-cbyd-wiggum-benchmark-diversity-fearofgnomes-prd.md`.
The diversity / template-gap catalog is a separate tool in ChemIllusion
(`scripts/cbyd/`, see its `docs`); this module does not duplicate it.

## Run

```bash
source .venv/bin/activate
# M0: pinned import (clone at the pinned commit first; ~2 min, RDKit only)
python scripts/cbyd_benchmark.py import --source ../wiggum-data/cbyd/repo
# M1: freeze grouped splits for a suite version (~8 min; a frozen suite is never overwritten)
python scripts/cbyd_benchmark.py splits --commit <sha> --suite cbyd_v1 --seed 20261207
# Blind eval-set payload for a split (tier A by default)
python scripts/cbyd_benchmark.py export-eval --suite cbyd_v1 --split dev --max-cases 50 --seed 1
# Import it (POST /api/eval_sets/import_template with the file's name/version/cases), then:
python main.py eval --eval-set-id <id> --model <model> --hide-products --run-group cbyd_dev_harness
python main.py baseline --eval-set-id <id> --model <model> --hide-products
```

Outputs (all under `data_root`, never in this repo):

| Path | Content |
|---|---|
| `external/cbyd/<sha>/raw/data/routes/*.json` | byte-identical, read-only copy of the source |
| `external/cbyd/<sha>/cases.jsonl` | one **evaluator-only** case per synthesis record |
| `external/cbyd/<sha>/qa.json` | tier and reason counts, confidence histogram, threshold drop table |
| `external/cbyd/<sha>/manifest.json` | commit, release, license, extractor + RDKit versions, per-file sha256, counts |
| `evals/cbyd/<suite>/{explore,dev,calibration}.jsonl`, `sealed/test_holdout.jsonl` | frozen splits |
| `evals/cbyd/<suite>/splits_manifest.json`, `leakage_report.json`, `excluded_for_leakage.json` | split freeze record |
| `evals/cbyd/<suite>/templates/*.json` | blind `import_template` payloads |

The import fails if the published release does not reproduce **3,502 routes / 56,640
records** for `v2026.11`, unless `--allow-count-change "<reviewed reason>"` is given
(recorded in the manifest).

## Cases and QC (`mechanistic_agent/cbyd/ingest.py`)

`case_id = "cbyd_" + sha256("<commit>|data/routes/<file>|<index>")[:16]`, distinct from
CbyD's `reaction_id` and opaque to the model. Each case keeps `source_path`,
`source_json_pointer` (`/synthesis/<index>`), `route_step_number`/`route_step_count`
(synthetic transformations, not mechanism steps) and the full record.

Tiers, each non-A case with explicit `eligibility_reasons`:

- **A** — parseable, one product, mapping checked, conditions present.
- **B** — review: `low_mapping_confidence` (< 0.80), `missing_mapping_confidence`,
  `low_product_map_coverage`, `product_map_not_in_reactants`, `multicomponent_product`,
  `telescoped_record`, `reagent_name_without_smiles`, `no_conditions`.
- **C** — quarantine: unparseable, `atom_map_collision`, `map_element_mismatch`,
  `no_reactants`/`no_products`, `no_net_change`.

`mapping_confidence` is a screening signal, never a pass on its own. On the pinned
release (`a95ac4f`): A 13,149 · B 43,278 · C 213. The `qa.json` drop table shows why a
plain confidence cutoff is biased: a 0.8 cutoff drops 40,210 non-quarantined cases, and
32,877 of them (82%) have a stereo-defined product.

## Blind input (`blind.py`)

The model sees only `id` (= `case_id`), `starting_materials` (unmapped reactants plus
disclosed reagent, catalyst, ligand and modifier structures) and `temperature_celsius`
when the source states one (`rt` = 25; `reflux` = not disclosed, never guessed).
Solvents are withheld because the run input has no solvent field. The export carries
the recorded `products` as evaluator truth, so it must be run with `--hide-products`
(the payload says so in `run_requirements`). No name, tags, notes, DOI, route, target,
map or edit signature is exported. `leak_findings` re-checks every exported payload
against every privileged value of its case and refuses a leaking case instead of
exporting it.

## Splits (`splits.py`)

- **Hard groups:** same route file, or same target compound (normalised name), go
  whole to one split from `sha256(seed|anchor)`. Groups over 200 cases never enter a
  frozen split.
- **Soft links:** `core`/`family` corpus keys (`reaction_signatures.py`), the
  heaviest product's InChIKey skeleton, and its generic Murcko scaffold (≥ 12 atoms).
  These are **pruned, not merged**: merging puts 55,300 of 56,427 cases in one
  component, because routes share intermediates. A `test_holdout` case sharing a soft
  key with any other split is excluded, then the same for `calibration`. Exclusions
  and reasons are written out.
- **Purposes:** `explore` (visible), `dev` (the only tunable split), `calibration`
  (frozen; do not add to few-shot or memory), `test_holdout` (sealed: written
  read-only under `sealed/`, opened only with `--official-run-reason` and `--actor`,
  each opening appended to `holdout_exposure.jsonl`; a diagnosed holdout is retired
  and a new suite is minted).

Pinned release, seed 20261207: dev 29,092 · explore 5,384 · calibration 4,249 ·
test_holdout 8,289 (1,778 tier A) · 9,413 excluded for leakage; zero frozen-split
collisions.

Published reactions may be in model training data: report results as an **external
literature benchmark**, with the model id and date.

## Scoring a run (`scripts/cbyd_run_report.py`, M1b)

```bash
python scripts/cbyd_run_report.py --eval-run-id <harness_id> --eval-run-id <baseline_id> --suite cbyd_v1 --split dev
```

`mechanistic_agent/cbyd/run_report.py` reads each case result from the store and takes the
**predicted product set** from the last `resulting_state` of the chosen path. Harness runs read
it from the run snapshot (`quality_scoring.steps_from_snapshot`, so steps dropped by a backtrack
never count), and baseline runs from `summary.baseline_steps`. Neither mode stores a separate
product list. With `--hide-products` the run ends when the model declares `final_step`, so the
last state is its answer. That set goes to `scoring.score_case` against the split's
evaluator-only `products`.

The run's own checks are passed through unchanged under `mechanism_internal`: quality_v1
`step_validity` and closure grade, and, for harness runs, the `mechanism_audit` grade,
`unresolved_steps`, `net_left`/`net_right`, findings and acceptance kinds. Baseline runs have no
audit (`audit_grade = "not_run"`). Aggregates use `cluster_bootstrap` over the split's
`component`.

Each case gets one failure label, the first that applies: `timeout` (a `runtime_limit`
event), `no_answer`, `wrong_constitution`, `wrong_stereo`, `invalid_path` (strict product match
but an invalid step, an audit grade other than exact/reconciled, or unresolved flags), or
`correct`. The case's QC `eligibility_reasons` are listed with it. The tool scores only
`explore`, `dev` and `calibration`, and refuses the sealed split. Reports are written under
`<data_root>/evals/cbyd/<suite>/reports/`.

## Not built yet (tracked in the PRD)

- A DB purpose for CbyD frozen splits. The Wiggum DB knows only `general` and
  `leaderboard_holdout`, so an imported calibration set is `general`: keep it out of
  few-shot curation by hand until a `cbyd_calibration` purpose and its checks in
  `eval`, `baseline`, `evolve_harness.py`, retrieval and the UI land. The sealed split
  is never imported, which is why the exporter refuses it.
- Failure triage by reaction family (M3); M1b's per-case taxonomy is below.
- A spy that fakes every LLM, subagent, bridge and retrieval boundary. The current test
  proves the blind payload holds no privileged value and that `--hide-products` keeps
  the product out of the run state.
