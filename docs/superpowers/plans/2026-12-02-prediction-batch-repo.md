# Prediction-Batch Repo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up a sibling repository that runs the current `threaded_unified` mechanism predictor over a caller-supplied reaction list and writes the accepted path for each reaction, using whichever catalog agent is available.

**Architecture:** Copy the import closure of `RunCoordinator.execute_run` on harness `threaded_unified` (`PRIMARY_HARNESS` in `mechanistic_agent/core/types.py`). A new batch module creates each run the same way `create_app`'s `_create_run_internal` does, then calls `RunCoordinator.execute_run` on the calling thread and writes the path from `mechanism_step_accepted` events via `chosen_path_from_events`. Grading, eval sets, the leaderboard, Ralph, and harness mutation stay in professor-wiggum. Three copied files are edited so importing the predictor does not load them.

**Tech Stack:** Python 3.10+, RDKit, Dimorphite-DL, Pydantic, the existing provider adapters in `mechanistic_agent/llm.py` (OpenAI, Anthropic, Gemini, OpenRouter, and the keyless `agent-bridge` catalog entry). SQLite via `RunStore`. No FastAPI.

**Source of truth:** professor-wiggum at the commit recorded in the new repo's `SOURCE_REV`. Behavior of a single prediction must stay the coordinator's current behavior. Do not slim `coordinator.py`, `tools.py`, or `db.py` beyond the two edits in Tasks 4 and 5.

**Repo path used below:** `/Users/scottreed/PycharmProjects/mechanism-predict` (sibling of professor-wiggum). Rename the directory if you want a different name; every command assumes that path.

**What a finished run writes:** one JSON object per reaction with `id`, `run_id`, `status`, `model`, `harness`, `steps` (accepted path only), `final_state`, and `stop_reason`. The object has no score, pass flag, or quality block.

---

## File map

### Copied verbatim

Python (prediction closure):

```
mechanistic_agent/config.py
mechanistic_agent/llm.py
mechanistic_agent/agent_bridge.py
mechanistic_agent/model_registry.py
mechanistic_agent/model_pricing.json
mechanistic_agent/prompt_assets.py
mechanistic_agent/tool_schemas.py
mechanistic_agent/tools.py
mechanistic_agent/smiles_utils.py
mechanistic_agent/balance.py
mechanistic_agent/unified_preanalysis.py
mechanistic_agent/resonance.py
mechanistic_agent/skeleton_alignment.py
mechanistic_agent/data_paths.py
mechanistic_agent/core/__init__.py
mechanistic_agent/core/arrow_count.py
mechanistic_agent/core/arrow_push.py
mechanistic_agent/core/bond_electron.py
mechanistic_agent/core/call_recorder.py
mechanistic_agent/core/catalysis.py
mechanistic_agent/core/chemistry_backend.py
mechanistic_agent/core/conversation_thread.py
mechanistic_agent/core/db.py
mechanistic_agent/core/external_validation.py
mechanistic_agent/core/global_mapping_context.py
mechanistic_agent/core/mapped_state.py
mechanistic_agent/core/mechanism_audit.py
mechanistic_agent/core/mechanism_moves.py
mechanistic_agent/core/model_context.py
mechanistic_agent/core/model_selection.py
mechanistic_agent/core/observatory.py
mechanistic_agent/core/preanalysis_checks.py
mechanistic_agent/core/proton_transfer.py
mechanistic_agent/core/provenance.py
mechanistic_agent/core/radical_validation.py
mechanistic_agent/core/reaction_focus.py
mechanistic_agent/core/reaction_type_templates.py
mechanistic_agent/core/registries.py
mechanistic_agent/core/scratchpad.py
mechanistic_agent/core/spectators.py
mechanistic_agent/core/subagents.py
mechanistic_agent/core/tool_executor.py
mechanistic_agent/core/types.py
mechanistic_agent/core/validators.py
mechanistic_agent/decisions/__init__.py
mechanistic_agent/decisions/policies.py
organometallic_chem/__init__.py
organometallic_chem/notation.py
organometallic_chem/organometallic_electron_count.py
organometallic_chem/organometallic_smiles.py
organometallic_chem/catalytic_cycle.py
```

Copied, then edited (Tasks 4–6):

```
mechanistic_agent/__init__.py
mechanistic_agent/core/coordinator.py
mechanistic_agent/core/baseline_runner.py
```

Assets the harness reads at runtime:

```
harness_versions/threaded_unified/harness.json
training_data/reaction_type_templates.json
skills/mechanistic/base_system/SKILL.md
skills/mechanistic/unified_preanalysis/SKILL.md
skills/mechanistic/unified_preanalysis/few_shot.jsonl
skills/mechanistic/propose_mechanism_step/SKILL.md
skills/mechanistic/propose_mechanism_step/few_shot.jsonl
skills/mechanistic/propose_mechanism_step/models/anthropic__claude-opus-4.6/few_shot.jsonl
skills/mechanistic/propose_mechanism_step/models/anthropic__claude-opus-4.8/few_shot.jsonl
skills/mechanistic/propose_mechanism_step/models/anthropic__claude-opus-5.5/few_shot.jsonl
skills/mechanistic/assess_initial_conditions/SKILL.md
skills/mechanistic/predict_missing_reagents/SKILL.md
skills/mechanistic/attempt_atom_mapping/SKILL.md
skills/mechanistic/attempt_atom_mapping/models/anthropic__claude-opus-4.8/few_shot.jsonl
skills/mechanistic/select_reaction_type/models/anthropic__claude-opus-4.6/few_shot.jsonl
skills/mechanistic/baseline_mechanism/SKILL.md
skills/mechanistic/bond_electron_validation/SKILL.md
skills/mechanistic/bond_electron_validation/validator.py
skills/mechanistic/atom_balance_validation/SKILL.md
skills/mechanistic/atom_balance_validation/validator.py
skills/mechanistic/state_progress_validation/SKILL.md
skills/mechanistic/state_progress_validation/validator.py
skills/mechanistic/metal_center_validation/__init__.py
skills/mechanistic/metal_center_validation/SKILL.md
skills/mechanistic/metal_center_validation/validator.py
```

`baseline_mechanism/SKILL.md` stays because `BaselineRunner.run_case` is the remaining-mechanism fallback inside the loop when products are visible. `score_baseline_result` is removed in Task 5. Per-model `few_shot.jsonl` files stay because they are the prompts the current coordinator loads for those model ids; every other catalog id uses the shared `few_shot.jsonl`.

### Created in the new repo

```
pyproject.toml
requirements.txt
README.md
SOURCE_REV
mechanistic_agent/predict.py
tests/test_import_boundary.py
tests/test_prediction_record.py
examples/reactions.example.json
```

### Stays in professor-wiggum

Research app and product HTTP wrapper: `mechanistic_agent/api/`, `mechanistic_agent/runtime/`, `main.py`, `Dockerfile.runtime`.

Grading and eval: `scoring.py`, `quality_scoring.py`, `quality_v2.py`, `quality_radar.py`, `rescoring.py`, `run_evaluator.py`, `results_publish.py`, `eval_set_resolution.py`, `evaluation_store.py`, `training_data/eval_set.json`, `training_data/eval_tiers.json`, `training_data/leaderboard_holdout/`.

Harness evolution: `core/ralph_orchestrator.py`, `core/overnight_ralph.py`, `core/llm_mutator.py`, `core/lane_mutator.py`, `core/experiment_ledger.py`, `core/micro_eval_runner.py`, `curriculum.py`, `flower_curriculum.py`, `prompt_trace_validator.py`.

Jev decision client: `decisions/jev.py`, `decisions/calibration.py`, `core/reaction_type_jev.py`. `threaded_unified` replays reaction type through `executor.run_reaction_type_mapping` inside `preset_tool_answers`. `DecisionPolicy.reaction_type` defaults to `"llm"`. The Jev branch in `ReactionTypeAgent._run_jev` is only reached when a harness sets `reaction_type` to `"jev"`.

Other harness directories under `harness_versions/`. `RegistrySet.bundle_hashes` tries to load `default` and stores an empty hash when that file is absent.

UI, traces, memory packs, `skills/project/`, `skills/mechanistic/evaluate_run_judge/`, manuscript skills, novelty index, FlowER curriculum builders.

`db.py` still contains eval and curriculum tables. Nothing in the new repo calls those methods. Leave the file whole.

---

### Task 1: Scaffold the sibling repo

**Files:**
- Create: `/Users/scottreed/PycharmProjects/mechanism-predict/pyproject.toml`
- Create: `/Users/scottreed/PycharmProjects/mechanism-predict/requirements.txt`
- Create: `/Users/scottreed/PycharmProjects/mechanism-predict/README.md`
- Create: `/Users/scottreed/PycharmProjects/mechanism-predict/SOURCE_REV`

- [ ] **Step 1: Create the repo and record the source commit**

```bash
git -C /Users/scottreed/PycharmProjects/professor-wiggum rev-parse HEAD
mkdir -p /Users/scottreed/PycharmProjects/mechanism-predict
cd /Users/scottreed/PycharmProjects/mechanism-predict
git init
git -C /Users/scottreed/PycharmProjects/professor-wiggum rev-parse HEAD > SOURCE_REV
```

- [ ] **Step 2: Write `pyproject.toml`**

```toml
[build-system]
requires = ["setuptools>=65", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "mechanism-predict"
version = "0.1.0"
description = "Batch mechanism prediction on the threaded_unified runtime."
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.6",
    "python-dotenv>=1.0",
    "openai>=1.40.0",
    "anthropic>=0.40.0",
    "google-genai>=1.0.0",
    "rdkit>=2022.9.5",
    "numpy>=1.24",
    "dimorphite-dl>=2.0.0",
]

[project.scripts]
mechanism-predict = "mechanistic_agent.predict:main"

[tool.setuptools.packages.find]
include = ["mechanistic_agent*", "skills*", "organometallic_chem*"]
namespaces = true

[tool.setuptools.package-data]
skills = ["**/*.md", "**/*.jsonl", "**/*.py"]
mechanistic_agent = ["model_pricing.json"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 3: Write `requirements.txt`**

```text
pydantic>=2.6
python-dotenv>=1.0
openai>=1.40.0
anthropic>=0.40.0
google-genai>=1.0.0
rdkit>=2022.9.5
numpy>=1.24
dimorphite-dl>=2.0.0
pytest>=8.0
```

- [ ] **Step 4: Write `README.md`**

```markdown
# mechanism-predict

Runs the professor-wiggum `threaded_unified` predictor on a JSON list of reactions and writes each accepted mechanism path.

The model is whatever catalog id you pass. `agent-bridge` uses a keyless external agent (`MECHANISTIC_AGENT_BRIDGE_DIR`). Hosted models use `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, or `GOOGLE_API_KEY` / `GEMINI_API_KEY`, chosen by `model_pricing.json`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m mechanistic_agent.predict examples/reactions.example.json --model <catalog-id> --out predictions/
```

`SOURCE_REV` is the professor-wiggum commit these files were copied from.
```

- [ ] **Step 5: Commit**

```bash
cd /Users/scottreed/PycharmProjects/mechanism-predict
git add pyproject.toml requirements.txt README.md SOURCE_REV
git commit -m "chore: scaffold mechanism prediction repo"
```

---

### Task 2: Copy the closed prediction set

**Files:**
- Create: the paths in the "Copied verbatim" and asset lists above, plus the three files that later tasks edit

- [ ] **Step 1: Copy the listed paths**

Run from professor-wiggum. The list is exhaustive; do not copy `mechanistic_agent/` as a directory.

```bash
SRC=/Users/scottreed/PycharmProjects/professor-wiggum
DST=/Users/scottreed/PycharmProjects/mechanism-predict
cd "$SRC"
files=(
  mechanistic_agent/__init__.py
  mechanistic_agent/config.py
  mechanistic_agent/llm.py
  mechanistic_agent/agent_bridge.py
  mechanistic_agent/model_registry.py
  mechanistic_agent/model_pricing.json
  mechanistic_agent/prompt_assets.py
  mechanistic_agent/tool_schemas.py
  mechanistic_agent/tools.py
  mechanistic_agent/smiles_utils.py
  mechanistic_agent/balance.py
  mechanistic_agent/unified_preanalysis.py
  mechanistic_agent/resonance.py
  mechanistic_agent/skeleton_alignment.py
  mechanistic_agent/data_paths.py
  mechanistic_agent/core/__init__.py
  mechanistic_agent/core/arrow_count.py
  mechanistic_agent/core/arrow_push.py
  mechanistic_agent/core/baseline_runner.py
  mechanistic_agent/core/bond_electron.py
  mechanistic_agent/core/call_recorder.py
  mechanistic_agent/core/catalysis.py
  mechanistic_agent/core/chemistry_backend.py
  mechanistic_agent/core/conversation_thread.py
  mechanistic_agent/core/coordinator.py
  mechanistic_agent/core/db.py
  mechanistic_agent/core/external_validation.py
  mechanistic_agent/core/global_mapping_context.py
  mechanistic_agent/core/mapped_state.py
  mechanistic_agent/core/mechanism_audit.py
  mechanistic_agent/core/mechanism_moves.py
  mechanistic_agent/core/model_context.py
  mechanistic_agent/core/model_selection.py
  mechanistic_agent/core/observatory.py
  mechanistic_agent/core/preanalysis_checks.py
  mechanistic_agent/core/proton_transfer.py
  mechanistic_agent/core/provenance.py
  mechanistic_agent/core/radical_validation.py
  mechanistic_agent/core/reaction_focus.py
  mechanistic_agent/core/reaction_type_templates.py
  mechanistic_agent/core/registries.py
  mechanistic_agent/core/scratchpad.py
  mechanistic_agent/core/spectators.py
  mechanistic_agent/core/subagents.py
  mechanistic_agent/core/tool_executor.py
  mechanistic_agent/core/types.py
  mechanistic_agent/core/validators.py
  mechanistic_agent/decisions/__init__.py
  mechanistic_agent/decisions/policies.py
  organometallic_chem/__init__.py
  organometallic_chem/notation.py
  organometallic_chem/organometallic_electron_count.py
  organometallic_chem/organometallic_smiles.py
  organometallic_chem/catalytic_cycle.py
  harness_versions/threaded_unified/harness.json
  training_data/reaction_type_templates.json
  skills/mechanistic/base_system/SKILL.md
  skills/mechanistic/unified_preanalysis/SKILL.md
  skills/mechanistic/unified_preanalysis/few_shot.jsonl
  skills/mechanistic/propose_mechanism_step/SKILL.md
  skills/mechanistic/propose_mechanism_step/few_shot.jsonl
  skills/mechanistic/propose_mechanism_step/models/anthropic__claude-opus-4.6/few_shot.jsonl
  skills/mechanistic/propose_mechanism_step/models/anthropic__claude-opus-4.8/few_shot.jsonl
  skills/mechanistic/propose_mechanism_step/models/anthropic__claude-opus-5.5/few_shot.jsonl
  skills/mechanistic/assess_initial_conditions/SKILL.md
  skills/mechanistic/predict_missing_reagents/SKILL.md
  skills/mechanistic/attempt_atom_mapping/SKILL.md
  skills/mechanistic/attempt_atom_mapping/models/anthropic__claude-opus-4.8/few_shot.jsonl
  skills/mechanistic/select_reaction_type/models/anthropic__claude-opus-4.6/few_shot.jsonl
  skills/mechanistic/baseline_mechanism/SKILL.md
  skills/mechanistic/bond_electron_validation/SKILL.md
  skills/mechanistic/bond_electron_validation/validator.py
  skills/mechanistic/atom_balance_validation/SKILL.md
  skills/mechanistic/atom_balance_validation/validator.py
  skills/mechanistic/state_progress_validation/SKILL.md
  skills/mechanistic/state_progress_validation/validator.py
  skills/mechanistic/metal_center_validation/__init__.py
  skills/mechanistic/metal_center_validation/SKILL.md
  skills/mechanistic/metal_center_validation/validator.py
)
for f in "${files[@]}"; do
  mkdir -p "$DST/$(dirname "$f")"
  cp "$SRC/$f" "$DST/$f"
done
```

- [ ] **Step 2: Confirm the research modules were not copied**

```bash
DST=/Users/scottreed/PycharmProjects/mechanism-predict
test ! -e "$DST/mechanistic_agent/api"
test ! -e "$DST/mechanistic_agent/scoring.py"
test ! -e "$DST/mechanistic_agent/quality_scoring.py"
test ! -e "$DST/mechanistic_agent/run_evaluator.py"
test ! -e "$DST/mechanistic_agent/core/ralph_orchestrator.py"
test ! -e "$DST/mechanistic_agent/decisions/jev.py"
test ! -e "$DST/main.py"
test -f "$DST/harness_versions/threaded_unified/harness.json"
echo "copy boundary ok"
```

Expected: `copy boundary ok`

- [ ] **Step 3: Commit the copy**

```bash
cd /Users/scottreed/PycharmProjects/mechanism-predict
git add mechanistic_agent organometallic_chem skills harness_versions training_data
git commit -m "feat: copy threaded_unified prediction runtime"
```

---

### Task 3: Fail the import-boundary test on the unedited copy

**Files:**
- Create: `tests/test_import_boundary.py`

The copied `mechanistic_agent/__init__.py` imports `.api`, and `api/__init__.py` was not copied, so this import currently fails while looking for the research app. After Task 4 it imports cleanly and does not load grading or evolution modules.

- [ ] **Step 1: Write the test**

```python
import sys


BANNED = (
    "mechanistic_agent.api",
    "mechanistic_agent.api.app",
    "mechanistic_agent.scoring",
    "mechanistic_agent.quality_scoring",
    "mechanistic_agent.quality_v2",
    "mechanistic_agent.run_evaluator",
    "mechanistic_agent.curriculum",
    "mechanistic_agent.core.ralph_orchestrator",
    "mechanistic_agent.core.overnight_ralph",
    "mechanistic_agent.core.llm_mutator",
    "mechanistic_agent.decisions.jev",
    "mechanistic_agent.core.reaction_type_jev",
)


def test_coordinator_import_stays_on_the_prediction_path():
    import mechanistic_agent.core.coordinator  # noqa: F401

    loaded = [name for name in BANNED if name in sys.modules]
    assert loaded == []
```

- [ ] **Step 2: Run it and confirm it fails**

```bash
cd /Users/scottreed/PycharmProjects/mechanism-predict
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest tests/test_import_boundary.py -v
```

Expected: FAIL. The traceback names `mechanistic_agent.api` or `ModuleNotFoundError` for the research app. A pass here means the package init was already slimmed; do not continue until you have seen the failure on the copied init.

---

### Task 4: Stop the package init from loading the research app

**Files:**
- Modify: `mechanistic_agent/__init__.py`

- [ ] **Step 1: Replace `mechanistic_agent/__init__.py` with this file**

```python
"""Batch mechanism prediction runtime.

Import ``mechanistic_agent.core.coordinator`` and ``mechanistic_agent.predict``.
This package does not load the research API.
"""

__all__: list[str] = []
```

- [ ] **Step 2: Re-run the boundary test**

```bash
cd /Users/scottreed/PycharmProjects/mechanism-predict
source .venv/bin/activate
python -m pytest tests/test_import_boundary.py -v
```

Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add mechanistic_agent/__init__.py tests/test_import_boundary.py
git commit -m "fix: keep prediction imports off the research app"
```

---

### Task 5: Remove the grader entry on the remaining-mechanism fallback

**Files:**
- Modify: `mechanistic_agent/core/baseline_runner.py`
- Test: `tests/test_import_boundary.py` (extend)

`BaselineRunner.run_case` is called from `RunCoordinator._fallback_candidate_from_remaining_mechanism`. Keep that class. `score_baseline_result` is the only function in this file that imports `scoring` and `quality_scoring`.

- [ ] **Step 1: Add this test under the existing test in `tests/test_import_boundary.py`**

```python
def test_baseline_runner_has_no_scoring_entry():
    import mechanistic_agent.core.baseline_runner as baseline

    assert hasattr(baseline, "BaselineRunner")
    assert not hasattr(baseline, "score_baseline_result")
```

- [ ] **Step 2: Run it and confirm it fails**

```bash
python -m pytest tests/test_import_boundary.py::test_baseline_runner_has_no_scoring_entry -v
```

Expected: FAIL with `assert not hasattr(baseline, "score_baseline_result")`

- [ ] **Step 3: Delete `score_baseline_result`**

Delete the function that starts at `def score_baseline_result` and runs to the end of `mechanistic_agent/core/baseline_runner.py`. Leave `BaselineRunner` and `run_case` in place. The file should end at the `except` block inside `run_case` (the `return { ..., "error": str(exc) }` dict).

- [ ] **Step 4: Re-run both boundary tests**

```bash
python -m pytest tests/test_import_boundary.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add mechanistic_agent/core/baseline_runner.py tests/test_import_boundary.py
git commit -m "fix: drop baseline scoring from the prediction fallback"
```

---

### Task 6: Refuse Ralph inside the copied coordinator

**Files:**
- Modify: `mechanistic_agent/core/coordinator.py` (the block in `_execute_run_inner` that imports `RalphOrchestrator`)
- Test: `tests/test_import_boundary.py` (extend)

The batch driver always sets `orchestration_mode` to `"standard"`. This edit makes a hand-built Ralph config fail in-repo instead of importing a module that was not copied.

- [ ] **Step 1: Add this test**

```python
def test_ralph_mode_fails_closed(tmp_path):
    from mechanistic_agent.core.coordinator import RunCoordinator
    from mechanistic_agent.core.db import RunStore

    store = RunStore(tmp_path / "mechanistic.db")
    run_id = store.create_run(
        mode="unverified",
        input_payload={"starting_materials": ["CCO"], "products": ["CC=O"]},
        config={
            "model": "agent-bridge",
            "orchestration_mode": "ralph",
            "harness_name": "threaded_unified",
            "step_models": {},
            "step_reasoning": {},
            "optional_llm_tools": [],
        },
        prompt_bundle_hash="",
        skill_bundle_hash="",
    )
    import threading

    RunCoordinator(store).execute_run(run_id, threading.Event())
    row = store.get_run_row(run_id)
    assert row["status"] == "failed"
    events = store.list_events(run_id, after_seq=0, limit=20)
    reasons = [event["payload"].get("reason") for event in events if event["event_type"] == "run_failed"]
    assert reasons == ["ralph_not_in_prediction_repo"]
```

`RunStore.create_run` and `RunConfig` parsing must accept this minimal config. If `execute_run` raises before the Ralph branch because a required config key is missing, add that key to the `config` dict in the test with the same default `_create_run_internal` uses (`functional_groups_enabled: True`, `max_runtime_seconds: 1800`, `coordination_topology: "centralized_mas"`, `api_keys: {}`) and re-run. Do not catch the exception inside the test.

- [ ] **Step 2: Run it and confirm it fails**

```bash
python -m pytest tests/test_import_boundary.py::test_ralph_mode_fails_closed -v
```

Expected: FAIL with `ModuleNotFoundError: mechanistic_agent.core.ralph_orchestrator` (or an assertion on status, if the import is wrapped).

- [ ] **Step 3: Replace the Ralph branch**

In `_execute_run_inner`, replace the whole `if state.run_config.orchestration_mode == "ralph" ... return` block (it starts with the comment `Ralph mode is an outer orchestration loop` and ends at the `return` after `ralph_uncaught_exception`) with:

```python
        if (
            state.run_config.orchestration_mode == "ralph"
            and not state.run_config.ralph_parent_run_id
        ):
            self.store.set_run_status(run_id, "failed")
            self.store.append_event(
                run_id,
                "run_failed",
                {"reason": "ralph_not_in_prediction_repo"},
            )
            return
```

- [ ] **Step 4: Re-run the boundary file**

```bash
python -m pytest tests/test_import_boundary.py -v
```

Expected: PASS. `rg ralph_orchestrator mechanistic_agent` prints no matches.

- [ ] **Step 5: Commit**

```bash
git add mechanistic_agent/core/coordinator.py tests/test_import_boundary.py
git commit -m "fix: fail closed when a run asks for Ralph"
```

---

### Task 7: Write the prediction record without scores

**Files:**
- Create: `mechanistic_agent/predict.py` (record helpers only in this task; `main` lands in Task 8)
- Create: `tests/test_prediction_record.py`

- [ ] **Step 1: Write the failing test**

```python
def test_record_is_the_accepted_path_only():
    from mechanistic_agent.predict import prediction_record

    events = [
        {
            "seq": 1,
            "event_type": "mechanism_step_accepted",
            "payload": {
                "step_index": 1,
                "acceptance_kind": "validated",
                "reaction_smirks": "[C:1]>>[C:1]",
                "electron_pushes": [],
                "current_state": ["CCO"],
                "resulting_state": ["CC=O"],
                "balance_flag": None,
            },
        },
        {
            "seq": 2,
            "event_type": "mechanism_step_accepted",
            "payload": {
                "step_index": 2,
                "acceptance_kind": "validated",
                "reaction_smirks": "later",
                "current_state": ["CC=O"],
                "resulting_state": ["C=O"],
            },
        },
        {
            "seq": 3,
            "event_type": "mechanism_step_accepted",
            "payload": {
                "step_index": 1,
                "acceptance_kind": "backtrack_alternative",
                "reaction_smirks": "kept",
                "current_state": ["CCO"],
                "resulting_state": ["CCO"],
            },
        },
        {"seq": 4, "event_type": "run_completed", "payload": {"reason": "target_products_reached"}},
    ]

    class _Store:
        def get_run_row(self, run_id):
            assert run_id == "run-1"
            return {"status": "completed"}

        def list_events(self, run_id, *, after_seq, limit):
            return [event for event in events if event["seq"] > after_seq][:limit]

    record = prediction_record(_Store(), "run-1", case_id="rxn-1", model="agent-bridge")
    assert record["id"] == "rxn-1"
    assert record["status"] == "completed"
    assert record["harness"] == "threaded_unified"
    assert [step["reaction_smirks"] for step in record["steps"]] == ["kept"]
    assert record["final_state"] == ["CCO"]
    assert record["stop_reason"] == "target_products_reached"
    assert "score" not in record
    assert "quality" not in record
    assert "passed" not in record
```

The backtrack at step 1 drops the later step. That is `chosen_path_from_events`.

- [ ] **Step 2: Run it and confirm it fails**

```bash
python -m pytest tests/test_prediction_record.py -v
```

Expected: FAIL with `ModuleNotFoundError: mechanistic_agent.predict`

- [ ] **Step 3: Write the record helpers in `mechanistic_agent/predict.py`**

```python
"""Run threaded_unified predictions for a JSON list of reactions."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from mechanistic_agent.core.mechanism_audit import chosen_path_from_events
from mechanistic_agent.core.types import PRIMARY_HARNESS


def all_events(store: Any, run_id: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    after_seq = 0
    while True:
        batch = store.list_events(run_id, after_seq=after_seq, limit=500)
        if not batch:
            break
        events.extend(batch)
        after_seq = int(batch[-1]["seq"])
        if len(batch) < 500:
            break
    return events


def prediction_record(store: Any, run_id: str, *, case_id: str, model: str) -> Dict[str, Any]:
    row = store.get_run_row(run_id) or {}
    events = all_events(store, run_id)
    path = chosen_path_from_events(events)
    stop_reason = None
    for event in reversed(events):
        if event.get("event_type") in {"run_failed", "run_paused", "run_completed", "run_stopped"}:
            payload = event.get("payload") if isinstance(event.get("payload"), Mapping) else {}
            stop_reason = payload.get("reason") or event.get("event_type")
            break
    final_state = list(path[-1].get("resulting_state") or []) if path else []
    return {
        "id": case_id,
        "run_id": run_id,
        "status": str(row.get("status") or ""),
        "model": model,
        "harness": PRIMARY_HARNESS,
        "steps": [
            {
                "step_index": step.get("step_index"),
                "acceptance_kind": step.get("acceptance_kind"),
                "reaction_smirks": step.get("reaction_smirks"),
                "electron_pushes": list(step.get("electron_pushes") or []),
                "current_state": list(step.get("current_state") or []),
                "resulting_state": list(step.get("resulting_state") or []),
                "balance_flag": step.get("balance_flag"),
            }
            for step in path
        ],
        "final_state": final_state,
        "stop_reason": stop_reason,
    }
```

- [ ] **Step 4: Re-run the record test**

```bash
python -m pytest tests/test_prediction_record.py tests/test_import_boundary.py -v
```

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add mechanistic_agent/predict.py tests/test_prediction_record.py
git commit -m "feat: record the accepted mechanism path"
```

---

### Task 8: Batch driver

**Files:**
- Modify: `mechanistic_agent/predict.py`
- Create: `examples/reactions.example.json`
- Test: `tests/test_prediction_record.py` (extend)

One process, one SQLite file, one reaction at a time. `RunStore` holds a write lock; parallel reactions need a later design and are outside this plan.

The run config matches `_create_run_internal` in `mechanistic_agent/api/app.py` for an unverified `threaded_unified` run: products visible, topology `centralized_mas`, balance and retry left for the harness (`max_steps` omitted so a transition-metal catalyst still raises the cap to 22), `orchestration_mode` fixed to `standard`. `example_id` stays empty so a case id cannot hit `reaction_type_templates.json` example mappings. The case id is stored as `runtime_trace_label`.

- [ ] **Step 1: Add a load test**

```python
def test_load_reactions_requires_id_and_smiles(tmp_path):
    from mechanistic_agent.predict import load_reactions

    path = tmp_path / "reactions.json"
    path.write_text(
        '[{"id": "a", "starting_materials": ["CCO"], "products": ["CC=O"], "catalysts": ["[Pd]"]},'
        ' {"starting_materials": ["C"]}]',
        encoding="utf-8",
    )
    try:
        load_reactions(path)
    except ValueError as exc:
        assert "id" in str(exc)
    else:
        raise AssertionError("expected ValueError")
```

Then fix the fixture so a valid file loads. Add a second test:

```python
def test_load_reactions_reads_a_valid_file(tmp_path):
    from mechanistic_agent.predict import load_reactions

    path = tmp_path / "reactions.json"
    path.write_text(
        '[{"id": "a", "starting_materials": ["CCO"], "products": ["CC=O"]}]',
        encoding="utf-8",
    )
    rows = load_reactions(path)
    assert rows == [
        {"id": "a", "starting_materials": ["CCO"], "products": ["CC=O"], "catalysts": []}
    ]
```

- [ ] **Step 2: Run the new tests and confirm they fail**

```bash
python -m pytest tests/test_prediction_record.py -v
```

Expected: FAIL with `ImportError: cannot import name 'load_reactions'`

- [ ] **Step 3: Append the driver to `mechanistic_agent/predict.py`**

```python
import argparse
import os

from mechanistic_agent.core.coordinator import RunCoordinator
from mechanistic_agent.core.db import RunStore, merge_declared_catalysts
from mechanistic_agent.core.model_selection import select_step_models
from mechanistic_agent.core.registries import RegistrySet
from mechanistic_agent.core.types import DEFAULT_MAX_RUNTIME_SECONDS
from mechanistic_agent.data_paths import repo_root
from mechanistic_agent.model_registry import (
    resolve_model_key,
    to_internal_reasoning_level,
    to_public_reasoning_level,
)


def load_reactions(path: Path) -> List[Dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("reactions file must be a non-empty JSON list")
    rows: List[Dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            raise ValueError(f"reaction {index} must be an object")
        case_id = str(item.get("id") or "").strip()
        starting = [str(s).strip() for s in item.get("starting_materials") or [] if str(s).strip()]
        products = [str(s).strip() for s in item.get("products") or [] if str(s).strip()]
        catalysts = [str(s).strip() for s in item.get("catalysts") or [] if str(s).strip()]
        if not case_id:
            raise ValueError(f"reaction {index} is missing id")
        if not starting or not products:
            raise ValueError(f"reaction {case_id} needs starting_materials and products")
        rows.append(
            {
                "id": case_id,
                "starting_materials": starting,
                "products": products,
                "catalysts": catalysts,
            }
        )
    return rows


def create_prediction_run(
    store: RunStore,
    base: Path,
    *,
    case: Mapping[str, Any],
    model: str,
    thinking_level: Optional[str],
) -> str:
    optional = ["attempt_atom_mapping", "predict_missing_reagents"]
    public = to_public_reasoning_level(thinking_level) if thinking_level else None
    plan = select_step_models(
        model_name=model,
        thinking_level=public,
        functional_groups_enabled=True,
        intermediate_prediction_enabled=True,
        optional_llm_tools=optional,
    )
    registry = RegistrySet(base)
    selected = plan.step_models.get("mechanism_synthesis") or model
    hashes = registry.bundle_hashes(model_name=selected)
    declared = list(case.get("catalysts") or [])
    starting = merge_declared_catalysts(list(case["starting_materials"]), declared)
    run_id = store.create_run(
        mode="unverified",
        input_payload={
            "starting_materials": starting,
            "products": list(case["products"]),
            "example_id": None,
            "temperature_celsius": 25.0,
            "ph": None,
            **({"catalysts": declared} if declared else {}),
        },
        prompt_bundle_hash=hashes.get("prompt_bundle_hash", ""),
        skill_bundle_hash=hashes.get("skill_bundle_hash", ""),
        memory_bundle_hash="",
        harness_bundle_hash=hashes.get("harness_bundle_hash", ""),
        config={
            "model": selected,
            "model_name": selected,
            "model_family": plan.family,
            "thinking_level": public,
            "reasoning_level": to_internal_reasoning_level(public) if public else None,
            "step_models": plan.step_models,
            "step_reasoning": plan.step_reasoning,
            "api_keys": {},
            "optional_llm_tools": optional,
            "functional_groups_enabled": True,
            "intermediate_prediction_enabled": True,
            "model_plan_notes": plan.notes,
            "max_runtime_seconds": DEFAULT_MAX_RUNTIME_SECONDS,
            "max_reproposals_per_step": 4,
            "reproposal_on_repeat_failure": True,
            "candidate_rescue_enabled": True,
            "step_mapping_enabled": True,
            "arrow_push_annotation_enabled": True,
            "adaptive_harness_mode": "off",
            "dbe_policy": "soft",
            "chemistry_backend": "auto",
            "chemistry_backend_parity": False,
            "rdkit_cli_command": "rdkit_cli",
            "rdkit_cli_timeout_seconds": 5.0,
            "reaction_template_policy": "auto",
            "reaction_template_confidence_threshold": 0.65,
            "reaction_template_margin_threshold": 0.10,
            "orchestration_mode": "standard",
            "harness_name": PRIMARY_HARNESS,
            "harness_config_path": None,
            "coordination_topology": "centralized_mas",
            "example_id": None,
            "dry_run": False,
            "hide_products": False,
            "runtime_trace_label": case["id"],
        },
    )
    registry.bind_run_prompts(store, run_id, model_name=selected, step_names=plan.step_models)
    store.append_event(
        run_id,
        "run_created",
        {"mode": "unverified", "case_id": case["id"], "harness_name": PRIMARY_HARNESS, "model": selected},
    )
    return run_id


def execute_case(
    store: RunStore,
    base: Path,
    *,
    case: Mapping[str, Any],
    model: str,
    thinking_level: Optional[str],
) -> Dict[str, Any]:
    resolved = resolve_model_key(model)
    run_id = create_prediction_run(
        store,
        base,
        case=case,
        model=resolved,
        thinking_level=thinking_level,
    )
    RunCoordinator(store).execute_run(run_id, threading.Event())
    return prediction_record(store, run_id, case_id=str(case["id"]), model=resolved)


def run_batch(
    reactions_path: Path,
    *,
    model: str,
    thinking_level: Optional[str],
    out_dir: Path,
    db_path: Path,
) -> List[Dict[str, Any]]:
    cases = load_reactions(reactions_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = RunStore(db_path)
    base = repo_root()
    records: List[Dict[str, Any]] = []
    for case in cases:
        record = execute_case(
            store,
            base,
            case=case,
            model=model,
            thinking_level=thinking_level,
        )
        target = out_dir / f"{case['id']}.json"
        target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        records.append(record)
        print(f"{case['id']}\t{record['status']}\tsteps={len(record['steps'])}", flush=True)
    return records


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Predict mechanisms for a JSON reaction list.")
    parser.add_argument("reactions", type=Path)
    parser.add_argument("--model", required=True, help="Catalog id, including agent-bridge.")
    parser.add_argument("--thinking-level", choices=("low", "high"), default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args(argv)
    db_path = args.db or (args.out / "mechanistic.db")
    os.environ.setdefault("MECHANISTIC_PROJECT_ROOT", str(repo_root()))
    run_batch(
        args.reactions,
        model=args.model,
        thinking_level=args.thinking_level,
        out_dir=args.out,
        db_path=db_path,
    )


if __name__ == "__main__":
    main()
```

`repo_root()` resolves to the new repo root because `data_paths.py` walks parents of the file, then honors `MECHANISTIC_PROJECT_ROOT`. Setting that env var keeps harness and taxonomy lookups on this checkout even when the process was started elsewhere. If a sibling `../wiggum-data` directory exists, `data_paths.data_root` would put traces there; pass `--db` under `--out` (the default) so the batch SQLite stays with the predictions. Scratchpads follow the db path via `data_root_for_db`.

- [ ] **Step 4: Write `examples/reactions.example.json`**

```json
[
  {
    "id": "ethanol-oxidation",
    "starting_materials": ["CCO"],
    "products": ["CC=O"],
    "catalysts": []
  }
]
```

- [ ] **Step 5: Re-run the fast tests**

```bash
python -m pytest tests/test_prediction_record.py tests/test_import_boundary.py -v
```

Expected: PASS

- [ ] **Step 6: Confirm the harness loads**

```bash
python -c "from mechanistic_agent.core.registries import HarnessRegistry; from pathlib import Path; h=HarnessRegistry(Path('harness_versions')).load('threaded_unified'); assert h.name=='threaded_unified'; print(h.name)"
```

Expected: `threaded_unified`

- [ ] **Step 7: Commit**

```bash
git add mechanistic_agent/predict.py tests/test_prediction_record.py examples/reactions.example.json
git commit -m "feat: batch threaded_unified predictions"
```

---

### Task 9: One live reaction, only when an agent is available

This task is the end-to-end check. Skip it when no API key and no bridge directory are configured. The pytest suite in Tasks 3–8 is the gate for the repo.

- [ ] **Step 1: Run the example with the agent you actually have**

Hosted model:

```bash
cd /Users/scottreed/PycharmProjects/mechanism-predict
source .venv/bin/activate
export OPENROUTER_API_KEY=...   # or OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY
python -m mechanistic_agent.predict examples/reactions.example.json \
  --model anthropic/claude-opus-4.6 \
  --thinking-level low \
  --out /tmp/mechanism-predict-smoke
```

Keyless agent: set `MECHANISTIC_AGENT_BRIDGE_DIR` to a writable directory, run a responder that writes `answer.json` for each request the bridge drops there (professor-wiggum `.claude/skills/bridge-responder/SKILL.md` describes that exchange), and pass `--model agent-bridge`.

- [ ] **Step 2: Read the output**

```bash
python -c "import json; p=json.load(open('/tmp/mechanism-predict-smoke/ethanol-oxidation.json')); assert 'score' not in p and 'quality' not in p; print(p['status'], len(p['steps']), p['harness'])"
```

Expected: a status of `completed`, `failed`, or `paused`, a step count, and `threaded_unified`. A paused run is a real prediction result (the coordinator stopped for a human decision). It is not a grading result.

---

## Self-review

- Spec coverage: the batch runs `threaded_unified` through `RunCoordinator` for a caller-supplied list; the agent is any catalog id including `agent-bridge`; grading, eval, and harness mutation are absent from the import graph and from the JSON record; the reaction corpus is an input file.
- The three edits are the package init, deletion of `score_baseline_result`, and the Ralph fail-closed branch. `coordinator.py`, `tools.py`, and `db.py` are otherwise the current files.
- Jev is left out because this harness does not call it. A harness file that sets `decision_policy.reaction_type` to `jev` would raise `ModuleNotFoundError` from `ReactionTypeAgent._run_jev`. Do not add such a harness.
- `chemistry_backend` stays on `auto`. A missing `rdkit-agent` binary falls back to the Python validators already in this copy.
- Parallel workers are not part of this plan. One SQLite file, one reaction at a time.
