"""``CreateRunRequest.zero_data_retention``: every provider call of the run is restricted to
OpenRouter's zero-data-retention endpoints, and any other route is refused before it is contacted."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("fastapi")

from mechanistic_agent import llm  # noqa: E402
from mechanistic_agent.core import model_context  # noqa: E402
from mechanistic_agent.core.types import RunState  # noqa: E402
from tests.fast.test_embedded_runtime import SN2_REQUEST, _Proposer, _runtime  # noqa: E402

OPUS = "anthropic/claude-opus-5.5"
JEV = "typesafe/jev-1.13"
POLICY = {"zdr": True, "data_collection": "deny", "allow_fallbacks": False}


@pytest.fixture(autouse=True)
def _clean_context():
    model_context.clear_run_context()
    yield
    model_context.clear_run_context()


@pytest.fixture
def sent(monkeypatch) -> List[Dict[str, Any]]:
    """Requests that reached the OpenAI SDK client, which rejects unknown keywords as the real one does."""
    calls: List[Dict[str, Any]] = []

    def create(*, model, messages, timeout=None, tools=None, tool_choice=None, max_tokens=None, extra_body=None):
        calls.append({"model": model, "extra_body": extra_body})
        message = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "OpenAI", lambda **_: client)
    for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(key, "test")
    return calls


def _context(zdr: bool) -> None:
    model_context.set_run_context(step_models={}, step_reasoning={}, active_model=OPUS, zero_data_retention=zdr)


@pytest.mark.parametrize("kwargs", [
    None,
    {"max_tokens": 10},
    {"thinking": {"type": "adaptive"}},  # unknown to the SDK: takes the extra_body retry
    {"extra_body": {"provider": {"zdr": False, "order": ["x"]}}},
    {"extra_body": {"a": 1}, "thinking": {"type": "adaptive"}},
])
def test_openrouter_requests_carry_the_policy(sent, kwargs) -> None:
    _context(True)
    llm.get_chat_model(OPUS, model_kwargs=kwargs).invoke([{"role": "user", "content": "x"}])
    (call,) = sent
    assert {k: call["extra_body"]["provider"][k] for k in POLICY} == POLICY


def test_ordinary_requests_are_unchanged(sent) -> None:
    _context(False)
    llm.get_chat_model(OPUS).invoke([{"role": "user", "content": "x"}])
    assert sent[0]["extra_body"] is None


@pytest.mark.parametrize("model", ["gpt-5.5", "gemini-3-pro", "claude-opus-4-7"])
def test_other_routes_are_refused(sent, model) -> None:
    _context(True)
    with pytest.raises(llm.ZeroDataRetentionError):
        llm.get_chat_model(model)
    assert sent == []


def test_jev_decisions_carry_the_policy(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    payloads: List[Dict[str, Any]] = []

    def transport(_url, _headers, payload, _timeout):
        payloads.append(payload)
        return 200, json.dumps({"answers": {"q": {"type": "noul", "noul": 0.9}}})

    for zdr in (True, False):
        _context(zdr)
        assert llm.get_decision_model(JEV, transport=transport).noul("state", "q", "Is it?").ok
    assert payloads[0]["provider"] == {"zdr": True}
    assert "provider" not in payloads[1]


def test_the_policy_follows_work_into_a_thread_pool() -> None:
    _context(True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(model_context.zero_data_retention).result() is False
        assert pool.submit(model_context.carry_zero_data_retention(model_context.zero_data_retention)).result() is True
        # The pool thread is reused, so nothing may stay behind on it.
        assert pool.submit(model_context.zero_data_retention).result() is False


@pytest.mark.parametrize("topology", ["sas", "centralized_mas", "independent_mas", "decentralized_mas"])
@pytest.mark.parametrize("zdr", [True, False])
def test_a_run_applies_its_setting_to_every_proposal(tmp_path: Path, topology: str, zdr: bool) -> None:
    seen: List[bool] = []

    class Proposer(_Proposer):
        def run(self, state: RunState, **kw: Any):
            seen.append(model_context.zero_data_retention())
            return super().run(state, **kw)

    rt = _runtime(tmp_path, [])
    rt.coordinator.intermediate_agent = Proposer()  # type: ignore[assignment]
    run_id = rt.create_run(dict(SN2_REQUEST, zero_data_retention=zdr, coordination_topology=topology))
    rt.execute(run_id)
    assert seen and set(seen) == {zdr}
    assert model_context.zero_data_retention() is False
