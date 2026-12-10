from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("bridge_headless_responder", ROOT / "scripts" / "bridge_headless_responder.py")
hr = importlib.util.module_from_spec(_SPEC)
sys.modules["bridge_headless_responder"] = hr
_SPEC.loader.exec_module(hr)

@pytest.fixture(autouse=True)
def _a_cli_that_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    # The responder resolves the CLI before it runs; tests fake the run itself.
    monkeypatch.setenv("CLAUDE_BIN", sys.executable)


MODEL_INPUT = {
    "messages": [{"role": "user", "content": "Propose the next step."}],
    "tools": [{"type": "function", "function": {"name": "propose_step", "parameters": {"required": ["steps"]}}}],
    "tool_choice": {"type": "function", "function": {"name": "propose_step"}},
}


def test_command_always_carries_isolation_flags() -> None:
    command = hr.build_command("claude-opus-5-5", "claude")
    assert command[:2] == ["claude", "-p"]
    joined = " ".join(command)
    assert "--strict-mcp-config" in command
    assert "--restricted" in command
    assert "--no-session-persistence" in command
    assert command[command.index("--tools") + 1] == ""
    assert "--mcp-config" not in joined  # strict with no config file = no MCP servers at all


def test_answer_runs_isolated_in_empty_tmp_dir_and_sees_only_model_input(monkeypatch) -> None:
    calls: List[Dict[str, Any]] = []

    def fake_run(command, **kwargs):
        calls.append({"command": command, **kwargs, "cwd_listing": sorted(Path(kwargs["cwd"]).iterdir())})
        return SimpleNamespace(stdout='```json\n{"steps": []}\n```', stderr="", returncode=0)

    monkeypatch.delenv("RESPONDER_LOG", raising=False)
    request = {"request_id": "r1", "model_input": MODEL_INPUT, "context": {"run_id": "SECRET-RUN", "case_id": "flower_1"}}
    out = hr.answer(request, run=fake_run, sleep=lambda s: None)
    assert out["tool_calls"] == [{"name": "propose_step", "arguments": {"steps": []}}]
    (call,) = calls
    assert "--strict-mcp-config" in call["command"]
    assert call["cwd_listing"] == []
    assert "SECRET-RUN" not in call["input"] and "flower_1" not in call["input"]
    assert "Propose the next step." in call["input"]


def test_usage_limit_waits_instead_of_failing(monkeypatch) -> None:
    replies = iter(["You've hit your session limit", '{"steps": [1]}'])
    sleeps: List[float] = []
    out = hr.answer(
        {"model_input": MODEL_INPUT},
        run=lambda command, **kw: SimpleNamespace(stdout=next(replies), stderr="", returncode=0),
        sleep=sleeps.append,
    )
    assert out["tool_calls"][0]["arguments"] == {"steps": [1]}
    assert sleeps == [60]


def test_effort_is_passed_only_when_set() -> None:
    assert "--effort" not in hr.build_command("claude-opus-5-5")
    command = hr.build_command("claude-opus-5-5", "claude", "low")
    assert command[command.index("--effort") + 1] == "low"


def test_cli_that_rejects_a_flag_is_a_config_error_and_is_not_retried(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_BIN", sys.executable)  # any real binary: the fake run never executes it
    calls: List[Any] = []

    def old_cli(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="", stderr="error: unknown option '--model'\n", returncode=1)

    with pytest.raises(hr.ResponderConfigError, match="rejected the responder command"):
        hr.answer({"model_input": MODEL_INPUT}, run=old_cli, sleep=lambda s: None)
    assert len(calls) == 1, "the same command line would fail the same way"
    assert calls[0][0] == sys.executable, "the resolved CLAUDE_BIN is what runs"


def test_missing_cli_is_a_config_error(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_BIN", "/nonexistent/claude")
    with pytest.raises(hr.ResponderConfigError, match="not found"):
        hr.answer({"model_input": MODEL_INPUT}, run=lambda *a, **k: None, sleep=lambda s: None)


def test_check_reports_the_cli_and_flags_an_old_one(monkeypatch) -> None:
    monkeypatch.setenv("CLAUDE_BIN", sys.executable)

    def run(command, **kwargs):
        text = "0.2.56 (Claude Code)" if command[1] == "--version" else "Usage: claude [options]\n  -p, --print"
        return SimpleNamespace(stdout=text, stderr="", returncode=0)

    report = hr.check(run=run)
    assert report["claude_bin"] == sys.executable and report["version"].startswith("0.2.56")
    assert report["ok"] is False and "--model" in report["problems"][0]

    current = hr.check(run=lambda command, **kw: SimpleNamespace(stdout="2.1.0\n  --model <model>", stderr="", returncode=0))
    assert current["ok"] is True and current["problems"] == []
