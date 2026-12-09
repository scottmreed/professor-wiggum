#!/usr/bin/env python3
"""``bridge-serve --command`` responder: answer one agent-bridge request with a blind headless ``claude -p``.

    python main.py bridge-serve --command "python scripts/bridge_headless_responder.py"

Reads the request JSON on stdin, renders ONLY ``model_input`` (messages + tool schema; never the
envelope's ``context``) and prints ``{"tool_calls":[{"name":..., "arguments":{...}}]}`` on stdout.

Isolation is fixed in code, not left to whoever launches it (``HEADLESS_ISOLATION_FLAGS``):
``--tools ""`` turns off every built-in tool (no Read/Grep/Bash/WebSearch/WebFetch),
``--restricted`` ignores user, project and local settings files (hooks, plugins, permissions),
``--strict-mcp-config`` with no ``--mcp-config`` loads no MCP server (user or project),
``--no-session-persistence`` keeps nothing between calls, and the process runs in a fresh empty
temporary directory. Nothing the model could use to look up a reference mechanism is reachable.

Environment: ``RESPONDER_MODEL`` (default ``claude-opus-5-5``), ``CLAUDE_BIN`` (the CLI to run; without
it the first ``claude`` on ``PATH``, which may be an old install: set it, and check with ``--check``),
``RESPONDER_LOG`` (optional JSONL of per-call timings), ``RESPONDER_TIMEOUT`` (seconds, default 900),
``RESPONDER_EFFORT`` (``--effort`` level; match the run's ``--thinking-level``).

    python scripts/bridge_headless_responder.py --check    # which CLI, its version, exit 78 if unusable

A CLI that cannot run the command at all (missing, or one that rejects a flag such as ``--model``)
is a configuration error, not a bad answer: the responder exits ``EXIT_CONFIG`` (78) at once and
``bridge-serve`` writes the error response without retrying.
The headless CLI shares the account's usage window; on a usage-limit reply it waits for the reset
instead of failing the run. Prefer in-session blind subagents (``.claude/skills/bridge-responder``);
use this only when the user has asked for a headless responder.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge_responder import render_prompt, tool_spec  # noqa: E402

HEADLESS_ISOLATION_FLAGS: Tuple[str, ...] = (
    "--tools", "", "--restricted", "--strict-mcp-config", "--no-session-persistence",
)
LIMIT_MARKERS = ("session limit", "usage limit")
# The CLI itself refused the command line: an old or wrong binary, never a model reply.
CONFIG_ERROR_MARKERS = ("unknown option", "unknown argument", "unrecognized option", "command not found")
EXIT_CONFIG = 78  # sysexits EX_CONFIG; bridge-serve does not retry it


class ResponderConfigError(RuntimeError):
    """The configured CLI cannot run the responder command (missing, or it rejects a flag)."""


def resolve_claude_bin() -> str:
    """``CLAUDE_BIN`` when set, else the first ``claude`` on ``PATH``, as an absolute path."""
    configured = os.environ.get("CLAUDE_BIN", "").strip()
    resolved = shutil.which(configured or "claude")
    if not resolved:
        raise ResponderConfigError(
            f"Claude CLI not found ({configured or 'claude on PATH'}); set CLAUDE_BIN to a current Claude Code CLI"
        )
    return resolved


def check(*, run=subprocess.run) -> Dict[str, Any]:
    """Which CLI the responder would run and whether it can: ``{"claude_bin", "version", "ok", "problems"}``."""
    claude_bin = resolve_claude_bin()
    problems: List[str] = []
    version = ""
    try:
        version = (run([claude_bin, "--version"], capture_output=True, text=True, timeout=30).stdout or "").strip()
        usage = run([claude_bin, "--help"], capture_output=True, text=True, timeout=30)
        usage_text = f"{usage.stdout}\n{usage.stderr}"
        if "--model" not in usage_text:
            problems.append("its --help does not list --model (an old CLI?)")
    except (OSError, subprocess.SubprocessError) as exc:
        problems.append(f"it does not run: {exc}")
    return {"claude_bin": claude_bin, "version": version, "ok": not problems, "problems": problems}
MAX_ATTEMPTS = 3
MAX_LIMIT_WAITS = 420  # one per minute: up to 7 h for the usage window to reset

PREAMBLE = (
    "You are the model behind a chemistry-mechanism harness. Below is the exact request the harness "
    "sent you, followed by the tool you must call. Answer from your own knowledge. Respond with ONLY a "
    "single JSON object that is the arguments for the `{name}` tool, conforming to its schema. "
    "No prose, no code fences.\n\n"
)


def build_command(model: str, claude_bin: str = "claude", effort: str = "") -> List[str]:
    """``effort`` (low/medium/high/...) sets the thinking effort; record the same level on the run
    with ``--thinking-level`` so harness and baseline rows compare at equal thinking."""
    command = [claude_bin, "-p", "--model", model, "--output-format", "text", *HEADLESS_ISOLATION_FLAGS]
    if effort:
        command += ["--effort", effort]
    return command


def build_prompt(model_input: Dict[str, Any]) -> Tuple[str, str]:
    name, _required = tool_spec(model_input)
    name = str(name or "")
    return name, PREAMBLE.format(name=name) + render_prompt(model_input)


def extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def answer(request: Dict[str, Any], *, run=subprocess.run, sleep=time.sleep) -> Dict[str, Any]:
    name, prompt = build_prompt(request["model_input"])
    claude_bin = resolve_claude_bin()
    command = build_command(
        os.environ.get("RESPONDER_MODEL", "claude-opus-5-5"),
        claude_bin,
        os.environ.get("RESPONDER_EFFORT", ""),
    )
    timeout = float(os.environ.get("RESPONDER_TIMEOUT", "900"))
    log = os.environ.get("RESPONDER_LOG")
    last_err = ""
    attempt = limit_waits = 0
    while attempt < MAX_ATTEMPTS:
        started = time.time()
        with tempfile.TemporaryDirectory(prefix="bridge-headless-") as cwd:
            try:
                proc = run(command, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
            except FileNotFoundError as exc:
                raise ResponderConfigError(f"{claude_bin} cannot be run: {exc}") from exc
        try:
            arguments = extract_json(proc.stdout)
        except ValueError as exc:
            last_err = f"{exc}; stdout={proc.stdout[:300]!r} stderr={proc.stderr[:300]!r}"
            if any(marker in (proc.stderr or "").lower() for marker in CONFIG_ERROR_MARKERS):
                # Retrying the same command line cannot help.
                raise ResponderConfigError(
                    f"{claude_bin} rejected the responder command ({(proc.stderr or '').strip()[:200]}); "
                    "set CLAUDE_BIN to a current Claude Code CLI"
                ) from exc
            if any(marker in proc.stdout for marker in LIMIT_MARKERS) and limit_waits < MAX_LIMIT_WAITS:
                limit_waits += 1
                sleep(60)
                continue
            attempt += 1
            continue
        if log:
            with open(log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"request_id": request.get("request_id"), "tool": name, "attempt": attempt,
                                     "secs": round(time.time() - started, 1), "prompt_chars": len(prompt),
                                     "claude_bin": claude_bin}) + "\n")
        return {"tool_calls": [{"name": name, "arguments": arguments}], "content": ""}
    raise RuntimeError(f"responder failed: {last_err}")


def main() -> int:
    try:
        if "--check" in sys.argv[1:]:
            report = check()
            print(json.dumps(report))
            return 0 if report["ok"] else EXIT_CONFIG
        print(json.dumps(answer(json.load(sys.stdin))))
    except ResponderConfigError as exc:
        sys.stderr.write(f"responder misconfigured: {exc}\n")
        return EXIT_CONFIG
    except RuntimeError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
