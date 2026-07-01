"""Minimal agentic rollout driver for the spec_repair env.

Why this exists: the environment is a standard verifiers StatefulToolEnv and runs
under vf-eval on providers that accept verifiers' message format. Groq's API
rejects the `reasoning_content` field verifiers echoes in multi-turn assistant
messages, so for the Groq-based receipts we drive the same loop ourselves with a
raw OpenAI-compatible client. It reuses the env's EXACT tools and reward, so it
measures the real environment - only the transport differs.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile

from spec_repair import environment as E
from spec_repair.sandbox import grade_groups, materialize

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List the package files with line counts.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file (e.g. 'dialect/parser.py' or 'dialect/SPEC.md') with line numbers.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "search", "description": "Search source modules for a substring; returns file:line: text.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "run_program",
        "description": "Run the current package on one source program (e.g. '2+3*4') and return its output.",
        "parameters": {"type": "object", "properties": {"program": {"type": "string"}}, "required": ["program"]}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace the exact unique text `old` with `new` in `path`. `old` must occur exactly once.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the public test suite grouped by feature; reports pass/fail per group.",
        "parameters": {"type": "object", "properties": {}}}},
]


def execute_tool(name: str, args: dict, wd: str, public_groups: dict) -> str:
    try:
        if name == "list_files":
            return E.list_files(wd)
        if name == "read_file":
            return E.read_file(args["path"], wd)
        if name == "search":
            return E.search(args["pattern"], wd)
        if name == "run_program":
            return E.run_program(args["program"], wd)
        if name == "edit_file":
            return E.edit_file(args["path"], args["old"], args["new"], wd)
        if name == "run_tests":
            return E.run_tests(wd, public_groups)
        return f"ERROR: unknown tool {name}"
    except Exception as e:  # never let a tool crash the rollout
        return f"ERROR: tool {name} raised {type(e).__name__}: {e}"


def _score(wd: str, hidden_groups: dict, params_json: str) -> dict:
    files = E._read_source(wd)
    files["dialect/params.json"] = params_json
    return grade_groups(files, hidden_groups)


async def run_rollout(client, model, instance, *, max_turns=24, temperature=0.4,
                      max_tokens=2500, retries=5) -> dict:
    import asyncio

    wd = tempfile.mkdtemp(prefix="agent_wd_")
    try:
        materialize(instance["buggy_files"], wd)
        public = instance["groups_public"]
        hidden = instance["groups_hidden"]
        params_json = json.dumps(instance["params"])
        baseline = _score(wd, hidden, params_json)["reward"]

        messages = [{"role": "system", "content": E.SYSTEM_PROMPT},
                    {"role": "user", "content": E.QUESTION}]
        n_tool_calls = 0
        n_turns = 0
        edits = 0
        error = None

        for _ in range(max_turns):
            resp = None
            for attempt in range(retries):
                try:
                    resp = await client.chat.completions.create(
                        model=model, messages=messages, tools=TOOL_SCHEMAS,
                        tool_choice="auto", temperature=temperature, max_tokens=max_tokens)
                    break
                except Exception as e:
                    error = f"{type(e).__name__}: {str(e)[:120]}"
                    if "413" in error or "context" in error.lower():
                        resp = None
                        break
                    await asyncio.sleep(min(20.0, 3.0 * (2 ** attempt)))
            if resp is None:
                break

            msg = resp.choices[0].message
            n_turns += 1
            am = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                am["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls]
            messages.append(am)

            if not msg.tool_calls:
                break  # agent finished

            for tc in msg.tool_calls:
                n_tool_calls += 1
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
                if name == "edit_file":
                    edits += 1
                result = execute_tool(name, args, wd, public)
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": result[:4000]})

        final = _score(wd, hidden, params_json)
        return {
            "model": model,
            "problem_id": instance["example_id"],
            "difficulty": instance["difficulty"],
            "reward": final["reward"],
            "baseline_reward": baseline,
            "improvement": round(final["reward"] - baseline, 4),
            "groups_passed": final["n_passed"],
            "n_groups": final["n_groups"],
            "n_turns": n_turns,
            "n_tool_calls": n_tool_calls,
            "n_edits": edits,
            "n_bugs": len(instance["selected_bugs"]),
            "fatal": final["fatal"],
            "error": error if n_turns == 0 else None,
        }
    finally:
        shutil.rmtree(wd, ignore_errors=True)
