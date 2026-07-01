"""verifiers integration: a long-horizon, tool-using debugging environment.

The agent is dropped into a per-rollout copy of a buggy `dialect/` package and
must fix it so the hidden, grouped test suite passes. Tools operate on the
rollout's working directory (injected via update_tool_args). Reward is the
fraction of hidden feature groups passing at the end - read from ground truth in
a clean checkout, never from anything the agent claims.
"""

from __future__ import annotations

import json
import os
import re
import tempfile

# verifiers/datasets are an optional extra: the tool functions, the grader, and
# the whole soundness/difficulty proof are pure stdlib. Only the verifiers wrapper
# (SpecRepairEnv / load_environment) needs them, so guard the import - this lets
# `verify.sh` and the unit tests run dep-free on a clean machine.
try:
    import verifiers as vf
    from datasets import Dataset
    _Base = vf.StatefulToolEnv
except Exception:  # pragma: no cover - optional extra not installed
    vf = None
    Dataset = None
    _Base = object

from .instance import SOURCE_FILES, build_instance
from .sandbox import grade_groups, materialize, run_programs

WORKROOT = tempfile.mkdtemp(prefix="spec_repair_work_")
DIFFS = ("easy", "medium", "hard")
MAX_READ_CHARS = 12000

SYSTEM_PROMPT = """\
You are a software engineer fixing bugs in a small Python package.

The package `dialect/` implements an interpreter for a custom expression
language whose exact rules are in `dialect/SPEC.md`. Its source modules are:
  dialect/lexer.py      tokenizer
  dialect/parser.py     precedence-climbing parser
  dialect/evaluator.py  evaluates the parsed expression (most logic lives here)
  dialect/errors.py     error types and the nil sentinel
  dialect/__init__.py   wiring
Several bugs are spread across these modules. Fix them so the tests pass.

Tools: list_files, read_file, search, run_program, run_tests, edit_file.
Recommended loop: run_tests to see failing groups; read SPEC.md and the relevant
module; form a hypothesis; edit_file; run_tests again to confirm.

How to succeed:
- ALWAYS read a file before editing it. For edit_file, copy the EXACT text
  (including indentation) into `old` - the edit fails if `old` is not found
  verbatim, so paste real lines you saw in read_file, not what you assume.
- Fix the ROOT CAUSE in the source to match SPEC.md. Do not special-case the
  specific programs in the test output - grading uses held-out programs.
- Make one change, then run_tests. If a group that was passing now FAILS, your
  edit introduced a regression - fix or revert it.
- Keep going while groups still fail and you have hypotheses; do not give up
  early. You finish by replying with no tool call once run_tests shows all
  groups passing (or you have genuinely exhausted your ideas).
"""


# --------------------------------------------------------------------------
# helpers (operate on a rollout working directory)
# --------------------------------------------------------------------------

def _dialect_dir(workdir: str) -> str:
    return os.path.join(workdir, "dialect")


def _read_source(workdir: str) -> dict[str, str]:
    """The gradeable source files from the working dir (py modules only)."""
    files = {}
    dd = _dialect_dir(workdir)
    for rel in SOURCE_FILES:
        p = os.path.join(workdir, rel)
        if os.path.isfile(p):
            with open(p) as f:
                files[rel] = f.read()
    return files


def _current_files(workdir: str) -> dict[str, str]:
    """Everything needed to run the package as it currently stands."""
    files = _read_source(workdir)
    pj = os.path.join(workdir, "dialect", "params.json")
    if os.path.isfile(pj):
        with open(pj) as f:
            files["dialect/params.json"] = f.read()
    return files


# --------------------------------------------------------------------------
# tools (the `workdir` / `public_groups` args are injected, hidden from agent)
# --------------------------------------------------------------------------

def list_files(workdir: str) -> str:
    """List the files in the package with their line counts."""
    dd = _dialect_dir(workdir)
    out = []
    for name in sorted(os.listdir(dd)):
        p = os.path.join(dd, name)
        try:
            with open(p) as f:
                n = sum(1 for _ in f)
            out.append(f"dialect/{name}  ({n} lines)")
        except (UnicodeDecodeError, IsADirectoryError):
            out.append(f"dialect/{name}")
    return "\n".join(out)


def _safe_path(path: str, workdir: str) -> str | None:
    """Resolve `path` under the workspace; return the absolute path only if it
    stays inside the workspace. Blocks `..` escapes and absolute paths, so the
    file tools cannot read/edit the oracle, generator, or anything outside the
    task workspace."""
    base = os.path.realpath(workdir)
    full = os.path.realpath(os.path.join(base, path))
    if full == base or full.startswith(base + os.sep):
        return full
    return None


def read_file(path: str, workdir: str) -> str:
    """Read a file (e.g. 'dialect/parser.py' or 'dialect/SPEC.md'). Returns the
    contents with 1-based line numbers."""
    full = _safe_path(path, workdir)
    if full is None:
        return f"ERROR: path {path!r} is outside the workspace (blocked)."
    if not os.path.isfile(full):
        return f"ERROR: no such file: {path}"
    with open(full) as f:
        text = f.read()
    truncated = ""
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS]
        truncated = "\n... (truncated)"
    lines = text.split("\n")
    return "\n".join(f"{i:4d}  {ln}" for i, ln in enumerate(lines, 1)) + truncated


def search(pattern: str, workdir: str) -> str:
    """Search the source modules for a substring; returns matching file:line: text."""
    dd = _dialect_dir(workdir)
    hits = []
    for name in sorted(os.listdir(dd)):
        if not name.endswith(".py"):
            continue
        with open(os.path.join(dd, name)) as f:
            for i, ln in enumerate(f, 1):
                if pattern in ln:
                    hits.append(f"dialect/{name}:{i}: {ln.rstrip()}")
    return "\n".join(hits) if hits else f"(no matches for {pattern!r})"


def run_program(program: str, workdir: str) -> str:
    """Run the CURRENT package on one source program (e.g. '2+3*4') and return
    what its evaluate() produces - useful for probing behavior."""
    res = run_programs(_current_files(workdir), [program])
    if res["fatal"]:
        return f"IMPORT ERROR: {res['fatal']['detail']}"
    out = res["outputs"][0]
    return f"{program}  ->  {out!r}"


def edit_file(path: str, old: str, new: str, workdir: str) -> str:
    """Replace the exact unique text `old` with `new` in `path`. `old` must occur
    exactly once - read the file and copy the text precisely."""
    full = _safe_path(path, workdir)
    if full is None:
        return f"ERROR: path {path!r} is outside the workspace (blocked)."
    if not os.path.isfile(full):
        return f"ERROR: no such file: {path}"
    with open(full) as f:
        src = f.read()
    count = src.count(old)
    if count == 0:
        return ("ERROR: `old` text not found. Read the file and copy the exact "
                "text (including indentation).")
    if count > 1:
        return f"ERROR: `old` text occurs {count} times; include more context to make it unique."
    with open(full, "w") as f:
        f.write(src.replace(old, new, 1))
    return f"OK: edited {path}"


def run_tests(workdir: str, public_groups: dict) -> str:
    """Run the (public) test suite, grouped by feature, and report pass/fail per
    group with a few failing examples."""
    files = _current_files(workdir)
    flat, spans = [], {}
    for feat, tests in public_groups.items():
        s = len(flat)
        flat.extend(p for p, _ in tests)
        spans[feat] = (s, len(flat))
    res = run_programs(files, flat)
    if res["fatal"]:
        return (f"IMPORT ERROR: {res['fatal']['detail']}\n"
                "The package does not import - every test fails until this is fixed.")
    outs = res["outputs"]
    lines, n_groups_pass = [], 0
    for feat, tests in public_groups.items():
        s, e = spans[feat]
        exp = [x for _, x in tests]
        got = outs[s:e]
        npass = sum(g == x for g, x in zip(got, exp))
        ok = npass == len(exp)
        n_groups_pass += ok
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {feat}: {npass}/{len(exp)} programs pass")
        if not ok:
            shown = 0
            for (p, _), g, x in zip(tests, got, exp):
                if g != x and shown < 3:
                    lines.append(f"      {p}  ->  got {g!r}   expected {x!r}")
                    shown += 1
    header = f"{n_groups_pass}/{len(public_groups)} feature groups passing\n"
    return header + "\n".join(lines)


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------

class SpecRepairEnv(_Base):
    def __init__(self, **kwargs):
        super().__init__(tools=[], **kwargs)
        self.add_tool(list_files, args_to_skip=["workdir"])
        self.add_tool(read_file, args_to_skip=["workdir"])
        self.add_tool(search, args_to_skip=["workdir"])
        self.add_tool(run_program, args_to_skip=["workdir"])
        self.add_tool(edit_file, args_to_skip=["workdir"])
        self.add_tool(run_tests, args_to_skip=["workdir", "public_groups"])

    async def setup_state(self, state: vf.State) -> None:
        await super().setup_state(state)
        inst = json.loads(state["info"]["instance_json"])
        wd = tempfile.mkdtemp(prefix="wd_", dir=WORKROOT)
        materialize(inst["buggy_files"], wd)
        state["workdir"] = wd
        state["public_groups"] = inst["groups_public"]
        state["hidden_groups"] = inst["groups_hidden"]
        state["params_json"] = json.dumps(inst["params"])

    def update_tool_args(self, tool_name, tool_args, messages, state, **kwargs) -> dict:
        args = dict(tool_args)
        args["workdir"] = state["workdir"]
        if tool_name == "run_tests":
            args["public_groups"] = state["public_groups"]
        return args


def repair_reward(state) -> float:
    """Fraction of HIDDEN feature groups passing, scored in a clean checkout
    (agent edits to params.json / tests are ignored)."""
    files = _read_source(state["workdir"])
    files["dialect/params.json"] = state["params_json"]   # canonical, not agent's
    g = grade_groups(files, state["hidden_groups"])
    return float(g["reward"])


# --------------------------------------------------------------------------
# dataset + load_environment
# --------------------------------------------------------------------------

QUESTION = ("The `dialect/` package has several bugs. Investigate with the tools, "
            "read dialect/SPEC.md, and fix the source so all test groups pass. "
            "Start by running the tests.")


def _build_rows(start_seed: int, n_per_diff: int) -> list[dict]:
    rows = []
    for diff in DIFFS:
        made = 0
        seed = start_seed
        while made < n_per_diff:
            inst = build_instance(seed, diff)
            seed += 1
            if inst is None:
                continue
            rows.append({
                "question": QUESTION,
                "answer": inst["example_id"],
                "info": {"instance_json": json.dumps(inst)},
            })
            made += 1
    return rows


def _to_dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_list(rows)


def load_environment(
    n_train_per_difficulty: int = 6,
    n_eval_per_difficulty: int = 4,
    max_turns: int = 40,
    **kwargs,
) -> "vf.Environment":
    if vf is None:
        raise RuntimeError(
            "the verifiers integration needs the optional extra: "
            'pip install -e ".[verifiers]"')
    train = _to_dataset(_build_rows(0, n_train_per_difficulty))
    eval_ = _to_dataset(_build_rows(1_000_000, n_eval_per_difficulty))
    rubric = vf.Rubric(funcs=[repair_reward], weights=[1.0])
    return SpecRepairEnv(
        dataset=train,
        eval_dataset=eval_,
        system_prompt=SYSTEM_PROMPT,
        rubric=rubric,
        max_turns=max_turns,
        **kwargs,
    )
