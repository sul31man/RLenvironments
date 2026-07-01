"""HUD environment for spec_repair.

Runs the spec_repair long-horizon debugging task on HUD (hud.ai). The agent gets
a sandboxed shell over a workspace that contains a buggy `dialect/` package plus
a public `run_tests.py` it can run for feedback. The reward is the SAME sound
grader the verifiers env uses: the fraction of HIDDEN feature groups passing,
computed in the env process (never written to the workspace) against the agent's
final source - so memorizing the public tests, editing them, or claiming success
all score the do-nothing baseline.

Local check (no cloud):  python hud_selfcheck.py
Run locally on HUD:      hud eval tasks.py claude-haiku-4-5 --gateway
Deploy to HUD:           hud deploy   (uses Dockerfile.hud) - see README.md
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from hud.environment import Environment

from spec_repair.instance import SOURCE_FILES, build_instance
from spec_repair.sandbox import grade_groups, materialize

# A fresh workspace per process keeps concurrent local rollouts from sharing a
# directory. On the deployed image one rollout runs per container, so a fixed
# path (SPEC_REPAIR_WORKSPACE=/app/workspace) is set in Dockerfile.hud.
_ws = os.environ.get("SPEC_REPAIR_WORKSPACE")
ROOT = Path(_ws).resolve() if _ws else Path(tempfile.mkdtemp(prefix="spec-repair-ws-"))

env = Environment(name="spec-repair", version="0.1.0")
env.workspace(ROOT, track_files=True)

PROMPT = """\
The `dialect/` package implements an interpreter for a custom expression language
specified in `dialect/SPEC.md`. It has several bugs across its modules
(lexer.py, parser.py, evaluator.py). Fix the source so the tests pass.

Use the shell:
- `python run_tests.py` runs the test suite, grouped by feature, and shows which
  groups fail with examples (got vs expected). Run it first.
- read `dialect/SPEC.md` for the exact intended semantics, and read the modules.
- edit the source files to fix the ROOT CAUSE (do not special-case the specific
  programs in the test output - grading uses held-out programs).
- after each change, re-run `python run_tests.py`; watch for regressions (a group
  that was passing now failing).

You are done when all feature groups pass.
"""


def _build(seed: int, difficulty: str) -> dict:
    """First valid instance at/after `seed` (build_instance skips some seeds)."""
    s = seed
    for _ in range(200):
        inst = build_instance(s, difficulty)
        if inst is not None:
            return inst
        s += 1
    raise RuntimeError(f"no instance for difficulty={difficulty} near seed={seed}")


def _run_tests_script(public_groups: dict) -> str:
    """A standalone (no spec_repair import) public-test runner seeded into the
    workspace so the agent can get feedback without seeing the hidden tests."""
    blob = json.dumps(public_groups)
    return (
        "import json, sys\n"
        "try:\n"
        "    import dialect\n"
        "except Exception as e:\n"
        "    print('IMPORT ERROR:', type(e).__name__, e); sys.exit(1)\n"
        f"PUBLIC = json.loads(r'''{blob}''')\n"
        "groups_pass = 0\n"
        "for feat, tests in PUBLIC.items():\n"
        "    npass = 0; fails = []\n"
        "    for prog, exp in tests:\n"
        "        try: got = dialect.evaluate(prog)\n"
        "        except Exception as e: got = '<crash:%s>' % type(e).__name__\n"
        "        if got == exp: npass += 1\n"
        "        elif len(fails) < 3: fails.append((prog, got, exp))\n"
        "    ok = npass == len(tests); groups_pass += ok\n"
        "    print(('[PASS] ' if ok else '[FAIL] ') + f'{feat}: {npass}/{len(tests)}')\n"
        "    for prog, got, exp in fails:\n"
        "        print(f'    {prog} -> got {got!r} expected {exp!r}')\n"
        "print(f'{groups_pass}/{len(PUBLIC)} feature groups passing')\n"
    )


def seed_workspace(root: Path, instance: dict) -> None:
    """Reset the workspace and write the buggy package + public test runner."""
    root.mkdir(parents=True, exist_ok=True)
    for child in root.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    materialize(instance["buggy_files"], str(root))
    (root / "run_tests.py").write_text(_run_tests_script(instance["groups_public"]))


def grade_workspace(root: Path, instance: dict) -> float:
    """Grade the agent's final source on the HIDDEN groups, clean-checkout style:
    take the agent's .py modules but the canonical params.json."""
    files = {}
    for rel in SOURCE_FILES:
        p = root / rel
        if p.is_file():
            files[rel] = p.read_text()
    files["dialect/params.json"] = json.dumps(instance["params"])
    return grade_groups(files, instance["groups_hidden"])["reward"]


@env.template(id="repair", description="Debug a buggy interpreter package so its tests pass.")
async def repair(seed: int = 0, difficulty: str = "medium"):
    instance = _build(seed, difficulty)
    seed_workspace(ROOT, instance)
    _answer = yield PROMPT
    # reward is read from ground truth (the workspace files), not from `_answer`
    yield grade_workspace(ROOT, instance)


if __name__ == "__main__":
    env.run()
