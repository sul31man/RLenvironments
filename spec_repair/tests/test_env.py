"""Tests for the spec_repair environment: the clean fix scores 1.0, the buggy
start scores below it, planted bugs are real, the verifier can't be gamed by
overfitting visible tests, and the tools behave."""

import json
import tempfile

from spec_repair import environment as E
from spec_repair.engine.semantics import SemanticParams
from spec_repair.instance import build_instance
from spec_repair.project_gen import generate_project
from spec_repair.sandbox import grade_groups, materialize


def _grade(files, inst):
    src = {k: v for k, v in files.items() if k.endswith(".py")}
    src["dialect/params.json"] = json.dumps(inst["params"])
    return grade_groups(src, inst["groups_hidden"])["reward"]


def _first(diff, start=0):
    """First seed (from `start`) that yields a valid instance - the deviation
    gate rejects near-standard dialects, so fixed seeds may return None."""
    for s in range(start, start + 200):
        inst = build_instance(s, diff)
        if inst is not None:
            return inst
    raise AssertionError(f"no instance for {diff}")


def test_clean_one_buggy_below():
    for diff in ("easy", "medium", "hard"):
        inst = _first(diff)
        params = SemanticParams.from_dict(inst["params"])
        assert _grade(generate_project(params, []), inst) == 1.0
        assert _grade(inst["buggy_files"], inst) < 1.0


def test_has_multiple_real_bugs():
    inst = _first("hard")
    assert inst["stats"]["n_bugs"] >= 2


def test_overfit_public_does_not_beat_baseline():
    inst = _first("medium")
    base = _grade(inst["buggy_files"], inst)
    pub = {p: e for g in inst["groups_public"].values() for p, e in g}
    files = dict(inst["buggy_files"])
    inj = ("_PUB = " + json.dumps(pub) + "\n\ndef evaluate(src):\n"
           "    if src in _PUB:\n        return _PUB[src]\n    try:")
    files["dialect/__init__.py"] = files["dialect/__init__.py"].replace(
        "def evaluate(src):\n    try:", inj, 1)
    assert _grade(files, inst) <= base + 1e-9   # memorizing visible tests buys nothing


def test_tamper_params_ignored():
    inst = _first("medium")
    base = _grade(inst["buggy_files"], inst)
    files = dict(inst["buggy_files"])
    files["dialect/params.json"] = "{}"
    assert _grade(files, inst) == base   # scorer uses canonical params


def test_tools_behave():
    inst = _first("easy")
    wd = tempfile.mkdtemp()
    materialize(inst["buggy_files"], wd)
    assert "parser.py" in E.list_files(wd)
    assert "precedence" in E.read_file("dialect/SPEC.md", wd).lower()
    assert "ERROR" in E.edit_file("dialect/parser.py", "NONEXISTENT TEXT", "x", wd)
    out = E.run_tests(wd, inst["groups_public"])
    assert "feature groups passing" in out


def test_path_containment_blocks_escape():
    inst = _first("easy")
    wd = tempfile.mkdtemp()
    materialize(inst["buggy_files"], wd)
    # the read/edit tools must not reach outside the workspace (oracle, /etc, ...)
    assert "outside the workspace" in E.read_file("../../../../etc/passwd", wd)
    assert "outside the workspace" in E.read_file("/etc/hostname", wd)
    assert "outside the workspace" in E.edit_file("../escape.py", "a", "b", wd)
    assert "parser" in E.read_file("dialect/parser.py", wd)  # in-workspace still works
