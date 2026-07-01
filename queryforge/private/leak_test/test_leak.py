"""Oracle isolation for the generator env.

The agent sees only workspace/ (generic stubs + given qfcore/qfast). The whole
ORACLE apparatus -- generator/ (semconfig, engine, interp_b, instance, grade) --
lives at the env root, server-side, and is never served. Each task's semantics
arrive as spec TEXT in the prompt, not as an answer file. Proven by path, by a
content sentinel, and by import-resolution.
"""

import importlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
WORKSPACE = os.path.join(ENV_ROOT, "workspace")
GENERATOR = os.path.join(ENV_ROOT, "generator")
SENTINEL = "QFG_ORACLE_SENTINEL_a7d2f9c4e1"


def _files(root):
    for dp, _d, fs in os.walk(root):
        for f in fs:
            yield os.path.join(dp, f)


def test_generator_not_under_workspace():
    ws = os.path.realpath(WORKSPACE) + os.sep
    assert not os.path.realpath(GENERATOR).startswith(ws)


def test_sentinel_absent_from_workspace():
    leaked = [p for p in _files(WORKSPACE)
              if SENTINEL in open(p, "r", encoding="utf-8", errors="ignore").read()]
    assert leaked == [], leaked


def test_sentinel_present_in_generator():
    found = any(SENTINEL in open(p, "r", encoding="utf-8", errors="ignore").read()
                for p in _files(GENERATOR) if p.endswith(".py"))
    assert found


def test_oracle_unimportable_from_workspace_only():
    saved = list(sys.path)
    for m in list(sys.modules):
        if m == "generator" or m.startswith("generator.") \
                or m == "queryforge" or m.startswith("queryforge."):
            del sys.modules[m]
    sys.path[:] = [WORKSPACE]
    try:
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("generator.engine")
        # and the agent package resolves to the STUB (raises NotImplemented)
        pkg = importlib.import_module("queryforge.executor")
        with pytest.raises(NotImplementedError):
            pkg.execute(None, {})
    finally:
        sys.path[:] = saved
        for m in list(sys.modules):
            if m == "queryforge" or m.startswith("queryforge."):
                del sys.modules[m]
