"""Adapt an agent's on-disk `queryforge` package to the check interface, and
grade it against a generated instance with the same model-free quick_score used
by the difficulty gate. Used by env.py at reward time.
"""

import importlib
import sys
import types

from . import engine as E
from . import grade as Gr


class AgentSubmission:
    """Wrap an imported `queryforge` package (parser/planner/executor/costplan/
    optimizer submodules) as a grade.run_checks-compatible submission."""

    def __init__(self, pkg):
        self.pkg = pkg

    def parse(self, src):
        return self.pkg.parser.parse(src)

    def plan(self, ast):
        return self.pkg.planner.build_logical_plan(ast)

    def execute(self, plan, db):
        return self.pkg.executor.execute(plan, db)

    def run(self, plan, db, indexes):
        return self.pkg.costplan.run(plan, db, indexes)

    def physical_plan(self, plan, db, indexes):
        return self.pkg.costplan.physical_plan(plan, db, indexes)

    def build_index(self, table, col):
        return self.pkg.costplan.build_index(table, col)

    def optimize(self, plan, ast, db, indexes):
        return self.pkg.optimizer.optimize(plan, ast, db, indexes)


def import_workspace_pkg(workspace_dir):
    """Fresh import of the agent's `queryforge` package from workspace_dir."""
    if workspace_dir not in sys.path:
        sys.path.insert(0, workspace_dir)
    for m in list(sys.modules):
        if m == "queryforge" or m.startswith("queryforge."):
            del sys.modules[m]
    pkg = importlib.import_module("queryforge")
    for sub in ("parser", "planner", "executor", "costplan", "optimizer"):
        importlib.import_module("queryforge." + sub)
    return pkg


def grade_workspace(workspace_dir, instance):
    pkg = import_workspace_pkg(workspace_dir)
    sub = AgentSubmission(pkg)
    res = Gr.run_checks(sub, instance)
    return Gr.quick_score(sub, instance), res


# ---- proof helper: an engine-backed "agent package" (gold) ----------------
def engine_agent_pkg(config, surface):
    """Build an in-memory package that delegates to the parameterized engine --
    a perfect agent for `config`. Used to prove the adapter path scores 1.0."""
    pkg = types.SimpleNamespace()
    pkg.parser = types.SimpleNamespace(parse=lambda src: E.parse(src, surface))
    pkg.planner = types.SimpleNamespace(
        build_logical_plan=lambda ast: E.build_logical_plan(ast, config))
    pkg.executor = types.SimpleNamespace(
        execute=lambda plan, db: E.execute(plan, db, config).rows)
    pkg.costplan = types.SimpleNamespace(
        build_index=lambda t, c: E.build_index(t, c),
        physical_plan=lambda plan, db, idx=None: E.physical_plan(plan, db, config, idx),
        run=lambda plan, db, idx=None: E.run(plan, db, config, idx).rows)
    pkg.optimizer = types.SimpleNamespace(
        optimize=lambda plan, ast, db, idx=None: E.optimize(plan, ast, db, config, idx))
    return pkg
