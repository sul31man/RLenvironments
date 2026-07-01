"""Progressive-fix ladder: a solution that implements a larger FRACTION of the
7 invariants must score monotonically higher (baseline < 25% < 50% < 75% < gold).

The 7 "fixes": grouping, void, collapse, coerce, projvoid (semantic, broken by
reverting to the prior form) + planner (Stage-4 cost plan) + optimizer (Stage-5).
A level "implements" some and leaves the rest at the naive prior / unbuilt.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dataclasses import replace                       # noqa: E402
from generator import instance as I, grade as Gr, engine as E  # noqa: E402

_PRIOR = {"grouping": "LEFT_DEEP", "void": "FALSY", "collapse": "BAG",
          "coerce": "TYPE_VOID", "projvoid": "VOID_DISTINCT"}


class Partial:
    """Implements the listed invariants correctly; reverts the rest to prior /
    leaves planner/optimizer unbuilt."""

    def __init__(self, config, surface, implements):
        cfg = config
        for inv, prior in _PRIOR.items():
            if inv not in implements:
                cfg = replace(cfg, **{inv: prior})
        self.c, self.s = cfg, surface
        self.has_planner = "planner" in implements
        self.has_opt = "optimizer" in implements

    def parse(self, src):
        return E.parse(src, self.s)

    def plan(self, ast):
        return E.build_logical_plan(ast, self.c)

    def execute(self, plan, db):
        return E.execute(plan, db, self.c).rows

    def run(self, plan, db, indexes):
        return (E.run(plan, db, self.c, indexes).rows if self.has_planner
                else E.execute(plan, db, self.c).rows)        # inline if no planner

    def physical_plan(self, plan, db, indexes):
        if not self.has_planner:
            raise NotImplementedError
        return E.physical_plan(plan, db, self.c, indexes)

    def build_index(self, table, col):
        return E.build_index(table, col)

    def optimize(self, plan, ast, db, indexes):
        return E.optimize(plan, ast, db, self.c, indexes) if self.has_opt else plan


LEVELS = {
    "baseline (0/7)": [],
    "25% fix (2/7)": ["grouping", "void"],
    "50% fix (4/7)": ["grouping", "void", "collapse", "coerce"],
    "75% fix (6/7)": ["grouping", "void", "collapse", "coerce", "projvoid", "planner"],
    "100% fix (7/7)": ["grouping", "void", "collapse", "coerce", "projvoid",
                       "planner", "optimizer"],
}


def main(n=12):
    import statistics as st
    insts = [I.generate(i) for i in range(n)]
    means = {}
    for name, impl in LEVELS.items():
        if name.startswith("baseline"):
            scores = [Gr.quick_score(Gr.Submission(c.config, c.surface, "null"), c)
                      for c in insts]
        else:
            scores = [Gr.quick_score(Partial(c.config, c.surface, impl), c)
                      for c in insts]
        means[name] = st.mean(scores)
    print("Progressive-fix ladder (mean score over %d instances):" % n)
    order = list(LEVELS)
    for name in order:
        print("  %-16s %.3f" % (name, means[name]))
    vals = [means[k] for k in order]
    mono = all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    print()
    print("strictly monotonic (each level > previous):", mono)
    print("100%% fix == 1.0:", abs(means[order[-1]] - 1.0) < 1e-9)
    print("25%% fix > baseline:", means[order[1]] > means[order[0]])


if __name__ == "__main__":
    main()
