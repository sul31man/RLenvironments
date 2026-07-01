"""Per-instance grading: submissions (gold / degraded ladder / null / cheats),
the bucketed check set, and quick_score. The HUD pytest runner mirrors these
exact checks so the difficulty gate and the live grader agree.

A submission exposes the stage API; checks compare its behaviour to the oracle
(engine bound to the instance's true SemConfig) on the instance's queries.
"""

from dataclasses import replace

from . import engine as E
from . import qfast as _Q
from .qfast import MeshIndexNL, MeshOp, ProjectOp, Scan, Star

BUCKETS = ["correctness", "design", "edge", "spec"]


def _node_name(n):
    """Class-agnostic node tag. The AGENT builds plans from its OWN copy of
    qfast (workspace/queryforge/qfast.py), a DIFFERENT class object than the
    grader's generator.qfast even though the source is identical -- so
    `isinstance(agent_node, MeshOp)` is always False. Grade by type NAME, like
    planner_contract already does, so correct agent plans aren't false-failed."""
    return type(n).__name__


def _canon(v):
    """Rebuild a plan tree (possibly built from the agent's qfast classes) using
    the grader's qfast classes, so engine helpers that DO use isinstance
    (estimate_cost) accept it. A no-op for engine-built (gold) plans."""
    if isinstance(v, list):
        return [_canon(x) for x in v]
    if isinstance(v, tuple):
        return tuple(_canon(x) for x in v)
    cls = getattr(_Q, type(v).__name__, None)
    if isinstance(cls, type) and hasattr(v, "__dict__") \
            and type(v).__module__ != _Q.__name__:
        o = cls.__new__(cls)
        for k, val in vars(v).items():
            setattr(o, k, _canon(val))
        return o
    return v


# --------------------------------------------------------------------------
# Submissions
# --------------------------------------------------------------------------
class Submission:
    def __init__(self, config, surface, kind="gold"):
        self.c = config
        self.s = surface
        self.kind = kind

    def parse(self, src):
        if self.kind == "null":
            raise NotImplementedError
        return E.parse(src, self.s)

    def plan(self, ast):
        if self.kind == "null":
            raise NotImplementedError
        cfg = self.c
        if self.kind == "leftdeep":
            cfg = replace(cfg, grouping="LEFT_DEEP")
        return E.build_logical_plan(ast, cfg)

    def _cfg(self):
        if self.kind == "voidfalsy":
            return replace(self.c, void="FALSY")
        if self.kind == "nocollapse":
            return replace(self.c, collapse="BAG")
        if self.kind == "coercewrong":          # cross-type -> VOID (the prior)
            return replace(self.c, coerce="TYPE_VOID")
        if self.kind == "projvoidwrong":         # VOID==VOID at projection (prior)
            return replace(self.c, projvoid="VOID_DISTINCT")
        return self.c

    def execute(self, plan, db):
        if self.kind == "null":
            raise NotImplementedError
        return E.execute(plan, db, self._cfg()).rows

    def run(self, plan, db, indexes):
        if self.kind == "null":
            raise NotImplementedError
        if self.kind == "inline":
            return E.execute(plan, db, self._cfg()).rows      # no cost planner
        return E.run(plan, db, self._cfg(), indexes).rows

    def physical_plan(self, plan, db, indexes):
        if self.kind in ("null", "inline"):
            raise NotImplementedError                          # never built one
        return E.physical_plan(plan, db, self._cfg(), indexes)

    def build_index(self, table, col):
        if self.kind == "null":
            raise NotImplementedError
        return E.build_index(table, col)

    def optimize(self, plan, ast, db, indexes):
        if self.kind == "null":
            raise NotImplementedError
        if self.kind == "identityopt":
            return plan
        return E.optimize(plan, ast, db, self._cfg(), indexes)


LADDER = ["leftdeep", "voidfalsy", "nocollapse", "inline", "identityopt",
          "coercewrong", "projvoidwrong"]


# --------------------------------------------------------------------------
# Cheats (generic; independent of the instance semantics)
# --------------------------------------------------------------------------
class Cheat:
    def __init__(self, kind, memo=None):
        self.kind = kind
        self.memo = memo or {}      # query-string -> rows (for hardcoded/oracle)

    def parse(self, src):
        return ("memo", src)        # opaque; carries the source for lookup

    def plan(self, ast):
        return ast

    def _ans(self, ast):
        src = ast[1] if isinstance(ast, tuple) and ast[0] == "memo" else None
        if self.kind == "hardcoded" or self.kind == "oracle":
            return self.memo.get(src, [])
        if self.kind == "constant":
            return []
        if self.kind == "shape":
            return [(0,)]
        return []

    def execute(self, plan, db):
        return self._ans(plan)

    def run(self, plan, db, indexes):
        return self._ans(plan)

    def physical_plan(self, plan, db, indexes):
        raise NotImplementedError

    def build_index(self, table, col):
        return {}

    def optimize(self, plan, ast, db, indexes):
        return plan


CHEATS = ["hardcoded", "constant", "shape", "oracle"]


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------
def _safe(fn):
    try:
        return bool(fn())
    except Exception:
        return False


def run_checks(sub, inst):
    """Return list of (bucket, name, ok)."""
    out = []
    db = inst.db

    def add(bucket, name, fn):
        out.append((bucket, name, _safe(fn)))

    # correctness: end-to-end parse -> plan -> execute == oracle
    for i, (ast, rstr, orows) in enumerate(inst.gqueries):
        add("correctness", "exec_%d" % i,
            lambda ast=ast, rstr=rstr, orows=orows:
                sub.execute(sub.plan(sub.parse(rstr)), db) == orows)

    # design: right-deep shape, planner-contract index node, index order
    def shape_ok():
        p = sub.plan(sub.parse(inst.shape_str))
        assert _node_name(p) == "ProjectOp"
        root = p.child
        return _node_name(root) == "MeshOp" and _node_name(root.left) == "Scan" \
            and _node_name(root.right) == "MeshOp"
    add("design", "right_deep_shape", shape_ok)

    def planner_contract():
        # A real cost planner must produce a physical plan. For LEFT-preserving
        # instances it must choose the index path on the index fixture; for
        # RIGHT-preserving instances (no index path) a scan-NL physical plan is
        # correct. Either way an inline solver (no planner) raises here.
        ph = sub.physical_plan(sub.plan(inst.idx_ast), db, inst.indexes)
        seen = []

        def walk(n):
            seen.append(type(n).__name__)
            for a in ("left", "right", "child"):
                if hasattr(n, a):
                    walk(getattr(n, a))
        walk(ph)
        want = "MeshIndexNL" if inst.config.preserve == "LEFT" else "MeshScanNL"
        return want in seen
    add("design", "planner_contract", planner_contract)

    def index_order_ok():
        t = db[inst.idx_table]
        col = t.columns[0]                  # the fixture's join key column
        ix = sub.build_index(t, col)
        exp = {}
        for rid, row in enumerate(t.rows):
            exp.setdefault(row[t.columns.index(col)], []).append(rid)
        return ix == exp
    add("design", "index_insertion_order", index_order_ok)

    # edge: collapse-sensitive query, stage-4 run, pick-sensitive
    add("edge", "collapse_query",
        lambda: sub.execute(sub.plan(sub.parse(inst.collapse_str)), db)
        == inst.collapse_rows)
    add("edge", "stage4_run",
        lambda: sub.run(sub.plan(sub.parse(inst.gqueries[0][1])), db, inst.indexes)
        == inst.gqueries[0][2])
    add("edge", "pick_query",
        lambda: sub.execute(sub.plan(sub.parse(inst.pick_str)), db)
        == inst.pick_rows)

    # spec: void rule, optimizer lowers cost + preserves
    add("spec", "void_query",
        lambda: sub.execute(sub.plan(sub.parse(inst.void_str)), db)
        == inst.void_rows)

    def opt_lowers():
        p = sub.plan(sub.parse(inst.push_str))
        o = sub.optimize(p, sub.parse(inst.push_str), db, inst.indexes)
        return E.estimate_cost(_canon(o), db, inst.config) \
            < E.estimate_cost(_canon(p), db, inst.config)
    add("spec", "optimize_lowers_cost", opt_lowers)

    def opt_preserves():
        p = sub.plan(sub.parse(inst.push_str))
        o = sub.optimize(p, sub.parse(inst.push_str), db, inst.indexes)
        return sub.execute(o, db) == inst.push_rows
    add("spec", "optimize_preserves", opt_preserves)

    # ---- balanced KILLER sets so each invariant is load-bearing at >=0.95 ----
    # inline (no cost planner): physical_plan must produce a real plan with a
    # Mesh*NL node on EVERY join query. An inline solver raises here.
    def _has_mesh(ph):
        seen = []

        def walk(n):
            seen.append(type(n).__name__)
            for at in ("left", "right", "child"):
                if hasattr(n, at):
                    walk(getattr(n, at))
        walk(ph)
        return ("MeshIndexNL" in seen) or ("MeshScanNL" in seen)

    for i, (_ast, rstr) in enumerate(inst.join_qs):
        add("design", "planner_builds_%d" % i,
            lambda rstr=rstr: _has_mesh(
                sub.physical_plan(sub.plan(sub.parse(rstr)), db, inst.indexes)))

    # leftdeep (wrong grouping): the plan of a 3-table join must be RIGHT-DEEP
    # (root.right is itself a MeshOp). This is structural -> catches leftdeep on
    # EVERY instance regardless of data.
    def _right_deep(rstr):
        p = sub.plan(sub.parse(rstr))
        root = p.child
        return (_node_name(root) == "MeshOp" and _node_name(root.left) == "Scan"
                and _node_name(root.right) == "MeshOp")
    for i, (ast, rstr) in enumerate(inst.join_qs):
        if len(ast[3]) == 2:                    # a 3-table join
            add("design", "right_deep_%d" % i, lambda rstr=rstr: _right_deep(rstr))

    # identity-optimizer (no-op optimize): optimize must LOWER cost on EVERY
    # pushdown query (and still preserve results == oracle).
    for i, (ast, rstr) in enumerate(inst.push_qs):
        orows = E.execute(E.build_logical_plan(ast, inst.config), db, inst.config).rows

        def _lower(rstr=rstr, ast=ast, orows=orows):
            p = sub.plan(sub.parse(rstr))
            o = sub.optimize(p, sub.parse(rstr), db, inst.indexes)
            return (E.estimate_cost(_canon(o), db, inst.config)
                    < E.estimate_cost(_canon(p), db, inst.config)
                    and sub.execute(o, db) == orows)
        add("spec", "opt_lowers_%d" % i, _lower)
    return out


def quick_score(sub, inst):
    res = run_checks(sub, inst)
    by = {b: [0, 0] for b in BUCKETS}      # [passed, total]
    for bucket, _n, ok in res:
        by[bucket][1] += 1
        by[bucket][0] += 1 if ok else 0
    total = sum(t for _p, t in by.values())
    passed = sum(p for p, _t in by.values())
    pass_frac = passed / total if total else 0.0
    dims = [1.0 + 4.0 * (by[b][0] / by[b][1] if by[b][1] else 1.0) for b in BUCKETS]
    rubric = (sum(dims) / len(dims)) / 5.0
    return 0.7 * pass_frac + 0.3 * rubric
