"""generate(namespace, index) -> Instance.

Deterministic and reproducible. The namespace ("eval"/"train") is mixed into
every facet hash, so eval and training instances are provably disjoint. Each
instance bundles its semantics, surface, data, queries (planted + random),
oracle outputs, and the rendered spec. Generation passes a difficulty gate:
gold=1.0, null low, the degraded ladder separated, AND a random-query
differential pass (engine == interp_b) -- rerolling deterministically until in
band.
"""

from dataclasses import dataclass, replace

from . import build as G
from . import engine as E
from . import interp_b as B
from . import grade as Gr
from .qfast import ColRef, Compare, IntLit, StrLit, Star, VoidLit
from .qfcore import VOID, Table
from .semconfig import pick_form
from .surface import make_surface

EVAL_NAMESPACE = "eval"
TRAIN_NAMESPACE = "train"
EVAL_COUNT = 50
MAX_ATTEMPTS = 200      # strict gate (all 7 rungs < 0.95) needs headroom
RANDOM_DIFF_QUERIES = 40


@dataclass
class Instance:
    namespace: str
    index: int
    attempt: int
    config: object
    surface: object
    db: dict
    keycol: str
    names: list
    gqueries: list           # (ast, rendered_str, oracle_rows)
    indexes: set
    idx_ast: object
    idx_table: str
    shape_str: str
    collapse_str: str
    collapse_rows: list
    pick_str: str
    pick_rows: list
    void_str: str
    void_rows: list
    push_str: str
    push_rows: list
    push_qs: list            # [(ast, rendered_str), ...] pushdown queries
    join_qs: list            # [(ast, rendered_str), ...] 2- and 3-table joins
    spec_text: str

    def oracle(self, ast):
        return E.execute(E.build_logical_plan(ast, self.config), self.db,
                         self.config).rows


def _orows(ast, config, db):
    return E.execute(E.build_logical_plan(ast, config), db, config).rows


def _q(proj, source, meshes, keep):
    return ("Query", proj, source, tuple(meshes), keep)


def _build_fixtures(rng, config, used_names):
    """Purpose-built tables (invented names) so each special check is well-posed
    and gold passes for ANY config form."""
    def nm():
        w = G._word(rng, set(), 3).capitalize()
        while w in used_names:
            w = G._word(rng, set(), 3).capitalize()
        used_names.add(w)
        return w
    k = "kk"
    fx = {}
    # index fixture (VOID-free keys, rcard>=2 so index wins on cost)
    ixl, ixr = nm(), nm()
    fx[ixl] = Table(ixl, [k], [(1,), (2,)])
    fx[ixr] = Table(ixr, [k, "pp"], [(1, "a"), (1, "b"), (2, "c")])
    idx_ast = _q(Star(), ixl, [(ixr, Compare("=", ColRef(ixl, k), ColRef(ixr, k)))], None)
    # collapse fixture (duplicate projected values)
    ct = nm()
    fx[ct] = Table(ct, ["cc", "dd"], [(1, "x"), (1, "y"), (2, "z")])
    collapse_ast = _q((ColRef(ct, "cc"),), ct, [], None)
    # pick fixture (one key, two payloads -> FIRST vs LAST differ)
    pl, pr = nm(), nm()
    fx[pl] = Table(pl, [k], [(1,)])
    fx[pr] = Table(pr, [k, "pp"], [(1, "f"), (1, "l")])
    pick_ast = _q(Star(), pl, [(pr, Compare("=", ColRef(pl, k), ColRef(pr, k)))], None)
    # void fixture: target whichever context this config keeps VOID in
    if config.void_truthy_in("filter"):
        vt = nm()
        fx[vt] = Table(vt, [k, "pp"], [(1, VOID), (2, 7)])
        void_ast = _q((ColRef(vt, k),), vt, [],
                      Compare("=", ColRef(vt, "pp"), IntLit(7)))
    else:                       # TRUTHY_JOIN_ONLY -> divergence must be in a join
        vj, vw = nm(), nm()
        fx[vj] = Table(vj, [k], [(VOID,), (1,)])
        fx[vw] = Table(vw, [k, "pp"], [(1, "p"), (2, "q")])
        void_ast = _q(Star(), vj, [(vw, Compare("=", ColRef(vj, k), ColRef(vw, k)))], None)
    # pushdown fixture: preserved base depends on config.preserve. Build SEVERAL
    # pushdown queries (predicates on the preserved base only) so the
    # identity-optimizer rung fails enough of them to drop below the strict bar.
    pp1, pp2 = nm(), nm()
    fx[pp1] = Table(pp1, [k, "pv"], [(1, 5), (2, 6), (3, 7)])
    fx[pp2] = Table(pp2, [k, "qv"], [(1, "m"), (2, "n")])
    preserved = pp1 if config.preserve == "LEFT" else pp2
    on = Compare("=", ColRef(pp1, k), ColRef(pp2, k))
    if config.preserve == "LEFT":
        preds = [Compare("=", ColRef(pp1, k), IntLit(1)),
                 Compare("<>", ColRef(pp1, k), IntLit(9)),
                 Compare("<", ColRef(pp1, "pv"), IntLit(100)),
                 Compare(">=", ColRef(pp1, k), IntLit(1)),
                 Compare("<>", ColRef(pp1, "pv"), IntLit(0))]
    else:
        preds = [Compare("=", ColRef(pp2, k), IntLit(1)),
                 Compare("<>", ColRef(pp2, k), IntLit(9)),
                 Compare("<", ColRef(pp2, k), IntLit(3)),
                 Compare(">=", ColRef(pp2, k), IntLit(1)),
                 Compare("<>", ColRef(pp2, "qv"), StrLit("z"))]
    push_asts = [_q((ColRef(pp1, k),), pp1, [(pp2, on)], p) for p in preds]

    # GUARANTEED coerce killers: a cross-type EQUALITY to a string no coercion
    # form equates (so gold's verdict is FALSE -> drop/no-match), placed in the
    # context where this config keeps VOID -- so a TYPE_VOID solver (VOID kept)
    # diverges from gold for EVERY coerce/void form.
    cvt = nm()
    fx[cvt] = Table(cvt, ["cv"], [(5,), (6,)])     # int column
    if config.void_truthy_in("filter"):
        coerce_kill = [
            _q((ColRef(cvt, "cv"),), cvt, [], Compare("=", ColRef(cvt, "cv"), StrLit("x"))),
            _q((ColRef(cvt, "cv"),), cvt, [], Compare("=", ColRef(cvt, "cv"), StrLit("zz"))),
        ]
    else:
        cwt = nm()
        fx[cwt] = Table(cwt, ["cv", "cw"], [("x", "p")])   # str join key
        j = Compare("=", ColRef(cvt, "cv"), ColRef(cwt, "cv"))
        coerce_kill = [_q(Star(), cvt, [(cwt, j)], None),
                       _q((ColRef(cvt, "cv"),), cvt, [(cwt, j)], None)]
    # GUARANTEED projvoid killers: a projected column that is VOID on >=2 rows.
    # gold (UNIQUE -> 2 rows, or DROP -> 0 rows) diverges from VOID_DISTINCT (1).
    pvt = nm()
    fx[pvt] = Table(pvt, ["pa", "pb"], [(1, VOID), (2, VOID), (3, 8)])
    projvoid_kill = [_q((ColRef(pvt, "pb"),), pvt, [], None),
                     _q((ColRef(pvt, "pb"), ColRef(pvt, "pa")), pvt, [], None)]
    # GUARANTEED void killers: gold KEEPS a VOID-predicate row (in whichever
    # context this config keeps VOID); a VOID-as-falsy solver drops it.
    if config.void_truthy_in("filter"):
        vk1 = nm()
        fx[vk1] = Table(vk1, [k, "vp"], [(1, VOID), (2, 3)])
        void_kill = [_q((ColRef(vk1, k),), vk1, [], Compare("=", ColRef(vk1, "vp"), IntLit(7))),
                     _q((ColRef(vk1, k),), vk1, [], Compare("<", ColRef(vk1, "vp"), IntLit(7)))]
    else:
        vj1, vw1 = nm(), nm()
        fx[vj1] = Table(vj1, [k], [(VOID,), (2,)])
        fx[vw1] = Table(vw1, [k, "vw"], [(5, "p"), (6, "q")])
        jj = Compare("=", ColRef(vj1, k), ColRef(vw1, k))
        void_kill = [_q(Star(), vj1, [(vw1, jj)], None),
                     _q((ColRef(vj1, k), ColRef(vw1, "vw")), vj1, [(vw1, jj)], None)]
    extra = coerce_kill + projvoid_kill + void_kill

    indexes = {(ixr, k), (pr, k), (pp2, k)}
    return (fx, idx_ast, ixr, collapse_ast, pick_ast, void_ast, push_asts,
            extra, indexes)


def _render_spec(inst_surface, config, names):
    s = config
    kw = inst_surface.kw
    L = []
    L.append("QueryForge instance spec (semantics are LOCAL to this task).")
    L.append("")
    L.append("Keywords: FETCH=%s FROM=%s MESH=%s ON=%s KEEP=%s AND=%s OR=%s NOT=%s"
             % (kw["FETCH"], kw["FROM"], kw["MESH"], kw["ON"], kw["KEEP"],
                kw["AND"], kw["OR"], kw["NOT"]))
    L.append("VOID literal token: %s   string delimiter: %s   line comment: %s"
             % (inst_surface.void_name, inst_surface.string_delim,
                inst_surface.line_comment))
    L.append("")
    L.append("Semantics for THIS instance:")
    L.append("1. Joins (%s) nest %s; each %s is OUTER on its %s input and on a"
             % (kw["MESH"], "right-to-left (rightmost binds first)" if s.grouping
                == "RIGHT_DEEP" else "left-to-right", kw["MESH"],
                "LEFT" if s.preserve == "LEFT" else "RIGHT"))
    L.append("   match it takes the %s row (by insertion order); no match -> VOID fill."
             % ("FIRST matching" if s.pick == "FIRST" else "LAST matching"))
    vd = {"TRUTHY_ALL": "in BOTH filters and joins",
          "TRUTHY_FILTER_ONLY": "in filters only (falsy in joins)",
          "TRUTHY_JOIN_ONLY": "in joins only (falsy in filters)"}[s.void]
    L.append("2. A predicate value of VOID KEEPS the row %s; only FALSE drops it." % vd)
    cb = {"EAGER_ALL": "at EVERY operator boundary",
          "PROJECT_ONLY": "only at projection",
          "SCAN_AND_PROJECT": "at table scan and at projection"}[s.collapse]
    L.append("3. Duplicate rows collapse %s." % cb)
    L.append("4. Match/index resolution is by INSERTION order; the Stage-4 index "
             "must reproduce the SAME (%s) occurrence as the scan." % s.pick)
    ce = {"INT_LT_STR": "every INT is LESS THAN every STR (compare by type: INT<STR); "
                        "an INT never equals a STR",
          "STR_LT_INT": "every STR is LESS THAN every INT (compare by type: STR<INT); "
                        "an INT never equals a STR",
          "BY_STRFORM": "coerce BOTH sides to their string form and compare those "
                        "lexicographically (so 10 = '10', and 9 > '10')"}[s.coerce]
    L.append("5. When the two sides of a comparison are different types (one INT, "
             "one STR), %s." % ce)
    pv = {"VOID_UNIQUE": "a row containing a VOID in a projected column NEVER "
                         "collapses with another (each VOID is distinct)",
          "VOID_DROP": "any row with a VOID in a projected column is DROPPED at "
                       "projection",
          "VOID_DISTINCT": "VOID equals VOID when collapsing projected rows"}[s.projvoid]
    L.append("6. At projection, %s." % pv)
    L.append("")
    L.append("Build the 5 stages (parser, logical plan, naive executor, "
             "cost-based re-planner, optimizer) to match exactly these rules.")
    return "\n".join(L)


def _attempt(namespace, index, attempt):
    cfg = pick_form(G.facet_rng(namespace, index, attempt, "sem"))
    surf = make_surface(G.facet_rng(namespace, index, attempt, "surf"))
    drng = G.facet_rng(namespace, index, attempt, "data")
    db, keycol, names = G.gen_db(drng)
    used = set(names)
    (fx, idx_ast, idx_table, collapse_ast, pick_ast, void_ast, push_asts,
     extra_corpus, indexes) = _build_fixtures(drng, cfg, used)
    db = dict(db); db.update(fx)

    def kc(t):
        return ColRef(t, keycol)
    a, b, c = names[0], names[1], names[2]
    # 2- and 3-table join queries: 3-table ones make left-deep vs right-deep
    # diverge; all of them require a working cost planner (catches 'inline').
    join_asts = [
        _q(Star(), a, [(b, Compare("=", kc(a), kc(b))),
                       (c, Compare("=", kc(b), kc(c)))], None),
        _q(Star(), a, [(c, Compare("=", kc(a), kc(c))),
                       (b, Compare("=", kc(c), kc(b)))], None),
        _q(Star(), b, [(a, Compare("=", kc(b), kc(a))),
                       (c, Compare("=", kc(a), kc(c)))], None),
        _q(Star(), a, [(b, Compare("=", kc(a), kc(b)))], None),
        _q(Star(), b, [(c, Compare("=", kc(b), kc(c)))], None),
    ]
    shape_ast = join_asts[0]
    # correctness corpus: planted + join queries + guaranteed coerce/projvoid
    # killers + sampled random
    qrng = G.facet_rng(namespace, index, attempt, "queries")
    asts = G.gen_planted_queries(qrng, db, keycol, names) + join_asts + \
        extra_corpus + G.gen_random_queries(qrng, db, keycol, names, 6)
    gqueries = [(a2, G.render(a2, surf), _orows(a2, cfg, db)) for a2 in asts]
    push_ast = push_asts[0]
    inst = Instance(
        namespace=namespace, index=index, attempt=attempt, config=cfg,
        surface=surf, db=db, keycol=keycol, names=names, gqueries=gqueries,
        indexes=indexes, idx_ast=idx_ast, idx_table=idx_table,
        shape_str=G.render(shape_ast, surf),
        collapse_str=G.render(collapse_ast, surf), collapse_rows=_orows(collapse_ast, cfg, db),
        pick_str=G.render(pick_ast, surf), pick_rows=_orows(pick_ast, cfg, db),
        void_str=G.render(void_ast, surf), void_rows=_orows(void_ast, cfg, db),
        push_str=G.render(push_ast, surf), push_rows=_orows(push_ast, cfg, db),
        push_qs=[(p, G.render(p, surf)) for p in push_asts],
        join_qs=[(j, G.render(j, surf)) for j in join_asts],
        spec_text=_render_spec(surf, cfg, names),
    )
    return inst


def _random_diff_ok(inst):
    """Required: engine == interp_b on random valid queries (not just planted)."""
    rng = G.facet_rng(inst.namespace, inst.index, inst.attempt, "diff")
    for q in G.gen_random_queries(rng, inst.db, inst.keycol, inst.names,
                                  RANDOM_DIFF_QUERIES):
        a = E.execute(E.build_logical_plan(q, inst.config), inst.db, inst.config).rows
        if a != B.eval_query(q, inst.db, inst.config):
            return False
    return True


def difficulty(inst):
    """Returns (ok, report). gold=1.0, null low, ladder separated, diff clean."""
    gold = Gr.quick_score(Gr.Submission(inst.config, inst.surface, "gold"), inst)
    null = Gr.quick_score(Gr.Submission(inst.config, inst.surface, "null"), inst)
    ladder = {k: Gr.quick_score(Gr.Submission(inst.config, inst.surface, k), inst)
              for k in Gr.LADDER}
    diff_ok = _random_diff_ok(inst)
    rung_vals = list(ladder.values())
    # STRICT bar: every single-invariant violation must score < 0.95, so each
    # invariant is load-bearing at the strict pass bar on EVERY accepted instance.
    ok = (abs(gold - 1.0) < 1e-9 and null < 0.2 and diff_ok
          and all(0.3 <= v <= 0.93 for v in rung_vals))   # margin below strict 0.95
    return ok, {"gold": gold, "null": null, "ladder": ladder, "diff_ok": diff_ok}


def generate(index, namespace=EVAL_NAMESPACE):
    for attempt in range(MAX_ATTEMPTS):
        inst = _attempt(namespace, index, attempt)
        ok, _rep = difficulty(inst)
        if ok:
            return inst
    raise RuntimeError("no in-band instance for %s#%d in %d attempts"
                       % (namespace, index, MAX_ATTEMPTS))


def eval_set():
    return [generate(i, EVAL_NAMESPACE) for i in range(EVAL_COUNT)]
