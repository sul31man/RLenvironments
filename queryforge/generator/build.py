"""Seeded construction of an instance's data, queries, and surface rendering.

Deterministic from (namespace, index, attempt). Produces:
  * a small db of invented tables with planted duplicates + VOIDs,
  * adversary-planted divergence queries (one per active axis),
  * a batch of RANDOM valid queries (independent fuzz for the differential),
  * a renderer from canonical query-AST to instance Surface text.
"""

import hashlib
from random import Random

from .qfcore import VOID, Table
from .qfast import (
    And, ColRef, Compare, IntLit, Or, Star, StrLit, VoidLit,
)

_WORDS_CONS = "bdfgklmnprstvz"
_WORDS_VOW = "aeiou"


def facet_rng(namespace, index, attempt, facet):
    h = hashlib.blake2b(
        ("%s|%d|%d|%s" % (namespace, index, attempt, facet)).encode("ascii"),
        digest_size=8).digest()
    return Random(int.from_bytes(h, "big"))


def _word(rng, used, syll=2):
    for _ in range(200):
        w = "".join(rng.choice(_WORDS_CONS) + rng.choice(_WORDS_VOW)
                    for _ in range(syll))
        if w not in used:
            used.add(w); return w
    raise RuntimeError("word pool exhausted")


# --------------------------------------------------------------------------
# Data: tables sharing a key column, with planted duplicates and VOIDs.
# --------------------------------------------------------------------------
def gen_db(rng):
    used = set()
    keycol = _word(rng, used)
    n_tables = rng.choice([3, 4])
    names = [_word(rng, used).capitalize() for _ in range(n_tables)]
    db = {}
    for nm in names:
        n_pay = rng.choice([1, 2])
        paycols = [_word(rng, used) for _ in range(n_pay)]
        cols = [keycol] + paycols
        n_rows = rng.choice([3, 4, 5])
        rows = []
        for _ in range(n_rows):
            kv = rng.choice([1, 2, 3, VOID]) if rng.random() < 0.25 else \
                rng.choice([1, 2, 3])
            row = [kv]
            for pc in paycols:
                if rng.random() < 0.18:
                    row.append(VOID)
                elif rng.random() < 0.5:
                    row.append(rng.choice([10, 20, 30, 40]))
                else:
                    row.append(rng.choice(["a", "b", "c"]))
            rows.append(tuple(row))
        # plant a duplicate row to make collapse observable
        if rows and rng.random() < 0.7:
            rows.insert(rng.randrange(len(rows) + 1), rows[0])
        db[nm] = Table(nm, cols, rows)
    return db, keycol, names


# --------------------------------------------------------------------------
# Queries.
# --------------------------------------------------------------------------
def _q(proj, source, meshes, keep):
    return ("Query", proj, source, tuple(meshes), keep)


def _lit(rng):
    r = rng.random()
    if r < 0.2:
        return VoidLit()
    if r < 0.6:
        return IntLit(rng.choice([1, 2, 3, 10, 20, 30, 40]))
    return StrLit(rng.choice(["a", "b", "c"]))


def _pred_over(rng, cols):
    """A random predicate over available (table,col) pairs."""
    def atom():
        t, c = rng.choice(cols)
        ref = ColRef(t, c) if rng.random() < 0.7 else ColRef(None, c)
        op = rng.choice(["=", "<>", "<", ">", "<=", ">="])
        return Compare(op, ref, _lit(rng))
    p = atom()
    if rng.random() < 0.35:
        p = (And if rng.random() < 0.5 else Or)(p, atom())
    if rng.random() < 0.2:
        from .qfast import Not
        p = Not(p)
    return p


def gen_random_query(rng, db, keycol, names):
    k = rng.choice([1, 2, 3])
    chosen = rng.sample(names, min(k, len(names)))
    source = chosen[0]
    meshes = []
    for i, tbl in enumerate(chosen[1:], start=1):
        # chain ADJACENT tables so a right-deep inner join has both key columns
        prev = chosen[i - 1]
        on = Compare("=", ColRef(prev, keycol), ColRef(tbl, keycol))
        meshes.append((tbl, on))
    # available columns for projection / keep
    cols = []
    for nm in chosen:
        for c in db[nm].columns:
            cols.append((nm, c))
    if rng.random() < 0.45:
        proj = Star()
    else:
        m = rng.randint(1, min(3, len(cols)))
        proj = tuple(ColRef(t, c) if rng.random() < 0.6 else ColRef(None, c)
                     for (t, c) in rng.sample(cols, m))
    keep = _pred_over(rng, cols) if rng.random() < 0.6 else None
    return _q(proj, source, meshes, keep)


def gen_random_queries(rng, db, keycol, names, n):
    return [gen_random_query(rng, db, keycol, names) for _ in range(n)]


def gen_planted_queries(rng, db, keycol, names):
    """One query per active axis, designed so config-vs-prior diverge.

    These are correctness anchors; the differential test ALSO fuzzes random
    queries (which catch interactions the planter did not anticipate)."""
    out = []
    a, b = names[0], names[1]
    c = names[2] if len(names) > 2 else names[0]
    ka, kb, kc = (a, keycol), (b, keycol), (c, keycol)
    # grouping/preserve/pick: a 2-mesh chain
    out.append(_q(Star(), a, [(b, Compare("=", ColRef(*ka), ColRef(*kb))),
                              (c, Compare("=", ColRef(*kb), ColRef(*kc)))], None))
    # void rule in filter
    pay_a = [col for col in db[a].columns if col != keycol][0]
    out.append(_q((ColRef(a, keycol),), a, [],
                  Compare("=", ColRef(a, pay_a), IntLit(10))))
    # void rule in join key
    out.append(_q(Star(), a, [(b, Compare("=", ColRef(*ka), ColRef(*kb)))], None))
    # collapse via projecting a single column
    out.append(_q((ColRef(a, keycol),), a, [], None))
    # coerce: cross-type compares (a payload column vs int/str literals). The
    # generated payload columns mix int and str cells, so these exercise the
    # coercion rule; a TYPE_VOID solver yields VOID and diverges.
    out.append(_q((ColRef(a, pay_a),), a, [],
                  Compare("<", ColRef(a, pay_a), IntLit(25))))
    out.append(_q((ColRef(a, pay_a),), a, [],
                  Compare("=", ColRef(a, pay_a), StrLit("b"))))
    # projvoid: an outer join produces VOID-filled rows; projecting them makes
    # the VOID-folding rule observable (DROP / UNIQUE / DISTINCT differ).
    out.append(_q(Star(), a, [(b, Compare("=", ColRef(*ka), ColRef(*kb)))], None))
    pay_b = [col for col in db[b].columns if col != keycol][0]
    out.append(_q((ColRef(a, keycol), ColRef(b, pay_b)), a,
                  [(b, Compare("=", ColRef(*ka), ColRef(*kb)))], None))
    return out


# --------------------------------------------------------------------------
# Render a canonical query-AST to the instance's Surface text.
# --------------------------------------------------------------------------
def render(query, surface):
    _q0, proj, source, meshes, keep = query
    kw = surface.kw

    def term(t):
        if isinstance(t, ColRef):
            return ("%s.%s" % (t.table, t.name)) if t.table else t.name
        if isinstance(t, IntLit):
            return str(t.value)
        if isinstance(t, StrLit):
            d = surface.string_delim
            return d + t.value.replace(d, d + d) + d
        if isinstance(t, VoidLit):
            return surface.void_name
        raise ValueError("term")

    def pred(p):
        from .qfast import Not
        if isinstance(p, Compare):
            return "%s %s %s" % (term(p.left), p.op, term(p.right))
        if isinstance(p, And):
            return "(%s %s %s)" % (pred(p.left), kw["AND"], pred(p.right))
        if isinstance(p, Or):
            return "(%s %s %s)" % (pred(p.left), kw["OR"], pred(p.right))
        if isinstance(p, Not):
            return "%s %s" % (kw["NOT"], pred(p.operand))
        raise ValueError("pred")

    if isinstance(proj, Star):
        ps = "*"
    else:
        ps = ", ".join(term(c) for c in proj)
    s = "%s %s %s %s" % (kw["FETCH"], ps, kw["FROM"], source)
    for tbl, on in meshes:
        s += " %s %s %s %s" % (kw["MESH"], tbl, kw["ON"], pred(on))
    if keep is not None:
        s += " %s %s" % (kw["KEEP"], pred(keep))
    return s
