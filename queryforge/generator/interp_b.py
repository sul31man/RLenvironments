"""interp_B: an INDEPENDENT interpreter of the same SemConfig semantics.

Deliberately different implementation from engine.py so a shared bug cannot hide:
  * rows are dicts keyed by (table, col) instead of positional tuples,
  * join nesting is re-derived here (catches grouping bugs),
  * 3-valued logic, match-pick, collapse and the VOID rule are re-coded.
Output is converted to tuples in the SAME canonical column order as engine so the
two can be compared row-for-row by the differential property test.

Column ORDER is structural (left++right, scan = table columns) and intentionally
shared; only VALUES/ROWS are computed independently -- that is what's checked.
"""

from .qfcore import VOID
from .qfast import And, ColRef, Compare, IntLit, Not, Or, Star, StrLit, VoidLit


# -- independent 3-valued logic (re-coded; do not import engine's) ----------
def _cmp(op, a, b, config):
    if a is VOID or b is VOID:
        return VOID
    if type(a) is type(b):
        if op == "=":
            return a == b
        if op == "<>":
            return a != b
        return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
    # cross-type: independent re-implementation of the coercion forms
    cf = config.coerce
    if cf == "TYPE_VOID":
        return VOID
    if cf == "BY_STRFORM":
        sa, sb = str(a), str(b)
        return {"=": sa == sb, "<>": sa != sb, "<": sa < sb, ">": sa > sb,
                "<=": sa <= sb, ">=": sa >= sb}[op]
    a_is_int = isinstance(a, int)
    less = a_is_int if cf == "INT_LT_STR" else (not a_is_int)   # is a < b ?
    return {"=": False, "<>": True, "<": less, ">": not less,
            "<=": less, ">=": not less}[op]


def _truth(node, row, config):
    if isinstance(node, Compare):
        return _cmp(node.op, _val(node.left, row), _val(node.right, row), config)
    if isinstance(node, Not):
        v = _truth(node.operand, row, config)
        return VOID if v is VOID else (False if v else True)
    if isinstance(node, And):
        a, b = _truth(node.left, row, config), _truth(node.right, row, config)
        if a is False or b is False:
            return False
        return VOID if (a is VOID or b is VOID) else True
    if isinstance(node, Or):
        a, b = _truth(node.left, row, config), _truth(node.right, row, config)
        if a is True or b is True:
            return True
        return VOID if (a is VOID or b is VOID) else False
    raise ValueError("pred")


def _val(node, row):
    if isinstance(node, ColRef):
        if node.table is not None:
            return row[(node.table, node.name)]
        for (t, c), v in row.items():
            if c == node.name:
                return v
        raise KeyError(node.name)
    if isinstance(node, IntLit):
        return node.value
    if isinstance(node, StrLit):
        return node.value
    if isinstance(node, VoidLit):
        return VOID
    raise ValueError("term")


def _keep(value, ctx, config):
    if value is VOID:
        return config.void_truthy_in(ctx)
    return value is True


def _dedup(rows):
    out, seen = [], []
    for r in rows:
        key = tuple(sorted(((str(k), _hv(v)) for k, v in r.items())))
        if key not in seen:
            seen.append(key); out.append(r)
    return out


def _hv(v):
    return ("VOID",) if v is VOID else (type(v).__name__, v)


def _collapse(rows, boundary, config):
    return _dedup(rows) if config.collapses_at(boundary) else list(rows)


# -- relation = (ordered cols list, list of dict rows) ----------------------
def _scan(table, db, config):
    t = db[table]
    cols = [(t.name, c) for c in t.columns]
    rows = [dict(zip(cols, r)) for r in t.rows]
    return cols, _collapse(rows, "scan", config)


def _mesh(lcols, lrows, rcols, rrows, on, config):
    cols = lcols + rcols
    out = []
    if config.preserve == "LEFT":
        for lr in lrows:
            hits = []
            for rr in rrows:
                m = dict(lr); m.update(rr)
                if _keep(_truth(on, m, config), "join", config):
                    hits.append(m)
            if hits:
                out.append(hits[0] if config.pick == "FIRST" else hits[-1])
            else:
                m = dict(lr); m.update({c: VOID for c in rcols}); out.append(m)
    else:
        for rr in rrows:
            hits = []
            for lr in lrows:
                m = dict(lr); m.update(rr)
                if _keep(_truth(on, m, config), "join", config):
                    hits.append(m)
            if hits:
                out.append(hits[0] if config.pick == "FIRST" else hits[-1])
            else:
                m = {c: VOID for c in lcols}; m.update(rr); out.append(m)
    return cols, _collapse(out, "mesh", config)


def _build(source, meshes, db, config):
    """Independent join nesting by config.grouping, evaluating as we go."""
    if config.grouping == "RIGHT_DEEP":
        if not meshes:
            return _scan(source, db, config)
        tbl, on = meshes[0]
        rcols, rrows = _build(tbl, meshes[1:], db, config)
        lcols, lrows = _scan(source, db, config)
        return _mesh(lcols, lrows, rcols, rrows, on, config)
    # left-deep
    cols, rows = _scan(source, db, config)
    for tbl, on in meshes:
        rcols, rrows = _scan(tbl, db, config)
        cols, rows = _mesh(cols, rows, rcols, rrows, on, config)
    return cols, rows


def eval_query(query, db, config):
    _q, proj, source, meshes, keep = query
    cols, rows = _build(source, list(meshes), db, config)
    if keep is not None:
        rows = [r for r in rows if _keep(_truth(keep, r, config), "filter", config)]
        rows = _collapse(rows, "keep", config)
    if isinstance(proj, Star):
        outcols = cols
        prows = rows
    else:
        outcols = []
        for cr in proj:
            outcols.append((cr.table, cr.name) if cr.table else _find(cols, cr.name))
        prows = [{c: r[c] for c in outcols} for r in rows]
    prows = _project_finish(prows, outcols, config)
    return [tuple(r[c] for c in outcols) for r in prows]


def _project_finish(rows, outcols, config):
    if config.projvoid == "VOID_DROP":
        rows = [r for r in rows if not any(r[c] is VOID for c in outcols)]
    if not config.collapses_at("project"):
        return rows
    if config.projvoid == "VOID_UNIQUE":
        out, seen = [], []
        for r in rows:
            if any(r[c] is VOID for c in outcols):
                out.append(r)
            else:
                key = tuple(sorted((str(k), _hv(v)) for k, v in r.items()))
                if key not in seen:
                    seen.append(key); out.append(r)
        return out
    return _dedup(rows)


def _find(cols, name):
    for c in cols:
        if c[1] == name:
            return c
    raise KeyError(name)
