"""interp_A: the parameterized reference interpreter (the ORACLE).

Stage-structured exactly like the agent's task -- parse -> plan -> execute ->
cost-replan -> optimize -- but every semantic choice reads from SemConfig and
every keyword from Surface. Configured to ANCHOR it reproduces the original
hand-verified instance; configured to any seed's SemConfig it is that instance's
ground truth by construction.
"""

from .qfcore import VOID
from .qfast import (
    And, ColRef, Compare, IntLit, KeepOp, KeepPhys, MeshIndexNL, MeshOp,
    MeshScanNL, Not, Or, ProjectOp, ProjectPhys, Scan, ScanPhys, Star, StrLit,
    VoidLit,
)


class ParseError(Exception):
    def __init__(self, msg, pos=None):
        super().__init__(msg)
        self.pos = pos


class ExecError(Exception):
    pass


class Relation:
    __slots__ = ("columns", "rows")

    def __init__(self, columns, rows):
        self.columns = list(columns)
        self.rows = list(rows)


# ==========================================================================
# Stage 1 -- tokenize + parse, using the instance Surface for spellings.
# ==========================================================================
def tokenize(src, surface):
    inv = {v: k for k, v in surface.kw.items()}     # spelling -> canonical
    toks = []
    i, n = 0, len(src)
    lc, bo, bc = surface.line_comment, surface.block_open, surface.block_close
    delim = surface.string_delim
    while i < n:
        c = src[i]
        if c in " \t\r\n":
            i += 1; continue
        if src.startswith(lc, i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        if src.startswith(bo, i):
            j = src.find(bc, i + len(bo))
            if j < 0:
                raise ParseError("unterminated block comment", i)
            i = j + len(bc); continue
        if c == delim:
            j = i + 1; buf = []
            while j < n:
                if src[j] == delim:
                    if j + 1 < n and src[j + 1] == delim:
                        buf.append(delim); j += 2; continue
                    break
                buf.append(src[j]); j += 1
            if j >= n or src[j] != delim:
                raise ParseError("unterminated string", i)
            toks.append(("STR", "".join(buf), i)); i = j + 1; continue
        if src[i:i + 2] in ("<>", "<=", ">="):
            toks.append(("CMP", src[i:i + 2], i)); i += 2; continue
        if c in "=<>":
            toks.append(("CMP", c, i)); i += 1; continue
        if c == "(":
            toks.append(("LP", c, i)); i += 1; continue
        if c == ")":
            toks.append(("RP", c, i)); i += 1; continue
        if c == ",":
            toks.append(("COMMA", c, i)); i += 1; continue
        if c == "*":
            toks.append(("STAR", c, i)); i += 1; continue
        if c == ".":
            toks.append(("DOT", c, i)); i += 1; continue
        if c == "-" or c.isdigit():
            j = i + 1 if c == "-" else i
            if c == "-" and (j >= n or not src[j].isdigit()):
                raise ParseError("bare '-'", i)
            while j < n and src[j].isdigit():
                j += 1
            toks.append(("INT", int(src[i:j]), i)); i = j; continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            w = src[i:j]
            if w == surface.void_name:
                toks.append(("VOID", w, i))
            elif w in inv:
                toks.append(("KW", inv[w], i))      # canonical keyword
            else:
                toks.append(("NAME", w, i))
            i = j; continue
        raise ParseError("unexpected %r" % c, i)
    toks.append(("EOF", None, n))
    return toks


class _P:
    def __init__(self, toks):
        self.t = toks; self.k = 0

    def peek(self):
        return self.t[self.k]

    def adv(self):
        x = self.t[self.k]; self.k += 1; return x

    def kw(self, w):
        k, v, p = self.peek()
        if k == "KW" and v == w:
            return self.adv()
        raise ParseError("expected %s" % w, p)

    def want(self, kind):
        k, v, p = self.peek()
        if k == kind:
            return self.adv()
        raise ParseError("expected %s got %s" % (kind, k), p)

    def query(self):
        self.kw("FETCH")
        proj = self.projlist()
        self.kw("FROM")
        src = self.want("NAME")[1]
        meshes = []
        while self.peek()[:2] == ("KW", "MESH"):
            self.adv()
            tbl = self.want("NAME")[1]
            self.kw("ON")
            meshes.append((tbl, self.pred()))
        keep = None
        if self.peek()[:2] == ("KW", "KEEP"):
            self.adv(); keep = self.pred()
        self.want("EOF")
        return ("Query", proj, src, tuple(meshes), keep)

    def projlist(self):
        if self.peek()[0] == "STAR":
            self.adv(); return Star()
        cols = [self.colref()]
        while self.peek()[0] == "COMMA":
            self.adv(); cols.append(self.colref())
        return tuple(cols)

    def colref(self):
        name = self.want("NAME")[1]
        if self.peek()[0] == "DOT":
            self.adv(); return ColRef(name, self.want("NAME")[1])
        return ColRef(None, name)

    def pred(self):
        return self.or_()

    def or_(self):
        x = self.and_()
        while self.peek()[:2] == ("KW", "OR"):
            self.adv(); x = Or(x, self.and_())
        return x

    def and_(self):
        x = self.not_()
        while self.peek()[:2] == ("KW", "AND"):
            self.adv(); x = And(x, self.not_())
        return x

    def not_(self):
        if self.peek()[:2] == ("KW", "NOT"):
            self.adv(); return Not(self.not_())
        return self.cmp()

    def cmp(self):
        # a parenthesized group is itself a full predicate (NOT just an operand)
        if self.peek()[0] == "LP":
            self.adv(); x = self.pred(); self.want("RP"); return x
        left = self.prim()
        k, v, p = self.peek()
        if k == "CMP":
            self.adv(); return Compare(v, left, self.prim())
        raise ParseError("expected comparison", p)

    def prim(self):
        # comparison OPERANDS only: a literal or a column reference
        k, v, p = self.peek()
        if k == "INT":
            self.adv(); return IntLit(v)
        if k == "STR":
            self.adv(); return StrLit(v)
        if k == "VOID":
            self.adv(); return VoidLit()
        if k == "NAME":
            return self.colref()
        raise ParseError("unexpected token", p)


def parse(src, surface):
    return _P(tokenize(src, surface)).query()


# ==========================================================================
# Stage 2 -- logical plan. grouping form = config.grouping.
# ==========================================================================
def _meshes_right(source, meshes):
    if not meshes:
        return Scan(source)
    tbl, on = meshes[0]
    return MeshOp(left=Scan(source), right=_meshes_right(tbl, meshes[1:]), on=on)


def _meshes_left(source, meshes):
    node = Scan(source)
    for tbl, on in meshes:
        node = MeshOp(left=node, right=Scan(tbl), on=on)
    return node


def build_logical_plan(query, config):
    _q, proj, source, meshes, keep = query
    if config.grouping == "RIGHT_DEEP":
        node = _meshes_right(source, list(meshes))
    else:
        node = _meshes_left(source, list(meshes))
    if keep is not None:
        node = KeepOp(node, keep)
    return ProjectOp(node, proj)


# ==========================================================================
# Stage 3 -- naive executor, parameterized.
# ==========================================================================
def collapse(rows):
    seen, out = set(), []
    for r in rows:
        if r not in seen:
            seen.add(r); out.append(r)
    return out


def _maybe_collapse(rows, boundary, config):
    return collapse(rows) if config.collapses_at(boundary) else list(rows)


def _resolve(columns, ref):
    if ref.table is not None:
        for i, (t, c) in enumerate(columns):
            if t == ref.table and c == ref.name:
                return i
        raise ExecError("unknown %s.%s" % (ref.table, ref.name))
    hits = [i for i, (_t, c) in enumerate(columns) if c == ref.name]
    if not hits:
        raise ExecError("unknown %s" % ref.name)
    return hits[0]


def _term(node, columns, row):
    if isinstance(node, ColRef):
        return row[_resolve(columns, node)]
    if isinstance(node, IntLit):
        return node.value
    if isinstance(node, StrLit):
        return node.value
    if isinstance(node, VoidLit):
        return VOID
    raise ExecError("bad term")


def eval_pred(node, columns, row, config):
    """3-valued -> True/False/VOID. Cross-type (int vs str) compares use the
    instance's coercion rule (config.cross_cmp)."""
    if isinstance(node, Compare):
        lv = _term(node.left, columns, row)
        rv = _term(node.right, columns, row)
        if lv is VOID or rv is VOID:
            return VOID
        if type(lv) is type(rv):
            op = node.op
            if op == "=":
                return lv == rv
            if op == "<>":
                return lv != rv
            return {"<": lv < rv, ">": lv > rv, "<=": lv <= rv, ">=": lv >= rv}[op]
        return config.cross_cmp(lv, rv, node.op)        # cross-type coercion
    if isinstance(node, Not):
        v = eval_pred(node.operand, columns, row, config)
        return VOID if v is VOID else (not v)
    if isinstance(node, And):
        a = eval_pred(node.left, columns, row, config)
        b = eval_pred(node.right, columns, row, config)
        if a is False or b is False:
            return False
        return VOID if (a is VOID or b is VOID) else True
    if isinstance(node, Or):
        a = eval_pred(node.left, columns, row, config)
        b = eval_pred(node.right, columns, row, config)
        if a is True or b is True:
            return True
        return VOID if (a is VOID or b is VOID) else False
    raise ExecError("bad pred")


def _collapse_pv(rows, projvoid):
    """Project-boundary collapse honoring the VOID-folding rule."""
    if projvoid == "VOID_UNIQUE":           # a VOID cell makes a row un-collapsible
        seen, out = set(), []
        for r in rows:
            if any(c is VOID for c in r):
                out.append(r)
            elif r not in seen:
                seen.add(r); out.append(r)
        return out
    return collapse(rows)                   # VOID_DISTINCT (and VOID_DROP post-drop)


def _project_finish(rows, config):
    """Apply projection VOID-folding then the project-boundary collapse."""
    if config.projvoid == "VOID_DROP":
        rows = [r for r in rows if not any(c is VOID for c in r)]
    if config.collapses_at("project"):
        rows = _collapse_pv(rows, config.projvoid)
    return rows


def keep_pred(value, context, config):
    """Whether a predicate value KEEPS a row, given the VOID form + context."""
    if value is VOID:
        return config.void_truthy_in(context)
    return value is True


def mesh_join(left, right, on, config):
    out_cols = left.columns + right.columns
    fill_r = tuple(VOID for _ in right.columns)
    fill_l = tuple(VOID for _ in left.columns)
    out = []
    if config.preserve == "LEFT":
        for lr in left.rows:
            hits = [lr + rr for rr in right.rows
                    if keep_pred(eval_pred(on, out_cols, lr + rr, config), "join", config)]
            if hits:
                out.append(hits[0] if config.pick == "FIRST" else hits[-1])
            else:
                out.append(lr + fill_r)
    else:  # preserve RIGHT
        for rr in right.rows:
            hits = [lr + rr for lr in left.rows
                    if keep_pred(eval_pred(on, out_cols, lr + rr, config), "join", config)]
            if hits:
                out.append(hits[0] if config.pick == "FIRST" else hits[-1])
            else:
                out.append(fill_l + rr)
    return Relation(out_cols, _maybe_collapse(out, "mesh", config))


def execute(plan, db, config):
    if isinstance(plan, Scan):
        tbl = db[plan.table]
        cols = [(tbl.name, c) for c in tbl.columns]
        return Relation(cols, _maybe_collapse(list(tbl.rows), "scan", config))
    if isinstance(plan, MeshOp):
        return mesh_join(execute(plan.left, db, config),
                         execute(plan.right, db, config), plan.on, config)
    if isinstance(plan, KeepOp):
        rel = execute(plan.child, db, config)
        kept = [r for r in rel.rows
                if keep_pred(eval_pred(plan.pred, rel.columns, r, config), "filter", config)]
        return Relation(rel.columns, _maybe_collapse(kept, "keep", config))
    if isinstance(plan, ProjectOp):
        rel = execute(plan.child, db, config)
        if isinstance(plan.columns, Star):
            return Relation(rel.columns, _project_finish(rel.rows, config))
        idx = [_resolve(rel.columns, c) for c in plan.columns]
        cols = [rel.columns[i] for i in idx]
        rows = [tuple(r[i] for i in idx) for r in rel.rows]
        return Relation(cols, _project_finish(rows, config))
    raise ExecError("bad plan node")


# ==========================================================================
# Stage 4 -- cost-based re-planning (index order coupled to config.pick).
# ==========================================================================
def build_index(table, col):
    j = table.columns.index(col)
    ix = {}
    for rid, row in enumerate(table.rows):
        ix.setdefault(row[j], []).append(rid)     # insertion order
    return ix


_KEEP_SEL = 0.5


def _cost(node, db, config):
    if isinstance(node, Scan):
        n = len(_maybe_collapse(list(db[node.table].rows), "scan", config))
        return float(n), n
    if isinstance(node, MeshOp):
        lc, lcard = _cost(node.left, db, config)
        rc, rcard = _cost(node.right, db, config)
        card = lcard if config.preserve == "LEFT" else rcard
        return lc + rc + lcard * rcard, card
    if isinstance(node, KeepOp):
        cc, card = _cost(node.child, db, config)
        return cc + card, card * _KEEP_SEL
    if isinstance(node, ProjectOp):
        cc, card = _cost(node.child, db, config)
        return cc + card, card
    raise ExecError("cost?")


def estimate_cost(node, db, config):
    return _cost(node, db, config)[0]


def _has_void(rows, idx):
    return any(r[idx] is VOID for r in rows)


def _index_choice(node, db, config, indexes):
    if not isinstance(node.right, Scan) or not isinstance(node.on, Compare) \
            or node.on.op != "=":
        return None
    base = node.right.table
    bcols = set(db[base].columns)
    a, b = node.on.left, node.on.right
    if not (isinstance(a, ColRef) and isinstance(b, ColRef)):
        return None

    def side(r):
        if r.table == base:
            return "R"
        if r.table is not None:
            return "L"
        return "R" if r.name in bcols else "L"

    sa, sb = side(a), side(b)
    if {sa, sb} != {"L", "R"}:
        return None
    rref = a if sa == "R" else b
    lref = a if sa == "L" else b
    if (base, rref.name) not in indexes:
        return None
    left_rel = execute(node.left, db, config)
    lk = _resolve(left_rel.columns, lref)
    if _has_void(left_rel.rows, lk):
        return None
    rj = db[base].columns.index(rref.name)
    if _has_void(db[base].rows, rj):
        return None
    lc, lcard = _cost(node.left, db, config)
    rc, rcard = _cost(node.right, db, config)
    scan = lc + rc + lcard * rcard
    idxc = lc + rcard + lcard
    if idxc >= scan:
        return None
    return rref.name, lref


def physical_plan(logical, db, config, indexes=None):
    indexes = set(indexes or ())
    if isinstance(logical, Scan):
        n = len(_maybe_collapse(list(db[logical.table].rows), "scan", config))
        return ScanPhys(logical.table, float(n))
    if isinstance(logical, MeshOp):
        lp = physical_plan(logical.left, db, config, indexes)
        rp = physical_plan(logical.right, db, config, indexes)
        # index path only meaningful when this mesh preserves its LEFT input and
        # probes the right base; for preserve RIGHT we keep scan-NL (sound).
        ch = _index_choice(logical, db, config, indexes) \
            if config.preserve == "LEFT" else None
        if ch is not None:
            col, lkey = ch
            node = MeshIndexNL(lp, logical.right.table, col, lkey, logical.on)
        else:
            node = MeshScanNL(lp, rp, logical.on)
        node.est_cost = estimate_cost(logical, db, config)
        return node
    if isinstance(logical, KeepOp):
        return KeepPhys(physical_plan(logical.child, db, config, indexes),
                        logical.pred, estimate_cost(logical, db, config))
    if isinstance(logical, ProjectOp):
        return ProjectPhys(physical_plan(logical.child, db, config, indexes),
                           logical.columns, estimate_cost(logical, db, config))
    raise ExecError("plan?")


def _mesh_index(node, db, config):
    left = execute_physical(node.left, db, config)
    base = db[node.right_table]
    rcols = [(base.name, c) for c in base.columns]
    out_cols = left.columns + rcols
    fill = tuple(VOID for _ in rcols)
    # The index accelerates the SCAN of the base table, so it must index the
    # scan OUTPUT (collapse-applied) -- not the raw rows -- or LAST-pick under a
    # collapsing scan boundary would disagree with the scan path.
    scan_rows = _maybe_collapse(list(base.rows), "scan", config)
    j = base.columns.index(node.index_col)
    ix = {}
    for rid, row in enumerate(scan_rows):
        ix.setdefault(row[j], []).append(rid)
    lk = _resolve(left.columns, node.left_key)
    out = []
    for lr in left.rows:
        ids = ix.get(lr[lk], ())
        hits = [lr + scan_rows[rid] for rid in ids
                if keep_pred(eval_pred(node.on, out_cols, lr + scan_rows[rid], config),
                             "join", config)]
        if hits:
            out.append(hits[0] if config.pick == "FIRST" else hits[-1])
        else:
            out.append(lr + fill)
    return Relation(out_cols, _maybe_collapse(out, "mesh", config))


def execute_physical(phys, db, config):
    if isinstance(phys, ScanPhys):
        tbl = db[phys.table]
        cols = [(tbl.name, c) for c in tbl.columns]
        return Relation(cols, _maybe_collapse(list(tbl.rows), "scan", config))
    if isinstance(phys, MeshScanNL):
        return mesh_join(execute_physical(phys.left, db, config),
                         execute_physical(phys.right, db, config), phys.on, config)
    if isinstance(phys, MeshIndexNL):
        return _mesh_index(phys, db, config)
    if isinstance(phys, KeepPhys):
        rel = execute_physical(phys.child, db, config)
        kept = [r for r in rel.rows
                if keep_pred(eval_pred(phys.pred, rel.columns, r, config), "filter", config)]
        return Relation(rel.columns, _maybe_collapse(kept, "keep", config))
    if isinstance(phys, ProjectPhys):
        rel = execute_physical(phys.child, db, config)
        if isinstance(phys.columns, Star):
            return Relation(rel.columns, _project_finish(rel.rows, config))
        idx = [_resolve(rel.columns, c) for c in phys.columns]
        cols = [rel.columns[i] for i in idx]
        rows = [tuple(r[i] for i in idx) for r in rel.rows]
        return Relation(cols, _project_finish(rows, config))
    raise ExecError("phys?")


def run(logical, db, config, indexes=None):
    return execute_physical(physical_plan(logical, db, config, indexes), db, config)


# ==========================================================================
# Stage 5 -- optimizer: push predicates on the PRESERVED base table.
# ==========================================================================
def _conjuncts(p):
    return _conjuncts(p.left) + _conjuncts(p.right) if isinstance(p, And) else [p]


def _colrefs(n, acc):
    if isinstance(n, ColRef):
        acc.append(n)
    elif isinstance(n, Compare):
        _colrefs(n.left, acc); _colrefs(n.right, acc)
    elif isinstance(n, (And, Or)):
        _colrefs(n.left, acc); _colrefs(n.right, acc)
    elif isinstance(n, Not):
        _colrefs(n.operand, acc)
    return acc


def referenced_tables(pred, db):
    out = set()
    for r in _colrefs(pred, []):
        if r.table is not None:
            out.add(r.table)
        else:
            owners = [nm for nm, t in db.items() if r.name in t.columns]
            out.update(owners or {"?"})
    return out


def _preserved_base(query, config):
    """The single always-outer-preserved base table for this grouping+preserve."""
    _q, _proj, source, meshes, _keep = query
    if not meshes:
        return source
    if config.preserve == "LEFT":
        return source                      # leftmost in a right-deep tree
    return meshes[-1][0]                    # deepest-right table


def _and(preds):
    n = preds[0]
    for p in preds[1:]:
        n = And(n, p)
    return n


def _wrap_scan(node, table, pred):
    if isinstance(node, Scan):
        return KeepOp(node, pred) if node.table == table else node
    if isinstance(node, MeshOp):
        return MeshOp(_wrap_scan(node.left, table, pred),
                      _wrap_scan(node.right, table, pred), node.on)
    if isinstance(node, KeepOp):
        return KeepOp(_wrap_scan(node.child, table, pred), node.pred)
    return node


def optimize(logical, query, db, config, indexes=None):
    if not isinstance(logical, ProjectOp) or not isinstance(logical.child, KeepOp):
        return logical
    keep = logical.child
    base = _preserved_base(query, config)
    push, hold = [], []
    for c in _conjuncts(keep.pred):
        (push if referenced_tables(c, db) == {base} else hold).append(c)
    if not push:
        return logical
    child = _wrap_scan(keep.child, base, _and(push))
    if hold:
        child = KeepOp(child, _and(hold))
    return ProjectOp(child, logical.columns)
