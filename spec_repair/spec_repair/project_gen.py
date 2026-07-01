"""Generate the buggy multi-module interpreter package the agent debugs.

The package is a realistic, ~10-module interpreter that reads its (randomised)
semantics from `params.json` at runtime:

    dialect/
      __init__.py     evaluate(src) wiring
      errors.py       ParseError, EvalError, NIL
      lexer.py        tokenize
      parser.py       precedence-climbing parser
      integers.py     the integer model (wrap/saturate/overflow)
      coercion.py     bool<->int coercion
      conditions.py   truthiness + truth-value representation
      arithmetic.py   divide / modulo / power / arith dispatch
      comparison.py   equality + ordering
      evaluator.py    AST evaluation (unary, logic, comparison chains, dispatch)
      params.json     the semantics for this instance
      SPEC.md         the spec the agent debugs against

The module sources are static and correct by construction (validated against the
reference oracle). Bugs are localised find/replace **patches** on those sources,
each tagged to a semantic feature group. Spreading bugs across many small modules
is what makes localisation a long-horizon problem.
"""

from __future__ import annotations

import json

from .engine.semantics import SemanticParams
from .engine.spec import render_spec

# --------------------------------------------------------------------------
# Correct module sources (static; read params at runtime).
# --------------------------------------------------------------------------

_ERRORS = '''\
"""Error types and the nil sentinel."""


class ParseError(Exception):
    """Lexical or grammatical error."""


class EvalError(Exception):
    """Hard runtime error (surfaces as the error token)."""


class _Nil:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        return "nil"


NIL = _Nil()
'''

_LEXER = '''\
"""Tokenizer: source -> [(kind, value), ..., ('EOF', None)]."""

from .errors import ParseError

_SYMBOLS = sorted(
    ["**", "<=", ">=", "==", "!=", "&&", "||",
     "+", "-", "*", "/", "%", "<", ">", "!", "(", ")"],
    key=len, reverse=True,
)


def tokenize(src):
    toks = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            if j < n and (src[j].isalpha() or src[j] == "_"):
                raise ParseError("malformed number")
            toks.append(("INT", int(src[i:j])))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word == "true":
                toks.append(("BOOL", True))
            elif word == "false":
                toks.append(("BOOL", False))
            else:
                raise ParseError("unknown identifier " + word)
            i = j
            continue
        for sym in _SYMBOLS:
            if src.startswith(sym, i):
                toks.append(("OP", sym))
                i += len(sym)
                break
        else:
            raise ParseError("unexpected character " + c)
    toks.append(("EOF", None))
    return toks
'''

_PARSER = '''\
"""Precedence-climbing parser. AST nodes are tuples:
  ("int", v) ("bool", v) ("un", op, x) ("bin", op, l, r) ("cmp", ops, operands)
"""

from .errors import ParseError

COMPARE = {"<", "<=", ">", ">=", "==", "!="}
UNARY = {"-", "!"}


def _op_tier(op, tiers):
    for i, t in enumerate(tiers):
        if op in t["ops"]:
            return i
    raise KeyError(op)


class Parser:
    def __init__(self, toks, params):
        self.toks = toks
        self.pos = 0
        self.tiers = params["tiers"]
        self.cidx = params["compare_tier_index"]
        self.uidx = params["unary_tier_index"]
        self.binary_ops = {
            op for i, t in enumerate(self.tiers)
            if i != self.uidx for op in t["ops"]
        }

    def _peek(self):
        return self.toks[self.pos]

    def _advance(self):
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def _peek_binary(self):
        kind, val = self._peek()
        if kind == "OP" and val in self.binary_ops:
            return val
        return None

    def parse(self):
        node = self._expr(0)
        if self._peek()[0] != "EOF":
            raise ParseError("trailing tokens")
        return node

    def _expr(self, min_tier):
        left = self._prefix()
        while True:
            op = self._peek_binary()
            if op is None:
                break
            tier = _op_tier(op, self.tiers)
            if tier < min_tier:
                break
            if tier == self.cidx:
                left = self._comparison(left, min_tier)
                continue
            assoc = self.tiers[tier]["assoc"]
            self._advance()
            if assoc == "left":
                next_min = tier + 1
            else:
                next_min = tier
            right = self._expr(next_min)
            left = ("bin", op, left, right)
        return left

    def _comparison(self, left, min_tier):
        operand_min = self.cidx + 1
        operands = [left]
        ops = []
        while True:
            kind, val = self._peek()
            if kind == "OP" and val in COMPARE and self.cidx >= min_tier:
                self._advance()
                ops.append(val)
                operands.append(self._expr(operand_min))
            else:
                break
        if len(ops) == 1:
            return ("bin", ops[0], operands[0], operands[1])
        return ("cmp", tuple(ops), tuple(operands))

    def _prefix(self):
        kind, val = self._peek()
        if kind == "OP" and val in UNARY:
            self._advance()
            return ("un", val, self._expr(self.uidx))
        return self._atom()

    def _atom(self):
        kind, val = self._advance()
        if kind == "INT":
            return ("int", val)
        if kind == "BOOL":
            return ("bool", val)
        if kind == "OP" and val == "(":
            inner = self._expr(0)
            if self._advance() != ("OP", ")"):
                raise ParseError("expected )")
            return inner
        raise ParseError("unexpected token")


def parse(toks, params):
    return Parser(toks, params).parse()
'''

_INTEGERS = '''\
"""The integer model: how out-of-range results behave."""

from .errors import EvalError


def norm(x, params):
    m = params["int_model"]
    if m == "bigint":
        return x
    bits = params["int_bits"]
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    if lo <= x <= hi:
        return x
    if m == "error":
        raise EvalError("overflow")
    if m == "saturate":
        return lo if x < lo else hi
    span = 1 << bits
    return (x - lo) % span + lo
'''

_COERCION = '''\
"""Bool <-> int coercion for arithmetic and ordering."""

from .errors import EvalError


def to_int(v, params):
    if isinstance(v, bool):
        if params["mix_bool_int"] == "coerce":
            return 1 if v else 0
        raise EvalError("boolean in arithmetic")
    if isinstance(v, int):
        return v
    raise EvalError("non-numeric operand")
'''

_CONDITIONS = '''\
"""Truthiness (for &&, ||, !) and the representation of truth values."""

from .errors import EvalError, NIL


def cond(v, params):
    if v is NIL:
        return NIL
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v != 0 if params["truthy"] == "nonzero" else v > 0
    raise EvalError("non-condition operand")


def truth(b, params):
    return bool(b) if params["compare_result"] == "bool" else (1 if b else 0)
'''

_ARITHMETIC = '''\
"""Division, modulo, exponentiation, and the arithmetic dispatch."""

from .errors import EvalError, NIL
from .integers import norm
from .coercion import to_int


def _divzero(params):
    d = params["div_zero"]
    if d == "error":
        raise EvalError("division by zero")
    return NIL if d == "nil" else 0


def divide(x, y, params):
    if y == 0:
        return _divzero(params)
    mode = params["div_round"]
    if mode == "trunc":
        q = abs(x) // abs(y)
        return -q if (x < 0) != (y < 0) else q
    if mode == "floor":
        return x // y
    q = x // y
    if x - q * y < 0:
        q += 1 if y < 0 else -1
    return q


def modulo(x, y, params):
    if y == 0:
        return _divzero(params)
    q = divide(x, y, params)
    if q is NIL:
        return NIL
    return x - q * y


def power(x, y, params):
    if y < 0:
        p = params["pow_negative_exp"]
        if p == "error":
            raise EvalError("negative exponent")
        return NIL if p == "nil" else 0
    if x not in (-1, 0, 1) and y * x.bit_length() > 100000:
        raise EvalError("result too large")
    return x ** y


def arith(op, a, b, params):
    if a is NIL or b is NIL:
        return NIL
    x, y = to_int(a, params), to_int(b, params)
    if op == "+":
        return norm(x + y, params)
    if op == "-":
        return norm(x - y, params)
    if op == "*":
        return norm(x * y, params)
    if op == "/":
        r = divide(x, y, params)
        return r if r is NIL else norm(r, params)
    if op == "%":
        r = modulo(x, y, params)
        return r if r is NIL else norm(r, params)
    if op == "**":
        r = power(x, y, params)
        return r if r is NIL else norm(r, params)
    raise EvalError("unknown arithmetic operator")
'''

_COMPARISON = '''\
"""Equality and ordering comparisons."""

from .errors import EvalError, NIL
from .coercion import to_int
from .conditions import truth


def equal(a, b, params):
    if params["mix_bool_int"] == "coerce":
        na = (1 if a else 0) if isinstance(a, bool) else a
        nb = (1 if b else 0) if isinstance(b, bool) else b
        return na == nb
    if isinstance(a, bool) != isinstance(b, bool):
        raise EvalError("equality across bool and int")
    return a == b


def compare(op, a, b, params):
    if a is NIL or b is NIL:
        return NIL
    if op in ("==", "!="):
        r = equal(a, b, params)
        return truth(r if op == "==" else not r, params)
    x, y = to_int(a, params), to_int(b, params)
    res = {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[op]
    return truth(res, params)
'''

_EVALUATOR = '''\
"""Evaluate the AST under the dialect semantics (params)."""

from .errors import EvalError, NIL
from .integers import norm
from .coercion import to_int
from .conditions import cond, truth
from .arithmetic import arith
from .comparison import compare


def eval_node(node, params):
    t = node[0]
    if t == "int":
        return norm(node[1], params)
    if t == "bool":
        return node[1]
    if t == "un":
        if node[1] == "-":
            v = eval_node(node[2], params)
            return NIL if v is NIL else norm(-to_int(v, params), params)
        c = cond(eval_node(node[2], params), params)
        return NIL if c is NIL else truth(not c, params)
    if t == "cmp":
        return _eval_chain(node, params)
    if t == "bin":
        op = node[1]
        if op in ("&&", "||"):
            return _eval_logic(node, params)
        if op in ("<", "<=", ">", ">=", "==", "!="):
            return compare(op, eval_node(node[2], params), eval_node(node[3], params), params)
        return arith(op, eval_node(node[2], params), eval_node(node[3], params), params)
    raise EvalError("unknown node")


def _eval_logic(node, params):
    op, left, right = node[1], node[2], node[3]
    if params["logic_shortcircuit"]:
        lv = eval_node(left, params)
        lc = cond(lv, params)
        if lc is NIL:
            return NIL
        short = (op == "&&" and not lc) or (op == "||" and lc)
        if short:
            if params["logic_return"] == "operand":
                return lv
            return truth(op == "||", params)
        rv = eval_node(right, params)
        rc = cond(rv, params)
        if rc is NIL:
            return NIL
        return rv if params["logic_return"] == "operand" else truth(bool(rc), params)
    lv = eval_node(left, params)
    rv = eval_node(right, params)
    lc = cond(lv, params)
    if lc is NIL:
        return NIL
    rc = cond(rv, params)
    if rc is NIL:
        return NIL
    decided_left = (op == "&&" and not lc) or (op == "||" and lc)
    if params["logic_return"] == "operand":
        return lv if decided_left else rv
    result = (lc and rc) if op == "&&" else (lc or rc)
    return truth(result, params)


def _eval_chain(node, params):
    mode, ops, operands = params["compare_chain"], node[1], node[2]
    if mode == "error":
        raise EvalError("chained comparison")
    if mode == "left":
        acc = eval_node(operands[0], params)
        for i, op in enumerate(ops):
            acc = compare(op, acc, eval_node(operands[i + 1], params), params)
        return acc
    prev = eval_node(operands[0], params)
    for i, op in enumerate(ops):
        cur = eval_node(operands[i + 1], params)
        c = cond(compare(op, prev, cur, params), params)
        if c is NIL:
            return NIL
        if not c:
            return truth(False, params)
        prev = cur
    return truth(True, params)


def format_value(v, params):
    if v is NIL:
        return params["nil_token"]
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    raise EvalError("unformattable value")
'''

_INIT = '''\
"""A small interpreter for a custom expression dialect. See SPEC.md.

evaluate(src) returns the canonical output string for one program.
"""

import json
import os

from .lexer import tokenize
from .parser import parse
from .evaluator import eval_node, format_value
from .errors import ParseError, EvalError

_HERE = os.path.dirname(__file__)
with open(os.path.join(_HERE, "params.json")) as _f:
    PARAMS = json.load(_f)


def evaluate(src):
    try:
        ast = parse(tokenize(src), PARAMS)
        return format_value(eval_node(ast, PARAMS), PARAMS)
    except (ParseError, EvalError, RecursionError):
        return PARAMS["error_token"]
'''

_MODULES = {
    "dialect/errors.py": _ERRORS,
    "dialect/lexer.py": _LEXER,
    "dialect/parser.py": _PARSER,
    "dialect/integers.py": _INTEGERS,
    "dialect/coercion.py": _COERCION,
    "dialect/conditions.py": _CONDITIONS,
    "dialect/arithmetic.py": _ARITHMETIC,
    "dialect/comparison.py": _COMPARISON,
    "dialect/evaluator.py": _EVALUATOR,
    "dialect/__init__.py": _INIT,
}

# Source files the agent may edit / that get graded (everything but data + spec).
SOURCE_FILES = list(_MODULES.keys())

# --------------------------------------------------------------------------
# Bug catalog: id -> (module-relative-path, feature, find, replace, short-desc)
# Each find is unique within its module; bugs live in different modules or on
# distinct lines, so any subset can be applied without conflict.
# --------------------------------------------------------------------------

BUG_CATALOG = {
    "prec_left_assoc": (
        "dialect/parser.py", "precedence",
        'if assoc == "left":\n                next_min = tier + 1',
        'if assoc == "left":\n                next_min = tier',
        "left-associative binding power drops the +1"),
    "prec_right_assoc": (
        "dialect/parser.py", "associativity",
        "else:\n                next_min = tier\n            right = self._expr",
        "else:\n                next_min = tier + 1\n            right = self._expr",
        "right-associative operators wrongly re-associate left"),
    "unary_bind": (
        "dialect/parser.py", "unary",
        'return ("un", val, self._expr(self.uidx))',
        'return ("un", val, self._expr(self.uidx + 1))',
        "prefix unary binds one level too tightly"),
    "int_wrap_boundary": (
        "dialect/integers.py", "integer",
        "hi = (1 << (bits - 1)) - 1",
        "hi = 1 << (bits - 1)",
        "integer range high boundary is off by one"),
    "int_saturate_dir": (
        "dialect/integers.py", "integer",
        'return lo if x < lo else hi',
        'return hi if x < lo else lo',
        "saturation clamps in the wrong direction"),
    "coerce_swap": (
        "dialect/coercion.py", "coercion",
        "return 1 if v else 0",
        "return 0 if v else 1",
        "boolean coercion maps true->0, false->1"),
    "truthy_rule": (
        "dialect/conditions.py", "truthiness",
        'return v != 0 if params["truthy"] == "nonzero" else v > 0',
        'return v > 0 if params["truthy"] == "nonzero" else v != 0',
        "truthiness rule (nonzero vs positive) is swapped"),
    "truth_rep": (
        "dialect/conditions.py", "comparison",
        'return bool(b) if params["compare_result"] == "bool" else (1 if b else 0)',
        'return (1 if b else 0) if params["compare_result"] == "bool" else bool(b)',
        "truth values use the wrong representation"),
    "div_trunc_sign": (
        "dialect/arithmetic.py", "division",
        "return -q if (x < 0) != (y < 0) else q",
        "return q if (x < 0) != (y < 0) else -q",
        "truncating division rounds with the wrong sign"),
    "div_floor": (
        "dialect/arithmetic.py", "division",
        'if mode == "floor":\n        return x // y',
        'if mode == "floor":\n        return -(-x // y)',
        "floor division actually ceils"),
    "mod_sign": (
        "dialect/arithmetic.py", "modulo",
        "return x - q * y",
        "return x + q * y",
        "modulo uses the wrong sign"),
    "pow_swap": (
        "dialect/arithmetic.py", "power",
        "    return x ** y",
        "    return y ** x",
        "exponentiation swaps base and exponent"),
    "compare_strict": (
        "dialect/comparison.py", "comparison",
        'res = {"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[op]',
        'res = {"<": x < y, "<=": x < y, ">": x > y, ">=": x > y}[op]',
        "<= and >= are treated as strict < and >"),
    "equal_crosstype": (
        "dialect/comparison.py", "equality",
        'raise EvalError("equality across bool and int")',
        'return False',
        "cross-type equality returns False instead of erroring"),
    "shortcircuit_flip": (
        "dialect/evaluator.py", "logic",
        'short = (op == "&&" and not lc) or (op == "||" and lc)',
        'short = (op == "&&" and lc) or (op == "||" and not lc)',
        "&&/|| short-circuit condition is inverted"),
    "logic_bool_return": (
        "dialect/evaluator.py", "logic",
        'return truth(op == "||", params)',
        'return truth(op == "&&", params)',
        "short-circuit boolean result is inverted"),
    "chain_conj": (
        "dialect/evaluator.py", "comparison",
        "if not c:\n            return truth(False, params)",
        "if not c:\n            return truth(True, params)",
        "comparison chain returns true on the first false link"),
    "int_overflow_silent": (
        "dialect/integers.py", "integer",
        'if m == "error":\n        raise EvalError("overflow")',
        'if m == "error":\n        return x',
        "overflow in error mode is silently swallowed"),
    "int_wrap_span": (
        "dialect/integers.py", "integer",
        "span = 1 << bits",
        "span = 1 << (bits + 1)",
        "wrap-around modulus uses the wrong span"),
    "coerce_arith_allow": (
        "dialect/coercion.py", "coercion",
        'raise EvalError("boolean in arithmetic")',
        "return 1 if v else 0",
        "booleans coerce in arithmetic even when the dialect forbids it"),
    "coerce_nonnumeric": (
        "dialect/coercion.py", "coercion",
        'raise EvalError("non-numeric operand")',
        "return 0",
        "non-numeric operands silently become 0 instead of erroring"),
    "divzero_swap": (
        "dialect/arithmetic.py", "division",
        'return NIL if d == "nil" else 0',
        'return 0 if d == "nil" else NIL',
        "division-by-zero nil/zero results are swapped"),
    "pow_negexp": (
        "dialect/arithmetic.py", "power",
        'return NIL if p == "nil" else 0',
        'return 0 if p == "nil" else NIL',
        "negative-exponent nil/zero results are swapped"),
}

ALL_FEATURES = sorted({feat for _m, feat, *_ in BUG_CATALOG.values()})


def bug_feature(bug: str) -> str:
    return BUG_CATALOG[bug][1]


def bug_module(bug: str) -> str:
    return BUG_CATALOG[bug][0]


def generate_project(params: SemanticParams, bugs=()) -> dict[str, str]:
    files = dict(_MODULES)
    for bug in bugs:
        module, _feat, find, replace, _desc = BUG_CATALOG[bug]
        src = files[module]
        if find not in src:
            raise RuntimeError(f"bug {bug}: find-string not present in {module}")
        if src.count(find) != 1:
            raise RuntimeError(f"bug {bug}: find-string not unique in {module}")
        files[module] = src.replace(find, replace, 1)
    files["dialect/params.json"] = json.dumps(params.to_dict(), indent=2)
    files["dialect/SPEC.md"] = render_spec(params)
    return files
