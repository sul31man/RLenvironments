"""Feature-targeted test generation.

Each semantic feature gets its own group of small, focused programs that
reliably exercise it (so a bug in that feature surfaces, and the group acts as a
validation gate / subobjective). For every group we build two DISJOINT sets:
  - public:  the agent may run these via the run_tests tool (debugging feedback)
  - hidden:  used only for final scoring

Disjointness means hardcoding the public programs transfers to nothing on the
hidden set, closing the obvious reward hack.
"""

from __future__ import annotations

import random

from .engine.oracle import evaluate
from .engine.semantics import SemanticParams, prior_params

_PRIOR = prior_params()   # the standard / "familiar" semantics a model assumes


def _out(prog: str, params: SemanticParams) -> str:
    try:
        return evaluate(prog, params)
    except Exception:
        return "<error>"

FEATURES = ["precedence", "associativity", "unary", "division", "modulo", "power",
            "integer", "logic", "truthiness", "comparison", "equality", "coercion"]


def _dedup(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _left_assoc_noncommutative_ops(params: SemanticParams) -> list[str]:
    out = []
    for t in params.tiers:
        if t.assoc == "left":
            for op in t.ops:
                if op in ("-", "/", "%"):
                    out.append(op)
    return out


def _gen_precedence(params, rng, n):
    ops = _left_assoc_noncommutative_ops(params)
    if not ops:
        return []
    out = []
    for _ in range(n * 4):
        op = rng.choice(ops)
        k = rng.choice([3, 4])
        vals = [rng.randint(1, 20) for _ in range(k)]
        expr = str(vals[0])
        for v in vals[1:]:
            expr += op + str(v)
        out.append(expr)
    return _dedup(out)[:n]


def _gen_division(params, rng, n):
    if params.div_round != "trunc":
        return []
    out = []
    for _ in range(n * 4):
        a, b = rng.randint(1, 30), rng.randint(1, 12)
        op = rng.choice(["/", "%"])
        out.append(rng.choice([f"(0-{a}){op}{b}", f"{a}{op}(0-{b})", f"(0-{a}){op}(0-{b})"]))
    return _dedup(out)[:n]


def _gen_integer(params, rng, n):
    if params.int_model not in ("wrap", "saturate"):
        return []
    hi = (1 << (params.int_bits - 1)) - 1
    out = []
    for _ in range(n * 4):
        d = rng.randint(1, 5)
        out.append(rng.choice([f"{hi}+{d}", f"{hi}-(0-{d})", f"({hi}+{hi})", str(hi + d)]))
    return _dedup(out)[:n]


def _gen_logic(params, rng, n):
    if not params.logic_shortcircuit:
        return []
    vals = ["0", "1", "5", "true", "false"]
    out = []
    for _ in range(n * 6):
        a, b = rng.choice(vals), rng.choice(vals)
        out.append(rng.choice([f"{a}&&{b}", f"{a}||{b}"]))
    return _dedup(out)[:n]


def _gen_comparison(params, rng, n):
    out = []
    for _ in range(n * 4):
        a = rng.randint(0, 12)
        op = rng.choice(["<=", ">="])
        # equal operands stress inclusive-vs-strict; also some unequal
        out.append(rng.choice([f"{a}{op}{a}", f"{a}{op}{a + 1}", f"{a + 1}{op}{a}"]))
    return _dedup(out)[:n]


def _gen_coercion(params, rng, n):
    if params.mix_bool_int != "coerce":
        return []
    out = []
    for _ in range(n * 4):
        a = rng.randint(0, 12)
        out.append(rng.choice([f"true+{a}", f"false+{a}", f"true*{a}", f"{a}-true", f"true-{a}"]))
    return _dedup(out)[:n]


def _gen_associativity(params, rng, n):
    # operators on right-associative tiers where (a op b) op c != a op (b op c)
    ra_ops = [op for t in params.tiers if t.assoc == "right"
              for op in t.ops if op in ("**", "-", "/", "%")]
    if not ra_ops:
        return []
    out = []
    for _ in range(n * 6):
        op = rng.choice(ra_ops)
        if op == "**":
            out.append(f"{rng.randint(2, 3)}**{rng.randint(2, 3)}**{rng.randint(2, 3)}")
        else:
            v = [rng.randint(1, 12) for _ in range(3)]
            out.append(f"{v[0]}{op}{v[1]}{op}{v[2]}")
    return _dedup(out)[:n]


def _gen_unary(params, rng, n):
    out = []
    bins = ["**", "*", "+", "-", "<", "==", "&&"]
    for _ in range(n * 6):
        u = rng.choice(["-", "!"])
        op = rng.choice(bins)
        a = rng.randint(1, 6)
        b = rng.randint(0, 4) if op == "**" else rng.randint(1, 6)
        out.append(f"{u}{a}{op}{b}")
    return _dedup(out)[:n]


def _gen_modulo(params, rng, n):
    out = []
    for _ in range(n * 5):
        a, b = rng.randint(1, 30), rng.randint(1, 12)
        out.append(rng.choice([f"(0-{a})%{b}", f"{a}%(0-{b})", f"{a}%{b}", f"(0-{a})%(0-{b})"]))
    return _dedup(out)[:n]


def _gen_power(params, rng, n):
    out = []
    for _ in range(n * 8):
        a, b = rng.randint(2, 5), rng.randint(0, 5)
        if a != b:
            out.append(f"{a}**{b}")
    return _dedup(out)[:n]


def _gen_truthiness(params, rng, n):
    out = []
    for _ in range(n * 5):
        a, b = rng.randint(1, 12), rng.randint(1, 12)
        out.append(rng.choice([f"!(0-{a})", f"(0-{a})&&{b}", f"(0-{a})||{b}", f"!0", f"!{a}"]))
    return _dedup(out)[:n]


def _gen_equality(params, rng, n):
    out = []
    for _ in range(n * 5):
        a = rng.randint(0, 5)
        out.append(rng.choice([f"true=={a}", f"false=={a}", f"{a}==true",
                               f"true!={a}", f"true==true", f"{a}=={a}"]))
    return _dedup(out)[:n]


_GENERATORS = {
    "precedence": _gen_precedence,
    "associativity": _gen_associativity,
    "unary": _gen_unary,
    "division": _gen_division,
    "modulo": _gen_modulo,
    "power": _gen_power,
    "integer": _gen_integer,
    "logic": _gen_logic,
    "truthiness": _gen_truthiness,
    "comparison": _gen_comparison,
    "equality": _gen_equality,
    "coercion": _gen_coercion,
}


def feature_programs(feature: str, params: SemanticParams, rng: random.Random, n: int) -> list[str]:
    return _GENERATORS[feature](params, rng, n)


def build_groups(params: SemanticParams, n_public: int = 5, n_hidden: int = 12) -> dict:
    """Return {feature: {"public": [...], "hidden": [...]}} for every feature whose
    dialect semantics DEVIATE from the standard prior.

    The split is deliberately adversarial to the test-iteration loop:
      - **public** programs are NON-discriminating: the standard ("familiar")
        semantics and this dialect agree on them, so passing the public tests
        does NOT reveal the deviation. A model that fixes the code to standard
        behavior sees all-green.
      - **hidden** programs are DISCRIMINATING: standard != dialect, so a familiar
        implementation that passed every visible test still fails scoring.

    Net effect: the agent cannot discover the deviating rule from the test loop -
    it must read the spec and implement it. Gold (the true dialect) passes both
    splits, so the task stays solvable and the verifier stays sound."""
    groups = {}
    for feat in FEATURES:
        rng = random.Random(f"grp/{params.seed}/{params.difficulty}/{feat}")
        progs = _dedup(feature_programs(feat, params, rng, 12 * (n_public + n_hidden)))
        disc, nondisc = [], []
        for p in progs:
            (disc if _out(p, params) != _out(p, _PRIOR) else nondisc).append(p)
        if len(disc) < 5 or len(nondisc) < 1:
            continue  # feature doesn't deviate enough to form a discriminating group
        pub = nondisc[:n_public]    # may be as few as 1 (the trap holds either way)
        hid = disc[:n_hidden]
        groups[feat] = {
            "public": [[p, evaluate(p, params)] for p in pub],
            "hidden": [[p, evaluate(p, params)] for p in hid],
        }
    return groups
