"""SemConfig: the per-seed semantics of one QueryForge instance.

K = 7 semantic families are ALWAYS active and non-prior in every instance
(constant difficulty); the seed picks each family's FORM. The 5 original
families plus 2 HARDENING families (cross-type comparison coercion + projection
VOID-folding) that models systematically mis-implement, widening the
must-all-hold conjunction so best@3 drops.

Pure ASCII. Standard library only. No real-DB terms.
"""

from dataclasses import dataclass

# ---- the naive SQL-prior each family fights (used by the degraded ladder) ----
PRIOR = {
    "grouping": "LEFT_DEEP",     # left-to-right
    "preserve": "INNER",         # drop non-matches
    "pick": "ALL",               # all matches (we instead pick ONE occurrence)
    "void": "FALSY",             # unknown is dropped
    "collapse": "BAG",           # collapse only on explicit DISTINCT
    "coerce": "TYPE_VOID",       # cross-type compare -> unknown/error
    "projvoid": "VOID_DISTINCT",  # VOID equals VOID at projection (SQL DISTINCT)
}

# ---- the non-prior FORMS the seed chooses from (all fight the prior) ----
FORMS = {
    "grouping": ["RIGHT_DEEP"],
    "preserve": ["LEFT", "RIGHT"],
    "pick": ["FIRST", "LAST"],
    "void": ["TRUTHY_ALL", "TRUTHY_FILTER_ONLY", "TRUTHY_JOIN_ONLY"],
    "collapse": ["EAGER_ALL", "PROJECT_ONLY", "SCAN_AND_PROJECT"],
    # HARDENING families:
    "coerce": ["INT_LT_STR", "STR_LT_INT", "BY_STRFORM"],
    "projvoid": ["VOID_UNIQUE", "VOID_DROP"],
}


@dataclass(frozen=True)
class SemConfig:
    grouping: str
    preserve: str
    pick: str
    void: str
    collapse: str
    coerce: str = "BY_STRFORM"     # cross-type (INT vs STR) comparison rule
    projvoid: str = "VOID_DISTINCT"  # how VOID cells behave at projection

    # ---- derived semantic helpers (used by both interpreters) ----
    def void_truthy_in(self, context):
        if self.void == "FALSY":          # degraded-ladder sentinel only
            return False
        if self.void == "TRUTHY_ALL":
            return True
        if self.void == "TRUTHY_FILTER_ONLY":
            return context == "filter"
        if self.void == "TRUTHY_JOIN_ONLY":
            return context == "join"
        raise ValueError("bad void form %r" % self.void)

    def collapses_at(self, boundary):
        if self.collapse == "BAG":        # degraded-ladder sentinel only
            return False
        if self.collapse == "EAGER_ALL":
            return True
        if self.collapse == "PROJECT_ONLY":
            return boundary == "project"
        if self.collapse == "SCAN_AND_PROJECT":
            return boundary in ("scan", "project")
        raise ValueError("bad collapse form %r" % self.collapse)

    def cross_cmp(self, a, b, op):
        """Compare a CROSS-TYPE pair (one int, one str; neither VOID) by this
        instance's coercion rule. Returns True/False, or VOID for the prior."""
        if self.coerce == "TYPE_VOID":        # naive prior / degraded sentinel
            from .qfcore import VOID
            return VOID
        if self.coerce == "BY_STRFORM":
            sa, sb = str(a), str(b)
            return {"=": sa == sb, "<>": sa != sb, "<": sa < sb, ">": sa > sb,
                    "<=": sa <= sb, ">=": sa >= sb}[op]
        # INT_LT_STR / STR_LT_INT: a total order over the two types; no cross eq
        int_rank = 0 if self.coerce == "INT_LT_STR" else 1
        ra = int_rank if isinstance(a, int) else (1 - int_rank)
        rb = int_rank if isinstance(b, int) else (1 - int_rank)
        return {"=": False, "<>": True, "<": ra < rb, ">": ra > rb,
                "<=": ra < rb, ">=": ra > rb}[op]

    @property
    def index_order(self):
        return self.pick

    def as_dict(self):
        return {
            "grouping": self.grouping, "preserve": self.preserve,
            "pick": self.pick, "void": self.void, "collapse": self.collapse,
            "coerce": self.coerce, "projvoid": self.projvoid,
        }


# The original hand-verified instance's semantics -- the anchor. coerce is never
# exercised by Q1..Q5 (no cross-type compares) and projvoid=VOID_DISTINCT keeps
# the VOID rows (so Q3's (2,VOID,...) row survives), so the anchor still
# reproduces Q1..Q5 byte-for-byte.
ANCHOR = SemConfig(
    grouping="RIGHT_DEEP", preserve="LEFT", pick="FIRST",
    void="TRUTHY_ALL", collapse="EAGER_ALL",
    coerce="BY_STRFORM", projvoid="VOID_DISTINCT",
)


def pick_form(rng):
    return SemConfig(
        grouping=rng.choice(FORMS["grouping"]),
        preserve=rng.choice(FORMS["preserve"]),
        pick=rng.choice(FORMS["pick"]),
        void=rng.choice(FORMS["void"]),
        collapse=rng.choice(FORMS["collapse"]),
        coerce=rng.choice(FORMS["coerce"]),
        projvoid=rng.choice(FORMS["projvoid"]),
    )

# QFG_ORACLE_SENTINEL_a7d2f9c4e1  (generator/oracle marker; must never appear in workspace/)
