"""Per-seed SURFACE: invented, contamination-free syntax for one instance.

Keyword spellings, comment markers, string delimiter and the VOID token name are
all randomized from invented (pronounceable but meaningless) ASCII tokens, so no
two instances look alike and nothing matches real SQL or real words. Semantics
live in SemConfig; surface is pure spelling.
"""

from dataclasses import dataclass

_CANON = ["FETCH", "FROM", "MESH", "ON", "KEEP", "AND", "OR", "NOT"]
_CONS = "BDFGKLMNPRSTVZ"
_VOWS = "AEIOU"
# real SQL / english tokens to avoid colliding with (lowercased compare)
_FORBIDDEN = {
    "select", "from", "where", "join", "on", "and", "or", "not", "null",
    "void", "table", "group", "order", "having", "distinct", "as", "in",
    "fetch", "mesh", "keep", "grab", "weave", "sift",
}


def _word(rng, syll):
    w = "".join(rng.choice(_CONS) + rng.choice(_VOWS) for _ in range(syll))
    return w


def _fresh_word(rng, used, syll):
    for _ in range(200):
        w = _word(rng, syll)
        if w.lower() not in _FORBIDDEN and w not in used:
            used.add(w)
            return w
    raise RuntimeError("could not mint a fresh keyword")


@dataclass(frozen=True)
class Surface:
    kw: dict           # canonical -> invented spelling (FETCH..NOT)
    void_name: str     # spelling of the VOID literal keyword
    line_comment: str  # e.g. "~~"
    block_open: str    # e.g. "<#"
    block_close: str   # e.g. "#>"
    string_delim: str  # e.g. "'"

    def spell(self, canon):
        return self.kw[canon]


_LINE = ["~~", "::", "##", "//"]
_BLOCK = [("<#", "#>"), ("(*", "*)"), ("{-", "-}"), ("/*", "*/")]
_DELIM = ["'", "`", "|"]


def make_surface(rng):
    used = set()
    kw = {c: _fresh_word(rng, used, rng.choice([2, 3])) for c in _CANON}
    void_name = _fresh_word(rng, used, rng.choice([2, 3]))
    lc = rng.choice(_LINE)
    bo, bc = rng.choice(_BLOCK)
    delim = rng.choice(_DELIM)
    return Surface(kw=kw, void_name=void_name, line_comment=lc,
                   block_open=bo, block_close=bc, string_delim=delim)
