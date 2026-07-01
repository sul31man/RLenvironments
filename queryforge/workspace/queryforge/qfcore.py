"""QueryForge shared core: the VOID value and the in-memory Table.

This module is GIVEN to the agent unchanged. It defines only the data
substrate; none of the four QueryForge invariants live here. The agent must
implement collapse, VOID-truthiness, right-to-left joins and insertion-order
resolution itself, inside the stage modules.

Pure ASCII. No third-party imports.
"""

import builtins as _builtins


class _Void:
    """The VOID value (NULL-equivalent). A single shared sentinel.

    VOID is a *value* any cell may hold, not a type. It is hashable and equal
    only to itself, so structural row de-duplication treats VOID == VOID.

    The sentinel is shared PROCESS-WIDE (stashed in ``builtins``) so that
    independently imported copies of this GIVEN module -- the agent's workspace
    copy and the grader's -- resolve to the VERY SAME object. Without this, two
    copies would each mint their own VOID and ``is``/``==`` would silently
    disagree across them (the agent's correct VOID-fill rows would mismatch the
    oracle, and ``cell is VOID`` against the supplied db would never fire). With
    it, ``is``, ``==`` and hashing all agree across copies. Its behaviour inside
    predicates (3-valued / truthy) is NOT defined here -- that is invariant 2,
    which the agent implements in the executor.
    """

    __slots__ = ()
    _KEY = "__QFG_VOID_SINGLETON__"

    def __new__(cls):
        existing = getattr(_builtins, cls._KEY, None)
        if existing is None:
            existing = super().__new__(cls)
            setattr(_builtins, cls._KEY, existing)
        return existing

    def __repr__(self):
        return "VOID"

    def __reduce__(self):
        return (_get_void, ())


def _get_void():
    return VOID


VOID = _Void()


class Table:
    """A named, ordered, in-memory table.

    ``rows`` are stored in INSERTION ORDER (the order passed in). That order is
    load-bearing for invariant 4 (insertion-order match/index resolution): do
    not sort it. Cells are int, str, or VOID.
    """

    __slots__ = ("name", "columns", "rows")

    def __init__(self, name, columns, rows):
        self.name = str(name)
        self.columns = [str(c) for c in columns]
        self.rows = [tuple(r) for r in rows]
        width = len(self.columns)
        for i, r in enumerate(self.rows):
            if len(r) != width:
                raise ValueError(
                    "row %d of table %r has arity %d, expected %d"
                    % (i, self.name, len(r), width)
                )

    def __repr__(self):
        return "Table(%r, %r, rows=%d)" % (self.name, self.columns, len(self.rows))
