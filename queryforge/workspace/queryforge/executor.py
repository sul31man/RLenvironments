"""Stage 3: naive executor. execute(plan, db) -> list of row tuples.
Enforce THIS instance's VOID rule, collapse boundaries and MESH match/outer form."""

from .qfcore import VOID  # noqa: F401


def collapse(rows):
    raise NotImplementedError("Stage 3: collapse")


def eval_pred(node, columns, row):
    raise NotImplementedError("Stage 3: eval_pred")


def is_truthy(value, context):
    raise NotImplementedError("Stage 3: is_truthy")


def mesh_join(left, right, on):
    raise NotImplementedError("Stage 3: mesh_join")


def execute(plan, db):
    raise NotImplementedError("Stage 3: execute")
