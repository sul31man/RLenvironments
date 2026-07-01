"""Stage 5: optimize(plan, ast, db, indexes=None) -> logical plan that preserves
results under THIS instance's semantics and lowers estimated cost."""


def optimize(plan, ast, db, indexes=None):
    raise NotImplementedError("Stage 5: optimize")
