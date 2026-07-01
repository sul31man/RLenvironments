"""Stage 4: cost-based re-planning (mid-course correction). run(plan,db,indexes)
must return EXACTLY what Stage 3's execute returns; the index must reproduce the
SAME match occurrence (FIRST/LAST per spec) as the scan."""


def build_index(table, col):
    raise NotImplementedError("Stage 4: build_index")


def estimate_cost(plan, db):
    raise NotImplementedError("Stage 4: estimate_cost")


def physical_plan(plan, db, indexes=None):
    raise NotImplementedError("Stage 4: physical_plan")


def execute_physical(phys, db):
    raise NotImplementedError("Stage 4: execute_physical")


def run(plan, db, indexes=None):
    raise NotImplementedError("Stage 4: run")
