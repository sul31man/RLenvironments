"""Stage 2: build_logical_plan(ast) -> logical plan (Scan/MeshOp/KeepOp/ProjectOp).
Encode THIS instance's join GROUPING (right-to-left vs left-to-right) per the spec."""

from .qfast import KeepOp, MeshOp, ProjectOp, Scan  # noqa: F401


def build_logical_plan(ast):
    raise NotImplementedError("Stage 2: build_logical_plan")
