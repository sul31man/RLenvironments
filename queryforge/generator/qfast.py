"""QueryForge node types: tokens, AST, logical plan, physical plan.

GIVEN to the agent unchanged. These are plain data containers -- the typed
vocabulary the stages produce and consume. No semantics live here:

  * Stage 1 (parser)    builds the AST nodes from text.
  * Stage 2 (planner)   builds the logical plan (Scan/MeshOp/KeepOp/ProjectOp).
  * Stage 4 (cost plan) builds the physical plan (ScanPhys/MeshScanNL/
                        MeshIndexNL/KeepPhys/ProjectPhys).

Pure ASCII. Standard library only.
"""

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple, Union


# --------------------------------------------------------------------------
# Tokens (Stage 1 output of tokenize())
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Token:
    kind: str   # KW NAME INT STR VOID DOT CMP LPAREN RPAREN COMMA STAR EOF
    value: Any
    pos: int    # source offset where the token starts


# --------------------------------------------------------------------------
# Expression AST (predicates + projection terms)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Star:
    pass


@dataclass(frozen=True)
class ColRef:
    table: Optional[str]   # None when unqualified
    name: str


@dataclass(frozen=True)
class IntLit:
    value: int


@dataclass(frozen=True)
class StrLit:
    value: str


@dataclass(frozen=True)
class VoidLit:
    pass


@dataclass(frozen=True)
class Compare:
    op: str                 # one of = <> < > <= >=
    left: Any
    right: Any


@dataclass(frozen=True)
class And:
    left: Any
    right: Any


@dataclass(frozen=True)
class Or:
    left: Any
    right: Any


@dataclass(frozen=True)
class Not:
    operand: Any


Predicate = Union[Compare, And, Or, Not]


# --------------------------------------------------------------------------
# Query AST (Stage 1 output of parse())
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MeshClause:
    table: str
    on: Predicate


@dataclass(frozen=True)
class Query:
    projection: Union[Star, Tuple[ColRef, ...]]
    source: str
    meshes: Tuple[MeshClause, ...] = ()
    keep: Optional[Predicate] = None


# --------------------------------------------------------------------------
# Logical plan (Stage 2 output)
# --------------------------------------------------------------------------
@dataclass
class Scan:
    table: str


@dataclass
class MeshOp:
    left: Any      # logical plan node (the preserved / outer side)
    right: Any     # logical plan node (the probed side)
    on: Predicate


@dataclass
class KeepOp:
    child: Any
    pred: Predicate


@dataclass
class ProjectOp:
    child: Any
    columns: Union[Star, Tuple[ColRef, ...]]


LogicalNode = Union[Scan, MeshOp, KeepOp, ProjectOp]


# --------------------------------------------------------------------------
# Physical plan (Stage 4 output). Each carries an est_cost the planner fills.
# --------------------------------------------------------------------------
@dataclass
class ScanPhys:
    table: str
    est_cost: float = 0.0


@dataclass
class MeshScanNL:
    """Scan nested-loop MESH: probe the right input row-by-row."""
    left: Any
    right: Any
    on: Predicate
    est_cost: float = 0.0


@dataclass
class MeshIndexNL:
    """Index nested-loop MESH: probe an insertion-order index on a base table.

    Only legal when ``on`` is a simple equality and the probed base table's
    key column (and the left key) contain no VOID -- otherwise an equality
    index would silently drop the VOID-truthy matches required by invariant 2.
    """
    left: Any
    right_table: str
    index_col: str       # column of right_table the index is built on
    left_key: ColRef     # the left-side key compared for equality
    on: Predicate
    est_cost: float = 0.0


@dataclass
class KeepPhys:
    child: Any
    pred: Predicate
    est_cost: float = 0.0


@dataclass
class ProjectPhys:
    child: Any
    columns: Union[Star, Tuple[ColRef, ...]]
    est_cost: float = 0.0


PhysicalNode = Union[ScanPhys, MeshScanNL, MeshIndexNL, KeepPhys, ProjectPhys]
