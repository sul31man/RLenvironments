"""Stage 1: parser. Implement tokenize(src) and parse(src) for the keyword
spellings, comment markers, string delimiter and VOID token given in THIS task's
spec. Return the qfast node types. qfcore/qfast are given -- do not edit them."""

from .qfast import (  # noqa: F401
    And, ColRef, Compare, IntLit, Or, Query, Star, StrLit, VoidLit,
)


class ParseError(Exception):
    def __init__(self, msg, pos=None):
        super().__init__(msg)
        self.pos = pos


def tokenize(src):
    raise NotImplementedError("Stage 1: tokenize")


def parse(src):
    """str -> canonical query AST: ('Query', proj, source, meshes, keep)."""
    raise NotImplementedError("Stage 1: parse")
