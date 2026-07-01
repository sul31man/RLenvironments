"""spec_repair - a long-horizon, tool-using RL environment for coding.

The agent debugs a buggy multi-module interpreter package until a hidden,
grouped test suite passes. The pure-Python core (engine, project_gen, testgen,
instance, sandbox) has no third-party deps; the verifiers integration in
environment.py is imported lazily.
"""

from __future__ import annotations

__version__ = "0.1.0"


def load_environment(**kwargs):
    from .environment import load_environment as _load

    return _load(**kwargs)
