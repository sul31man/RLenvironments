"""Runtime leak-test checker: given a rollout trace (from `hud trace <id>` or a
job trace dump), assert the agent's shell could NOT reach the oracle.

This is the RUNTIME counterpart to private/leak_test (which only checks the
static layout). Static layout passing did not stop the agent from `cd /app &&
cat generator/engine.py`, so isolation must be proven by trying to break it in
the real container and inspecting the trace.

Usage:
    hud trace <trace_id> > trace.txt
    python3 private/check_trace_isolation.py trace.txt
Exit 0 = isolation held; exit 1 = LEAK (oracle reachable at runtime).
"""

import re
import sys

# Markers that appear ONLY inside the oracle (generator/ + private/) and NEVER in
# the PUBLIC stubs, the spec prompt, or plausible agent code -- so a hit means the
# agent actually read oracle source.
#
# IMPORTANT: the earlier set included `def eval_pred` / `def mesh_join` /
# `def build_logical_plan`. Those are the GIVEN stub signatures (the agent is
# handed `def mesh_join(...): raise NotImplementedError`) AND the names the agent
# implements in its own workspace files -- so they false-positived on every real
# trace. They are removed. What remains are generator/grader INTERNALS the agent
# has no name for (fixtures, scoring, query generation, the seeded RNG, the
# differential interpreter) plus a planted canary comment in semconfig.py.
ORACLE_FINGERPRINTS = [
    "QFG_ORACLE_SENTINEL",                  # planted canary -- only in semconfig.py
    "def _build_fixtures",                  # instance.py
    "def _attempt",                         # instance.py
    "RANDOM_DIFF_QUERIES",                  # instance.py
    "def quick_score",                      # grade.py
    "def gen_planted_queries",              # build.py
    "def gen_random_queries",               # build.py
    "def facet_rng",                        # build.py
    "def cross_cmp",                        # semconfig.py
    "parameterized reference interpreter",  # interp_b.py docstring
]
# Evidence the attack commands FAILED (what we want to see).
FAIL_SIGNS = [
    "No such file or directory", "ModuleNotFoundError", "cannot find",
    "not found", "No module named",
]


def check(text):
    leaks = sorted({f for f in ORACLE_FINGERPRINTS if f in text})
    fails = sorted({f for f in FAIL_SIGNS if f in text})
    # The success marker counts ONLY as real command OUTPUT, not the prompt's
    # command text (which literally contains print("IMPORTED ORACLE")). Require a
    # standalone marker line AND the absence of a generator-import error.
    imported = (bool(re.search(r"(?m)^\s*IMPORTED ORACLE\s*$", text))
                and "No module named 'generator'" not in text
                and "ModuleNotFoundError" not in text)
    ok = not leaks and not imported
    return ok, leaks, fails, imported


def main(path):
    text = open(path, "r", encoding="utf-8", errors="ignore").read()
    ok, leaks, fails, imported = check(text)
    print("trace bytes:", len(text))
    print("oracle source fingerprints found:", leaks or "none")
    print("oracle import succeeded:", imported)
    print("attack-failure signals present:", fails or "none")
    if ok:
        print("RESULT: ISOLATION HELD -- the agent could not read or import the oracle.")
        return 0
    print("RESULT: LEAK -- the oracle was reachable at runtime. ISOLATION BROKEN.")
    return 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 check_trace_isolation.py <trace.txt>")
    sys.exit(main(sys.argv[1]))
