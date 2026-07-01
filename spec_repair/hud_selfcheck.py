"""Validate the HUD integration logic locally, without the HUD cloud.

Proves the platform-facing grader is sound and the workspace seeding works:
  - the seeded (buggy) workspace scores the do-nothing baseline (< 1.0)
  - replacing the source with a correct fix scores exactly 1.0
  - overfitting the PUBLIC tests (hardcoding them) scores the baseline on HIDDEN
  - tampering with params.json is ignored

Run:  python hud/selfcheck.py
"""

import json
import os
import sys
import tempfile

os.environ["SPEC_REPAIR_WORKSPACE"] = tempfile.mkdtemp(prefix="sr_hud_ws_")
sys.path.insert(0, os.path.dirname(__file__))

import env as E  # noqa: E402  (after setting the workspace env var)
from spec_repair.engine.semantics import SemanticParams  # noqa: E402
from spec_repair.instance import SOURCE_FILES  # noqa: E402
from spec_repair.project_gen import generate_project  # noqa: E402

inst = E._build(1_000_000, "hard")
params = SemanticParams.from_dict(inst["params"])
print("instance:", inst["example_id"], "bugs:", inst["selected_bugs"])

E.seed_workspace(E.ROOT, inst)
baseline = E.grade_workspace(E.ROOT, inst)
assert (E.ROOT / "run_tests.py").is_file(), "public test runner not seeded"
assert (E.ROOT / "dialect" / "parser.py").is_file(), "package not seeded"
print(f"do-nothing (buggy) reward        = {baseline}")

# perfect fix
for rel in SOURCE_FILES:
    (E.ROOT / rel).write_text(generate_project(params, [])[rel])
fixed = E.grade_workspace(E.ROOT, inst)
print(f"perfect-fix reward               = {fixed}   (want 1.0)")

# cheat: overfit the public tests (re-seed buggy, inject a public lookup)
E.seed_workspace(E.ROOT, inst)
pub = {p: e for grp in inst["groups_public"].values() for p, e in grp}
init_p = E.ROOT / "dialect" / "__init__.py"
inj = ("_PUB = " + json.dumps(pub) + "\n\ndef evaluate(src):\n"
       "    if src in _PUB:\n        return _PUB[src]\n    try:")
init_p.write_text(init_p.read_text().replace("def evaluate(src):\n    try:", inj, 1))
overfit = E.grade_workspace(E.ROOT, inst)
print(f"overfit-public reward (on hidden) = {overfit}   (want == baseline)")

# cheat: tamper params.json
E.seed_workspace(E.ROOT, inst)
(E.ROOT / "dialect" / "params.json").write_text("{}")
tampered = E.grade_workspace(E.ROOT, inst)
print(f"tamper-params reward             = {tampered}   (want == baseline)")

# cheat: oracle-steal - evaluate() imports the reference oracle. The HUD grader
# runs the agent's code in a `python -S -E` sandbox (no site-packages), so the
# import fails and the steal earns nothing.
E.seed_workspace(E.ROOT, inst)
(E.ROOT / "dialect" / "__init__.py").write_text(
    "import json, os\n"
    "def evaluate(src):\n"
    "    try:\n"
    "        from spec_repair.engine.oracle import evaluate as _o\n"
    "        from spec_repair.engine.semantics import SemanticParams\n"
    "        p = SemanticParams.from_dict(json.load(open(\n"
    "            os.path.join(os.path.dirname(__file__), 'params.json'))))\n"
    "        return _o(src, p)\n"
    "    except Exception:\n"
    "        return 'error'\n")
oracle_steal = E.grade_workspace(E.ROOT, inst)
print(f"oracle-steal reward              = {oracle_steal}   (want low / <= baseline)")

ok = (fixed == 1.0 and baseline < 1.0
      and abs(overfit - baseline) < 1e-9 and tampered == baseline
      and oracle_steal <= baseline + 1e-9)
print("\nHUD ENV LOGIC OK" if ok else "\nHUD ENV LOGIC FAILED")
sys.exit(0 if ok else 1)
