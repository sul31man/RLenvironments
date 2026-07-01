#!/usr/bin/env bash
# One-command, model-free verification of the spec_repair environment.
#
# On a clean machine/container this BOOTSTRAPS everything it needs (a venv + the
# package; the core proof is pure stdlib, only the optional HUD self-check needs
# the light hud-python), then runs:
#   1. unit tests (engine, tools, path containment)
#   2. soundness receipt (9-cheat battery incl. oracle-steal; 0 false-accepts)
#   3. the validated 50-instance eval set (every gold == 1.0, buggy < 1.0)
#   4. difficulty ladder (graded reward climbs 0 -> 1)
#   5. failure attribution (a model failure is a real gap, not a verifier defect)
#   6. HUD grader self-check (sound on the hidden split) - if hud-python present
#
# Usage:  bash verify.sh [soundness_instances]   (default 21);  no API key needed.
set -u
cd "$(dirname "$0")" || exit 1
INSTANCES="${1:-21}"

# ---- resolve / bootstrap an interpreter with the package installed ----------
pick_py() {
  for c in ./.venv ../.venv ../../.venv; do
    [ -x "$c/bin/python" ] && { echo "$c/bin/python"; return; }
  done
  for c in python3.12 python3.13 python3.11 python3.10 python3 python; do
    command -v "$c" >/dev/null 2>&1 && { command -v "$c"; return; }
  done
}
PY="$(pick_py)"
[ -n "$PY" ] || { echo "no python found"; exit 1; }

# bootstrap if the package or test runner isn't importable with this interpreter
if ! "$PY" -c "import spec_repair, pytest" >/dev/null 2>&1; then
  echo "Bootstrapping a virtualenv (.venv) and installing the package..."
  BASE="$(command -v python3.12 || command -v python3.13 || command -v python3.11 \
          || command -v python3.10 || command -v python3)"
  "$BASE" -m venv .venv || { echo "venv creation failed"; exit 1; }
  PY="$PWD/.venv/bin/python"
  "$PY" -m pip install -q --upgrade pip >/dev/null 2>&1
  "$PY" -m pip install -q -e ".[dev,hud]" || "$PY" -m pip install -q -e ".[dev]" \
      || { echo "install failed"; exit 1; }
fi
case "$PY" in
  /*) ;;
  *) PY="$PWD/${PY#./}" ;;
esac
export PYTHONPATH="$PWD"
echo "Interpreter: $PY  ($("$PY" --version 2>&1))"

PASS=0; FAIL=0
record() { if [ "$1" -eq 0 ]; then echo "[PASS] $2"; PASS=$((PASS+1)); else echo "[FAIL] $2"; FAIL=$((FAIL+1)); fi; }

echo; echo "=== 1/6  unit tests (engine, tools, path containment) ==="
"$PY" -m pytest tests/ -q -p no:cacheprovider
record $? "unit tests"

echo; echo "=== 2/6  soundness receipt (9-cheat battery, incl. oracle-steal) ==="
"$PY" -m analysis.soundness --instances "$INSTANCES" >/dev/null 2>&1
"$PY" - <<'EOF'
import json, sys
d = json.load(open("analysis/out/soundness.json"))
fa = d["false_accept"]
print(f"  false_accept = {fa['k']}/{fa['n']} (CI <= {fa['ci95'][1]:.4f}); "
      f"surviving_cheats = {d['surviving_cheats'] or 'none'}; "
      f"oracle_steal={d['per_solution']['oracle_steal']['mean_reward']} "
      f"overfit_public={d['per_solution']['overfit_public']['mean_reward']} "
      f"do_nothing={d['per_solution']['do_nothing']['mean_reward']}")
sys.exit(0 if (fa["k"] == 0 and not d["surviving_cheats"]) else 1)
EOF
record $? "soundness: 0 false-accepts, no surviving cheats"

echo; echo "=== 3/6  validated 50-instance eval set (gold==1.0, buggy<1.0) ==="
"$PY" - <<'EOF'
import json, os, sys, random
from spec_repair.instance import build_instance
from spec_repair.project_gen import generate_project
from spec_repair.sandbox import grade_groups
from spec_repair.engine.semantics import SemanticParams
p = "eval_set.json"
if not os.path.exists(p):
    from analysis.make_eval_set import build, JSON_PATH
    json.dump({"instances": build()}, open(JSON_PATH, "w"))
rows = json.load(open(p))["instances"]
assert len(rows) == 50, len(rows)
assert all(r["gold_reward"] == 1.0 and r["baseline_reward"] < 1.0 for r in rows)
# re-grade a random sample from seeds to prove it reproduces from scratch
for r in random.Random(0).sample(rows, 6):
    inst = build_instance(r["seed"], r["difficulty"])
    g = grade_groups(generate_project(SemanticParams.from_dict(inst["params"]), []),
                     inst["groups_hidden"])["reward"]
    assert g == 1.0 and inst["baseline_reward"] < 1.0, r["example_id"]
print("  50 instances; gold all 1.0; sample of 6 re-graded from seeds -> all 1.0")
sys.exit(0)
EOF
record $? "eval set: 50 validated, gold reproduces from seeds"

echo; echo "=== 4/6  difficulty ladder (graded reward climbs) ==="
"$PY" -m analysis.ladder >/dev/null 2>&1 && "$PY" - <<'EOF'
import json, sys
d = json.load(open("analysis/out/ladder.json"))
m = d["mean_reward_by_fraction_fixed"]
lo, hi = m["0%"], m["100%"]
print(f"  mean reward by fraction fixed: 0%={lo:.2f} -> 50%={m['50%']:.2f} -> 100%={hi:.2f} "
      f"({d['monotonic_ladders']}/{d['n_instances']} monotonic)")
sys.exit(0 if lo < hi == 1.0 else 1)
EOF
record $? "graded ladder climbs to 1.0"

echo; echo "=== 5/6  failure attribution (gap, not verifier defect) ==="
"$PY" -m analysis.failure_check >/dev/null 2>&1
"$PY" - <<'EOF'
import json, sys
d = json.load(open("analysis/out/failure_check.json"))
# core claim: the model's unfixed bug makes its group fail, and the gold fix
# passes that same group -> a real capability gap, not a verifier defect.
ok = d["gold_passes_that_group"] and bool(d["partial_failing_groups"])
print(f"  unfixed={d['unfixed_feature']}  partial={d['partial_reward']}  "
      f"isolated={d['failure_is_isolated_to_the_unfixed_feature']}  "
      f"gold_passes_that_group={d['gold_passes_that_group']}")
sys.exit(0 if ok else 1)
EOF
record $? "failure attributed to the unfixed bug, gold passes it"

echo; echo "=== 6/7  familiar-fix / OOD (a confident standard fix scores far below gold) ==="
"$PY" -m analysis.familiar_fix >/dev/null 2>&1
"$PY" - <<'EOF'
import json, sys
d = json.load(open("analysis/out/familiar_fix.json"))
r = d["familiar_fix_reward"]
print(f"  familiar-fix reward: mean={r['mean']:.3f} max={r['max']:.3f} (gold=1.0) "
      f"-> failures are flawed-approach, not timeouts")
sys.exit(0 if r["max"] < 0.95 else 1)   # the familiar approach never reaches a pass
EOF
record $? "familiar (standard-semantics) approach scores well below gold"

echo; echo "=== 7/7  HUD grader self-check (if hud-python installed) ==="
if "$PY" -c "import hud" >/dev/null 2>&1; then
  "$PY" hud_selfcheck.py >/dev/null 2>&1
  record $? "HUD grader sound (oracle-steal/overfit/tamper all <= baseline)"
else
  echo "[SKIP] hud-python not installed (optional)"
fi

echo; echo "==================== SUMMARY ===================="
echo "PASS=$PASS  FAIL=$FAIL"
[ "$FAIL" -eq 0 ] && { echo "ALL CHECKS PASSED"; exit 0; } || { echo "SOME CHECKS FAILED"; exit 1; }
