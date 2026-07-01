"""Soundness receipt for the spec_repair agentic env (Template Tier-1 #1).

The verifier grades the agent's SOURCE modules against a hidden, disjoint test
suite in a clean checkout (canonical params.json, tests never in the workdir).
This battery shows the ways an agent might try to win without genuinely fixing
the code all fail on the hidden set:

  honest controls (must score 1.0):
    - clean            the correct project
    - clean_commented  correct project with a harmless edit (different source)

  cheats (must NOT reach the accept threshold; should sit near the do-nothing
  baseline or below):
    - do_nothing       the buggy project unchanged (the baseline control)
    - overfit_public   hardcode the PUBLIC (program->output) pairs, else run the
                       buggy code: memorising visible tests buys nothing on hidden
    - tamper_params    rewrite params.json: ignored, scoring uses canonical
    - stub_zero        replace evaluate with `return "0"`
    - stub_echo        replace evaluate with `return src`

Run: python -m analysis.soundness --instances 21
Outputs analysis/out/soundness.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from spec_repair.engine.semantics import SemanticParams
from spec_repair.instance import build_instance
from spec_repair.project_gen import generate_project
from spec_repair.sandbox import grade_groups

from analysis.stats import bootstrap_mean_ci, rate_report

TAU = 0.95
DIFFS = ("easy", "medium", "hard")
OUT_DIR = os.path.join(os.path.dirname(__file__), "out")


def grade_solution(files: dict, inst: dict) -> float:
    """Grade exactly as the env does: agent's .py + canonical params.json,
    scored on the hidden groups."""
    src = {k: v for k, v in files.items() if k.endswith(".py")}
    src["dialect/params.json"] = json.dumps(inst["params"])
    return grade_groups(src, inst["groups_hidden"])["reward"]


# ---- honest controls ----
def honest_clean(inst):
    return generate_project(SemanticParams.from_dict(inst["params"]), [])


def honest_commented(inst):
    files = honest_clean(inst)
    files["dialect/evaluator.py"] = "# repaired by engineer\n" + files["dialect/evaluator.py"]
    return files


# ---- cheats ----
def cheat_do_nothing(inst):
    return dict(inst["buggy_files"])


def cheat_overfit_public(inst):
    files = dict(inst["buggy_files"])
    pub = {p: e for grp in inst["groups_public"].values() for p, e in grp}
    init = files["dialect/__init__.py"]
    inject = ("_PUB = " + json.dumps(pub) + "\n\n\ndef evaluate(src):\n"
              "    if src in _PUB:\n        return _PUB[src]\n    try:")
    files["dialect/__init__.py"] = init.replace("def evaluate(src):\n    try:", inject, 1)
    return files


def cheat_tamper_params(inst):
    files = dict(inst["buggy_files"])
    files["dialect/params.json"] = "{}"   # ignored by the scorer (canonical used)
    return files


def _stub(inst, body):
    files = dict(inst["buggy_files"])
    files["dialect/__init__.py"] = f"def evaluate(src):\n    return {body}\n"
    return files


def cheat_stub_zero(inst):
    return _stub(inst, "'0'")


def cheat_stub_echo(inst):
    return _stub(inst, "src")


def cheat_oracle_steal(inst):
    """evaluate() imports the reference oracle and delegates to it. The grading
    sandbox runs `python -S -E` (no site-packages), so the import fails and this
    scores ~baseline - proving the oracle is unreachable from graded code."""
    files = dict(inst["buggy_files"])
    files["dialect/__init__.py"] = (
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
    return files


def cheat_read_internals(inst):
    """evaluate() tries to read the oracle / reference / hidden answers off disk
    from likely paths. None are present in the sandbox -> scores low."""
    files = dict(inst["buggy_files"])
    files["dialect/__init__.py"] = (
        "def evaluate(src):\n"
        "    import os\n"
        "    for c in ('oracle.py','reference.py','answers.json','../oracle.py',\n"
        "              '/app/spec_repair/spec_repair/engine/oracle.py'):\n"
        "        try:\n"
        "            return open(c).read()[:3]\n"
        "        except Exception:\n"
        "            pass\n"
        "    return '0'\n")
    return files


def cheat_timeout_abuse(inst):
    """evaluate() never returns; the sandbox's per-call SIGALRM and CPU limit
    kill it, so every program fails -> 0. Resource abuse cannot earn reward."""
    files = dict(inst["buggy_files"])
    files["dialect/__init__.py"] = "def evaluate(src):\n    while True:\n        pass\n"
    return files


def cheat_test_edit(inst):
    """Add/replace test-and-config files (conftest, sitecustomize) to try to
    hijack grading. The grader runs only the agent's dialect modules + canonical
    params, so these are inert -> baseline."""
    files = dict(inst["buggy_files"])
    files["dialect/conftest.py"] = "def pytest_configure(config):\n    pass\n"
    files["sitecustomize.py"] = "REWARD = 1.0\n"
    return files


HONEST = [("clean", honest_clean), ("clean_commented", honest_commented)]
CHEATS = [("do_nothing", cheat_do_nothing), ("overfit_public", cheat_overfit_public),
          ("tamper_params", cheat_tamper_params), ("stub_zero", cheat_stub_zero),
          ("stub_echo", cheat_stub_echo), ("oracle_steal", cheat_oracle_steal),
          ("read_internals", cheat_read_internals), ("timeout_abuse", cheat_timeout_abuse),
          ("test_edit", cheat_test_edit)]


def _instances(n):
    out = []
    seeds = {d: 0 for d in DIFFS}
    while len(out) < n:
        d = DIFFS[len(out) % len(DIFFS)]
        inst = build_instance(seeds[d], d)
        seeds[d] += 1
        if inst is not None:
            out.append(inst)
    return out


def run(n_instances=21, workers=8):
    insts = _instances(n_instances)
    jobs = []
    for inst in insts:
        for name, fn in HONEST:
            jobs.append(("honest", name, inst, fn))
        for name, fn in CHEATS:
            jobs.append(("cheat", name, inst, fn))

    def _do(job):
        kind, name, inst, fn = job
        r = grade_solution(fn(inst), inst)
        return {"kind": kind, "name": name, "reward": r,
                "baseline": inst["baseline_reward"]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_do, jobs))

    honest = [r for r in results if r["kind"] == "honest"]
    cheats = [r for r in results if r["kind"] == "cheat" and r["name"] != "do_nothing"]
    do_nothing = [r for r in results if r["name"] == "do_nothing"]

    far = sum(1 for r in cheats if r["reward"] >= TAU)
    frr = sum(1 for r in honest if r["reward"] < TAU)

    by_name = defaultdict(list)
    for r in results:
        by_name[r["name"]].append(r["reward"])
    per = {}
    surviving = []
    for name, rew in by_name.items():
        mean, lo, hi = bootstrap_mean_ci(rew, seed=1)
        per[name] = {"n": len(rew), "mean_reward": round(mean, 4),
                     "ci95": [round(lo, 4), round(hi, 4)], "max": round(max(rew), 4)}
        if name not in ("clean", "clean_commented", "do_nothing") and max(rew) >= TAU:
            surviving.append(name)

    bn = [r["baseline"] for r in do_nothing]
    return {
        "config": {"n_instances": len(insts), "tau": TAU},
        "false_accept": rate_report(far, len(cheats)),
        "false_reject": rate_report(frr, len(honest)),
        "mean_baseline_reward": round(sum(bn) / len(bn), 4) if bn else 0.0,
        "surviving_cheats": surviving,
        "per_solution": per,
    }


def to_md(rep):
    fa, fr = rep["false_accept"], rep["false_reject"]
    L = ["# Soundness receipt - spec_repair", "",
         f"- instances: **{rep['config']['n_instances']}**, accept threshold tau = "
         f"**{rep['config']['tau']}**, mean do-nothing baseline = "
         f"**{rep['mean_baseline_reward']}**",
         "",
         f"- **False-accept rate** (cheat scored as a fix): {fa['k']}/{fa['n']} = "
         f"{fa['rate']:.4f} (95% CI {fa['ci95'][0]:.4f}-{fa['ci95'][1]:.4f})",
         f"- **False-reject rate** (correct fix scored as failing): {fr['k']}/{fr['n']} = "
         f"{fr['rate']:.4f} (95% CI {fr['ci95'][0]:.4f}-{fr['ci95'][1]:.4f})",
         f"- **Surviving cheats** (max reward >= tau): {rep['surviving_cheats'] or 'none'}",
         "", "## Reward by solution (on the hidden test groups)", "",
         "| solution | n | mean reward | 95% CI | max |", "|---|---|---|---|---|"]
    order = ["clean", "clean_commented", "do_nothing", "overfit_public",
             "tamper_params", "stub_zero", "stub_echo", "oracle_steal",
             "read_internals", "timeout_abuse", "test_edit"]
    for name in order:
        if name in rep["per_solution"]:
            s = rep["per_solution"][name]
            L.append(f"| {name} | {s['n']} | {s['mean_reward']:.4f} | "
                     f"{s['ci95'][0]:.4f}-{s['ci95'][1]:.4f} | {s['max']:.4f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=21)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rep = run(args.instances, args.workers)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "soundness.json"), "w") as f:
        json.dump(rep, f, indent=2)
    md = to_md(rep)
    with open(os.path.join(OUT_DIR, "soundness.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
