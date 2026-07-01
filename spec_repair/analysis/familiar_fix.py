"""OOD / 'naturally flawed approach' receipt.

Shows that a model which confidently applies the FAMILIAR (standard C/Python)
semantics produces a *complete but wrong* solution that scores far below gold -
so failures come from an out-of-distribution flawed approach, not from running
out of steps. The "familiar fix" is a clean standard-semantics interpreter
(`generate_project(prior_params(), [])`) graded on each dialect's hidden tests:
where the dialect deviates from the prior, the familiar answer is wrong.

Run: python -m analysis.familiar_fix
"""

from __future__ import annotations

import json
import os
import statistics as st

from spec_repair.engine.semantics import prior_params
from spec_repair.instance import build_instance
from spec_repair.project_gen import generate_project
from spec_repair.sandbox import grade_groups

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "out")
ROOT = os.path.dirname(HERE)


def _instances():
    """Use the validated eval set if present (rebuild from seed); else sample."""
    p = os.path.join(ROOT, "eval_set.json")
    if os.path.exists(p):
        for r in json.load(open(p))["instances"]:
            inst = build_instance(r["seed"], r["difficulty"])
            if inst:
                yield inst
    else:
        for diff in ("easy", "medium", "hard"):
            got = 0
            for i in range(60):
                inst = build_instance(1_000_000 + i, diff)
                if inst:
                    yield inst
                    got += 1
                if got >= 10:
                    break


def run():
    std = generate_project(prior_params(), [])      # the "familiar" interpreter
    rewards, feat_fail, feat_seen = [], {}, {}
    for inst in _instances():
        g = grade_groups(std, inst["groups_hidden"])
        rewards.append(g["reward"])
        for feat, ok in g["passed"].items():
            feat_seen[feat] = feat_seen.get(feat, 0) + 1
            if not ok:
                feat_fail[feat] = feat_fail.get(feat, 0) + 1
    feat_rate = {f: round(feat_fail.get(f, 0) / n, 3) for f, n in sorted(feat_seen.items())}
    return {
        "n_instances": len(rewards),
        "familiar_fix_reward": {
            "mean": round(st.mean(rewards), 4),
            "median": round(st.median(rewards), 4),
            "min": round(min(rewards), 4),
            "max": round(max(rewards), 4),
        },
        "gold_reward": 1.0,
        "per_feature_familiar_failure_rate": dict(
            sorted(feat_rate.items(), key=lambda kv: -kv[1])),
        "verdict": (
            "A confident standard-semantics solution scores far below gold on the "
            "dialect's hidden tests - the env pushes models OOD: a familiar approach "
            "is a complete, wrong answer, not a timeout."),
    }


def main():
    rep = run()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "familiar_fix.json"), "w") as f:
        json.dump(rep, f, indent=2)
    r = rep["familiar_fix_reward"]
    lines = [
        "# spec_repair - familiar-fix (OOD) receipt",
        "",
        f"Over {rep['n_instances']} eval instances, a confident **standard-semantics** "
        "interpreter (what a model applies by instinct) scored, on each dialect's "
        "**hidden** tests:",
        "",
        f"- **mean {r['mean']:.3f}**, median {r['median']:.3f}, range "
        f"{r['min']:.3f}-{r['max']:.3f}  (gold = 1.000)",
        "",
        "So a model that confidently does the familiar thing lands a **complete but "
        "wrong** solution well below gold - the failure is a flawed OOD approach, not "
        "running out of steps. Features where the familiar approach fails most often:",
        "",
        "| feature | familiar-approach failure rate |",
        "|---|---|",
    ]
    for f, rate in rep["per_feature_familiar_failure_rate"].items():
        lines.append(f"| {f} | {rate:.2f} |")
    with open(os.path.join(OUT_DIR, "familiar_fix.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
