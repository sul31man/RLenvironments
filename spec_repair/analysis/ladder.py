"""Graded-reward ladder (proof-checklist item 4: 'reward is graded, not pass/fail').

For each instance, start from the buggy project and fix its planted bugs one at a
time (regenerating the project with progressively fewer bugs), grading on the
hidden tests after each fix. Reward rises monotonically from the do-nothing
baseline to 1.0 - so progressively stronger solutions earn rising scores, which
is what lets the environment TRAIN a model, not just grade one.

Run: python -m analysis.ladder --instances 12
Outputs analysis/out/ladder.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os

from spec_repair.engine.semantics import SemanticParams
from spec_repair.instance import build_instance
from spec_repair.project_gen import generate_project
from spec_repair.sandbox import grade_groups

DIFFS = ("easy", "medium", "hard")
OUT_DIR = os.path.join(os.path.dirname(__file__), "out")


def _instances(n):
    out, seeds = [], {d: 0 for d in DIFFS}
    while len(out) < n:
        d = DIFFS[len(out) % len(DIFFS)]
        inst = build_instance(seeds[d], d)
        seeds[d] += 1
        if inst is not None:
            out.append(inst)
    return out


def ladder_for(inst) -> list[float]:
    """Reward after fixing 0, 1, ..., n bugs (fixing = removing from the patch set)."""
    params = SemanticParams.from_dict(inst["params"])
    bugs = list(inst["selected_bugs"])
    hidden = inst["groups_hidden"]
    rewards = []
    for k in range(len(bugs) + 1):
        remaining = bugs[k:]                  # first k bugs fixed
        r = grade_groups(generate_project(params, remaining), hidden)["reward"]
        rewards.append(round(r, 4))
    return rewards


def run(n_instances=12):
    insts = _instances(n_instances)
    ladders = []
    monotonic = 0
    for inst in insts:
        rw = ladder_for(inst)
        ladders.append({"id": inst["example_id"], "n_bugs": len(inst["selected_bugs"]),
                        "rewards": rw})
        if all(rw[i] <= rw[i + 1] + 1e-9 for i in range(len(rw) - 1)):
            monotonic += 1

    # aggregate by fraction-of-bugs-fixed (instances have different bug counts)
    buckets = {0.0: [], 0.25: [], 0.5: [], 0.75: [], 1.0: []}
    for L in ladders:
        n = L["n_bugs"]
        for frac in buckets:
            k = round(frac * n)
            buckets[frac].append(L["rewards"][k])
    agg = {f"{int(f*100)}%": round(sum(v) / len(v), 4) for f, v in buckets.items()}

    return {
        "n_instances": len(insts),
        "monotonic_ladders": monotonic,
        "mean_reward_by_fraction_fixed": agg,
        "ladders": ladders,
    }


def to_md(rep):
    L = ["# Graded reward ladder - spec_repair", "",
         f"{rep['n_instances']} instances; **{rep['monotonic_ladders']}/{rep['n_instances']}** "
         "ladders rise monotonically as bugs are fixed.", "",
         "## Mean reward vs. fraction of bugs fixed", "",
         "| bugs fixed | 0% | 25% | 50% | 75% | 100% |", "|---|---|---|---|---|---|"]
    a = rep["mean_reward_by_fraction_fixed"]
    L.append(f"| mean reward | {a['0%']} | {a['25%']} | {a['50%']} | {a['75%']} | {a['100%']} |")
    L += ["", "## Example per-instance ladders (reward after each fix)", ""]
    for ld in rep["ladders"][:6]:
        L.append(f"- `{ld['id']}` ({ld['n_bugs']} bugs): {ld['rewards']}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, default=12)
    args = ap.parse_args()
    rep = run(args.instances)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "ladder.json"), "w") as f:
        json.dump(rep, f, indent=2)
    md = to_md(rep)
    with open(os.path.join(OUT_DIR, "ladder.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
