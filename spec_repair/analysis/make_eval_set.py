"""Build the validated 50-instance eval set with per-instance metadata.

For each instance we record: seed, difficulty, selected bugs (+ descriptions),
feature groups, baseline reward, gold reward, deviation score, the rules that
deviate from the standard prior (the "familiar-fix-is-wrong" surface), and the
expected hard part / known failure mode. Every instance is *validated* on the
way out: gold (clean) scores 1.0 and the buggy start scores < 1.0.

Writes:
  - eval_set.json          (project root; consumed by tasks.py and the Docker build)
  - analysis/out/eval_set.md   (human table)

Run: python -m analysis.make_eval_set
"""

from __future__ import annotations

import json
import os

from spec_repair.engine.semantics import SemanticParams, deviation_score, prior_params
from spec_repair.instance import build_instance
from spec_repair.project_gen import BUG_CATALOG, generate_project
from spec_repair.sandbox import grade_groups

MAX_BASELINE = 0.20   # eval-set quality bar: the broken baseline must be < 20%

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "out")
ROOT = os.path.dirname(HERE)
JSON_PATH = os.path.join(ROOT, "eval_set.json")

# Held-out seed bases, disjoint from training (0..) and from each other.
BASES = {"easy": 1_000_000, "medium": 2_000_000, "hard": 3_000_000}
COUNTS = {"easy": 16, "medium": 17, "hard": 17}  # = 50

_PRIOR = prior_params()
# scalar semantic rule -> human label
_FIELDS = {
    "int_model": "integer-overflow", "div_round": "division-rounding",
    "div_zero": "division-by-zero", "pow_negative_exp": "negative-exponent",
    "compare_result": "comparison-result-type", "compare_chain": "comparison-chaining",
    "logic_shortcircuit": "short-circuit", "logic_return": "logic-result",
    "truthy": "truthiness", "mix_bool_int": "bool/int-mixing",
}
# feature group -> the rule(s) a familiar fix would get wrong
_FEAT_RULE = {
    "division": ["division-rounding", "division-by-zero"],
    "modulo": ["division-rounding"], "power": ["negative-exponent"],
    "integer": ["integer-overflow"], "truthiness": ["truthiness"],
    "comparison": ["comparison-result-type", "comparison-chaining"],
    "equality": ["bool/int-mixing"], "coercion": ["bool/int-mixing"],
    "logic": ["short-circuit", "logic-result"],
}


def deviating_rules(p: SemanticParams) -> dict:
    out = {}
    for f, label in _FIELDS.items():
        v, pv = getattr(p, f), getattr(_PRIOR, f)
        if v != pv:
            out[label] = {"dialect": v, "standard": pv}
    return out


def expected_hard_part(inst: dict, p: SemanticParams) -> str:
    dev = deviating_rules(p)
    traps, seen = [], set()
    for f in inst["bug_features"]:
        for lbl in _FEAT_RULE.get(f, []):
            if lbl in dev and lbl not in seen:
                seen.add(lbl)
                traps.append(f"{lbl} (dialect={dev[lbl]['dialect']}, standard={dev[lbl]['standard']})")
    parts = []
    if traps:
        parts.append("familiar fix is wrong on " + ", ".join(traps))
    parts.append(f"{inst['stats']['n_bugs']} interacting bugs across "
                 f"{len(inst['bug_features'])} feature groups; do-nothing baseline "
                 f"{inst['baseline_reward']:.2f}, so almost everything must be repaired")
    return "; ".join(parts)


def build() -> list[dict]:
    rows = []
    for diff, n in COUNTS.items():
        got, s, stop = 0, BASES[diff], BASES[diff] + 2000
        while got < n:
            assert s < stop, f"ran out of seeds for {diff} ({got}/{n})"
            inst = build_instance(s, diff)
            s += 1
            if not inst:
                continue
            if inst["baseline_reward"] >= MAX_BASELINE:
                continue  # curation: skip instances that aren't broken enough (<20%)
            p = SemanticParams.from_dict(inst["params"])
            gold = grade_groups(generate_project(p, []), inst["groups_hidden"])["reward"]
            assert gold == 1.0, (inst["example_id"], gold)          # solvable
            assert inst["baseline_reward"] < 1.0, inst["example_id"]  # not pre-solved
            # the familiar (standard-semantics) approach scores far below gold -> OOD
            familiar = grade_groups(generate_project(prior_params(), []),
                                    inst["groups_hidden"])["reward"]
            rows.append({
                "example_id": inst["example_id"],
                "seed": inst["seed"],
                "difficulty": diff,
                "n_bugs": inst["stats"]["n_bugs"],
                "selected_bugs": inst["selected_bugs"],
                "bug_descriptions": {b: BUG_CATALOG[b][4] for b in inst["selected_bugs"]},
                "feature_groups": inst["bug_features"],
                "baseline_reward": inst["baseline_reward"],
                "gold_reward": round(gold, 4),
                "familiar_fix_reward": round(familiar, 4),
                "deviation_score": inst["stats"]["deviation_score"],
                "deviating_rules": deviating_rules(p),
                "expected_hard_part": expected_hard_part(inst, p),
            })
            got += 1
    return rows


def to_md(rows: list[dict]) -> str:
    by = {}
    for r in rows:
        by.setdefault(r["difficulty"], []).append(r)
    lines = [
        "# spec_repair - validated eval set (50 held-out instances)",
        "",
        f"{len(rows)} instances "
        f"({', '.join(f'{d}:{len(v)}' for d, v in by.items())}), each validated: "
        "**gold = 1.000, do-nothing < 1.0**. Seeds are held out (easy 1e6+, "
        "medium 2e6+, hard 3e6+), disjoint from training (0..). Regenerate with "
        "`python -m analysis.make_eval_set`.",
        "",
        "| id | diff | seed | bugs | feature groups | baseline | gold | expected hard part |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['example_id']} | {r['difficulty']} | {r['seed']} | {r['n_bugs']} | "
            f"{', '.join(r['feature_groups'])} | {r['baseline_reward']:.3f} | "
            f"{r['gold_reward']:.2f} | {r['expected_hard_part']} |")
    return "\n".join(lines) + "\n"


def main():
    rows = build()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(JSON_PATH, "w") as f:
        json.dump({"instances": rows}, f, indent=2)
    with open(os.path.join(OUT_DIR, "eval_set.md"), "w") as f:
        f.write(to_md(rows))
    bl = [r["baseline_reward"] for r in rows]
    nb = [r["n_bugs"] for r in rows]
    print(f"wrote {len(rows)} validated instances -> {JSON_PATH}")
    print(f"  gold: all == 1.000  |  baseline mean {sum(bl)/len(bl):.3f} (max {max(bl):.3f})"
          f"  |  n_bugs {min(nb)}-{max(nb)} (mean {sum(nb)/len(nb):.1f})")
    print(f"  by difficulty: " + ", ".join(
        f"{d}:{sum(1 for r in rows if r['difficulty']==d)}" for d in BASES))


if __name__ == "__main__":
    main()
