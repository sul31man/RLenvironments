"""Build one debugging instance: a buggy multi-module project + grouped tests.

Bug selection is dynamic and self-validating: each candidate bug is planted
alone and kept only if it actually flips its feature's hidden group from pass to
fail. So every shipped bug is provably real and surfaced by the tests. The clean
(un-bugged) project is verified to pass every group, so "fix everything" is
reachable and scores 1.0.
"""

from __future__ import annotations

import json
import random

from .engine.semantics import deviation_score, sample_params
from .project_gen import (BUG_CATALOG, SOURCE_FILES, bug_feature,
                          generate_project)
from .sandbox import grade_groups
from .testgen import build_groups

VERSION = "0.1.0"
# SOURCE_FILES is re-exported from project_gen (the gradeable dialect modules).
__all__ = ["build_instance", "SOURCE_FILES"]


def _hidden(groups: dict) -> dict:
    return {f: groups[f]["hidden"] for f in groups}


# Bias toward dialects that deviate from standard semantics, so the model's
# *familiar* fix (standard C/Python behavior) is wrong - failures become "doing a
# familiar thing that is completely wrong," not running out of steps. Gates are
# below the per-difficulty median deviation, so enough seeds survive for 50 evals.
_MIN_DEVIATION = {"easy": 18, "medium": 22, "hard": 26}
# (min_bugs, max_bugs) per difficulty. The difficulty now comes from the
# discriminating-test trap (a familiar fix passes every visible test but scores 0
# on hidden), not from bug volume, so one+ bug per deviating group is enough.
_BUG_BUDGET = {"easy": (3, 5), "medium": (4, 7), "hard": (5, 9)}


def build_instance(seed: int, difficulty: str, max_bugs: int | None = None,
                   min_bugs: int | None = None, min_deviation: int | None = None) -> dict | None:
    params = sample_params(seed, difficulty)
    _minb, _maxb = _BUG_BUDGET.get(difficulty, (6, 12))
    if min_bugs is None:
        min_bugs = _minb
    if max_bugs is None:
        max_bugs = _maxb
    if min_deviation is None:
        min_deviation = _MIN_DEVIATION.get(difficulty, 24)
    if deviation_score(params) < min_deviation:
        return None  # too close to standard; the familiar fix would be correct
    groups = build_groups(params)
    if len(groups) < 3:
        return None  # dialect doesn't exercise enough features to be a good task

    hidden_all = _hidden(groups)

    # The clean project must pass every group (fix target is reachable, scores 1).
    clean = generate_project(params, [])
    clean_grade = grade_groups(clean, hidden_all)
    if clean_grade["n_passed"] != clean_grade["n_groups"]:
        return None  # generator/test mismatch for this dialect; skip it

    # Dynamic bug selection: keep bugs that actually break their own group.
    candidates = [b for b in BUG_CATALOG if bug_feature(b) in groups]
    surfacing = []
    for b in candidates:
        feat = bug_feature(b)
        g = grade_groups(generate_project(params, [b]), {feat: groups[feat]["hidden"]})
        if not g["passed"][feat]:
            surfacing.append(b)
    if len(surfacing) < min_bugs:
        return None

    rng = random.Random(f"bugsel/{seed}/{difficulty}")
    rng.shuffle(surfacing)
    selected = surfacing[:max_bugs]

    buggy = generate_project(params, selected)
    base = grade_groups(buggy, hidden_all)
    # sanity: with bugs planted, strictly fewer than all groups pass
    if base["n_passed"] >= base["n_groups"]:
        return None

    return {
        "example_id": f"{difficulty}-{seed:05d}",
        "seed": seed,
        "difficulty": difficulty,
        "params": params.to_dict(),
        "buggy_files": buggy,                 # what the agent starts from
        "groups_public": {f: groups[f]["public"] for f in groups},
        "groups_hidden": hidden_all,          # scoring (held back)
        "selected_bugs": selected,
        "bug_features": sorted({bug_feature(b) for b in selected}),
        "baseline_passing": [f for f, ok in base["passed"].items() if ok],
        "baseline_reward": round(base["reward"], 4),
        "stats": {
            "n_groups": clean_grade["n_groups"],
            "n_bugs": len(selected),
            "deviation_score": deviation_score(params),
            "features": list(groups.keys()),
        },
    }


def canonical_params_json(instance: dict) -> str:
    return json.dumps(instance["params"], indent=2)
