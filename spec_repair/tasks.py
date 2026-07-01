"""Held-out spec_repair tasks for HUD - the validated 50-instance eval set.

Each task is the `repair` template instantiated with a held-out (seed, difficulty)
pair from `eval_set.json` (generated + validated by `analysis/make_eval_set.py`:
gold = 1.0, do-nothing < 1.0, seeds disjoint from training). The instance itself
is built lazily when the task runs, so importing this file is cheap.

    hud eval tasks.py claude        # run an agent against the taskset

Regenerate the set with: python -m analysis.make_eval_set
"""

import json
import os

from env import repair

_EVAL_SET = os.path.join(os.path.dirname(__file__), "eval_set.json")

# Fallback so the module imports even if the JSON is absent (e.g. a bare checkout
# before `make_eval_set`): a small spread across difficulties.
_FALLBACK = [{"seed": b + i, "difficulty": d}
             for d, b in (("easy", 1_000_000), ("medium", 2_000_000), ("hard", 3_000_000))
             for i in range(4)]

if os.path.exists(_EVAL_SET):
    with open(_EVAL_SET) as f:
        _SET = json.load(f)["instances"]
else:
    _SET = _FALLBACK

# HUD collects the module-level `tasks` list. (Defining both a `tasks` list and a
# Taskset over the same Task objects double-registers them -> duplicate slugs.)
tasks = [repair(seed=r["seed"], difficulty=r["difficulty"]) for r in _SET]
