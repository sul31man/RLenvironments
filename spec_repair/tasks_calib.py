"""15-task calibration subset (5 per difficulty) from the validated eval set -
a quick 'is it hard enough?' read for Opus 4.8. group-size is set on the CLI:

    hud eval tasks_calib.py claude-opus-4-8 --gateway --group-size 3 --max-steps 50 -y
"""

import json
import os

from env import repair

_SET = json.load(open(os.path.join(os.path.dirname(__file__), "eval_set.json")))["instances"]

_sub, _seen = [], {}
for r in _SET:
    d = r["difficulty"]
    if _seen.get(d, 0) < 5:
        _sub.append(r)
        _seen[d] = _seen.get(d, 0) + 1

tasks = [repair(seed=r["seed"], difficulty=r["difficulty"]) for r in _sub]
