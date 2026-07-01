"""Concrete taskset: the 50 reserved EVAL instances (HUD v6 / hud-python 0.6.x).

    hud eval tasks.py claude --task-ids qfg-eval-00

The env registers ONE template (`qfg-eval`); the 50 instances are taskset ROWS,
each minted by calling that template with its `index` (so HUD shows a single
template, not 50). Per-row `slug` keeps them individually addressable.

Only `tasks` (and `env`) are module-level; the minting helper is underscore-
prefixed and no stray Task leaks as a global (hud discovers tasks from module
globals too, so a leaked loop variable would be counted twice).
"""

from env import EVAL_COUNT, env, eval_task, leak_probe  # noqa: F401


def _mint(index):
    t = eval_task(index)                       # Task row, args={"index": index}
    t.slug = "qfg-eval-%02d" % index
    return t


_probe = leak_probe()
_probe.slug = "qfg-leakprobe"

tasks = [_mint(i) for i in range(EVAL_COUNT)] + [_probe]
