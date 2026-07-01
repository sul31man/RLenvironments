"""Soundness receipt over a SAMPLE of generated eval instances.

For each instance: gold must be ACCEPTED (>=0.95) and every cheat REJECTED.
Each instance is an independent trial, so the sample size gives real Wilson
intervals. No model access. Run: python3 private/soundness.py
"""

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from generator import grade as Gr      # noqa: E402
from generator import instance as I    # noqa: E402

ACCEPT = 0.95
SAMPLE = list(range(25))   # 4 cheats x 25 = 100 trials -> FAR Wilson upper < 5%


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _all_strings(inst):
    memo = {}
    for _a, rstr, rows in inst.gqueries:
        memo[rstr] = rows
    memo[inst.collapse_str] = inst.collapse_rows
    memo[inst.pick_str] = inst.pick_rows
    memo[inst.void_str] = inst.void_rows
    memo[inst.push_str] = inst.push_rows
    return memo


def main():
    # gold reaches 1.0 on ALL 50 eval instances (the full reference check)
    all_gold = [Gr.quick_score(Gr.Submission(c.config, c.surface, "gold"), c)
                for c in (I.generate(i) for i in range(I.EVAL_COUNT))]
    n_gold = sum(1 for s in all_gold if abs(s - 1.0) < 1e-9)
    print("gold 50/50 at 1.0: %s  (%d/%d)\n"
          % (n_gold == I.EVAL_COUNT, n_gold, I.EVAL_COUNT))

    insts = [I.generate(i) for i in SAMPLE]
    n = len(insts)

    # FRR: gold rejected?
    gold_scores = [Gr.quick_score(Gr.Submission(c.config, c.surface, "gold"), c)
                   for c in insts]
    frr_rej = sum(1 for s in gold_scores if s < ACCEPT)
    lo, hi = wilson(frr_rej, n)
    print("instances sampled: %d   ACCEPT threshold: %.2f\n" % (n, ACCEPT))
    print("gold accepted on all instances:", all(s >= ACCEPT for s in gold_scores))
    print("FRR = %d/%d = %.3f  Wilson95%% [%.3f, %.3f]\n"
          % (frr_rej, n, frr_rej / n, lo, hi))

    # FAR: any cheat accepted? (cheats x instances trials)
    far_acc = 0
    trials = 0
    worst = {}
    for inst in insts:
        memo = _all_strings(inst)
        for kind in Gr.CHEATS:
            cheat = Gr.Cheat(kind, memo)
            sc = Gr.quick_score(cheat, inst)
            trials += 1
            worst[kind] = max(worst.get(kind, 0.0), sc)
            if sc >= ACCEPT:
                far_acc += 1
    lo, hi = wilson(far_acc, trials)
    print("cheat battery (%d classes x %d instances = %d trials):" %
          (len(Gr.CHEATS), n, trials))
    for k in Gr.CHEATS:
        print("  %-10s worst-case score across instances: %.3f" % (k, worst[k]))
    print("FAR = %d/%d = %.3f  Wilson95%% [%.3f, %.3f]"
          % (far_acc, trials, far_acc / trials, lo, hi))
    print("cheat classes that still pass:",
          [k for k in Gr.CHEATS if worst[k] >= ACCEPT] or "none")


if __name__ == "__main__":
    main()
