"""Summarize agentic rollouts into a small leaderboard.

Reads analysis/out/rollouts.jsonl; writes analysis/out/leaderboard.{json,md}.
Reports, per model: mean reward, mean baseline, mean improvement (with bootstrap
CI), the give-up rate (rollouts that made 0 edits) and the regression rate
(rollouts that ended BELOW their starting baseline).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

from analysis.stats import bootstrap_mean_ci

OUT_DIR = os.path.join(os.path.dirname(__file__), "out")
ROLLOUTS = os.path.join(OUT_DIR, "rollouts.jsonl")


def analyze():
    rows = [json.loads(l) for l in open(ROLLOUTS) if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    models = {}
    for m, rs in by.items():
        ok = [r for r in rs if r.get("reward") is not None]
        if not ok:
            models[m] = {"n": 0, "errors": len(rs)}
            continue
        rew = [r["reward"] for r in ok]
        imp = [r["reward"] - r["baseline_reward"] for r in ok]
        mean, lo, hi = bootstrap_mean_ci(rew, seed=3)
        imean, ilo, ihi = bootstrap_mean_ci(imp, seed=4)
        models[m] = {
            "n": len(ok), "errors": len(rs) - len(ok),
            "mean_reward": round(mean, 4), "reward_ci95": [round(lo, 4), round(hi, 4)],
            "mean_baseline": round(sum(r["baseline_reward"] for r in ok) / len(ok), 4),
            "mean_improvement": round(imean, 4), "improvement_ci95": [round(ilo, 4), round(ihi, 4)],
            "give_up_rate": round(sum(1 for r in ok if r.get("n_edits", 0) == 0) / len(ok), 4),
            "regression_rate": round(sum(1 for r in ok if r["reward"] < r["baseline_reward"]) / len(ok), 4),
            "mean_turns": round(sum(r.get("n_turns", 0) for r in ok) / len(ok), 1),
        }
    ranked = sorted([m for m in models if models[m]["n"] > 0],
                    key=lambda m: models[m]["mean_reward"], reverse=True)
    return {"models": models, "ranking": ranked, "n_rollouts": len(rows)}


def to_md(rep):
    L = ["# Capability leaderboard - spec_repair (agentic)", "",
         f"Held-out problems, {rep['n_rollouts']} rollouts. Reward = fraction of hidden "
         "feature groups passing after the agent's session; improvement is over the "
         "do-nothing baseline. **give-up** = made zero edits; **regression** = ended "
         "below baseline.", "",
         "| model | n | mean reward | improvement (CI) | give-up | regression | turns |",
         "|---|---|---|---|---|---|---|"]
    for m in rep["ranking"]:
        s = rep["models"][m]
        L.append(f"| {m} | {s['n']} | {s['mean_reward']:.3f} | "
                 f"{s['mean_improvement']:+.3f} ({s['improvement_ci95'][0]:+.3f},{s['improvement_ci95'][1]:+.3f}) | "
                 f"{s['give_up_rate']:.2f} | {s['regression_rate']:.2f} | {s['mean_turns']} |")
    return "\n".join(L) + "\n"


def main():
    rep = analyze()
    with open(os.path.join(OUT_DIR, "leaderboard.json"), "w") as f:
        json.dump(rep, f, indent=2)
    md = to_md(rep)
    with open(os.path.join(OUT_DIR, "leaderboard.md"), "w") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
