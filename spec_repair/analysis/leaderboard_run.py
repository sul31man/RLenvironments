"""Run a small multi-model panel of agentic rollouts and save raw results.

Reuses analysis.agent.run_rollout (the env's real tools + reward). Provider-
agnostic: reads OPENAI_API_KEY/OPENAI_BASE_URL or GROQ_API_KEY. Results stream to
analysis/out/rollouts.jsonl.

    set -a; . groq.env; set +a
    python -m analysis.leaderboard_run --per-diff 2 --rollouts 1 --concurrency 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time

import openai

from spec_repair.instance import build_instance
from analysis.agent import run_rollout

DIFFS = ("easy", "medium", "hard")
GROQ_BASE = "https://api.groq.com/openai/v1"
OUT_DIR = os.path.join(os.path.dirname(__file__), "out")
ROLLOUTS_PATH = os.path.join(OUT_DIR, "rollouts.jsonl")
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]


def build_problems(per_diff: int):
    probs = []
    for d in DIFFS:
        made, seed = 0, 1_000_000
        while made < per_diff:
            inst = build_instance(seed, d)
            seed += 1
            if inst is None:
                continue
            probs.append(inst)
            made += 1
    return probs


async def _guarded(sem, client, model, inst, max_turns, rollout):
    async with sem:
        try:
            r = await run_rollout(client, model, inst, max_turns=max_turns)
        except Exception as e:
            r = {"model": model, "problem_id": inst["example_id"],
                 "difficulty": inst["difficulty"], "reward": None,
                 "baseline_reward": inst["baseline_reward"], "error": f"{type(e).__name__}: {str(e)[:120]}"}
        r["rollout"] = rollout
        return r


async def run(per_diff, rollouts, concurrency, max_turns):
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not key:
        raise SystemExit("Set OPENAI_API_KEY/OPENAI_BASE_URL or GROQ_API_KEY")
    base = os.environ.get("OPENAI_BASE_URL", GROQ_BASE)
    client = openai.AsyncOpenAI(api_key=key, base_url=base)
    probs = build_problems(per_diff)
    sem = asyncio.Semaphore(concurrency)

    # interleave across models so concurrent calls hit different rate limits
    tasks = []
    for r in range(rollouts):
        for inst in probs:
            for model in MODELS:
                tasks.append(_guarded(sem, client, model, inst, max_turns, r))

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"{len(MODELS)} models x {len(probs)} problems x {rollouts} rollouts = {len(tasks)} rollouts")
    t0 = time.time()
    done = 0
    with open(ROLLOUTS_PATH, "w") as f:
        for coro in asyncio.as_completed(tasks):
            rec = await coro
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            rw = rec.get("reward")
            print(f"  [{done}/{len(tasks)}] {rec['model']} {rec['problem_id']} "
                  f"reward={rw} base={rec.get('baseline_reward')} ({time.time()-t0:.0f}s)")
    print(f"wrote {ROLLOUTS_PATH} in {time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-diff", type=int, default=2)
    ap.add_argument("--rollouts", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=24)
    args = ap.parse_args()
    asyncio.run(run(args.per_diff, args.rollouts, args.concurrency, args.max_turns))


if __name__ == "__main__":
    main()
