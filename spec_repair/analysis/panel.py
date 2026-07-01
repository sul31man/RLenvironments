"""Calibrated model panel for the v4 / 50-instance spec_repair taskset (HUD).

This drives the recommended model panel and produces the full report. It does
NOT run rollouts by itself unless you pass `run --go`; the default `plan` only
prints the runbook and exact rollout/token budget before any large paid run.

Panel (item 5): Opus 4.8, Opus 4.5, one OpenAI frontier coding model, one cheap
baseline. Reported: mean reward, strict pass@1, strict best@3, 95% CIs,
per-difficulty breakdown, per-feature failure breakdown, steps/cost per rollout.

Subcommands
-----------
  plan                 print the runbook (commands + rollout/token budget). DEFAULT.
  run  [--go]          execute `hud eval` per model with rate limiting.
  report --results F   aggregate a results JSON into the full report.

Results JSON schema (one object):
  {"model": {"claude-opus-4-8": [
      {"task_id": "hard-3000000", "difficulty": "hard",
       "features": ["division","integer",...],
       "rewards": [r1, r2, r3],          # group_size rollouts (0..1)
       "steps": [s1, s2, s3], "cost_usd": [c1, c2, c3]}, ...], ...}}
The run step writes this; report consumes it. pass@1 uses the FIRST rollout per
task; best@3 uses the max over the group; a task is "solved" at reward >= TAU.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

from analysis.stats import bootstrap_mean_ci, wilson

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "out")
ROOT = os.path.dirname(HERE)
TASKSET = "spec-repair-eval-v4"
TAU = 0.95  # a task counts as solved at reward >= TAU

# Opus 4.8, Opus 4.5, one OpenAI frontier coding model, one cheap baseline.
DEFAULT_MODELS = ["claude-opus-4-8", "claude-opus-4-5", "gpt-5.5", "claude-haiku-4-5"]


def _eval_set():
    p = os.path.join(ROOT, "eval_set.json")
    return json.load(open(p))["instances"] if os.path.exists(p) else []


def _calibration_subset(n_per_diff=5):
    """A smaller calibrated subset: the first n_per_diff eval ids per difficulty."""
    rows, seen = [], {}
    for r in _eval_set():
        d = r["difficulty"]
        if seen.get(d, 0) < n_per_diff:
            rows.append(r["example_id"]); seen[d] = seen.get(d, 0) + 1
    return rows


def cmd_plan(args):
    full = _eval_set()
    subset = _calibration_subset(args.calib_per_diff)
    tasks = full if args.all else [{"example_id": i} for i in subset]
    n_tasks = len(tasks)
    g = args.group_size
    models = args.models
    print("=== spec_repair v4 - calibrated panel runbook ===\n")
    print(f"taskset      : {TASKSET}  (deployed; sync 50 tasks first: "
          f"`hud sync tasks {TASKSET} tasks.py`)")
    print(f"models       : {', '.join(models)}")
    print(f"tasks        : {'all 50' if args.all else f'calibration subset ({n_tasks})'}")
    print(f"group_size   : {g}  (for strict best@{g})")
    print(f"max_steps    : {args.max_steps}  (generous - bottleneck should be "
          f"correctness, not steps)")
    print(f"rate limit   : 1 model at a time, {args.cooldown}s cooldown between models\n")
    total = len(models) * n_tasks * g
    print(f"TOTAL ROLLOUTS = {len(models)} models x {n_tasks} tasks x {g} = {total}")
    print("  -> review cost before running large rollout batches.\n")
    print("Commands (run after cost approval, or `panel.py run --go`):")
    idsuffix = "" if args.all else " --task-ids " + ",".join(subset)
    for m in models:
        print(f"  hud eval {TASKSET} {m} --remote --group-size {g} "
              f"--max-steps {args.max_steps}{' --all' if args.all else idsuffix} -y")
    print("\nThen: panel.py report --results <results.json>  (schema in the module docstring).")


def cmd_run(args):
    if not args.go:
        print("DRY RUN - pass --go to actually launch rollouts. Showing plan:\n")
        return cmd_plan(args)
    subset = None if args.all else _calibration_subset(args.calib_per_diff)
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = {}
    for m in args.models:
        cmd = ["hud", "eval", TASKSET, m, "--remote", "--group-size", str(args.group_size),
               "--max-steps", str(args.max_steps), "-y"]
        cmd += ["--all"] if args.all else ["--task-ids", ",".join(subset)]
        print(f"\n>>> {' '.join(cmd)}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout[-2000:]); print(r.stderr[-500:])
        jobs[m] = {"cmd": " ".join(cmd), "stdout_tail": r.stdout[-2000:]}
        with open(os.path.join(OUT_DIR, "panel_jobs.json"), "w") as f:
            json.dump(jobs, f, indent=2)
        if m != args.models[-1]:
            print(f"...cooldown {args.cooldown}s (rate limit)")
            time.sleep(args.cooldown)
    print("\njobs -> analysis/out/panel_jobs.json. Now fetch per-task rewards into a "
          "results JSON and run: panel.py report --results <file>.")


def _ci_mean(xs):
    if not xs:
        return (0.0, 0.0, 0.0)
    return bootstrap_mean_ci(xs)


def cmd_report(args):
    data = json.load(open(args.results))["model"]
    feat_of = {r["example_id"]: r["feature_groups"] for r in _eval_set()}
    lines = ["# spec_repair v4 - calibrated panel report", ""]
    lines.append("| model | n | mean reward (95% CI) | strict pass@1 (95% CI) | "
                 "strict best@3 (95% CI) | strict best@5 (95% CI) | mean steps | $/rollout |")
    lines.append("|---|---|---|---|---|---|---|---|")
    per_model = {}
    for model, rows in data.items():
        pass1 = [1.0 if t["rewards"][0] >= TAU else 0.0 for t in rows]  # first rollout
        best3 = [1.0 if max(t["rewards"][:3]) >= TAU else 0.0 for t in rows]
        best5 = [1.0 if max(t["rewards"][:5]) >= TAU else 0.0 for t in rows]
        allrw = [r for t in rows for r in t["rewards"]]
        steps = [s for t in rows for s in t.get("steps", [])]
        costs = [c for t in rows for c in t.get("cost_usd", [])]
        m_mean, m_lo, m_hi = _ci_mean(allrw)
        p_lo, p_hi = wilson(int(sum(pass1)), len(pass1))
        b3_lo, b3_hi = wilson(int(sum(best3)), len(best3))
        b5_lo, b5_hi = wilson(int(sum(best5)), len(best5))
        lines.append(
            f"| {model} | {len(rows)} | {m_mean:.3f} ({m_lo:.2f}-{m_hi:.2f}) | "
            f"{sum(pass1)/len(pass1):.3f} ({p_lo:.2f}-{p_hi:.2f}) | "
            f"{sum(best3)/len(best3):.3f} ({b3_lo:.2f}-{b3_hi:.2f}) | "
            f"{sum(best5)/len(best5):.3f} ({b5_lo:.2f}-{b5_hi:.2f}) | "
            f"{(sum(steps)/len(steps) if steps else 0):.1f} | "
            f"{(sum(costs)/len(costs) if costs else 0):.3f} |")
        per_model[model] = rows

    # per-difficulty
    lines += ["", "## Per-difficulty mean reward", "",
              "| model | easy | medium | hard |", "|---|---|---|---|"]
    for model, rows in per_model.items():
        cell = {}
        for d in ("easy", "medium", "hard"):
            rw = [r for t in rows if t["difficulty"] == d for r in t["rewards"]]
            cell[d] = f"{sum(rw)/len(rw):.3f}" if rw else "-"
        lines.append(f"| {model} | {cell['easy']} | {cell['medium']} | {cell['hard']} |")

    # per-feature failure breakdown: among tasks whose mean reward < TAU, how often
    # each feature group is implicated.
    lines += ["", "## Per-feature failure breakdown (share of failing tasks touching each feature)", "",
              "| model | top failing features |", "|---|---|"]
    for model, rows in per_model.items():
        fails = {}
        for t in rows:
            if sum(t["rewards"]) / len(t["rewards"]) < TAU:
                for f in (t.get("features") or t.get("feature_groups")
                          or feat_of.get(t["task_id"], [])):
                    fails[f] = fails.get(f, 0) + 1
        top = sorted(fails.items(), key=lambda kv: -kv[1])[:5]
        lines.append(f"| {model} | " + ", ".join(f"{f} ({n})" for f, n in top) + " |")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "panel_report.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    for name in ("plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
        p.add_argument("--group-size", type=int, default=5)
        p.add_argument("--max-steps", type=int, default=50)
        p.add_argument("--all", action="store_true", help="all 50 (default: calibration subset)")
        p.add_argument("--calib-per-diff", type=int, default=5)
        p.add_argument("--cooldown", type=int, default=60)
        if name == "run":
            p.add_argument("--go", action="store_true", help="actually launch rollouts")
    pr = sub.add_parser("report")
    pr.add_argument("--results", required=True)
    pr.add_argument("--group-size", type=int, default=5)
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "report":
        cmd_report(args)
    else:
        cmd_plan(args if args.cmd == "plan" else ap.parse_args(["plan"]))


if __name__ == "__main__":
    main()
