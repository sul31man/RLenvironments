# spec_repair

A **long-horizon, tool-using** RL environment (verifiers format) for coding. The
agent is dropped into a per-rollout copy of a buggy **~10-module** interpreter
package and must **find and fix the planted bugs** - spread across the lexer,
parser, integer model, coercion, conditions, arithmetic, comparison, and
evaluator modules - so a hidden, grouped test suite passes, **without introducing
regressions**. The twist (v4): the public tests the agent can run are
**non-discriminating** - a *familiar* (standard-semantics) fix passes every
visible test but scores **0 on the hidden split** - so the agent must infer the
dialect's deviations from the spec, not from the test loop.

- **Capability targeted:** long-horizon, regression-free debugging - the model
  must maintain *global* correctness over a 20+ step read->edit->test loop. The
  failure mode: fix one thing, silently break another, or give up / declare done
  early. (Observed live: strong models do exactly this.)
- **Ground truth:** a reference oracle defines correct behavior for any program,
  so the reward is sound by construction (no LLM-judge).
- **Reward:** fraction of hidden **feature groups** (precedence, division,
  integer, logic, comparison, coercion) that pass - graded and distributed
  across subobjectives.
- **Contamination-resistant:** the language semantics are randomized per
  instance, so the code, spec, and bug-set never existed before. Train/eval are
  disjoint seed ranges.

## Long-horizon qualification

1. **Step depth.** Several interacting bugs across a ~10-module package; each needs
   explore -> read -> hypothesize -> edit -> re-test. Solving requires ~15-30+
   causally-linked tool actions (do-nothing scores the baseline, not 1.0).
2. **Heterogeneous, non-interchangeable tools.** `list_files`, `read_file`,
   `search` (query); `run_program` (analysis); `run_tests` (validation);
   `edit_file` (action). Distinct roles - none substitutes for another.
3. **State transitions constrain future actions.** The working tree and the
   passing-group set evolve. An edit that introduces a syntax error makes the
   package fail to import, so **every** group fails until it is fixed; some fixes
   are prerequisites for others to be testable.
4. **Failure recovery is required.** `edit_file` fails if `old` is not an exact
   unique match (the agent must read precisely and retry), and a naive fix can
   regress a group that was passing - which the agent must detect via `run_tests`
   and correct.

## Anatomy

| part | file | held back from agent? |
|---|---|---|
| Semantics sampler (the dialect) | `spec_repair/engine/semantics.py` | n/a |
| **Reference oracle** (ground truth) | `spec_repair/engine/oracle.py` | **yes** |
| Buggy project generator | `spec_repair/project_gen.py` | - |
| Feature-grouped test generator | `spec_repair/testgen.py` | hidden split held back |
| Instance builder (dynamic bug selection) | `spec_repair/instance.py` | - |
| Sandbox (isolated execution) | `spec_repair/sandbox.py` | - |
| Multi-turn tool env + reward | `spec_repair/environment.py` | - |

The hidden tests and the oracle are never written into the agent's workspace.
Feedback (`run_tests`) uses a **public** test split that is **disjoint** from the
hidden scoring split, so memorizing what the agent sees transfers to nothing.

## Install and run

Requires Python 3.10-3.13 (verifiers constraint).

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[verifiers]"   # core is dep-free; this adds verifiers + datasets
```

Load it:

```python
from spec_repair import load_environment
env = load_environment(n_train_per_difficulty=6, n_eval_per_difficulty=4, max_turns=40)
```

It is a standard verifiers `StatefulToolEnv`, so `vf-eval` works on providers
that accept verifiers' message format. **Note:** Groq's API rejects the
`reasoning_content` field verifiers echoes in multi-turn assistant messages, so
the included driver (`analysis/agent.py`) is used for the Groq receipts - it
drives the *same* tools and reward with a raw client. Run the panel:

```bash
export OPENAI_API_KEY=...                                   # provider API key
export OPENAI_BASE_URL=https://api.groq.com/openai/v1       # or OpenAI/OpenRouter/...
python -m analysis.leaderboard_run --per-diff 2 --rollouts 1
```

## Running on HUD (hud.ai)

The same environment runs on **HUD** as a first-class agentic environment. The
HUD adapter lives at the project root:

| file | role |
|---|---|
| `env.py` | the HUD `Environment`: a workspace (the buggy `dialect/` package) + the `repair` task template |
| `tasks.py` | the held-out taskset (`repair` instantiated over eval seeds x difficulties) |
| `Dockerfile.hud` | deploy image (`hud serve env:env`); installs `spec_repair[hud]` (no verifiers) |
| `hud_selfcheck.py` | offline check that the HUD grader is sound (no cloud) |

The agent gets a sandboxed **shell over the workspace** (HUD's coding tools) and
must fix `dialect/` so the tests pass; it can run `python run_tests.py` (the
**public** split) for feedback. The reward is computed in the env process on the
**hidden** split in a clean checkout - the *same sound grader* as the verifiers
env - so memorising/editing the public tests or tampering with `params.json` all
score the do-nothing baseline (proven by `hud_selfcheck.py`).

```bash
pip install -e ".[hud]"
python hud_selfcheck.py                       # soundness check, no cloud

hud set HUD_API_KEY=...                        # HUD API key
hud eval tasks.py claude-haiku-4-5 --gateway   # run a task (add --all for the taskset)

hud deploy                                     # build + publish via Dockerfile.hud
hud sync tasks spec-repair-eval-v4 tasks.py       # register the taskset
hud eval spec-repair-eval-v4 claude-haiku-4-5 --remote   # run on the platform
```

**Deployed & verified on the HUD platform (v4):**
- Environment: https://hud.ai/environments/95f21e8c-6da7-41d8-8350-82ae70da45c1 (**Version 4**)
- Taskset (50 held-out instances, `spec-repair-eval-v4`): https://hud.ai/tasksets/43dfa29b-11cd-44a3-8474-e61f20514298
- **Opus 4.8** (HUD job `dd2b27d1`, 15 x 3): **mean reward 0.609**, best@3 mean 0.678,
  per-difficulty easy 0.72 > med 0.58 > hard 0.53, gold 100%.

The v4 mechanism (non-discriminating public tests) drops Opus from saturating the
env into the frontier band - a familiar fix passes every visible test but scores 0
on hidden.

## Reproducing the receipts

```bash
# Soundness: cheat battery (overfit-public, tamper-params, stubs) + honest controls
python -m analysis.soundness --instances 21

# Engine + harness self-tests
python -m pytest tests/ -q
```

Outputs land in `analysis/out/`. Soundness headline: false-accept **0/168**
(95% CI <= 0.022), false-reject **0**, no surviving cheats; a correct fix scores
1.0, while overfitting the visible tests or tampering with params.json scores the
do-nothing baseline.

## Sandbox manifest

Agent-edited (untrusted) code runs in `spec_repair/sandbox.py`:
- **Isolation:** a fresh `python -S -E` subprocess (stdlib only; the reference
  engine is not importable), a temp working directory, empty environment.
- **Resource limits:** `RLIMIT_CPU` (15s) and `RLIMIT_AS` (512 MB; not enforced
  on macOS) via `preexec_fn`; per-call `SIGALRM` (1s); overall wall-clock kill of
  the process group.
- **Turns:** `max_turns` per rollout (default 40); each tool call is one step.
- **Network egress:** not isolated by the local runner; safe for scoring because
  the hidden tests and oracle never reach the agent's workspace. For untrusted
  execution at scale, run the child under a container/microVM.

## Contamination

Each instance is generated by a seeded procedural generator
(`sample_params(seed, difficulty)`), so the dialect, the buggy code, and the
bug-set never existed before. Train/eval use disjoint seed ranges (`0..` vs
`1_000_000..`). Shipping the generator + seeds regenerates everything.

## What the reward does and does not prove

- It **does** measure whether the agent produced source that reproduces the
  reference on held-out programs across every feature group, without regressions.
- It **does not** prove training-transfer; the leaderboard shows the reward
  separates models, not that it improves them (that needs a training loop this
  env does not include).

## Known limitations

- "Interaction" between bugs is encouraged (shared modules, regression risk,
  edit-failure recovery) but not formally proven minimal.
- The substrate is synthetic (a generated interpreter), traded deliberately for a
  guaranteed-fresh, exactly-checkable ground truth.
- Groq message-format caveat above; the env itself is standard verifiers.
