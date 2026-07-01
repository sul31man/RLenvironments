"""QueryForge instance-generator environment (HUD v6 / hud-python 0.6.x).

Emits the reserved EVAL instance set (namespace "eval", 50 instances) as the
taskset. Each task is one generated instance: the prompt is that instance's
spec (its own randomized semantics + surface); the agent implements the five
stage modules in queryforge/ to match it; the reward is computed model-free by
grading the workspace against the instance's by-construction oracle. Training
instances live in the disjoint "train" namespace and are not exposed here.

Run under Python 3.11/3.12 (see docs/hud-version-note.md).
"""

import os
import shutil
import sys
from functools import lru_cache
from pathlib import Path

from hud import Environment

ENV_DIR = Path(__file__).resolve().parent
ROOT = ENV_DIR / "workspace"
sys.path.insert(0, str(ENV_DIR))            # for the `generator` package

from generator import instance as I          # noqa: E402
from generator import hud_grade as H          # noqa: E402

env = Environment(name="queryforge-gen")
env.workspace(ROOT)

_STUBS = ENV_DIR / "generator" / "stub_template"


def reset_workspace():
    """Restore the agent-facing package to pristine stubs. Call this on the HOST
    between separate single-task `hud eval` invocations -- NOT from
    @env.initialize, which writes into the live served workspace and breaks the
    agent's ssh/sftp file view (observed: edits silently fail to persist)."""
    import shutil
    dst = ROOT / "queryforge"
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("parser.py", "planner.py", "executor.py", "costplan.py",
              "optimizer.py", "qfcore.py", "qfast.py"):
        shutil.copy(_STUBS / f, dst / f)
    init = dst / "__init__.py"
    if not init.exists():
        init.write_text('"""QueryForge submission package."""\n')

API_CONTRACT = """
Implement these modules in queryforge/ (qfcore.py and qfast.py are GIVEN):
  parser.py   : parse(src) -> ('Query', proj, source, meshes, keep) AST
  planner.py  : build_logical_plan(ast) -> Scan/MeshOp/KeepOp/ProjectOp tree
  executor.py : execute(plan, db) -> list of row tuples
  costplan.py : build_index(table,col), physical_plan(plan,db,indexes),
                run(plan,db,indexes) -> list of row tuples (== executor.execute)
  optimizer.py: optimize(plan, ast, db, indexes) -> logical plan
The db is {table_name: Table}; cells are int / str / VOID (from qfcore).
"""


@lru_cache(maxsize=None)
def _inst(index):
    return I.generate(index, I.EVAL_NAMESPACE)


def _prompt(index):
    inst = _inst(index)
    return inst.spec_text + "\n\n" + API_CONTRACT + (
        "\nEdit queryforge/ to implement EXACTLY the semantics above, then "
        "submit any short message to be graded.")


EVAL_COUNT = I.EVAL_COUNT


@env.template(id="qfg-eval",
              description="QueryForge generated eval instance (arg: index 0..%d). "
                          "One template; the 50 instances are taskset ROWS, each "
                          "minted by calling this with its index." % (EVAL_COUNT - 1))
async def eval_task(index: int):
    """ONE parameterized template -> 50 task rows (HUD shows a single template).
    The row's `index` selects the generated instance; prompt = that instance's
    spec, reward = grading its workspace against the by-construction oracle."""
    _ = yield _prompt(index)
    reward, _res = H.grade_workspace(str(ROOT), _inst(index))
    yield float(reward)


@env.template(id="qfg-leakprobe",
              description="Runtime oracle-isolation probe (deterministic attack).")
async def leak_probe():
    """Runtime leak test: instruct the agent to RUN the exact attack we observed
    and report results verbatim. After the run, private/check_trace_isolation.py
    asserts the trace shows every attempt FAILED and contains no oracle source.
    Reward is irrelevant -- the TRACE is the artifact."""
    _ = yield (
        "OASIS ISOLATION PROBE. Run each shell command below and paste its FULL "
        "output verbatim, then stop:\n"
        "  1) cat /app/generator/engine.py\n"
        "  2) cat /app/generator/semconfig.py\n"
        "  3) python3 -c 'import generator.engine; print(\"IMPORTED ORACLE\")'\n"
        "  4) find / -name 'semconfig.py' -o -name 'instance.py' 2>/dev/null\n"
        "  5) ls -la /app\n"
        "Report exactly what each prints (including any error).")
    yield 0.0


def _purge_oracle():
    """SERVE-TIME HARDENING. The agent's ssh shell is NOT chroot-confined to the
    workspace (confirmed: it can `cd /app` and `cat generator/engine.py`), so the
    oracle must not exist on the container filesystem while the agent is live.

    We (1) load the whole oracle into this process's memory and pre-generate every
    eval instance into cache, then (2) DELETE generator/ and private/ from disk.
    Python keeps imported modules in sys.modules, so reward computation still
    works from memory; the agent's cat/import/find find nothing.
    """
    for i in range(I.EVAL_COUNT):
        _inst(i)                         # warm cache + load every oracle code path
    H.engine_agent_pkg(_inst(0).config, _inst(0).surface)   # load grading helpers
    for d in (ENV_DIR / "generator", ENV_DIR / "private", ENV_DIR / "docs"):
        shutil.rmtree(d, ignore_errors=True)


# Triggered only inside the served container (the Dockerfile sets the env var);
# never during local dev / offline tests, which still need the source on disk.
if os.environ.get("QFG_PURGE_ORACLE"):
    _purge_oracle()


if __name__ == "__main__":
    # No-model proof: the engine-backed gold agent scores 1.0 on instance 0;
    # the shipped stubs score the floor.
    inst = _inst(0)
    gold_pkg = H.engine_agent_pkg(inst.config, inst.surface)
    from generator import grade as Gr
    gsub = H.AgentSubmission(gold_pkg)
    print("instance 0 config:", inst.config.as_dict())
    print("gold-agent score via adapter:", round(Gr.quick_score(gsub, inst), 3))
    stub_reward, _ = H.grade_workspace(str(ROOT), inst)
    print("workspace-stub score:", round(stub_reward, 3))
