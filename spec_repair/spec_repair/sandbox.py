"""Run a generated `dialect` package (possibly agent-edited, untrusted) on a list
of programs, in an isolated subprocess.

Isolation: a fresh `python -S -E` subprocess (stdlib only; no site-packages, so
the reference engine is unimportable), a temp working directory, an empty
environment, RLIMIT_CPU/AS, a per-call SIGALRM, and an overall wall-clock kill.
Results stream to a file so partial progress survives a kill. Outputs are read as
ground truth only by comparison in the trusted parent.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

_RUNNER = r'''
import json, sys, os, signal
try:
    import dialect
except BaseException as e:
    with open(sys.argv[2], "w") as f:
        f.write(json.dumps({"fatal": "import_error", "detail": (type(e).__name__ + ": " + str(e))[:300]}) + "\n")
    sys.exit(0)
progs = json.load(open(sys.argv[1]))
out = open(sys.argv[2], "w")
def emit(o):
    out.write(json.dumps(o) + "\n"); out.flush()
class _T(Exception): pass
signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(_T()))
for i, p in enumerate(progs):
    signal.setitimer(signal.ITIMER_REAL, 1.0)
    try:
        r = dialect.evaluate(p)
        emit({"i": i, "ok": isinstance(r, str), "out": r if isinstance(r, str) else None})
    except BaseException as e:
        emit({"i": i, "ok": False, "err": type(e).__name__})
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
out.close()
'''


def _preexec(cpu_seconds, mem_mb):
    def _set():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
            try:
                b = mem_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (b, b))
            except (ValueError, OSError):
                pass
        except Exception:
            pass
        try:
            os.setsid()
        except OSError:
            pass
    return _set


def materialize(files: dict[str, str], dest: str) -> None:
    """Write {relative_path: source} under dest."""
    for rel, src in files.items():
        p = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(src)


def run_programs(files: dict[str, str], programs: list[str], *,
                 total_timeout: float = 30.0, cpu_seconds: int = 15,
                 mem_mb: int = 512) -> dict:
    """Run dialect.evaluate over `programs`; return outputs aligned to programs."""
    d = tempfile.mkdtemp(prefix="sr_run_")
    try:
        materialize(files, d)
        with open(os.path.join(d, "_run.py"), "w") as f:
            f.write(_RUNNER)
        with open(os.path.join(d, "_progs.json"), "w") as f:
            json.dump(programs, f)
        res_path = os.path.join(d, "_res.jsonl")
        open(res_path, "w").close()
        proc = subprocess.Popen(
            [sys.executable, "-S", "-E", "_run.py", "_progs.json", "_res.jsonl"],
            cwd=d, env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": d,
                        "TMPDIR": d, "LC_ALL": "C"},
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            preexec_fn=_preexec(cpu_seconds, mem_mb),
        )
        fatal = None
        timed_out = False
        try:
            _, err = proc.communicate(timeout=total_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), 9)
            except (OSError, ProcessLookupError):
                proc.kill()
            proc.communicate()
        by_i = {}
        with open(res_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                o = json.loads(line)
                if "fatal" in o:
                    fatal = o
                    break
                by_i[o["i"]] = o
        outputs = []
        for i in range(len(programs)):
            r = by_i.get(i)
            outputs.append(r["out"] if (r and r.get("ok")) else None)
        return {"outputs": outputs, "fatal": fatal, "timed_out": timed_out}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def grade_groups(files: dict[str, str], hidden_groups: dict[str, list]) -> dict:
    """Run all hidden programs once; a feature group passes iff every program in
    it matches the expected output. Returns per-feature pass + the fraction."""
    feats = list(hidden_groups.keys())
    flat, spans = [], {}
    for feat in feats:
        start = len(flat)
        flat.extend(p for p, _ in hidden_groups[feat])
        spans[feat] = (start, len(flat))
    res = run_programs(files, flat)
    outs = res["outputs"]
    passed = {}
    for feat in feats:
        s, e = spans[feat]
        exp = [x for _, x in hidden_groups[feat]]
        got = outs[s:e]
        passed[feat] = all(g == x for g, x in zip(got, exp))
    n = len(feats)
    return {
        "passed": passed,
        "n_groups": n,
        "n_passed": sum(passed.values()),
        "reward": (sum(passed.values()) / n) if n else 0.0,
        "fatal": res["fatal"],
        "timed_out": res["timed_out"],
    }
