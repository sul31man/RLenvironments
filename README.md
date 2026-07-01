# Contraspec — sound, frontier-hard RL coding environments

Two RL coding environments where difficulty is engineered **out-of-distribution by construction** and the
verifier is **reward-hack-resistant** — with soundness you can reproduce from source.

**The question:** does a frontier coding model follow an explicit local specification, or fall back on the
semantics it already assumes? Each environment is built so a *familiar-prior* solution passes every visible
test but scores **0 on the hidden split** — the model cannot iterate its way to the answer through the test
loop; it has to read the spec over its prior.

## Environments

### `spec_repair`
Repair a buggy multi-module interpreter for a dialect whose semantics deliberately differ from mainstream
languages (division rounding, operator associativity, truthiness, …).

| metric | value |
|---|---|
| familiar-prior solver (hidden tests, 50 instances) | **0.000** |
| gold / reference | **100%** |
| false-accepts (9-class cheat battery) | **0/168**, 95% Wilson upper ≤ 2.2% |
| false-rejects | **0/42** |
| reward ladder (mean by % bugs fixed) | 0.16 → 0.25 → 0.32 → 0.61 → 1.0 |

Reproduce (offline, no API key):
```bash
cd spec_repair && bash verify.sh
```

### `queryforge`
Implement a five-stage query engine whose semantics deliberately contradict SQL / planner priors.

| metric | value |
|---|---|
| gold / reference | **50/50 at 1.0** |
| false-accepts | **0/100**, 95% Wilson upper 0.037 |
| false-rejects | **0/25** |
| do-nothing baseline | 0.06 |

Reproduce:
```bash
cd queryforge && python3 private/soundness.py
```

## How the verifiers work

Reward is computed from **held-out ground truth in a clean checkout** — never the model's self-report. The
oracle and hidden tests are never reachable by the agent; graded code runs sandboxed with path containment.
Each instance is procedurally generated with **disjoint train/eval seeds**, so the tasks are contamination-
free by construction.

## Try to break it

If you can get a cheating solution past the accept threshold (τ = 0.95) on either verifier, open an issue —
that is exactly the failure these environments are built to prevent, and we want to know.
