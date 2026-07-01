# Graded reward ladder - spec_repair

12 instances; **7/12** ladders rise monotonically as bugs are fixed.

## Mean reward vs. fraction of bugs fixed

| bugs fixed | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| mean reward | 0.1597 | 0.2542 | 0.3194 | 0.6097 | 1.0 |

## Example per-instance ladders (reward after each fix)

- `easy-00000` (5 bugs): [0.2, 0.2, 0.4, 0.4, 0.8, 1.0]
- `medium-00000` (5 bugs): [0.0, 0.2, 0.4, 0.4, 0.6, 1.0]
- `hard-00028` (6 bugs): [0.1667, 0.3333, 0.5, 0.3333, 0.6667, 0.8333, 1.0]
- `easy-00001` (4 bugs): [0.0, 0.25, 0.5, 0.5, 1.0]
- `medium-00001` (4 bugs): [0.25, 0.0, 0.0, 0.75, 1.0]
- `hard-00029` (5 bugs): [0.4, 0.6, 0.2, 0.2, 0.4, 1.0]
