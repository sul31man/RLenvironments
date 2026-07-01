# spec_repair - familiar-fix (OOD) receipt

Over 50 eval instances, a confident **standard-semantics** interpreter (what a model applies by instinct) scored, on each dialect's **hidden** tests:

- **mean 0.000**, median 0.000, range 0.000-0.000  (gold = 1.000)

So a model that confidently does the familiar thing lands a **complete but wrong** solution well below gold - the failure is a flawed OOD approach, not running out of steps. Features where the familiar approach fails most often:

| feature | familiar-approach failure rate |
|---|---|
| associativity | 1.00 |
| division | 1.00 |
| equality | 1.00 |
| logic | 1.00 |
| modulo | 1.00 |
| precedence | 1.00 |
| truthiness | 1.00 |
| unary | 1.00 |
