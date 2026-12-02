# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Barkie303/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Barkie303/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram solver built for the make.fun "Build the best nonogram solver"
competition. Single-file Node.js program (`main.ts`, no dependencies) that
answers all 10 instances within the 60-second budget.

## Approach

Lazy clause generation (LCG) over cell variables:

- **Exact line solver** — bitset DP over the clue automaton computes, for
  every row/column, the cells forced filled/empty across all valid
  placements (generalized arc consistency), or detects contradiction.
- **Propagation** — a dirty-line worklist interleaves line GAC with
  watched-literal unit propagation over learnt clauses.
- **Clause learning** — 1-UIP conflict analysis where every GAC deduction
  carries a reason clause refined to an irreducible core of forcing cells
  (via DP reachability), plus learnt-clause minimization, VSIDS, phase
  saving, target phases, Glucose-style LBD restarts and clause-database
  reduction.
- **Probing** — failed-literal probing at the root turns singleton
  inconsistencies into learnt clauses before search starts.
- **Branching** — placement lookahead: candidate placements of the
  most-constrained line (best by perpendicular marginals, plus sampled
  variants) are probed, failures are learned from, and the placement whose
  propagation assigns the most cells is chosen.

Budgets count conflicts and line solves (never wall clock), so two runs
produce byte-identical output. Every instance always gets a well-formed
solution file; unsolved instances fall back to a greedy completion of the
best partial grid found.
