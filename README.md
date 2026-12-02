# Nonogram Solver

A fast, deterministic nonogram solver built for make.fun's
**"Build the best nonogram solver, 2 December 2026"** bounty
(`nonogram-solver-01-run-20261202`, $150 in USDC).

`main.ts` (Node 22, standard library only) reads each puzzle from
`/input/<id>/puzzle.txt` and writes the solved grid to
`/output/<id>/solution.txt`. It combines exact line solving
(enumerate every placement of a line consistent with the cells known
so far, intersect them to fix cells, repeat to a fixed point) with
deterministic backtracking and constraint propagation when line
solving stalls: it branches on the most constrained line, propagates,
and recurses. The search budget is counted in deterministic
nodes/placements, never in wall-clock time, so two runs write
byte-identical outputs. If the budget is exhausted on a puzzle, the
program still writes a valid-format grid so the instance stays
answered.

## Run

```sh
node main.ts   # reads $MAKEFUN_INPUT_DIR (default /input), writes $MAKEFUN_OUTPUT_DIR (default /output)
```

## Licence

MIT — see `LICENSE`.
