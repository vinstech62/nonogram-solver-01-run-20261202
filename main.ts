// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026"
// bounty (nonogram-solver-01-run-20261202).
//
// Method (written from scratch for this entry):
//   1. Exact line solving: for every row and column, a forward/backward
//      dynamic program over the clue's blocks finds which cells are filled
//      in every placement consistent with the cells known so far, and which
//      are empty in every placement. Cells decided by all placements are
//      fixed; the process repeats to a fixed point.
//   2. Search: when line solving stalls, pick the line with the fewest
//      unknown cells, count its consistent placements (capped), and branch
//      over them when there are few; otherwise branch on one cell of that
//      line. Every branch re-runs line solving with propagation.
//   3. The search budget is a deterministic count of search nodes, never
//      wall-clock time, so two runs write byte-identical outputs. If the
//      budget runs out on a puzzle, the line-solved partial grid (unknown
//      cells left empty) is written, so the instance stays answered in
//      format.
//
// Node 22, standard library only. Reads $MAKEFUN_INPUT_DIR (default
// /input), writes $MAKEFUN_OUTPUT_DIR (default /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (node counts, never wall-clock time).
const MAX_NODES_PER_PUZZLE = 12000;
const MAX_NODES_TOTAL = 25000;
const MAX_PROBE_TRIALS_PER_PUZZLE = 30000;
const MAX_PROBE_TRIALS_TOTAL = 50000;
const SEARCH_PASSES = 2;
// Large puzzles (over 2500 cells) barely respond to probing or search —
// their lines are too loose — so they get a small, fixed effort slice and
// the wall budget stays with the puzzles that can actually be solved.
const LARGE_CELLS = 2500;
const MAX_NODES_LARGE = 3000;
const MAX_PROBE_TRIALS_LARGE = 8000;
const PLACEMENT_BRANCH_LIMIT = 512;
const COUNT_CAP = 1000000000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

/**
 * Exact per-line solver. Scratch tables are reused across calls within one
 * puzzle: fwd[j][i] = the first j blocks fit inside [0, i); bwd[j][i] =
 * blocks j.. fit inside [i, L). Stride S = L + 1.
 */
export class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private cnt: Float64Array;
  private filledBefore: Int32Array;
  private emptyBefore: Int32Array;
  private canEmptyScratch: Uint8Array;
  private fillMarkScratch: Int32Array;
  private maxL: number;
  private maxK: number;

  constructor(maxL: number, maxK: number) {
    this.maxL = maxL;
    this.maxK = maxK;
    const s = maxL + 1;
    this.fwd = new Uint8Array((maxK + 1) * s);
    this.bwd = new Uint8Array((maxK + 1) * s);
    this.cnt = new Float64Array((maxK + 1) * s);
    this.filledBefore = new Int32Array(s);
    this.emptyBefore = new Int32Array(s);
    this.canEmptyScratch = new Uint8Array(maxL);
    this.fillMarkScratch = new Int32Array(s);
  }

  private prefixes(line: Int8Array): void {
    const L = line.length;
    this.filledBefore[0] = 0;
    this.emptyBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    }
  }

  /** Fill fwd/bwd for this line and clue; false when no placement fits. */
  private tables(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const S = L + 1;
    this.prefixes(line);
    const f = this.fwd;
    const b = this.bwd;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    for (let i = 0; i <= L; i++) f[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) f[j * S] = 0; // no block fits in an empty prefix
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && f[row + i - 1]) ok = 1;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && eb[i] - eb[s] === 0) {
            if (j === 1) ok = f[s] ? 1 : 0;
            else if (s >= 1 && line[s - 1] !== FILLED && f[prev + s - 1]) ok = 1;
          }
        }
        f[row + i] = ok;
      }
    }
    if (!f[k * S + L]) return false;
    const kl = k * S;
    const fbL = fb[L];
    for (let i = 0; i <= L; i++) b[kl + i] = fbL - fb[i] === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) b[j * S + L] = 0; // blocks remain, empty suffix fits none
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const row = j * S;
      const next = (j + 1) * S;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && b[row + i + 1]) ok = 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && eb[e] - eb[i] === 0) {
            if (j === k - 1) ok = b[kl + e] ? 1 : 0;
            else if (e < L && line[e] !== FILLED && b[next + e + 1]) ok = 1;
          }
        }
        b[row + i] = ok;
      }
    }
    return true;
  }

  /**
   * Solve one line exactly. Writes the deduced value of every cell into
   * `out` (FILLED / EMPTY / UNKNOWN) and answers false on contradiction.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const S = L + 1;
    if (!this.tables(line, clue)) return false;
    const f = this.fwd;
    const b = this.bwd;
    const eb = this.emptyBefore;
    // canEmpty[c]: some split of the blocks leaves cell c empty.
    const canEmptyArr = this.canEmptyScratch;
    canEmptyArr.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] !== UNKNOWN) continue;
      for (let j = 0; j <= k; j++) {
        if (f[j * S + c] && b[j * S + c + 1]) {
          canEmptyArr[c] = 1;
          break;
        }
      }
    }
    // fillMark: difference array over the feasible starts of every block;
    // a cell is fillable in some placement iff its running sum is > 0.
    const fillMark = this.fillMarkScratch;
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (eb[e] - eb[s] !== 0) continue;
        const left = j === 0
          ? f[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && f[j * S + s - 1] === 1;
        if (!left) continue;
        const right = j === k - 1
          ? b[k * S + e] === 1
          : e < L && line[e] !== FILLED && b[(j + 1) * S + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      if (line[c] === EMPTY) {
        out[c] = EMPTY;
        continue;
      }
      const canFill = run > 0;
      const canEmpty = canEmptyArr[c] === 1;
      if (!canEmpty && !canFill) return false;
      out[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
    }
    return true;
  }

  /** Number of placements of the clue consistent with the line, capped. */
  countPlacements(line: Int8Array, clue: number[]): number {
    const L = line.length;
    const k = clue.length;
    const S = L + 1;
    this.prefixes(line);
    const c = this.cnt;
    const fb = this.filledBefore;
    const eb = this.emptyBefore;
    for (let i = 0; i <= L; i++) c[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) c[j * S] = 0; // no block fits in an empty prefix
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += c[row + i - 1];
        const s = i - len;
        if (s >= 0 && eb[i] - eb[s] === 0) {
          if (j === 1) v += c[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += c[prev + s - 1];
        }
        c[row + i] = v > COUNT_CAP ? COUNT_CAP : v;
      }
    }
    return c[k * S + L];
  }

  /**
   * Every full assignment of the line consistent with the clue and the
   * known cells (at most `limit` of them). Caller checks the count first.
   */
  enumeratePlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const S = L + 1;
    if (!this.tables(line, clue)) return [];
    const f = this.fwd;
    const b = this.bwd;
    const eb = this.emptyBefore;
    const results: Int8Array[] = [];
    const cur = new Int8Array(L).fill(EMPTY);
    const rec = (j: number, pos: number): void => {
      if (results.length >= limit) return;
      if (j === k) {
        results.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        const e = s + len;
        if (eb[e] - eb[s] !== 0) {
          if (line[s] === FILLED) return;
          continue;
        }
        const left = j === 0
          ? f[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && f[j * S + s - 1] === 1;
        if (!left) {
          if (line[s] === FILLED) return;
          continue;
        }
        const right = j === k - 1
          ? b[k * S + e] === 1
          : e < L && line[e] !== FILLED && b[(j + 1) * S + e + 1] === 1;
        if (!right) {
          if (line[s] === FILLED) return;
          continue;
        }
        for (let i = s; i < e; i++) cur[i] = FILLED;
        rec(j + 1, e + 1);
        for (let i = s; i < e; i++) cur[i] = EMPTY;
        if (results.length >= limit) return;
        // A known-filled cell at s must be covered by this block: no
        // later start can cover it, so stop trying starts here.
        if (line[s] === FILLED) return;
      }
    };
    rec(0, 0);
    return results;
  }
}

function lineMatches(line: Int8Array, clue: number[]): boolean {
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  if (runs.length !== clue.length) return false;
  for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  return true;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction';

/**
 * Line solving to a fixed point. `grid` is changed in place; the dirty
 * flags say which lines may still move. Answers 'solved' when no unknown
 * cell remains and every line fits its clue. `maxPasses` caps the sweep
 * passes (a cap keeps a search node cheap; every deduction made is still
 * sound, and a grid with no unknown left is verified line by line before
 * 'solved' is answered).
 */
export function propagate(
  p: Puzzle,
  grid: Int8Array,
  ls: LineSolver,
  dirtyR: Uint8Array,
  dirtyC: Uint8Array,
  maxPasses: number = Infinity,
): PropStatus {
  const { width: W, height: H } = p;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let passes = 0;
  for (let more = true; more; ) {
    if (passes >= maxPasses) break;
    passes++;
    more = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(rowBuf, p.rows[y])) return 'contradiction';
        continue;
      }
      if (!ls.solveLine(rowBuf, p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          dirtyC[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!lineMatches(colBuf, p.cols[x])) return 'contradiction';
        continue;
      }
      if (!ls.solveLine(colBuf, p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          dirtyR[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  // No unknown cell left: verify every line (a capped pass may have left
  // a full line unprocessed) before answering 'solved'.
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (!lineMatches(rowBuf, p.rows[y])) return 'contradiction';
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    if (!lineMatches(colBuf, p.cols[x])) return 'contradiction';
  }
  return 'solved';
}

interface Budget {
  nodes: number;
  maxNodes: number;
  exhausted: boolean;
  probeTrials: number;
  maxProbeTrials: number;
}

export function freshDirty(p: Puzzle): [Uint8Array, Uint8Array] {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

/**
 * Probing: for each unknown cell, try it filled and empty (each trial is
 * line solving with propagation from that cell). A value that contradicts
 * is ruled out; cells both trials agree on are fixed. Repeats passes
 * until one moves nothing. `grid` must already be propagated to a fixed
 * point. Trial count is the deterministic budget.
 */
function probe(p: Puzzle, grid: Int8Array, ls: LineSolver, budget: Budget): PropStatus {
  const { width: W, height: H } = p;
  for (let pass = true; pass; ) {
    pass = false;
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    if (cells.length === 0) return 'solved';
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.probeTrials >= budget.maxProbeTrials) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const trials: (Int8Array | null)[] = [null, null];
      const statuses: PropStatus[] = ['stuck', 'stuck'];
      for (let t = 0; t < 2; t++) {
        const g = grid.slice();
        g[cell] = t === 0 ? FILLED : EMPTY;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        statuses[t] = propagate(p, g, ls, dr, dc);
        trials[t] = g;
        budget.probeTrials++;
        if (budget.probeTrials >= budget.maxProbeTrials) break;
      }
      if (statuses[0] === 'solved') {
        grid.set(trials[0]!);
        return 'solved';
      }
      if (statuses[1] === 'solved') {
        grid.set(trials[1]!);
        return 'solved';
      }
      let setValue = -1;
      if (statuses[0] === 'contradiction' && statuses[1] === 'contradiction') return 'contradiction';
      if (statuses[0] === 'contradiction') setValue = EMPTY;
      else if (statuses[1] === 'contradiction') setValue = FILLED;
      if (setValue >= 0) {
        grid[cell] = setValue;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const st = propagate(p, grid, ls, dr, dc);
        if (st !== 'stuck') return st;
        pass = true;
        continue;
      }
      if (statuses[0] !== 'stuck' || statuses[1] !== 'stuck') continue;
      // Both trials stuck: keep what they agree on.
      const a = trials[0]!;
      const b = trials[1]!;
      let any = false;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
          grid[i] = a[i];
          dr[(i / W) | 0] = 1;
          dc[i % W] = 1;
          any = true;
        }
      }
      if (any) {
        const st = propagate(p, grid, ls, dr, dc);
        if (st !== 'stuck') return st;
        pass = true;
      }
    }
  }
  return 'stuck';
}

/**
 * Depth-first search with propagation at every node. Returns a solved
 * grid, or null when the budget ran out (caller falls back to the
 * line-solved partial grid).
 */
function search(p: Puzzle, root: Int8Array, ls: LineSolver, budget: Budget): Int8Array | null {
  const { width: W, height: H } = p;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  const rowFirst = new Int32Array(H);

  const visit = (grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): Int8Array | null => {
    if (budget.exhausted) return null;
    budget.nodes++;
    if (budget.nodes > budget.maxNodes) {
      budget.exhausted = true;
      return null;
    }
    const status = propagate(p, grid, ls, dirtyR, dirtyC, SEARCH_PASSES);
    if (status === 'contradiction' || budget.exhausted) return null;
    if (status === 'solved') return grid;

    // Most constrained line: fewest unknown cells (rows first, then cols,
    // in index order — deterministic). One pass counts both.
    rowUnk.fill(0);
    colUnk.fill(0);
    rowFirst.fill(-1);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          rowUnk[y]++;
          colUnk[x]++;
          if (rowFirst[y] < 0) rowFirst[y] = y * W + x;
        }
      }
    }
    let bestKind = 0; // 0 = row, 1 = col
    let bestIdx = -1;
    let bestUnknown = Infinity;
    for (let y = 0; y < H; y++) {
      if (rowUnk[y]! > 0 && rowUnk[y]! < bestUnknown) {
        bestUnknown = rowUnk[y]!;
        bestKind = 0;
        bestIdx = y;
      }
    }
    for (let x = 0; x < W; x++) {
      if (colUnk[x]! > 0 && colUnk[x]! < bestUnknown) {
        bestUnknown = colUnk[x]!;
        bestKind = 1;
        bestIdx = x;
      }
    }
    if (bestIdx < 0) return null;

    const L = bestKind === 0 ? W : H;
    const line = new Int8Array(L);
    const clue = bestKind === 0 ? p.rows[bestIdx]! : p.cols[bestIdx]!;
    if (bestKind === 0) {
      for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x];
    } else {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx];
    }

    const count = ls.countPlacements(line, clue);
    if (count > 1 && count <= PLACEMENT_BRANCH_LIMIT) {
      const placements = ls.enumeratePlacements(line, clue, PLACEMENT_BRANCH_LIMIT);
      for (const pl of placements) {
        const g = grid.slice();
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        if (bestKind === 0) {
          for (let x = 0; x < W; x++) {
            if (pl[x] !== g[bestIdx * W + x]) {
              g[bestIdx * W + x] = pl[x]!;
              dc[x] = 1;
            }
          }
        } else {
          for (let y = 0; y < H; y++) {
            if (pl[y] !== g[y * W + bestIdx]) {
              g[y * W + bestIdx] = pl[y]!;
              dr[y] = 1;
            }
          }
        }
        const r = visit(g, dr, dc);
        if (r !== null) return r;
        if (budget.exhausted) return null;
      }
      return null;
    }

    // Single-cell branch on the first unknown cell of that line.
    let cell = -1;
    if (bestKind === 0) {
      cell = rowFirst[bestIdx]!;
    } else {
      for (let y = 0; y < H; y++) {
        if (grid[y * W + bestIdx] === UNKNOWN) {
          cell = y * W + bestIdx;
          break;
        }
      }
    }
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(cell / W) | 0] = 1;
      dc[cell % W] = 1;
      const r = visit(g, dr, dc);
      if (r !== null) return r;
      if (budget.exhausted) return null;
    }
    return null;
  };

  const [dr0, dc0] = freshDirty(p);
  return visit(root, dr0, dc0);
}

export function solvePuzzle(p: Puzzle, budget: Budget): Int8Array {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const ls = new LineSolver(maxL, maxK);
  const grid = new Int8Array(p.width * p.height);
  const [dr, dc] = freshDirty(p);
  const status = propagate(p, grid, ls, dr, dc);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return grid; // no solution exists; still answer in format
  const probed = probe(p, grid, ls, budget);
  if (probed === 'solved') return grid;
  if (probed === 'contradiction') return grid;
  const solved = search(p, grid, ls, budget);
  if (solved !== null) return solved;
  // Budget exhausted (or search failed): the line-solved partial grid,
  // unknown cells left empty by the writer, keeps the format valid.
  return grid;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const isMain = process.argv[1] !== undefined
  && new URL(import.meta.url).pathname === process.argv[1];
if (isMain) {
const budget: Budget = { nodes: 0, maxNodes: MAX_NODES_TOTAL, exhausted: false, probeTrials: 0, maxProbeTrials: MAX_PROBE_TRIALS_TOTAL };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const large = puzzle.width * puzzle.height > LARGE_CELLS;
  const perPuzzle: Budget = {
    nodes: 0,
    maxNodes: Math.min(large ? MAX_NODES_LARGE : MAX_NODES_PER_PUZZLE, MAX_NODES_TOTAL - budget.nodes),
    exhausted: false,
    probeTrials: 0,
    maxProbeTrials: Math.min(large ? MAX_PROBE_TRIALS_LARGE : MAX_PROBE_TRIALS_PER_PUZZLE, MAX_PROBE_TRIALS_TOTAL - budget.probeTrials),
  };
  const grid = solvePuzzle(puzzle, perPuzzle);
  budget.nodes += perPuzzle.nodes;
  budget.probeTrials += perPuzzle.probeTrials;
  if (budget.nodes >= MAX_NODES_TOTAL) budget.exhausted = true;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
}
