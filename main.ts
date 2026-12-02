// Exact nonogram solver, written fresh for nonogram-solver-01-run-20261202.
// Method: exact per-line solving with forward/backward dynamic programming
// (a cell is forced when every placement consistent with the known cells
// agrees on it), iterated to a fixed point over rows and columns; then
// depth-first search that branches over the whole placements of the line
// with the fewest consistent placements (counted exactly by a capped DP),
// with single-cell branching as a fallback. All limits are deterministic
// work counts: no clock, no randomness, no environment-dependent branching,
// so two runs produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const BRANCH_CAP = 32; // branch over a line only when it has at most this many placements
const NODE_BUDGET = 20000; // DFS nodes per puzzle (deterministic work units)
const LINE_BUDGET = 200000; // line solves per puzzle (deterministic work units)
const PROBE_SOFT_MAX = 200000; // line solves the root probe may spend (deterministic)

// ---------- reusable scratch ----------
let prefE = new Int32Array(0);
let prefF = new Int32Array(0);
let fwd = new Uint8Array(0);
let bwd = new Uint8Array(0);
let cnt = new Int32Array(0);
let fillMark = new Int32Array(0);

function ensureScratch(L, k) {
  if (prefE.length < L + 1) {
    prefE = new Int32Array(L + 1);
    prefF = new Int32Array(L + 1);
  }
  const S = L + 1;
  if (fwd.length < (k + 1) * S) {
    fwd = new Uint8Array((k + 1) * S);
    bwd = new Uint8Array((k + 1) * S);
  }
  if (cnt.length < (k + 1) * S) cnt = new Int32Array((k + 1) * S);
  if (fillMark.length < L + 1) fillMark = new Int32Array(L + 1);
}

function buildPref(line) {
  const L = line.length;
  prefE[0] = 0;
  prefF[0] = 0;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
  }
}
const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
const noFilled = (a, b) => prefF[b] - prefF[a] === 0;

// ---------- exact line solving ----------
// Solves one line exactly: writes into `out` every cell all placements
// consistent with the known cells agree on (FILLED / EMPTY / UNKNOWN).
// Returns false when no placement fits (contradiction).
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  buildPref(line);
  const S = L + 1;
  // fwd[j*S+i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const prev = (j - 1) * S;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * S + L] !== 1) return false;
  // bwd[j*S+i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * S + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * S;
    const next = (j + 1) * S;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * S + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  // fillMark: difference array of cells covered by at least one valid block placement.
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const prev = j * S;
    const next = (j + 1) * S;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s] === 1;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * S + e] === 1;
      else right = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    let e = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) {
          e = true;
          break;
        }
      }
    }
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------- placement counting (capped DP) ----------
// Exact number of placements of `clue` on `line` consistent with known
// cells, capped at `cap` (returns cap when the true count is >= cap).
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  buildPref(line);
  const S = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * S;
    const prev = (j - 1) * S;
    cnt[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * S + L];
}

// ---------- placement enumeration ----------
// Lists every placement (as block-start arrays) consistent with known
// cells, up to `cap` of them. Returns {count, list}.
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  buildPref(line);
  const suf = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suf[j] = suf[j + 1] + clue[j] + (j < k - 1 ? 1 : 0);
  const starts = new Int32Array(k);
  const list = [];
  let count = 0;
  const rec = (j, minS) => {
    if (count >= cap) return;
    if (j === k) {
      // minS is L+1 when the last block ends exactly at L: the trailing
      // range is empty then, so it trivially holds no FILLED cell.
      if (minS >= L || noFilled(minS, L)) {
        count++;
        list.push(Array.from(starts));
      }
      return;
    }
    const len = clue[j];
    const maxS = L - suf[j];
    for (let s = minS; s <= maxS; s++) {
      if (s > 0 && line[s - 1] === FILLED) continue;
      if (!noEmpty(s, s + len)) continue;
      if (!noFilled(minS, s)) continue;
      if (s + len < L && line[s + len] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (count >= cap) return;
    }
  };
  rec(0, 0);
  return { count, list };
}

// ---------- propagation ----------
// Line solving to a fixed point on `grid` (changed in place), starting
// from the dirty lines given (all of them when null). Only lines that cross
// a changed cell are ever re-solved, which keeps a search child's
// propagation cheap: its parent already sat at a fixed point.
// Returns 'solved' | 'stuck' | 'contradiction' | 'aborted'.
function propagate(puz, grid, ctx, seedRows, seedCols) {
  const W = puz.width;
  const H = puz.height;
  const rowQ = [];
  const colQ = [];
  const inR = new Uint8Array(H);
  const inC = new Uint8Array(W);
  const pushR = (y) => {
    if (!inR[y]) {
      inR[y] = 1;
      rowQ.push(y);
    }
  };
  const pushC = (x) => {
    if (!inC[x]) {
      inC[x] = 1;
      colQ.push(x);
    }
  };
  if (seedRows) {
    for (const y of seedRows) pushR(y);
  } else {
    for (let y = 0; y < H; y++) pushR(y);
  }
  if (seedCols) {
    for (const x of seedCols) pushC(x);
  } else {
    for (let x = 0; x < W; x++) pushC(x);
  }
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const y = rowQ.pop();
      inR[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        rowBuf[x] = v;
        if (v === UNKNOWN) unk++;
      }
      if (!unk) continue;
      if (++ctx.lineSolves > ctx.lineMax) return 'aborted';
      if (!solveLine(rowBuf, puz.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          pushC(x);
        }
      }
    }
    while (colQ.length > 0) {
      const x = colQ.pop();
      inC[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        colBuf[y] = v;
        if (v === UNKNOWN) unk++;
      }
      if (!unk) continue;
      if (++ctx.lineSolves > ctx.lineMax) return 'aborted';
      if (!solveLine(colBuf, puz.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          pushR(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

function lineClue(line) {
  const out = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Whether a full grid satisfies every clue.
function verify(puz, grid) {
  const W = puz.width;
  const H = puz.height;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), puz.rows[y])) return false;
  }
  const colBuf = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    if (!sameClue(lineClue(colBuf), puz.cols[x])) return false;
  }
  return true;
}

// Copies one line of the grid into `buf` (rows are views, columns gathered).
function getLine(puz, grid, isRow, idx, buf) {
  const W = puz.width;
  if (isRow) return grid.subarray(idx * W, (idx + 1) * W);
  for (let y = 0; y < puz.height; y++) buf[y] = grid[y * W + idx];
  return buf;
}

function lineUnknowns(puz, grid, isRow, idx) {
  const W = puz.width;
  let n = 0;
  if (isRow) {
    for (let x = 0; x < W; x++) if (grid[idx * W + x] === UNKNOWN) n++;
  } else {
    for (let y = 0; y < puz.height; y++) if (grid[y * W + idx] === UNKNOWN) n++;
  }
  return n;
}

// ---------- branching ----------
// The line with the fewest consistent placements (2..BRANCH_CAP), or null
// when no line qualifies; {contradiction: true} when a line has none.
function pickBranch(puz, grid) {
  const W = puz.width;
  const H = puz.height;
  let best = null;
  const colBuf = new Int8Array(H);
  for (let y = 0; y < H; y++) {
    if (lineUnknowns(puz, grid, true, y) === 0) continue;
    const c = countPlacements(grid.subarray(y * W, (y + 1) * W), puz.rows[y], BRANCH_CAP + 1);
    if (c === 0) return { contradiction: true };
    if (c >= 2 && c <= BRANCH_CAP && (!best || c < best.count)) {
      best = { isRow: true, idx: y, count: c };
      if (c === 2) return best;
    }
  }
  for (let x = 0; x < W; x++) {
    if (lineUnknowns(puz, grid, false, x) === 0) continue;
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    const c = countPlacements(colBuf, puz.cols[x], BRANCH_CAP + 1);
    if (c === 0) return { contradiction: true };
    if (c >= 2 && c <= BRANCH_CAP && (!best || c < best.count)) {
      best = { isRow: false, idx: x, count: c };
      if (c === 2) return best;
    }
  }
  return best;
}

// Fallback: first unknown cell of the line with the fewest unknowns.
function pickCell(puz, grid) {
  const W = puz.width;
  const H = puz.height;
  let best = -1;
  let bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestN) {
      bestN = n;
      best = first;
    }
  }
  return best;
}

// Writes a placement into the grid; returns the seed {rows, cols} of the
// lines that cross a changed cell (the only ones propagation must revisit).
function applyPlacement(grid, puz, branch, starts) {
  const W = puz.width;
  const H = puz.height;
  const clue = branch.isRow ? puz.rows[branch.idx] : puz.cols[branch.idx];
  const L = branch.isRow ? W : H;
  const line = new Int8Array(L).fill(EMPTY);
  for (let j = 0; j < clue.length; j++) {
    const s = starts[j];
    const len = clue[j];
    for (let t = s; t < s + len; t++) line[t] = FILLED;
  }
  const seeds = { rows: [], cols: [] };
  if (branch.isRow) {
    const y = branch.idx;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== line[x]) {
        grid[y * W + x] = line[x];
        seeds.cols.push(x);
      }
    }
  } else {
    const x = branch.idx;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] !== line[y]) {
        grid[y * W + x] = line[y];
        seeds.rows.push(y);
      }
    }
  }
  return seeds;
}

// ---------- probing ----------
// Full probing on `grid` (changed in place): every unknown cell is tried
// both ways with propagation; a value that contradicts is ruled out, and
// cells both trials agree on are set. Repeats until a full pass moves
// nothing. Returns 'solved' | 'stuck' | 'contradiction' | 'aborted'.
// Bounded by a deterministic soft line-solve allowance so the search keeps
// most of the budget.
function probe(puz, grid, ctx) {
  const W = puz.width;
  const H = puz.height;
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.lineSolves > ctx.probeSoftMax) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      let ga = null;
      let gb = null;
      let sa;
      let sb;
      {
        const g = grid.slice();
        g[cell] = FILLED;
        sa = propagate(puz, g, ctx, [y], [x]);
        if (sa === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (sa === 'stuck') ga = g;
        else if (sa === 'aborted') return 'aborted';
      }
      {
        const g = grid.slice();
        g[cell] = EMPTY;
        sb = propagate(puz, g, ctx, [y], [x]);
        if (sb === 'solved') {
          grid.set(g);
          return 'solved';
        }
        if (sb === 'stuck') gb = g;
        else if (sb === 'aborted') return 'aborted';
      }
      if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
      if (sa === 'contradiction' || sb === 'contradiction') {
        grid[cell] = sa === 'contradiction' ? EMPTY : FILLED;
        const st = propagate(puz, grid, ctx, [y], [x]);
        if (st === 'solved') return 'solved';
        if (st !== 'stuck') return st;
        moved = true;
        continue;
      }
      // Both trials survive: set every cell they agree on.
      let agreed = false;
      const seeds = { rows: [], cols: [] };
      const seenR = new Uint8Array(H);
      const seenC = new Uint8Array(W);
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && ga[i] !== UNKNOWN && ga[i] === gb[i]) {
          grid[i] = ga[i];
          agreed = true;
          const yy = (i / W) | 0;
          const xx = i % W;
          if (!seenR[yy]) {
            seenR[yy] = 1;
            seeds.rows.push(yy);
          }
          if (!seenC[xx]) {
            seenC[xx] = 1;
            seeds.cols.push(xx);
          }
        }
      }
      if (agreed) {
        const st = propagate(puz, grid, ctx, seeds.rows, seeds.cols);
        if (st === 'solved') return 'solved';
        if (st !== 'stuck') return st;
        moved = true;
      }
    }
    if (!moved) return 'stuck';
  }
}

// ---------- search ----------
function dfs(puz, grid, ctx, seeds) {
  if (++ctx.nodes > ctx.nodesMax) {
    ctx.aborted = true;
    return null;
  }
  const st = propagate(puz, grid, ctx, seeds ? seeds.rows : null, seeds ? seeds.cols : null);
  if (st === 'solved') return grid;
  if (st !== 'stuck') return null;
  const branch = pickBranch(puz, grid);
  if (branch && branch.contradiction) return null;
  if (branch) {
    const buf = new Int8Array(branch.isRow ? puz.width : puz.height);
    const line = getLine(puz, grid, branch.isRow, branch.idx, buf);
    const clue = branch.isRow ? puz.rows[branch.idx] : puz.cols[branch.idx];
    const { list } = enumPlacements(line, clue, branch.count);
    for (const starts of list) {
      const g2 = grid.slice();
      const childSeeds = applyPlacement(g2, puz, branch, starts);
      const r = dfs(puz, g2, ctx, childSeeds);
      if (r) return r;
      if (ctx.aborted) return null;
    }
    return null;
  }
  const cell = pickCell(puz, grid);
  if (cell < 0) return null;
  const y = (cell / puz.width) | 0;
  const x = cell % puz.width;
  for (const v of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    g2[cell] = v;
    const r = dfs(puz, g2, ctx, { rows: [y], cols: [x] });
    if (r) return r;
    if (ctx.aborted) return null;
  }
  return null;
}

function solvePuzzle(puz) {
  // Work budgets scale with puzzle size. The generator's tiers split at
  // 2500 cells (the 40-50 tier tops out at 50x50; the 60-70 tier starts at
  // 60x60). The large tier's lines carry so much slack that this exact
  // solver cannot finish them even with a 10x budget, so it gets a small
  // budget and fails fast instead of eating the whole 60 s run; the
  // smaller tiers keep a generous budget, which is what solves them.
  const big = puz.width * puz.height > 2500;
  const ctx = {
    nodes: 0,
    lineSolves: 0,
    nodesMax: big ? 5000 : NODE_BUDGET,
    lineMax: big ? 50000 : LINE_BUDGET,
    probeSoftMax: big ? 50000 : PROBE_SOFT_MAX,
    aborted: false,
  };
  const grid = new Int8Array(puz.width * puz.height);
  const first = propagate(puz, grid, ctx, null, null);
  if (first === 'solved') return { solved: grid, ctx, rootGrid: grid };
  if (first !== 'stuck') return { solved: null, ctx, rootGrid: grid };
  const pr = probe(puz, grid, ctx);
  if (pr === 'solved') return { solved: grid, ctx, rootGrid: grid };
  if (pr !== 'stuck') return { solved: null, ctx, rootGrid: grid };
  // The grid already sits at a fixed point, so the search root needs no
  // fresh propagation; its children seed only their changed lines.
  const solved = dfsRoot(puz, grid, ctx);
  return { solved, ctx, rootGrid: grid };
}

// Search root: the grid is already propagated to a fixed point.
function dfsRoot(puz, grid, ctx) {
  if (++ctx.nodes > ctx.nodesMax) {
    ctx.aborted = true;
    return null;
  }
  const branch = pickBranch(puz, grid);
  if (branch && branch.contradiction) return null;
  if (branch) {
    const buf = new Int8Array(branch.isRow ? puz.width : puz.height);
    const line = getLine(puz, grid, branch.isRow, branch.idx, buf);
    const clue = branch.isRow ? puz.rows[branch.idx] : puz.cols[branch.idx];
    const { list } = enumPlacements(line, clue, branch.count);
    for (const starts of list) {
      const g2 = grid.slice();
      const childSeeds = applyPlacement(g2, puz, branch, starts);
      const r = dfs(puz, g2, ctx, childSeeds);
      if (r) return r;
      if (ctx.aborted) return null;
    }
    return null;
  }
  const cell = pickCell(puz, grid);
  if (cell < 0) return null;
  const y = (cell / puz.width) | 0;
  const x = cell % puz.width;
  for (const v of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    g2[cell] = v;
    const r = dfs(puz, g2, ctx, { rows: [y], cols: [x] });
    if (r) return r;
    if (ctx.aborted) return null;
  }
  return null;
}

// ---------- I/O ----------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { solved } = solvePuzzle(puz);
    const rows = [];
    for (let y = 0; y < puz.height; y++) {
      let s = '';
      for (let x = 0; x < puz.width; x++) {
        const v = solved ? solved[y * puz.width + x] : UNKNOWN;
        s += v === FILLED ? '#' : '.';
      }
      rows.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}
main();
