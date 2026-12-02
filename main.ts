// Nonogram solver: exact line solving (bitset DP over the clue automaton),
// worklist propagation, probing with branch merging, and budgeted backtracking
// search. Deterministic: all budgets count work units, never the wall clock,
// so two runs produce byte-identical output.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2; // cell states: unknown, filled, empty
let work = 0; // global work counter, in line-DP cell steps

// Line automaton states, laid out as: gap(0), in(0,1..c0), gap(1), in(1,1..c1), ..., gap(k).
// Filled moves state s -> s+1 for s in fillSrc; empty keeps gap states and moves
// block-end states s -> s+1. Both images are single bitset ops.
function makeLine(clue, n) {
  let fillSrc = 0n, gapM = 0n, endM = 0n, s = 0, lastEnd = -1;
  gapM |= 1n << BigInt(s++);
  for (let b = 0; b < clue.length; b++) {
    for (let j = 0; j < clue[b]; j++) {
      fillSrc |= 1n << BigInt(s - 1);
      if (j === clue[b] - 1) { endM |= 1n << BigInt(s); lastEnd = s; }
      s++;
    }
    gapM |= 1n << BigInt(s++);
  }
  const accept = (1n << BigInt(s - 1)) | (lastEnd >= 0 ? 1n << BigInt(lastEnd) : 0n);
  return { n, fillSrc, gapM, endM, accept, fwd: new Array(n + 1), bwd: new Array(n + 1) };
}

// Exact line solve: forward/backward reachability over the automaton.
// Returns -1 on contradiction, else fills out[] with forced cells (F/E, 0 = free).
function solveLine(L, cells, out) {
  const n = L.n, fwd = L.fwd, bwd = L.bwd;
  work += n;
  fwd[0] = 1n;
  for (let i = 0; i < n; i++) {
    const m = fwd[i], c = cells[i];
    let nm = 0n;
    if (c !== E) nm |= (m & L.fillSrc) << 1n;
    if (c !== F) nm |= (m & L.gapM) | ((m & L.endM) << 1n);
    fwd[i + 1] = nm;
  }
  if ((fwd[n] & L.accept) === 0n) return -1;
  bwd[n] = L.accept;
  for (let i = n - 1; i >= 0; i--) {
    const m = bwd[i + 1], c = cells[i];
    let nm = 0n;
    if (c !== E) nm |= (m >> 1n) & L.fillSrc;
    if (c !== F) nm |= (m & L.gapM) | ((m >> 1n) & L.endM);
    bwd[i] = nm;
  }
  for (let i = 0; i < n; i++) {
    if (cells[i] !== U) { out[i] = 0; continue; }
    const b1 = bwd[i + 1];
    const canF = (fwd[i] & ((b1 >> 1n) & L.fillSrc)) !== 0n;
    const canE = (fwd[i] & ((b1 & L.gapM) | ((b1 >> 1n) & L.endM))) !== 0n;
    out[i] = canF && !canE ? F : canE && !canF ? E : 0;
  }
  return 0;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number).filter((x) => x > 0);
  };
  const rowClues = [], colClues = [];
  for (let r = 0; r < h; r++) rowClues.push(clue(lines[1 + r]));
  for (let c = 0; c < w; c++) colClues.push(clue(lines[1 + h + c]));
  return {
    w, h, rowClues, colClues,
    rows: rowClues.map((c) => makeLine(c, w)),
    cols: colClues.map((c) => makeLine(c, h)),
    rowSum: rowClues.map((c) => c.reduce((a, b) => a + b, 0)),
    colSum: colClues.map((c) => c.reduce((a, b) => a + b, 0)),
  };
}

const lc = new Int8Array(256), lo = new Int8Array(256);
// Worklist propagation. rowD/colD mark dirty lines; returns false on contradiction.
function propagate(p, g, rowD, colD) {
  const q = [];
  for (let r = 0; r < p.h; r++) if (rowD[r]) q.push(r);
  for (let c = 0; c < p.w; c++) if (colD[c]) q.push(p.h + c);
  for (let qi = 0; qi < q.length; qi++) {
    const id = q[qi];
    if (id < p.h) {
      rowD[id] = 0;
      for (let c = 0; c < p.w; c++) lc[c] = g[id * p.w + c];
      if (solveLine(p.rows[id], lc, lo) < 0) return false;
      for (let c = 0; c < p.w; c++) if (lo[c]) {
        g[id * p.w + c] = lo[c];
        if (!colD[c]) { colD[c] = 1; q.push(p.h + c); }
      }
    } else {
      const c = id - p.h; colD[c] = 0;
      for (let r = 0; r < p.h; r++) lc[r] = g[r * p.w + c];
      if (solveLine(p.cols[c], lc, lo) < 0) return false;
      for (let r = 0; r < p.h; r++) if (lo[r]) {
        g[r * p.w + c] = lo[r];
        if (!rowD[r]) { rowD[r] = 1; q.push(r); }
      }
    }
  }
  return true;
}

function countUnknown(g) {
  let n = 0;
  for (let i = 0; i < g.length; i++) if (g[i] === U) n++;
  return n;
}

// Probing: tentatively fix each candidate cell both ways and propagate.
// A contradicting branch fixes the cell to the other value; cells forced to the
// same value in both branches are fixed too (branch merging). Returns false if
// the grid itself is contradictory.
function probe(p, g, budgetEnd) {
  const rowD = new Uint8Array(p.h), colD = new Uint8Array(p.w);
  const markCell = (idx) => { rowD[(idx / p.w) | 0] = 1; colD[idx % p.w] = 1; };
  while (work < budgetEnd) {
    const ru = new Int32Array(p.h), cu = new Int32Array(p.w), cand = [];
    for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++)
      if (g[r * p.w + c] === U) { ru[r]++; cu[c]++; cand.push(r * p.w + c); }
    if (!cand.length) return true;
    cand.sort((a, b) => (ru[(a / p.w) | 0] + cu[a % p.w]) - (ru[(b / p.w) | 0] + cu[b % p.w]) || a - b);
    let progress = false;
    for (const idx of cand) {
      if (work >= budgetEnd) break;
      if (g[idx] !== U) continue;
      const gF = g.slice(); gF[idx] = F; markCell(idx);
      const okF = propagate(p, gF, rowD, colD);
      if (!okF) {
        g[idx] = E; markCell(idx);
        if (!propagate(p, g, rowD, colD)) return false;
        progress = true; continue;
      }
      const gE = g.slice(); gE[idx] = E; markCell(idx);
      const okE = propagate(p, gE, rowD, colD);
      if (!okE) {
        g[idx] = F; markCell(idx);
        if (!propagate(p, g, rowD, colD)) return false;
        progress = true; continue;
      }
      let merged = false;
      for (let i = 0; i < g.length; i++)
        if (g[i] === U && gF[i] !== U && gF[i] === gE[i]) { g[i] = gF[i]; markCell(i); merged = true; }
      if (merged) {
        if (!propagate(p, g, rowD, colD)) return false;
        progress = true;
      }
    }
    if (!progress) return true;
  }
  return true;
}

// Backtracking search: propagate, probe, then branch on the most constrained
// unknown cell. Tracks the most-complete grid seen as a fallback answer.
function search(p, g, budgetEnd, best) {
  const rowD = new Uint8Array(p.h).fill(1), colD = new Uint8Array(p.w).fill(1);
  if (!propagate(p, g, rowD, colD)) return null;
  const probeEnd = Math.min(budgetEnd, work + p.w * p.h * 4000);
  if (!probe(p, g, probeEnd)) return null;
  const unk = countUnknown(g);
  if (unk < best.unk) { best.unk = unk; best.grid = g.slice(); }
  if (unk === 0) return g;
  if (work >= budgetEnd) return null;
  const ru = new Int32Array(p.h), cu = new Int32Array(p.w);
  for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++)
    if (g[r * p.w + c] === U) { ru[r]++; cu[c]++; }
  let idx = -1, score = Infinity;
  for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++) {
    if (g[r * p.w + c] !== U) continue;
    const s = ru[r] + cu[c];
    if (s < score) { score = s; idx = r * p.w + c; }
  }
  const r0 = (idx / p.w) | 0, c0 = idx % p.w;
  const dens = (p.rowSum[r0] / p.w + p.colSum[c0] / p.h) / 2;
  const first = dens >= 0.5 ? F : E;
  for (const v of [first, first === F ? E : F]) {
    const g2 = g.slice(); g2[idx] = v;
    const res = search(p, g2, budgetEnd, best);
    if (res) return res;
    if (work >= budgetEnd) return null;
  }
  return null;
}

function gridOk(p, g) {
  const runs = (get, n) => {
    const out = []; let run = 0;
    for (let i = 0; i < n; i++) { if (get(i) === F) run++; else if (run) { out.push(run); run = 0; } }
    if (run) out.push(run);
    return out;
  };
  const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  for (let r = 0; r < p.h; r++) if (!eq(runs((c) => g[r * p.w + c], p.w), p.rowClues[r])) return false;
  for (let c = 0; c < p.w; c++) if (!eq(runs((r) => g[r * p.w + c], p.h), p.colClues[c])) return false;
  return true;
}

function writeOut(id, p, g) {
  const rows = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) s += g[r * p.w + c] === F ? '#' : '.';
    rows.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), rows.join('\n') + '\n');
}

const TOTAL_WORK = 400000000; // calibrated below to stay well under the 60 s wall
const ids = readdirSync(IN).sort().filter((id) => existsSync(join(IN, id, 'puzzle.txt')));
const puzs = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
for (const { id, p } of puzs) writeOut(id, p, new Int8Array(p.w * p.h)); // well-formed fallback first
const order = [...puzs].sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
let areaLeft = order.reduce((a, x) => a + x.p.w * x.p.h, 0);
for (const { id, p } of order) {
  const area = p.w * p.h;
  const share = Math.max(2000000, Math.floor((TOTAL_WORK - work) * area / areaLeft));
  areaLeft -= area;
  const best = { unk: Infinity, grid: new Int8Array(area) };
  const solved = search(p, new Int8Array(area), work + share, best);
  const g = solved && gridOk(p, solved) ? solved : best.grid;
  writeOut(id, p, g);
  console.error(id, p.w + 'x' + p.h, solved ? 'solved' : 'fallback unk=' + best.unk, 'work=' + work);
}
