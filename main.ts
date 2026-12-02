// Nonogram solver. Random dense puzzles leave line solving almost nothing to
// deduce, so the core is search: exact line DP for propagation, placement
// counting to pick the most constrained line, branch on that line's placements
// ordered by perpendicular marginals, with deterministic restarts. All budgets
// count work units, never the wall clock, so two runs agree byte for byte.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2; // cell states: unknown, filled, empty
const RESTART = { restart: true };
let work = 0; // global work counter

function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// Line automaton states: gap(0), in(0,1..c0), gap(1), in(1,1..c1), ..., gap(k).
// Filled moves s -> s+1 for s in fillSrc; empty keeps gap states, moves block
// ends s -> s+1. Bitset images give an O(n) exact line solve.
function makeLine(clue, n) {
  const nextF = [], nextE = [];
  let fillSrc = 0n, gapM = 0n, endM = 0n, s = 0, lastEnd = -1;
  const add = () => { nextF.push(-1); nextE.push(-1); return s++; };
  let prevGap = add(); gapM |= 1n << BigInt(prevGap);
  for (let b = 0; b < clue.length; b++) {
    let prev = prevGap;
    for (let j = 0; j < clue[b]; j++) {
      const st = add();
      nextF[prev] = st; fillSrc |= 1n << BigInt(prev);
      if (j === clue[b] - 1) { endM |= 1n << BigInt(st); lastEnd = st; }
      prev = st;
    }
    const g = add(); gapM |= 1n << BigInt(g); nextE[prev] = g; prevGap = g;
  }
  for (let i = 0; i < s; i++) if ((gapM >> BigInt(i)) & 1n) nextE[i] = i;
  const accept = (1n << BigInt(s - 1)) | (lastEnd >= 0 ? 1n << BigInt(lastEnd) : 0n);
  const fc = [], bc = [];
  for (let i = 0; i <= n; i++) { fc.push(new Float64Array(s)); bc.push(new Float64Array(s)); }
  return { n, S: s, nextF, nextE, fillSrc, gapM, endM, accept, fwd: new Array(n + 1), bwd: new Array(n + 1), fc, bc };
}

// Exact line solve via forward/backward reachability. Returns -1 on
// contradiction, else fills out[] with forced cells (F/E, 0 = free).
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

// Placement counting DP (forward). Fills L.fc; returns the placement count.
function countLine(L, cells) {
  const { n, S, fc } = L;
  work += (n * S) >> 3;
  fc[0].fill(0); fc[0][0] = 1;
  for (let i = 0; i < n; i++) {
    const cur = fc[i], nxt = fc[i + 1], c = cells[i];
    nxt.fill(0);
    for (let s = 0; s < S; s++) {
      const v = cur[s]; if (!v) continue;
      if (c !== E) { const t = L.nextF[s]; if (t >= 0) nxt[t] += v; }
      if (c !== F) { const t = L.nextE[s]; if (t >= 0) nxt[t] += v; }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) if ((L.accept >> BigInt(s)) & 1n) total += fc[n][s];
  return total;
}

// Per-cell P(filled) from forward/backward counts; needs countLine first.
function marginals(L, cells, total, out) {
  const { n, S, fc, bc } = L;
  work += (n * S) >> 3;
  for (let s = 0; s < S; s++) bc[n][s] = ((L.accept >> BigInt(s)) & 1n) ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i], cur = bc[i], nxt = bc[i + 1];
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (c !== E) { const t = L.nextF[s]; if (t >= 0) v += nxt[t]; }
      if (c !== F) { const t = L.nextE[s]; if (t >= 0) v += nxt[t]; }
      cur[s] = v;
    }
  }
  for (let i = 0; i < n; i++) {
    if (cells[i] === F) { out[i] = 1; continue; }
    if (cells[i] === E) { out[i] = 0; continue; }
    let num = 0;
    const cur = fc[i], nxt = bc[i + 1];
    for (let s = 0; s < S; s++) { const t = L.nextF[s]; if (t >= 0 && cur[s]) num += cur[s] * nxt[t]; }
    out[i] = total > 0 ? num / total : 0.5;
  }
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
  };
}

const lc = new Int8Array(256), lo = new Int8Array(256);
// Worklist propagation over dirty lines; false on contradiction.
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

// Best-first enumeration of a line's placements by total weight (log marginal
// agreement), pruned by backward-reachability masks (snapshotted by the caller,
// since recursive search overwrites the line's own masks). state.capped is set
// when enumeration stops early, so exhaustion is not mistaken for proof.
function* placements(L, cells, bwdMasks, logF, logE, cap, state) {
  const n = L.n;
  const W = [0], I = [0], S = [0], P = [-1], V = [0];
  const heap = [0];
  const push = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) { const par = (i - 1) >> 1; if (W[heap[par]] >= W[heap[i]]) break; const t = heap[par]; heap[par] = heap[i]; heap[i] = t; i = par; }
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        let l = 2 * i + 1, r = l + 1, m = i;
        if (l < heap.length && W[heap[l]] > W[heap[m]]) m = l;
        if (r < heap.length && W[heap[r]] > W[heap[m]]) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
      }
    }
    return top;
  };
  let yielded = 0;
  while (heap.length && yielded < cap) {
    const nd = pop(), i = I[nd], s = S[nd];
    if (i === n) {
      if (((L.accept >> BigInt(s)) & 1n) === 0n) continue;
      const pl = new Int8Array(n);
      for (let x = nd; P[x] >= 0; x = P[x]) pl[I[x] - 1] = V[x];
      yield pl; yielded++;
      continue;
    }
    const c = cells[i], bwdNext = bwdMasks[i + 1];
    if (c !== E) { const t = L.nextF[s]; if (t >= 0 && ((bwdNext >> BigInt(t)) & 1n)) { W.push(W[nd] + logF[i]); I.push(i + 1); S.push(t); P.push(nd); V.push(F); push(W.length - 1); } }
    if (c !== F) { const t = L.nextE[s]; if (t >= 0 && ((bwdNext >> BigInt(t)) & 1n)) { W.push(W[nd] + logE[i]); I.push(i + 1); S.push(t); P.push(nd); V.push(E); push(W.length - 1); } }
    if (W.length > 300000) { state.capped = true; return; }
  }
  if (heap.length) state.capped = true;
}

// Search: propagate, branch on the line with fewest placements, trying its
// placements in marginal-agreement order. Throws RESTART past the node limit.
function search(p, g, ctx) {
  if (++ctx.nodes > ctx.nodeLimit) throw RESTART;
  const rowD = new Uint8Array(p.h).fill(1), colD = new Uint8Array(p.w).fill(1);
  if (!propagate(p, g, rowD, colD)) return null;
  const unk = countUnknown(g);
  if (unk < ctx.best.unk) { ctx.best.unk = unk; ctx.best.grid = g.slice(); }
  if (unk === 0) return g;
  if (work >= ctx.budgetEnd) throw RESTART;
  let bestId = -1, bestIsRow = true, bestCount = Infinity;
  for (let r = 0; r < p.h; r++) {
    let u = 0;
    for (let c = 0; c < p.w; c++) { lc[c] = g[r * p.w + c]; if (lc[c] === U) u++; }
    if (!u) continue;
    const ct = countLine(p.rows[r], lc);
    if (ct < bestCount) { bestCount = ct; bestId = r; bestIsRow = true; }
  }
  for (let c = 0; c < p.w; c++) {
    let u = 0;
    for (let r = 0; r < p.h; r++) { lc[r] = g[r * p.w + c]; if (lc[r] === U) u++; }
    if (!u) continue;
    const ct = countLine(p.cols[c], lc);
    if (ct < bestCount) { bestCount = ct; bestId = c; bestIsRow = false; }
  }
  if (bestCount === 0) return null;
  const L = bestIsRow ? p.rows[bestId] : p.cols[bestId];
  const n = L.n, cells = new Int8Array(n);
  for (let i = 0; i < n; i++) cells[i] = bestIsRow ? g[bestId * p.w + i] : g[i * p.w + bestId];
  solveLine(L, cells, lo); // refresh backward masks for placement pruning
  const bwdMasks = L.bwd.slice();
  const logF = new Float64Array(n), logE = new Float64Array(n), marg = new Float64Array(256);
  for (let i = 0; i < n; i++) {
    const PL = bestIsRow ? p.cols[i] : p.rows[i];
    for (let j = 0; j < PL.n; j++) lc[j] = bestIsRow ? g[j * p.w + i] : g[bestId * p.w + j];
    const tot = countLine(PL, lc);
    marginals(PL, lc, tot, marg);
    let pr = marg[bestId];
    pr = Math.min(1 - 1e-9, Math.max(1e-9, pr));
    logF[i] = Math.log(pr) + ctx.noise * (ctx.rand() - 0.5);
    logE[i] = Math.log(1 - pr) + ctx.noise * (ctx.rand() - 0.5);
  }
  const pstate = { capped: false };
  for (const pl of placements(L, cells, bwdMasks, logF, logE, 500, pstate)) {
    const g2 = g.slice();
    for (let i = 0; i < n; i++) { if (bestIsRow) g2[bestId * p.w + i] = pl[i]; else g2[i * p.w + bestId] = pl[i]; }
    const res = search(p, g2, ctx);
    if (res) return res;
  }
  if (pstate.capped) ctx.capped = true;
  return null;
}

function solvePuzzle(p, budgetEnd, best) {
  let nodeLimit = 150, noise = 0;
  for (let restart = 0; restart < 60 && work < budgetEnd; restart++) {
    const ctx = {
      budgetEnd, nodeLimit, nodes: 0, noise, best, capped: false,
      rand: mulberry32((0x9e3779b9 ^ (p.w * 1315423911 + p.h * 2654435761) ^ Math.imul(restart + 1, 2246822519)) | 0),
    };
    try {
      const res = search(p, new Int8Array(p.w * p.h), ctx);
      if (res) return res;
      if (!ctx.capped) break; // tree exhausted with no cap hit: no solution exists
    } catch (e) {
      if (e !== RESTART) throw e;
    }
    nodeLimit = Math.floor(nodeLimit * 2.2) + 40;
    noise = Math.min(3, noise + 0.3);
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

const TOTAL_WORK = 400000000; // calibrated to stay well under the 60 s wall
const ids = readdirSync(IN).sort().filter((id) => existsSync(join(IN, id, 'puzzle.txt')));
const puzs = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
for (const { id, p } of puzs) writeOut(id, p, new Int8Array(p.w * p.h)); // well-formed fallback first
const order = [...puzs].sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
let areaLeft = order.reduce((a, x) => a + x.p.w * x.p.h, 0);
for (const { id, p } of order) {
  const area = p.w * p.h;
  const share = Math.max(3000000, Math.floor((TOTAL_WORK - work) * area / areaLeft));
  areaLeft -= area;
  const best = { unk: Infinity, grid: new Int8Array(area) };
  const solved = solvePuzzle(p, work + share, best);
  writeOut(id, p, solved && gridOk(p, solved) ? solved : best.grid);
  console.error(id, p.w + 'x' + p.h, solved ? 'solved' : 'fallback unk=' + best.unk, 'work=' + work);
}
