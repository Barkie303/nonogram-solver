// Nonogram solver for random dense puzzles, where line solving alone deduces
// almost nothing. Core: lazy clause generation — exact GAC line propagation
// (bitset automaton DP) interleaved with CDCL over cell variables. GAC
// deductions and conflicts are explained by greedy-irreducible line cores;
// branching commits whole line placements chosen by probe propagation, with
// placement-group LBD restarts, stall-triggered diversification, and target
// rephasing. Budgets count work units, never the wall clock, so two runs
// agree byte for byte.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2;
let work = 0;

function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

// Line automaton states: gap(0), in(0,1..c0), gap(1), in(1,1..c1), ..., gap(k).
// Filled moves s -> s+1 for s in fillSrc; empty keeps gap states and moves
// block ends s -> s+1. State sets are Uint32 word masks (W words per line).
function makeLine(clue, n) {
  const nextF = [], nextE = [];
  let s = 0, lastEnd = -1;
  const add = () => { nextF.push(-1); nextE.push(-1); return s++; };
  let prevGap = add();
  const gaps = [prevGap];
  for (let b = 0; b < clue.length; b++) {
    let prev = prevGap;
    for (let j = 0; j < clue[b]; j++) {
      const st = add(); nextF[prev] = st;
      if (j === clue[b] - 1) lastEnd = st;
      prev = st;
    }
    const g = add(); nextE[prev] = g; prevGap = g; gaps.push(g);
  }
  for (const g of gaps) nextE[g] = g;
  const W = (s + 31) >> 5;
  const fillSrc = new Uint32Array(W), gapM = new Uint32Array(W), endM = new Uint32Array(W), accept = new Uint32Array(W);
  const set = (m, i) => { m[i >> 5] |= 1 << (i & 31); };
  for (let i = 0; i < s; i++) if (nextF[i] >= 0) set(fillSrc, i);
  for (const g of gaps) set(gapM, g);
  for (let b = 0, st = 0; b < clue.length; b++) { st += clue[b]; set(endM, st); st++; }
  set(accept, s - 1); if (lastEnd >= 0) set(accept, lastEnd);
  const predF = new Int16Array(s).fill(-1), predE = new Int16Array(s).fill(-1);
  for (let i = 0; i < s; i++) {
    if (i > 0 && ((fillSrc[(i - 1) >> 5] >> ((i - 1) & 31)) & 1)) predF[i] = i - 1;
    if ((gapM[i >> 5] >> (i & 31)) & 1) predE[i] = i;
    else if (i > 0 && ((endM[(i - 1) >> 5] >> ((i - 1) & 31)) & 1)) predE[i] = i - 1;
  }
  return { n, S: s, W, nextF, nextE, fillSrc, gapM, endM, accept, predF, predE, marg: new Float64Array(n) };
}

// Shared DP scratch (single-threaded, no reentrancy).
const FWD = new Uint32Array(72 * 4), BWD = new Uint32Array(72 * 4);
const FC = new Float64Array(72 * 128), BC = new Float64Array(72 * 128);
const LC = new Int8Array(256), LO = new Int8Array(256);
const ACT = new Int16Array(72 * 160), ACTN = new Int32Array(72);

// Exact line solve: forward/backward reachability. Cells read from g at
// base + i*stride. Returns -1 on contradiction, else out[] gets forced cells.
function solveLine(L, g, base, stride, out) {
  const { n, W } = L;
  const fillSrc = L.fillSrc, gapM = L.gapM, endM = L.endM;
  work += n * W;
  FWD.fill(0, 0, (n + 1) * W); FWD[0] = 1;
  for (let i = 0; i < n; i++) {
    const o = i * W, o1 = o + W, c = g[base + i * stride];
    let carry = 0;
    for (let w = 0; w < W; w++) {
      const m = FWD[o + w];
      let nm = 0;
      if (c !== E) { const v = m & fillSrc[w]; nm |= (v << 1) | carry; carry = v >>> 31; }
      if (c !== F) nm |= (m & gapM[w]) | ((m & endM[w]) << 1) | (w > 0 ? (FWD[o + w - 1] & endM[w - 1]) >>> 31 : 0);
      FWD[o1 + w] = nm;
    }
  }
  let acc = 0;
  for (let w = 0; w < W; w++) acc |= FWD[n * W + w] & L.accept[w];
  if (!acc) return -1;
  for (let w = 0; w < W; w++) BWD[n * W + w] = L.accept[w];
  for (let i = n - 1; i >= 0; i--) {
    const o = i * W, o1 = o + W, c = g[base + i * stride];
    for (let w = 0; w < W; w++) {
      const m = BWD[o1 + w];
      const shr = (m >>> 1) | (w + 1 < W ? (BWD[o1 + w + 1] & 1) << 31 : 0);
      let nm = 0;
      if (c !== E) nm |= shr & fillSrc[w];
      if (c !== F) nm |= (m & gapM[w]) | (shr & endM[w]);
      BWD[o + w] = nm;
    }
  }
  for (let i = 0; i < n; i++) {
    if (g[base + i * stride] !== U) { out[i] = 0; continue; }
    const o = i * W, o1 = o + W;
    let canF = 0, canE = 0;
    for (let w = 0; w < W; w++) {
      const b1 = BWD[o1 + w];
      const shr = (b1 >>> 1) | (w + 1 < W ? (BWD[o1 + w + 1] & 1) << 31 : 0);
      canF |= FWD[o + w] & (shr & fillSrc[w]);
      canE |= FWD[o + w] & ((b1 & gapM[w]) | (shr & endM[w]));
    }
    out[i] = canF && !canE ? F : canE && !canF ? E : 0;
  }
  return 0;
}

// Placement count via forward counting DP (fills FC for marginals).
function countLine(L, g, base, stride) {
  const { n, S } = L;
  work += (n * S) >> 2;
  FC.fill(0, 0, (n + 1) * S); FC[0] = 1;
  ACT[0] = 0; ACTN[0] = 1;
  const nextF = L.nextF, nextE = L.nextE;
  for (let i = 0; i < n; i++) {
    const o = i * S, o1 = o + S, c = g[base + i * stride];
    const ao = i * 160, ao1 = ao + 160;
    let an = 0;
    for (let ai = 0; ai < ACTN[i]; ai++) {
      const s = ACT[ao + ai];
      const v = FC[o + s];
      if (c !== E) { const t = nextF[s]; if (t >= 0) { if (!FC[o1 + t]) ACT[ao1 + an++] = t; FC[o1 + t] += v; } }
      if (c !== F) { const t = nextE[s]; if (t >= 0) { if (!FC[o1 + t]) ACT[ao1 + an++] = t; FC[o1 + t] += v; } }
    }
    ACTN[i + 1] = an;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if ((L.accept[s >> 5] >> (s & 31)) & 1) total += FC[n * S + s];
  return total;
}

// Per-cell P(filled) into L.marg; needs countLine first (FC filled).
function marginals(L, g, base, stride, total) {
  const { n, S } = L;
  work += (n * S) >> 2;
  for (let s = 0; s < S; s++) BC[n * S + s] = (L.accept[s >> 5] >> (s & 31)) & 1;
  const nextF = L.nextF, nextE = L.nextE;
  for (let i = n - 1; i >= 0; i--) {
    const o = i * S, o1 = o + S, c = g[base + i * stride];
    const ao = i * 160;
    for (let ai = 0; ai < ACTN[i]; ai++) {
      const s = ACT[ao + ai];
      let v = 0;
      if (c !== E) { const t = nextF[s]; if (t >= 0) v += BC[o1 + t]; }
      if (c !== F) { const t = nextE[s]; if (t >= 0) v += BC[o1 + t]; }
      BC[o + s] = v;
    }
  }
  for (let i = 0; i < n; i++) {
    const c = g[base + i * stride];
    if (c === F) { L.marg[i] = 1; continue; }
    if (c === E) { L.marg[i] = 0; continue; }
    let num = 0;
    const o = i * S, o1 = o + S, ao = i * 160;
    for (let ai = 0; ai < ACTN[i]; ai++) { const s = ACT[ao + ai]; const t = nextF[s]; if (t >= 0) num += FC[o + s] * BC[o1 + t]; }
    L.marg[i] = total > 0 ? num / total : 0.5;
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
  return { w, h, rowClues, colClues, rows: rowClues.map((c) => makeLine(c, w)), cols: colClues.map((c) => makeLine(c, h)) };
}

// Solver state for one puzzle: grid + trail + versioned caches + weights.
function makeSolver(p) {
  const { w, h } = p;
  return {
    p, w, h,
    g: new Int8Array(w * h),
    trail: [],
    unk: w * h,
    rowUnk: new Int32Array(h).fill(w), colUnk: new Int32Array(w).fill(h),
    rowVer: new Int32Array(h), colVer: new Int32Array(w),
    rowCnt: new Float64Array(h), colCnt: new Float64Array(w),
    rowCntVer: new Int32Array(h).fill(-1), colCntVer: new Int32Array(w).fill(-1),
    rowMargVer: new Int32Array(h).fill(-1), colMargVer: new Int32Array(w).fill(-1),
    rowW: new Float64Array(h), colW: new Float64Array(w),
    q: [], inQ: new Uint8Array(h + w),
    best: { unk: Infinity, grid: new Int8Array(w * h) },
  };
}

function enqueue(S, id) { if (!S.inQ[id]) { S.inQ[id] = 1; S.q.push(id); } }

function setCell(S, idx, v, fromLine) {
  S.g[idx] = v;
  S.trail.push(idx);
  S.unk--;
  const r = (idx / S.w) | 0, c = idx % S.w;
  S.rowUnk[r]--; S.colUnk[c]--;
  S.rowVer[r]++; S.colVer[c]++;
  if (fromLine !== r) enqueue(S, r);
  if (fromLine !== S.h + c) enqueue(S, S.h + c);
}

function undoTo(S, mark) {
  while (S.trail.length > mark) {
    const idx = S.trail.pop();
    S.g[idx] = U;
    S.unk++;
    const r = (idx / S.w) | 0, c = idx % S.w;
    S.rowUnk[r]++; S.colUnk[c]++;
    S.rowVer[r]++; S.colVer[c]++;
  }
}

// Drain the dirty-line queue with exact line solves. False on contradiction
// (the offending line's conflict weight rises).
function propagate(S) {
  const { p, w, h } = S;
  for (let qi = 0; qi < S.q.length; qi++) {
    const id = S.q[qi];
    S.inQ[id] = 0;
    const isRow = id < h;
    const L = isRow ? p.rows[id] : p.cols[id - h];
    const base = isRow ? id * w : id - h, stride = isRow ? 1 : w;
    if (solveLine(L, S.g, base, stride, LO) < 0) {
      if (isRow) S.rowW[id]++; else S.colW[id - h]++;
      S.q.length = 0; S.inQ.fill(0);
      return false;
    }
    for (let i = 0; i < L.n; i++) if (LO[i]) setCell(S, base + i * stride, LO[i], id);
  }
  S.q.length = 0;
  return true;
}

function getCount(S, isRow, id) {
  if (isRow) {
    if (S.rowCntVer[id] !== S.rowVer[id]) { S.rowCnt[id] = countLine(S.p.rows[id], S.g, id * S.w, 1); S.rowCntVer[id] = S.rowVer[id]; }
    return S.rowCnt[id];
  }
  if (S.colCntVer[id] !== S.colVer[id]) { S.colCnt[id] = countLine(S.p.cols[id], S.g, id, S.w); S.colCntVer[id] = S.colVer[id]; }
  return S.colCnt[id];
}

function getMarginals(S, isRow, id) {
  if (isRow) {
    if (S.rowMargVer[id] !== S.rowVer[id]) { const t = getCount(S, true, id); marginals(S.p.rows[id], S.g, id * S.w, 1, t); S.rowMargVer[id] = S.rowVer[id]; }
    return S.p.rows[id].marg;
  }
  if (S.colMargVer[id] !== S.colVer[id]) { const t = getCount(S, false, id); marginals(S.p.cols[id], S.g, id, S.w, t); S.colMargVer[id] = S.colVer[id]; }
  return S.p.cols[id].marg;
}

// Most constrained line by placements / (1 + conflict weight).
function pickLine(S) {
  let bestScore = Infinity, bestIsRow = true, bestId = -1, bestCount = 0;
  for (let r = 0; r < S.h; r++) {
    if (!S.rowUnk[r]) continue;
    const ct = getCount(S, true, r);
    const sc = ct / (1 + S.rowW[r]);
    if (sc < bestScore) { bestScore = sc; bestId = r; bestIsRow = true; bestCount = ct; }
  }
  for (let c = 0; c < S.w; c++) {
    if (!S.colUnk[c]) continue;
    const ct = getCount(S, false, c);
    const sc = ct / (1 + S.colW[c]);
    if (sc < bestScore) { bestScore = sc; bestId = c; bestIsRow = false; bestCount = ct; }
  }
  return { isRow: bestIsRow, id: bestId, count: bestCount };
}

// Probing (singleton consistency): fix candidate cells both ways under
// propagation; a contradicting branch fixes the cell, cells agreeing in both
// branches are fixed too. False if the grid itself is contradictory.
const branchVal = new Int8Array(10000), branchStamp = new Int32Array(10000);
let stampCtr = 0;
function probe(S, budgetEnd) {
  for (let round = 0; round < 4 && work < budgetEnd; round++) {
    const scored = [];
    for (let r = 0; r < S.h; r++) if (S.rowUnk[r]) scored.push([getCount(S, true, r) / (1 + S.rowW[r]), true, r]);
    for (let c = 0; c < S.w; c++) if (S.colUnk[c]) scored.push([getCount(S, false, c) / (1 + S.colW[c]), false, c]);
    scored.sort((a, b) => a[0] - b[0] || (a[1] === b[1] ? a[2] - b[2] : a[1] ? -1 : 1));
    const seen = new Set(), cand = [];
    for (const [, isRow, id] of scored.slice(0, 10)) {
      const n = isRow ? S.w : S.h, base = isRow ? id * S.w : id, stride = isRow ? 1 : S.w;
      for (let i = 0; i < n; i++) {
        const idx = base + i * stride;
        if (S.g[idx] === U && !seen.has(idx)) { seen.add(idx); cand.push(idx); }
      }
    }
    cand.sort((a, b) => (S.rowUnk[(a / S.w) | 0] + S.colUnk[a % S.w]) - (S.rowUnk[(b / S.w) | 0] + S.colUnk[b % S.w]) || a - b);
    let progress = false, probes = 0;
    for (const idx of cand) {
      if (work >= budgetEnd || probes >= 160) break;
      if (S.g[idx] !== U) continue;
      probes++;
      const mark = S.trail.length;
      setCell(S, idx, F, -1);
      if (!propagate(S)) {
        undoTo(S, mark); setCell(S, idx, E, -1);
        if (!propagate(S)) return false;
        progress = true; continue;
      }
      stampCtr++;
      for (let i = mark; i < S.trail.length; i++) { branchVal[S.trail[i]] = S.g[S.trail[i]]; branchStamp[S.trail[i]] = stampCtr; }
      undoTo(S, mark);
      setCell(S, idx, E, -1);
      if (!propagate(S)) {
        undoTo(S, mark); setCell(S, idx, F, -1);
        if (!propagate(S)) return false;
        progress = true; continue;
      }
      const merges = [];
      for (let i = mark; i < S.trail.length; i++) {
        const j = S.trail[i];
        if (branchStamp[j] === stampCtr && branchVal[j] === S.g[j]) merges.push(j);
      }
      undoTo(S, mark);
      if (merges.length) {
        for (const j of merges) if (S.g[j] === U) setCell(S, j, branchVal[j], -1);
        if (!propagate(S)) return false;
        progress = true;
      }
    }
    if (!progress) break;
  }
  return true;
}

function heapLess(S, a, b) {
  return S.activity[a] > S.activity[b] || (S.activity[a] === S.activity[b] && a < b);
}
function heapSwap(S, i, j) {
  const a = S.heap[i], b = S.heap[j];
  S.heap[i] = b; S.heap[j] = a;
  S.heapPos[a] = j; S.heapPos[b] = i;
}
function heapUp(S, i) {
  while (i > 0) {
    const par = (i - 1) >> 1;
    if (!heapLess(S, S.heap[i], S.heap[par])) break;
    heapSwap(S, i, par); i = par;
  }
}
function heapInsert(S, v) {
  if (S.heapPos[v] >= 0) return;
  S.heapPos[v] = S.heap.length;
  S.heap.push(v);
  heapUp(S, S.heap.length - 1);
}
function heapPopMax(S) {
  const top = S.heap[0], last = S.heap.pop();
  S.heapPos[top] = -1;
  if (S.heap.length) {
    S.heap[0] = last; S.heapPos[last] = 0;
    let i = 0;
    for (;;) {
      let l = 2 * i + 1, r = l + 1, m = i;
      if (l < S.heap.length && heapLess(S, S.heap[l], S.heap[m])) m = l;
      if (r < S.heap.length && heapLess(S, S.heap[r], S.heap[m])) m = r;
      if (m === i) break;
      heapSwap(S, i, m); i = m;
    }
  }
  return top;
}
// ---- LCG solver: GAC line propagation + clause learning over cell vars ----
// Decisions and learnt clauses mention cell vars only (var = cellIdx + 1,
// lit = var<<1 | sign, sign 0 = filled, 1 = empty). Propagation interleaves
// watched-literal BCP over learnt clauses with exact line-DP GAC. GAC
// deductions carry reasons refined to irreducible cores by DP reachability.
// Branching uses placement lookahead on the most-constrained line.
// Deterministic: budgets count conflicts and line solves.
const LCELL = new Int8Array(72);
const LC_OUT = new Int8Array(72);

function makeLCG(p) {
  const nv = p.w * p.h;
  const watches = [], binWatches = [];
  for (let i = 0; i < 2 * (nv + 1); i++) { watches.push([]); binWatches.push([]); }
  return {
    p, nv,
    val: new Int8Array(nv + 1), level: new Int32Array(nv + 1),
    reason: new Int32Array(nv + 1).fill(-1),
    trailPos: new Int32Array(nv + 1),
    reasonLits: new Array(nv + 1).fill(null),
    phase: new Int8Array(nv + 1), targetPhase: new Int8Array(nv + 1),
    activity: new Float64Array(nv + 1), seen: new Uint8Array(nv + 1),
    lvlStamp: new Int32Array(nv + 1), lvlGen: 0,
    trail: [], trailLim: [], qhead: 0,
    grid: new Int8Array(nv),
    dirty: [], inDirty: new Uint8Array(p.h + p.w),
    pool: new Int32Array(1 << 18), poolLen: 0,
    cStart: [], cLen: [], cLbd: [], cLearnt: [], cDeleted: [],
    watches, binWatches,
    conflicts: 0, propagations: 0, lineSolves: 0, varInc: 1, cacheHit: 0, cacheMiss: 0, coreHit: 0, coreMiss: 0,
    heap: [], heapPos: new Int32Array(nv + 1).fill(-1),
    ok: true, bestCells: 0, bestGrid: new Int8Array(nv),
    streak: null, lineCache: new Array(p.h + p.w).fill(null),
    lineMF: Array.from({ length: p.h + p.w }, () => new Uint32Array(3)),
    lineME: Array.from({ length: p.h + p.w }, () => new Uint32Array(3)),
    solveCache: Array.from({ length: p.h + p.w }, () => []),
    lineState: new Array(p.h + p.w).fill(null),
    rng: mulberry32(1234567), restarts: 0, randMode: 0, gacCap: 0, probeVars: [], lastProbeTrail: 0, coreCache: {}, levelGroup: [], groupCounter: 0, curGroup: -1,
  };
}

function lcgMarkDirty(S, idx) {
  const p = S.p, r = (idx / p.w) | 0, c = idx % p.w;
  const gv = S.grid[idx];
  const mf = S.lineMF, me = S.lineME;
  if (gv === F) { mf[r][c >> 5] |= 1 << (c & 31); me[r][c >> 5] &= ~(1 << (c & 31)); mf[p.h + c][r >> 5] |= 1 << (r & 31); me[p.h + c][r >> 5] &= ~(1 << (r & 31)); }
  else if (gv === E) { me[r][c >> 5] |= 1 << (c & 31); mf[r][c >> 5] &= ~(1 << (c & 31)); me[p.h + c][r >> 5] |= 1 << (r & 31); mf[p.h + c][r >> 5] &= ~(1 << (r & 31)); }
  else { mf[r][c >> 5] &= ~(1 << (c & 31)); me[r][c >> 5] &= ~(1 << (c & 31)); mf[p.h + c][r >> 5] &= ~(1 << (r & 31)); me[p.h + c][r >> 5] &= ~(1 << (r & 31)); }
  if (!S.inDirty[r]) { S.inDirty[r] = 1; S.dirty.push(r); }
  if (!S.inDirty[p.h + c]) { S.inDirty[p.h + c] = 1; S.dirty.push(p.h + c); }
}

function lcgEnqueue(S, lit, reason) {
  const v = lit >> 1, val = (lit & 1) ? -1 : 1;
  if (S.val[v] !== 0) return S.val[v] === val;
  S.val[v] = val;
  S.level[v] = S.trailLim.length;
  S.reason[v] = reason;
  S.reasonLits[v] = null;
  S.trailPos[v] = S.trail.length;
  S.trail.push(lit);
  S.grid[v - 1] = val === 1 ? F : E;
  lcgMarkDirty(S, v - 1);
  return true;
}

function lcgAddClause(S, lits, lbd) {
  const ci = S.cStart.length;
  if (S.poolLen + lits.length > S.pool.length) {
    const np = new Int32Array(Math.max(S.pool.length * 2, S.poolLen + lits.length));
    np.set(S.pool);
    S.pool = np;
  }
  S.cStart.push(S.poolLen);
  S.cLen.push(lits.length);
  S.cLbd.push(lbd || 0);
  S.cLearnt.push(1);
  S.cDeleted.push(0);
  for (let i = 0; i < lits.length; i++) S.pool[S.poolLen++] = lits[i];
  if (lits.length === 1) {
    if (!lcgEnqueue(S, lits[0], ci)) S.ok = false;
  } else if (lits.length === 2) {
    S.binWatches[lits[0]].push(lits[1], ci);
    S.binWatches[lits[1]].push(lits[0], ci);
  } else {
    S.watches[lits[0]].push(ci, lits[1]);
    S.watches[lits[1]].push(ci, lits[0]);
  }
  return ci;
}

function lcgBCP(S) {
  const val = S.val, pool = S.pool;
  while (S.qhead < S.trail.length) {
    const lit = S.trail[S.qhead++];
    S.propagations++;
    const falseLit = lit ^ 1;
    const bw = S.binWatches[falseLit];
    for (let i = 0; i < bw.length; i += 2) {
      const other = bw[i], ci = bw[i + 1];
      if (S.cDeleted[ci]) continue;
      const vv = val[other >> 1];
      if (vv === 0) { if (!lcgEnqueue(S, other, ci)) return ci; }
      else if ((vv === 1) !== ((other & 1) === 0)) return ci;
    }
    const ws = S.watches[falseLit];
    let i = 0, j = 0;
    while (i < ws.length) {
      const ci = ws[i], blocker = ws[i + 1];
      i += 2;
      const bv = val[blocker >> 1];
      if (bv !== 0 && (bv === 1) === ((blocker & 1) === 0)) { ws[j++] = ci; ws[j++] = blocker; continue; }
      if (S.cDeleted[ci]) continue;
      const st = S.cStart[ci], len = S.cLen[ci];
      if (pool[st] === falseLit) { pool[st] = pool[st + 1]; pool[st + 1] = falseLit; }
      const l0 = pool[st];
      const v0 = val[l0 >> 1];
      if (v0 !== 0 && (v0 === 1) === ((l0 & 1) === 0)) { ws[j++] = ci; ws[j++] = l0; continue; }
      let found = false;
      for (let k = 2; k < len; k++) {
        const lk = pool[st + k];
        const vk = val[lk >> 1];
        if (vk === 0 || (vk === 1) === ((lk & 1) === 0)) {
          pool[st + 1] = lk; pool[st + k] = falseLit;
          S.watches[lk].push(ci, l0);
          found = true; break;
        }
      }
      if (found) continue;
      ws[j++] = ci; ws[j++] = l0;
      if (v0 !== 0) {
        while (i < ws.length) ws[j++] = ws[i++];
        ws.length = j;
        return ci;
      }
      if (!lcgEnqueue(S, l0, ci)) {
        while (i < ws.length) ws[j++] = ws[i++];
        ws.length = j;
        return ci;
      }
    }
    ws.length = j;
  }
  return -1;
}


// One forward DP step: FWD[o+W..] from FWD[o..] under cell c. Returns changed.
function fwdStep(FWD, o, W, c, fs, gm, em) {
  const o1 = o + W;
  if (W === 4) {
    const m0 = FWD[o], m1 = FWD[o + 1], m2 = FWD[o + 2], m3 = FWD[o + 3];
    let n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    if (c !== E) { const v0 = m0 & fs[0]; n0 |= v0 << 1; const v1 = m1 & fs[1]; n1 |= (v1 << 1) | (v0 >>> 31); const v2 = m2 & fs[2]; n2 |= (v2 << 1) | (v1 >>> 31); const v3 = m3 & fs[3]; n3 |= (v3 << 1) | (v2 >>> 31); }
    if (c !== F) { const e0 = m0 & em[0]; n0 |= (m0 & gm[0]) | (e0 << 1); const e1 = m1 & em[1]; n1 |= (m1 & gm[1]) | (e1 << 1) | (e0 >>> 31); const e2 = m2 & em[2]; n2 |= (m2 & gm[2]) | (e2 << 1) | (e1 >>> 31); const e3 = m3 & em[3]; n3 |= (m3 & gm[3]) | (e3 << 1) | (e2 >>> 31); }
    const ch = n0 !== FWD[o1] || n1 !== FWD[o1 + 1] || n2 !== FWD[o1 + 2] || n3 !== FWD[o1 + 3];
    FWD[o1] = n0; FWD[o1 + 1] = n1; FWD[o1 + 2] = n2; FWD[o1 + 3] = n3;
    return ch;
  }
  if (W === 3) {
    const m0 = FWD[o], m1 = FWD[o + 1], m2 = FWD[o + 2];
    let n0 = 0, n1 = 0, n2 = 0;
    if (c !== E) { const v0 = m0 & fs[0]; n0 |= v0 << 1; const v1 = m1 & fs[1]; n1 |= (v1 << 1) | (v0 >>> 31); const v2 = m2 & fs[2]; n2 |= (v2 << 1) | (v1 >>> 31); }
    if (c !== F) { const e0 = m0 & em[0]; n0 |= (m0 & gm[0]) | (e0 << 1); const e1 = m1 & em[1]; n1 |= (m1 & gm[1]) | (e1 << 1) | (e0 >>> 31); const e2 = m2 & em[2]; n2 |= (m2 & gm[2]) | (e2 << 1) | (e1 >>> 31); }
    const ch = n0 !== FWD[o1] || n1 !== FWD[o1 + 1] || n2 !== FWD[o1 + 2];
    FWD[o1] = n0; FWD[o1 + 1] = n1; FWD[o1 + 2] = n2;
    return ch;
  }
  if (W === 2) {
    const m0 = FWD[o], m1 = FWD[o + 1];
    let n0 = 0, n1 = 0;
    if (c !== E) { const v0 = m0 & fs[0]; n0 |= v0 << 1; const v1 = m1 & fs[1]; n1 |= (v1 << 1) | (v0 >>> 31); }
    if (c !== F) { const e0 = m0 & em[0]; n0 |= (m0 & gm[0]) | (e0 << 1); const e1 = m1 & em[1]; n1 |= (m1 & gm[1]) | (e1 << 1) | (e0 >>> 31); }
    const ch = n0 !== FWD[o1] || n1 !== FWD[o1 + 1];
    FWD[o1] = n0; FWD[o1 + 1] = n1;
    return ch;
  }
  if (W === 1) {
    const m0 = FWD[o];
    let n0 = 0;
    if (c !== E) n0 |= (m0 & fs[0]) << 1;
    if (c !== F) n0 |= (m0 & gm[0]) | ((m0 & em[0]) << 1);
    const ch = n0 !== FWD[o1];
    FWD[o1] = n0;
    return ch;
  }
  let carry = 0, carryE = 0, changed = false;
  for (let w = 0; w < W; w++) {
    const m = FWD[o + w];
    let nm = 0;
    if (c !== E) { const v = m & fs[w]; nm |= (v << 1) | carry; carry = v >>> 31; }
    if (c !== F) { const ev = m & em[w]; nm |= (m & gm[w]) | (ev << 1) | carryE; carryE = ev >>> 31; }
    if (nm !== FWD[o1 + w]) { FWD[o1 + w] = nm; changed = true; }
  }
  return changed;
}

// One backward DP step: BWD[o..] from BWD[o+W..] under cell c. Returns changed.
function bwdStep(BWD, o, W, c, fs, gm, em) {
  const o1 = o + W;
  if (W === 4) {
    const b0 = BWD[o1], b1 = BWD[o1 + 1], b2 = BWD[o1 + 2], b3 = BWD[o1 + 3];
    const s0 = (b0 >>> 1) | ((b1 & 1) << 31), s1 = (b1 >>> 1) | ((b2 & 1) << 31), s2 = (b2 >>> 1) | ((b3 & 1) << 31), s3 = b3 >>> 1;
    let n0 = 0, n1 = 0, n2 = 0, n3 = 0;
    if (c !== E) { n0 |= s0 & fs[0]; n1 |= s1 & fs[1]; n2 |= s2 & fs[2]; n3 |= s3 & fs[3]; }
    if (c !== F) { n0 |= (b0 & gm[0]) | (s0 & em[0]); n1 |= (b1 & gm[1]) | (s1 & em[1]); n2 |= (b2 & gm[2]) | (s2 & em[2]); n3 |= (b3 & gm[3]) | (s3 & em[3]); }
    const ch = n0 !== BWD[o] || n1 !== BWD[o + 1] || n2 !== BWD[o + 2] || n3 !== BWD[o + 3];
    BWD[o] = n0; BWD[o + 1] = n1; BWD[o + 2] = n2; BWD[o + 3] = n3;
    return ch;
  }
  if (W === 3) {
    const b0 = BWD[o1], b1 = BWD[o1 + 1], b2 = BWD[o1 + 2];
    const s0 = (b0 >>> 1) | ((b1 & 1) << 31), s1 = (b1 >>> 1) | ((b2 & 1) << 31), s2 = b2 >>> 1;
    let n0 = 0, n1 = 0, n2 = 0;
    if (c !== E) { n0 |= s0 & fs[0]; n1 |= s1 & fs[1]; n2 |= s2 & fs[2]; }
    if (c !== F) { n0 |= (b0 & gm[0]) | (s0 & em[0]); n1 |= (b1 & gm[1]) | (s1 & em[1]); n2 |= (b2 & gm[2]) | (s2 & em[2]); }
    const ch = n0 !== BWD[o] || n1 !== BWD[o + 1] || n2 !== BWD[o + 2];
    BWD[o] = n0; BWD[o + 1] = n1; BWD[o + 2] = n2;
    return ch;
  }
  if (W === 2) {
    const b0 = BWD[o1], b1 = BWD[o1 + 1];
    const s0 = (b0 >>> 1) | ((b1 & 1) << 31), s1 = b1 >>> 1;
    let n0 = 0, n1 = 0;
    if (c !== E) { n0 |= s0 & fs[0]; n1 |= s1 & fs[1]; }
    if (c !== F) { n0 |= (b0 & gm[0]) | (s0 & em[0]); n1 |= (b1 & gm[1]) | (s1 & em[1]); }
    const ch = n0 !== BWD[o] || n1 !== BWD[o + 1];
    BWD[o] = n0; BWD[o + 1] = n1;
    return ch;
  }
  if (W === 1) {
    const b0 = BWD[o1];
    const s0 = b0 >>> 1;
    let n0 = 0;
    if (c !== E) n0 |= s0 & fs[0];
    if (c !== F) n0 |= (b0 & gm[0]) | (s0 & em[0]);
    const ch = n0 !== BWD[o];
    BWD[o] = n0;
    return ch;
  }
  let changed = false;
  for (let w = 0; w < W; w++) {
    const m = BWD[o1 + w];
    const shr = (m >>> 1) | (w + 1 < W ? (BWD[o1 + w + 1] & 1) << 31 : 0);
    let nm = 0;
    if (c !== E) nm |= shr & fs[w];
    if (c !== F) nm |= (m & gm[w]) | (shr & em[w]);
    if (nm !== BWD[o + w]) { BWD[o + w] = nm; changed = true; }
  }
  return changed;
}

// Forced value at position i given FWD[i*W], BWD[(i+1)*W]: F, E, or 0.
function forcedAt(FWD, BWD, o, W, fs, gm, em) {
  const o1 = o + W;
  if (W === 4) {
    const f0 = FWD[o], f1 = FWD[o + 1], f2 = FWD[o + 2], f3 = FWD[o + 3];
    const b0 = BWD[o1], b1 = BWD[o1 + 1], b2 = BWD[o1 + 2], b3 = BWD[o1 + 3];
    const s0 = (b0 >>> 1) | ((b1 & 1) << 31), s1 = (b1 >>> 1) | ((b2 & 1) << 31), s2 = (b2 >>> 1) | ((b3 & 1) << 31), s3 = b3 >>> 1;
    const canF = (f0 & (s0 & fs[0])) | (f1 & (s1 & fs[1])) | (f2 & (s2 & fs[2])) | (f3 & (s3 & fs[3]));
    const canE = (f0 & ((b0 & gm[0]) | (s0 & em[0]))) | (f1 & ((b1 & gm[1]) | (s1 & em[1]))) | (f2 & ((b2 & gm[2]) | (s2 & em[2]))) | (f3 & ((b3 & gm[3]) | (s3 & em[3])));
    return canF && !canE ? F : canE && !canF ? E : 0;
  }
  if (W === 3) {
    const f0 = FWD[o], f1 = FWD[o + 1], f2 = FWD[o + 2];
    const b0 = BWD[o1], b1 = BWD[o1 + 1], b2 = BWD[o1 + 2];
    const s0 = (b0 >>> 1) | ((b1 & 1) << 31), s1 = (b1 >>> 1) | ((b2 & 1) << 31), s2 = b2 >>> 1;
    const canF = (f0 & (s0 & fs[0])) | (f1 & (s1 & fs[1])) | (f2 & (s2 & fs[2]));
    const canE = (f0 & ((b0 & gm[0]) | (s0 & em[0]))) | (f1 & ((b1 & gm[1]) | (s1 & em[1]))) | (f2 & ((b2 & gm[2]) | (s2 & em[2])));
    return canF && !canE ? F : canE && !canF ? E : 0;
  }
  if (W === 2) {
    const f0 = FWD[o], f1 = FWD[o + 1];
    const b0 = BWD[o1], b1 = BWD[o1 + 1];
    const s0 = (b0 >>> 1) | ((b1 & 1) << 31), s1 = b1 >>> 1;
    const canF = (f0 & (s0 & fs[0])) | (f1 & (s1 & fs[1]));
    const canE = (f0 & ((b0 & gm[0]) | (s0 & em[0]))) | (f1 & ((b1 & gm[1]) | (s1 & em[1])));
    return canF && !canE ? F : canE && !canF ? E : 0;
  }
  if (W === 1) {
    const f0 = FWD[o], b0 = BWD[o1];
    const s0 = b0 >>> 1;
    const canF = f0 & (s0 & fs[0]);
    const canE = f0 & ((b0 & gm[0]) | (s0 & em[0]));
    return canF && !canE ? F : canE && !canF ? E : 0;
  }
  let canF = 0, canE = 0;
  for (let w = 0; w < W; w++) {
    const b1 = BWD[o1 + w];
    const shr = (b1 >>> 1) | (w + 1 < W ? (BWD[o1 + w + 1] & 1) << 31 : 0);
    canF |= FWD[o + w] & (shr & fs[w]);
    canE |= FWD[o + w] & ((b1 & gm[w]) | (shr & em[w]));
  }
  return canF && !canE ? F : canE && !canF ? E : 0;
}

// Incremental exact line solve: per-line FWD/BWD reachability maintained
// across calls; only the changed cell range is recomputed (with early exit
// once reachability stabilizes). Returns the line state (out[] = forced
// cells, contra flag).
function solveLineIncr(S, id, L, base, stride) {
  const { n, W } = L;
  const g = S.grid;
  let st = S.lineState[id];
  if (!st) {
    st = { fwd: new Uint32Array((n + 1) * W), bwd: new Uint32Array((n + 1) * W), out: new Int8Array(n), contra: false, mf: new Uint32Array(3), me: new Uint32Array(3), valid: false, bwdValid: false };
    S.lineState[id] = st;
  }
  const mf = S.lineMF[id], me = S.lineME[id];
  let first = -1, last = -1;
  for (let wi = 0; wi < 3; wi++) {
    const d = (mf[wi] ^ st.mf[wi]) | (me[wi] ^ st.me[wi]);
    if (d) {
      const lo = wi * 32 + (31 - Math.clz32(d & -d));
      const hi = wi * 32 + (31 - Math.clz32(d));
      if (first < 0 || lo < first) first = lo;
      if (hi > last) last = hi;
    }
  }
  if (st.valid && first < 0) { S.cacheHit++; return st; }
  S.cacheMiss++;
  const FWD = st.fwd, BWD = st.bwd;
  const wasValid = st.valid;
  if (!wasValid) { FWD.fill(0); FWD[0] = 1; for (let w = 0; w < W; w++) BWD[n * W + w] = L.accept[w]; first = 0; last = n - 1; }
  const fillSrc = L.fillSrc, gapM = L.gapM, endM = L.endM;
  let fwdEnd = first, reachedEnd = false;
  for (let i = first; i < n; i++) {
    const changed = fwdStep(FWD, i * W, W, g[base + i * stride], fillSrc, gapM, endM);
    work += W;
    if (changed) fwdEnd = i + 1;
    else if (wasValid && i >= last) break;
    if (i === n - 1) reachedEnd = true;
  }
  if (reachedEnd) {
    let acc = 0;
    for (let w = 0; w < W; w++) acc |= FWD[n * W + w] & L.accept[w];
    st.contra = acc === 0;
  }
  st.mf.set(mf); st.me.set(me); st.valid = true;
  if (st.contra) { st.bwdValid = false; st.outStale = true; return st; }
  let bwdStart = 0;
  const bwdFrom = st.bwdValid ? last : n - 1;
  for (let i = bwdFrom; i >= 0; i--) {
    const changed = bwdStep(BWD, i * W, W, g[base + i * stride], fillSrc, gapM, endM);
    work += W;
    if (changed) bwdStart = i;
    else if (st.bwdValid && i <= first) break;
  }
  st.bwdValid = true;
  const fullRescan = !wasValid || st.outStale;
  st.outStale = false;
  const lo = fullRescan ? 0 : Math.max(0, Math.min(first, bwdStart - 1));
  const hi = fullRescan ? n - 1 : Math.min(n - 1, Math.max(last, fwdEnd));
  for (let i = lo; i <= hi; i++) {
    if (g[base + i * stride] !== U) { st.out[i] = 0; continue; }
    st.out[i] = forcedAt(FWD, BWD, i * W, W, fillSrc, gapM, endM);
    work += W;
  }
  return st;
}

// GAC step: solve dirty lines until fixpoint (incremental per-line state).
// Returns conflict line id or -1.
function lcgGAC(S) {
  const p = S.p;
  while (S.dirty.length) {
    if (S.gacCap && S.lineSolves >= S.gacCap) return -2;
    const id = S.dirty.pop();
    S.inDirty[id] = 0;
    const isRow = id < p.h;
    const L = isRow ? p.rows[id] : p.cols[id - p.h];
    const base = isRow ? id * p.w : id - p.h;
    const stride = isRow ? 1 : p.w;
    S.lineSolves++;
    const st = solveLineIncr(S, id, L, base, stride);
    if (st.contra) return id;
    const out = st.out;
    for (let i = 0; i < L.n; i++) {
      if (out[i] !== 0) {
        const idx = base + i * stride;
        if (S.grid[idx] === U) lcgEnqueue(S, ((idx + 1) << 1) | (out[i] === F ? 0 : 1), -(id + 2));
      }
    }
  }
  return -1;
}

// Interleaved propagation. Returns null, or {ci} clause conflict, or {line}.
function lcgPropagate(S) {
  for (;;) {
    const ci = S.probeMode ? -1 : lcgBCP(S);
    if (ci >= 0) return { ci };
    const gl = lcgGAC(S);
    if (gl >= 0) return { line: gl };
    if (gl === -2) return { capped: true };
    if (!S.dirty.length && (S.probeMode || S.qhead >= S.trail.length)) return null;
  }
}

// Forward/backward reachability bitsets for line L under cell states lc[].
function reachSets(L, lc) {
  const { n, W } = L;
  FWD.fill(0, 0, (n + 1) * W); FWD[0] = 1;
  for (let i = 0; i < n; i++) {
    const o = i * W, o1 = o + W, c = lc[i];
    let carry = 0;
    for (let w = 0; w < W; w++) {
      const m = FWD[o + w];
      let nm = 0;
      if (c !== E) { const v = m & L.fillSrc[w]; nm |= (v << 1) | carry; carry = v >>> 31; }
      if (c !== F) nm |= (m & L.gapM[w]) | ((m & L.endM[w]) << 1) | (w > 0 ? (FWD[o + w - 1] & L.endM[w - 1]) >>> 31 : 0);
      FWD[o1 + w] = nm;
    }
  }
  for (let w = 0; w < W; w++) BWD[n * W + w] = L.accept[w];
  for (let i = n - 1; i >= 0; i--) {
    const o = i * W, o1 = o + W, c = lc[i];
    for (let w = 0; w < W; w++) {
      const m = BWD[o1 + w];
      const shr = (m >>> 1) | (w + 1 < W ? (BWD[o1 + w + 1] & 1) << 31 : 0);
      let nm = 0;
      if (c !== E) nm |= shr & L.fillSrc[w];
      if (c !== F) nm |= (m & L.gapM[w]) | (shr & L.endM[w]);
      BWD[o + w] = nm;
    }
  }
}

// Can a path pass position i (unrestricted there) given FWD[i] and BWD[i+1]?
function pathThrough(L, i) {
  const W = L.W, o = i * W, o1 = o + W;
  let carry = 0;
  for (let w = 0; w < W; w++) {
    const m = FWD[o + w];
    const v = m & L.fillSrc[w];
    const nm = ((v << 1) | carry) | (m & L.gapM[w]) | ((m & L.endM[w]) << 1) | (w > 0 ? (FWD[o + w - 1] & L.endM[w - 1]) >>> 31 : 0);
    carry = v >>> 31;
    if (nm & BWD[o1 + w]) return true;
  }
  return false;
}

// Does the property encoded in LCELL hold (no accept-reaching path)?
function propertyHolds(L) {
  reachSets(L, LCELL);
  let acc = 0;
  for (let w = 0; w < L.W; w++) acc |= FWD[L.n * L.W + w] & L.accept[w];
  return acc === 0;
}

// Greedy-irreducible subset of candidate positions: drop c while the
// property encoded in LCELL survives without it.
function greedyCore(L, cand) {
  const core = cand.slice();
  reachSets(L, LCELL);
  for (;;) {
    let dropped = -1;
    for (let k = 0; k < core.length; k++) {
      if (!pathThrough(L, core[k])) { dropped = core[k]; core.splice(k, 1); break; }
    }
    if (dropped < 0) return core;
    LCELL[dropped] = U;
    reachSetsFrom(L, LCELL, dropped);
  }
}

// Recompute FWD after position pos and BWD before it (FWD[pos], BWD[pos+1] stay valid).
function reachSetsFrom(L, lc, pos) {
  const { n, W } = L;
  const fs = L.fillSrc, gm = L.gapM, em = L.endM;
  for (let i = pos; i < n; i++) {
    const changed = fwdStep(FWD, i * W, W, lc[i], fs, gm, em);
    if (!changed && i > pos) break;
  }
  for (let i = pos; i >= 0; i--) {
    const changed = bwdStep(BWD, i * W, W, lc[i], fs, gm, em);
    if (!changed && i < pos) break;
  }
}


// Materialize the GAC reason for var v: [lit(v), ...negations of an
// irreducible set of assigned line cells that force v].
function genReason(S, v) {
  if (S.reasonLits[v]) return S.reasonLits[v];
  const p = S.p;
  const id = -S.reason[v] - 2;
  const isRow = id < p.h;
  const L = isRow ? p.rows[id] : p.cols[id - p.h];
  const base = isRow ? id * p.w : id - p.h;
  const stride = isRow ? 1 : p.w;
  const vIdx = v - 1;
  const vPos = isRow ? vIdx % p.w : (vIdx / p.w) | 0;
  const myPos = S.trailPos[v];
  const cand = [];
  for (let i = 0; i < L.n; i++) {
    const idx = base + i * stride;
    const assigned = S.val[idx + 1] !== 0 && S.trailPos[idx + 1] < myPos;
    LCELL[i] = assigned ? S.grid[idx] : U;
    if (assigned) cand.push(i);
  }
  LCELL[vPos] = S.val[v] === 1 ? E : F;
  let core = null;
  const cacheKey = vPos * 2 + (S.val[v] === 1 ? 0 : 1);
  const entries = S.coreCache[id] && S.coreCache[id][cacheKey];
  if (entries) {
    for (const cached of entries) {
      let valid = true;
      for (let k = 0; k < cached.core.length; k++) {
        const idx = base + cached.core[k] * stride;
        if (S.val[idx + 1] === 0 || S.trailPos[idx + 1] >= myPos || S.grid[idx] !== cached.vals[k]) { valid = false; break; }
      }
      if (valid) { core = cached.core; S.coreHit++; break; }
    }
  }
  if (!core) {
    for (let i = 0; i < L.n; i++) {
      const idx = base + i * stride;
      LCELL[i] = S.val[idx + 1] !== 0 && S.trailPos[idx + 1] < myPos ? S.grid[idx] : U;
    }
    LCELL[vPos] = S.val[v] === 1 ? E : F;
    S.coreMiss++;
    core = greedyCore(L, cand);
    if (!S.coreCache[id]) S.coreCache[id] = {};
    if (!S.coreCache[id][cacheKey]) S.coreCache[id][cacheKey] = [];
    const arr = S.coreCache[id][cacheKey];
    arr.push({ core: core.slice(), vals: core.map((i) => S.grid[base + i * stride]) });
    if (arr.length > 4) arr.shift();
  }
  const lits = [(v << 1) | (S.val[v] === 1 ? 0 : 1)];
  for (const i of core) {
    const idx = base + i * stride;
    lits.push(((idx + 1) << 1) | (S.val[idx + 1] === 1 ? 1 : 0));
  }
  S.statCore = (S.statCore || 0) + core.length; S.statCoreN = (S.statCoreN || 0) + 1;
  if (SHORTREASON && lits.length <= SHORTREASON) {
    const ci = lcgAddClause(S, lits, lbdOfLits(S, lits));
    S.reason[v] = ci;
    S.reasonLits[v] = null;
    return lits;
  }
  S.reasonLits[v] = lits;
  return lits;
}

// Conflict lits for a contradictory line: negations of an irreducible core.
function genConflict(S, id) {
  const p = S.p;
  const isRow = id < p.h;
  const L = isRow ? p.rows[id] : p.cols[id - p.h];
  const base = isRow ? id * p.w : id - p.h;
  const stride = isRow ? 1 : p.w;
  const cand = [];
  for (let i = 0; i < L.n; i++) {
    LCELL[i] = S.grid[base + i * stride];
    if (LCELL[i] !== U) cand.push(i);
  }
  const core = greedyCore(L, cand);
  const lits = [];
  for (const i of core) {
    const idx = base + i * stride;
    lits.push(((idx + 1) << 1) | (S.val[idx + 1] === 1 ? 1 : 0));
  }
  S.statCore = (S.statCore || 0) + core.length; S.statCoreN = (S.statCoreN || 0) + 1;
  if (SHORTREASON && lits.length <= SHORTREASON) {
    lcgAddClause(S, lits, lbdOfLits(S, lits));
  }
  return lits;
}

function reasonOf(S, v) {
  const r = S.reason[v];

  if (r >= 0) return [S.pool, S.cStart[r], S.cLen[r]];
  const lits = genReason(S, v);
  return [lits, 0, lits.length];
}

function lcgBump(S, v) {
  S.activity[v] += S.varInc;
  if (S.activity[v] > 1e100) {
    for (let i = 1; i <= S.nv; i++) S.activity[i] *= 1e-100;
    S.varInc *= 1e-100;
  }
  if (S.heapPos[v] >= 0) heapUp(S, S.heapPos[v]);
}

// 1-UIP analysis; confl is [arr, off, len] of the conflict clause.
function lcgAnalyze(S, confl) {
  const learnt = [0];
  let idx = S.trail.length - 1;
  let pathC = 0;
  let p = -1;
  let lbd = 0;
  const grpSeen = new Set();
  // Conflict may sit below the top level (placement probes): run 1-UIP at
  // the highest level present in the conflict clause.
  let curLevel = 0;
  {
    const [arr, off, len] = confl;
    for (let j = 0; j < len; j++) { const lv = S.level[arr[off + j] >> 1]; if (lv > curLevel) curLevel = lv; }
  }
  let cur = confl;
  do {
    const [arr, off, len] = cur;
    for (let j = 0; j < len; j++) {
      const lit = arr[off + j], v = lit >> 1;
      if (p !== -1 && v === (p >> 1)) continue;
      if (!S.seen[v] && S.level[v] > 0) {
        lcgBump(S, v);
        S.seen[v] = 1;
        if (S.level[v] === curLevel) pathC++;
        else learnt.push(lit);
        const grp = TRUE_LBD ? S.level[v] : (S.levelGroup[S.level[v] - 1] || 0);
        if (!grpSeen.has(grp)) { grpSeen.add(grp); lbd++; }
      }
    }
    if (pathC === 0) break;
    while (!S.seen[S.trail[idx] >> 1]) idx--;
    p = S.trail[idx--];
    S.seen[p >> 1] = 0;
    pathC--;
    if (pathC > 0) cur = reasonOf(S, p >> 1);
  } while (pathC > 0);
  if (p === -1) {
    // conflict entirely at level 0: return the conflict clause itself
    const [arr, off, len] = confl;
    const lits = [];
    for (let j = 0; j < len; j++) lits.push(arr[off + j]);
    return { learnt: lits, bt: 0, lbd: 0 };
  }
  learnt[0] = p ^ 1;
  const orig = learnt.slice(1);
  let absMask = 0;
  for (let i = 1; i < learnt.length; i++) absMask |= 1 << (S.level[learnt[i] >> 1] & 31);
  const stack = [], touched = [];
  let w = 1;
  for (let i = 1; i < learnt.length; i++) {
    const lit = learnt[i];
    if (S.reason[lit >> 1] === -1 || !lcgRedundant(S, lit, absMask, stack, touched)) learnt[w++] = lit;
  }
  learnt.length = w;
  for (const lit of orig) S.seen[lit >> 1] = 0;
  let bt = 0, maxI = 1;
  for (let i = 1; i < learnt.length; i++) {
    const lv = S.level[learnt[i] >> 1];
    if (lv > bt) { bt = lv; maxI = i; }
  }
  if (learnt.length > 1) { const t = learnt[1]; learnt[1] = learnt[maxI]; learnt[maxI] = t; }
  return { learnt, bt, lbd };
}

function lcgRedundant(S, lit, absMask, stack, touched) {
  stack.length = 0;
  touched.length = 0;
  stack.push(lit);
  while (stack.length) {
    const v0 = stack.pop() >> 1;
    if (S.reason[v0] === -1) { for (const v of touched) S.seen[v] = 0; return false; }
    const [arr, off, len] = reasonOf(S, v0);
    for (let j = 0; j < len; j++) {
      const l2 = arr[off + j], v = l2 >> 1;
      if (S.seen[v] !== 0 || S.level[v] === 0) continue;
      if (S.reason[v] !== -1 && ((absMask >> (S.level[v] & 31)) & 1)) {
        S.seen[v] = 2;
        touched.push(v);
        stack.push(l2);
      } else {
        for (const u of touched) S.seen[u] = 0;
        return false;
      }
    }
  }
  for (const u of touched) S.seen[u] = 0;
  return true;
}

function lcgCancelUntil(S, level) {
  if (S.trailLim.length <= level) return;
  const target = S.trailLim[level];
  for (let i = S.trail.length - 1; i >= target; i--) {
    const v = S.trail[i] >> 1;
    S.phase[v] = S.val[v];
    S.val[v] = 0;
    S.reason[v] = -1;
    S.reasonLits[v] = null;
    S.grid[v - 1] = U;
    lcgMarkDirty(S, v - 1);
    heapInsert(S, v);
  }
  S.trail.length = target;
  S.trailLim.length = level;
  if (S.qhead > target) S.qhead = target;
}

// Glucose-style reduction: delete the worse half of learnt clauses by LBD.
function lcgReduceDB(S) {
  const locked = new Set();
  for (const lit of S.trail) {
    const r = S.reason[lit >> 1];
    if (r >= 0) locked.add(r);
  }
  const learnt = [];
  for (let ci = 0; ci < S.cStart.length; ci++) {
    if (!S.cDeleted[ci] && S.cLen[ci] > 2 && S.cLbd[ci] > 2 && !locked.has(ci) && !(KEEPLEN && S.cLen[ci] <= KEEPLEN)) learnt.push(ci);
  }
  learnt.sort((a, b) => S.cLbd[b] - S.cLbd[a]);
  const del = learnt.length >> 1;
  for (let i = 0; i < del; i++) S.cDeleted[learnt[i]] = 1;
  // Bound the short-clause population: materialized reasons accumulate fast,
  // and an unbounded database slows BCP on long searches.
  const shorts = [];
  for (let ci = 0; ci < S.cStart.length; ci++) {
    if (!S.cDeleted[ci] && S.cLen[ci] <= KEEPLEN && S.cLbd[ci] > 2 && !locked.has(ci)) shorts.push(ci);
  }
  if (shorts.length > 80000) {
    shorts.sort((a, b) => S.cLbd[b] - S.cLbd[a] || a - b);
    for (let i = 0; i < shorts.length - 80000; i++) S.cDeleted[shorts[i]] = 1;
  }
}

// Root probing with GAC+BCP: failed literals become learnt clauses.
function lcgProbe(S, vars, lineBudget) {
  let progress = true;
  const startLines = S.lineSolves;
  while (progress && S.lineSolves - startLines < lineBudget) {
    progress = false;
    const roundStart = S.trail.length;
    for (const v of vars) {
      if (S.val[v] !== 0) continue;
      if (S.lineSolves - startLines >= lineBudget) break;
      for (let t = 0; t < 2; t++) {
        const phase = t === 0 ? S.phase[v] : -S.phase[v];
        S.trailLim.push(S.trail.length);
        lcgEnqueue(S, (v << 1) | (phase === 1 ? 0 : 1), -1);
        const confl = lcgPropagate(S);
        if (confl) {
          const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
          const { learnt, lbd } = lcgAnalyze(S, cl);
          lcgCancelUntil(S, 0);
          const ci = lcgAddClause(S, learnt, lbd);
          lcgEnqueue(S, learnt[0], ci);
          if (lcgPropagate(S)) return false;
          progress = true;
          break;
        }
        lcgCancelUntil(S, 0);
      }
    }
    if (S.trail.length - roundStart < Math.max(2, (S.nv / 500) | 0)) break;
  }
  return true;
}


// Node probing: like lcgProbe but at the current decision level; learnt
// clauses backjump to their asserting level. Returns conflict or null.
function lcgProbeNode(S, vars, lineBudget) {
  const startLines = S.lineSolves;
  let progress = true;
  while (progress && S.lineSolves - startLines < lineBudget) {
    progress = false;
    for (const v of vars) {
      if (S.val[v] !== 0) continue;
      if (S.lineSolves - startLines >= lineBudget) break;
      const baseLevel = S.trailLim.length;
      for (let t = 0; t < 2; t++) {
        const phase = t === 0 ? S.phase[v] : -S.phase[v];
        S.trailLim.push(S.trail.length);
        lcgEnqueue(S, (v << 1) | (phase === 1 ? 0 : 1), -1);
        const confl = lcgPropagate(S);
        if (confl) {
          const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
          const { learnt, bt, lbd } = lcgAnalyze(S, cl);
          lcgCancelUntil(S, bt);
          const ci = lcgAddClause(S, learnt, lbd);
          lcgEnqueue(S, learnt[0], ci);
          const confl2 = lcgPropagate(S);
          if (confl2) return confl2;
          progress = true;
          break;
        }
        lcgCancelUntil(S, baseLevel);
      }
    }
  }
  return null;
}


// Explain why var x is true in the current branch: clause (xLit, negations of
// leaf antecedents at levels <= baseLevel or decisions above it).
const EXPL_STAMP = new Int32Array(10000);
let explGen = 0;

function lbdOfLits(S, lits) {
  const seen = new Set();
  let lbd = 0;
  for (const l of lits) { const lv = S.level[l >> 1]; if (!seen.has(lv)) { seen.add(lv); lbd++; } }
  return lbd;
}

// Consensus probing: probe candidate vars both ways with full propagation.
// Failed branches learn clauses; vars assigned identically in both branches
// are implied — fixed via resolvent clauses at the base level.

// Candidate vars for consensus probing: unassigned cells of the most
// constrained lines, most uncertain first, plus top-activity vars.

// Best placement for line L on grid g maximizing sum of log perp marginals.
const BP_DP = [new Float64Array(256), new Float64Array(256)];
const BP_CH = new Int16Array(72 * 256);
function bestPlacement(L, g, base, stride, perp) {
  const n = L.n, ns = L.S;
  const NEG = -1e18;
  let dp = BP_DP[0], ndp = BP_DP[1];
  dp.fill(NEG, 0, ns);
  dp[0] = 0;
  for (let i = 0; i < n; i++) {
    ndp.fill(NEG, 0, ns);
    const cho = i * 256;
    const cell = g[base + i * stride];
    const sF = Math.log(Math.max(perp[i], 1e-9)), sE = Math.log(Math.max(1 - perp[i], 1e-9));
    for (let s = 0; s < ns; s++) {
      if (dp[s] === NEG) continue;
      if (cell !== E) { const t = L.nextF[s]; if (t >= 0 && dp[s] + sF > ndp[t]) { ndp[t] = dp[s] + sF; BP_CH[cho + t] = s * 2; } }
      if (cell !== F) { const t = L.nextE[s]; if (t >= 0 && dp[s] + sE > ndp[t]) { ndp[t] = dp[s] + sE; BP_CH[cho + t] = s * 2 + 1; } }
    }
    const tmp = dp; dp = ndp; ndp = tmp;
  }
  let bs = -1, bv = NEG;
  for (let s = 0; s < ns; s++) if (((L.accept[s >> 5] >> (s & 31)) & 1) && dp[s] > bv) { bv = dp[s]; bs = s; }
  if (bs < 0) return null;
  const out = new Int8Array(n);
  let s = bs;
  for (let i = n - 1; i >= 0; i--) {
    const c = BP_CH[i * 256 + s];
    out[i] = (c & 1) ? E : F;
    s = c >> 1;
  }
  return out;
}

// Sample a placement with probability proportional to product of perp marginals.
function samplePlacement(L, g, base, stride, perp, rng) {
  const n = L.n, ns = L.S;
  FC.fill(0, 0, (n + 1) * ns); FC[0] = 1;
  for (let i = 0; i < n; i++) {
    const o = i * ns, o1 = o + ns, cell = g[base + i * stride];
    const wF = Math.max(perp[i], 1e-9), wE = Math.max(1 - perp[i], 1e-9);
    for (let s = 0; s < ns; s++) {
      const v = FC[o + s]; if (!v) continue;
      if (cell !== E) { const t = L.nextF[s]; if (t >= 0) FC[o1 + t] += v * wF; }
      if (cell !== F) { const t = L.nextE[s]; if (t >= 0) FC[o1 + t] += v * wE; }
    }
  }
  let tot = 0;
  for (let s = 0; s < ns; s++) if ((L.accept[s >> 5] >> (s & 31)) & 1) tot += FC[n * ns + s];
  if (tot <= 0) return null;
  let x = rng() * tot, s = -1;
  for (let t = 0; t < ns; t++) {
    if (!((L.accept[t >> 5] >> (t & 31)) & 1)) continue;
    x -= FC[n * ns + t];
    if (x <= 0) { s = t; break; }
  }
  if (s < 0) return null;
  const out = new Int8Array(n);
  for (let i = n - 1; i >= 0; i--) {
    const o = i * ns, cell = g[base + i * stride];
    const wF = Math.max(perp[i], 1e-9), wE = Math.max(1 - perp[i], 1e-9);
    let pF = 0, pE = 0, sF = -1, sE = -1;
    if (cell !== E) { const t = L.predF[s]; if (t >= 0) { pF = FC[o + t] * wF; sF = t; } }
    if (cell !== F) { const t = L.predE[s]; if (t >= 0) { pE = FC[o + t] * wE; sE = t; } }
    if (pF + pE <= 0) return null;
    if (rng() * (pF + pE) < pF) { out[i] = F; s = sF; } else { out[i] = E; s = sE; }
  }
  return out;
}


// Incremental count+marginals: per-line FC/BC/num state, recompute only
// rows affected by changed cells. Bit-identical to countLine+marginals.

function lcgLineInfo(S, id) {
  const p = S.p, g = S.grid;
  const isRow = id < p.h;
  const L = isRow ? p.rows[id] : p.cols[id - p.h];
  const base = isRow ? id * p.w : id - p.h;
  const stride = isRow ? 1 : p.w;
  let a = 0, f = 0;
  for (let i = 0; i < L.n; i++) { const c = g[base + i * stride]; if (c !== U) { a++; if (c === F) f++; } }
  const key = a * 128 + f;
  const cache = S.lineCache[id];
  if (cache && cache.key === key) return cache;
  const t = countLine(L, g, base, stride);
  let marg = null;
  if (t > 0) { marginals(L, g, base, stride, t); marg = L.marg.slice(); }
  const info = { key, count: t, marg };
  S.lineCache[id] = info;
  return info;
}

function lcgLineMarg(S, id) {
  return lcgLineInfo(S, id).marg;
}

function lcgPickLine(S) {
  const p = S.p;
  let bestLine = -1, bestCount = Infinity;
  for (let id = 0; id < p.h + p.w; id++) {
    const info = lcgLineInfo(S, id);
    if (info.count > 1 && info.count < bestCount) { bestCount = info.count; bestLine = id; }
  }
  return bestLine;
}

// Candidate placements for a line: best + sampled variants (deduped).
function lcgPlacements(S, lineId) {
  const p = S.p, g = S.grid;
  const isRow = lineId < p.h;
  const L = isRow ? p.rows[lineId] : p.cols[lineId - p.h];
  const base = isRow ? lineId * p.w : lineId - p.h;
  const stride = isRow ? 1 : p.w;
  const perp = [];
  if (isRow) { for (let c = 0; c < p.w; c++) { const m = lcgLineMarg(S, p.h + c); let pv = m ? m[lineId] : 0.5; if (BPBLEND > 0 && S.belief) pv = (1 - BPBLEND) * pv + BPBLEND * S.belief[lineId * p.w + c]; perp.push(pv); } }
  else { for (let r = 0; r < p.h; r++) { const m = lcgLineMarg(S, r); let pv = m ? m[lineId - p.h] : 0.5; if (BPBLEND > 0 && S.belief) pv = (1 - BPBLEND) * pv + BPBLEND * S.belief[r * p.w + lineId - p.h]; perp.push(pv); } }
  const seen = new Set();
  const out = [];
  const add = (pl) => {
    if (!pl) return;
    let key = '';
    const cells = [];
    let score = 0;
    for (let i = 0; i < L.n; i++) {
      const idx = base + i * stride;
      if (g[idx] === U) {
        key += pl[i];
        cells.push({ v: idx + 1, phase: pl[i] === F ? 1 : -1, conf: Math.abs(perp[i] - 0.5) });
        score += Math.log(Math.max(pl[i] === F ? perp[i] : 1 - perp[i], 1e-9));
      }
    }
    if (!cells.length || seen.has(key)) return;
    seen.add(key);
    cells.sort((a, b) => b.conf - a.conf);
    out.push({ cells, score });
  };
  add(bestPlacement(L, g, base, stride, perp));
  for (let k = 0; k < 5 && out.length < 4; k++) add(samplePlacement(L, g, base, stride, perp, S.rng));
  return out;
}


// Placement nogood: resolve a placement-probe conflict back to placement
// decision cells + base-level antecedents. Returns {lits, core} where core
// holds the placement decision vars involved.

// Minimize a placement core by re-propagation tests; returns nogood lits.


// Enumerate all placements of a line consistent with the grid (cap+1 abort).

// Placement consensus: probe every placement of a constrained line; learn
// from failures; fix cells assigned identically under all placements via
// tree-resolution clauses. Returns {conflict}, {progress}, or null.

// Lookahead streak pick: probe candidate placements, learn from failures,
// keep the placement whose propagation assigns the most cells.
// Returns {cells, idx} streak, {conflict} for the main loop, or null.
function lcgPickStreakLA(S, attempt) {
  const p = S.p;
  attempt = attempt || 0;
  const lineIds = [];
  const infos = [];
  for (let id = 0; id < p.h + p.w; id++) {
    const info = lcgLineInfo(S, id);
    if (info.count > 1) infos.push({ id, count: info.count });
  }
  infos.sort((a, b) => a.count - b.count);
  for (let i = 0; i < Math.min(LA_LINES, infos.length); i++) lineIds.push(infos[i].id);
  if (!lineIds.length) return null;
  const placements = [];
  for (const lineId of lineIds) {
    const pls = lcgPlacements(S, lineId);
    for (let i = 0; i < Math.min(LA_PL, pls.length); i++) placements.push(pls[i]);
  }
  if (!placements.length) return null;
  if (placements.length === 1) return { cells: placements[0].cells, idx: 0 };
  const baseLevel = S.trailLim.length;
  let best = null, bestScore = -1;
  for (const pl of placements) {
    const cells = pl.cells;
    let valid = true;
    for (const c of cells) {
      if (S.val[c.v] !== 0) { if (S.val[c.v] !== c.phase) { valid = false; break; } continue; }
      S.trailLim.push(S.trail.length);
      S.levelGroup[S.trailLim.length - 1] = ++S.groupCounter;
      lcgEnqueue(S, (c.v << 1) | (c.phase === 1 ? 0 : 1), -1);
    }
    if (!valid) { lcgCancelUntil(S, baseLevel); continue; }
    const confl = lcgPropagate(S);
    if (confl) {
      const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
      const { learnt, bt, lbd } = lcgAnalyze(S, cl);
      lcgCancelUntil(S, bt);
      const ci = lcgAddClause(S, learnt, lbd);
      lcgEnqueue(S, learnt[0], ci);
      const confl2 = lcgPropagate(S);
      if (confl2) return { conflict: confl2 };
      lcgCancelUntil(S, baseLevel);
      continue;
    }
    const score = S.trail.length;
    lcgCancelUntil(S, baseLevel);
    if (score > bestScore) { bestScore = score; best = cells; }
  }
  if (!best) return attempt < 3 ? lcgPickStreakLA(S, attempt + 1) : null;
  return { cells: best, idx: 0 };
}


// Cell lookahead decision: probe candidate cells both ways; failed literals
// are learned; otherwise branch on the cell maximizing propagation product.
// Returns {v, ph}, {conflict}, or null (no candidates).
function lcgLookahead(S) {
  const p = S.p;
  const candSet = new Set();
  const lineId = lcgPickLine(S);
  if (lineId >= 0) {
    const isRow = lineId < p.h;
    const L = isRow ? p.rows[lineId] : p.cols[lineId - p.h];
    const base = isRow ? lineId * p.w : lineId - p.h;
    const stride = isRow ? 1 : p.w;
    const marg = lcgLineMarg(S, lineId);
    const cells = [];
    for (let i = 0; i < L.n; i++) {
      const idx = base + i * stride;
      if (S.grid[idx] === U) cells.push({ v: idx + 1, unc: marg ? Math.abs(marg[i] - 0.5) : 0 });
    }
    cells.sort((a, b) => a.unc - b.unc);
    for (let i = 0; i < Math.min(8, cells.length); i++) candSet.add(cells[i].v);
  }

  if (!candSet.size) return null;
  let baseLevel = S.trailLim.length;
  let best = null, bestScore = -1;
  for (const v of candSet) {
    if (S.val[v] !== 0) continue;
    let aF = -1, aE = -1, failed = 0;
    for (let t = 0; t < 2; t++) {
      const phase = t === 0 ? 1 : -1;
      S.trailLim.push(S.trail.length);
      S.levelGroup[S.trailLim.length - 1] = ++S.groupCounter;
      lcgEnqueue(S, (v << 1) | (phase === 1 ? 0 : 1), -1);
      const confl = lcgPropagate(S);
      if (confl) {
        const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
        const { learnt, bt, lbd } = lcgAnalyze(S, cl);
        lcgCancelUntil(S, bt);
        const ci = lcgAddClause(S, learnt, lbd);
        lcgEnqueue(S, learnt[0], ci);
        const confl2 = lcgPropagate(S);
        if (confl2) return { conflict: confl2 };
        baseLevel = bt;
        failed = phase;
        return { retry: true };
      }
      if (t === 0) aF = S.trail.length; else aE = S.trail.length;
      lcgCancelUntil(S, baseLevel);
    }
    if (failed) continue;
    const score = (aF + 1) * (aE + 1);
    if (score > bestScore) { bestScore = score; best = { v, ph: aF >= aE ? 1 : -1 }; if (S.randMode === 2 && S.rng() < 0.15) best.ph = -best.ph; }
  }
  return best;
}


// LCG search. Returns true (SAT), false (UNSAT), null (budget out).
function lcgSolve(S, conflictBudget) {
  if (!S.ok) return false;
  if (S.lbdQueue === undefined) { S.lbdSum = 0; S.lbdCount = 0; S.sinceRestart = 0; S.lbdQueue = []; S.lbdQueueSum = 0; }
  let lbdSum = S.lbdSum, lbdCount = S.lbdCount, sinceRestart = S.sinceRestart;
  const lbdQueue = S.lbdQueue;
  let lbdQueueSum = S.lbdQueueSum;
  const handleConflict = (confl) => {
    if (S.conflicts - (S.lastImprove || 0) > 4000 && S.trailLim.length > 0) {
      S.lastImprove = S.conflicts;
      S.forceDiversify = true;
    }
    S.conflicts++;
    sinceRestart++;
    if (RRESET && S.conflicts % RRESET === 0) { lbdQueue.length = 0; lbdQueueSum = 0; lbdSum = 0; lbdCount = 0; sinceRestart = 0; }
    work += 40;
    if (S.trailLim.length === 0) return 'unsat';
    const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
    const { learnt, bt, lbd } = lcgAnalyze(S, cl);
    S.statLen = (S.statLen || 0) + learnt.length; S.statLbd = (S.statLbd || 0) + lbd; S.statTrail = (S.statTrail || 0) + S.trail.length; S.statDepth = (S.statDepth || 0) + S.trailLim.length;
    lcgCancelUntil(S, bt);
    const ci = lcgAddClause(S, learnt, lbd);
    lcgEnqueue(S, learnt[0], ci);
    S.varInc *= 1 / DECAY;
    if (S.conflicts + (S.lineSolves >> 7) >= conflictBudget) { S.lbdSum = lbdSum; S.lbdCount = lbdCount; S.sinceRestart = sinceRestart; S.lbdQueueSum = lbdQueueSum; return 'budget'; }
    lbdSum += lbd; lbdCount++;
    lbdQueue.push(lbd); lbdQueueSum += lbd;
    if (lbdQueue.length > LBD_Q) lbdQueueSum -= lbdQueue.shift();
    if ((lbdQueue.length === LBD_Q && lbdQueueSum / LBD_Q > (lbdSum / lbdCount) * LBD_F) || sinceRestart >= 20000) {
      lcgCancelUntil(S, 0);
      for (let v = 1; v <= S.nv; v++) if (S.targetPhase[v] !== 0) S.phase[v] = S.targetPhase[v];
      lbdQueue.length = 0; lbdQueueSum = 0; sinceRestart = 0;
      S.streak = null;
      S.restarts++;
      S.justRestarted = true;
      S.randMode = S.forceDiversify ? 3 : S.restarts % 4;
      S.forceDiversify = false;
      if (DIVERSIFY && S.randMode > 0) {
        for (let v = 1; v <= S.nv; v++) S.activity[v] *= 0.85 + S.rng() * 0.3;
        S.heap.length = 0;
        S.heapPos.fill(-1);
        for (let v = 1; v <= S.nv; v++) if (S.val[v] === 0) heapInsert(S, v);
        const flipP = S.randMode === 3 ? 0.5 : 0.1;
        for (let v = 1; v <= S.nv; v++) if (S.rng() < flipP) S.phase[v] = -S.phase[v];
        if (S.randMode === 3) {
          for (let v = 1; v <= S.nv; v++) if (S.targetPhase[v] !== 0 && S.rng() < 0.7) S.phase[v] = S.targetPhase[v];
        }
        if (S.randMode === 3 && S.initActivity) {
          for (let v = 1; v <= S.nv; v++) S.activity[v] = S.initActivity[v] * (0.7 + S.rng() * 0.6);
          S.heap.length = 0;
          S.heapPos.fill(-1);
          for (let v = 1; v <= S.nv; v++) if (S.val[v] === 0) heapInsert(S, v);
        }
      }
    }
    if (S.conflicts % REDUCE_EVERY === 0) lcgReduceDB(S);
    if (PROBE_RESTART && S.justRestarted) {
      S.justRestarted = false;
      const pvars = [];
      const sorted = [];
      for (let v = 1; v <= S.nv; v++) if (S.val[v] === 0) sorted.push(v);
      sorted.sort((a, b) => S.activity[b] - S.activity[a]);
      for (let i = 0; i < Math.min(PROBE_RESTART, sorted.length); i++) pvars.push(sorted[i]);
      const pr = lcgProbeNode(S, pvars, 20000);
      if (pr) return handleConflict(pr);
      if (S.trail.length > S.bestCells) { S.bestCells = S.trail.length; S.bestGrid.set(S.grid); for (let v = 1; v <= S.nv; v++) if (S.val[v] !== 0) S.targetPhase[v] = S.val[v]; }
    }
    return 'ok';
  };
  for (;;) {
    const confl = lcgPropagate(S);
    if (confl) {
      const r = handleConflict(confl);
      if (r === 'unsat') return false;
      if (r === 'budget') return null;
      continue;
    }
    if (S.trail.length > S.bestCells) {
      S.bestCells = S.trail.length;
      S.lastImprove = S.conflicts;
      S.bestGrid.set(S.grid);
      for (let v = 1; v <= S.nv; v++) if (S.val[v] !== 0) S.targetPhase[v] = S.val[v];
    }
    let v = -1, ph = 0;
    if (S.lookahead && S.bestCells < S.nv * 0.6 && S.restarts % 2 === 0 && (S.decisionCount = (S.decisionCount || 0) + 1) % 2 === 0) {
      const la = lcgLookahead(S);
      if (la && la.retry) continue;
      if (la && la.conflict) {
        const r = handleConflict(la.conflict);
        if (r === 'unsat') return false;
        if (r === 'budget') return null;
        continue;
      }
      if (la) {
        S.trailLim.push(S.trail.length);
        S.levelGroup[S.trailLim.length - 1] = ++S.groupCounter;
        lcgEnqueue(S, (la.v << 1) | (la.ph === 1 ? 0 : 1), -1);
        continue;
      }
    }
    while (S.streak && S.streak.idx < S.streak.cells.length) {
      if (STREAKCAP && S.streak.committed >= STREAKCAP) { S.streak = null; break; }
      const c = S.streak.cells[S.streak.idx++];
      if (S.val[c.v] === 0) { v = c.v; ph = c.phase; S.streak.committed = (S.streak.committed || 0) + 1; break; }
      if (S.val[c.v] !== c.phase) { S.streak = null; break; }
    }
    if (v === -1 && S.placeCell) {
      const pick = lcgPickStreakLA(S);
      if (pick && pick.conflict) {
        const r = handleConflict(pick.conflict);
        if (r === 'unsat') return false;
        if (r === 'budget') return null;
        continue;
      }
      if (pick) {
        let bc = null, bconf = Infinity;
        for (const c of pick.cells) if (S.val[c.v] === 0 && c.conf < bconf) { bconf = c.conf; bc = c; }
        if (bc) { v = bc.v; ph = bc.phase; S.curGroup = -1; }
      }
    }
    if (v === -1) {
      const pick = S.useStreak ? lcgPickStreakLA(S) : null;
      if (pick && pick.conflict) {
        const r = handleConflict(pick.conflict);
        if (r === 'unsat') return false;
        if (r === 'budget') return null;
        continue;
      }
      S.streak = pick;
      if (S.streak) { S.curGroup = ++S.groupCounter; S.streak.committed = 1; const c = S.streak.cells[S.streak.idx++]; v = c.v; ph = c.phase; }
    }
    if (v === -1) {
      while (S.heap.length) {
        const cand = heapPopMax(S);
        if (S.val[cand] === 0) { v = cand; break; }
      }
      if (v === -1) return true;
      S.curGroup = -1;
      ph = (S.targetPhase[v] !== 0 ? S.targetPhase[v] : S.phase[v]) === 1 ? 1 : -1;
    }
    S.trailLim.push(S.trail.length);
    S.levelGroup[S.trailLim.length - 1] = S.curGroup >= 0 ? S.curGroup : ++S.groupCounter;
    lcgEnqueue(S, (v << 1) | (ph === 1 ? 0 : 1), -1);
  }
}


// Weighted line marginals under per-cell priors (wF[i] = P(filled) prior).
// Fills L.marg with posterior P(filled). Uses FC/BC with per-step scaling.

// Belief propagation between row/column line factors. Returns belief grid.


// ---- Stochastic local search over complete grids ----
// Line cost = min cell flips to satisfy the clue (edit-distance DP over the
// line automaton). FD/BD tables give O(1) flip deltas via PF/PE per cell.
const INF16 = 30000;


// Flip delta of a cell within one line: (line cost after flip) - (line cost).
function slsLineDelta(ln, pos, gv) {
  const costF = ln.pf[pos] + (gv === F ? 0 : 1);
  const costE = ln.pe[pos] + (gv === E ? 0 : 1);
  return (gv === F ? costE : costF) - ln.cost;
}

function slsCellDelta(st, idx) {
  const { w, h } = st.p;
  const r = (idx / w) | 0, c = idx % w;
  const gv = st.grid[idx];
  return slsLineDelta(st.lines[r], c, gv) + slsLineDelta(st.lines[h + c], r, gv);
}



// Min-cost placement for a line under current grid (FD traceback).

// Line-repair move: set a violated line to its min-cost placement.

// Run SLS for at most maxFlips flips. Returns true if solved (cost 0).

function createSolver(p, seed) {
  const S0 = makeSolver(p);
  for (let r = 0; r < p.h; r++) enqueue(S0, r);
  for (let c = 0; c < p.w; c++) enqueue(S0, p.h + c);
  if (!propagate(S0)) return { p, S0, done: true, solved: false };
  if (S0.unk < S0.best.unk) { S0.best.unk = S0.unk; S0.best.grid.set(S0.g); }
  if (S0.unk === 0) return { p, S0, done: true, solved: true };
  const S = makeLCG(p);
  if (seed) { let a = seed >>> 0; S.rng = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const empty = new Int8Array(p.w * p.h);
  const rowMarg = [], colMarg = [];
  for (let r = 0; r < p.h; r++) { const t = countLine(p.rows[r], empty, r * p.w, 1); marginals(p.rows[r], empty, r * p.w, 1, t); rowMarg.push(p.rows[r].marg.slice()); }
  for (let c = 0; c < p.w; c++) { const t = countLine(p.cols[c], empty, c, p.w); marginals(p.cols[c], empty, c, p.w, t); colMarg.push(p.cols[c].marg.slice()); }
  const belief = null;
  S.belief = belief;
  const vars = [];
  for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++) {
    const v = r * p.w + c + 1;
    const pr = belief ? belief[r * p.w + c] : (rowMarg[r][c] + colMarg[c][r]) / 2;
    S.phase[v] = pr >= 0.5 ? 1 : -1;
    S.targetPhase[v] = S.phase[v];
    S.activity[v] = 1 + 2 * (1 - Math.abs(2 * pr - 1));
    vars.push(v);
  }
  vars.sort((a, b) => S.activity[b] - S.activity[a]);
  S.probeVars = vars;
  S.initActivity = S.activity.slice();
  S.lookahead = DECISION_MODE !== 'streak' && DECISION_MODE !== 'placecell';
  S.useStreak = DECISION_MODE !== 'vsids' && DECISION_MODE !== 'placecell';
  S.placeCell = DECISION_MODE === 'placecell';
  for (let id = 0; id < p.h + p.w; id++) { S.inDirty[id] = 1; S.dirty.push(id); }
  return { p, S0, S, vars, done: false, solved: false, probed: false };
}

function solverUnits(state) {
  return state.S ? state.S.conflicts + (state.S.lineSolves >> 7) : 0;
}

// Run a solver until its cumulative unit target; returns true if solved.
function runSolver(state, unitTarget) {
  if (state.done) return state.solved;
  const { S, S0, p, vars } = state;
  if (!state.probed) {
    state.probed = true;
    if (lcgPropagate(S)) { state.done = true; return false; }
    if (!lcgProbe(S, vars, Math.min(300000, unitTarget * 64))) { state.done = true; return false; }
    for (const v of vars) if (S.val[v] === 0) heapInsert(S, v);
  }
  const res = lcgSolve(S, Math.max(0, unitTarget));
  if (res === true) {
    for (let i = 0; i < p.w * p.h; i++) S0.g[i] = S.val[i + 1] === 1 ? F : E;
    S0.unk = 0;
    S0.best.unk = 0;
    S0.best.grid.set(S0.g);
    state.done = true;
    state.solved = true;
    return true;
  }
  if (res === false) { state.done = true; return false; }
  return false;
}

function finalizeSolver(state) {
  const { S0, S, p } = state;
  if (state.solved) return S0.g;
  if (S) {
    const bg = S.bestCells > p.w * p.h - S0.best.unk ? S.bestGrid : S0.best.grid;
    loadGrid(S0, bg);
    if (propagate(S0)) greedy(S0, work + p.w * p.h * 300);
  }
  return S0.unk === 0 && gridOk(p, S0.g) ? S0.g : S0.best.grid;
}

function greedy(S, budgetEnd) {
  while (work < budgetEnd) {
    if (!probe(S, Math.min(budgetEnd, work + S.w * S.h * 150))) return false;
    if (S.unk === 0) return true;
    const L = pickLine(S);
    if (L.id < 0) return S.unk === 0;
    const marg = getMarginals(S, L.isRow, L.id);
    const line = L.isRow ? S.p.rows[L.id] : S.p.cols[L.id];
    const base = L.isRow ? L.id * S.w : L.id, stride = L.isRow ? 1 : S.w;
    let bi = -1, bd = -1;
    for (let i = 0; i < line.n; i++) {
      if (S.g[base + i * stride] !== U) continue;
      const d = Math.abs(marg[i] - 0.5);
      if (d > bd) { bd = d; bi = i; }
    }
    if (bi < 0) return S.unk === 0;
    setCell(S, base + bi * stride, marg[bi] >= 0.5 ? F : E, -1);
    if (!propagate(S)) return false;
    if (S.unk < S.best.unk) { S.best.unk = S.unk; S.best.grid.set(S.g); }
  }
  return S.unk === 0;
}

function loadGrid(S, grid) {
  S.g.set(grid);
  S.trail.length = 0;
  S.q.length = 0; S.inQ.fill(0);
  S.unk = 0;
  S.rowUnk.fill(0); S.colUnk.fill(0);
  for (let r = 0; r < S.h; r++) for (let c = 0; c < S.w; c++)
    if (S.g[r * S.w + c] === U) { S.unk++; S.rowUnk[r]++; S.colUnk[c]++; }
  for (let r = 0; r < S.h; r++) { S.rowVer[r]++; enqueue(S, r); }
  for (let c = 0; c < S.w; c++) { S.colVer[c]++; enqueue(S, S.h + c); }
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

const TOTAL_UNITS = 48000;
const DECISION_MODE = 'streak';
const DIVERSIFY = false;
const PROBE_RESTART = 0;
const LBD_Q = 50;
const LBD_F = 1.3;
const REDUCE_EVERY = 2000;
const TRUE_LBD = false;
const BPBLEND = 0;
const LA_LINES = 3;
const LA_PL = 2;
const SHORTREASON = 16;
const KEEPLEN = 16;
const DEDUPE = false;
const STREAKCAP = 0;
const RRESET = 7000;
const DECAY = 0.95;
const ids = readdirSync(IN).sort().filter((id) => existsSync(join(IN, id, 'puzzle.txt')));
const puzs = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
for (const { id, p } of puzs) writeOut(id, p, new Int8Array(p.w * p.h)); // well-formed fallback first
const SEED0 = 0;
const states = puzs.map(({ id, p }) => ({ id, p, state: createSolver(p, SEED0 ? SEED0 * 2654435761 + p.w * 131 + p.h : 0) }));
const areaTotal = states.reduce((a, x) => a + x.p.w * x.p.h, 0);
let unitsLeft = TOTAL_UNITS;
const spentUnits = () => states.reduce((a, x) => a + solverUnits(x.state), 0);
const promiseFrac = (x) => (x.state.S ? x.state.S.bestCells / (x.p.w * x.p.h) : 0);
// Allocation: a probe slice for every puzzle, then staged elimination by a
// promise metric (bestCells fraction, with a bonus for medium puzzles while
// they are still cheap to finish — a struggling 40-50 puzzle is far likelier
// to complete per unit than a 60-70 one).
const metric = (x) => promiseFrac(x) + (x.p.w * x.p.h <= 2600 && solverUnits(x.state) < 32000 ? 0.3 : 0);
for (const x of states) {
  if (unitsLeft <= 0) break;
  runSolver(x.state, Math.min(2500, unitsLeft));
  unitsLeft = TOTAL_UNITS - spentUnits();
}
const keeps = [2, 1];
const slices = [5000, Infinity];
for (let st = 0; st < keeps.length && unitsLeft > 0; st++) {
  const open = states.filter((x) => !x.state.done);
  if (!open.length) break;
  open.sort((a, b) => metric(b) - metric(a));
  for (const x of open.slice(0, Math.min(keeps[st], open.length))) {
    if (unitsLeft <= 0) break;
    const add = slices[st] === Infinity ? unitsLeft : Math.min(slices[st], unitsLeft);
    runSolver(x.state, solverUnits(x.state) + add);
    unitsLeft = TOTAL_UNITS - spentUnits();
  }
}
// leftover units keep feeding the most promising unsolved puzzle
while (unitsLeft > 200) {
  const open = states.filter((x) => !x.state.done);
  if (!open.length) break;
  open.sort((a, b) => metric(b) - metric(a));
  runSolver(open[0].state, solverUnits(open[0].state) + unitsLeft);
  unitsLeft = TOTAL_UNITS - spentUnits();
}
for (const x of states) writeOut(x.id, x.p, finalizeSolver(x.state));
