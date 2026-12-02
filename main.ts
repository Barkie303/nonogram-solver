// Nonogram solver for random dense puzzles, where line solving alone deduces
// almost nothing. Core: trail-based DFS with exact line-DP propagation,
// conflict-weighted line selection by placement count, placement branching
// ordered by perpendicular marginals, probing, and Luby restarts. Budgets
// count work units, never the wall clock, so two runs agree byte for byte.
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
  return { n, S: s, W, nextF, nextE, fillSrc, gapM, endM, accept, marg: new Float64Array(n) };
}

// Shared DP scratch (single-threaded, no reentrancy).
const FWD = new Uint32Array(72 * 4), BWD = new Uint32Array(72 * 4);
const FC = new Float64Array(72 * 128), BC = new Float64Array(72 * 128);
const LC = new Int8Array(256), LO = new Int8Array(256);

// Exact line solve: forward/backward reachability. Cells read from g at
// base + i*stride. Returns -1 on contradiction, else out[] gets forced cells.
function solveLine(L, g, base, stride, out) {
  const { n, W } = L;
  work += n * W;
  FWD.fill(0, 0, (n + 1) * W); FWD[0] = 1;
  for (let i = 0; i < n; i++) {
    const o = i * W, o1 = o + W, c = g[base + i * stride];
    let carry = 0;
    for (let w = 0; w < W; w++) {
      const m = FWD[o + w];
      let nm = 0;
      if (c !== E) { const v = m & L.fillSrc[w]; nm |= (v << 1) | carry; carry = v >>> 31; }
      if (c !== F) nm |= (m & L.gapM[w]) | ((m & L.endM[w]) << 1) | (w > 0 ? (FWD[o + w - 1] & L.endM[w - 1]) >>> 31 : 0);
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
      if (c !== E) nm |= shr & L.fillSrc[w];
      if (c !== F) nm |= (m & L.gapM[w]) | (shr & L.endM[w]);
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
      canF |= FWD[o + w] & (shr & L.fillSrc[w]);
      canE |= FWD[o + w] & ((b1 & L.gapM[w]) | (shr & L.endM[w]));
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
  for (let i = 0; i < n; i++) {
    const o = i * S, o1 = o + S, c = g[base + i * stride];
    for (let s = 0; s < S; s++) {
      const v = FC[o + s]; if (!v) continue;
      if (c !== E) { const t = L.nextF[s]; if (t >= 0) FC[o1 + t] += v; }
      if (c !== F) { const t = L.nextE[s]; if (t >= 0) FC[o1 + t] += v; }
    }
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
  for (let i = n - 1; i >= 0; i--) {
    const o = i * S, o1 = o + S, c = g[base + i * stride];
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (c !== E) { const t = L.nextF[s]; if (t >= 0) v += BC[o1 + t]; }
      if (c !== F) { const t = L.nextE[s]; if (t >= 0) v += BC[o1 + t]; }
      BC[o + s] = v;
    }
  }
  for (let i = 0; i < n; i++) {
    const c = g[base + i * stride];
    if (c === F) { L.marg[i] = 1; continue; }
    if (c === E) { L.marg[i] = 0; continue; }
    let num = 0;
    const o = i * S, o1 = o + S;
    for (let s = 0; s < S; s++) { const t = L.nextF[s]; if (t >= 0 && FC[o + s]) num += FC[o + s] * BC[o1 + t]; }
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

// ---- CDCL SAT solver -------------------------------------------------------
// Watched literals with blockers over a flat clause pool, 1-UIP learning with
// clause minimization, VSIDS + phase saving, Glucose-style LBD restarts and
// clause-database reduction. Deterministic: budgets count conflicts.
// Literal encoding: lit = (var << 1) | sign, sign 1 = negated; neg = lit ^ 1.
function makeCDCL(numVars) {
  const watches = [], binWatches = [];
  for (let i = 0; i < 2 * (numVars + 1); i++) { watches.push([]); binWatches.push([]); }
  return {
    n: numVars,
    val: new Int8Array(numVars + 1),
    level: new Int32Array(numVars + 1),
    reason: new Int32Array(numVars + 1).fill(-1),
    phase: new Int8Array(numVars + 1),
    activity: new Float64Array(numVars + 1),
    seen: new Uint8Array(numVars + 1),
    isBranch: new Uint8Array(numVars + 1),
    targetPhase: new Int8Array(numVars + 1),
    lvlStamp: new Int32Array(numVars + 1), lvlGen: 0,
    trail: [], trailLim: [], qhead: 0,
    pool: new Int32Array(1 << 20), poolLen: 0,
    cStart: [], cLen: [], cLbd: [], cLearnt: [], cDeleted: [],
    watches, binWatches,
    conflicts: 0, propagations: 0, varInc: 1,
    heap: [], heapPos: new Int32Array(numVars + 1).fill(-1),
    ok: true, branchVars: [],
  };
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
function bumpVar(S, v) {
  S.activity[v] += S.varInc;
  if (S.activity[v] > 1e100) {
    for (let i = 1; i <= S.n; i++) S.activity[i] *= 1e-100;
    S.varInc *= 1e-100;
  }
  if (S.heapPos[v] >= 0) heapUp(S, S.heapPos[v]);
}

function addClause(S, lits, learnt, lbd) {
  const ci = S.cStart.length;
  if (S.poolLen + lits.length > S.pool.length) {
    const np = new Int32Array(Math.max(S.pool.length * 2, S.poolLen + lits.length));
    np.set(S.pool);
    S.pool = np;
  }
  S.cStart.push(S.poolLen);
  S.cLen.push(lits.length);
  S.cLbd.push(lbd || 0);
  S.cLearnt.push(learnt ? 1 : 0);
  S.cDeleted.push(0);
  for (let i = 0; i < lits.length; i++) S.pool[S.poolLen++] = lits[i];
  if (lits.length === 1) {
    if (!satEnqueue(S, lits[0], ci)) S.ok = false;
  } else if (lits.length === 2) {
    S.binWatches[lits[0]].push(lits[1], ci);
    S.binWatches[lits[1]].push(lits[0], ci);
  } else {
    S.watches[lits[0]].push(ci, lits[1]);
    S.watches[lits[1]].push(ci, lits[0]);
  }
  return ci;
}

function satEnqueue(S, lit, reason) {
  const v = lit >> 1, val = (lit & 1) ? -1 : 1;
  if (S.val[v] !== 0) return S.val[v] === val;
  S.val[v] = val;
  S.level[v] = S.trailLim.length;
  S.reason[v] = reason;
  S.trail.push(lit);
  return true;
}

function satPropagate(S) {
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
      if (vv === 0) { if (!satEnqueue(S, other, ci)) return ci; }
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
      if (!satEnqueue(S, l0, ci)) {
        while (i < ws.length) ws[j++] = ws[i++];
        ws.length = j;
        return ci;
      }
    }
    ws.length = j;
  }
  return -1;
}

// 1-UIP conflict analysis with self-subsuming minimization of the learnt
// clause. Returns {learnt, bt, lbd}; learnt[0] is the UIP literal.
function analyze(S, confl) {
  const learnt = [0];
  let idx = S.trail.length - 1;
  let pathC = 0;
  let p = -1;
  let lbd = 0;
  S.lvlGen++;
  do {
    const st = S.cStart[confl], len = S.cLen[confl];
    for (let j = 0; j < len; j++) {
      const lit = S.pool[st + j], v = lit >> 1;
      if (p !== -1 && v === (p >> 1)) continue;
      if (!S.seen[v] && S.level[v] > 0) {
        bumpVar(S, v);
        S.seen[v] = 1;
        if (S.level[v] >= S.trailLim.length) pathC++;
        else learnt.push(lit);
        if (S.lvlStamp[S.level[v]] !== S.lvlGen) { S.lvlStamp[S.level[v]] = S.lvlGen; lbd++; }
      }
    }
    while (!S.seen[S.trail[idx] >> 1]) idx--;
    p = S.trail[idx--];
    S.seen[p >> 1] = 0;
    pathC--;
    confl = S.reason[p >> 1];
  } while (pathC > 0);
  learnt[0] = p ^ 1;
  const orig = learnt.slice(1);
  // minimization: drop literals implied by the rest of the clause
  let absMask = 0;
  for (let i = 1; i < learnt.length; i++) absMask |= 1 << (S.level[learnt[i] >> 1] & 31);
  const stack = [], touched = [];
  let w = 1;
  for (let i = 1; i < learnt.length; i++) {
    const lit = learnt[i];
    if (S.reason[lit >> 1] < 0 || !litRedundant(S, lit, absMask, stack, touched)) learnt[w++] = lit;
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

function litRedundant(S, lit, absMask, stack, touched) {
  stack.length = 0;
  touched.length = 0;
  stack.push(lit);
  while (stack.length) {
    const ci = S.reason[stack.pop() >> 1];
    if (ci < 0) { for (const v of touched) S.seen[v] = 0; return false; }
    const st = S.cStart[ci], len = S.cLen[ci];
    for (let j = 0; j < len; j++) {
      const l2 = S.pool[st + j], v = l2 >> 1;
      if (S.seen[v] !== 0 || S.level[v] === 0) continue;
      if (S.reason[v] >= 0 && ((absMask >> (S.level[v] & 31)) & 1)) {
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

function cancelUntil(S, level) {
  if (S.trailLim.length <= level) return;
  const target = S.trailLim[level];
  for (let i = S.trail.length - 1; i >= target; i--) {
    const v = S.trail[i] >> 1;
    S.phase[v] = S.val[v];
    S.val[v] = 0;
    S.reason[v] = -1;
    if (S.isBranch[v]) heapInsert(S, v);
  }
  S.trail.length = target;
  S.trailLim.length = level;
  if (S.qhead > target) S.qhead = target;
}

function reduceDB(S) {
  const locked = new Set();
  for (const lit of S.trail) {
    const r = S.reason[lit >> 1];
    if (r >= 0) locked.add(r);
  }
  for (let ci = 0; ci < S.cStart.length; ci++) {
    if (S.cLearnt[ci] && !S.cDeleted[ci] && S.cLen[ci] > 2 && S.cLbd[ci] > 4 && !locked.has(ci)) S.cDeleted[ci] = 1;
  }
}

// Failed-literal probing at the root: tentatively assign each branch var,
// propagate; a conflict proves the opposite value, enqueued as a level-0
// unit. Bounded by a propagation budget. Returns false if UNSAT at root.
function probeRoot(S, branchVars, propBudget) {
  let progress = true;
  const startProps = S.propagations;
  while (progress && S.propagations - startProps < propBudget) {
    progress = false;
    for (const v of branchVars) {
      if (S.val[v] !== 0) continue;
      if (S.propagations - startProps >= propBudget) break;
      for (let t = 0; t < 2; t++) {
        const phase = t === 0 ? S.phase[v] : -S.phase[v];
        S.trailLim.push(S.trail.length);
        satEnqueue(S, (v << 1) | (phase === 1 ? 0 : 1), -1);
        const confl = satPropagate(S);
        const impact = S.trail.length - S.trailLim[0];
        cancelUntil(S, 0);
        if (confl >= 0) {
          satEnqueue(S, (v << 1) | (phase === 1 ? 1 : 0), -1);
          if (satPropagate(S) >= 0) return false;
          progress = true;
          break;
        }
        S.activity[v] += impact * 0.001;
      }
    }
  }
  return true;
}

// CDCL search. Returns true (SAT), false (UNSAT), null (conflict budget out).
// Glucose-style LBD restarts; branching heap holds cell vars only.
function cdclSolve(S, conflictBudget) {
  if (!S.ok) return false;
  let lbdSum = 0, lbdCount = 0, sinceRestart = 0, bestTrail = 0;
  const lbdQueue = [];
  let lbdQueueSum = 0;
  for (;;) {
    const confl = satPropagate(S);
    if (confl >= 0) {
      S.conflicts++;
      sinceRestart++;
      work += 40;
      if (S.trailLim.length === 0) return false;
      const { learnt, bt, lbd } = analyze(S, confl);
      cancelUntil(S, bt);
      const ci = addClause(S, learnt, true, lbd);
      satEnqueue(S, learnt[0], ci);
      S.varInc *= 1 / 0.95;
      if (S.conflicts >= conflictBudget) return null;
      lbdSum += lbd; lbdCount++;
      lbdQueue.push(lbd); lbdQueueSum += lbd;
      if (lbdQueue.length > 50) lbdQueueSum -= lbdQueue.shift();
      if ((lbdQueue.length === 50 && lbdQueueSum / 50 > (lbdSum / lbdCount) * 1.3) || sinceRestart >= 20000) {
        cancelUntil(S, 0);
        for (const v of S.branchVars) if (S.targetPhase[v] !== 0) S.phase[v] = S.targetPhase[v];
        lbdQueue.length = 0; lbdQueueSum = 0; sinceRestart = 0;
      }
      if (S.conflicts % 1500 === 0) reduceDB(S);
    } else {
      if (S.trail.length > bestTrail) {
        bestTrail = S.trail.length;
        for (const v of S.branchVars) if (S.val[v] !== 0) S.targetPhase[v] = S.val[v];
      }
      let v = -1;
      while (S.heap.length) {
        const cand = heapPopMax(S);
        if (S.val[cand] === 0) { v = cand; break; }
      }
      if (v === -1) return true;
      S.trailLim.push(S.trail.length);
      satEnqueue(S, (v << 1) | (S.phase[v] === 1 ? 0 : 1), -1);
    }
  }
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
    conflicts: 0, propagations: 0, lineSolves: 0, varInc: 1,
    heap: [], heapPos: new Int32Array(nv + 1).fill(-1),
    ok: true, bestCells: 0, bestGrid: new Int8Array(nv),
    streak: null, lineCache: new Array(p.h + p.w).fill(null),
    solveCache: Array.from({ length: p.h + p.w }, () => []),
    rng: mulberry32(1234567), restarts: 0, probeVars: [], lastProbeTrail: 0,
  };
}

function lcgMarkDirty(S, idx) {
  const p = S.p, r = (idx / p.w) | 0, c = idx % p.w;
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

// GAC step: solve dirty lines until fixpoint (with per-line result cache).
// Returns conflict line id or -1.
function lcgGAC(S) {
  const p = S.p;
  while (S.dirty.length) {
    const id = S.dirty.pop();
    S.inDirty[id] = 0;
    const isRow = id < p.h;
    const L = isRow ? p.rows[id] : p.cols[id - p.h];
    const base = isRow ? id * p.w : id - p.h;
    const stride = isRow ? 1 : p.w;
    S.lineSolves++;
    const cache = S.solveCache[id];
    let hit = null;
    for (let i = 0; i < L.n; i++) LCELL[i] = S.grid[base + i * stride];
    for (const e of cache) {
      let same = true;
      for (let i = 0; i < L.n; i++) if (e.sig[i] !== LCELL[i]) { same = false; break; }
      if (same) { hit = e; break; }
    }
    if (hit) {
      if (hit.contra) return id;
      LC_OUT.set(hit.out);
    } else {
      const contra = solveLine(L, S.grid, base, stride, LC_OUT) < 0;
      cache.push({ sig: LCELL.slice(0, L.n), out: LC_OUT.slice(0, L.n), contra });
      if (cache.length > 4) cache.shift();
      if (contra) return id;
    }
    for (let i = 0; i < L.n; i++) {
      if (LC_OUT[i] !== 0) {
        const idx = base + i * stride;
        if (S.grid[idx] === U) lcgEnqueue(S, ((idx + 1) << 1) | (LC_OUT[i] === F ? 0 : 1), -(id + 2));
      }
    }
  }
  return -1;
}

// Interleaved propagation. Returns null, or {ci} clause conflict, or {line}.
function lcgPropagate(S) {
  for (;;) {
    const ci = lcgBCP(S);
    if (ci >= 0) return { ci };
    const gl = lcgGAC(S);
    if (gl >= 0) return { line: gl };
    if (S.qhead >= S.trail.length && !S.dirty.length) return null;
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

// Greedy-irreducible subset of candidate positions: drop c while the
// property encoded in LCELL (contradiction / forcedness) survives without it.
function greedyCore(L, cand) {
  const core = cand.slice();
  for (;;) {
    reachSets(L, LCELL);
    let dropped = false;
    for (let k = 0; k < core.length; k++) {
      if (!pathThrough(L, core[k])) {
        LCELL[core[k]] = U;
        core.splice(k, 1);
        dropped = true;
        break;
      }
    }
    if (!dropped) return core;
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
  const core = greedyCore(L, cand);
  const lits = [(v << 1) | (S.val[v] === 1 ? 0 : 1)];
  for (const i of core) {
    const idx = base + i * stride;
    lits.push(((idx + 1) << 1) | (S.val[idx + 1] === 1 ? 1 : 0));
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
  S.lvlGen++;
  let cur = confl;
  do {
    const [arr, off, len] = cur;
    for (let j = 0; j < len; j++) {
      const lit = arr[off + j], v = lit >> 1;
      if (p !== -1 && v === (p >> 1)) continue;
      if (!S.seen[v] && S.level[v] > 0) {
        lcgBump(S, v);
        S.seen[v] = 1;
        if (S.level[v] >= S.trailLim.length) pathC++;
        else learnt.push(lit);
        if (S.lvlStamp[S.level[v]] !== S.lvlGen) { S.lvlStamp[S.level[v]] = S.lvlGen; lbd++; }
      }
    }
    while (!S.seen[S.trail[idx] >> 1]) idx--;
    p = S.trail[idx--];
    S.seen[p >> 1] = 0;
    pathC--;
    if (pathC > 0) cur = reasonOf(S, p >> 1);
  } while (pathC > 0);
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
    if (!S.cDeleted[ci] && S.cLen[ci] > 2 && S.cLbd[ci] > 2 && !locked.has(ci)) learnt.push(ci);
  }
  learnt.sort((a, b) => S.cLbd[b] - S.cLbd[a]);
  const del = learnt.length >> 1;
  for (let i = 0; i < del; i++) S.cDeleted[learnt[i]] = 1;
}

// Root probing with GAC+BCP: failed literals become learnt clauses.
function lcgProbe(S, vars, lineBudget) {
  let progress = true;
  const startLines = S.lineSolves;
  while (progress && S.lineSolves - startLines < lineBudget) {
    progress = false;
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

// Best placement for line L on grid g maximizing sum of log perp marginals.
function bestPlacement(L, g, base, stride, perp) {
  const n = L.n, ns = L.S;
  const NEG = -1e18;
  let dp = new Float64Array(ns).fill(NEG);
  dp[0] = 0;
  const choice = [];
  for (let i = 0; i < n; i++) {
    const ndp = new Float64Array(ns).fill(NEG);
    const ch = new Int8Array(ns).fill(-1);
    const cell = g[base + i * stride];
    const sF = Math.log(Math.max(perp[i], 1e-9)), sE = Math.log(Math.max(1 - perp[i], 1e-9));
    for (let s = 0; s < ns; s++) {
      if (dp[s] === NEG) continue;
      if (cell !== E) { const t = L.nextF[s]; if (t >= 0 && dp[s] + sF > ndp[t]) { ndp[t] = dp[s] + sF; ch[t] = s * 2; } }
      if (cell !== F) { const t = L.nextE[s]; if (t >= 0 && dp[s] + sE > ndp[t]) { ndp[t] = dp[s] + sE; ch[t] = s * 2 + 1; } }
    }
    choice.push(ch);
    dp = ndp;
  }
  let bs = -1, bv = NEG;
  for (let s = 0; s < ns; s++) if (((L.accept[s >> 5] >> (s & 31)) & 1) && dp[s] > bv) { bv = dp[s]; bs = s; }
  if (bs < 0) return null;
  const out = new Int8Array(n);
  let s = bs;
  for (let i = n - 1; i >= 0; i--) {
    const c = choice[i][s];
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
    for (let t = 0; t < ns; t++) {
      if (cell !== E && L.nextF[t] === s) { pF = FC[o + t] * wF; sF = t; }
      if (cell !== F && L.nextE[t] === s) { pE = FC[o + t] * wE; sE = t; }
    }
    if (pF + pE <= 0) return null;
    if (rng() * (pF + pE) < pF) { out[i] = F; s = sF; } else { out[i] = E; s = sE; }
  }
  return out;
}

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
  if (isRow) { for (let c = 0; c < p.w; c++) { const ci = lcgLineInfo(S, p.h + c); perp.push(ci.marg ? ci.marg[lineId] : 0.5); } }
  else { for (let r = 0; r < p.h; r++) { const ri = lcgLineInfo(S, r); perp.push(ri.marg ? ri.marg[lineId - p.h] : 0.5); } }
  const seen = new Set();
  const out = [];
  const add = (pl) => {
    if (!pl) return;
    let key = '';
    const cells = [];
    for (let i = 0; i < L.n; i++) {
      const idx = base + i * stride;
      if (g[idx] === U) { key += pl[i]; cells.push({ v: idx + 1, phase: pl[i] === F ? 1 : -1, conf: Math.abs(perp[i] - 0.5) }); }
    }
    if (!cells.length || seen.has(key)) return;
    seen.add(key);
    cells.sort((a, b) => b.conf - a.conf);
    out.push(cells);
  };
  add(bestPlacement(L, g, base, stride, perp));
  for (let k = 0; k < 5 && out.length < 4; k++) add(samplePlacement(L, g, base, stride, perp, S.rng));
  return out;
}

// Lookahead streak pick: probe candidate placements, learn from failures,
// keep the placement whose propagation assigns the most cells.
// Returns {cells, idx} streak, {conflict} for the main loop, or null.
function lcgPickStreakLA(S) {
  const lineId = lcgPickLine(S);
  if (lineId < 0) return null;
  const placements = lcgPlacements(S, lineId);
  if (!placements.length) return null;
  if (placements.length === 1) return { cells: placements[0], idx: 0 };
  const baseLevel = S.trailLim.length;
  let best = null, bestScore = -1;
  for (const cells of placements) {
    for (const c of cells) {
      S.trailLim.push(S.trail.length);
      lcgEnqueue(S, (c.v << 1) | (c.phase === 1 ? 0 : 1), -1);
    }
    const confl = lcgPropagate(S);
    if (confl) {
      const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
      const { learnt, lbd } = lcgAnalyze(S, cl);
      lcgCancelUntil(S, baseLevel);
      const ci = lcgAddClause(S, learnt, lbd);
      lcgEnqueue(S, learnt[0], ci);
      const confl2 = lcgPropagate(S);
      if (confl2) return { conflict: confl2 };
      continue;
    }
    const score = S.trail.length;
    lcgCancelUntil(S, baseLevel);
    if (score > bestScore) { bestScore = score; best = cells; }
  }
  if (!best) return lcgPickStreakLA(S);
  return { cells: best, idx: 0 };
}

// LCG search. Returns true (SAT), false (UNSAT), null (budget out).
function lcgSolve(S, conflictBudget) {
  if (!S.ok) return false;
  let lbdSum = 0, lbdCount = 0, sinceRestart = 0;
  const lbdQueue = [];
  let lbdQueueSum = 0;
  const handleConflict = (confl) => {
    S.conflicts++;
    sinceRestart++;
    work += 40;
    if (S.trailLim.length === 0) return 'unsat';
    const cl = confl.ci !== undefined ? [S.pool, S.cStart[confl.ci], S.cLen[confl.ci]] : (() => { const l = genConflict(S, confl.line); return [l, 0, l.length]; })();
    const { learnt, bt, lbd } = lcgAnalyze(S, cl);
    lcgCancelUntil(S, bt);
    const ci = lcgAddClause(S, learnt, lbd);
    lcgEnqueue(S, learnt[0], ci);
    S.varInc *= 1 / 0.95;
    if (S.conflicts >= conflictBudget) return 'budget';
    lbdSum += lbd; lbdCount++;
    lbdQueue.push(lbd); lbdQueueSum += lbd;
    if (lbdQueue.length > 50) lbdQueueSum -= lbdQueue.shift();
    if ((lbdQueue.length === 50 && lbdQueueSum / 50 > (lbdSum / lbdCount) * 1.3) || sinceRestart >= 20000) {
      lcgCancelUntil(S, 0);
      for (let v = 1; v <= S.nv; v++) if (S.targetPhase[v] !== 0) S.phase[v] = S.targetPhase[v];
      lbdQueue.length = 0; lbdQueueSum = 0; sinceRestart = 0;
      S.streak = null;
      S.restarts++;
    }
    if (S.conflicts % 2000 === 0) lcgReduceDB(S);
    if (S.conflicts % 5000 === 0) console.error('conf', S.conflicts, 'bestCells', S.bestCells, 'lineSolves', S.lineSolves, 'trail', S.trail.length, 'avgLbd', (lbdSum / Math.max(1, lbdCount)).toFixed(1));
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
      S.bestGrid.set(S.grid);
      for (let v = 1; v <= S.nv; v++) if (S.val[v] !== 0) S.targetPhase[v] = S.val[v];
    }
    if (S.trail.length > S.lastProbeTrail + 250) {
      S.lastProbeTrail = S.trail.length;
      const pc = lcgProbeNode(S, S.probeVars, 80000);
      if (pc) {
        const r = handleConflict(pc);
        if (r === 'unsat') return false;
        if (r === 'budget') return null;
        continue;
      }
      if (S.trail.length > S.bestCells) {
        S.bestCells = S.trail.length;
        S.bestGrid.set(S.grid);
      }
    }
    let v = -1, ph = 0;
    while (S.streak && S.streak.idx < S.streak.cells.length) {
      const c = S.streak.cells[S.streak.idx++];
      if (S.val[c.v] === 0) { v = c.v; ph = c.phase; break; }
      if (S.val[c.v] !== c.phase) { S.streak = null; break; }
    }
    if (v === -1) {
      const pick = lcgPickStreakLA(S);
      if (pick && pick.conflict) {
        const r = handleConflict(pick.conflict);
        if (r === 'unsat') return false;
        if (r === 'budget') return null;
        continue;
      }
      S.streak = pick;
      if (S.streak) { const c = S.streak.cells[S.streak.idx++]; v = c.v; ph = c.phase; }
    }
    if (v === -1) {
      while (S.heap.length) {
        const cand = heapPopMax(S);
        if (S.val[cand] === 0) { v = cand; break; }
      }
      if (v === -1) return true;
      ph = S.phase[v] === 1 ? 1 : -1;
    }
    S.trailLim.push(S.trail.length);
    lcgEnqueue(S, (v << 1) | (ph === 1 ? 0 : 1), -1);
  }
}

function solvePuzzleLCG(p, conflictBudget) {
  const S0 = makeSolver(p);
  for (let r = 0; r < p.h; r++) enqueue(S0, r);
  for (let c = 0; c < p.w; c++) enqueue(S0, p.h + c);
  if (!propagate(S0)) return { S: S0, conflicts: 0 };
  if (S0.unk < S0.best.unk) { S0.best.unk = S0.unk; S0.best.grid.set(S0.g); }
  if (S0.unk === 0) return { S: S0, conflicts: 0 };
  const S = makeLCG(p);
  const empty = new Int8Array(p.w * p.h);
  const rowMarg = [], colMarg = [];
  for (let r = 0; r < p.h; r++) { const t = countLine(p.rows[r], empty, r * p.w, 1); marginals(p.rows[r], empty, r * p.w, 1, t); rowMarg.push(p.rows[r].marg.slice()); }
  for (let c = 0; c < p.w; c++) { const t = countLine(p.cols[c], empty, c, p.w); marginals(p.cols[c], empty, c, p.w, t); colMarg.push(p.cols[c].marg.slice()); }
  const vars = [];
  for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++) {
    const v = r * p.w + c + 1;
    const pr = (rowMarg[r][c] + colMarg[c][r]) / 2;
    S.phase[v] = pr >= 0.5 ? 1 : -1;
    S.activity[v] = 1 + 2 * (1 - Math.abs(2 * pr - 1));
    vars.push(v);
  }
  vars.sort((a, b) => S.activity[b] - S.activity[a]);
  S.probeVars = vars;
  for (let id = 0; id < p.h + p.w; id++) { S.inDirty[id] = 1; S.dirty.push(id); }
  if (lcgPropagate(S)) return { S: S0, conflicts: 0 };
  if (!lcgProbe(S, vars, 300000)) return { S: S0, conflicts: 0 };
  for (const v of vars) if (S.val[v] === 0) heapInsert(S, v);
  const res = lcgSolve(S, conflictBudget);
  console.error('lcg bestCells', S.bestCells, 'lineSolves', S.lineSolves, 'props', S.propagations);
  if (res === true) {
    for (let i = 0; i < p.w * p.h; i++) S0.g[i] = S.val[i + 1] === 1 ? F : E;
    S0.unk = 0;
    S0.best.unk = 0;
    S0.best.grid.set(S0.g);
    return { S: S0, conflicts: S.conflicts };
  }
  const bg = S.bestCells > p.w * p.h - S0.best.unk ? S.bestGrid : S0.best.grid;
  loadGrid(S0, bg);
  if (propagate(S0)) greedy(S0, work + p.w * p.h * 2000);
  return { S: S0, conflicts: S.conflicts };
}

function buildEncoding(p) {
  let nv = 0;
  const cellVar = new Int32Array(p.w * p.h);
  for (let i = 0; i < cellVar.length; i++) cellVar[i] = ++nv;
  const clauses = [];
  const lit = (v, neg) => (v << 1) | (neg ? 1 : 0);
  const encodeLine = (L, cellAt) => {
    const { n, S: nstates, nextF, nextE } = L;
    const reach = [new Set([0])];
    for (let i = 0; i < n; i++) {
      const nxt = new Set();
      for (const s of reach[i]) {
        if (nextF[s] >= 0) nxt.add(nextF[s]);
        if (nextE[s] >= 0) nxt.add(nextE[s]);
      }
      reach.push(nxt);
    }
    const canAcc = new Array(n + 1);
    const acc = new Set();
    for (let s = 0; s < nstates; s++) if ((L.accept[s >> 5] >> (s & 31)) & 1) acc.add(s);
    canAcc[n] = acc;
    for (let i = n - 1; i >= 0; i--) {
      const set = new Set();
      for (const s of reach[i])
        if ((nextF[s] >= 0 && canAcc[i + 1].has(nextF[s])) || (nextE[s] >= 0 && canAcc[i + 1].has(nextE[s]))) set.add(s);
      canAcc[i] = set;
    }
    const svar = [];
    for (let i = 0; i <= n; i++) {
      const m = new Map();
      for (const s of reach[i]) if (canAcc[i].has(s)) m.set(s, ++nv);
      svar.push(m);
    }
    clauses.push([lit(svar[0].get(0), false)]);
    for (let i = 0; i <= n; i++) {
      const states = [...svar[i].keys()];
      clauses.push(states.map((s) => lit(svar[i].get(s), false)));
      if (states.length > 1) {
        const a = states.map((s) => svar[i].get(s));
        if (states.length <= 16) {
          for (let x = 0; x < a.length; x++)
            for (let y = x + 1; y < a.length; y++)
              clauses.push([lit(a[x], true), lit(a[y], true)]);
        } else {
          const aux = [];
          for (let k = 0; k < states.length - 1; k++) aux.push(++nv);
          clauses.push([lit(a[0], true), lit(aux[0], false)]);
          clauses.push([lit(a[states.length - 1], true), lit(aux[aux.length - 1], true)]);
          for (let k = 1; k < states.length - 1; k++) {
            clauses.push([lit(a[k], true), lit(aux[k], false)]);
            clauses.push([lit(aux[k - 1], true), lit(aux[k], false)]);
            clauses.push([lit(a[k], true), lit(aux[k - 1], true)]);
          }
        }
      }
      if (i === n) break;
      const x = cellAt(i);
      for (const s of states) {
        const sv = svar[i].get(s);
        const tf = nextF[s], te = nextE[s];
        if (tf >= 0 && svar[i + 1].has(tf)) clauses.push([lit(sv, true), lit(x, true), lit(svar[i + 1].get(tf), false)]);
        else clauses.push([lit(sv, true), lit(x, true)]);
        if (te >= 0 && svar[i + 1].has(te)) clauses.push([lit(sv, true), lit(x, false), lit(svar[i + 1].get(te), false)]);
        else clauses.push([lit(sv, true), lit(x, false)]);
      }
    }
  };
  for (let r = 0; r < p.h; r++) encodeLine(p.rows[r], (i) => cellVar[r * p.w + i]);
  for (let c = 0; c < p.w; c++) encodeLine(p.cols[c], (i) => cellVar[i * p.w + c]);
  return { nv, clauses, cellVar };
}

function luby(i) {
  let k = 1;
  while ((1 << k) - 1 < i) k++;
  if (i === (1 << k) - 1) return 1 << (k - 1);
  return luby(i - (1 << (k - 1)) + 1);
}

// Greedy completion: probe, then repeatedly fix the most confident cell of
// the most constrained line. No backtracking; true iff it solves.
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

function solvePuzzle(p, conflictBudget) {
  const S = makeSolver(p);
  for (let r = 0; r < p.h; r++) enqueue(S, r);
  for (let c = 0; c < p.w; c++) enqueue(S, p.h + c);
  if (!propagate(S)) return { S, conflicts: 0 };
  if (S.unk < S.best.unk) { S.best.unk = S.unk; S.best.grid.set(S.g); }
  if (S.unk === 0) return { S, conflicts: 0 };
  // CDCL on the DFA encoding.
  const enc = buildEncoding(p);
  const sat = makeCDCL(enc.nv);
  for (const cl of enc.clauses) addClause(sat, cl, false, 0);
  // Initial phases from empty-grid marginals; cell vars branch first.
  const empty = new Int8Array(p.w * p.h);
  const rowMarg = [], colMarg = [];
  for (let r = 0; r < p.h; r++) { const t = countLine(p.rows[r], empty, r * p.w, 1); marginals(p.rows[r], empty, r * p.w, 1, t); rowMarg.push(p.rows[r].marg.slice()); }
  for (let c = 0; c < p.w; c++) { const t = countLine(p.cols[c], empty, c, p.w); marginals(p.cols[c], empty, c, p.w, t); colMarg.push(p.cols[c].marg.slice()); }
  for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++) {
    const v = enc.cellVar[r * p.w + c];
    const pr = (rowMarg[r][c] + colMarg[c][r]) / 2;
    sat.phase[v] = pr >= 0.5 ? 1 : -1;
    sat.activity[v] = 1 + 2 * (1 - Math.abs(2 * pr - 1));
    sat.isBranch[v] = 1;
    sat.branchVars.push(v);
  }
  sat.branchVars.sort((a, b) => sat.activity[b] - sat.activity[a]);
  if (!probeRoot(sat, sat.branchVars, 3000000)) return { S, conflicts: 0 };
  for (const v of sat.branchVars) if (sat.val[v] === 0) heapInsert(sat, v);
  const res = cdclSolve(sat, conflictBudget);
  if (res === true) {
    for (let i = 0; i < p.w * p.h; i++) S.g[i] = sat.val[enc.cellVar[i]] === 1 ? F : E;
    S.unk = 0;
    S.best.unk = 0;
    S.best.grid.set(S.g);
    return { S, conflicts: sat.conflicts };
  }
  // Fallback: greedy completion from the best partial grid seen.
  loadGrid(S, S.best.grid);
  if (propagate(S)) greedy(S, work + p.w * p.h * 2000);
  return { S, conflicts: sat.conflicts };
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

const TOTAL_CONFLICTS = 400000; // calibrated to stay well under the 60 s wall
const ids = readdirSync(IN).sort().filter((id) => existsSync(join(IN, id, 'puzzle.txt')));
const puzs = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
for (const { id, p } of puzs) writeOut(id, p, new Int8Array(p.w * p.h)); // well-formed fallback first
const order = [...puzs].sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
let areaLeft = order.reduce((a, x) => a + x.p.w * x.p.h, 0);
let conflictsLeft = TOTAL_CONFLICTS;
for (const { id, p } of order) {
  const area = p.w * p.h;
  const share = Math.max(5000, Math.floor(conflictsLeft * area / areaLeft));
  areaLeft -= area;
  const { S, conflicts } = solvePuzzleLCG(p, share);
  conflictsLeft -= conflicts;
  const g = S.unk === 0 && gridOk(p, S.g) ? S.g : S.best.grid;
  writeOut(id, p, g);
  console.error(id, p.w + 'x' + p.h, S.unk === 0 ? 'solved' : 'fallback unk=' + S.best.unk, 'conflicts=' + conflicts, 'work=' + work);
}
