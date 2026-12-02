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
const RESTART = { restart: true };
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

// Best-first enumeration of a line's placements by total weight, pruned by a
// snapshot of backward-reachability masks. state.capped marks early stops.
function* placements(L, cells, bwdSnap, logF, logE, cap, state) {
  const { n, W } = L;
  const Wg = [0], I = [0], St = [0], P = [-1], V = [0];
  const heap = [0];
  const push = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) { const par = (i - 1) >> 1; if (Wg[heap[par]] >= Wg[heap[i]]) break; const t = heap[par]; heap[par] = heap[i]; heap[i] = t; i = par; }
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        let l = 2 * i + 1, r = l + 1, m = i;
        if (l < heap.length && Wg[heap[l]] > Wg[heap[m]]) m = l;
        if (r < heap.length && Wg[heap[r]] > Wg[heap[m]]) m = r;
        if (m === i) break;
        const t = heap[m]; heap[m] = heap[i]; heap[i] = t; i = m;
      }
    }
    return top;
  };
  const okState = (i, s) => (bwdSnap[i * W + (s >> 5)] >> (s & 31)) & 1;
  let yielded = 0;
  while (heap.length && yielded < cap) {
    const nd = pop(), i = I[nd], s = St[nd];
    if (i === n) {
      if (!((L.accept[s >> 5] >> (s & 31)) & 1)) continue;
      const pl = new Int8Array(n);
      for (let x = nd; P[x] >= 0; x = P[x]) pl[I[x] - 1] = V[x];
      yield pl; yielded++;
      continue;
    }
    const c = cells[i];
    if (c !== E) { const t = L.nextF[s]; if (t >= 0 && okState(i + 1, t)) { Wg.push(Wg[nd] + logF[i]); I.push(i + 1); St.push(t); P.push(nd); V.push(F); push(Wg.length - 1); } }
    if (c !== F) { const t = L.nextE[s]; if (t >= 0 && okState(i + 1, t)) { Wg.push(Wg[nd] + logE[i]); I.push(i + 1); St.push(t); P.push(nd); V.push(E); push(Wg.length - 1); } }
    if (Wg.length > 300000) { state.capped = true; return; }
  }
  if (heap.length) state.capped = true;
}

// Score a candidate placement of line (isRow,id): apply it, sum log placement
// counts of the perpendicular lines, undo. -Infinity if any count is zero
// (that placement can never extend to a solution; the line's weight rises).
function scorePlacement(S, isRow, id, pl) {
  const base = isRow ? id * S.w : id, stride = isRow ? 1 : S.w;
  const n = isRow ? S.w : S.h;
  const mark = S.trail.length;
  for (let i = 0; i < n; i++) if (S.g[base + i * stride] === U) setCell(S, base + i * stride, pl[i], -1);
  let score = 0;
  for (let i = 0; i < n; i++) {
    const ct = getCount(S, !isRow, i);
    if (ct === 0) {
      if (isRow) S.colW[i]++; else S.rowW[i]++;
      undoTo(S, mark);
      return -Infinity;
    }
    score += Math.log(ct);
  }
  undoTo(S, mark);
  return score;
}

// DFS with lookahead placement branching: propagate, take the most
// constrained line, generate its best placements by marginal order, score
// each by perpendicular placement counts, eliminate infeasible ones, fix
// cells all survivors agree on (only when enumeration is complete, which
// keeps it sound), then branch on survivors best-first. Throws RESTART
// when the node or work budget runs out.
function dfs(S, ctx, depth) {
  if (++ctx.nodes > ctx.nodeLimit) throw RESTART;
  const mark = S.trail.length;
  if (!propagate(S)) { undoTo(S, mark); return false; }
  if (S.unk < S.best.unk) { S.best.unk = S.unk; S.best.grid.set(S.g); }
  if (S.unk === 0) return true;
  if (work >= ctx.budgetEnd) { undoTo(S, mark); throw RESTART; }
  for (;;) {
    const L = pickLine(S);
    if (L.count === 0 || L.id < 0) { undoTo(S, mark); return false; }
    const line = L.isRow ? S.p.rows[L.id] : S.p.cols[L.id];
    const base = L.isRow ? L.id * S.w : L.id, stride = L.isRow ? 1 : S.w;
    const cells = new Int8Array(line.n);
    for (let i = 0; i < line.n; i++) cells[i] = S.g[base + i * stride];
    solveLine(line, S.g, base, stride, LO);
    const bwdSnap = BWD.slice(0, (line.n + 1) * line.W);
    const logF = new Float64Array(line.n), logE = new Float64Array(line.n);
    for (let i = 0; i < line.n; i++) {
      let pr = getMarginals(S, !L.isRow, i)[L.id];
      pr = Math.min(1 - 1e-9, Math.max(1e-9, pr));
      logF[i] = Math.log(pr) + ctx.noise * (ctx.rand() - 0.5);
      logE[i] = Math.log(1 - pr) + ctx.noise * (ctx.rand() - 0.5);
    }
    const K = depth < 4 ? 64 : 24;
    const pstate = { capped: false };
    const survivors = [];
    for (const pl of placements(line, cells, bwdSnap, logF, logE, K, pstate)) {
      const sc = scorePlacement(S, L.isRow, L.id, pl);
      if (sc > -Infinity) survivors.push([sc + ctx.noise * (ctx.rand() - 0.5), pl]);
      if (work >= ctx.budgetEnd) { undoTo(S, mark); throw RESTART; }
    }
    if (!survivors.length) {
      if (pstate.capped) ctx.capped = true;
      undoTo(S, mark);
      return false;
    }
    survivors.sort((a, b) => b[0] - a[0]);
    if (!pstate.capped) {
      // Complete enumeration: cells all survivors agree on are forced.
      let fixed = 0;
      for (let i = 0; i < line.n; i++) {
        if (S.g[base + i * stride] !== U) continue;
        const v = survivors[0][1][i];
        let agree = true;
        for (let s = 1; s < survivors.length; s++) if (survivors[s][1][i] !== v) { agree = false; break; }
        if (agree) { setCell(S, base + i * stride, v, -1); fixed++; }
      }
      if (fixed) {
        if (!propagate(S)) { undoTo(S, mark); return false; }
        if (S.unk < S.best.unk) { S.best.unk = S.unk; S.best.grid.set(S.g); }
        if (S.unk === 0) return true;
        continue;
      }
    } else {
      ctx.capped = true;
    }
    for (const [, pl] of survivors) {
      const m2 = S.trail.length;
      for (let i = 0; i < line.n; i++) if (S.g[base + i * stride] === U) setCell(S, base + i * stride, pl[i], -1);
      if (dfs(S, ctx, depth + 1)) return true;
      undoTo(S, m2);
    }
    undoTo(S, mark);
    return false;
  }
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

function solvePuzzle(p, budgetEnd) {
  const S = makeSolver(p);
  for (let r = 0; r < p.h; r++) enqueue(S, r);
  for (let c = 0; c < p.w; c++) enqueue(S, p.h + c);
  if (!propagate(S)) return S;
  if (S.unk < S.best.unk) { S.best.unk = S.unk; S.best.grid.set(S.g); }
  const rootMark = S.trail.length;
  for (let restart = 0; work < budgetEnd; restart++) {
    const ctx = {
      budgetEnd, nodes: 0, nodeLimit: luby(restart + 1) * 200,
      noise: Math.min(1.5, restart * 0.12), capped: false,
      rand: mulberry32((0x85ebca6b ^ Math.imul(p.w, 1315423911) ^ Math.imul(p.h, 2654435761) ^ Math.imul(restart + 1, 2246822519)) | 0),
    };
    try {
      if (dfs(S, ctx, 0)) return S;
      if (!ctx.capped) break;
    } catch (e) {
      if (e !== RESTART) throw e;
      undoTo(S, rootMark);
    }
  }
  if (S.unk > 0 && work < budgetEnd) {
    loadGrid(S, S.best.grid);
    if (propagate(S)) greedy(S, budgetEnd);
  }
  return S;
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

const TOTAL_WORK = 60000000; // calibrated to stay well under the 60 s wall
const ids = readdirSync(IN).sort().filter((id) => existsSync(join(IN, id, 'puzzle.txt')));
const puzs = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
for (const { id, p } of puzs) writeOut(id, p, new Int8Array(p.w * p.h)); // well-formed fallback first
const order = [...puzs].sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
let areaLeft = order.reduce((a, x) => a + x.p.w * x.p.h, 0);
for (const { id, p } of order) {
  const area = p.w * p.h;
  const share = Math.max(2000000, Math.floor((TOTAL_WORK - work) * area / areaLeft));
  areaLeft -= area;
  const S = solvePuzzle(p, work + share);
  const g = S.unk === 0 && gridOk(p, S.g) ? S.g : (gridOk(p, S.best.grid) ? S.best.grid : S.best.grid);
  writeOut(id, p, g);
  console.error(id, p.w + 'x' + p.h, S.unk === 0 ? 'solved' : 'fallback unk=' + S.best.unk, 'work=' + work);
}
