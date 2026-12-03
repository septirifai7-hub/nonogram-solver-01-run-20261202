// Nonogram solver.
//
// Large random nonograms at density ~1/2 are a phase-transition regime:
// exact line propagation alone forces almost nothing, so cell-by-cell
// search is hopeless there. This solver therefore combines three layers:
//
// 1. Belief propagation over the row/column factor graph. Each line is a
//    factor; its messages to cells are computed exactly by a
//    forward-backward DP over the block automaton of the clue, weighted by
//    the incoming messages from the perpendicular lines.
// 2. Decimation: after some BP sweeps the most confident cells (largest
//    |belief|, optionally requiring row/column agreement) are fixed in
//    batches, interleaved with exact line propagation, which cascades as
//    the grid fills. A wrong batch is detected as a contradiction and the
//    attempt restarts with different damping / batch size / initial noise.
// 3. Exact finish: once few cells remain unknown, depth-first search with
//    two-sided probing (a contradicting probe forces the other value)
//    completes the grid, or proves the decimation wrong.
//
// Work is budgeted in line-DP units, never by the clock, and all randomness
// comes from a seeded PRNG, so two runs write identical bytes. Any grid
// satisfying every clue scores, so the first complete assignment wins.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;
const clampL = (x) => (x > 25 ? 25 : x < -25 ? -25 : x);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

// One row or column: its clue compiled to an automaton. A state is
// (block index, current run length inside that block); run 0 means between
// blocks. transE/transF give the next state for an empty/filled cell, -1
// when impossible. lo/hi bound the states reachable at each position.
function makeLine(clue, len, offset, stride, perpBase) {
  const nb = clue.length;
  const id = new Map();
  const states = [];
  for (let k = 0; k <= nb; k++) {
    const maxRun = k < nb ? clue[k] : 0;
    for (let r = 0; r <= maxRun; r++) { id.set(k * 128 + r, states.length); states.push([k, r]); }
  }
  const S = states.length;
  const transE = new Int16Array(S).fill(-1);
  const transF = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const [k, r] = states[s];
    if (r === 0) transE[s] = id.get(k * 128);
    else if (k < nb && r === clue[k]) transE[s] = id.get((k + 1) * 128);
    if (k < nb && r < clue[k]) transF[s] = id.get(k * 128 + r + 1);
    if ((k === nb && r === 0) || (nb > 0 && k === nb - 1 && r === clue[k])) accept[s] = 1;
  }
  const start = id.get(0);
  const reachF = new Uint8Array((len + 1) * S);
  const reachB = new Uint8Array((len + 1) * S);
  reachF[start] = 1;
  for (let i = 0; i < len; i++) for (let s = 0; s < S; s++) if (reachF[i * S + s]) {
    if (transE[s] >= 0) reachF[(i + 1) * S + transE[s]] = 1;
    if (transF[s] >= 0) reachF[(i + 1) * S + transF[s]] = 1;
  }
  for (let s = 0; s < S; s++) if (accept[s]) reachB[len * S + s] = 1;
  for (let i = len - 1; i >= 0; i--) for (let s = 0; s < S; s++) {
    if ((transE[s] >= 0 && reachB[(i + 1) * S + transE[s]]) ||
        (transF[s] >= 0 && reachB[(i + 1) * S + transF[s]])) reachB[i * S + s] = 1;
  }
  const lo = new Int16Array(len + 1), hi = new Int16Array(len + 1);
  for (let i = 0; i <= len; i++) {
    lo[i] = S; hi[i] = -1;
    for (let s = 0; s < S; s++) if (reachF[i * S + s] && reachB[i * S + s]) {
      if (s < lo[i]) lo[i] = s;
      if (s > hi[i]) hi[i] = s;
    }
    if (hi[i] < 0) { lo[i] = 0; hi[i] = S - 1; }
  }
  return { clue, len, offset, stride, perpBase, S, transE, transF, accept, start, lo, hi };
}

class Solver {
  constructor(W, H, rowClues, colClues) {
    this.W = W; this.H = H;
    this.grid = new Int8Array(W * H);
    this.unknown = W * H;
    this.trail = [];
    this.lines = [];
    for (let y = 0; y < H; y++) this.lines.push(makeLine(rowClues[y], W, y * W, 1, H));
    for (let x = 0; x < W; x++) this.lines.push(makeLine(colClues[x], H, x, W, 0));
    this.rowP = new Float64Array(W * H).fill(0.5); // exact line marginals
    this.colP = new Float64Array(W * H).fill(0.5);
    this.rowL = new Float64Array(W * H);           // BP message logits
    this.colL = new Float64Array(W * H);
    let maxLen = 0, maxS = 0;
    for (const L of this.lines) { maxLen = Math.max(maxLen, L.len); maxS = Math.max(maxS, L.S); }
    this.fwd = new Float64Array((maxLen + 1) * maxS);
    this.bwd = new Float64Array((maxLen + 1) * maxS);
    this.wF = new Float64Array(maxLen);
    this.wE = new Float64Array(maxLen);
    this.queue = new Int32Array(this.lines.length);
    this.inQueue = new Uint8Array(this.lines.length);
    this.work = 0;
    this.workCap = Infinity;
    this.aborted = false;
    this.bestUnknown = Infinity;
    this.bestGrid = null;
    this.bestP = null;
    this.probeK = 20;
    this.rngState = 1;
  }

  rng() {
    let x = this.rngState;
    x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
    this.rngState = x >>> 0;
    return this.rngState / 4294967296;
  }

  assign(cell, value) { this.grid[cell] = value; this.unknown--; this.trail.push(cell); }

  undo(mark) {
    while (this.trail.length > mark) { this.grid[this.trail.pop()] = UNKNOWN; this.unknown++; }
  }

  // Weighted forward-backward DP over one line. wF/wE are per-cell weights
  // (from fixed cells or incoming BP messages). On success returns the
  // per-cell extrinsic weights aF/aE in scratch via callback-free arrays:
  // this.aF/this.aE are filled for unknown cells. False on contradiction.
  lineDP(L) {
    const { len, S, transE, transF, accept, lo, hi } = L;
    const fwd = this.fwd, bwd = this.bwd, wF = this.wF, wE = this.wE;
    this.work++;
    fwd.fill(0, 0, (len + 1) * S);
    bwd.fill(0, 0, (len + 1) * S);
    fwd[L.start] = 1;
    for (let i = 0; i < len; i++) {
      const cur = i * S, nxt = cur + S;
      let sum = 0;
      for (let s = lo[i]; s <= hi[i]; s++) {
        const w = fwd[cur + s];
        if (w === 0) continue;
        if (wE[i] > 0) { const t = transE[s]; if (t >= 0) { const v = w * wE[i]; fwd[nxt + t] += v; sum += v; } }
        if (wF[i] > 0) { const t = transF[s]; if (t >= 0) { const v = w * wF[i]; fwd[nxt + t] += v; sum += v; } }
      }
      if (sum === 0) return false;
      const inv = 1 / sum;
      for (let s = lo[i + 1]; s <= hi[i + 1]; s++) fwd[nxt + s] *= inv;
    }
    let acc = 0;
    for (let s = lo[len]; s <= hi[len]; s++) if (accept[s]) { bwd[len * S + s] = 1; acc += fwd[len * S + s]; }
    if (acc === 0) return false;
    if (!this.aF || this.aF.length < len) { this.aF = new Float64Array(len); this.aE = new Float64Array(len); }
    for (let i = len - 1; i >= 0; i--) {
      const cur = i * S, nxt = cur + S;
      let sum = 0, aF = 0, aE = 0;
      for (let s = lo[i]; s <= hi[i]; s++) {
        let w = 0;
        const tE = transE[s], tF = transF[s];
        if (wE[i] > 0 && tE >= 0) w += wE[i] * bwd[nxt + tE];
        if (wF[i] > 0 && tF >= 0) w += wF[i] * bwd[nxt + tF];
        bwd[cur + s] = w; sum += w;
        const fw = fwd[cur + s];
        if (fw !== 0) {
          if (tE >= 0) aE += fw * bwd[nxt + tE];
          if (tF >= 0) aF += fw * bwd[nxt + tF];
        }
      }
      if (sum === 0) return false;
      const inv = 1 / sum;
      for (let s = lo[i]; s <= hi[i]; s++) bwd[cur + s] *= inv;
      this.aF[i] = aF; this.aE[i] = aE;
    }
    return true;
  }

  weightsFromGrid(L) {
    for (let i = 0; i < L.len; i++) {
      const g = this.grid[L.offset + i * L.stride];
      this.wF[i] = g === EMPTY ? 0 : 1;
      this.wE[i] = g === FILLED ? 0 : 1;
    }
  }

  // Exact line solve: apply forced cells, enqueue perpendicular lines,
  // record fill marginals. False on contradiction.
  solveLine(li, enqueue) {
    const L = this.lines[li];
    this.weightsFromGrid(L);
    if (!this.lineDP(L)) return false;
    const marg = li < this.H ? this.rowP : this.colP;
    for (let i = 0; i < L.len; i++) {
      const idx = L.offset + i * L.stride;
      if (this.grid[idx] !== UNKNOWN) continue;
      const aF = this.aF[i], aE = this.aE[i];
      if (aF === 0 && aE === 0) return false;
      marg[idx] = aF / (aF + aE);
      const perp = L.perpBase + (li < this.H ? i : (idx / this.W | 0));
      if (aE === 0) { this.assign(idx, FILLED); enqueue(perp); }
      else if (aF === 0) { this.assign(idx, EMPTY); enqueue(perp); }
    }
    return true;
  }

  // One BP message update for a line: incoming logits inL (perpendicular
  // messages), damped extrinsic logits written to outL. The extrinsic odds
  // aF/aE already exclude the incoming weight of the cell itself.
  lineBP(li, inL, outL, damp) {
    const L = this.lines[li];
    for (let i = 0; i < L.len; i++) {
      const idx = L.offset + i * L.stride;
      const g = this.grid[idx];
      if (g === FILLED) { this.wF[i] = 1; this.wE[i] = 0; }
      else if (g === EMPTY) { this.wF[i] = 0; this.wE[i] = 1; }
      else { const p = sigmoid(inL[idx]); this.wF[i] = p; this.wE[i] = 1 - p; }
    }
    if (!this.lineDP(L)) return false;
    for (let i = 0; i < L.len; i++) {
      const idx = L.offset + i * L.stride;
      if (this.grid[idx] !== UNKNOWN) continue;
      const aF = this.aF[i], aE = this.aE[i];
      if (aF === 0 && aE === 0) return false;
      const nl = clampL(Math.log((aF + 1e-300) / (aE + 1e-300)));
      outL[idx] = clampL((1 - damp) * outL[idx] + damp * nl);
    }
    return true;
  }

  propagate(seeds) {
    const q = this.queue, inQ = this.inQueue, cap = q.length;
    let qh = 0, qt = 0, live = 0;
    const enqueue = (li) => { if (!inQ[li]) { inQ[li] = 1; q[qt] = li; qt = (qt + 1) % cap; live++; } };
    for (const li of seeds) enqueue(li);
    let ok = true;
    while (live > 0) {
      const li = q[qh]; qh = (qh + 1) % cap; live--; inQ[li] = 0;
      if (this.work > this.workCap) { this.aborted = true; ok = false; break; }
      if (!this.solveLine(li, enqueue)) { ok = false; break; }
    }
    while (live > 0) { inQ[q[qh]] = 0; qh = (qh + 1) % cap; live--; }
    return ok;
  }

  allLines() { return this.lines.map((_, i) => i); }
  cellLines(cell) { return [cell / this.W | 0, this.H + (cell % this.W)]; }

  combinedP(cell) {
    const rp = Math.min(1 - 1e-9, Math.max(1e-9, this.rowP[cell]));
    const cp = Math.min(1 - 1e-9, Math.max(1e-9, this.colP[cell]));
    const odds = (rp / (1 - rp)) * (cp / (1 - cp));
    return odds / (1 + odds);
  }

  snapshot() {
    if (this.unknown < this.bestUnknown) {
      this.bestUnknown = this.unknown;
      this.bestGrid = Int8Array.from(this.grid);
      this.bestP = new Float64Array(this.W * this.H);
      for (let c = 0; c < this.bestP.length; c++) {
        this.bestP[c] = this.grid[c] === UNKNOWN
          ? sigmoid(this.rowL[c] + this.colL[c]) : this.combinedP(c);
      }
    }
  }

  candidates(K) {
    const top = [];
    for (let c = 0; c < this.grid.length; c++) {
      if (this.grid[c] !== UNKNOWN) continue;
      const p = this.combinedP(c);
      const score = 1 - Math.abs(2 * p - 1);
      if (top.length < K) top.push([score, c, p]);
      else {
        let mi = 0;
        for (let j = 1; j < K; j++) if (top[j][0] < top[mi][0]) mi = j;
        if (score > top[mi][0]) top[mi] = [score, c, p];
      }
    }
    return top;
  }

  // Probe the most uncertain cells on both values. A contradicting side
  // forces the other value at this node. Returns a branch pick or null.
  probeAndPick() {
    for (let round = 0; round < 8; round++) {
      if (this.unknown === 0) return null;
      const cands = this.candidates(this.probeK);
      let best = null, forcedAny = false;
      for (const [, cell, p] of cands) {
        if (this.grid[cell] !== UNKNOWN) continue;
        const results = [];
        for (const v of [FILLED, EMPTY]) {
          const mark = this.trail.length;
          this.assign(cell, v);
          const ok = this.propagate(this.cellLines(cell));
          results.push({ v, ok, forced: this.trail.length - mark });
          this.undo(mark);
          if (this.aborted) return null;
        }
        const [rF, rE] = results;
        if (!rF.ok && !rE.ok) return null;
        if (!rF.ok || !rE.ok) {
          this.assign(cell, rF.ok ? FILLED : EMPTY);
          if (!this.propagate(this.cellLines(cell))) return null;
          forcedAny = true;
          break;
        }
        const score = Math.min(rF.forced, rE.forced) * 1024 + rF.forced + rE.forced;
        if (!best || score > best.score) best = { cell, p, score, first: p >= 0.5 ? FILLED : EMPTY };
      }
      if (!forcedAny) return best;
    }
    const cands = this.candidates(1);
    if (!cands.length) return null;
    const [, cell, p] = cands[0];
    return { cell, p, first: p >= 0.5 ? FILLED : EMPTY };
  }

  search(seeds) {
    if (this.aborted) return false;
    const mark = this.trail.length;
    if (!this.propagate(seeds)) { this.undo(mark); return false; }
    this.snapshot();
    if (this.unknown === 0) return true;
    const pick = this.probeAndPick();
    if (this.aborted) { this.undo(mark); return false; }
    if (this.unknown === 0) return true;
    if (!pick) { this.undo(mark); return false; }
    for (const v of [pick.first, pick.first === FILLED ? EMPTY : FILLED]) {
      const mark2 = this.trail.length;
      this.assign(pick.cell, v);
      if (this.search(this.cellLines(pick.cell))) return true;
      this.undo(mark2);
      if (this.aborted) break;
    }
    this.undo(mark);
    return false;
  }

  // One BP + decimation attempt with parameters P. The grid must start
  // empty; on success it holds a complete assignment.
  attempt(P) {
    this.undo(0);
    this.aborted = false;
    this.rngState = P.seed >>> 0 || 1;
    this.rowL.fill(0); this.colL.fill(0);
    if (P.noise > 0) {
      for (let c = 0; c < this.grid.length; c++) {
        this.rowL[c] = P.noise * (this.rng() - 0.5) * 2;
        this.colL[c] = P.noise * (this.rng() - 0.5) * 2;
      }
    }
    if (!this.propagate(this.allLines())) return false;
    this.snapshot();
    for (let round = 0; round < 80 && this.unknown > P.finish; round++) {
      for (let iter = 0; iter < P.sweeps; iter++) {
        for (let y = 0; y < this.H; y++) if (!this.lineBP(y, this.colL, this.rowL, P.damp)) return false;
        for (let x = 0; x < this.W; x++) if (!this.lineBP(this.H + x, this.rowL, this.colL, P.damp)) return false;
        if (this.work > this.workCap) { this.aborted = true; return false; }
      }
      if (!this.propagate(this.allLines())) return false;
      this.snapshot();
      if (this.unknown <= P.finish) break;
      const cells = [];
      for (let c = 0; c < this.grid.length; c++) {
        if (this.grid[c] !== UNKNOWN) continue;
        const b = this.rowL[c] + this.colL[c];
        let score = Math.abs(b);
        if (P.agree) {
          score = this.rowL[c] * this.colL[c] > 0
            ? Math.min(Math.abs(this.rowL[c]), Math.abs(this.colL[c])) * 2 + Math.abs(b) * 0.1
            : Math.abs(b) * 0.1;
        }
        cells.push([score, c, b]);
      }
      cells.sort((a, b) => b[0] - a[0]);
      const batch = Math.max(1, Math.min(cells.length, Math.ceil(this.unknown * P.batch)));
      const seeds = new Set();
      for (let i = 0; i < batch; i++) {
        const c = cells[i][1];
        this.assign(c, cells[i][2] >= 0 ? FILLED : EMPTY);
        seeds.add(c / this.W | 0);
        seeds.add(this.H + (c % this.W));
      }
      if (!this.propagate([...seeds])) return false;
      this.snapshot();
    }
    if (this.unknown === 0) return true;
    return this.search(this.allLines());
  }

  // Attempts with varied parameters until one succeeds or the work budget
  // for this puzzle is spent.
  solve(budget) {
    const area = this.W * this.H;
    const finish = area <= 900 ? 400 : 300;
    const variants = [
      { damp: 0.60, batch: 0.20, sweeps: 10, noise: 0.0, agree: 0 },
      { damp: 0.60, batch: 0.20, sweeps: 10, noise: 0.0, agree: 1 },
      { damp: 0.75, batch: 0.28, sweeps: 8, noise: 0.0, agree: 0 },
      { damp: 0.50, batch: 0.12, sweeps: 14, noise: 0.3, agree: 0 },
      { damp: 0.55, batch: 0.15, sweeps: 12, noise: 0.2, agree: 1 },
      { damp: 0.45, batch: 0.08, sweeps: 18, noise: 0.6, agree: 0 },
      { damp: 0.85, batch: 0.35, sweeps: 6, noise: 0.0, agree: 1 },
      { damp: 0.40, batch: 0.06, sweeps: 20, noise: 1.0, agree: 0 },
      { damp: 0.65, batch: 0.25, sweeps: 9, noise: 0.4, agree: 1 },
      { damp: 0.52, batch: 0.10, sweeps: 16, noise: 0.8, agree: 1 },
    ];
    const startWork = this.work;
    const attemptCap = area > 2600 ? 30000 : area > 900 ? 18000 : 8000;
    // Deterministic parameter stream for attempts beyond the proven ones.
    let rs = (0x2545f491 ^ (this.W * 1315423911) ^ (this.H * 2654435761)) >>> 0 || 1;
    const rnd = () => { rs ^= rs << 13; rs ^= rs >>> 17; rs ^= rs << 5; rs >>>= 0; return rs / 4294967296; };
    for (let i = 0; i < 40; i++) {
      if (this.work - startWork >= budget) break;
      this.workCap = Math.min(startWork + budget, this.work + attemptCap);
      const v = i < variants.length ? variants[i] : {
        damp: 0.45 + rnd() * 0.35,
        batch: 0.08 + rnd() * 0.22,
        sweeps: 6 + Math.floor(rnd() * 11),
        noise: rnd() * 0.8,
        agree: rnd() < 0.5 ? 1 : 0,
      };
      const P = { ...v, finish, seed: 0x9e3779b9 ^ (this.W * 1315423911) ^ (this.H * 2654435761) ^ (i * 40503) };
      if (this.attempt(P)) return true;
    }
    return false;
  }

  answerRows() {
    const grid = this.unknown === 0 ? this.grid : (this.bestGrid ?? this.grid);
    const rows = [];
    for (let y = 0; y < this.H; y++) {
      let row = '';
      for (let x = 0; x < this.W; x++) {
        const c = y * this.W + x;
        if (grid[c] === FILLED) row += '#';
        else if (grid[c] === EMPTY) row += '.';
        else row += (this.bestP && this.bestP[c] >= 0.5) ? '#' : '.';
      }
      rows.push(row);
    }
    return rows;
  }
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n').map((s) => s.trim());
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (s) => { const a = s.split(/\s+/).map(Number); return a.length === 1 && a[0] === 0 ? [] : a; };
  const rows = [], cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const puzzles = [];
for (const id of readdirSync(I).sort()) {
  try {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, ...p, area: p.W * p.H });
  } catch { puzzles.push({ id, W: 1, H: 1, rows: [[]], cols: [[]], area: 1 }); }
}
// Solve smallest first so easy puzzles bank their points; share one global
// work budget (line-DP units) across the set, weighted by area, so the
// whole run stays well inside the 60-second wall even if every attempt
// fails. Unspent budget from solved puzzles flows to the remaining ones.
const GLOBAL_BUDGET = 400000;
let spent = 0;
const order = [...puzzles].sort((a, b) => a.area - b.area);
for (let i = 0; i < order.length; i++) {
  const p = order[i];
  const remainingWeight = order.slice(i).reduce((s, q) => s + q.area, 0);
  const share = Math.floor((GLOBAL_BUDGET - spent) * p.area / remainingWeight);
  const cap = p.area > 2600 ? 90000 : p.area > 900 ? 45000 : 15000;
  const budget = Math.max(6000, Math.min(cap, share));
  const solver = new Solver(p.W, p.H, p.rows, p.cols);
  solver.probeK = p.area > 1600 ? 20 : 28;
  solver.solve(budget);
  spent += solver.work;
  p.rowsOut = solver.answerRows();
}
for (const p of puzzles) {
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), p.rowsOut.join('\n') + '\n');
}
