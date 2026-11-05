/**
 * Memory that ages, as loci.temporal.consolidation and loci.temporal.retention compute it, so a space
 * ages exactly as LocalLociClient does.
 *
 * Consolidation folds each raw epoch that leaves the raw window into its coarse group's summaries:
 * per scene, groups of at most max_states_per_scene pass through, larger ones are reduced by a small
 * k-means. The k-means starts from numpy's default_rng(epoch).choice(n, k, replace=False), so
 * SeedSequence, PCG64, Floyd's sampling and the shuffle are reproduced here (checked against numpy by
 * test/consolidation.test.ts), with numpy's summation order for distances and means.
 */

export interface ConsolidationPolicy {
  raw_window_epochs: number;
  summary_epoch_ratio: number;
  max_states_per_scene: number;
}

export interface RetentionPolicy {
  max_epochs: number | null;
  max_age_ms: number | null;
}

export interface AgeingPolicy {
  consolidation: ConsolidationPolicy | null;
  retention: RetentionPolicy | null;
}

/** A raw state or an earlier summary, as consolidate_states sees it. */
export interface Member {
  x: number;
  y: number;
  z: number;
  t: number;
  vector: number[];
  scene: string;
  scale: string;
  confidence: number;
  metadata: Record<string, unknown>;
}

export interface SummaryMetadata {
  consolidated: true;
  source_count: number;
  t_min_ms: number;
  t_max_ms: number;
}

export type Summary = Omit<Member, "metadata"> & { metadata: SummaryMetadata };

const KMEANS_ITERATIONS = 8;
const ZERO_NORM_EPS = 1e-12;

// ── Epoch arithmetic (loci.temporal.consolidation / retention) ──────────────

export function coarseId(epoch: number, p: ConsolidationPolicy): number {
  return Math.floor(epoch / p.summary_epoch_ratio);
}

/** Inclusive [t_min, t_max] of a coarse group. */
export function coarseTimeRange(coarse: number, p: ConsolidationPolicy, epochMs: number): [number, number] {
  const span = p.summary_epoch_ratio * epochMs;
  return [coarse * span, coarse * span + span - 1];
}

/** Raw states with t below this have left the raw window and fold. */
export function foldCutoffMs(nowMs: number, epochMs: number, p: ConsolidationPolicy): number {
  return Math.max(0, (Math.floor(nowMs / epochMs) - p.raw_window_epochs + 1) * epochMs);
}

/** Raw states with t below this expire: the most aggressive knob, aligned down to an epoch. */
export function retentionCutoffMs(nowMs: number, epochMs: number, p: RetentionPolicy): number {
  const candidates: number[] = [];
  if (p.max_age_ms !== null) candidates.push(nowMs - p.max_age_ms);
  if (p.max_epochs !== null) candidates.push(nowMs - (p.max_epochs - 1) * epochMs);
  return Math.max(0, Math.floor(Math.max(...candidates) / epochMs) * epochMs);
}

// ── numpy's default_rng(seed) and Generator.choice(n, k, replace=False) ─────

const M32 = 0xffffffffn;
const M64 = (1n << 64n) - 1n;
const M128 = (1n << 128n) - 1n;
const PCG_MULT = (2549297995355413924n << 64n) + 4865540595714422341n;
const [INIT_A, MULT_A, INIT_B, MULT_B] = [0x43b0d7e5n, 0x931e8875n, 0x8b51f9ddn, 0x58f38dedn];
const [MIX_L, MIX_R] = [0xca01f9ddn, 0x4973f715n];

/** SeedSequence(seed).generate_state(4, uint64), as PCG64 seeds itself. */
function seedState(seed: bigint): bigint[] {
  const entropy: bigint[] = [];
  do {
    entropy.push(seed & M32);
    seed >>= 32n;
  } while (seed > 0n);
  let h = INIT_A;
  const hashmix = (v: bigint) => {
    v = (v ^ h) & M32;
    h = (h * MULT_A) & M32;
    v = (v * h) & M32;
    return v ^ (v >> 16n);
  };
  const mix = (x: bigint, y: bigint) => {
    const r = (MIX_L * x - MIX_R * y) & M32;
    return r ^ (r >> 16n);
  };
  const pool = [0, 1, 2, 3].map((i) => hashmix(entropy[i] ?? 0n));
  for (let s = 0; s < 4; s++) for (let d = 0; d < 4; d++) if (s !== d) pool[d] = mix(pool[d]!, hashmix(pool[s]!));
  for (let s = 4; s < entropy.length; s++) for (let d = 0; d < 4; d++) pool[d] = mix(pool[d]!, hashmix(entropy[s]!));
  let hc = INIT_B;
  const words: bigint[] = [];
  for (let i = 0; i < 8; i++) {
    let v = pool[i % 4]! ^ hc;
    hc = (hc * MULT_B) & M32;
    v = (v * hc) & M32;
    words.push(v ^ (v >> 16n));
  }
  return [0, 1, 2, 3].map((i) => words[2 * i]! | (words[2 * i + 1]! << 32n));
}

/** numpy's PCG64 (XSL-RR), with Generator's 32-bit buffering and Lemire bounded integers. */
export class Pcg64 {
  private state = 0n;
  private inc: bigint;
  private buffered: bigint | null = null;

  constructor(seed: number) {
    const [s0, s1, s2, s3] = seedState(BigInt(seed));
    this.inc = ((((s2! << 64n) | s3!) << 1n) | 1n) & M128;
    this.step();
    this.state = (this.state + ((s0! << 64n) | s1!)) & M128;
    this.step();
  }

  private step(): void {
    this.state = (this.state * PCG_MULT + this.inc) & M128;
  }

  next64(): bigint {
    this.step();
    const x = ((this.state >> 64n) ^ this.state) & M64;
    const rot = this.state >> 122n;
    return ((x >> rot) | (x << ((64n - rot) & 63n))) & M64;
  }

  private next32(): bigint {
    if (this.buffered !== null) {
      const v = this.buffered;
      this.buffered = null;
      return v;
    }
    const n = this.next64();
    this.buffered = n >> 32n;
    return n & M32;
  }

  /** random_bounded_uint64(off = 0, rng, use_masked = false): uniform in [0, rng]. */
  bounded(rng: number): number {
    const r = BigInt(rng);
    if (r === 0n) return 0;
    const [draw, mask, shift] = r <= M32 ? [() => this.next32(), M32, 32n] : [() => this.next64(), M64, 64n];
    if (r === mask) return Number(draw());
    const excl = r + 1n;
    let m = draw() * excl;
    if ((m & mask) < excl) {
      const threshold = (mask - r) % excl;
      while ((m & mask) < threshold) m = draw() * excl;
    }
    return Number(m >> shift);
  }

  private shuffle(data: number[], n: number, first: number): void {
    for (let i = n - 1; i >= first; i--) {
      const j = this.bounded(i);
      [data[i], data[j]] = [data[j]!, data[i]!];
    }
  }

  /** Generator.choice(n, size=k, replace=False) with the default shuffle. */
  choice(n: number, k: number): number[] {
    if (n > 10_000 && k > Math.floor(n / 50)) {
      const idx = Array.from({ length: n }, (_, i) => i);
      this.shuffle(idx, n, Math.max(n - k, 1));
      return idx.slice(n - k);
    }
    // Floyd's algorithm with numpy's open-addressing set.
    const setSize = Math.floor(1.2 * k);
    let mask = 0; // _gen_mask: the smallest 2^m - 1 >= setSize
    while (mask < setSize) mask = mask * 2 + 1;
    const set = new Array<number>(mask + 1).fill(-1);
    const out = new Array<number>(k).fill(0);
    for (let j = n - k; j < n; j++) {
      const val = this.bounded(j);
      let loc = val & mask;
      while (set[loc] !== -1 && set[loc] !== val) loc = (loc + 1) & mask;
      if (set[loc] === -1) {
        set[loc] = val;
        out[j - n + k] = val;
      } else {
        loc = j & mask;
        while (set[loc] !== -1) loc = (loc + 1) & mask;
        set[loc] = j;
        out[j - n + k] = j;
      }
    }
    this.shuffle(out, k, 1);
    return out;
  }
}

// ── numpy's summation order ─────────────────────────────────────────────────

/** numpy's pairwise sum of a contiguous float64 run (add.reduce adds it to the identity, 0). */
function pairwise(a: number[], lo: number, n: number): number {
  if (n < 8) {
    let r = 0;
    for (let i = 0; i < n; i++) r += a[lo + i]!;
    return r;
  }
  if (n <= 128) {
    const r = a.slice(lo, lo + 8);
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j]! += a[lo + i + j]!;
    let res = ((r[0]! + r[1]!) + (r[2]! + r[3]!)) + ((r[4]! + r[5]!) + (r[6]! + r[7]!));
    for (; i < n; i++) res += a[lo + i]!;
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return pairwise(a, lo, n2) + pairwise(a, lo + n2, n - n2);
}

/** np.mean of a 1-D array. */
function mean1(a: number[]): number {
  return (0 + pairwise(a, 0, a.length)) / a.length;
}

/** x[rows].mean(axis=0): column sums row by row. */
function meanRows(x: number[][], rows: number[]): number[] {
  const out = new Array<number>(x[rows[0]!]!.length).fill(0);
  for (const i of rows) x[i]!.forEach((v, j) => (out[j]! += v));
  return out.map((s) => s / rows.length);
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

// ── consolidate_states ──────────────────────────────────────────────────────

/** _kmeans_clusters: member indices per non-empty cluster, in cluster order. */
function kmeansClusters(x: number[][], k: number, rng: Pcg64): number[][] {
  const n = x.length;
  const centroids = rng.choice(n, k).sort((a, b) => a - b).map((i) => x[i]!.slice());
  let assign = new Array<number>(n).fill(0);
  for (let it = 0; it < KMEANS_ITERATIONS; it++) {
    // np.linalg.norm(x[:, None] - centroids[None], axis=2)
    const dists = x.map((row) => centroids.map((c) => Math.sqrt(pairwise(row.map((v, j) => (v - c[j]!) * (v - c[j]!)), 0, row.length))));
    assign = dists.map((d) => d.indexOf(Math.min(...d)));
    for (let c = 0; c < k; c++) {
      if (assign.includes(c)) continue;
      // Reseed the empty cluster with the farthest point whose cluster can spare it.
      const counts = new Array<number>(k).fill(0);
      for (const a of assign) counts[a]!++;
      const own = assign.map((a, i) => (counts[a]! > 1 ? dists[i]![a]! : -Infinity));
      assign[own.indexOf(Math.max(...own))] = c;
    }
    for (let c = 0; c < k; c++) {
      const members = assign.flatMap((a, i) => (a === c ? [i] : []));
      if (members.length) centroids[c] = meanRows(x, members);
    }
  }
  const clusters: number[][] = [];
  for (let c = 0; c < k; c++) {
    const members = assign.flatMap((a, i) => (a === c ? [i] : []));
    if (members.length) clusters.push(members);
  }
  return clusters;
}

/** Python truthiness of a JSON value. */
function truthy(v: unknown): boolean {
  if (typeof v === "boolean") return v;
  if (typeof v === "number") return v !== 0;
  if (typeof v === "string" || Array.isArray(v)) return v.length > 0;
  return v !== null && v !== undefined && typeof v === "object" && Object.keys(v).length > 0;
}

function summaryInt(m: Member, key: string): number | null {
  if (!truthy(m.metadata.consolidated)) return null;
  const v = m.metadata[key];
  return typeof v === "number" && Number.isInteger(v) ? v : null;
}

function sourceCount(m: Member): number {
  const n = summaryInt(m, "source_count");
  return n !== null && n > 0 ? n : 1;
}

const tMin = (m: Member) => summaryInt(m, "t_min_ms") ?? m.t;
const tMax = (m: Member) => summaryInt(m, "t_max_ms") ?? m.t;

function passthrough(m: Member): Summary {
  return {
    x: m.x, y: m.y, z: m.z, t: m.t, vector: m.vector.slice(), scene: m.scene, scale: m.scale, confidence: m.confidence,
    metadata: { consolidated: true, source_count: sourceCount(m), t_min_ms: tMin(m), t_max_ms: tMax(m) },
  };
}

function clusterSummary(members: Member[]): Summary {
  const vectors = members.map((m) => m.vector);
  let centroid = meanRows(vectors, vectors.map((_, i) => i));
  const norm = Math.sqrt(centroid.reduce((s, v) => s + v * v, 0)); // BLAS dot in numpy: equal to the last bits or so
  if (norm > ZERO_NORM_EPS) centroid = centroid.map((v) => v / norm);
  const scales = new Map<string, number>();
  for (const m of members) scales.set(m.scale, (scales.get(m.scale) ?? 0) + 1);
  let scale = members[0]!.scale; // Counter.most_common: ties go to the first seen
  for (const [s, c] of scales) if (c > scales.get(scale)!) scale = s;
  const sumT = members.reduce((s, m) => s + BigInt(m.t), 0n);
  return {
    x: clamp01(mean1(members.map((m) => m.x))),
    y: clamp01(mean1(members.map((m) => m.y))),
    z: clamp01(mean1(members.map((m) => m.z))),
    t: Math.trunc(Number(sumT) / members.length),
    vector: centroid,
    scene: members[0]!.scene,
    scale,
    confidence: clamp01(mean1(members.map((m) => m.confidence))),
    metadata: {
      consolidated: true,
      source_count: members.reduce((s, m) => s + sourceCount(m), 0),
      t_min_ms: Math.min(...members.map(tMin)),
      t_max_ms: Math.max(...members.map(tMax)),
    },
  };
}

/** Python's str ordering: by code point. */
function codePointCompare(a: string, b: string): number {
  const [ca, cb] = [Array.from(a), Array.from(b)];
  for (let i = 0; i < Math.min(ca.length, cb.length); i++) {
    const d = ca[i]!.codePointAt(0)! - cb[i]!.codePointAt(0)!;
    if (d) return d;
  }
  return ca.length - cb.length;
}

/** consolidate_states: per-scene summaries, scenes in order, each scene's by time. */
export function consolidateStates(states: Member[], p: ConsolidationPolicy, seed: number): Summary[] {
  if (!states.length) return [];
  const rng = new Pcg64(seed);
  const groups = new Map<string, Member[]>();
  for (const s of states) groups.set(s.scene, [...(groups.get(s.scene) ?? []), s]);
  const out: Summary[] = [];
  for (const scene of [...groups.keys()].sort(codePointCompare)) {
    const members = groups.get(scene)!;
    if (members.length <= p.max_states_per_scene) {
      out.push(...[...members].sort((a, b) => a.t - b.t).map(passthrough));
      continue;
    }
    const clusters = kmeansClusters(members.map((m) => m.vector), p.max_states_per_scene, rng);
    out.push(...clusters.map((idx) => clusterSummary(idx.map((i) => members[i]!))).sort((a, b) => a.t - b.t));
  }
  return out;
}
