/**
 * Streamable HTTP MCP endpoint for a Wherebase / LOCI Cloud project.
 *
 *   POST|GET|DELETE|OPTIONS  /p/<ref>/mcp
 *
 * Speaks JSON-RPC 2.0 (MCP 2025-03-26 / 2025-06-18) with the same ten tools as
 * local `loci-mcp`. Reads and writes go to the project's `default` space, the
 * same store the Python SDK compatibility layer uses. Authenticate with
 * `Authorization: Bearer loci_sk_…` (read+write) or `loci_pk_…` (read-only).
 */

import { authenticate, canRead, canWrite, principalKey } from "./auth";
import { DEFAULT_SPACE, defaultSpace, sdkLabel, validateSdkInsert } from "./compat";
import { recordUsage, spaceStub } from "./control";
import type { Env, Principal, QueryHit, QueryResult, QuerySpec, SpaceMeta } from "./types";
import { DEFAULT_EPOCH_MS } from "./types";
import { MAX_QUERY_LIMIT, validateVector } from "./validate";
import { HttpError } from "./util";

export const MCP_SERVER_NAME = "wherebase-loci";
export const MCP_SERVER_VERSION = "0.5.0";
const DEFAULT_SCENE = "default";
const HALF_LIFE_MS = 3_600_000;
const DIFF_GRID = 16;
const DIFF_LIMIT = 1000;
const MAX_BODY = 512 * 1024;

const PARSE_ERROR = -32700;
const INVALID_REQUEST = -32600;
const METHOD_NOT_FOUND = -32601;
const INVALID_PARAMS = -32602;
const INTERNAL_ERROR = -32603;

const SUPPORTED_PROTOCOL_VERSIONS = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"] as const;
const LATEST_PROTOCOL_VERSION = "2025-11-25";

const WRITE_TOOLS = new Set(["remember", "loci_observe"]);

const CORS_HEADERS: Record<string, string> = {
  "access-control-allow-origin": "*",
  "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
  "access-control-allow-headers":
    "Authorization, Content-Type, Accept, MCP-Protocol-Version, Mcp-Session-Id, Last-Event-ID",
  "access-control-expose-headers": "Mcp-Session-Id, MCP-Protocol-Version",
  "access-control-max-age": "86400",
};

const INSTRUCTIONS =
  "Spatial memory backed by LOCI on Wherebase. Use `loci_observe` to store observations at (x, y, z, t) " +
  "with an embedding, `loci_novelty` to score how unfamiliar an observation is in space/time, " +
  "`loci_recall` to retrieve observations near a position and time window, `loci_diff` to detect which " +
  "3D cells changed between t1 and t2, and `loci_stats` to inspect store size. Legacy tools `remember`, " +
  "`recall`, `novelty`, `trajectory`, and `memory_stats` remain available. A publishable key (`loci_pk_`) " +
  "can call read tools; writes need the secret key (`loci_sk_`).";

type JsonRpcId = string | number | null;
type ToolArgs = Record<string, unknown>;

interface ToolSpec {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
}

const coord = (axis: string, nullable = false) => ({
  type: nullable ? ["number", "null"] : "number",
  minimum: 0,
  maximum: 1,
  description: `Normalized ${axis} coordinate in [0.0, 1.0].`,
});
const ms = (description: string, nullable = false) => ({
  type: nullable ? ["integer", "null"] : "integer",
  minimum: 0,
  description,
});
const vec = (description: string, nullable = false) => ({
  type: nullable ? ["array", "null"] : "array",
  items: { type: "number" },
  description,
});

/** Same names, descriptions and JSON schemas as `loci.mcp.server.TOOL_SPECS`. */
export const MCP_TOOLS: ToolSpec[] = [
  {
    name: "remember",
    description:
      "Store an observation in spatial memory (legacy API). Saves an embedding vector with normalized (x, y, z) position and Unix timestamp in milliseconds.",
    inputSchema: {
      type: "object",
      properties: {
        vector: vec("Observation embedding. Dimension is fixed by the first write to this project."),
        x: coord("x"),
        y: coord("y"),
        z: coord("z"),
        timestamp_ms: ms("Unix timestamp in milliseconds (defaults to current time).", true),
        scene_id: { type: ["string", "null"], description: "Scene/episode identifier (defaults to \"default\")." },
        metadata: { type: ["object", "null"], description: "Optional JSON-serializable metadata object." },
      },
      required: ["vector", "x", "y", "z"],
      additionalProperties: false,
    },
  },
  {
    name: "recall",
    description:
      "Recall stored observations by similarity, place, time, or any combination (legacy API). Returns a list of observations.",
    inputSchema: {
      type: "object",
      properties: {
        vector: vec("Optional query embedding.", true),
        x: coord("x", true),
        y: coord("y", true),
        z: coord("z", true),
        radius: { type: "number", exclusiveMinimum: 0, default: 0.1, description: "Half-width of the spatial search box (default 0.1)." },
        time_start_ms: ms("Optional inclusive start Unix timestamp in milliseconds.", true),
        time_end_ms: ms("Optional inclusive end Unix timestamp in milliseconds.", true),
        scene_id: { type: ["string", "null"], description: "Optional scene/episode filter." },
        limit: { type: "integer", minimum: 1, default: 5, description: "Maximum number of observations to return (default 5)." },
      },
      required: [],
      additionalProperties: false,
    },
  },
  {
    name: "novelty",
    description:
      "Score how novel an observation embedding is in [0, 1] compared to memory (legacy API). Optionally restrict comparison to a position (radius 0.3).",
    inputSchema: {
      type: "object",
      properties: {
        vector: vec("Observation embedding."),
        x: coord("x", true),
        y: coord("y", true),
        z: coord("z", true),
      },
      required: ["vector"],
      additionalProperties: false,
    },
  },
  {
    name: "trajectory",
    description:
      "Walk the chronologically ordered sequence of observations in the same scene around a remembered state id (legacy API).",
    inputSchema: {
      type: "object",
      properties: {
        state_id: { type: "string", description: "Identifier of the anchor state returned by remember/recall." },
        steps_back: { type: "integer", minimum: 0, default: 20, description: "Maximum number of preceding states to include (default 20)." },
        steps_forward: { type: "integer", minimum: 0, default: 20, description: "Maximum number of following states to include (default 20)." },
      },
      required: ["state_id"],
      additionalProperties: false,
    },
  },
  {
    name: "memory_stats",
    description: "Describe backend mode, embedding dimensionality, epoch size, total_states, and oldest/newest timestamps (legacy API).",
    inputSchema: { type: "object", properties: {}, required: [], additionalProperties: false },
  },
  {
    name: "loci_observe",
    description:
      "Store a 4D observation at normalized position (x, y, z) and Unix timestamp t (ms) with an embedding vector and optional JSON metadata.",
    inputSchema: {
      type: "object",
      properties: {
        x: coord("x"),
        y: coord("y"),
        z: coord("z"),
        t: ms("Unix timestamp in milliseconds (defaults to current time when omitted/null).", true),
        embedding: vec("Observation embedding. Dimension is fixed by the first write to this project."),
        metadata: { type: ["object", "null"], description: "Optional JSON-serializable metadata object (no NaN/Inf)." },
      },
      required: ["x", "y", "z", "embedding"],
      additionalProperties: false,
    },
  },
  {
    name: "loci_novelty",
    description:
      "Score how novel an observation is near (x, y, z) within radius (default 0.3), optionally restricting history to timestamps in [0, t]. Returns novelty in [0, 1].",
    inputSchema: {
      type: "object",
      properties: {
        x: coord("x"),
        y: coord("y"),
        z: coord("z"),
        t: ms("Optional causal cutoff Unix timestamp in milliseconds.", true),
        embedding: vec("Observation embedding."),
        radius: { type: "number", exclusiveMinimum: 0, default: 0.3, description: "Spatial search radius around (x, y, z) (default 0.3)." },
      },
      required: ["x", "y", "z", "embedding"],
      additionalProperties: false,
    },
  },
  {
    name: "loci_recall",
    description:
      "Recall observations near (x, y, z) within radius (default 0.1) and optional time_window ({start_ms, end_ms}), ordered newest first.",
    inputSchema: {
      type: "object",
      properties: {
        x: coord("x"),
        y: coord("y"),
        z: coord("z"),
        radius: { type: "number", exclusiveMinimum: 0, default: 0.1, description: "Half-width of the spatial search box (default 0.1)." },
        time_window: {
          type: ["object", "null"],
          properties: {
            start_ms: ms("Optional inclusive start Unix timestamp in milliseconds.", true),
            end_ms: ms("Optional inclusive end Unix timestamp in milliseconds.", true),
          },
          additionalProperties: false,
          description: "Optional time range filter {start_ms, end_ms}.",
        },
        limit: { type: "integer", minimum: 1, default: 10, description: "Maximum number of observations to return (default 10)." },
      },
      required: ["x", "y", "z"],
      additionalProperties: false,
    },
  },
  {
    name: "loci_diff",
    description:
      "Compare a 16x16x16 3D grid between timestamps t1 and t2 (ms), sorted largest change first. For each cell observed in (t1, t2], reports change='changed' when 1 - cosine exceeds threshold (default 0.2) against the latest baseline at <= t1, or change='appeared' (distance=1.0, cosine_similarity=0.0, before=null) unconditionally when no baseline exists at <= t1. Cells observed at <= t1 with no observation in (t1, t2] are not marked disappeared because absence of observation is not evidence of removal.",
    inputSchema: {
      type: "object",
      properties: {
        t1: ms("Baseline Unix timestamp in milliseconds."),
        t2: ms("Comparison Unix timestamp in milliseconds (>= t1)."),
        threshold: { type: "number", minimum: 0, maximum: 1, default: 0.2, description: "Minimum cosine distance (1 - cosine) to report (default 0.2)." },
      },
      required: ["t1", "t2"],
      additionalProperties: false,
    },
  },
  {
    name: "loci_stats",
    description:
      "Return store statistics including backend config, state_count, query_count, p50_query_latency_ms over the last 1000 query calls, and 4D bounding_box.",
    inputSchema: { type: "object", properties: {}, required: [], additionalProperties: false },
  },
];

const TOOLS_BY_NAME = new Map(MCP_TOOLS.map((t) => [t.name, t]));

class ToolFailure extends Error {}

function fail(message: string): never {
  throw new ToolFailure(message);
}

function cors(extra: HeadersInit = {}): Headers {
  const h = new Headers(CORS_HEADERS);
  new Headers(extra).forEach((v, k) => h.set(k, v));
  return h;
}

function mcpJson(body: unknown, status: number, extra: HeadersInit = {}): Response {
  const headers = cors(extra);
  headers.set("content-type", "application/json");
  return new Response(JSON.stringify(body), { status, headers });
}

function empty(status: number, extra: HeadersInit = {}): Response {
  return new Response(null, { status, headers: cors(extra) });
}

function rpcResult(id: JsonRpcId, result: unknown) {
  return { jsonrpc: "2.0" as const, id, result };
}

function rpcError(id: JsonRpcId, code: number, message: string) {
  return { jsonrpc: "2.0" as const, id, error: { code, message } };
}

function isValidId(value: unknown): value is JsonRpcId {
  if (value === null || typeof value === "string") return true;
  return typeof value === "number" && Number.isFinite(value);
}

function toolOk(result: unknown) {
  const text = JSON.stringify(result);
  const out: Record<string, unknown> = { content: [{ type: "text", text }], isError: false };
  if (result !== null && typeof result === "object" && !Array.isArray(result)) out.structuredContent = result;
  return out;
}

function toolErr(message: string) {
  const payload = { error: message };
  return {
    content: [{ type: "text", text: JSON.stringify(payload) }],
    structuredContent: payload,
    isError: true,
  };
}

function asObject(v: unknown, name: string): ToolArgs {
  if (typeof v !== "object" || v === null || Array.isArray(v)) fail(`${name} must be an object`);
  return v as ToolArgs;
}

function finiteNum(v: unknown, name: string): number {
  if (typeof v !== "number" || !Number.isFinite(v)) fail(`${name} must be a finite number`);
  return v;
}

function coordVal(v: unknown, name: string): number {
  const n = finiteNum(v, name);
  if (n < 0 || n > 1) fail(`${name} must be in [0.0, 1.0], got ${n}.`);
  return n;
}

function optCoord(v: unknown, name: string): number | null {
  if (v === undefined || v === null) return null;
  return coordVal(v, name);
}

function intMs(v: unknown, name: string, allowNull: boolean): number | null {
  if (v === undefined || v === null) {
    if (allowNull) return null;
    fail(`${name} is required.`);
  }
  if (!Number.isSafeInteger(v) || (v as number) < 0) fail(`${name} must be a non-negative integer`);
  return v as number;
}

function positive(v: unknown, name: string, def: number): number {
  if (v === undefined || v === null) return def;
  const n = finiteNum(v, name);
  if (n <= 0) fail(`${name} must be positive, got ${n}.`);
  return n;
}

function posInt(v: unknown, name: string, def: number, max: number): number {
  if (v === undefined || v === null) return def;
  if (!Number.isSafeInteger(v) || (v as number) < 1 || (v as number) > max) fail(`${name} must be an integer in [1, ${max}]`);
  return v as number;
}

function nonNegInt(v: unknown, name: string, def: number, max: number): number {
  if (v === undefined || v === null) return def;
  if (!Number.isSafeInteger(v) || (v as number) < 0 || (v as number) > max) fail(`${name} must be an integer in [0, ${max}]`);
  return v as number;
}

function embedding(v: unknown, name: string): number[] {
  try {
    return validateVector(v, name);
  } catch (e) {
    fail(e instanceof HttpError ? e.detail : `${name} is invalid`);
  }
}

function metadataOf(v: unknown): Record<string, unknown> {
  if (v === undefined || v === null) return {};
  if (typeof v !== "object" || Array.isArray(v)) fail("metadata must be a JSON object");
  return v as Record<string, unknown>;
}

function sceneOf(v: unknown, fallback: string | null): string | null {
  if (v === undefined || v === null) return fallback;
  if (typeof v !== "string" || v.length < 1 || v.length > 256) fail("scene_id must be 1-256 characters");
  return v;
}

function cosine(a: number[], b: number[]): number {
  if (!a.length || a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  if (na <= 0 || nb <= 0) return 0;
  return Math.max(0, Math.min(1, dot / (Math.sqrt(na) * Math.sqrt(nb))));
}

function boundsAround(x: number, y: number, z: number, radius: number) {
  return {
    lo: [Math.max(0, x - radius), Math.max(0, y - radius), Math.max(0, z - radius)] as [number, number, number],
    hi: [Math.min(1, x + radius), Math.min(1, y + radius), Math.min(1, z + radius)] as [number, number, number],
  };
}

function hitDict(h: QueryHit, score: number | null) {
  return {
    id: h.obs.id,
    x: h.obs.x,
    y: h.obs.y,
    z: h.obs.z,
    timestamp_ms: h.obs.t,
    scene_id: h.sdk.scene_id ?? "",
    score,
    metadata: h.obs.metadata,
  };
}

function diffSummary(h: QueryHit) {
  return {
    id: h.obs.id,
    x: h.obs.x,
    y: h.obs.y,
    z: h.obs.z,
    timestamp_ms: h.obs.t,
    scene_id: h.sdk.scene_id ?? "",
    metadata: h.obs.metadata,
  };
}

function cellIndex(x: number, y: number, z: number): [number, number, number] {
  const side = DIFF_GRID;
  return [
    Math.min(side - 1, Math.max(0, Math.floor(x * side))),
    Math.min(side - 1, Math.max(0, Math.floor(y * side))),
    Math.min(side - 1, Math.max(0, Math.floor(z * side))),
  ];
}

function cellBounds(cell: [number, number, number]) {
  const [ix, iy, iz] = cell;
  const s = DIFF_GRID;
  return {
    x_min: ix / s, x_max: (ix + 1) / s,
    y_min: iy / s, y_max: (iy + 1) / s,
    z_min: iz / s, z_max: (iz + 1) / s,
  };
}

function spec(partial: Partial<QuerySpec> & Pick<QuerySpec, "limit">): QuerySpec {
  return {
    region: partial.region ?? null,
    timeStart: partial.timeStart ?? null,
    timeEnd: partial.timeEnd ?? null,
    labels: null,
    room: null,
    minConfidence: null,
    vector: partial.vector ?? null,
    halfLifeMs: partial.halfLifeMs ?? (partial.vector ? HALF_LIFE_MS : 0),
    limit: partial.limit,
    includeEmbedding: partial.includeEmbedding ?? true,
    scenes: partial.scenes ?? null,
    scales: null,
    epochs: null,
  };
}

interface Store {
  env: Env;
  ctx: ExecutionContext;
  ref: string;
  p: Principal;
  meta: SpaceMeta | null;
}

async function loadMeta(store: Store, create: boolean): Promise<SpaceMeta | null> {
  if (store.meta) return store.meta;
  store.meta = await defaultSpace(store.env, store.ref, create);
  return store.meta;
}

async function queryHits(store: Store, q: QuerySpec): Promise<QueryResult> {
  const meta = await loadMeta(store, false);
  if (!meta) return { hits: [], truncated: false };
  const stub = await spaceStub(store.env, store.ref, DEFAULT_SPACE);
  if (q.vector) {
    const res = (await stub.sdkQuery(meta, q)) as QueryResult | { error: string };
    if ("error" in res) fail(res.error);
    return res;
  }
  return (await stub.query(meta, q)) as QueryResult;
}

async function insertState(store: Store, body: Record<string, unknown>) {
  if (!canWrite(store.p, DEFAULT_SPACE)) throw new HttpError(403, "not allowed to write to this project", "forbidden");
  if (store.env.WRITE_LIMITER) {
    const { success } = await store.env.WRITE_LIMITER.limit({ key: `${store.ref}:${principalKey(store.p)}` });
    if (!success) throw new HttpError(429, "write rate limit exceeded", "rate_limited");
  }
  let state;
  try {
    state = validateSdkInsert(body);
  } catch (e) {
    fail(e instanceof HttpError ? e.detail : "invalid observation");
  }
  const meta = await loadMeta(store, store.p.kind === "secret");
  if (!meta) throw new HttpError(404, `space ${DEFAULT_SPACE} not found`, "not_found");
  const stub = await spaceStub(store.env, store.ref, DEFAULT_SPACE);
  const res = (await stub.insertState(meta, state, sdkLabel(state.metadata), store.p.kind === "device" ? store.p.deviceId : null)) as
    | { id: string; rev: number }
    | { error: string };
  if ("error" in res) fail(res.error);
  store.ctx.waitUntil(recordUsage(store.env, store.ref, 1));
  store.env.USAGE?.writeDataPoint({ indexes: [store.ref], blobs: ["write", DEFAULT_SPACE], doubles: [1, 0] });
  return { id: res.id, state, epochMs: meta.epoch_ms };
}

async function enforceQueryLimit(store: Store) {
  if (!canRead(store.p, DEFAULT_SPACE)) throw new HttpError(403, "not allowed to read this project", "forbidden");
  if (store.env.QUERY_LIMITER) {
    const { success } = await store.env.QUERY_LIMITER.limit({ key: `${store.ref}:${principalKey(store.p)}` });
    if (!success) throw new HttpError(429, "query rate limit exceeded", "rate_limited");
  }
  store.ctx.waitUntil(recordUsage(store.env, store.ref, 0));
}

function timeWindow(start: number | null, end: number | null): { start: number; end: number } | null {
  if (start === null && end === null) return null;
  const s = start ?? 0;
  const e = end ?? Date.now();
  if (e < s) fail(`time window is empty: time_end_ms (${e}) < time_start_ms (${s}).`);
  return { start: s, end: e };
}

async function runTool(store: Store, name: string, args: ToolArgs): Promise<unknown> {
  if (WRITE_TOOLS.has(name) && !canWrite(store.p, DEFAULT_SPACE)) {
    throw new HttpError(403, "this tool needs a secret key", "forbidden");
  }

  if (name === "remember" || name === "loci_observe") {
    const vector = embedding(name === "remember" ? args.vector : args.embedding, name === "remember" ? "vector" : "embedding");
    const ts = name === "remember" ? intMs(args.timestamp_ms, "timestamp_ms", true) : intMs(args.t, "t", true);
    const timestamp_ms = ts ?? Date.now();
    const scene_id = name === "remember" ? (sceneOf(args.scene_id, DEFAULT_SCENE) as string) : DEFAULT_SCENE;
    const written = await insertState(store, {
      x: coordVal(args.x, "x"),
      y: coordVal(args.y, "y"),
      z: coordVal(args.z, "z"),
      timestamp_ms,
      vector,
      scene_id,
      metadata: metadataOf(args.metadata),
    });
    const epoch = Math.floor(timestamp_ms / written.epochMs);
    if (name === "remember") return { id: written.id, epoch };
    return {
      id: written.id,
      epoch,
      x: written.state.x,
      y: written.state.y,
      z: written.state.z,
      timestamp_ms,
      scene_id,
      metadata: written.state.metadata,
    };
  }

  await enforceQueryLimit(store);

  if (name === "recall") {
    const x = optCoord(args.x, "x");
    const y = optCoord(args.y, "y");
    const z = optCoord(args.z, "z");
    const given = [x, y, z].filter((v) => v !== null).length;
    if (given !== 0 && given !== 3) fail("provide all of x, y, z together, or none of them.");
    const radius = positive(args.radius, "radius", 0.1);
    const start = intMs(args.time_start_ms, "time_start_ms", true);
    const end = intMs(args.time_end_ms, "time_end_ms", true);
    const window = timeWindow(start, end);
    const vector = args.vector === undefined || args.vector === null ? null : embedding(args.vector, "vector");
    if (vector === null && given === 0 && window === null) {
      fail("provide at least one of: a query vector, a position (x, y, z), or a time window (time_start_ms / time_end_ms).");
    }
    const limit = posInt(args.limit, "limit", 5, MAX_QUERY_LIMIT);
    const scene = sceneOf(args.scene_id, null);
    const region = given === 3 ? boundsAround(x as number, y as number, z as number, radius) : null;
    const res = await queryHits(store, spec({
      region,
      timeStart: window?.start ?? null,
      timeEnd: window?.end ?? null,
      vector,
      limit,
      scenes: scene ? [scene] : null,
      includeEmbedding: true,
    }));
    if (vector) return res.hits.map((h) => hitDict(h, h.similarity));
    return [...res.hits].sort((a, b) => b.obs.t - a.obs.t).slice(0, limit).map((h) => hitDict(h, null));
  }

  if (name === "novelty") {
    const vector = embedding(args.vector, "vector");
    const x = optCoord(args.x, "x");
    const y = optCoord(args.y, "y");
    const z = optCoord(args.z, "z");
    const given = [x, y, z].filter((v) => v !== null).length;
    if (given !== 0 && given !== 3) fail("provide all of x, y, z together, or none of them.");
    const region = given === 3 ? boundsAround(x as number, y as number, z as number, 0.3) : null;
    const res = await queryHits(store, spec({ region, vector, limit: 3, halfLifeMs: 0, includeEmbedding: true }));
    const nearest = res.hits.map((h) => hitDict(h, cosine(vector, h.embedding ?? [])));
    const best = nearest.reduce((m, n) => Math.max(m, n.score ?? 0), 0);
    return { novelty: 1 - best, best_cosine: best, nearest };
  }

  if (name === "trajectory") {
    if (typeof args.state_id !== "string" || args.state_id.length < 1 || args.state_id.length > 256) fail("state_id must be 1-256 characters");
    const back = nonNegInt(args.steps_back, "steps_back", 20, 1000);
    const forward = nonNegInt(args.steps_forward, "steps_forward", 20, 1000);
    const meta = await loadMeta(store, false);
    const hits = meta
      ? ((await (await spaceStub(store.env, store.ref, DEFAULT_SPACE)).trajectory(args.state_id, back, forward, false)) as QueryHit[])
      : [];
    if (!hits.length) fail(`no remembered state found with id ${JSON.stringify(args.state_id)}.`);
    return hits.map((h) => ({ id: h.obs.id, x: h.obs.x, y: h.obs.y, z: h.obs.z, timestamp_ms: h.obs.t }));
  }

  if (name === "memory_stats" || name === "loci_stats") {
    const meta = await loadMeta(store, false);
    const epoch = meta?.epoch_ms ?? DEFAULT_EPOCH_MS;
    if (!meta) {
      if (name === "memory_stats") {
        return {
          mode: "cloud", vector_size: null, distance: "cosine", epoch_size_ms: epoch, default_scene_id: DEFAULT_SCENE,
          total_states: 0, oldest_timestamp_ms: null, newest_timestamp_ms: null,
        };
      }
      return {
        mode: "cloud", vector_size: null, distance: "cosine", epoch_size_ms: epoch, default_scene_id: DEFAULT_SCENE,
        state_count: 0, query_count: 0, p50_query_latency_ms: null, bounding_box: null,
      };
    }
    const stub = await spaceStub(store.env, store.ref, DEFAULT_SPACE);
    const stats = await stub.stats();
    const sample = (await stub.query(meta, spec({ limit: Math.min(DIFF_LIMIT, Math.max(1, stats.observations || 1)), includeEmbedding: true }))) as QueryResult;
    const dim = sample.hits.find((h) => h.embedding)?.embedding?.length ?? null;
    if (name === "memory_stats") {
      let oldest: number | null = null;
      let newest: number | null = stats.newest;
      if (stats.observations > 0 && stats.observations <= DIFF_LIMIT) {
        for (const h of sample.hits) {
          oldest = oldest === null ? h.obs.t : Math.min(oldest, h.obs.t);
          newest = newest === null ? h.obs.t : Math.max(newest, h.obs.t);
        }
      }
      return {
        mode: "cloud",
        vector_size: dim,
        distance: "cosine",
        epoch_size_ms: epoch,
        default_scene_id: DEFAULT_SCENE,
        total_states: stats.observations,
        oldest_timestamp_ms: oldest,
        newest_timestamp_ms: newest,
      };
    }
    let bounding_box: Record<string, number> | null = null;
    if (stats.observations > 0 && stats.observations <= DIFF_LIMIT && sample.hits.length) {
      bounding_box = {
        x_min: Math.min(...sample.hits.map((h) => h.obs.x)),
        x_max: Math.max(...sample.hits.map((h) => h.obs.x)),
        y_min: Math.min(...sample.hits.map((h) => h.obs.y)),
        y_max: Math.max(...sample.hits.map((h) => h.obs.y)),
        z_min: Math.min(...sample.hits.map((h) => h.obs.z)),
        z_max: Math.max(...sample.hits.map((h) => h.obs.z)),
        t_min_ms: Math.min(...sample.hits.map((h) => h.obs.t)),
        t_max_ms: Math.max(...sample.hits.map((h) => h.obs.t)),
      };
    }
    return {
      mode: "cloud",
      vector_size: dim,
      distance: "cosine",
      epoch_size_ms: epoch,
      default_scene_id: DEFAULT_SCENE,
      state_count: stats.observations,
      query_count: 0,
      p50_query_latency_ms: null,
      bounding_box,
    };
  }

  if (name === "loci_novelty") {
    const x = coordVal(args.x, "x");
    const y = coordVal(args.y, "y");
    const z = coordVal(args.z, "z");
    const ts = intMs(args.t, "t", true);
    const vector = embedding(args.embedding, "embedding");
    const radius = positive(args.radius, "radius", 0.3);
    const res = await queryHits(store, spec({
      region: boundsAround(x, y, z, radius),
      timeStart: ts === null ? null : 0,
      timeEnd: ts,
      vector,
      limit: 3,
      halfLifeMs: 0,
      includeEmbedding: true,
    }));
    const nearest = res.hits.map((h) => hitDict(h, cosine(vector, h.embedding ?? [])));
    const best = nearest.reduce((m, n) => Math.max(m, n.score ?? 0), 0);
    return { novelty: 1 - best, best_cosine: best, radius, timestamp_ms: ts, nearest };
  }

  if (name === "loci_recall") {
    const x = coordVal(args.x, "x");
    const y = coordVal(args.y, "y");
    const z = coordVal(args.z, "z");
    const radius = positive(args.radius, "radius", 0.1);
    const limit = posInt(args.limit, "limit", 10, MAX_QUERY_LIMIT);
    let window: { start: number; end: number } | null = null;
    if (args.time_window !== undefined && args.time_window !== null) {
      const tw = asObject(args.time_window, "time_window");
      window = timeWindow(intMs(tw.start_ms, "start_ms", true), intMs(tw.end_ms, "end_ms", true));
    }
    const res = await queryHits(store, spec({
      region: boundsAround(x, y, z, radius),
      timeStart: window?.start ?? null,
      timeEnd: window?.end ?? null,
      vector: null,
      limit,
      includeEmbedding: false,
    }));
    const results = [...res.hits].sort((a, b) => b.obs.t - a.obs.t).slice(0, limit).map((h) => hitDict(h, null));
    return {
      results,
      count: results.length,
      query: {
        x, y, z, radius,
        time_window: window ? { start_ms: window.start, end_ms: window.end } : null,
        limit,
      },
    };
  }

  if (name === "loci_diff") {
    const t1 = intMs(args.t1, "t1", false) as number;
    const t2 = intMs(args.t2, "t2", false) as number;
    if (t2 < t1) fail(`t2 (${t2}) must be >= t1 (${t1}).`);
    const threshold = args.threshold === undefined || args.threshold === null ? 0.2 : finiteNum(args.threshold, "threshold");
    if (threshold < 0 || threshold > 1) fail(`threshold must be in [0, 1], got ${threshold}.`);
    const res = await queryHits(store, spec({
      timeStart: 0,
      timeEnd: t2,
      vector: null,
      limit: DIFF_LIMIT,
      includeEmbedding: true,
    }));
    const truncated = res.hits.length >= DIFF_LIMIT;
    const byCell = new Map<string, QueryHit[]>();
    for (const h of res.hits) {
      if (h.obs.t < 0 || h.obs.t > t2 || !h.embedding) continue;
      const cell = cellIndex(h.obs.x, h.obs.y, h.obs.z);
      const key = cell.join(",");
      const list = byCell.get(key) ?? [];
      list.push(h);
      byCell.set(key, list);
    }
    let total = 0;
    const changed: Record<string, unknown>[] = [];
    for (const [key, states] of byCell) {
      const window = states.filter((s) => s.obs.t > t1 && s.obs.t <= t2);
      if (!window.length) continue;
      total += 1;
      const cell = key.split(",").map(Number) as [number, number, number];
      const after = window.reduce((a, b) => (b.obs.t > a.obs.t || (b.obs.t === a.obs.t && b.obs.id > a.obs.id) ? b : a));
      const beforeCands = states.filter((s) => s.obs.t <= t1);
      if (!beforeCands.length) {
        changed.push({
          cell, bounds: cellBounds(cell), change: "appeared", distance: 1, cosine_similarity: 0,
          before: null, after: diffSummary(after),
        });
        continue;
      }
      const before = beforeCands.reduce((a, b) => (b.obs.t > a.obs.t || (b.obs.t === a.obs.t && b.obs.id > a.obs.id) ? b : a));
      const cos = cosine(before.embedding ?? [], after.embedding ?? []);
      const distance = 1 - cos;
      if (distance > threshold) {
        changed.push({
          cell, bounds: cellBounds(cell), change: "changed", distance, cosine_similarity: cos,
          before: diffSummary(before), after: diffSummary(after),
        });
      }
    }
    changed.sort((a, b) => {
      const d = (b.distance as number) - (a.distance as number);
      if (d) return d;
      const ac = a.cell as number[];
      const bc = b.cell as number[];
      return (ac[0]! - bc[0]!) || (ac[1]! - bc[1]!) || (ac[2]! - bc[2]!);
    });
    return {
      t1, t2, threshold, cell_resolution: DIFF_GRID, source: "fallback",
      total_cells_compared: total, changed_count: changed.length, changed_cells: changed, truncated,
    };
  }

  fail(`Unknown tool: ${name}`);
}

function checkToolArgs(spec: ToolSpec, args: ToolArgs): string | null {
  const properties = spec.inputSchema.properties;
  if (properties && typeof properties === "object") {
    const extra = Object.keys(args).filter((k) => !(k in (properties as object))).sort();
    if (extra.length) return `unexpected argument(s) for ${spec.name}: ${extra.join(", ")}.`;
  }
  const required = spec.inputSchema.required;
  if (Array.isArray(required)) {
    const missing = required.filter((k) => typeof k === "string" && !(k in args));
    if (missing.length) return `missing required argument(s) for ${spec.name}: ${missing.join(", ")}.`;
  }
  return null;
}

async function dispatch(store: Store, id: JsonRpcId, method: string, params: unknown): Promise<unknown> {
  if (method === "initialize") {
    if (params !== undefined && (typeof params !== "object" || params === null || Array.isArray(params))) {
      return rpcError(id, INVALID_PARAMS, "Invalid params: expected object");
    }
    const requested = params && typeof params === "object" ? (params as { protocolVersion?: unknown }).protocolVersion : undefined;
    const negotiated =
      typeof requested === "string" && (SUPPORTED_PROTOCOL_VERSIONS as readonly string[]).includes(requested)
        ? requested
        : LATEST_PROTOCOL_VERSION;
    return rpcResult(id, {
      protocolVersion: negotiated,
      capabilities: { tools: {} },
      serverInfo: { name: MCP_SERVER_NAME, version: MCP_SERVER_VERSION },
      instructions: INSTRUCTIONS,
    });
  }
  if (method === "ping") return rpcResult(id, {});
  if (method === "tools/list") {
    return rpcResult(id, { tools: MCP_TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })) });
  }
  if (method === "tools/call") {
    if (typeof params !== "object" || params === null || Array.isArray(params)) {
      return rpcError(id, INVALID_PARAMS, "Invalid params: expected object");
    }
    const p = params as { name?: unknown; arguments?: unknown };
    if (typeof p.name !== "string" || !p.name) return rpcError(id, INVALID_PARAMS, "Invalid params: tool name must be a string");
    const args = p.arguments === undefined ? {} : p.arguments;
    if (typeof args !== "object" || args === null || Array.isArray(args)) {
      return rpcError(id, INVALID_PARAMS, "Invalid params: tool arguments must be an object");
    }
    const tool = TOOLS_BY_NAME.get(p.name);
    if (!tool) return rpcError(id, INVALID_PARAMS, `Unknown tool: ${p.name}`);
    const argErr = checkToolArgs(tool, args as ToolArgs);
    if (argErr) return rpcResult(id, toolErr(argErr));
    try {
      return rpcResult(id, toolOk(await runTool(store, p.name, args as ToolArgs)));
    } catch (e) {
      if (e instanceof HttpError) throw e;
      if (e instanceof ToolFailure) return rpcResult(id, toolErr(e.message));
      console.error("mcp tool", p.name, e);
      return rpcResult(id, toolErr("internal error"));
    }
  }
  return rpcError(id, METHOD_NOT_FOUND, `Method not found: ${method}`);
}

function validateRpc(message: unknown): { notification: boolean; id: JsonRpcId; method: string; params: unknown } | { error: ReturnType<typeof rpcError> } {
  if (typeof message !== "object" || message === null || Array.isArray(message)) {
    return { error: rpcError(null, INVALID_REQUEST, "Invalid Request: expected JSON object") };
  }
  const m = message as Record<string, unknown>;
  const hasId = "id" in m;
  let id: JsonRpcId = null;
  if (hasId) {
    if (!isValidId(m.id)) return { error: rpcError(null, INVALID_REQUEST, "Invalid Request: invalid id type") };
    id = m.id;
  }
  if (m.jsonrpc !== "2.0") return { error: rpcError(id, INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'") };
  if (typeof m.method !== "string" || !m.method) {
    return { error: rpcError(id, INVALID_REQUEST, "Invalid Request: method must be a non-empty string") };
  }
  if ("params" in m && m.params !== undefined && (typeof m.params !== "object" || m.params === null)) {
    return { error: rpcError(id, INVALID_REQUEST, "Invalid Request: params must be an object or array") };
  }
  return { notification: !hasId, id, method: m.method, params: m.params };
}

async function handleOne(store: Store, message: unknown): Promise<{ response: unknown | null; httpError?: HttpError }> {
  const parsed = validateRpc(message);
  if ("error" in parsed) return { response: parsed.error };
  if (parsed.notification) return { response: null };
  try {
    return { response: await dispatch(store, parsed.id, parsed.method, parsed.params) };
  } catch (e) {
    if (e instanceof HttpError) return { response: rpcError(parsed.id, e.status === 403 ? -32003 : -32001, e.detail), httpError: e };
    console.error("mcp dispatch", e);
    return { response: rpcError(parsed.id, INTERNAL_ERROR, "Internal error") };
  }
}

function protocolHeaders(req: Request, sessionId: string): Record<string, string> {
  const requested = req.headers.get("mcp-protocol-version");
  const version =
    requested && (SUPPORTED_PROTOCOL_VERSIONS as readonly string[]).includes(requested) ? requested : LATEST_PROTOCOL_VERSION;
  return { "mcp-session-id": sessionId, "mcp-protocol-version": version };
}

function authFailure(e: HttpError, sessionId: string): Response {
  const extra: Record<string, string> = { "mcp-session-id": sessionId };
  if (e.status === 401) extra["www-authenticate"] = 'Bearer realm="wherebase-loci"';
  if (e.status === 429) extra["retry-after"] = "60";
  return mcpJson(
    { ...rpcError(null, e.status === 403 ? -32003 : -32001, e.detail), detail: e.detail, code: e.code },
    e.status,
    extra,
  );
}

export async function handleMcp(req: Request, env: Env, ctx: ExecutionContext, ref: string): Promise<Response> {
  const sessionId = req.headers.get("mcp-session-id") || crypto.randomUUID();
  const proto = protocolHeaders(req, sessionId);

  if (req.method === "OPTIONS") return empty(204, proto);

  const versionHeader = req.headers.get("mcp-protocol-version");
  if (versionHeader && !(SUPPORTED_PROTOCOL_VERSIONS as readonly string[]).includes(versionHeader)) {
    return mcpJson({ detail: `unsupported MCP-Protocol-Version ${versionHeader}`, code: "invalid" }, 400, proto);
  }

  let principal: Principal;
  try {
    principal = await authenticate(env, req, ref);
  } catch (e) {
    if (e instanceof HttpError) return authFailure(e, sessionId);
    throw e;
  }

  if (req.method === "GET") {
    // Spec: a server that does not offer a standalone SSE stream returns 405.
    return empty(405, { ...proto, allow: "POST, DELETE, OPTIONS" });
  }
  if (req.method === "DELETE") return empty(200, proto);
  if (req.method !== "POST") return empty(405, { ...proto, allow: "POST, GET, DELETE, OPTIONS" });

  const len = Number(req.headers.get("content-length") ?? "0");
  if (len > MAX_BODY) return mcpJson({ detail: `body exceeds ${MAX_BODY} bytes`, code: "too_large" }, 413, proto);
  const text = await req.text();
  if (text.length > MAX_BODY) return mcpJson({ detail: `body exceeds ${MAX_BODY} bytes`, code: "too_large" }, 413, proto);

  let payload: unknown;
  try {
    payload = JSON.parse(text);
  } catch {
    return mcpJson(rpcError(null, PARSE_ERROR, "Parse error: invalid JSON"), 400, proto);
  }

  const store: Store = { env, ctx, ref, p: principal, meta: null };
  const batch = Array.isArray(payload);
  const messages: unknown[] = Array.isArray(payload) ? payload : [payload];
  if (batch && messages.length === 0) {
    return mcpJson(rpcError(null, INVALID_REQUEST, "Invalid Request: empty batch"), 400, proto);
  }

  const responses: unknown[] = [];
  let httpError: HttpError | undefined;
  for (const message of messages) {
    const { response, httpError: err } = await handleOne(store, message);
    if (err && !httpError) httpError = err;
    if (response !== null) responses.push(response);
  }

  if (httpError) return authFailure(httpError, sessionId);
  if (responses.length === 0) return empty(202, proto);
  return mcpJson(batch ? responses : responses[0], 200, proto);
}
