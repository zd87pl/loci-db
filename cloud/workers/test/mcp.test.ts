import { exports } from "cloudflare:workers";
import { beforeAll, describe, expect, it } from "vitest";
import { newProject, type Json } from "./helpers";

const BASE = "http://loci.test";
const V = [1, 0, 0, 0];
const ORTHO = [0, 1, 0, 0];

let P: Awaited<ReturnType<typeof newProject>>;
let path = "";

async function mcp(
  method: string,
  opts: { token?: string; body?: unknown; raw?: string; headers?: Record<string, string> } = {},
): Promise<{ status: number; headers: Headers; body: unknown; text: string }> {
  const headers: Record<string, string> = { accept: "application/json, text/event-stream", ...(opts.headers ?? {}) };
  if (opts.token) headers.authorization = `Bearer ${opts.token}`;
  if (opts.body !== undefined || opts.raw !== undefined) headers["content-type"] = "application/json";
  const res = await exports.default.fetch(new Request(`${BASE}${path}`, {
    method,
    headers,
    body: opts.raw !== undefined ? opts.raw : opts.body === undefined ? undefined : JSON.stringify(opts.body),
  }));
  const text = await res.text();
  let body: unknown = null;
  if (text) {
    try { body = JSON.parse(text); } catch { body = text; }
  }
  return { status: res.status, headers: res.headers, body, text };
}

const rpc = (method: string, params?: unknown, id: number | string = 1) => ({ jsonrpc: "2.0", id, method, ...(params === undefined ? {} : { params }) });

function resultOf(body: unknown): Json {
  expect(body).toMatchObject({ jsonrpc: "2.0" });
  return (body as Json).result as Json;
}

function toolPayload(body: unknown): unknown {
  const result = resultOf(body);
  expect(result.content[0].type).toBe("text");
  return JSON.parse(result.content[0].text as string);
}

beforeAll(async () => {
  P = await newProject("MCP");
  path = `${P.base}/mcp`;
});

describe("MCP Streamable HTTP transport", () => {
  it("answers CORS preflight without a credential", async () => {
    const r = await mcp("OPTIONS", { headers: { origin: "https://claude.ai", "access-control-request-method": "POST" } });
    expect(r.status).toBe(204);
    expect(r.headers.get("access-control-allow-origin")).toBe("*");
    expect(r.headers.get("access-control-allow-methods")).toMatch(/POST/);
    expect(r.headers.get("access-control-allow-headers")?.toLowerCase()).toContain("authorization");
  });

  it("rejects missing and invalid credentials with 401 JSON-RPC", async () => {
    const missing = await mcp("POST", { body: rpc("initialize", { protocolVersion: "2025-03-26" }) });
    expect(missing.status).toBe(401);
    expect(missing.body).toMatchObject({ jsonrpc: "2.0", error: { message: "missing bearer token" }, code: "unauthenticated" });
    expect(missing.headers.get("www-authenticate")).toMatch(/Bearer/);
    expect(missing.headers.get("access-control-allow-origin")).toBe("*");

    const bad = await mcp("POST", { token: "garbage", body: rpc("ping") });
    expect(bad.status).toBe(401);
  });

  it("initializes, accepts the initialized notification, and pings", async () => {
    const init = await mcp("POST", {
      token: P.pk,
      body: rpc("initialize", { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "test", version: "0" } }),
    });
    expect(init.status).toBe(200);
    expect(init.headers.get("content-type")).toMatch(/application\/json/);
    expect(init.headers.get("mcp-session-id")).toBeTruthy();
    expect(resultOf(init.body)).toMatchObject({
      protocolVersion: "2025-06-18",
      capabilities: { tools: {} },
      serverInfo: { name: "wherebase-loci", version: "0.5.0" },
    });

    const note = await mcp("POST", { token: P.pk, body: { jsonrpc: "2.0", method: "notifications/initialized" } });
    expect(note.status).toBe(202);
    expect(note.text).toBe("");

    const ping = await mcp("POST", { token: P.sk, body: rpc("ping") });
    expect(ping.status).toBe(200);
    expect(resultOf(ping.body)).toEqual({});
  });

  it("lists the same ten tools as local loci-mcp", async () => {
    const r = await mcp("POST", { token: P.pk, body: rpc("tools/list") });
    expect(r.status).toBe(200);
    const names = resultOf(r.body).tools.map((t: Json) => t.name);
    expect(names).toEqual([
      "remember", "recall", "novelty", "trajectory", "memory_stats",
      "loci_observe", "loci_novelty", "loci_recall", "loci_diff", "loci_stats",
    ]);
    const observe = resultOf(r.body).tools.find((t: Json) => t.name === "loci_observe");
    expect(observe.inputSchema.required).toEqual(["x", "y", "z", "embedding"]);
  });

  it("returns 405 for GET (no standalone SSE) and 200 for DELETE", async () => {
    const get = await mcp("GET", { token: P.pk });
    expect(get.status).toBe(405);
    expect(get.headers.get("allow")).toMatch(/POST/);
    expect(get.headers.get("access-control-allow-origin")).toBe("*");
    expect((await mcp("DELETE", { token: P.pk })).status).toBe(200);
  });
});

describe("MCP tools/call", () => {
  it("lets a secret key write and a publishable key read", async () => {
    const wrote = await mcp("POST", {
      token: P.sk,
      body: rpc("tools/call", {
        name: "loci_observe",
        arguments: { x: 0.2, y: 0.3, z: 0, t: 1_700_000_000_000, embedding: V, metadata: { station: "A" } },
      }),
    });
    expect(wrote.status).toBe(200);
    const obs = toolPayload(wrote.body) as Json;
    expect(obs.id).toMatch(/^[0-9a-f-]{36}$/);
    expect(obs).toMatchObject({ x: 0.2, y: 0.3, z: 0, timestamp_ms: 1_700_000_000_000, scene_id: "default", metadata: { station: "A" } });
    expect(resultOf(wrote.body).isError).toBe(false);
    expect(resultOf(wrote.body).structuredContent).toMatchObject({ id: obs.id });

    const recalled = await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "loci_recall", arguments: { x: 0.2, y: 0.3, z: 0, radius: 0.1, limit: 5 } }),
    });
    expect(recalled.status).toBe(200);
    const rec = toolPayload(recalled.body) as Json;
    expect(rec.count).toBe(1);
    expect(rec.results[0].id).toBe(obs.id);

    const remembered = await mcp("POST", {
      token: P.sk,
      body: rpc("tools/call", {
        name: "remember",
        arguments: { vector: ORTHO, x: 0.8, y: 0.7, z: 0, timestamp_ms: 1_700_000_060_000, metadata: { station: "B" } },
      }),
    });
    expect((toolPayload(remembered.body) as Json).id).toMatch(/^[0-9a-f-]{36}$/);
  });

  it("forbids writes with a publishable key", async () => {
    const r = await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "remember", arguments: { vector: V, x: 0.1, y: 0.1, z: 0.1 } }),
    });
    expect(r.status).toBe(403);
    expect(r.body).toMatchObject({ jsonrpc: "2.0", code: "forbidden" });
  });

  it("scores novelty, walks a trajectory, diffs the scene, and reports stats", async () => {
    const familiar = toolPayload((await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "loci_novelty", arguments: { x: 0.2, y: 0.3, z: 0, embedding: V, radius: 0.3 } }),
    })).body) as Json;
    expect(familiar.novelty).toBeCloseTo(0, 5);
    expect(familiar.best_cosine).toBeCloseTo(1, 5);

    const novel = toolPayload((await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "novelty", arguments: { vector: [0, 0, 1, 0] } }),
    })).body) as Json;
    expect(novel.novelty).toBeGreaterThan(0.9);

    const listed = toolPayload((await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "recall", arguments: { x: 0.2, y: 0.3, z: 0, radius: 0.1 } }),
    })).body) as Json[];
    expect(listed[0]?.id).toBeTruthy();

    const traj = toolPayload((await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "trajectory", arguments: { state_id: listed[0]!.id, steps_back: 5, steps_forward: 5 } }),
    })).body) as Json[];
    expect(traj.some((s) => s.id === listed[0]!.id)).toBe(true);

    await mcp("POST", {
      token: P.sk,
      body: rpc("tools/call", {
        name: "loci_observe",
        arguments: { x: 0.2, y: 0.3, z: 0, t: 1_700_000_060_000, embedding: ORTHO, metadata: { station: "A", scene: "changed" } },
      }),
    });
    const diff = toolPayload((await mcp("POST", {
      token: P.pk,
      body: rpc("tools/call", { name: "loci_diff", arguments: { t1: 1_700_000_000_000, t2: 1_700_000_060_000, threshold: 0.2 } }),
    })).body) as Json;
    expect(diff.changed_count).toBeGreaterThanOrEqual(1);
    expect(diff.changed_cells.some((c: Json) => c.change === "changed" || c.change === "appeared")).toBe(true);

    const stats = toolPayload((await mcp("POST", { token: P.pk, body: rpc("tools/call", { name: "loci_stats", arguments: {} }) })).body) as Json;
    expect(stats.mode).toBe("cloud");
    expect(stats.state_count).toBeGreaterThanOrEqual(3);
    expect(stats.bounding_box.x_min).toBeLessThanOrEqual(0.2);

    const mem = toolPayload((await mcp("POST", { token: P.pk, body: rpc("tools/call", { name: "memory_stats" }) })).body) as Json;
    expect(mem.total_states).toBe(stats.state_count);
  });

  it("returns JSON-RPC errors for unknown methods, unknown tools, and invalid params", async () => {
    const unknown = await mcp("POST", { token: P.pk, body: rpc("nope") });
    expect(unknown.status).toBe(200);
    expect(unknown.body).toMatchObject({ error: { code: -32601 } });

    const tool = await mcp("POST", { token: P.pk, body: rpc("tools/call", { name: "forget", arguments: {} }) });
    expect(tool.body).toMatchObject({ error: { code: -32602, message: "Unknown tool: forget" } });

    const params = await mcp("POST", { token: P.pk, body: rpc("tools/call", { arguments: {} }) });
    expect(params.body).toMatchObject({ error: { code: -32602 } });

    const badArgs = await mcp("POST", {
      token: P.sk,
      body: rpc("tools/call", { name: "loci_observe", arguments: { x: 0.1, y: 0.1, z: 0.1 } }),
    });
    expect(resultOf(badArgs.body).isError).toBe(true);
    expect(toolPayload(badArgs.body)).toMatchObject({ error: expect.stringMatching(/embedding/) });
  });

  it("rejects malformed JSON and handles a 2025-03-26 batch", async () => {
    const bad = await mcp("POST", { token: P.pk, raw: "{not json" });
    expect(bad.status).toBe(400);
    expect(bad.body).toMatchObject({ error: { code: -32700 } });

    const batch = await mcp("POST", {
      token: P.pk,
      body: [rpc("ping", undefined, 1), { jsonrpc: "2.0", method: "notifications/initialized" }, rpc("tools/list", undefined, 2)],
    });
    expect(batch.status).toBe(200);
    expect(Array.isArray(batch.body)).toBe(true);
    const rows = batch.body as Json[];
    expect(rows).toHaveLength(2);
    expect(rows.map((r) => r.id).sort()).toEqual([1, 2]);
  });
});
