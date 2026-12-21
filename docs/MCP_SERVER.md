# LOCI MCP Server

`loci-mcp` exposes LOCI as a **spatial memory for AI agents** over the
[Model Context Protocol](https://modelcontextprotocol.io). Any MCP client
(Claude Desktop, Claude Code, Cursor, Antigravity, Grok Bot, or your own
agent) gets ten tools with zero extra dependencies: five structured `loci_*`
tools for 4D spatiotemporal perception and diffing (`loci_observe`,
`loci_novelty`, `loci_recall`, `loci_diff`, `loci_stats`), plus the five
legacy tools (`remember`, `recall`, `novelty`, `trajectory`, `memory_stats`).

## Install

```bash
pip install loci-stdb
```

That works out of the box with no extra dependencies — the default transport
is a dependency-free stdlib JSON-RPC 2.0 stdio server.

The `mcp` extra is **optional** and only needed if you want `--transport
fastmcp` (`LOCI_MCP_TRANSPORT=fastmcp`) or `build_server()`:

```bash
pip install "loci-stdb[mcp]"
```

The `mcp` extra pulls in the official MCP Python SDK (`mcp>=1.2,<2`).

## Run

```bash
loci-mcp                      # stdlib stdio transport (default); launched by MCP clients
loci-mcp --transport fastmcp  # optional FastMCP transport (requires loci-stdb[mcp])
loci-mcp --help               # print usage and exit (nothing starts)
python -m loci.mcp            # equivalent to loci-mcp
```

The server speaks newline-delimited JSON-RPC 2.0 over stdin/stdout (logs go
strictly to stderr), so it is normally launched *by* the MCP client (see the
config snippets below), not by hand.

For a hosted remote endpoint (no local Python process), use Wherebase
Streamable HTTP at `https://api.wherebase.io/p/<project_ref>/mcp` with
`Authorization: Bearer loci_sk_…`. See [`cloud/workers/MCP.md`](../cloud/workers/MCP.md).

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LOCI_MCP_TRANSPORT` | `stdio` | Transport: `stdio` (default, zero-extra stdlib JSON-RPC 2.0) or `fastmcp` (optional, requires `loci-stdb[mcp]`). Overridden by `--transport {stdio,fastmcp}`. |
| `LOCI_MCP_MODE` | `local` | Backend: `local` (in-memory, zero infra), `qdrant` (persistent, needs a Qdrant server), or `cloud` (LOCI Cloud API). |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant URL, used in `qdrant` mode. |
| `LOCI_CLOUD_URL` | — | LOCI Cloud base URL. **Required** in `cloud` mode. |
| `LOCI_API_KEY` | — | API key. **Required** in `cloud` mode; also passed to Qdrant in `qdrant` mode if set. |
| `LOCI_VECTOR_SIZE` | `512` | Embedding dimensionality. Every `vector` / `embedding` argument must have exactly this many components. |
| `LOCI_EPOCH_SIZE_MS` | `5000` | Logical epoch width in milliseconds (consolidation granularity + Hilbert t-normalisation). |
| `LOCI_DISTANCE` | `cosine` | Distance metric: `cosine`, `dot`, or `euclidean`. |
| `LOCI_SCENE_ID` | `default` | Scene used when a tool call omits `scene_id` (and for all `loci_observe` writes). |

CLI flags: `--transport {stdio,fastmcp}` overrides `LOCI_MCP_TRANSPORT`.

Configuration and transport selection are validated at startup: `loci-mcp`
exits with a clear message on stderr (exit code 2) if `cloud` mode is missing
its URL or key, if an invalid transport is selected, or if `--transport
fastmcp` is requested without `loci-stdb[mcp]` installed.

> **Persistence caveat — read this before trusting `local` mode with
> anything important.** `local` mode keeps all memories in RAM inside the
> server process. When the MCP client restarts the server (which Claude
> Desktop does on every app restart), **everything is forgotten**. It is
> perfect for experimentation and per-session scratch memory. For durable
> memory across sessions, run Qdrant (`docker run -p 6333:6333
> qdrant/qdrant`) and set `LOCI_MCP_MODE=qdrant`.

## Client setup (`mcp.json`)

The same `mcp.json` snippet works with **Claude Desktop**
(`claude_desktop_config.json`, Settings → Developer → Edit Config), **Cursor**
(`.cursor/mcp.json`), **Claude Code** (`.mcp.json`), **Antigravity**, and
**Grok Bot**:

```json
{
  "mcpServers": {
    "loci-memory": {
      "command": "loci-mcp",
      "env": {
        "LOCI_MCP_MODE": "local",
        "LOCI_VECTOR_SIZE": "512"
      }
    }
  }
}
```

For Claude Code via CLI:

```bash
claude mcp add loci-memory --env LOCI_MCP_MODE=local -- loci-mcp
```

For a durable setup, switch the env block to
`{"LOCI_MCP_MODE": "qdrant", "QDRANT_URL": "http://localhost:6333"}`.

## Tools

All known tools return friendly `{"error": "..."}` payloads (with
`isError: true`) on invalid input or runtime errors — never tracebacks.
Positions are normalised coordinates in `[0.0, 1.0]`; timestamps are
non-negative integer Unix milliseconds. All `loci_*` tools return JSON
objects and emit `structuredContent` alongside text JSON; list-returning
legacy tools (`recall`, `trajectory`) emit the JSON array in `content[0].text`
without `structuredContent`.

### Structured 4D tools (`loci_*`)

#### `loci_observe(x, y, z, t=None, embedding=None, metadata=None)`

Record a 4D observation into the scene configured by `LOCI_SCENE_ID`
(default `"default"`).

- `x`, `y`, `z` (required, number in `[0.0, 1.0]`): normalised position.
- `t` (optional, non-negative int or `null`): Unix timestamp in milliseconds;
  defaults to current wall-clock time when omitted or `null`.
- `embedding` (required, list of finite numbers): embedding vector with length
  equal to `LOCI_VECTOR_SIZE`.
- `metadata` (optional, JSON object or `null`): arbitrary JSON-serializable
  object stored verbatim and returned on recall (`NaN`/`Inf` rejected;
  defaults to `{}`).

Example output:

```json
{
  "id": "8f3c2d1e-4b5a-4e6f-9a0b-1c2d3e4f5a6b",
  "epoch": 340000000,
  "x": 0.2,
  "y": 0.3,
  "z": 0.0,
  "timestamp_ms": 1700000000000,
  "scene_id": "default",
  "metadata": {"station": "A", "scene": "empty bay"}
}
```

#### `loci_novelty(x, y, z, t=None, embedding=None, radius=0.3)`

Score how novel an embedding is near `(x, y, z)` up to timestamp `t` (causal
cutoff when provided).

- `x`, `y`, `z` (required, number in `[0.0, 1.0]`): normalised position.
- `t` (optional, non-negative int or `null`): causal cutoff in Unix ms; when
  set, only memories in `[0, t]` are searched.
- `embedding` (required, list of finite numbers): embedding vector with length
  equal to `LOCI_VECTOR_SIZE`.
- `radius` (optional, positive number, default `0.3`): spatial search radius
  around `(x, y, z)`.

`novelty` is `1 - best_cosine` in `[0.0, 1.0]`: `0.0` means an identical
memory exists nearby, `1.0` means nothing similar was found (empty memory
scores `1.0`). `timestamp_ms` in the response echoes `t` (`null` when omitted).

Example output:

```json
{
  "novelty": 1.0,
  "best_cosine": 0.0,
  "radius": 0.3,
  "timestamp_ms": 1700000600000,
  "nearest": [
    {
      "id": "8f3c2d1e-4b5a-4e6f-9a0b-1c2d3e4f5a6b",
      "x": 0.2,
      "y": 0.3,
      "z": 0.0,
      "timestamp_ms": 1700000000000,
      "scene_id": "default",
      "score": 0.0,
      "metadata": {"station": "A", "scene": "empty bay"}
    }
  ]
}
```

#### `loci_recall(x, y, z, radius=0.1, time_window=None, limit=10)`

Retrieve memories near a place, optionally restricted to a time window. Results
are ordered newest-first with `score` set to `null`.

- `x`, `y`, `z` (required, number in `[0.0, 1.0]`): normalised position.
- `radius` (optional, positive number, default `0.1`): spatial search radius.
- `time_window` (optional, object or `null`): `{"start_ms": int | null,
  "end_ms": int | null}` (missing `start_ms` defaults to `0`, missing `end_ms`
  defaults to *now*; requires `0 <= start_ms <= end_ms`).
- `limit` (optional, positive int, default `10`): maximum results to return.

Example output:

```json
{
  "results": [
    {
      "id": "1a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
      "x": 0.2,
      "y": 0.3,
      "z": 0.0,
      "timestamp_ms": 1700000600000,
      "scene_id": "default",
      "score": null,
      "metadata": {"station": "A", "scene": "pallet blocking bay"}
    }
  ],
  "count": 1,
  "query": {
    "x": 0.2,
    "y": 0.3,
    "z": 0.0,
    "radius": 0.1,
    "time_window": {"start_ms": 1700000000000, "end_ms": 1700000600000},
    "limit": 10
  }
}
```

#### `loci_diff(t1, t2, threshold=0.2)`

Detect which 3D spatial cells changed or appeared between `t1` and `t2`.

- `t1` (required, non-negative int): baseline timestamp in Unix ms.
- `t2` (required, non-negative int): comparison timestamp in Unix ms
  (`0 <= t1 <= t2`).
- `threshold` (optional, number in `[0.0, 1.0]`, default `0.2`): for cells
  with a baseline at `<= t1`, report `change: "changed"` when cosine distance
  `1 - cosine(before, after)` is strictly greater than `threshold`.

If the underlying client exposes a callable `diff` method that returns the
MCP `loci_diff` shape (a dict with `changed_cells`), `loci_diff` delegates to
it and returns `"source": "core"`. Otherwise (including when the core
`loci.diff` API from the spatial-diff work is present, which uses
point-in-time windows and a different result type) it runs a self-contained fallback (`"source": "fallback"`) over a `16 × 16 ×
16` grid: every cell with at least one observation in `(t1, t2]` is counted in
`total_cells_compared` (with `after` set to its latest observation in
`(t1, t2]`, tie-broken by `id`):

- **Baseline exists at `<= t1`**: `before` is the latest state with
  `timestamp_ms <= t1`. If `1 - cosine(before, after) > threshold`, the cell
  is reported with `"change": "changed"`, `"distance"`, `"cosine_similarity"`,
  `"before"`, and `"after"`.
- **No baseline at `<= t1` (appearance)**: the cell is reported
  unconditionally (whether observed once or multiple times in `(t1, t2]`, and
  even when `threshold == 1.0`) with `"change": "appeared"`, `"distance": 1.0`,
  `"cosine_similarity": 0.0`, `"before": null`, and `"after"`.
- **No observation in `(t1, t2]`**: cells observed at `<= t1` without a new
  observation in `(t1, t2]` are **not** marked disappeared — absence of
  observation is not evidence of removal.

Every entry in `changed_cells` includes `"change": "changed" | "appeared"`,
sorted by `(-distance, cell)` so appearances (`distance: 1.0`) appear first
alongside maximally changed cells. When `t1 == t2`, no observations fall in
`(t1, t2]` so `total_cells_compared` and `changed_count` are both `0`.

In `cloud` mode the fallback queries up to 1,000 states in `[0, t2]` and sets
`"truncated": true` when that cap is reached.

Example output (`"change": "changed"`):

```json
{
  "t1": 1700000000000,
  "t2": 1700000600000,
  "threshold": 0.2,
  "cell_resolution": 16,
  "source": "fallback",
  "total_cells_compared": 2,
  "changed_count": 1,
  "changed_cells": [
    {
      "cell": [3, 4, 0],
      "bounds": {
        "x_min": 0.1875,
        "x_max": 0.25,
        "y_min": 0.25,
        "y_max": 0.3125,
        "z_min": 0.0,
        "z_max": 0.0625
      },
      "change": "changed",
      "distance": 1.0,
      "cosine_similarity": 0.0,
      "before": {
        "id": "8f3c2d1e-4b5a-4e6f-9a0b-1c2d3e4f5a6b",
        "x": 0.2,
        "y": 0.3,
        "z": 0.0,
        "timestamp_ms": 1700000000000,
        "scene_id": "default",
        "metadata": {"station": "A", "scene": "empty bay"}
      },
      "after": {
        "id": "1a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
        "x": 0.2,
        "y": 0.3,
        "z": 0.0,
        "timestamp_ms": 1700000600000,
        "scene_id": "default",
        "metadata": {"station": "A", "scene": "pallet blocking bay"}
      }
    }
  ],
  "truncated": false
}
```

For a cell observed only in `(t1, t2]` (no baseline at `<= t1`), the entry in
`changed_cells` has `"change": "appeared"`, `"distance": 1.0`,
`"cosine_similarity": 0.0`, and `"before": null`:

```json
{
  "cell": [12, 12, 3],
  "bounds": {
    "x_min": 0.75,
    "x_max": 0.8125,
    "y_min": 0.75,
    "y_max": 0.8125,
    "z_min": 0.1875,
    "z_max": 0.25
  },
  "change": "appeared",
  "distance": 1.0,
  "cosine_similarity": 0.0,
  "before": null,
  "after": {
    "id": "9c8b7a6f-5e4d-4c3b-2a1f-0e9d8c7b6a5f",
    "x": 0.8,
    "y": 0.8,
    "z": 0.2,
    "timestamp_ms": 5000,
    "scene_id": "default",
    "metadata": {}
  }
}
```

#### `loci_stats()`

Report backend configuration, state count, rolling query latency (`p50` over
the last 1,000 successful query tool calls), and the 4D bounding box of stored
states. Takes no arguments.

- `state_count`: exact integer in `local` mode, best-effort integer or `null`
  in `qdrant` mode, `null` in `cloud` mode.
- `query_count`: lifetime count of successful query tool calls (`recall`,
  `novelty`, `trajectory`, `loci_recall`, `loci_novelty`, `loci_diff`) since
  server start/reset.
- `p50_query_latency_ms`: median query duration in ms over the rolling window
  of the last 1,000 successful query calls, or `null` before any query runs.
- `bounding_box`: `{x_min, x_max, y_min, y_max, z_min, z_max, t_min_ms,
  t_max_ms}` in `local` mode when non-empty, otherwise `null`.

Example output (with `LOCI_VECTOR_SIZE=4`):

```json
{
  "mode": "local",
  "vector_size": 4,
  "distance": "cosine",
  "epoch_size_ms": 5000,
  "default_scene_id": "default",
  "state_count": 4,
  "query_count": 3,
  "p50_query_latency_ms": 0.42,
  "bounding_box": {
    "x_min": 0.2,
    "x_max": 0.8,
    "y_min": 0.3,
    "y_max": 0.7,
    "z_min": 0.0,
    "z_max": 0.0,
    "t_min_ms": 1700000000000,
    "t_max_ms": 1700000600000
  }
}
```

### Legacy tools

These five tools are kept unchanged for full backward compatibility.

#### `remember(vector, x, y, z, timestamp_ms=None, scene_id=None, metadata=None)`

Store an observation: an embedding plus where and when it was seen.
`timestamp_ms` defaults to now; `scene_id` defaults to `LOCI_SCENE_ID`;
`metadata` is any JSON object, stored verbatim and returned on recall.

```json
{"vector": [0.12, "...", 0.87], "x": 0.4, "y": 0.1, "z": 0.0,
 "metadata": {"label": "red door", "source": "cam0"}}
```

Returns `{"id": "<uuid>", "epoch": 341}` — keep the `id` if you want to call
`trajectory` later.

#### `recall(vector=None, x=None, y=None, z=None, radius=0.1, time_start_ms=None, time_end_ms=None, scene_id=None, limit=5)`

Retrieve memories by **similarity** (pass `vector`), **place** (pass all of
`x`, `y`, `z`; `radius` bounds the box), **time** (pass `time_start_ms`
and/or `time_end_ms`; a missing start means 0, a missing end means *now*),
or any combination. At least one criterion is required.

Returns a list of `{id, x, y, z, timestamp_ms, scene_id, score, metadata}`.

Place-only / time-only behavior (no `vector`): the underlying store is a
vector database, so the server searches with a constant probe vector,
over-fetches, and re-sorts matches by **recency** (newest first) with
`score` set to `null`. This is honest recall of "what did I see there/then",
but when far more matches exist than the internal over-fetch window
(5× `limit`, minimum 50), the subset seen may be arbitrary — pass a `vector`
for fully ranked recall over large memories.

In `cloud` mode, `scene_id` is filtered client-side after an over-fetch
(the cloud API has no payload filters), so matches beyond the over-fetch
window may be missed; `local` and `qdrant` modes filter in the database.

#### `novelty(vector, x=None, y=None, z=None)`

"Have I seen something like this before?" Returns

```json
{"novelty": 0.03, "best_cosine": 0.97, "nearest": ["... up to 3 results ..."]}
```

`novelty` is `1 - best cosine similarity` in `[0, 1]`: ~0 means an
essentially identical memory exists, ~1 means nothing similar was ever
remembered (empty memory scores 1.0). Pass all of `x, y, z` to ask "is this
novel *here*?" — the comparison is then restricted to memories within
radius 0.3 of that position.

#### `trajectory(state_id, steps_back=20, steps_forward=20)`

Replay the scene around a remembered state: the time-ordered chain of states
in the same `scene_id`, up to `steps_back` before and `steps_forward` after
the anchor. Returns a chronological list of `{id, x, y, z, timestamp_ms}`.
Not available in `cloud` mode.

#### `memory_stats()`

Describe the memory: `{mode, vector_size, distance, epoch_size_ms,
default_scene_id, total_states, oldest_timestamp_ms, newest_timestamp_ms}`.
`total_states` is exact in `local` mode and `"unknown"` where counting is not
cheap. The timestamp bounds span raw and consolidated memories and are `null`
when the memory is empty or the backend cannot report them cheaply.

### No `forget` tool

The LOCI client API has no safe targeted-deletion primitive (retention
purging is an internal, cutoff-based, policy-driven mechanism), so the server
ships no `forget` tool rather than a misleading stub.

## Embodied-agent example: *"what moved near Station A in the last 10 minutes?"*

Suppose a patrol robot runs `loci-mcp` with `LOCI_VECTOR_SIZE=4` (for
readability; production deployments typically use `512`). At `t1 =
1700000000000` it captures baselines for Station A `(0.2, 0.3, 0.0)` and
Station B `(0.8, 0.7, 0.0)`. Ten minutes later (`t2 = 1700000600000`), a
pallet has appeared at Station A while Station B is unchanged.

1. **Store the baseline patrol (`t1`):**

```json
// tool: loci_observe
{"x": 0.2, "y": 0.3, "z": 0.0, "t": 1700000000000,
 "embedding": [1.0, 0.0, 0.0, 0.0],
 "metadata": {"station": "A", "scene": "empty bay"}}

// tool: loci_observe
{"x": 0.8, "y": 0.7, "z": 0.0, "t": 1700000000000,
 "embedding": [0.0, 0.0, 1.0, 0.0],
 "metadata": {"station": "B", "scene": "clear aisle"}}
```

2. **Check novelty when returning to Station A (`t2`), before storing the new frame:**

```json
// tool: loci_novelty
{"x": 0.2, "y": 0.3, "z": 0.0, "t": 1700000600000,
 "embedding": [0.0, 1.0, 0.0, 0.0], "radius": 0.3}
```

Returns `novelty: 1.0` (`best_cosine: 0.0`) against the Station A baseline —
something changed here.

3. **Record the `t2` patrol observations:**

```json
// tool: loci_observe
{"x": 0.2, "y": 0.3, "z": 0.0, "t": 1700000600000,
 "embedding": [0.0, 1.0, 0.0, 0.0],
 "metadata": {"station": "A", "scene": "pallet blocking bay"}}

// tool: loci_observe
{"x": 0.8, "y": 0.7, "z": 0.0, "t": 1700000600000,
 "embedding": [0.0, 0.0, 1.0, 0.0],
 "metadata": {"station": "B", "scene": "clear aisle"}}
```

4. **Recall Station A over the last 10 minutes:**

```json
// tool: loci_recall
{"x": 0.2, "y": 0.3, "z": 0.0, "radius": 0.1,
 "time_window": {"start_ms": 1700000000000, "end_ms": 1700000600000},
 "limit": 10}
```

Returns `count: 2` newest-first: `"pallet blocking bay"` at `t2`, followed by
`"empty bay"` at `t1`.

5. **Diff the whole space between `t1` and `t2`:**

```json
// tool: loci_diff
{"t1": 1700000000000, "t2": 1700000600000, "threshold": 0.2}
```

Returns `total_cells_compared: 2`, `changed_count: 1`, containing only Station
A's cell `[3, 4, 0]` (`change: "changed"`, `distance: 1.0`, `before`:
`"empty bay"`, `after`: `"pallet blocking bay"`). Station B (`distance: 0.0`)
is filtered out.

6. **Inspect memory health and latency:**

```json
// tool: loci_stats
{}
```

Returns `state_count: 4`, `query_count: 3`, `p50_query_latency_ms`, and the 4D
`bounding_box` spanning `x: [0.2, 0.8]`, `y: [0.3, 0.7]`, `z: [0.0, 0.0]`, and
`t: [1700000000000, 1700000600000]`.

## Agent recipes

- **Session scratch memory**: `remember` each salient observation with a
  coarse position encoding (e.g. map document/page/section to `x/y/z`);
  `recall` by vector before answering to ground responses in what was seen.
- **Explore vs exploit**: call `novelty` on each new observation; if
  `novelty > 0.7`, slow down and gather more detail before acting; if
  `< 0.2`, rely on the `nearest` memories instead of re-analysing.
- **"What happened around that?"**: after a `recall` hit, feed its `id` to
  `trajectory` to reconstruct the events before and after it.
- **Episodes**: give each task/run its own `scene_id` so trajectories do not
  interleave, then use `recall(scene_id=...)` to scope retrieval to one
  episode.
- **Time-boxed review**: `recall(time_start_ms=..., time_end_ms=...)` with
  no vector returns the newest-first log of that window — a quick episodic
  digest.
