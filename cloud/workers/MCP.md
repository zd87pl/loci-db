# Hosted remote MCP (Wherebase)

LOCI Cloud exposes the same spatial-memory tools as local `loci-mcp` over
**Streamable HTTP**, so Claude, Cursor, ChatGPT, and other MCP clients can
connect with a URL and an API key. No Python process and no stdio setup.

## Endpoint

```
POST https://api.wherebase.io/p/<project_ref>/mcp
Authorization: Bearer loci_sk_<project_ref>_…   # read + write
# or
Authorization: Bearer loci_pk_<project_ref>_…   # read-only
```

`<project_ref>` is the 12-character project id. The secret key can call every
tool; the publishable key can call read tools (`recall`, `novelty`,
`trajectory`, `memory_stats`, `loci_novelty`, `loci_recall`, `loci_diff`,
`loci_stats`) and is refused (`403`) on writes (`remember`, `loci_observe`).

The Worker also answers `GET` (405: this server does not offer a standalone
SSE stream), `DELETE` (session teardown), and `OPTIONS` (CORS preflight).
JSON-RPC methods: `initialize`, `notifications/initialized`, `ping`,
`tools/list`, `tools/call`. Protocol versions `2024-11-05`, `2025-03-26`,
`2025-06-18`, and `2025-11-25` are accepted.

On the current Workers host the same path is
`https://loci-cloud.zd-66b.workers.dev/p/<project_ref>/mcp`. Locally:
`http://127.0.0.1:8787/p/<project_ref>/mcp`.

## Claude Desktop / Cursor / Claude Code

```json
{
  "mcpServers": {
    "wherebase-loci": {
      "url": "https://api.wherebase.io/p/<project_ref>/mcp",
      "headers": {
        "Authorization": "Bearer loci_sk_<project_ref>_…"
      }
    }
  }
}
```

- **Claude Desktop:** Settings → Developer → Edit Config (`claude_desktop_config.json`). Remote servers use `url` + `headers` as above (Claude Desktop builds that support Streamable HTTP).
- **Cursor:** `.cursor/mcp.json` with the same snippet.
- **Claude Code:** `.mcp.json`, or  
  `claude mcp add --transport http wherebase-loci https://api.wherebase.io/p/<project_ref>/mcp --header "Authorization: Bearer loci_sk_…"`.

Use the publishable key in any client that should not write.

## ChatGPT

In ChatGPT, add a remote MCP / connector with:

- URL: `https://api.wherebase.io/p/<project_ref>/mcp`
- Authentication: Bearer token `loci_sk_…` or `loci_pk_…`

## Tools

Tool names, JSON schemas, and semantics match [`docs/MCP_SERVER.md`](../../docs/MCP_SERVER.md):

| Tool | Key | Purpose |
|---|---|---|
| `loci_observe` / `remember` | secret | Store a 4D observation on the project's `default` space |
| `loci_recall` / `recall` | either | Recall by place, time, and/or vector |
| `loci_novelty` / `novelty` | either | Novelty score in `[0, 1]` |
| `loci_diff` | either | 16×16×16 cell changes between `t1` and `t2` |
| `trajectory` | either | Scene walk around a state id |
| `loci_stats` / `memory_stats` | either | Counts, bounding box, timestamps |

The first write fixes the project's vector dimension (1–1536). Later writes
and vector queries must use that length.

## Registry listings

Ready-to-submit manifests live in [`mcp-registry/`](./mcp-registry/):

- `server.json` — [official MCP Registry](https://modelcontextprotocol.io/registry/remote-servers) (`io.github.zd87pl/loci-db`)
- `smithery.yaml` — Smithery remote Streamable HTTP listing
- `glama.json` — Glama connector / server claim metadata

Fill in your Wherebase project ref and API key at connect time; the manifests
never contain secrets.

## curl smoke test

```bash
curl -sS https://api.wherebase.io/p/<project_ref>/mcp \
  -H "Authorization: Bearer $LOCI_API_KEY" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}'
```
