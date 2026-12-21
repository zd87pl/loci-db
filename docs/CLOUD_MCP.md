# MCP server: spatial memory for agents

Local `loci-mcp` setup for Claude, Cursor, and other MCP clients. Full tool schemas, transports, and env table: [MCP_SERVER.md](MCP_SERVER.md). Hosted Streamable HTTP endpoint: [`../cloud/workers/MCP.md`](../cloud/workers/MCP.md).

LOCI ships a zero-extra-dependency [Model Context Protocol](https://modelcontextprotocol.io) server (`loci-mcp`) using a stdlib JSON-RPC 2.0 stdio transport by default. Any MCP client (Claude Desktop, Claude Code, Cursor, Antigravity, Grok Bot) gets five structured 4D tools — `loci_observe`, `loci_novelty`, `loci_recall`, `loci_diff`, and `loci_stats` — alongside the five legacy tools: `remember`, `recall`, `novelty`, `trajectory`, and `memory_stats`.

```bash
pip install loci-stdb          # works out of the box (optional: loci-stdb[mcp] for FastMCP)
claude mcp add loci-memory --env LOCI_MCP_MODE=local -- loci-mcp
```

Or drop this into `mcp.json` (`claude_desktop_config.json`, `.cursor/mcp.json`, Antigravity, or Grok Bot):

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

Backends: `local` (in-memory), `qdrant` (persistent), or `cloud`. See [MCP_SERVER.md](MCP_SERVER.md) for transports, the env table, full tool schemas, and the embodied-agent example.

Hosted remote MCP (no local Python process) is documented in [MCP_SERVER.md](MCP_SERVER.md) and [`../cloud/workers/MCP.md`](../cloud/workers/MCP.md).
