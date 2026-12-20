"""MCP (Model Context Protocol) server exposing Loci as spatial memory for agents.

Run with ``loci-mcp`` (dependency-free stdlib stdio transport by default).
The ``mcp`` extra (``pip install "loci-stdb[mcp]"``) is optional and only
required for ``--transport fastmcp`` / :func:`build_server`.  See
``docs/MCP_SERVER.md`` for the full tool reference and client configuration.
"""

from loci.mcp.server import build_server, get_client, main, reset_client
from loci.mcp.stdio import run_stdio

__all__ = [
    "build_server",
    "get_client",
    "main",
    "reset_client",
    "run_stdio",
]
