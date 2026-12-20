"""Dependency-free stdlib JSON-RPC 2.0 stdio transport for the Loci MCP server.

Implements newline-delimited UTF-8 JSON-RPC 2.0 over stdin/stdout with strict
stdout hygiene: ``sys.stdout`` is redirected to ``sys.stderr`` while serving,
protocol frames are written directly to the original binary stdout buffer with
``allow_nan=False``, and ``loci.mcp`` logs are routed exclusively to stderr.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, BinaryIO

logger = logging.getLogger("loci.mcp.stdio")

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
    "2025-11-25",
)
LATEST_PROTOCOL_VERSION = "2025-11-25"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

JsonRpcId = str | int | float | None


@dataclass(frozen=True)
class ToolSpec:
    """Declarative MCP tool specification paired with its Python handler."""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]

    def to_mcp_dict(self) -> dict[str, Any]:
        """Serialize this tool descriptor for ``tools/list``."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _is_valid_id(value: object) -> bool:
    if value is None or isinstance(value, str):
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def _rpc_result(req_id: JsonRpcId, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: JsonRpcId, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def _tool_error_result(message: str) -> dict[str, Any]:
    payload = {"error": message}
    return {
        "content": [
            {
                "type": "text",
                "text": json.dumps(payload, ensure_ascii=False, allow_nan=False),
            }
        ],
        "structuredContent": payload,
        "isError": True,
    }


class StdioMCPServer:
    """Minimal JSON-RPC 2.0 MCP server operating over newline-delimited stdio."""

    def __init__(
        self,
        *,
        server_name: str,
        version: str,
        instructions: str,
        tools: Sequence[ToolSpec],
    ) -> None:
        self.server_name = server_name
        self.version = version
        self.instructions = instructions
        self._specs = tuple(tools)
        self._tools_by_name = {spec.name: spec for spec in self._specs}

    def handle_message(self, raw_line: bytes | str) -> dict[str, Any] | None:
        """Decode one JSON-RPC line and return a response dict, or None for notifications."""
        if isinstance(raw_line, bytes):
            try:
                text = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                return _rpc_error(None, PARSE_ERROR, "Parse error: invalid UTF-8")
        else:
            text = raw_line

        try:
            message = json.loads(text, parse_constant=_reject_non_finite)
        except (json.JSONDecodeError, ValueError):
            return _rpc_error(None, PARSE_ERROR, "Parse error: invalid JSON")

        return self.handle_request(message)

    def handle_request(self, message: object) -> dict[str, Any] | None:
        """Validate and dispatch a decoded JSON-RPC 2.0 message."""
        if not isinstance(message, dict):
            return _rpc_error(None, INVALID_REQUEST, "Invalid Request: expected JSON object")

        has_id = "id" in message
        req_id: JsonRpcId = None
        if has_id:
            raw_id = message["id"]
            if not _is_valid_id(raw_id):
                return _rpc_error(None, INVALID_REQUEST, "Invalid Request: invalid id type")
            req_id = raw_id

        if message.get("jsonrpc") != "2.0":
            return _rpc_error(req_id, INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'")

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _rpc_error(
                req_id,
                INVALID_REQUEST,
                "Invalid Request: method must be a non-empty string",
            )

        has_params = "params" in message
        params: Any = message.get("params")
        if has_params and not isinstance(params, (dict, list)):
            return _rpc_error(
                req_id,
                INVALID_REQUEST,
                "Invalid Request: params must be an object or array",
            )

        # Notifications carry no "id" member and must never receive a response.
        if not has_id:
            return None

        try:
            return self._dispatch(req_id, method, has_params, params)
        except Exception:
            logger.exception("Unhandled JSON-RPC error while handling %r", method)
            return _rpc_error(req_id, INTERNAL_ERROR, "Internal error")

    def _dispatch(
        self,
        req_id: JsonRpcId,
        method: str,
        has_params: bool,
        params: Any,
    ) -> dict[str, Any]:
        if method == "initialize":
            if has_params and not isinstance(params, dict):
                return _rpc_error(req_id, INVALID_PARAMS, "Invalid params: expected object")
            requested = params.get("protocolVersion") if isinstance(params, dict) else None
            negotiated = (
                requested
                if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
                else LATEST_PROTOCOL_VERSION
            )
            return _rpc_result(
                req_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self.server_name, "version": self.version},
                    "instructions": self.instructions,
                },
            )

        if method == "ping":
            return _rpc_result(req_id, {})

        if method == "tools/list":
            return _rpc_result(
                req_id,
                {"tools": [spec.to_mcp_dict() for spec in self._specs]},
            )

        if method == "tools/call":
            return self._handle_tools_call(req_id, has_params, params)

        return _rpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def _handle_tools_call(
        self,
        req_id: JsonRpcId,
        has_params: bool,
        params: Any,
    ) -> dict[str, Any]:
        if not has_params or not isinstance(params, dict):
            return _rpc_error(req_id, INVALID_PARAMS, "Invalid params: expected object")

        name = params.get("name")
        if not isinstance(name, str) or not name:
            return _rpc_error(req_id, INVALID_PARAMS, "Invalid params: tool name must be a string")

        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            return _rpc_error(
                req_id, INVALID_PARAMS, "Invalid params: tool arguments must be an object"
            )

        spec = self._tools_by_name.get(name)
        if spec is None:
            return _rpc_error(req_id, INVALID_PARAMS, f"Unknown tool: {name}")

        properties = spec.input_schema.get("properties", {})
        if isinstance(properties, dict):
            extra = sorted(set(arguments) - set(properties))
            if extra:
                joined = ", ".join(extra)
                return _rpc_result(
                    req_id,
                    _tool_error_result(f"unexpected argument(s) for {name}: {joined}."),
                )

        required = spec.input_schema.get("required", ())
        if isinstance(required, (list, tuple)):
            missing = [key for key in required if key not in arguments]
            if missing:
                joined = ", ".join(str(key) for key in missing)
                return _rpc_result(
                    req_id,
                    _tool_error_result(f"missing required argument(s) for {name}: {joined}."),
                )

        try:
            result = spec.handler(**arguments)
        except Exception as exc:
            logger.exception("Unhandled error while executing tool %r", name)
            return _rpc_result(req_id, _tool_error_result(f"{type(exc).__name__}: {exc}"))

        try:
            text = json.dumps(result, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            logger.exception("Failed to serialize result for tool %r", name)
            return _rpc_result(
                req_id,
                _tool_error_result(f"result could not be serialized as JSON: {exc}"),
            )

        is_error = isinstance(result, dict) and set(result) == {"error"}
        call_result: dict[str, Any] = {
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        }
        # Per MCP 2025-06-18+, structuredContent must be a JSON object.
        if isinstance(result, dict):
            call_result["structuredContent"] = result
        return _rpc_result(req_id, call_result)

    def serve(self, stdin: BinaryIO, stdout: BinaryIO) -> None:
        """Serve JSON-RPC requests from *stdin* and write responses to *stdout*."""
        while True:
            raw_line = stdin.readline()
            if not raw_line:
                break
            if not raw_line.strip():
                continue
            response = self.handle_message(raw_line)
            if response is None:
                continue
            encoded = (
                json.dumps(
                    response,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            ).encode("utf-8")
            try:
                stdout.write(encoded)
                stdout.flush()
            except BrokenPipeError:
                break


def run_stdio(
    *,
    server_name: str | None = None,
    version: str | None = None,
    instructions: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
) -> None:
    """Run the MCP server over stdio using only the Python standard library."""
    if server_name is None or version is None or instructions is None or tools is None:
        from loci.mcp.server import (
            SERVER_INSTRUCTIONS,
            SERVER_NAME,
            TOOL_SPECS,
            _server_version,
        )

        server_name = SERVER_NAME if server_name is None else server_name
        version = _server_version() if version is None else version
        instructions = SERVER_INSTRUCTIONS if instructions is None else instructions
        tools = TOOL_SPECS if tools is None else tools

    server = StdioMCPServer(
        server_name=server_name,
        version=version,
        instructions=instructions,
        tools=tools,
    )

    protocol_in = sys.stdin.buffer
    protocol_out = sys.stdout.buffer
    original_stdout = sys.stdout

    mcp_logger = logging.getLogger("loci.mcp")
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    prev_propagate = mcp_logger.propagate
    mcp_logger.addHandler(handler)
    mcp_logger.propagate = False
    sys.stdout = sys.stderr
    try:
        server.serve(stdin=protocol_in, stdout=protocol_out)
    finally:
        sys.stdout = original_stdout
        mcp_logger.removeHandler(handler)
        mcp_logger.propagate = prev_propagate
