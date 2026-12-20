"""Subprocess integration tests for the Loci MCP stdio JSON-RPC 2.0 transport."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

VEC_SIZE = 4
V_A = [1.0, 0.0, 0.0, 0.0]
V_B = [0.0, 1.0, 0.0, 0.0]
V_C = [0.0, 0.0, 1.0, 0.0]
V_ORTHO = [0.0, 0.0, 0.0, 1.0]

EXPECTED_TOOLS = [
    "loci_diff",
    "loci_novelty",
    "loci_observe",
    "loci_recall",
    "loci_stats",
    "memory_stats",
    "novelty",
    "recall",
    "remember",
    "trajectory",
]

_ZERO_SDK_LAUNCHER = """
import importlib.abc
import sys

class _BlockMCP(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "mcp" or fullname.startswith("mcp."):
            raise ModuleNotFoundError(f"blocked import: {fullname}")
        return None

sys.meta_path.insert(0, _BlockMCP())
for name in list(sys.modules):
    if name == "mcp" or name.startswith("mcp."):
        del sys.modules[name]

from loci.mcp.server import main

sys.argv = ["loci-mcp"]
main()
"""

_HYGIENE_LAUNCHER = """
import logging
import sys

from loci.mcp.stdio import ToolSpec, run_stdio

def noisy():
    print("stray stdout print", flush=True)
    logging.getLogger("loci.mcp.test").warning("stray log warning")
    return {"ok": True}

run_stdio(
    server_name="loci-hygiene-test",
    version="0.0.0",
    instructions="hygiene test",
    tools=[
        ToolSpec(
            name="noisy",
            description="Emits stdout print and logging warning.",
            input_schema={
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
            handler=noisy,
        )
    ],
)
"""


def _clean_env(**overrides: str) -> dict[str, str]:
    env = os.environ.copy()
    for var in (
        "LOCI_MCP_TRANSPORT",
        "LOCI_SCENE_ID",
        "LOCI_DISTANCE",
        "LOCI_CLOUD_URL",
        "LOCI_API_KEY",
    ):
        env.pop(var, None)
    env["LOCI_MCP_MODE"] = "local"
    env["LOCI_VECTOR_SIZE"] = str(VEC_SIZE)
    env["LOCI_EPOCH_SIZE_MS"] = "1000"
    env.update(overrides)
    return env


class _StdioSession:
    """Line-delimited JSON-RPC 2.0 client over a real subprocess's stdin/stdout."""

    def __init__(
        self,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        expect_clean_exit: bool = True,
    ) -> None:
        self._cmd = cmd
        self._env = _clean_env() if env is None else env
        self._expect_clean_exit = expect_clean_exit
        self._stdout_queue: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_chunks: list[bytes] = []
        self._raw_stdout_lines: list[bytes] = []
        self._next_id = 1
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def __enter__(self) -> _StdioSession:
        self._proc = subprocess.Popen(
            self._cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self._env,
        )
        assert self._proc.stdout is not None and self._proc.stderr is not None

        def _read_stdout() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                while True:
                    line = self._proc.stdout.readline()
                    if not line:
                        break
                    self._raw_stdout_lines.append(line)
                    self._stdout_queue.put(line)
            finally:
                self._stdout_queue.put(None)

        def _read_stderr() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            while True:
                chunk = self._proc.stderr.read(4096)
                if not chunk:
                    break
                self._stderr_chunks.append(chunk)

        self._stdout_thread = threading.Thread(target=_read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.stdin is not None and not proc.stdin.closed:
            with contextlib.suppress(BrokenPipeError):
                proc.stdin.close()
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=3.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=3.0)

        if exc_type is None:
            # Verify every single line emitted on stdout was valid JSON-RPC 2.0.
            for raw in self._raw_stdout_lines:
                self._parse_jsonrpc_line(raw)
            if self._expect_clean_exit:
                assert proc.returncode == 0, (
                    f"unexpected exit code {proc.returncode}; stderr={self.stderr!r}"
                )

    @property
    def stderr(self) -> str:
        return b"".join(self._stderr_chunks).decode("utf-8", errors="replace")

    def _parse_jsonrpc_line(self, raw: bytes) -> dict[str, Any]:
        text = raw.decode("utf-8")
        assert text.endswith("\n"), f"stdout line missing trailing newline: {text!r}"
        parsed = json.loads(text)
        assert isinstance(parsed, dict), f"expected JSON-RPC object, got {type(parsed).__name__}"
        assert parsed.get("jsonrpc") == "2.0", f"missing jsonrpc 2.0 in {parsed!r}"
        assert ("result" in parsed) ^ ("error" in parsed), (
            f"expected exactly one of result/error in {parsed!r}"
        )
        return parsed

    def send_raw(self, text: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write((text + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def send_json(self, payload: Any) -> None:
        self.send_raw(json.dumps(payload, separators=(",", ":")))

    def read_message(self, timeout: float = 10.0) -> dict[str, Any]:
        try:
            raw = self._stdout_queue.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(
                f"timed out waiting for stdout JSON-RPC frame; stderr={self.stderr!r}"
            ) from None
        if raw is None:
            raise AssertionError(f"subprocess closed stdout unexpectedly; stderr={self.stderr!r}")
        return self._parse_jsonrpc_line(raw)

    def assert_no_output(self, timeout: float = 0.2) -> None:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            try:
                raw = self._stdout_queue.get(timeout=remaining)
            except queue.Empty:
                return
            if raw is None:
                raise AssertionError(
                    f"subprocess exited during quiet window; stderr={self.stderr!r}"
                )
            raise AssertionError(f"expected no stdout output, got: {raw!r}")

    def request(
        self,
        method: str,
        params: Any = None,
        *,
        req_id: Any = None,
        use_auto_id: bool = True,
    ) -> dict[str, Any]:
        if use_auto_id and req_id is None:
            req_id = self._next_id
            self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_json(msg)
        resp = self.read_message()
        assert resp.get("id") == req_id and type(resp.get("id")) is type(req_id), (
            f"response id mismatch: expected {req_id!r}, got {resp.get('id')!r}"
        )
        return resp

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send_json(msg)

    def initialize(self, protocol_version: str = "2025-11-25") -> dict[str, Any]:
        return self.request(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        )

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        resp = self.request("tools/call", params)
        assert "result" in resp, f"expected tool CallToolResult, got RPC error: {resp!r}"
        return resp["result"]


def _parse_tool_text(call_result: dict[str, Any]) -> Any:
    content = call_result["content"]
    assert isinstance(content, list) and len(content) == 1
    assert content[0]["type"] == "text"
    return json.loads(content[0]["text"])


def test_initialize_negotiation_notification_and_ping() -> None:
    cmd = [sys.executable, "-m", "loci.mcp.server"]
    with _StdioSession(cmd) as session:
        init = session.initialize("2024-11-05")
        result = init["result"]
        assert result["protocolVersion"] == "2024-11-05"
        assert result["serverInfo"]["name"] == "loci-memory"
        assert result["serverInfo"]["version"]
        assert "tools" in result["capabilities"]
        assert result["instructions"]

        session.notify("notifications/initialized")
        session.assert_no_output()

        # Verify id: 0 and id: "" round-trip faithfully.
        assert session.request("ping", req_id=0, use_auto_id=False)["result"] == {}
        assert session.request("ping", req_id="", use_auto_id=False)["result"] == {}

    with _StdioSession(cmd) as session:
        fallback = session.initialize("1999-01-01")
        assert fallback["result"]["protocolVersion"] == "2025-11-25"


def test_tools_list_contains_all_ten_tools() -> None:
    with _StdioSession([sys.executable, "-m", "loci.mcp.server"]) as session:
        session.initialize()
        session.notify("notifications/initialized")
        resp = session.request("tools/list")
        tools = resp["result"]["tools"]
        assert sorted(t["name"] for t in tools) == EXPECTED_TOOLS
        for tool in tools:
            assert tool["description"].strip()
            schema = tool["inputSchema"]
            assert schema["type"] == "object"
            assert schema["additionalProperties"] is False


def test_loci_tools_full_round_trip() -> None:
    with _StdioSession([sys.executable, "-m", "loci.mcp.server"]) as session:
        session.initialize()
        session.notify("notifications/initialized")

        empty_stats = session.call_tool("loci_stats", {})
        assert empty_stats["isError"] is False
        stats_data = _parse_tool_text(empty_stats)
        assert empty_stats["structuredContent"] == stats_data
        assert stats_data["state_count"] == 0
        assert stats_data["bounding_box"] is None
        assert stats_data["p50_query_latency_ms"] is None

        # Station A changes between t1 and t2; Station B stays unchanged.
        obs_a1 = session.call_tool(
            "loci_observe",
            {"x": 0.1, "y": 0.1, "z": 0.1, "t": 1_000, "embedding": V_A, "metadata": {"st": "A"}},
        )
        assert obs_a1["isError"] is False
        obs_b1 = session.call_tool(
            "loci_observe",
            {"x": 0.8, "y": 0.8, "z": 0.8, "t": 1_000, "embedding": V_B, "metadata": {"st": "B"}},
        )
        assert obs_b1["isError"] is False
        obs_a2 = session.call_tool(
            "loci_observe",
            {
                "x": 0.1,
                "y": 0.1,
                "z": 0.1,
                "t": 2_000,
                "embedding": V_ORTHO,
                "metadata": {"st": "A"},
            },
        )
        assert obs_a2["isError"] is False
        obs_b2 = session.call_tool(
            "loci_observe",
            {"x": 0.8, "y": 0.8, "z": 0.8, "t": 2_000, "embedding": V_B, "metadata": {"st": "B"}},
        )
        assert obs_b2["isError"] is False

        nov_t1 = session.call_tool(
            "loci_novelty",
            {"x": 0.1, "y": 0.1, "z": 0.1, "t": 1_000, "embedding": V_A, "radius": 0.1},
        )
        nov_t1_data = _parse_tool_text(nov_t1)
        assert nov_t1["isError"] is False
        assert nov_t1["structuredContent"] == nov_t1_data
        assert nov_t1_data["novelty"] == pytest.approx(0.0, abs=1e-6)

        nov_ortho_t1 = session.call_tool(
            "loci_novelty",
            {"x": 0.1, "y": 0.1, "z": 0.1, "t": 1_000, "embedding": V_ORTHO, "radius": 0.1},
        )
        assert _parse_tool_text(nov_ortho_t1)["novelty"] == pytest.approx(1.0, abs=1e-6)

        rec = session.call_tool(
            "loci_recall",
            {
                "x": 0.1,
                "y": 0.1,
                "z": 0.1,
                "radius": 0.05,
                "time_window": {"start_ms": 500, "end_ms": 2_500},
                "limit": 5,
            },
        )
        rec_data = _parse_tool_text(rec)
        assert rec["isError"] is False
        assert rec["structuredContent"] == rec_data
        assert rec_data["count"] == 2
        assert [r["id"] for r in rec_data["results"]] == [
            _parse_tool_text(obs_a2)["id"],
            _parse_tool_text(obs_a1)["id"],
        ]

        diff = session.call_tool("loci_diff", {"t1": 1_000, "t2": 2_000, "threshold": 0.2})
        diff_data = _parse_tool_text(diff)
        assert diff["isError"] is False
        assert diff["structuredContent"] == diff_data
        assert diff_data["source"] == "fallback"
        assert diff_data["changed_count"] == 1
        assert diff_data["changed_cells"][0]["cell"] == [1, 1, 1]
        assert diff_data["changed_cells"][0]["change"] == "changed"
        assert diff_data["changed_cells"][0]["before"]["id"] == _parse_tool_text(obs_a1)["id"]
        assert diff_data["changed_cells"][0]["after"]["id"] == _parse_tool_text(obs_a2)["id"]

        final_stats = session.call_tool("loci_stats", {})
        final_data = _parse_tool_text(final_stats)
        assert final_stats["isError"] is False
        assert final_data["state_count"] == 4
        assert final_data["query_count"] == 4
        assert final_data["p50_query_latency_ms"] is not None
        assert final_data["bounding_box"] == {
            "x_min": pytest.approx(0.1),
            "x_max": pytest.approx(0.8),
            "y_min": pytest.approx(0.1),
            "y_max": pytest.approx(0.8),
            "z_min": pytest.approx(0.1),
            "z_max": pytest.approx(0.8),
            "t_min_ms": 1_000,
            "t_max_ms": 2_000,
        }


def test_legacy_tools_parity_over_stdio() -> None:
    with _StdioSession([sys.executable, "-m", "loci.mcp.server"]) as session:
        session.initialize()
        session.notify("notifications/initialized")

        r1 = session.call_tool(
            "remember",
            {"vector": V_A, "x": 0.1, "y": 0.1, "z": 0.1, "timestamp_ms": 1_000, "scene_id": "s"},
        )
        r1_data = _parse_tool_text(r1)
        assert r1["isError"] is False
        assert r1["structuredContent"] == r1_data
        assert r1_data["epoch"] == 1

        r2 = session.call_tool(
            "remember",
            {"vector": V_B, "x": 0.2, "y": 0.2, "z": 0.2, "timestamp_ms": 2_000, "scene_id": "s"},
        )
        r2_data = _parse_tool_text(r2)

        # List-returning legacy tools must omit structuredContent per MCP 2025-06-18+.
        rec = session.call_tool("recall", {"vector": V_A, "limit": 2})
        assert rec["isError"] is False
        assert "structuredContent" not in rec
        rec_data = _parse_tool_text(rec)
        assert isinstance(rec_data, list)
        assert rec_data[0]["id"] == r1_data["id"]

        nov = session.call_tool("novelty", {"vector": V_C})
        assert nov["isError"] is False
        assert _parse_tool_text(nov)["novelty"] == pytest.approx(1.0)

        traj = session.call_tool(
            "trajectory", {"state_id": r1_data["id"], "steps_back": 0, "steps_forward": 2}
        )
        assert traj["isError"] is False
        assert "structuredContent" not in traj
        traj_data = _parse_tool_text(traj)
        assert [s["id"] for s in traj_data] == [r1_data["id"], r2_data["id"]]

        stats = session.call_tool("memory_stats", {})
        stats_data = _parse_tool_text(stats)
        assert stats["isError"] is False
        assert stats_data["total_states"] == 2
        assert stats_data["oldest_timestamp_ms"] == 1_000
        assert stats_data["newest_timestamp_ms"] == 2_000


def test_protocol_and_tool_errors_keep_server_alive() -> None:
    with _StdioSession([sys.executable, "-m", "loci.mcp.server"]) as session:
        session.initialize()
        session.notify("notifications/initialized")

        # -32700 Parse error
        session.send_raw("{not valid json")
        err = session.read_message()
        assert err["id"] is None
        assert err["error"]["code"] == -32700

        # -32600 Batch array
        session.send_json([{"jsonrpc": "2.0", "id": 10, "method": "ping"}])
        err = session.read_message()
        assert err["error"]["code"] == -32600

        # -32600 Invalid Request (wrong jsonrpc version)
        session.send_json({"jsonrpc": "1.0", "id": 11, "method": "ping"})
        err = session.read_message()
        assert err["id"] == 11
        assert err["error"]["code"] == -32600

        # -32601 Method not found
        err = session.request("does/not/exist")
        assert err["error"]["code"] == -32601

        # -32602 Unknown tool
        err = session.request("tools/call", {"name": "forget", "arguments": {}})
        assert err["error"]["code"] == -32602

        # -32602 Non-dict arguments
        err = session.request("tools/call", {"name": "loci_stats", "arguments": ["bad"]})
        assert err["error"]["code"] == -32602

        # Tool validation error -> isError: True with friendly JSON payload
        bad_dim = session.call_tool(
            "loci_observe", {"x": 0.1, "y": 0.1, "z": 0.1, "embedding": [1.0, 2.0]}
        )
        assert bad_dim["isError"] is True
        bad_dim_data = _parse_tool_text(bad_dim)
        assert bad_dim["structuredContent"] == bad_dim_data
        assert "dimension" in bad_dim_data["error"]
        assert "Traceback" not in bad_dim_data["error"]

        # Unexpected arg key -> isError: True
        extra = session.call_tool("loci_stats", {"unexpected": 1})
        assert extra["isError"] is True
        assert "unexpected" in _parse_tool_text(extra)["error"]

        # Missing required arg key -> isError: True
        missing = session.call_tool("loci_diff", {"t1": 0})
        assert missing["isError"] is True
        assert "missing required" in _parse_tool_text(missing)["error"]

        # Server stays alive for subsequent valid requests.
        assert session.request("ping")["result"] == {}


def test_zero_sdk_subprocess_runs_all_loci_tools() -> None:
    cmd = [sys.executable, "-c", _ZERO_SDK_LAUNCHER]
    with _StdioSession(cmd) as session:
        init = session.initialize()
        assert init["result"]["serverInfo"]["name"] == "loci-memory"
        session.notify("notifications/initialized")

        tools = session.request("tools/list")["result"]["tools"]
        assert sorted(t["name"] for t in tools) == EXPECTED_TOOLS

        assert _parse_tool_text(session.call_tool("loci_stats", {}))["state_count"] == 0
        obs1 = session.call_tool(
            "loci_observe", {"x": 0.2, "y": 0.2, "z": 0.2, "t": 1_000, "embedding": V_A}
        )
        obs2 = session.call_tool(
            "loci_observe", {"x": 0.2, "y": 0.2, "z": 0.2, "t": 2_000, "embedding": V_ORTHO}
        )
        assert obs1["isError"] is False and obs2["isError"] is False

        nov = session.call_tool(
            "loci_novelty", {"x": 0.2, "y": 0.2, "z": 0.2, "t": 1_000, "embedding": V_A}
        )
        assert _parse_tool_text(nov)["novelty"] == pytest.approx(0.0, abs=1e-6)

        rec = session.call_tool("loci_recall", {"x": 0.2, "y": 0.2, "z": 0.2, "radius": 0.1})
        assert _parse_tool_text(rec)["count"] == 2

        diff = session.call_tool("loci_diff", {"t1": 1_000, "t2": 2_000, "threshold": 0.2})
        assert _parse_tool_text(diff)["changed_count"] == 1

        stats = _parse_tool_text(session.call_tool("loci_stats", {}))
        assert stats["state_count"] == 2
        assert stats["query_count"] == 3


def test_stdout_hygiene_redirects_print_and_logging() -> None:
    with _StdioSession([sys.executable, "-c", _HYGIENE_LAUNCHER]) as session:
        session.initialize()
        session.notify("notifications/initialized")
        res = session.call_tool("noisy", {})
        assert res["isError"] is False
        assert _parse_tool_text(res) == {"ok": True}
    assert "stray stdout print" in session.stderr
    assert "stray log warning" in session.stderr


def test_console_script_smoke() -> None:
    script = Path(sys.executable).parent / "loci-mcp"
    if not script.exists():
        pytest.skip("loci-mcp console script not installed next to sys.executable")

    help_proc = subprocess.run(
        [str(script), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "loci-mcp" in help_proc.stdout
    assert "--transport" in help_proc.stdout

    with _StdioSession([str(script)]) as session:
        init = session.initialize()
        assert init["result"]["serverInfo"]["name"] == "loci-memory"
        session.notify("notifications/initialized")
        tools = session.request("tools/list")["result"]["tools"]
        assert sorted(t["name"] for t in tools) == EXPECTED_TOOLS


def test_loci_diff_appearance_repro_over_stdio() -> None:
    with _StdioSession([sys.executable, "-m", "loci.mcp.server"]) as session:
        session.initialize()
        session.notify("notifications/initialized")

        obs1 = session.call_tool(
            "loci_observe",
            {"x": 0.2, "y": 0.2, "z": 0.2, "t": 1_000, "embedding": V_A},
        )
        obs2 = session.call_tool(
            "loci_observe",
            {"x": 0.8, "y": 0.8, "z": 0.2, "t": 5_000, "embedding": V_B},
        )
        assert obs1["isError"] is False and obs2["isError"] is False

        diff = session.call_tool("loci_diff", {"t1": 2_000, "t2": 6_000, "threshold": 0.2})
        assert diff["isError"] is False
        diff_data = _parse_tool_text(diff)
        assert diff["structuredContent"] == diff_data
        assert diff_data["total_cells_compared"] == 1
        assert diff_data["changed_count"] == 1
        entry = diff_data["changed_cells"][0]
        assert entry["cell"] == [12, 12, 3]
        assert entry["change"] == "appeared"
        assert entry["distance"] == pytest.approx(1.0)
        assert entry["cosine_similarity"] == pytest.approx(0.0)
        assert entry["before"] is None
        assert entry["after"]["id"] == _parse_tool_text(obs2)["id"]
        assert [c["cell"] for c in diff_data["changed_cells"]] != [[3, 3, 3]]


def test_loci_diff_moved_object_over_stdio() -> None:
    with _StdioSession([sys.executable, "-m", "loci.mcp.server"]) as session:
        session.initialize()
        session.notify("notifications/initialized")

        # Object observed at cell A (<= t1); later appears at cell C in (t1, t2].
        session.call_tool(
            "loci_observe",
            {
                "x": 0.2,
                "y": 0.2,
                "z": 0.2,
                "t": 1_000,
                "embedding": V_A,
                "metadata": {"obj": "cup"},
            },
        )
        # Unchanged landmark at cell B observed both <= t1 and in (t1, t2].
        session.call_tool(
            "loci_observe",
            {"x": 0.5, "y": 0.5, "z": 0.5, "t": 1_000, "embedding": V_C},
        )
        session.call_tool(
            "loci_observe",
            {"x": 0.5, "y": 0.5, "z": 0.5, "t": 5_000, "embedding": V_C},
        )
        obs_c = session.call_tool(
            "loci_observe",
            {
                "x": 0.8,
                "y": 0.8,
                "z": 0.2,
                "t": 5_000,
                "embedding": V_A,
                "metadata": {"obj": "cup"},
            },
        )

        diff = session.call_tool("loci_diff", {"t1": 2_000, "t2": 6_000, "threshold": 0.2})
        diff_data = _parse_tool_text(diff)
        assert diff["isError"] is False
        assert diff_data["total_cells_compared"] == 2
        assert diff_data["changed_count"] == 1
        cells = [tuple(c["cell"]) for c in diff_data["changed_cells"]]
        assert (3, 3, 3) not in cells  # A is NOT marked disappeared
        assert (8, 8, 8) not in cells  # B is unchanged
        entry = diff_data["changed_cells"][0]
        assert entry["cell"] == [12, 12, 3]
        assert entry["change"] == "appeared"
        assert entry["distance"] == pytest.approx(1.0)
        assert entry["cosine_similarity"] == pytest.approx(0.0)
        assert entry["before"] is None
        assert entry["after"]["id"] == _parse_tool_text(obs_c)["id"]


def test_fastmcp_backward_compat() -> None:
    pytest.importorskip("mcp")
    with _StdioSession([sys.executable, "-m", "loci.mcp", "--transport", "fastmcp"]) as session:
        init = session.initialize("2024-11-05")
        assert init["result"]["serverInfo"]["name"] == "loci-memory"
        session.notify("notifications/initialized")
        tools = session.request("tools/list")["result"]["tools"]
        assert sorted(t["name"] for t in tools) == EXPECTED_TOOLS
