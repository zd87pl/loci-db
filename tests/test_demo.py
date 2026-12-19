"""Tests for `loci demo`, CLI metadata flags, and lazy import isolation."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest

import loci
from loci import cli as loci_cli
from loci.demo import format_demo_report

_FORBIDDEN_LAZY_MODULES = ("qdrant_client", "pydantic", "grpc", "httpx")


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )


def _loaded_forbidden_expr() -> str:
    prefixes = repr(_FORBIDDEN_LAZY_MODULES)
    return f"[m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in {prefixes})]"


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        loci_cli.main(["--version"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out.strip()
    assert out == f"loci {loci.__version__}"


def test_cli_help_lists_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        loci_cli.main(["--help"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "demo" in out
    assert "migrate-layout" in out


def test_cli_demo_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    loci_cli.main(["demo"])
    out = capsys.readouterr().out
    for expected in (
        "LOCI 60-second local demo",
        "room",
        "4D spatial query",
        "desk_chair",
        "laptop",
        "mug",
        "red_toolbox",
        "novelty",
        "NEW",
        "MOVED",
        "UNCHANGED",
        "ADDED",
        "Temporal diff",
        "Next steps",
    ):
        assert expected in out, f"missing {expected!r} in demo output:\n{out}"


def test_cli_demo_json_schema_and_invariants(capsys: pytest.CaptureFixture[str]) -> None:
    loci_cli.main(["demo", "--json"])
    raw = capsys.readouterr().out
    data: dict[str, Any] = json.loads(raw)

    assert {
        "scene_id",
        "baseline_count",
        "followup_count",
        "elapsed_ms",
        "spatial_query",
        "novelty",
        "diff",
    }.issubset(data.keys())

    assert data["scene_id"] == "room"
    assert data["baseline_count"] == 6
    assert data["followup_count"] == 7
    assert data["elapsed_ms"] > 0

    t0_objects = data["spatial_query"]["baseline"]["objects"]
    t1_objects = data["spatial_query"]["followup"]["objects"]
    assert "mug" in t0_objects
    assert "red_toolbox" not in t0_objects
    assert "red_toolbox" in t1_objects
    assert "mug" not in t1_objects

    novelty = data["novelty"]
    assert novelty["familiar"]["object"] == "desk_chair"
    assert novelty["familiar"]["novelty"] < 0.05
    assert novelty["added"]["object"] == "red_toolbox"
    assert novelty["added"]["novelty"] > 0.7
    assert novelty["moved"]["object"] == "mug"
    assert novelty["moved"]["status"] == "MOVED"
    assert novelty["added"]["status"] == "NEW"
    assert novelty["familiar"]["status"] == "familiar"
    assert novelty["moved"]["from"] == [0.22, 0.3, 0.45]
    assert novelty["moved"]["to"] == [0.74, 0.62, 0.45]

    diff = data["diff"]
    assert [item["object"] for item in diff["added"]] == ["red_toolbox"]
    assert diff["added"][0]["position"] == [0.3, 0.35, 0.45]
    assert len(diff["moved"]) == 1
    assert diff["moved"][0]["object"] == "mug"
    assert diff["moved"][0]["from"] == [0.22, 0.3, 0.45]
    assert diff["moved"][0]["to"] == [0.74, 0.62, 0.45]
    assert len(diff["unchanged"]) == 5


def test_format_demo_report_is_deterministic(capsys: pytest.CaptureFixture[str]) -> None:
    loci_cli.main(["demo", "--json"])
    result: dict[str, Any] = json.loads(capsys.readouterr().out)

    first = format_demo_report(result)
    second = format_demo_report(result)
    assert first == second


def test_lazy_imports_on_local_surface() -> None:
    code = (
        "import json, sys\n"
        "import loci\n"
        "from loci import LocalLociClient, WorldState\n"
        "import loci.demo\n"
        "from loci.payload_filters import extra_filter_to_memory\n"
        "assert extra_filter_to_memory(None) == {}\n"
        f"print(json.dumps({_loaded_forbidden_expr()}))\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout)
    assert loaded == [], f"unexpected eager imports: {loaded}"


def test_lazy_imports_on_cli_demo_json() -> None:
    code = (
        "import contextlib, io, json, sys\n"
        "from loci import cli\n"
        "buf = io.StringIO()\n"
        "with contextlib.redirect_stdout(buf):\n"
        "    cli.main(['demo', '--json'])\n"
        "payload = json.loads(buf.getvalue())\n"
        "assert payload['scene_id'] == 'room'\n"
        f"print(json.dumps({_loaded_forbidden_expr()}))\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout)
    assert loaded == [], f"unexpected eager imports during demo: {loaded}"


def test_lazy_export_compatibility() -> None:
    assert "LociClient" in loci.__all__
    assert "AsyncLociClient" in loci.__all__
    assert "LociClient" in dir(loci)
    assert "AsyncLociClient" in dir(loci)

    from loci.async_client import AsyncLociClient
    from loci.client import LociClient

    assert loci.LociClient is LociClient
    assert loci.AsyncLociClient is AsyncLociClient

    with pytest.raises(AttributeError):
        _ = loci.does_not_exist_export


def test_extra_filter_to_conditions_none_is_lazy() -> None:
    code = (
        "import json, sys\n"
        "from loci.payload_filters import extra_filter_to_conditions\n"
        "res = extra_filter_to_conditions(None)\n"
        "assert res == []\n"
        "print(json.dumps('qdrant_client' in sys.modules or "
        "any(m.startswith('qdrant_client.') for m in sys.modules)))\n"
    )
    proc = _run_python(code)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) is False


def test_cli_demo_json_moved_status_matches_text(capsys: pytest.CaptureFixture[str]) -> None:
    loci_cli.main(["demo"])
    text = capsys.readouterr().out
    loci_cli.main(["demo", "--json"])
    data: dict[str, Any] = json.loads(capsys.readouterr().out)

    mug_lines = [line for line in text.splitlines() if line.strip().startswith("mug ")]
    assert mug_lines and "MOVED" in mug_lines[0], text
    assert data["novelty"]["moved"]["status"] == "MOVED"
