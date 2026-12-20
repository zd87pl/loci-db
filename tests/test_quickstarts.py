"""Execute the 60-second quickstart and robotics dry-run scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _run_script(relative: str, *args: str) -> subprocess.CompletedProcess[str]:
    script = EXAMPLES / relative
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )


def test_quickstart_60s_runs_and_reports_novelty() -> None:
    proc = _run_script("quickstart_60s.py")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "Act 1" in out
    assert "Act 2" in out
    assert "Act 3" in out
    assert "bench familiar" in out
    assert "mug at shelf" in out
    assert "novelty=1.00" in out
    assert "recall mug last seen" in out
    assert "Done in" in out


@pytest.mark.parametrize(
    ("script", "needle"),
    [
        ("ros2_novelty_node.py", "dry-run"),
        ("isaac_lab_memory_hook.py", "dry-run"),
        ("lerobot_memory_hook.py", "dry-run"),
    ],
)
def test_robotics_quickstarts_dry_run(script: str, needle: str) -> None:
    proc = _run_script(script, "--dry-run")
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert needle in proc.stdout
    assert "novelty=" in proc.stdout
    assert "recall" in proc.stdout
