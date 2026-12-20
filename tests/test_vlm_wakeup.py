"""Unit and integration tests for the Novelty-Triggered VLM Wakeup Gate."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from loci.local_client import LocalLociClient
from loci.schema import WorldState
from loci.vlm_wakeup import (
    ROI,
    GateConfig,
    GateDecision,
    GateStats,
    NoveltyVLMGate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VEC_SIZE = 8
ORIGIN = (0.25, 0.25, 0.25)
OTHER_CELL = (0.85, 0.85, 0.85)


def _basis(index: int, dim: int = VEC_SIZE) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _vec_at_novelty(target_novelty: float, dim: int = VEC_SIZE) -> list[float]:
    """Return a unit vector with exact cosine novelty ``target_novelty`` vs basis(0)."""
    cos_sim = max(-1.0, min(1.0, 1.0 - target_novelty))
    sin_sim = math.sqrt(max(0.0, 1.0 - cos_sim * cos_sim))
    vec = [0.0] * dim
    vec[0] = cos_sim
    vec[1] = sin_sim
    return vec


def _make_client(vector_size: int = VEC_SIZE) -> LocalLociClient:
    return LocalLociClient(
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=vector_size,
        decay_lambda=0.0,
        distance="cosine",
    )


# ---------------------------------------------------------------------------
# 1. Threshold triggering & warmup
# ---------------------------------------------------------------------------


def test_threshold_triggering_and_warmup() -> None:
    calls: list[tuple[Any, tuple[float, float, float], int, float, ROI | None]] = []

    def on_novelty(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> str:
        calls.append((frame, xyz, t, novelty, roi))
        return "vlm-ok"

    gate = NoveltyVLMGate(
        on_novelty=on_novelty,
        trigger_threshold=0.25,
        reset_threshold=0.15,
        warmup_frames=2,
        vector_size=VEC_SIZE,
    )

    # Warmup frames seed silently without invoking callback.
    d0 = gate.observe("f0", ORIGIN, 0, _basis(0))
    d1 = gate.observe("f1", ORIGIN, 1000, _basis(0))
    assert d0.triggered is False and d0.reason == "warmup"
    assert d1.triggered is False and d1.reason == "warmup"
    assert calls == []
    assert gate.stats.warmup_frames == 2

    # Below threshold stays silent.
    d2 = gate.observe("f2", ORIGIN, 2000, _vec_at_novelty(0.20))
    assert d2.triggered is False
    assert d2.reason == "below_threshold"
    assert d2.novelty_score == pytest.approx(0.20, abs=1e-4)
    assert calls == []

    # At/above threshold triggers.
    d3 = gate.observe("f3", ORIGIN, 3000, _vec_at_novelty(0.25))
    assert d3.triggered is True
    assert d3.reason == "triggered"
    assert d3.callback_result == "vlm-ok"
    assert len(calls) == 1

    # Above threshold with an orthogonal vector triggers again.
    d4 = gate.observe("f4", ORIGIN, 4000, _basis(2))
    assert d4.triggered is True
    assert d4.novelty_score == pytest.approx(1.0, abs=1e-4)
    assert len(calls) == 2


def test_empty_memory_triggers_on_first_frame_without_warmup() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        warmup_frames=0,
        vector_size=VEC_SIZE,
    )
    decision = gate.observe("first", ORIGIN, 0, _basis(0))
    assert decision.triggered is True
    assert decision.reason == "triggered"
    assert decision.novelty_score == pytest.approx(1.0, abs=1e-6)
    assert calls == ["first"]


# ---------------------------------------------------------------------------
# 2. Hysteresis (Schmitt trigger)
# ---------------------------------------------------------------------------


def test_hysteresis_prevents_flapping_until_reset() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        trigger_threshold=0.25,
        reset_threshold=0.125,
        warmup_frames=1,
        remember_on_wakeup=False,
        vector_size=VEC_SIZE,
    )

    # Seed baseline with basis(0).
    assert gate.observe("seed", ORIGIN, 0, _basis(0)).reason == "warmup"

    # First spike above trigger_threshold triggers and disarms.
    d1 = gate.observe("f1", ORIGIN, 1000, _vec_at_novelty(0.35))
    assert d1.triggered is True
    assert d1.reason == "triggered"

    # Hovering between reset and trigger does NOT trigger (hysteresis).
    d2 = gate.observe("f2", ORIGIN, 2000, _vec_at_novelty(0.20))
    assert d2.triggered is False
    assert d2.reason == "hysteresis"

    # Staying above trigger_threshold while disarmed STILL does NOT re-trigger.
    d3 = gate.observe("f3", ORIGIN, 3000, _vec_at_novelty(0.40))
    assert d3.triggered is False
    assert d3.reason == "hysteresis"

    # Score dropping to exact reset_threshold (0.125, exact in float64) re-arms without triggering.
    d4 = gate.observe("f4", ORIGIN, 4000, _vec_at_novelty(0.125))
    assert d4.triggered is False
    assert d4.reason == "below_threshold"

    # Next spike above trigger_threshold triggers again.
    d5 = gate.observe("f5", ORIGIN, 5000, _vec_at_novelty(0.35))
    assert d5.triggered is True
    assert d5.reason == "triggered"

    assert calls == ["f1", "f5"]
    assert gate.stats.suppressed_by_hysteresis == 2


# ---------------------------------------------------------------------------
# 3. Global cooldown (ms and frames)
# ---------------------------------------------------------------------------


def test_global_cooldown_ms() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        cooldown_ms=5000,
        warmup_frames=0,
        vector_size=VEC_SIZE,
    )

    assert gate.observe("f0", ORIGIN, 0, _basis(0)).triggered is True

    # Different cell and orthogonal vector still blocked by global cooldown_ms.
    d1 = gate.observe("f1", OTHER_CELL, 2000, _basis(1))
    assert d1.triggered is False
    assert d1.reason == "cooldown"

    d2 = gate.observe("f2", OTHER_CELL, 4999, _basis(2))
    assert d2.triggered is False
    assert d2.reason == "cooldown"

    # At boundary t=5000 cooldown expires and triggers.
    d3 = gate.observe("f3", OTHER_CELL, 5000, _basis(2))
    assert d3.triggered is True
    assert d3.reason == "triggered"

    assert calls == ["f0", "f3"]
    assert gate.stats.suppressed_by_cooldown == 2


def test_global_cooldown_frames() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        cooldown_frames=3,
        warmup_frames=0,
        vector_size=VEC_SIZE,
    )

    assert gate.observe("f0", ORIGIN, 0, _basis(0)).triggered is True

    # Frames 1 and 2 are within cooldown_frames=3 from frame 0.
    d1 = gate.observe("f1", OTHER_CELL, 10000, _basis(1))
    d2 = gate.observe("f2", OTHER_CELL, 20000, _basis(2))
    assert d1.triggered is False and d1.reason == "cooldown"
    assert d2.triggered is False and d2.reason == "cooldown"

    # Frame 3 is 3 frames after frame 0 -> allowed.
    d3 = gate.observe("f3", OTHER_CELL, 30000, _basis(3))
    assert d3.triggered is True
    assert d3.reason == "triggered"

    assert calls == ["f0", "f3"]
    assert gate.stats.suppressed_by_cooldown == 2


# ---------------------------------------------------------------------------
# 4. Per-spatial-cell cooldown (ms and frames)
# ---------------------------------------------------------------------------


def test_per_cell_cooldown_ms() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        cell_cooldown_ms=5000,
        warmup_frames=0,
        vector_size=VEC_SIZE,
    )

    assert gate.observe("a0", ORIGIN, 0, _basis(0)).triggered is True

    # Same cell blocked by cell cooldown.
    d_same = gate.observe("a1", ORIGIN, 2000, _basis(1))
    assert d_same.triggered is False
    assert d_same.reason == "cell_cooldown"

    # Different cell is allowed immediately.
    d_other = gate.observe("b0", OTHER_CELL, 2500, _basis(2))
    assert d_other.triggered is True
    assert d_other.reason == "triggered"

    # Same cell allowed again once cell_cooldown_ms elapses.
    d_same_ok = gate.observe("a2", ORIGIN, 5000, _basis(1))
    assert d_same_ok.triggered is True
    assert d_same_ok.reason == "triggered"

    assert calls == ["a0", "b0", "a2"]
    assert gate.stats.suppressed_by_cell_cooldown == 1


def test_per_cell_cooldown_frames() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        cell_cooldown_frames=3,
        warmup_frames=0,
        vector_size=VEC_SIZE,
    )

    # Frame 0: trigger in cell A.
    assert gate.observe("a0", ORIGIN, 0, _basis(0)).triggered is True
    # Frame 1: same cell A blocked.
    d1 = gate.observe("a1", ORIGIN, 10000, _basis(1))
    assert d1.triggered is False and d1.reason == "cell_cooldown"
    # Frame 2: different cell B allowed.
    d2 = gate.observe("b0", OTHER_CELL, 20000, _basis(2))
    assert d2.triggered is True and d2.reason == "triggered"
    # Frame 3: cell A cooldown expired (3 - 0 >= 3) -> allowed.
    d3 = gate.observe("a2", ORIGIN, 30000, _basis(1))
    assert d3.triggered is True and d3.reason == "triggered"

    assert calls == ["a0", "b0", "a2"]
    assert gate.stats.suppressed_by_cell_cooldown == 1


# ---------------------------------------------------------------------------
# 5. Debounce (min_consecutive_frames)
# ---------------------------------------------------------------------------


def test_debounce_rejects_spike_resets_and_triggers_on_nth_frame() -> None:
    calls: list[Any] = []
    gate = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: calls.append(f),
        trigger_threshold=0.25,
        reset_threshold=0.15,
        min_consecutive_frames=3,
        warmup_frames=1,
        vector_size=VEC_SIZE,
    )

    # Seed cell.
    assert gate.observe("seed", ORIGIN, 0, _basis(0)).reason == "warmup"

    # Single-frame transient spike rejected.
    s1 = gate.observe("spike", ORIGIN, 1000, _basis(1))
    assert s1.triggered is False and s1.reason == "debounce"

    # Return to normal resets streak.
    norm = gate.observe("norm", ORIGIN, 2000, _basis(0))
    assert norm.triggered is False and norm.reason == "below_threshold"

    # 2 consecutive novel frames are still debounced; 3rd triggers.
    d1 = gate.observe("n1", ORIGIN, 3000, _basis(2))
    d2 = gate.observe("n2", ORIGIN, 4000, _basis(2))
    d3 = gate.observe("n3", ORIGIN, 5000, _basis(2))
    assert d1.triggered is False and d1.reason == "debounce"
    assert d2.triggered is False and d2.reason == "debounce"
    assert d3.triggered is True and d3.reason == "triggered"

    assert calls == ["n3"]
    assert gate.stats.suppressed_by_debounce == 3


# ---------------------------------------------------------------------------
# 6. Persistent change learning ("latest" vs "historical")
# ---------------------------------------------------------------------------


def test_remember_on_wakeup_latest_vs_historical() -> None:
    # Mode "latest": reversion to previously seen baseline MUST trigger.
    latest_calls: list[Any] = []
    gate_latest = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: latest_calls.append(f),
        novelty_mode="latest",
        warmup_frames=1,
        remember_on_wakeup=True,
        vector_size=VEC_SIZE,
    )
    assert gate_latest.observe("base", ORIGIN, 0, _basis(0)).reason == "warmup"
    # Identical baseline is silent.
    assert gate_latest.observe("base2", ORIGIN, 1000, _basis(0)).triggered is False
    # New change triggers and is learned.
    assert gate_latest.observe("chg", ORIGIN, 2000, _basis(1)).triggered is True
    # Subsequent identical changed frame is silenced.
    assert gate_latest.observe("chg2", ORIGIN, 3000, _basis(1)).triggered is False
    # Another genuinely new change triggers again.
    assert gate_latest.observe("chg3", ORIGIN, 4000, _basis(2)).triggered is True
    # Reversion back to original baseline triggers in "latest" mode.
    rev_latest = gate_latest.observe("revert", ORIGIN, 5000, _basis(0))
    assert rev_latest.triggered is True
    assert rev_latest.reason == "triggered"
    assert latest_calls == ["chg", "chg3", "revert"]

    # Mode "historical": reversion to previously seen baseline does NOT trigger.
    hist_calls: list[Any] = []
    gate_hist = NoveltyVLMGate(
        on_novelty=lambda f, xyz, t, s, roi: hist_calls.append(f),
        novelty_mode="historical",
        warmup_frames=1,
        remember_on_wakeup=True,
        vector_size=VEC_SIZE,
    )
    assert gate_hist.observe("base", ORIGIN, 0, _basis(0)).reason == "warmup"
    assert gate_hist.observe("chg", ORIGIN, 1000, _basis(1)).triggered is True
    assert gate_hist.observe("chg2", ORIGIN, 2000, _basis(1)).triggered is False
    rev_hist = gate_hist.observe("revert", ORIGIN, 3000, _basis(0))
    assert rev_hist.triggered is False
    assert rev_hist.reason == "below_threshold"
    assert hist_calls == ["chg"]


# ---------------------------------------------------------------------------
# 7. Callback arguments, ROI override, derive_roi=False
# ---------------------------------------------------------------------------


def test_callback_args_and_roi_handling() -> None:
    received: list[tuple[Any, tuple[float, float, float], int, float, ROI | None]] = []

    def cb(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> dict[str, Any]:
        received.append((frame, xyz, t, novelty, roi))
        return {"ok": True}

    gate = NoveltyVLMGate(on_novelty=cb, cell_resolution=4, vector_size=VEC_SIZE)
    d_auto = gate.observe("auto", (0.1, 0.3, 0.6), 1234, _basis(0))
    assert d_auto.triggered is True
    assert isinstance(d_auto.roi, ROI)
    roi_dict = d_auto.roi.to_dict()
    assert set(roi_dict.keys()) >= {"x_min", "x_max", "y_min", "y_max", "z_min", "z_max", "cell"}
    assert d_auto.roi.cell == d_auto.cell
    assert received[0] == ("auto", (0.1, 0.3, 0.6), 1234, d_auto.novelty_score, d_auto.roi)

    custom_roi = ROI(
        x_min=0.0,
        x_max=0.5,
        y_min=0.1,
        y_max=0.6,
        z_min=0.2,
        z_max=0.7,
        cell=(1, 2, 3),
    )
    d_custom = gate.observe("custom", (0.8, 0.8, 0.8), 2000, _basis(1), roi=custom_roi)
    assert d_custom.triggered is True
    assert d_custom.roi == custom_roi
    assert received[1][4] == custom_roi

    gate_no_roi = NoveltyVLMGate(on_novelty=cb, derive_roi=False, vector_size=VEC_SIZE)
    d_none = gate_no_roi.observe("none", ORIGIN, 3000, _basis(2))
    assert d_none.triggered is True
    assert d_none.roi is None
    assert received[2][4] is None


# ---------------------------------------------------------------------------
# 8. Async callback support
# ---------------------------------------------------------------------------


def test_observe_async_with_async_and_sync_callbacks() -> None:
    seen: list[str] = []

    async def async_cb(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> str:
        await asyncio.sleep(0)
        seen.append(f"async:{frame}")
        return f"res:{frame}"

    def sync_cb(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> str:
        seen.append(f"sync:{frame}")
        return f"sync-res:{frame}"

    async def _run() -> None:
        g_async = NoveltyVLMGate(on_novelty=async_cb, vector_size=VEC_SIZE)
        d1 = await g_async.observe_async("f1", ORIGIN, 0, _basis(0))
        assert d1.triggered is True
        assert d1.callback_result == "res:f1"

        g_sync = NoveltyVLMGate(on_novelty=sync_cb, vector_size=VEC_SIZE)
        d2 = await g_sync.observe_async("f2", ORIGIN, 0, _basis(0))
        assert d2.triggered is True
        assert d2.callback_result == "sync-res:f2"

    asyncio.run(_run())
    assert seen == ["async:f1", "sync:f2"]


def test_sync_observe_rejects_awaitable_callback() -> None:
    async def async_cb(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> str:
        return "async"

    gate = NoveltyVLMGate(on_novelty=async_cb, vector_size=VEC_SIZE)
    with pytest.raises(TypeError, match="observe_async"):
        gate.observe("f1", ORIGIN, 0, _basis(0))


# ---------------------------------------------------------------------------
# 9. Callback error handling
# ---------------------------------------------------------------------------


def test_callback_error_policy_raise_allows_retry() -> None:
    attempts = 0

    def flaky_cb(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient vlm failure")
        return "recovered"

    gate = NoveltyVLMGate(
        on_novelty=flaky_cb,
        callback_error_policy="raise",
        warmup_frames=1,
        remember_on_wakeup=True,
        vector_size=VEC_SIZE,
    )
    gate.observe("seed", ORIGIN, 0, _basis(0))

    with pytest.raises(RuntimeError, match="transient vlm failure"):
        gate.observe("chg", ORIGIN, 1000, _basis(1))

    # Frame must NOT have been learned on failure, so retrying triggers again.
    d_retry = gate.observe("chg_retry", ORIGIN, 2000, _basis(1))
    assert d_retry.triggered is True
    assert d_retry.callback_result == "recovered"
    assert attempts == 2


def test_callback_error_policy_suppress_logs_and_returns_decision(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def failing_cb(
        frame: Any,
        xyz: tuple[float, float, float],
        t: int,
        novelty: float,
        roi: ROI | None,
    ) -> None:
        raise ValueError("boom")

    gate = NoveltyVLMGate(
        on_novelty=failing_cb,
        callback_error_policy="suppress",
        vector_size=VEC_SIZE,
    )
    with caplog.at_level(logging.WARNING):
        decision = gate.observe("f0", ORIGIN, 0, _basis(0))

    assert decision.triggered is True
    assert decision.reason == "triggered"
    assert isinstance(decision.callback_error, ValueError)
    assert str(decision.callback_error) == "boom"
    assert gate.stats.callback_errors == 1
    assert any(rec.levelno >= logging.WARNING for rec in caplog.records)


# ---------------------------------------------------------------------------
# 10. Stats accounting & reset_stats
# ---------------------------------------------------------------------------


def test_stats_accounting_and_reset() -> None:
    gate = NoveltyVLMGate(
        warmup_frames=1,
        trigger_threshold=0.25,
        reset_threshold=0.15,
        cooldown_frames=2,
        vector_size=VEC_SIZE,
    )

    gate.observe("seed", ORIGIN, 0, _basis(0))  # warmup
    gate.observe("same", ORIGIN, 1000, _basis(0))  # below_threshold
    gate.observe("chg1", ORIGIN, 2000, _basis(1))  # triggered
    gate.observe("cool", OTHER_CELL, 3000, _basis(2))  # cooldown
    gate.observe("chg2", OTHER_CELL, 4000, _basis(2))  # triggered

    stats: GateStats = gate.stats
    assert stats.frames_seen == 5
    assert stats.vlm_calls == 2
    assert stats.calls_saved == 3
    assert stats.warmup_frames == 1
    assert stats.suppressed_below_threshold == 1
    assert stats.suppressed_by_cooldown == 1
    assert stats.savings_pct == pytest.approx(60.0)
    assert stats.latency_mean_ms >= 0.0
    assert stats.latency_p50_ms >= 0.0
    assert stats.latency_p99_ms >= stats.latency_p50_ms

    as_dict = stats.to_dict()
    for key in (
        "frames_seen",
        "vlm_calls",
        "calls_saved",
        "savings_pct",
        "warmup_frames",
        "suppressed_below_threshold",
        "suppressed_by_hysteresis",
        "suppressed_by_debounce",
        "suppressed_by_cooldown",
        "suppressed_by_cell_cooldown",
        "callback_errors",
        "latency_p50_ms",
        "latency_p99_ms",
        "latency_mean_ms",
    ):
        assert key in as_dict

    gate.reset_stats()
    reset = gate.stats
    assert reset.frames_seen == 0
    assert reset.vlm_calls == 0
    assert reset.calls_saved == 0
    assert reset.savings_pct == 0.0
    assert reset.latency_mean_ms == 0.0
    assert reset.latency_p50_ms == 0.0
    assert reset.latency_p99_ms == 0.0


# ---------------------------------------------------------------------------
# 11. Pre-populated LocalLociClient compatibility
# ---------------------------------------------------------------------------


def test_prepopulated_local_client_compatibility() -> None:
    client = _make_client()
    client.insert(
        WorldState(
            x=ORIGIN[0],
            y=ORIGIN[1],
            z=ORIGIN[2],
            timestamp_ms=100,
            vector=_basis(0),
            scene_id="room",
            scale_level="frame",
        )
    )

    gate = NoveltyVLMGate(
        client=client,
        scene_id="room",
        scale_level="frame",
        warmup_frames=0,
        novelty_mode="latest",
    )
    assert gate.client is client

    # Matches pre-populated state -> silent.
    d_same = gate.observe("same", ORIGIN, 1000, _basis(0))
    assert d_same.triggered is False
    assert d_same.reason == "below_threshold"

    # Different state -> triggers.
    d_new = gate.observe("new", ORIGIN, 2000, _basis(1))
    assert d_new.triggered is True
    assert isinstance(d_new, GateDecision)

    # Reversion to pre-populated baseline triggers in "latest" mode.
    d_rev = gate.observe("rev", ORIGIN, 3000, _basis(0))
    assert d_rev.triggered is True


# ---------------------------------------------------------------------------
# 12. Demo scenario tests (examples/vlm_wakeup_demo.py)
# ---------------------------------------------------------------------------


def _load_demo_module() -> Any:
    import importlib.util

    demo_path = REPO_ROOT / "examples" / "vlm_wakeup_demo.py"
    spec = importlib.util.spec_from_file_location("vlm_wakeup_demo", demo_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_demo_recall_savings_and_false_wakeups() -> None:
    demo = _load_demo_module()
    result = demo.run_demo()

    assert result["total_frames"] == 1000
    assert result["real_changes"] == 3
    assert result["detected_changes"] == 3
    assert result["recall_pct"] == 100.0
    assert result["false_wakeups"] == 0
    assert result["savings_pct"] >= 98.0
    assert result["vlm_calls"] == 3
    assert result["calls_saved"] == result["total_frames"] - result["vlm_calls"]

    for event in result["events"]:
        assert event["detected"] is True
        assert 0 <= event["delay_frames"] <= result["recall_window_frames"]


def test_demo_is_deterministic_across_runs() -> None:
    demo = _load_demo_module()
    r1 = demo.run_demo()
    r2 = demo.run_demo()

    # Strip wall-clock latency measurements before comparing.
    r1_det = {k: v for k, v in r1.items() if k != "latency_ms"}
    r2_det = {k: v for k, v in r2.items() if k != "latency_ms"}
    assert r1_det == r2_det


def test_demo_cli_json_output() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "vlm_wakeup_demo.py"), "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["total_frames"] == 1000
    assert payload["real_changes"] == 3
    assert payload["detected_changes"] == 3
    assert payload["recall_pct"] == 100.0
    assert payload["false_wakeups"] == 0
    assert payload["savings_pct"] >= 98.0
    assert len(payload["events"]) == 3
    assert "latency_ms" in payload
    assert "suppression" in payload


# ---------------------------------------------------------------------------
# 13. Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"trigger_threshold": 0.0},
        {"trigger_threshold": -0.1},
        {"trigger_threshold": 1.1},
        {"reset_threshold": -0.01},
        {"trigger_threshold": 0.2, "reset_threshold": 0.3},
        {"cooldown_ms": -1},
        {"cooldown_frames": -1},
        {"cell_cooldown_ms": -1},
        {"cell_cooldown_frames": -1},
        {"min_consecutive_frames": 0},
        {"novelty_mode": "invalid"},
        {"callback_error_policy": "ignore"},
        {"cell_resolution": 0},
        {"spatial_radius": 0.0},
        {"spatial_radius": 1.5},
        {"warmup_frames": -1},
        {"retrieval_limit": 0},
        {"latency_window": 0},
    ],
)
def test_config_validation_rejects_bad_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GateConfig(**kwargs)


def test_unknown_config_override_raises_type_error() -> None:
    with pytest.raises(TypeError):
        NoveltyVLMGate(does_not_exist=123)


def test_config_replace_with_overrides() -> None:
    base = GateConfig(trigger_threshold=0.3, reset_threshold=0.1, vector_size=VEC_SIZE)
    gate = NoveltyVLMGate(config=base, trigger_threshold=0.4)
    assert gate.config.trigger_threshold == 0.4
    assert gate.config.reset_threshold == 0.1
    assert base.trigger_threshold == 0.3


@pytest.mark.parametrize(
    "bad_xyz",
    [
        (0.5, 0.5),
        (0.5, 0.5, 0.5, 0.5),
        (-0.01, 0.5, 0.5),
        (0.5, 1.01, 0.5),
        (float("nan"), 0.5, 0.5),
        (float("inf"), 0.5, 0.5),
    ],
)
def test_observe_rejects_bad_xyz(bad_xyz: Any) -> None:
    gate = NoveltyVLMGate(vector_size=VEC_SIZE)
    with pytest.raises((ValueError, TypeError)):
        gate.observe("f", bad_xyz, 0, _basis(0))


@pytest.mark.parametrize("bad_t", [True, False, -1, 1.5, "100"])
def test_observe_rejects_bad_timestamp(bad_t: Any) -> None:
    gate = NoveltyVLMGate(vector_size=VEC_SIZE)
    with pytest.raises((ValueError, TypeError)):
        gate.observe("f", ORIGIN, bad_t, _basis(0))


@pytest.mark.parametrize(
    "bad_emb",
    [
        [],
        [1.0, 0.0],  # wrong dimension
        [float("nan")] * VEC_SIZE,
        [float("inf")] * VEC_SIZE,
        "not-a-vector",
        b"bytesvec",
    ],
)
def test_observe_rejects_bad_embedding(bad_emb: Any) -> None:
    gate = NoveltyVLMGate(vector_size=VEC_SIZE)
    with pytest.raises((ValueError, TypeError)):
        gate.observe("f", ORIGIN, 0, bad_emb)


# ---------------------------------------------------------------------------
# 14. Pure-local lazy import isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stmt",
    [
        "import sys; import loci.vlm_wakeup; assert 'qdrant_client' not in sys.modules",
        "import sys; from loci import NoveltyVLMGate; assert 'qdrant_client' not in sys.modules",
    ],
)
def test_lazy_import_does_not_load_qdrant_client(stmt: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", stmt],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


# ---------------------------------------------------------------------------
# 15. Zero network
# ---------------------------------------------------------------------------


def test_gate_and_demo_perform_zero_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("network socket access is forbidden")

    monkeypatch.setattr(socket, "socket", fail_socket)

    gate = NoveltyVLMGate(warmup_frames=1, vector_size=VEC_SIZE)
    gate.observe("seed", ORIGIN, 0, _basis(0))
    assert gate.observe("same", ORIGIN, 1000, _basis(0)).triggered is False
    assert gate.observe("chg", ORIGIN, 2000, _basis(1)).triggered is True

    demo = _load_demo_module()
    result = demo.run_demo()
    assert result["recall_pct"] == 100.0
