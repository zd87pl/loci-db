"""Rover motion-safety rules (no hardware): gamepad dead-man, turn axis, API guard."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")

from demo_spatial.rover.robot import Gamepad  # noqa: E402


def _pad(turn_code=2):
    calls = []
    pad = Gamepad(lambda vx, vy, wz, source="gamepad": calls.append((vx, vy, wz)))
    pad._stop.set()  # no device threads; we drive _tick by hand below
    time.sleep(0.15)
    pad._stop.clear()
    pad.info = {c: (0, 255) for c in range(6)}
    pad.turn_code = turn_code
    pad.active = True
    return pad, calls


def _run_tick(pad, seconds):
    import threading

    pad._stop.clear()
    th = threading.Thread(target=pad._tick, daemon=True)
    th.start()
    time.sleep(seconds)
    pad._stop.set()
    th.join(1)


def test_turn_axis_comes_from_capabilities_not_from_reported_axes():
    # XInput: ABS_Z (2) is the left trigger, the right stick X is ABS_RX (3)
    assert Gamepad.pick_turn_axis({0, 1, 2, 3, 4, 5}) == 3
    # SHANWAN / Android: right stick on ABS_Z / ABS_RZ, no ABS_RX
    assert Gamepad.pick_turn_axis({0, 1, 2, 5, 16, 17}) == 2


def test_resting_xinput_trigger_does_not_turn():
    pad, _ = _pad(turn_code=Gamepad.pick_turn_axis({0, 1, 2, 3, 4, 5}))
    pad.axes = {2: 0, 0: 128, 1: 128}  # trigger released (reads -1 if mistaken for a stick)
    assert pad.twist() == (0.0, 0.0, 0.0)


def test_stick_release_sends_an_explicit_stop():
    import threading

    pad, calls = _pad()
    pad.axes = {0: 128, 1: 0, 2: 128}  # full forward
    pad.last_event = time.monotonic()
    pad._stop.clear()
    th = threading.Thread(target=pad._tick, daemon=True)
    th.start()
    time.sleep(0.35)
    assert calls and calls[-1][0] > 0
    n = len(calls)
    pad.axes[1] = 128  # back to centre
    pad.last_event = time.monotonic()
    time.sleep(0.35)
    pad._stop.set()
    th.join(1)
    after = calls[n:]
    assert after[:1] == [(0.0, 0.0, 0.0)] and len(after) == 1  # one explicit stop, then silence


def test_silent_pad_stops_the_car():
    pad, calls = _pad()
    pad.STALE_S = 0.3
    pad.axes = {0: 128, 1: 0, 2: 128}  # stick held forward, then the pad goes quiet
    pad.last_event = time.monotonic()
    _run_tick(pad, 0.9)
    assert calls[-1] == (0.0, 0.0, 0.0) and pad.stale_stops == 1
    moving_after_stop = calls[calls.index((0.0, 0.0, 0.0)) :]
    assert set(moving_after_stop) == {(0.0, 0.0, 0.0)}


def test_api_guard_blocks_forged_requests_but_never_stop():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from demo_spatial.rover.api import make_router

    drives, stops, est = [], [], []
    rover = SimpleNamespace(
        drive=lambda vx, vy, wz, source: drives.append((vx, vy, wz)),
        stop=lambda: stops.append(1),
        estop=lambda on: est.append(on),
        chassis=SimpleNamespace(estopped=False),
    )
    src = SimpleNamespace(rover=rover)
    app = FastAPI()
    app.include_router(
        make_router(lambda: src, SimpleNamespace(), ".", ask=lambda t: {"answer": t})
    )
    c = TestClient(app)
    assert c.post("/api/rover/drive", json={"vx": 0.2}).status_code == 403
    assert c.post("/api/rover/ask", json={"text": "hi"}).status_code == 403
    assert c.post("/api/rover/new-run").status_code == 403
    assert c.post("/api/rover/estop", json={"on": False}).status_code == 403
    assert drives == [] and est == []
    # stopping is always allowed
    assert c.post("/api/rover/stop").status_code == 200 and stops == [1]
    assert c.post("/api/rover/estop", json={"on": True}).status_code == 200 and est == [True]
    # the page's header passes
    assert c.post("/api/rover/drive", json={"vx": 0.2}, headers={"x-rover": "1"}).status_code == 200
    assert drives == [(0.2, 0.0, 0.0)]


def test_reset_map_holds_the_scan_lock():
    import threading

    from demo_spatial.rover.robot import Rover
    from demo_spatial.rover.slam import GridSlam

    rv = Rover.__new__(Rover)  # no hardware
    rv._scan_lock, rv._pose_lock = threading.Lock(), threading.Lock()
    rv.slam = GridSlam()
    rv.odom = SimpleNamespace(take=lambda: (0.0, 0.0, 0.0))
    from collections import deque

    rv._pose_hist = deque([(1.0, 5.0, 5.0, 0.0)])
    old = rv.slam
    with rv._scan_lock:
        t = threading.Thread(target=rv.reset_map)
        t.start()
        time.sleep(0.1)
        assert rv.slam is old  # blocked while a scan is "in flight"
    t.join(1)
    assert rv.slam is not old and len(rv._pose_hist) == 0
