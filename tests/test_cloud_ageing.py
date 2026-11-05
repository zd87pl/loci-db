"""Cloud conformance for memory that ages: consolidation and retention.

``cloud/workers/test/ageing-golden.json`` holds numpy draws, ``consolidate_states``
cases and long-run streams.  This module checks that numpy and the library
produce exactly its expectations, and that ``LociClient`` in cloud mode sends
its policies and reads summaries back like the library, against a fake server.
``cloud/workers/test/ageing.test.ts`` runs the same file through the Worker,
whose consolidation is a port of the library's (numpy's seeded k-means start
included).  Regenerate the expectations from the library with::

    LOCI_REGEN_GOLDEN=1 pytest tests/test_cloud_ageing.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_cloud_conformance import KEY, _FakeWorker

from loci import LocalLociClient, LociClient, WorldState
from loci.temporal.consolidation import ConsolidationPolicy, consolidate_states
from loci.temporal.retention import RetentionPolicy

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "cloud/workers/test/ageing-golden.json"
GOLDEN: dict[str, Any] = json.loads(GOLDEN_PATH.read_text())
REGEN = bool(os.environ.get("LOCI_REGEN_GOLDEN"))
LISTING = [1.0, 0.0, 0.0, 0.0]


def _state(s: dict, base_ms: int = 0) -> WorldState:
    return WorldState(
        x=s["x"],
        y=s["y"],
        z=s["z"],
        timestamp_ms=base_ms + s.get("dt_ms", s.get("timestamp_ms", 0)),
        vector=[float(v) for v in s["vector"]],
        scene_id=s["scene_id"],
        scale_level=s.get("scale_level", "patch"),
        confidence=s.get("confidence", 1.0),
        metadata=s.get("metadata", {}),
    )


def _summary(s: WorldState) -> dict[str, Any]:
    return {
        "scene_id": s.scene_id,
        "scale_level": s.scale_level,
        "timestamp_ms": s.timestamp_ms,
        "x": s.x,
        "y": s.y,
        "z": s.z,
        "confidence": s.confidence,
        "vector": list(s.vector),
        "metadata": s.metadata,
    }


def _assert_summaries(got: list[dict], want: list[dict]) -> None:
    exact = ("scene_id", "scale_level", "timestamp_ms", "metadata")
    assert [{k: s[k] for k in exact} for s in got] == [{k: s[k] for k in exact} for s in want]
    for g, w in zip(got, want, strict=True):
        assert [g[k] for k in "xyz"] + [g["confidence"]] == pytest.approx(
            [w[k] for k in "xyz"] + [w["confidence"]], abs=1e-9
        )
        assert g["vector"] == pytest.approx(w["vector"], abs=1e-6)


def _policies(case: dict) -> tuple[ConsolidationPolicy | None, RetentionPolicy | None]:
    c, r = case["policy"]["consolidation"], case["policy"]["retention"]
    return (ConsolidationPolicy(**c) if c else None, RetentionPolicy(**r) if r else None)


# ── The port's building blocks ──────────────────────────────────────────────


def test_rng_draws_match_numpy():
    for case in GOLDEN["rng"]:
        rng = np.random.default_rng(case["seed"])
        draws = [rng.choice(n, size=k, replace=False).tolist() for n, k in case["draws"]]
        if REGEN:
            case["expect"] = draws
        assert draws == case["expect"], case["seed"]


def test_consolidation_cases_match_the_library():
    for case in GOLDEN["consolidation"]:
        policy = ConsolidationPolicy(**case["policy"])
        states = [_state(s) for s in case["states"]]
        got = [_summary(s) for s in consolidate_states(states, policy, seed=case["seed"])]
        if REGEN:
            case["expect"] = got
        _assert_summaries(got, case["expect"])


# ── Long runs: the library, and cloud mode ──────────────────────────────────


def _snapshot(client: Any, key_of: dict[str, str]) -> tuple[list[str], list[dict]]:
    """Raw keys left and summaries, read back through query as the SDK sees them."""
    rows = client.query(vector=LISTING, limit=1000)
    raw = sorted(key_of[s.id] for s in rows if not s.metadata.get("consolidated"))
    summaries = [_summary(s) for s in rows if s.metadata.get("consolidated")]
    summaries.sort(key=lambda s: (s["scene_id"], s["timestamp_ms"], s["x"]))
    return raw, summaries


def _run_long(client: Any, case: dict) -> dict[str, Any]:
    by_key = {s["key"]: s for s in case["states"]}
    key_of: dict[str, str] = {}
    counts = []
    for write in case["writes"]:
        states = [_state(by_key[k], case["base_ms"]) for k in write]
        ids = [client.insert(states[0])] if len(states) == 1 else client.insert_batch(states)
        key_of.update(zip(ids, write, strict=True))
        raw, summaries = _snapshot(client, key_of)
        counts.append([len(raw), len(summaries)])
    raw, summaries = _snapshot(client, key_of)
    queries = []
    for q in case["queries"]:
        hits = client.query(vector=[float(v) for v in q["vector"]], limit=q["limit"])
        queries.append([key_of.get(s.id) or f"summary:{s.scene_id}:{s.timestamp_ms}" for s in hits])
    return {"counts": counts, "raw": raw, "summaries": summaries, "queries": queries}


def _assert_long(got: dict[str, Any], case: dict) -> None:
    assert got["counts"] == case["expect"]["counts"], case["name"]
    assert got["raw"] == case["expect"]["raw"], case["name"]
    _assert_summaries(got["summaries"], case["expect"]["summaries"])
    assert got["queries"] == [q["expect"] for q in case["queries"]], case["name"]


@pytest.mark.parametrize("case", GOLDEN["long_run"], ids=lambda c: c["name"])
def test_long_run_library_matches_golden(case):
    consolidation, retention = _policies(case)
    client = LocalLociClient(
        vector_size=4,
        epoch_size_ms=case["epoch_ms"],
        consolidation_policy=consolidation,
        retention_policy=retention,
    )
    got = _run_long(client, case)
    if REGEN:
        case["expect"] = {k: got[k] for k in ("counts", "raw", "summaries")}
        for q, keys in zip(case["queries"], got["queries"], strict=True):
            q["expect"] = keys
        GOLDEN_PATH.write_text(json.dumps(GOLDEN, indent=1) + "\n")
    _assert_long(got, case)


@pytest.mark.parametrize("case", GOLDEN["long_run"], ids=lambda c: c["name"])
def test_long_run_cloud_mode_matches_golden(case):
    """Cloud mode sends the client's policies before its first write, then ages on the server."""
    consolidation, retention = _policies(case)
    fake = _FakeWorker()
    fake.thread.start()
    try:
        client = LociClient(
            base_url=fake.base_url,
            api_key=KEY,
            vector_size=4,
            epoch_size_ms=case["epoch_ms"],
            consolidation_policy=consolidation,
            retention_policy=retention,
        )
        _assert_long(_run_long(client, case), case)
    finally:
        fake.server.shutdown()
        fake.server.server_close()
    paths = [r["path"].rsplit("/", 1)[1] for r in fake.requests]
    assert paths[0] == "policy" and paths.count("policy") == 1
    assert fake.requests[0]["body"] == {
        "epoch_size_ms": case["epoch_ms"],
        "consolidation": case["policy"]["consolidation"],
        "retention": case["policy"]["retention"],
    }


def test_cloud_mode_without_policies_sends_none():
    fake = _FakeWorker()
    fake.thread.start()
    try:
        client = LociClient(base_url=fake.base_url, api_key=KEY, vector_size=4)
        case = GOLDEN["long_run"][0]
        client.insert(_state(case["states"][0], case["base_ms"]))
    finally:
        fake.server.shutdown()
        fake.server.server_close()
    assert [r["path"].rsplit("/", 1)[1] for r in fake.requests] == ["insert"]
