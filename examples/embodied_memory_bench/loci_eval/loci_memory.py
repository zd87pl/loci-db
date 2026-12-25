"""LOCI 4D spatiotemporal memory adapter (loci-stdb 0.6.0, in-memory LocalLociClient)."""

from __future__ import annotations

import re

import numpy as np

from loci import LocalLociClient, WorldState

K = 6


def _norm(s):
    return re.sub(r"[^a-z]", "", (s or "").lower())


def is_event(s):
    m = (s.get("message") or "").lower()
    return (
        s.get("success") is False
        or s.get("action_type") == "HumanIntervention"
        or "human intervention" in m
        or "preference violation" in m
    )


def build(steps, img):
    xs = np.array([[s["pos"].get(k, 0.0) for k in "xyz"] for s in steps], float)
    lo, hi = xs.min(0), xs.max(0)
    xs = (xs - lo) / np.maximum(hi - lo, 1e-6)
    db = LocalLociClient(
        vector_size=img.shape[1],
        distance="cosine",
        decay_lambda=0.0,
        epoch_size_ms=10_000_000,
    )
    states = [
        WorldState(
            x=float(p[0]),
            y=float(p[1]),
            z=float(p[2]),
            timestamp_ms=1000 * (s["t"] + 1),
            vector=v.tolist(),
            scene_id=s["scene"],
            scale_level="frame",
            metadata={"t": s["t"]},
        )
        for s, p, v in zip(steps, xs, img, strict=True)
    ]
    db.insert_batch(states)
    return db


def retrieve(steps, img, q, instruction_objs, k=K):
    """Deterministic read policy. Inputs: history records + instruction object words only."""
    db = build(steps, img)
    hits = db.query_scored(q.tolist(), limit=len(steps))
    sim = {h.state.metadata["t"]: h.score for h in hits}
    v = np.array([sim.get(s["t"], 0.0) for s in steps])
    z = (v - v.mean()) / (v.std() + 1e-6)
    objs = [_norm(o) for o in instruction_objs]
    n_steps = len(steps)

    def score(s):
        in_note = any(o in _norm(s.get("note")) for o in objs)
        in_act = any(o in _norm(s.get("target") or "") or o in _norm(s.get("nl")) for o in objs)
        return (
            z[s["t"]]
            + 1.5 * in_note
            + 1.5 * in_act
            + 1.0 * (s["t"] / n_steps) * (in_note or in_act)
        )

    ranked = sorted(steps, key=score, reverse=True)
    chosen, cells = [], set()

    def cell(s):  # spatial de-duplication: ~0.5 m voxel + heading
        p = s["pos"]
        return (
            s["scene"],
            round(p.get("x", 0) * 2),
            round(p.get("z", 0) * 2),
            round((s.get("rot") or 0) / 90) % 4,
        )

    # latest-state: the most recent record in which the agent itself handled the target object
    handled = [s for s in steps if any(o in _norm(s.get("target") or "") for o in objs)]
    if handled:
        chosen.append(handled[-1])
        cells.add(cell(handled[-1]))
        nxt = [
            s
            for s in steps
            if s["t"] > handled[-1]["t"]
            and s["session"] == handled[-1]["session"]
            and s.get("action_type") == "PutObject"
        ]
        if nxt:
            chosen.append(nxt[0])
            cells.add(cell(nxt[0]))
    # event memory: most relevant failures / corrections
    for s in sorted([s for s in steps if is_event(s)], key=score, reverse=True)[:3]:
        if s not in chosen:
            chosen.append(s)
            cells.add(cell(s))
    for s in ranked:
        if len(chosen) >= k:
            break
        if s in chosen or cell(s) in cells:
            continue
        chosen.append(s)
        cells.add(cell(s))
    for s in ranked:
        if len(chosen) >= k:
            break
        if s not in chosen:
            chosen.append(s)
    return sorted(chosen[:k], key=lambda s: s["t"])


def uniform(steps, k=K):
    idx = np.unique(np.linspace(0, len(steps) - 1, min(k, len(steps))).round().astype(int))
    return [steps[i] for i in idx]
