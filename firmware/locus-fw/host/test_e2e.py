#!/usr/bin/env python3
"""End-to-end test: Python client -> PT-ISA frames -> simulator (same engine and protocol as the firmware)."""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pt_client import PTClient  # noqa: E402

SIM = os.path.join(HERE, "..", "sim", "build", "locus_sim")
S = 10**9


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def main():
    rnd = random.Random(7)
    dev = PTClient.simulator(SIM, capacity=16384)
    recs = {}
    t = 1_700_000_000 * S

    def put(pos, emb, **kw):
        nonlocal t
        rid, nov = dev.remember(pos, t, emb, **kw)
        recs[rid] = dict(pos=pos, t=t, emb=emb, label=kw.get("label", 0))
        t += S
        return rid, nov

    start = time.perf_counter()
    for _ in range(3000):
        put((rnd.randint(-10000, 10000), rnd.randint(-10000, 10000), rnd.randint(0, 2500)),
            [rnd.randint(-100, 100) for _ in range(128)], label=rnd.randrange(5))
    per = (time.perf_counter() - start) / 3000 * 1e6
    print(f"ok  remember: 3,000 records over the wire ({per:.0f} us round trip each, Python + pipe)")

    for qi in range(15):
        q = [rnd.randint(-100, 100) for _ in range(128)]
        cx, cy, h = rnd.randint(-9000, 9000), rnd.randint(-9000, 9000), rnd.randint(500, 4000)
        box = ((cx - h, cy - h, 0), (cx + h, cy + h, 2500))
        label = rnd.randrange(5) if qi % 3 == 0 else None
        t_range = (t - 1500 * S, t) if qi % 4 == 0 else None
        k = rnd.randint(1, 32)

        def ok(r):
            if not all(box[0][a] <= r["pos"][a] <= box[1][a] for a in range(3)):
                return False
            if label is not None and r["label"] != label:
                return False
            return t_range is None or t_range[0] <= r["t"] <= t_range[1]

        hits = dev.recall(q, box=box, label=label, t_range=t_range, k=k)
        ref = sorted((dot(q, r["emb"]) for r in recs.values() if ok(r)), reverse=True)[:k]
        assert [h.score for h in hits] == ref, qi
        assert all(ok(recs[h.id]) for h in hits)
    print("ok  recall: 15 box/label/time queries match a Python brute force")

    first = next(iter(recs))
    emb = recs[first]["emb"]
    moved = (12345, -2345, 1000)
    moved_id, _ = put(moved, emb, label=recs[first]["label"])
    assert dev.where(emb, k=4)[0].pos == moved
    print("ok  where: the same object seen again elsewhere -> newest location first")

    assert dev.novelty(moved, emb) <= 2
    assert dev.novelty((40000, 40000, 0), emb) == 255
    assert dev.novelty(moved, emb, predicted=[-x for x in emb]) >= 250
    print("ok  novelty: familiar 0, empty place 255, world model wrong 255")

    seqs = list(range(12))
    rnd.shuffle(seqs)
    for s in seqs:
        put((s * 100, 0, 0), [rnd.randint(-100, 100) for _ in range(128)], traj_id=42, traj_seq=s)
    assert [h.score for h in dev.trajectory(42)] == list(range(12))
    print("ok  trajectory: shuffled points return in order")

    assert dev.tag(moved_id, -100, reflex=True, radius_mm=400) is not None
    far = (moved[0] + 5000, moved[1], moved[2])
    assert dev.pose(far) is False
    assert dev.pose((moved[0] + 100, moved[1], moved[2])) is True
    assert dev.pose((0, 0, 0)) is True                       # latched
    dev.reflex_clear()
    assert dev.pose(far) is False
    dev.reflex_disarm()
    print("ok  reflex: tagged danger zone trips the e-stop, latches, clears")

    victim = list(recs)[10]
    vp = recs[victim]["pos"]
    assert dev.forget(victim) == 1
    near = ((vp[0] - 1, vp[1] - 1, vp[2] - 1), (vp[0] + 1, vp[1] + 1, vp[2] + 1))
    assert all(h.id != victim for h in dev.recall(recs[victim]["emb"], box=near, k=8))
    gone = dev.forget(box=((-2000, -2000, 0), (2000, 2000, 2500)))
    assert gone > 0
    print(f"ok  forget: by id, then {gone} records in a 4 m box")

    before = dev.memory_stats()
    r = dev.sleep(budget_ms=0, min_age_s=600)
    after = dev.memory_stats()
    assert r["summaries"] > 0 and r["merged"] >= 2 * r["summaries"]
    assert after["live"] == before["live"] - r["merged"] + r["summaries"]
    print(f"ok  sleep: {r['merged']} old memories -> {r['summaries']} summaries")

    print("ok  stats:", {k: after[k] for k in ("live", "pinned", "summaries", "recalls")})
    dev.close()
    print("end-to-end passed")


if __name__ == "__main__":
    main()
