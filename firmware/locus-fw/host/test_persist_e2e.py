#!/usr/bin/env python3
"""Persistence end to end against the simulator: restart it on the same journal file."""
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pt_client import PTClient  # noqa: E402

SIM = os.path.join(HERE, "..", "sim", "build", "locus_sim")
S = 10**9


def main():
    rnd = random.Random(3)
    path = os.path.join(tempfile.mkdtemp(), "journal.bin")
    emb = lambda: [rnd.randint(-100, 100) for _ in range(128)]          # noqa: E731
    t = 1_700_000_000 * S

    dev = PTClient.simulator(SIM, capacity=4096, journal=path)
    assert dev.persist_status()["enabled"] == 1 and dev.memory_stats()["live"] == 0
    for i in range(200):
        dev.remember((rnd.randint(-5000, 5000), rnd.randint(-5000, 5000), 500), t + i * S, emb())
    stairs_emb, cup_emb = emb(), emb()
    stairs, _ = dev.remember((1000, 2000, 0), t + 300 * S, stairs_emb, valence=-100, label=9)
    cup, _ = dev.remember((300, 400, 900), t + 301 * S, cup_emb, label=4)
    dev.tag(cup, 10, pin=True)
    assert dev.tag(stairs, -100, reflex=True, radius_mm=400) is not None
    st = dev.persist_status()
    assert st["slots_live"] == 5 and st["unsaved"] == 0, st             # two records, one rule, two copies of the counters
    dev.close()

    dev = PTClient.simulator(SIM, capacity=4096, journal=path)           # "reset"
    st = dev.persist_status()
    assert (st["restored_records"], st["restored_rules"], st["errors"]) == (2, 1, 0), st
    assert dev.memory_stats()["live"] == 2 and dev.memory_stats()["reflex_rules"] == 1
    hit = dev.where(cup_emb, label=4, k=1)[0]
    assert hit.id == cup and hit.pos == (300, 400, 900)
    assert dev.pose((1100, 2000, 0)) is True                             # the stop zone is live straight away
    dev.reflex_clear()
    assert dev.forget(stairs) == 1
    dev.reflex_disarm()
    dev.close()

    dev = PTClient.simulator(SIM, capacity=4096, journal=path)
    st = dev.persist_status()
    assert (st["restored_records"], st["restored_rules"]) == (1, 0), st
    assert dev.pose((1100, 2000, 0)) is False
    new_id, _ = dev.remember((0, 0, 0), t + 400 * S, emb())
    assert new_id > cup and new_id > stairs                              # ids never repeat
    dev.persist_wipe()
    dev.close()

    dev = PTClient.simulator(SIM, capacity=4096, journal=path)
    assert dev.memory_stats()["live"] == 0 and dev.persist_status()["restored_records"] == 0
    dev.close()
    with open(path, "rb") as f:
        img = f.read()
    for e in (stairs_emb, cup_emb):
        assert bytes(x & 0xFF for x in e[:32]) not in img                # scrubbed from the flash image
    print("ok  persistence end to end: pinned memory and stop zone survive a restart; forget, disarm and wipe stick")


if __name__ == "__main__":
    main()
