#!/usr/bin/env python3
"""Persistence on the real device: pinned memories and stop zones survive a reset.

    python3 host/test_device_persist.py /dev/cu.usbmodemXXXX

Wipes the device's journal first. Every timing here is a HOST round trip, except stall_max_us,
which the device measures: the longest time its tasks were held up (by a flash operation).
"""
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt_client import PTClient  # noqa: E402

S = 10**9


def connect(port):
    t0 = time.perf_counter()
    dev = PTClient.serial(port, timeout=10.0)
    return dev, time.perf_counter() - t0


def journal_line(dev):
    return next((line for line in dev.t.boot_log.splitlines() if "journal:" in line), "(no journal line)").strip()


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: test_device_persist.py <serial port>")
    port = sys.argv[1]
    rnd = random.Random(5)
    emb = lambda: [rnd.randint(-100, 100) for _ in range(128)]          # noqa: E731
    t = 1_700_000_000 * S

    dev, _ = connect(port)
    assert dev.persist_status()["enabled"] == 1, "this firmware has no journal"
    dev.persist_wipe()
    dev.close()
    dev, _ = connect(port)
    st = dev.persist_status()
    assert dev.memory_stats()["live"] == 0 and st["restored_records"] == 0 and st["restored_rules"] == 0
    print("ok  wipe: the device starts empty;", journal_line(dev))

    for i in range(300):
        dev.remember((rnd.randint(-5000, 5000), rnd.randint(-5000, 5000), 500), t + i * S, emb())
    dev.persist_status()                                                 # reads and clears the stall counter
    cup_emb = emb()
    cup, _ = dev.remember((300, 400, 900), t + 400 * S, cup_emb, label=4)
    lat = []
    dangers = []
    for i in range(40):                                                  # 40 dangers: each is one flash write
        t0 = time.perf_counter()
        rid, _ = dev.remember((1000 + 50 * i, 2000, 0), t + (401 + i) * S, emb(), valence=-100, label=9)
        lat.append((time.perf_counter() - t0) * 1e6)
        dangers.append(rid)
    lat.sort()
    st = dev.persist_status()
    print(f"ok  40 pinned REMEMBERs, each journalled: host round trip p50 {lat[20]:.0f} us, max {lat[-1]:.0f} us; "
          f"device stall while writing (no stop zone armed): {st['stall_max_us']} us; unsaved {st['unsaved']}")
    dev.tag(cup, 10, pin=True)
    assert dev.pose((0, 0, 3000)) is False
    assert dev.tag(dangers[0], -100, reflex=True, radius_mm=400) is not None
    for _ in range(10):                                                  # keep the heartbeat going: the zone is armed
        time.sleep(0.01)
        assert dev.pose((0, 0, 3000)) is False
    st = dev.persist_status()
    assert st["unsaved"] == 0 and st["errors"] == 0, st
    assert st["slots_live"] == 41 + 1 + 2, st                            # 41 records, 1 rule, 2 copies of the counters

    # With the zone armed: more dangers. No erase may happen, and the reflex path must not stall long.
    dev.persist_status()
    for i in range(30):
        dev.pose((0, 0, 3000))
        dev.remember((-3000, 100 * i, 0), t + (500 + i) * S, emb(), valence=-90, label=9)
    st2 = dev.persist_status()
    assert dev.pose((0, 0, 3000)) is False, "a false e-stop while writing with the zone armed"
    assert st2["erases"] == st["erases"], "an erase happened while a stop zone was armed"
    print(f"ok  30 more dangers with a stop zone armed: no erase, no false e-stop, longest task stall {st2['stall_max_us']} us "
          f"(sectors ready {st2['sectors_ready']}, unsaved {st2['unsaved']})")
    last_id = dangers[-1]
    dev.close()

    dev, secs = connect(port)                                            # reset
    st = dev.persist_status()
    print(f"ok  reset: back in {secs:.2f} s (host, includes boot);", journal_line(dev))
    assert (st["restored_records"], st["restored_rules"], st["errors"], st["corrupt"]) == (71, 1, 0, 0), st
    ms = dev.memory_stats()
    assert ms["live"] == 71 and ms["pinned"] == 71 and ms["reflex_rules"] == 1, ms
    assert dev.pose((0, 0, 3000)) is True                                # came up stopped: a zone was armed
    dev.reflex_clear()
    assert dev.pose((0, 0, 3000)) is False
    hit = dev.where(cup_emb, label=4, k=1)[0]
    assert hit.id == cup and hit.pos == (300, 400, 900)
    assert dev.pose((1100, 2000, 0)) is True                             # the restored stop zone works
    dev.reflex_clear()
    new_id, _ = dev.remember((0, 0, 0), t + 900 * S, emb())
    assert new_id > last_id
    print("ok  after the reset: 71 pinned memories and the stop zone are back, the device came up stopped, ids keep rising")

    assert dev.forget(dangers[0]) == 1
    dev.reflex_disarm()
    dev.pose((0, 0, 3000))
    time.sleep(0.1)
    assert dev.persist_status()["unsaved"] == 0
    dev.close()
    dev, _ = connect(port)
    st = dev.persist_status()
    assert (st["restored_records"], st["restored_rules"]) == (70, 0), st
    assert dev.pose((1100, 2000, 0)) is False                            # disarmed stays disarmed: comes up released
    print("ok  forget and disarm survive a reset too;", journal_line(dev))

    dev.persist_wipe()
    dev.close()
    dev, _ = connect(port)
    assert dev.memory_stats()["live"] == 0
    dev.close()
    print("device persistence passed (journal wiped again)")


if __name__ == "__main__":
    main()
