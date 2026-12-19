#!/usr/bin/env python3
"""The multiplexed link and the heartbeat on the real device.

    python3 host/test_device_bridge.py /dev/cu.usbmodemXXXX [records]

Fills the memory so that a whole-memory RECALL takes tens of milliseconds, arms a stop zone, and
runs slow queries from one thread while the heartbeat thread keeps sending POSE. The device's
watchdog (100 ms without POSE while armed) must not fire. Timings are HOST round trips.
"""
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from locus_bridge import Bridge, Pose, PTMuxClient  # noqa: E402

S = 10**9


def main():
    port = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40000
    rnd = random.Random(9)
    dev = PTMuxClient.serial(port, timeout=5.0)
    if dev.persist_status()["enabled"]:
        dev.persist_wipe()
        dev.close()
        dev = PTMuxClient.serial(port, timeout=5.0)
    emb = lambda: [rnd.randint(-100, 100) for _ in range(128)]          # noqa: E731
    t0 = time.perf_counter()
    for i in range(n):
        dev.remember((rnd.randint(-20000, 20000), rnd.randint(-20000, 20000), rnd.randint(0, 2500)),
                     1_700_000_000 * S + i * S, emb())
    print(f"ok  filled {n} records in {time.perf_counter() - t0:.0f} s (host)")

    events = []
    bridge = Bridge(dev, on_estop=events.append)
    bridge.update_pose(Pose(0, 0, 0))
    dev.reflex_arm(((30000, 30000, 0), (31000, 31000, 1000)))            # a stop zone far away: the watchdog is live
    bridge.start_heartbeat(rate_hz=25)
    q = emb()
    lat = []
    stop = threading.Event()

    def keep_pose_fresh():                                               # stands in for the localisation callback
        while not stop.wait(0.05):
            bridge.update_pose(Pose(0, 0, 0))
    fresh = threading.Thread(target=keep_pose_fresh, daemon=True)
    fresh.start()
    for _ in range(40):
        a = time.perf_counter()
        hits = dev.recall(q, k=8)                                        # whole memory
        lat.append((time.perf_counter() - a) * 1e3)
        assert len(hits) == 8
    lat.sort()
    time.sleep(0.3)
    assert not events and not bridge.estop, "the watchdog fired while a slow query was running"
    assert bridge.stats.errors == 0, bridge.stats.last_error
    print(f"ok  40 whole-memory RECALLs of {lat[20]:.0f} ms each (host, p50; max {lat[-1]:.0f} ms) with a stop zone armed: "
          f"{bridge.stats.poses} POSEs went through in between, no e-stop")

    stop.set()
    fresh.join()
    time.sleep(0.6)                                                      # pose goes stale -> heartbeat withheld -> watchdog
    assert bridge.stats.heartbeats_withheld > 0
    es = dev.pose((0, 0, 0))
    assert es is True, "the device should have stopped the robot once the heartbeat was withheld"
    print(f"ok  pose went stale: heartbeat withheld ({bridge.stats.heartbeats_withheld} times) and the device asserted the e-stop")
    bridge.stop_heartbeat()
    dev.reflex_clear()
    dev.reflex_disarm()
    dev.close()
    print("device bridge test passed")


if __name__ == "__main__":
    main()
