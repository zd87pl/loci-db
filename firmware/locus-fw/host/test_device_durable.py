#!/usr/bin/env python3
"""On the device: a stop zone armed or disarmed just before a reset must come back as it was.

    python3 host/test_device_durable.py /dev/cu.usbmodemXXXX [--cycles 10] [--no-sync]

Each cycle arms a zone and closes the port straight away (reopening resets the board: macOS does
it on open, and PTClient.serial pulses RTS anyway), checks that the zone was restored at boot, then
disarms it, closes at once, and checks that it stayed gone. By default the client waits for
PERSIST SYNC after each change (durable=True); --no-sync skips that, which is what a host that does
not wait gets. Round trips printed here are host figures.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt_client import PTClient  # noqa: E402

BOX = ((40000, 40000, 0), (41000, 41000, 1000))


def reopen(dev, port):
    dev.close()
    return PTClient.serial(port, timeout=5.0)


def clean(dev):
    dev.reflex_clear()
    dev.reflex_disarm()                      # durable: nothing armed, and that is on flash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--cycles", type=int, default=10)
    ap.add_argument("--no-sync", action="store_true")
    a = ap.parse_args()
    sync = not a.no_sync
    dev = PTClient.serial(a.port, timeout=5.0)
    ver = next((ln.split("App version:")[1].strip() for ln in dev.t.boot_log.splitlines() if "App version:" in ln), "?")
    clean(dev)
    lost_arm = lost_disarm = 0
    rtt = []
    for _ in range(a.cycles):
        t0 = time.perf_counter()
        dev.reflex_arm(BOX, durable=sync)
        rtt.append((time.perf_counter() - t0) * 1e3)
        dev = reopen(dev, a.port)
        if dev.persist_status()["restored_rules"] != 1:
            lost_arm += 1
            dev.reflex_arm(BOX)              # the disarm half needs a zone that is on flash
        dev.reflex_clear()
        t0 = time.perf_counter()
        dev.reflex_disarm(durable=sync)
        rtt.append((time.perf_counter() - t0) * 1e3)
        dev = reopen(dev, a.port)
        if dev.persist_status()["restored_rules"] != 0:
            lost_disarm += 1
        clean(dev)                           # whatever happened, the next cycle starts with nothing armed
    dev.close()
    rtt.sort()
    print(f"firmware {ver}, {'waiting for PERSIST SYNC' if sync else 'not waiting'}: {a.cycles} cycles, "
          f"arm lost by the reset {lost_arm} times, disarm lost {lost_disarm} times; "
          f"arm/disarm round trip p50 {rtt[len(rtt) // 2]:.2f} ms, max {rtt[-1]:.2f} ms (host)")
    if sync and (lost_arm or lost_disarm):
        sys.exit(1)


if __name__ == "__main__":
    main()
