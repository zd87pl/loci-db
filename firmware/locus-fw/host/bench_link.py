#!/usr/bin/env python3
"""Host-side link benchmark: round-trip latency and REMEMBER throughput over the serial link.

    python3 host/bench_link.py /dev/cu.usbmodemXXXX

Every figure is a HOST measurement of a full round trip (Python client, the link: USB-UART bridge
and UART on the P4, USB Serial/JTAG on the S3, device processing, and back). It is not an on-device
figure; see main/bench.c for those.
"""
import random
import statistics
import sys
import time

from pt_client import PTClient, PTError

S = 10**9


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def timed(fn, n):
    lat, errs = [], 0
    for _ in range(n):
        t0 = time.perf_counter()
        try:
            fn()
        except PTError:
            errs += 1
            continue
        lat.append((time.perf_counter() - t0) * 1e6)
    return lat, errs


def main():
    dev = PTClient.serial(sys.argv[1], timeout=2.0)
    live0 = dev.memory_stats()["live"]                   # pinned memories restored from flash, if any
    rnd = random.Random(11)
    t = [1_700_000_000 * S]

    def rec():
        t[0] += S
        return ((rnd.randint(-10000, 10000), rnd.randint(-10000, 10000), rnd.randint(0, 2500)), t[0],
                [rnd.randint(-100, 100) for _ in range(128)])

    recs = [rec() for _ in range(3000)]
    t0 = time.perf_counter()
    lat_rem, e_rem = timed(lambda it=iter(recs): dev.remember(*next(it)), len(recs))
    dt = time.perf_counter() - t0
    q = [rnd.randint(-100, 100) for _ in range(128)]

    def recall():
        cx, cy = rnd.randint(-9000, 9000), rnd.randint(-9000, 9000)
        dev.recall(q, box=((cx - 500, cy - 500, 0), (cx + 500, cy + 500, 2500)), k=8)

    lat_st, e_st = timed(dev.memory_stats, 1000)
    lat_rc, e_rc = timed(recall, 1000)
    many = [rec() for _ in range(3000)]                  # after the RECALLs, so those still see 3,000 records
    t0 = time.perf_counter()
    dev.remember_many(many, window=4)
    dt_many = time.perf_counter() - t0
    print(f"host link benchmark over {dev.t.link} (round trips measured on the host)")
    for name, lat, errs in (("STATS", lat_st, e_st), ("REMEMBER", lat_rem, e_rem), ("RECALL, 1 m box, 3,000 records", lat_rc, e_rc)):
        print(f"  {name:32s} p50 {pct(lat, 0.5):7.0f} us   p99 {pct(lat, 0.99):7.0f} us   "
              f"mean {statistics.mean(lat):7.0f} us   errors {errs}/{len(lat) + errs}")
    print(f"  REMEMBER throughput              {len(lat_rem) / dt:7.0f} records/s (one at a time, {e_rem} errors)")
    print(f"  REMEMBER throughput, 4 in flight {len(many) / dt_many:7.0f} records/s (remember_many)")
    assert dev.memory_stats()["live"] == live0 + len(lat_rem) + len(many)


if __name__ == "__main__":
    main()
