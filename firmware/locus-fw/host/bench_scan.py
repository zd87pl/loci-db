#!/usr/bin/env python3
"""Query timing on the device at full capacity, for before/after firmware comparisons.

    python3 host/bench_scan.py /dev/cu.usbmodemXXXX --save before.json
    python3 host/bench_scan.py /dev/cu.usbmodemXXXX --compare before.json

Resets the board (so memory starts empty), fills it to capacity with a seeded data set (50 x 50 x 3 m,
8 labels, 50 trajectories) and runs a fixed set of queries. RECALL figures are DEVICE figures: the
engine times each RECALL with esp_timer and STATS returns the last one (last_recall_us). WHERE and
TRAJ have no device timer, so theirs are HOST round trips (Python, USB-UART bridge, UART, device).
--save stores every answer (time, score and position of each hit; not ids, which continue across
resets); --compare checks that a run on other firmware gives exactly the same answers.
"""
import argparse
import json
import random
import struct
import time

from pt_client import PTClient, pack_record

S = 10**9
T_BASE = 2_100_000_000 * S


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def dataset(n, seed=2026):
    rnd = random.Random(seed)
    for i in range(n):
        yield pack_record((rnd.randint(-25000, 25000), rnd.randint(-25000, 25000), rnd.randint(0, 3000)),
                          T_BASE + i * 10**6, struct.unpack("<128b", rnd.randbytes(128)),
                          label=rnd.randrange(8), traj_id=rnd.randrange(50), traj_seq=rnd.randrange(65536))


def queries(seed=7):
    rnd = random.Random(seed)

    def qv():
        return list(struct.unpack("<128b", rnd.randbytes(128)))

    def box(half_xy, z0, z1):
        cx, cy = rnd.randint(-24000, 24000), rnd.randint(-24000, 24000)
        return ((cx - half_xy, cy - half_xy, z0), (cx + half_xy, cy + half_xy, z1))

    window = (T_BASE + 20_000 * 10**6, T_BASE + 70_000 * 10**6)
    out = [("recall, whole memory", dict(q=qv(), k=32)) for _ in range(30)]
    out += [("recall, whole memory, label filter", dict(q=qv(), k=32, label=i % 8)) for i in range(20)]
    out += [("recall, whole memory, time window", dict(q=qv(), k=32, t_range=window)) for _ in range(20)]
    for _ in range(50):
        z = rnd.randint(0, 2000)
        out.append(("recall, 1 m box", dict(q=qv(), k=8, box=box(500, z, z + 1000))))
    out += [("recall, 5 x 5 x 3 m box", dict(q=qv(), k=32, box=box(2500, 0, 3000))) for _ in range(20)]
    out += [("where, whole memory", dict(q=qv(), k=8)) for _ in range(10)]
    out += [("trajectory", dict(traj_id=i)) for i in range(10)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--save")
    ap.add_argument("--compare")
    a = ap.parse_args()

    dev = PTClient.serial(a.port, timeout=5.0)
    ver = next((ln.split("App version:")[1].strip() for ln in dev.t.boot_log.splitlines() if "App version:" in ln), "?")
    print(f"firmware {ver} (from the boot log)")
    st = dev.memory_stats()
    n = st["capacity"] - st["live"]
    t0 = time.perf_counter()
    dev.remember_many(dataset(n), window=4)
    fill_s = time.perf_counter() - t0
    st = dev.memory_stats()
    print(f"filled {n} records in {fill_s:.1f} s ({n / fill_s:.0f} records/s, host); live {st['live']} of {st['capacity']}")

    times, answers = {}, []
    for name, q in queries():
        t1 = time.perf_counter()
        if name.startswith("recall"):
            hits = dev.recall(**q)
            us, unit = dev.memory_stats()["last_recall_us"], "device"
        elif name.startswith("where"):
            hits = dev.where(**q)
            us, unit = (time.perf_counter() - t1) * 1e6, "host round trip"
        else:
            hits = dev.trajectory(q["traj_id"])
            us, unit = (time.perf_counter() - t1) * 1e6, "host round trip"
        times.setdefault((name, unit), []).append(us)
        answers.append([[h.t_ns, h.score, *h.pos] for h in hits])
    dev.close()

    for (name, unit), xs in times.items():
        print(f"  {name:38s} n={len(xs):3d}  p50 {pct(xs, 0.5) / 1000:8.2f} ms  p99 {pct(xs, 0.99) / 1000:8.2f} ms"
              f"  max {max(xs) / 1000:8.2f} ms  ({unit})")
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"answers": answers, "times": {f"{k[0]} ({k[1]})": v for k, v in times.items()}}, f)
        print(f"saved {len(answers)} answers to {a.save}")
    if a.compare:
        with open(a.compare) as f:
            ref = json.load(f)["answers"]
        bad = [i for i, (x, y) in enumerate(zip(answers, ref)) if x != y]
        if len(ref) != len(answers) or bad:
            raise SystemExit(f"answers differ from {a.compare}: queries {bad[:10]} (of {len(answers)})")
        print(f"answers: all {len(answers)} identical to {a.compare}")


if __name__ == "__main__":
    main()
