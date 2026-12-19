#!/usr/bin/env python3
"""Client checks against the simulator: the C-speed CRC matches the bit-by-bit reference, and
remember_many() stores exactly what remember() stores, also when the device answers BUSY.

    python3 host/test_client_pipeline.py      (run by `make test` in sim/)
"""
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pt_client import ERR_BUSY, OPS, REPLY, VERSION, PTClient, crc16, pack_record  # noqa: E402

SIM = os.path.join(HERE, "..", "sim", "build", "locus_sim")
S = 10**9


def crc16_ref(data: bytes) -> int:
    """The bit-by-bit CRC-16/CCITT-FALSE the client used before."""
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


class BusyEvery:
    """Wraps a transport and answers every n-th REMEMBER with BUSY instead of passing it on, as the
    firmware does when its job queue is full: the record is not stored until it is sent again."""

    def __init__(self, inner, n):
        self.inner, self.n, self.seen, self.busied, self.buf = inner, n, 0, 0, b""

    def write(self, data: bytes):
        op, seq = data[3], struct.unpack_from("<H", data, 4)[0]
        if op == OPS["REMEMBER"]:
            self.seen += 1
            if self.seen % self.n == 0:
                frame = b"PT" + struct.pack("<BBHH", VERSION, op | REPLY, seq, 1) + bytes([ERR_BUSY])
                self.buf += frame + struct.pack("<H", crc16(frame[2:]))
                self.busied += 1
                return
        self.inner.write(data)

    def read(self, n: int) -> bytes:
        if not self.buf:
            return self.inner.read(n)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out + (self.inner.read(n - len(out)) if len(out) < n else b"")

    def drain(self):
        self.inner.drain()

    def close(self):
        self.inner.close()


def records(n, seed):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        pos = (rnd.randint(-8000, 8000), rnd.randint(-8000, 8000), rnd.randint(0, 2500))
        emb = [rnd.randint(-127, 127) for _ in range(128)]
        out.append((pos, 1_700_000_000 * S + i * S, emb, {"label": rnd.randrange(5)}))
    return out


def answers(dev, seed):
    """(time, score) of every hit for a fixed set of queries: comparable across devices whose ids differ."""
    rnd = random.Random(seed)
    res = []
    for i in range(25):
        q = [rnd.randint(-127, 127) for _ in range(128)]
        cx, cy, h = rnd.randint(-7000, 7000), rnd.randint(-7000, 7000), rnd.randint(300, 4000)
        box = ((cx - h, cy - h, 0), (cx + h, cy + h, 2500)) if i % 3 else None
        res.append([(x.t_ns, x.score) for x in dev.recall(q, box=box, k=16)])
    return res


def main():
    for data in (b"", b"123456789", bytes(range(256)) * 3):
        assert crc16(data) == crc16_ref(data)
    assert crc16(b"123456789") == 0x29B1                  # the CRC-16/CCITT-FALSE check value
    rnd = random.Random(5)
    for _ in range(300):
        data = rnd.randbytes(rnd.randrange(600))
        assert crc16(data) == crc16_ref(data)
    print("ok  crc16: binascii.crc_hqx matches the bit-by-bit reference on 303 inputs")

    recs = records(600, 1)
    one = PTClient.simulator(SIM, capacity=4096)
    seq_ids = [one.remember(*r[:3], **r[3]) for r in recs]
    many = PTClient.simulator(SIM, capacity=4096)
    packed = [pack_record(*r[:3], **r[3]) if i % 2 else r for i, r in enumerate(recs)]   # both input forms
    many_ids = many.remember_many(packed, window=4)
    assert many_ids == seq_ids, "ids or novelty differ"
    assert answers(one, 2) == answers(many, 2)
    assert many.remember_many([]) == []
    try:
        many.remember_many(recs[:1], window=0)
        raise AssertionError("window=0 accepted")
    except ValueError:
        pass
    print("ok  remember_many: 600 records, 4 in flight, same ids, novelty and recall answers as remember()")

    busy = BusyEvery(PTClient.simulator(SIM, capacity=4096).t, 3)
    flaky = PTClient(busy)
    got = flaky.remember_many(recs, window=4)
    assert busy.busied >= 200 and all(g is not None for g in got)
    assert len({rid for rid, _ in got}) == len(recs)
    assert flaky.memory_stats()["live"] == len(recs)
    scores = lambda dev: [sorted(s for _, s in hits) for hits in answers(dev, 2)]  # noqa: E731
    assert scores(flaky) == scores(one)                  # resent records land in other slots: compare scores only
    print(f"ok  remember_many: {busy.busied} BUSY replies resent; all {len(recs)} records stored, same answers")

    for dev in (one, many, flaky):
        dev.close()
    print("client pipeline tests passed")


if __name__ == "__main__":
    main()
