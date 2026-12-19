#!/usr/bin/env python3
"""The client must stay in step with the device after garbage, a corrupt reply or a late reply."""
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt_client import OPS, REPLY, STATS_RESP, VERSION, PTClient, PTError, crc16  # noqa: E402


def reply(op, seq, body):
    f = b"PT" + struct.pack("<BBHH", VERSION, op | REPLY, seq, len(body)) + body
    return f + struct.pack("<H", crc16(f[2:]))


class Fake:
    """A transport whose replies are scripted: script(seq) returns the bytes the 'device' sends."""
    def __init__(self, script):
        self.script, self.rx, self.drained = script, b"", 0

    def drain(self):
        self.drained += 1
        self.rx = b""

    def write(self, data):
        (seq,) = struct.unpack_from("<H", data, 4)
        self.rx += self.script(seq)

    def read(self, n):
        if len(self.rx) < n:
            self.rx = b""
            raise PTError("timed out waiting for the device")
        out, self.rx = self.rx[:n], self.rx[n:]
        return out


def main():
    stats = STATS_RESP.pack(0, 100, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    op = OPS["STATS"]
    good = lambda seq: reply(op, seq, stats)                                   # noqa: E731

    # Garbage, a look-alike header, a corrupt copy and a stale reply before the real one.
    def noisy(seq):
        bad = bytearray(good(seq))
        bad[12] ^= 0xFF
        return b"\x00PTxPT" + bytes(bad) + reply(op, (seq - 1) & 0xFFFF, stats) + good(seq)
    dev = PTClient(Fake(noisy))
    assert dev.memory_stats()["live"] == 7
    assert dev.memory_stats()["live"] == 7

    # One lost reply: that call times out, the next call works (the late bytes are drained).
    state = {"n": 0}

    def lossy(seq):
        state["n"] += 1
        return good(seq)[:20] if state["n"] == 1 else good(seq)
    dev = PTClient(Fake(lossy))
    try:
        dev.memory_stats()
        raise AssertionError("expected a timeout")
    except PTError:
        pass
    dev.t.rx = good(dev.seq)             # the rest of the old reply arrives late
    assert dev.memory_stats()["live"] == 7 and dev.t.drained == 2
    print("ok  client: skips garbage, corrupt and stale replies; recovers after a timeout")


if __name__ == "__main__":
    main()
