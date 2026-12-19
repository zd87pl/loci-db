#!/usr/bin/env python3
"""Client checks for durable stop-zone changes: reflex_arm/reflex_disarm/tag wait for PERSIST SYNC,
raise PTNotDurable when the journal cannot write yet, and fall back to polling on older firmware.

    python3 host/test_client_durable.py      (run by `make test` in sim/)
"""
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pt_client import OPS, PERSIST_RESP, REPLY, VERSION, PTClient, PTError, PTNotDurable, crc16  # noqa: E402

SIM = os.path.join(HERE, "..", "sim", "build", "locus_sim")
BOX = ((100, 100, 0), (200, 200, 100))


class FakeDevice:
    """Answers REFLEX_ARM and PERSIST like firmware with SYNC (sync=True) or without it, with an
    optional journal that cannot write (stuck=True). A rule change is "owed" until synced; old
    firmware's engine catches up after `catch_up` status polls."""

    def __init__(self, sync=True, stuck=False, catch_up=3):
        self.sync, self.stuck, self.catch_up = sync, stuck, catch_up
        self.owed, self.polls, self.ops, self.buf = 0, 0, [], b""

    def write(self, data: bytes):
        op, seq, n = data[3], *struct.unpack_from("<HH", data, 4)
        pl = data[8:8 + n]
        self.ops.append((op, pl[0] if op == OPS["PERSIST"] else None))
        if op == OPS["REFLEX_ARM"]:
            self.owed = 1
            body = bytes([0, 0])
        else:                                            # PERSIST
            status = 0
            if pl[0] == 2 and not self.sync:
                status = 2                               # old firmware: unknown action
            elif pl[0] == 2 and not self.stuck:
                self.owed = 0
            elif pl[0] == 0 and not self.sync:
                self.polls += 1
                if self.polls >= self.catch_up:
                    self.owed = 0
            body = PERSIST_RESP.pack(status, 1, 0, 0, 0, 0, 0, self.owed, *([0] * 8))
        frame = b"PT" + struct.pack("<BBHH", VERSION, op | REPLY, seq, len(body)) + body
        self.buf += frame + struct.pack("<H", crc16(frame[2:]))

    def read(self, n: int) -> bytes:
        out, self.buf = self.buf[:n], self.buf[n:]
        if len(out) < n:
            raise PTError("timed out waiting for the device")
        return out

    def drain(self):
        pass

    def close(self):
        pass


def main():
    dev = FakeDevice()
    assert PTClient(dev).reflex_arm(BOX) == 0 and dev.owed == 0
    assert dev.ops == [(OPS["REFLEX_ARM"], None), (OPS["PERSIST"], 2)]
    print("ok  durable: reflex_arm sends PERSIST SYNC after the arm and returns once nothing is owed")

    dev = FakeDevice(stuck=True)
    try:
        PTClient(dev).reflex_disarm()
        raise AssertionError("no PTNotDurable")
    except PTNotDurable as e:
        assert e.status["unsaved"] == 1
    print("ok  durable: a journal that cannot write yet raises PTNotDurable (the change is still in effect)")

    dev = FakeDevice(sync=False)
    PTClient(dev).reflex_arm(BOX)
    assert dev.polls >= 3 and dev.owed == 0
    print(f"ok  durable: firmware without SYNC answers 'bad argument'; the client polls status instead ({dev.polls} polls)")

    dev = FakeDevice(stuck=True)
    PTClient(dev).reflex_arm(BOX, durable=False)
    assert dev.ops == [(OPS["REFLEX_ARM"], None)]
    print("ok  durable: durable=False sends the arm only")

    sim = PTClient.simulator(SIM, capacity=1024)         # no journal: nothing to wait for
    assert sim.persist_sync()["enabled"] == 0
    sim.reflex_arm(BOX)
    sim.reflex_disarm()
    sim.close()
    with tempfile.TemporaryDirectory() as tmp:
        jpath = os.path.join(tmp, "journal.bin")
        sim = PTClient.simulator(SIM, capacity=1024, journal=jpath)
        sim.reflex_arm(BOX)
        st = sim.persist_sync()
        assert st["enabled"] == 1 and st["unsaved"] == 0
        sim.close()
        sim = PTClient.simulator(SIM, capacity=1024, journal=jpath)
        assert sim.persist_status()["restored_rules"] == 1
        sim.reflex_disarm()
        sim.close()
        sim = PTClient.simulator(SIM, capacity=1024, journal=jpath)
        assert sim.persist_status()["restored_rules"] == 0
        sim.close()
    print("ok  durable: simulator with and without a journal; an arm and a disarm survive a restart")
    print("client durability tests passed")


if __name__ == "__main__":
    main()
