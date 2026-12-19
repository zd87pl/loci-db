#!/usr/bin/env python3
"""Reset the device in the middle of journal writes, many times.

    python3 host/test_device_reset_midwrite.py /dev/cu.usbmodemXXXX [rounds]

Each round stores pinned records (each REMEMBER reply means "it is on flash"), fires one more
without waiting, and resets the board through RTS a random moment later. After the reboot every
acknowledged record must be back. This is a reset, not a power cut: the flash chip stays powered,
so a page program in flight completes. The simulator tests cover a cut inside a program.
"""
import os
import random
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt_client import OPS, VERSION, PTClient, crc16, pack_record  # noqa: E402

S = 10**9


def main():
    port = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    rnd = random.Random(17)
    emb = lambda: [rnd.randint(-100, 100) for _ in range(128)]          # noqa: E731
    t = 1_700_000_000 * S
    dev = PTClient.serial(port, timeout=10.0)
    dev.persist_wipe()
    dev.close()
    dev = PTClient.serial(port, timeout=10.0)
    acked = 0
    repaired = extra = 0
    for r in range(rounds):
        for _ in range(rnd.randint(1, 25)):
            t += S
            dev.remember((rnd.randint(-9000, 9000), rnd.randint(-9000, 9000), 0), t, emb(), valence=-100)
            acked += 1
        t += S
        payload = pack_record((rnd.randint(-9000, 9000), rnd.randint(-9000, 9000), 0), t, emb(), valence=-100)
        frame = b"PT" + struct.pack("<BBHH", VERSION, OPS["REMEMBER"], 0x7777, len(payload)) + payload
        dev.t.write(frame + struct.pack("<H", crc16(frame[2:])))        # in flight when the reset hits
        time.sleep(rnd.uniform(0.0, 0.003))                             # the request takes ~0.5 ms to arrive, the write ~1.5 ms
        dev.t.s.rts = True                                               # hold the chip in reset right now
        dev.close()
        dev = PTClient.serial(port, timeout=10.0)                        # resets the board
        st = dev.persist_status()
        got = st["restored_records"]
        assert st["errors"] == 0 and st["corrupt"] == 0, st
        assert got in (acked, acked + 1), (r, got, acked, st)
        assert dev.memory_stats()["pinned"] == got
        repaired += st["repaired"]
        if got == acked + 1:
            extra += 1
            acked += 1
    print(f"ok  {rounds} resets in the middle of a journal write: all {acked} acknowledged records came back every time "
          f"({extra} in-flight writes had landed, {repaired} torn entries repaired at boot)")
    dev.persist_wipe()
    dev.close()


if __name__ == "__main__":
    main()
