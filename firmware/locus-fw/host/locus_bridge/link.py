"""A LOCUS client that several threads can use at once.

PTClient is strict request/reply: while one call waits, nothing else can be sent. On a robot the
POSE heartbeat must go out at least every 100 ms while a stop zone is armed, even if another thread
is waiting for a slow whole-memory RECALL (about 170 ms on the device). PTMuxClient sends requests
as they come and matches replies to requests by sequence number, which the firmware supports: POSE
and REFLEX_ARM are answered on its fast path, ahead of memory work.
"""
from __future__ import annotations

import os
import struct
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pt_client import ERRORS, OPS, REPLY, VERSION, PTClient, PTError, crc16  # noqa: E402


class PTMuxClient(PTClient):
    def __init__(self, transport, timeout: float = 2.0):
        super().__init__(transport)
        self.timeout = timeout
        self._wlock = threading.Lock()
        self._pending: dict[int, list] = {}          # seq -> [op, event, body]
        self._closed = False
        self._reader = threading.Thread(target=self._read_loop, name="locus-link", daemon=True)
        self._reader.start()

    @classmethod
    def simulator(cls, path: str, capacity: int = 65536, journal: str | None = None, **kw) -> "PTMuxClient":
        return cls(PTClient.simulator(path, capacity, journal).t, **kw)

    @classmethod
    def serial(cls, port: str, timeout: float = 2.0, **kw) -> "PTMuxClient":
        return cls(PTClient.serial(port, timeout=0.2, **kw).t, timeout=timeout)

    def _read_loop(self):
        while not self._closed:
            try:
                rop, rseq, body = self._read_frame()
            except PTError:
                if getattr(self.t, "p", None) is not None and self.t.p.poll() is not None:
                    break                             # the simulator has gone
                continue                              # a read timeout: nothing arrived
            except Exception:
                break                                 # the port was closed under us
            entry = self._pending.get(rseq)
            if entry is not None and rop == entry[0] | REPLY:
                entry[2] = body
                entry[1].set()
        for entry in list(self._pending.values()):    # wake anyone still waiting
            entry[1].set()

    def _call(self, name: str, payload: bytes = b"", timeout: float | None = None) -> bytes:
        op = OPS[name]
        entry = [op, threading.Event(), None]
        with self._wlock:
            if self._closed:
                raise PTError("link closed")
            self.seq = (self.seq + 1) & 0xFFFF
            seq = self.seq
            self._pending[seq] = entry
            frame = b"PT" + struct.pack("<BBHH", VERSION, op, seq, len(payload)) + payload
            self.t.write(frame + struct.pack("<H", crc16(frame[2:])))
        ok = entry[1].wait(self.timeout if timeout is None else timeout)
        self._pending.pop(seq, None)
        body = entry[2]
        if not ok or body is None:
            raise PTError(f"{name.lower()}: timed out waiting for the device")
        if body[0]:
            raise PTError(f"{name.lower()}: {ERRORS.get(body[0], body[0])}")
        return body

    def close(self):
        self._closed = True
        try:
            self.t.close()
        finally:
            self._reader.join(timeout=2.0)
