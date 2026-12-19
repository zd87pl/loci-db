#!/usr/bin/env python3
"""Host client for the LOCUS dev kit: PT-ISA v0.1 over a serial port (UART0), or a pipe to the simulator.

Method names follow LOCI-DB's operations: remember, recall, novelty, trajectory, memory_stats.

    from pt_client import PTClient
    dev = PTClient.serial("/dev/ttyACM0")            # ESP32-P4 over its USB-UART bridge (resets it)
    dev = PTClient.simulator("sim/build/locus_sim")  # same engine on this machine
    rid, surprise = dev.remember((1200, -300, 800), time.time_ns(), embedding, label=3)
    ids = dev.remember_many([((1200, -300, 800), t1, emb1), ((900, 0, 800), t2, emb2, {"label": 3})])
    hits = dev.recall(embedding, box=((0, -1000, 0), (2000, 1000, 2000)), k=5)
"""
from __future__ import annotations

import binascii
import struct
import subprocess
import time
from dataclasses import dataclass

VERSION = 1
OPS = {
    "REMEMBER": 0x01, "RECALL": 0x02, "NOVELTY": 0x03, "TRAJ": 0x04, "WHERE": 0x05, "TAG": 0x06,
    "REFLEX_ARM": 0x07, "SLEEP": 0x08, "FORGET": 0x09, "STATS": 0x0A, "POSE": 0x0B, "PERSIST": 0x0C,
}
REPLY = 0x80
ERRORS = {1: "unknown operation", 2: "bad argument", 3: "not found", 4: "memory full", 5: "device busy"}
ERR_BUSY = 5                          # PT_ERR_BUSY: the firmware's job queue is full; try again
PERSIST_STATUS, PERSIST_WIPE, PERSIST_SYNC = 0, 1, 2
FILTER_BOX, FILTER_LABEL, FILTER_TIME = 0x01, 0x02, 0x04
SCORE_DENSE, SCORE_SDR = 0, 1
FLAG_PRIVATE = 1 << 6
T_MAX = 2**64 - 1
T_ANY = (0, T_MAX)
EMB_DIM, SDR_BYTES = 128, 32
MAX_RESP = 3072                       # PT_MAX_RESP in pt_isa.h

# Wire layouts; must match components/pt_core/include/pt_record.h and pt_isa.h.
HEAD = struct.Struct("<QQ3iHHQQ8sBBbBHH")          # line 0, 64 B
TAIL = struct.Struct("<32s4IIHHBBBBI")              # line 3, 64 B
HIT = struct.Struct("<QiQ3iHHHbB")                  # 40 B
RECALL_REQ = struct.Struct("<128b32s6iQQHHBBBB")    # 208 B
TRAJ_REQ = struct.Struct("<IQQB")
TAG_REQ = struct.Struct("<QbBBH")
REFLEX_REQ = struct.Struct("<6iHBB")
SLEEP_REQ = struct.Struct("<II")
SLEEP_RESP = struct.Struct("<BIII")
FORGET_REQ = struct.Struct("<BQ6iQQH")
POSE_REQ = struct.Struct("<3iHHQ")
STATS_RESP = struct.Struct("<BIIIIIIIQQII")
PERSIST_RESP = struct.Struct("<BB14I")
assert (HEAD.size, TAIL.size, HIT.size, RECALL_REQ.size, FORGET_REQ.size, STATS_RESP.size, PERSIST_RESP.size) == \
    (64, 64, 40, 208, 51, 53, 58)


class PTError(RuntimeError):
    pass


class PTNotDurable(PTError):
    """The change is in effect on the device, but the journal could not write it yet (busy, full
    or failing), so a reset now would undo it. .status is the PERSIST status; unsaved > 0."""

    def __init__(self, msg: str, status: dict):
        super().__init__(msg)
        self.status = status


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, not reflected), as used for PT-ISA frames.

    binascii.crc_hqx is this CRC in C. The bit-by-bit Python loop it replaces cost 130 us per
    264-byte REMEMBER frame on an M5 Max (host figure); test_client_pipeline.py checks they agree.
    """
    return binascii.crc_hqx(data, 0xFFFF)


@dataclass
class Hit:
    id: int
    score: int          # similarity; trajectory sequence number for trajectory()
    t_ns: int
    pos: tuple
    frame_id: int
    heading: int
    label: int
    valence: int
    novelty: int


def _hits(body: bytes) -> list[Hit]:
    out = []
    for i in range(body[1]):
        rid, score, t, x, y, z, frame, heading, label, val, nov = HIT.unpack_from(body, 2 + i * HIT.size)
        out.append(Hit(rid, score, t, (x, y, z), frame, heading, label, val, nov))
    return out


def _box(box) -> tuple:
    (x0, y0, z0), (x1, y1, z1) = box
    return (x0, y0, z0, x1, y1, z1)


def pack_record(pos, t_ns, emb, *, frame_id=0, heading=0, conf=255, salience=128, valence=0, label=0,
                private=False, sdr=b"", causal=(0, 0, 0, 0), traj_id=0, traj_seq=0, emb_scale=0,
                emb_model=0) -> bytes:
    """Build a 256-byte Perception Tensor. The device fills id, Hilbert keys, grid code and novelty."""
    if len(emb) != EMB_DIM:
        raise ValueError(f"embedding must have {EMB_DIM} int8 values")
    head = HEAD.pack(0, t_ns, *pos, frame_id, heading, 0, 0, bytes(8), conf, salience, valence, 0, label,
                     FLAG_PRIVATE if private else 0)
    tail = TAIL.pack(bytes(sdr).ljust(SDR_BYTES, b"\0")[:SDR_BYTES], *causal, traj_id, traj_seq, emb_scale,
                     emb_model, 0, 0, 0, 0)
    return head + struct.pack("<128b", *emb) + tail


class PipeTransport:
    def __init__(self, argv):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def write(self, data: bytes):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.p.stdout.read(n - len(buf))
            if not chunk:
                raise PTError("simulator closed the pipe")
            buf += chunk
        return buf

    def drain(self):
        pass

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=5)


class SerialTransport:
    """The board's console port: UART0 through the CH343 USB-UART bridge on the Waveshare
    ESP32-P4-WIFI6, or the ESP32-S3's own USB Serial/JTAG port.

    The firmware prints its boot log at 115200 baud, ends it with a line containing
    "PT-ISA baud <n>", then switches UART0 to that rate and speaks PT-ISA frames only. Over USB
    Serial/JTAG the line rate means nothing: the ESP32-S3 firmware says 115200, so nothing changes.
    reset=True (default) resets the board through RTS, reads the boot log into .boot_log and
    follows the baud change. reset=False skips that and expects a board that is already speaking
    PT-ISA at `baud`. The port is opened with DTR and RTS released, but on macOS both boards still
    reset when the port is opened (measured: on the P4 memory was empty after a reopen; the S3
    prints its ROM banner on every open), so reset=False is only useful where the OS leaves the
    lines alone.
    """
    BOOT_BAUD = 115200

    def __init__(self, port: str, timeout: float = 2.0, baud: int | None = None, reset: bool = True,
                 boot_timeout: float = 120.0):
        import re
        import time
        import serial  # pip install pyserial
        self.s = serial.Serial()
        self.s.port = port
        self.s.baudrate = self.BOOT_BAUD if reset else (baud or 921600)
        self.s.timeout = timeout
        self.s.dtr = False
        self.s.rts = False
        self.s.open()
        self.boot_log = ""
        self.link_name = "UART0"        # from the ready line when reset=True: "UART0" or "USB Serial/JTAG"
        if reset:
            # Flush first, then pulse RTS. On the ESP32-S3's USB Serial/JTAG, RTS going high resets
            # the chip at once and it boots while RTS is still high (measured: the ROM banner after
            # 50 ms), so a flush inside the pulse throws away the start of the boot log. On the P4's
            # CH343 bridge RTS holds EN low, and nothing is printed until it is released.
            self.s.reset_input_buffer()
            self.s.rts = True           # P4: EN low; S3: chip reset
            time.sleep(0.1)
            self.s.rts = False
            self.s.timeout = 0.2
            end = time.time() + boot_timeout
            raw = b""
            m = None
            while time.time() < end and not m:
                raw += self.s.read(4096)
                m = re.search(rb"PT-ISA baud (\d+)[^\n]*\n", raw)
            self.boot_log = raw.decode("utf-8", "replace")
            if not m:
                raise PTError("no 'PT-ISA baud' line in the boot log:\n" + self.boot_log[-2000:])
            ml = re.search(rb"over ([^,\n]+), PT-ISA baud", raw)
            if ml:
                self.link_name = ml.group(1).decode()
            self.s.baudrate = baud or int(m.group(1))
            self.s.timeout = timeout
            time.sleep(0.4)             # the firmware switches 100 ms after the ready line
        self.s.reset_input_buffer()
        self.baud = self.s.baudrate

    @property
    def link(self) -> str:
        """For labels: "UART0 at 6000000 baud", or "USB Serial/JTAG", which has no line rate."""
        return self.link_name if "USB" in self.link_name else f"{self.link_name} at {self.baud} baud"

    def write(self, data: bytes):
        self.s.write(data)

    def read(self, n: int) -> bytes:
        data = self.s.read(n)
        if len(data) < n:
            raise PTError("timed out waiting for the device")
        return data

    def drain(self):
        """Discard anything already received: the protocol is strict request/reply, so it is stale."""
        self.s.reset_input_buffer()

    def close(self):
        self.s.close()


class PTClient:
    def __init__(self, transport):
        self.t = transport
        self.seq = 0

    @classmethod
    def simulator(cls, path: str, capacity: int = 65536, journal: str | None = None) -> "PTClient":
        """journal: a file that plays the device's flash, so pinned memories survive a restart."""
        return cls(PipeTransport([path, str(capacity)] + ([journal] if journal else [])))

    @classmethod
    def serial(cls, port: str, **kw) -> "PTClient":
        """kw: baud, reset (default True), timeout, boot_timeout; see SerialTransport."""
        return cls(SerialTransport(port, **kw))

    def close(self):
        self.t.close()

    def _call(self, name: str, payload: bytes = b"") -> bytes:
        op = OPS[name]
        self.seq = (self.seq + 1) & 0xFFFF
        frame = b"PT" + struct.pack("<BBHH", VERSION, op, self.seq, len(payload)) + payload
        self.t.drain()                       # a late reply to an earlier, timed-out call
        self.t.write(frame + struct.pack("<H", crc16(frame[2:])))
        while True:                          # ends with the reply, or with the transport's timeout
            rop, rseq, body = self._read_frame()
            if rseq == self.seq and rop == op | REPLY:
                break                        # anything else is a stale reply: skip it
        if body[0]:
            raise PTError(f"{name.lower()}: {ERRORS.get(body[0], body[0])}")
        return body

    def _read_frame(self):
        """Next valid frame. Scans for the magic and skips garbage and frames with a bad CRC, so one
        corrupted byte cannot leave the client out of step with the device."""
        win = b""
        while True:
            win = (win + self.t.read(1))[-2:]
            if win != b"PT":
                continue
            hdr = self.t.read(6)
            ver, rop, rseq, rlen = struct.unpack("<BBHH", hdr)
            if ver != VERSION or rlen > MAX_RESP:
                win = b""
                continue
            rest = self.t.read(rlen + 2)
            body, (crc,) = rest[:-2], struct.unpack("<H", rest[-2:])
            if rlen == 0 or crc16(hdr + body) != crc:
                win = b""
                continue
            return rop, rseq, body

    # LOCI-DB: remember
    def remember(self, pos, t_ns, emb, **fields) -> tuple[int, int]:
        """Store one memory. Returns (id, novelty 0-255)."""
        _, rid, nov = struct.unpack("<BQB", self._call("REMEMBER", pack_record(pos, t_ns, emb, **fields)))
        return rid, nov

    def remember_many(self, records, *, window: int = 4) -> list[tuple[int, int]]:
        """Store many memories with up to `window` requests in flight. Returns [(id, novelty)] in order.

        records: 256-byte records from pack_record(), or (pos, t_ns, emb) or (pos, t_ns, emb, fields)
        tuples as for remember(). One request at a time leaves the link idle while the device works;
        with a few in flight it stays busy (measured rates in RESULTS.md). The firmware queues 4
        memory requests (JOB_QUEUE_DEPTH in main/main.c) and answers BUSY beyond that. A request
        answered BUSY is sent again, so it may then be stored after records that followed it.
        Replies are matched by sequence number. Any other error raises PTError: the records before
        the failing one are stored, later ones may be.
        """
        if window < 1:
            raise ValueError("window must be at least 1")
        frames = []
        for rec in records:
            if not isinstance(rec, (bytes, bytearray)):
                rec = pack_record(*rec[:3], **(rec[3] if len(rec) > 3 else {}))
            if len(rec) != HEAD.size + EMB_DIM + TAIL.size:
                raise ValueError("a record must be 256 bytes")
            frames.append(bytes(rec))
        op = OPS["REMEMBER"]
        out: list = [None] * len(frames)
        todo = list(range(len(frames) - 1, -1, -1))   # the next index to send is at the end
        pending: dict[int, int] = {}                  # seq -> index into frames
        self.t.drain()                                # a late reply to an earlier, timed-out call
        while todo or pending:
            while todo and len(pending) < window:
                i = todo.pop()
                self.seq = (self.seq + 1) & 0xFFFF
                frame = b"PT" + struct.pack("<BBHH", VERSION, op, self.seq, len(frames[i])) + frames[i]
                self.t.write(frame + struct.pack("<H", crc16(frame[2:])))
                pending[self.seq] = i
            rop, rseq, body = self._read_frame()      # ends with a reply, or with the transport's timeout
            if rop != op | REPLY or rseq not in pending:
                continue                              # a stale reply: skip it
            i = pending.pop(rseq)
            if body[0] == ERR_BUSY:
                todo.append(i)
                continue
            if body[0]:
                raise PTError(f"remember: {ERRORS.get(body[0], body[0])}")
            _, rid, nov = struct.unpack("<BQB", body)
            out[i] = (rid, nov)
        return out

    def _query(self, q, box, frame_id, t_range, label, k, sdr) -> bytes:
        filters = (FILTER_BOX if box is not None else 0) | (FILTER_LABEL if label is not None else 0) | \
                  (FILTER_TIME if t_range is not None else 0)
        return RECALL_REQ.pack(*(q if q is not None else [0] * EMB_DIM),
                               bytes(sdr or b"").ljust(SDR_BYTES, b"\0")[:SDR_BYTES],
                               *(_box(box) if box is not None else (0,) * 6), *(t_range or T_ANY),
                               frame_id, label or 0, k, SCORE_SDR if sdr is not None else SCORE_DENSE, filters, 0)

    # LOCI-DB: recall
    def recall(self, q=None, *, box=None, frame_id=0, t_range=None, label=None, k=8, sdr=None) -> list[Hit]:
        """Top-k by similarity, optionally gated by a box (mm), time range (ns) and label."""
        return _hits(self._call("RECALL", self._query(q, box, frame_id, t_range, label, k, sdr)))

    def where(self, q, *, label=None, k=8) -> list[Hit]:
        """Where did I last see this? Best matches, newest first."""
        return _hits(self._call("WHERE", self._query(q, None, 0, None, label, k, None)))

    # LOCI-DB: novelty
    def novelty(self, pos, emb, *, frame_id=0, predicted=None) -> int:
        """Surprise 0-255: against nearby memories, or against a world-model prediction if given."""
        payload = pack_record(pos, 0, emb, frame_id=frame_id) + bytes([predicted is not None]) + \
            struct.pack("<128b", *(predicted if predicted is not None else [0] * EMB_DIM))
        return self._call("NOVELTY", payload)[1]

    # LOCI-DB: trajectory
    def trajectory(self, traj_id, *, t_range=T_ANY, max_points=64) -> list[Hit]:
        return _hits(self._call("TRAJ", TRAJ_REQ.pack(traj_id, *t_range, max_points)))

    def tag(self, rid, valence, *, pin=False, reflex=False, radius_mm=500, durable=True):
        """Set valence; negative pins the memory. reflex=True arms a stop zone around it. Returns the rule slot.
        durable=True also waits until the change is on flash (see persist_sync)."""
        slot = self._call("TAG", TAG_REQ.pack(rid, valence, int(pin), int(reflex), radius_mm))[1]
        if durable:
            self._durable("tag")
        return None if slot == 0xFF else slot

    def reflex_arm(self, box, *, frame_id=0, slot=None, durable=True) -> int:
        """Arm a stop zone; it is in effect when the device answers. durable=True also waits until it
        is on flash, so a reset right afterwards cannot lose it (PTNotDurable if it cannot be written yet)."""
        s = self._call("REFLEX_ARM", REFLEX_REQ.pack(*_box(box), frame_id, 0xFF if slot is None else slot, 0))[1]
        if durable:
            self._durable("reflex_arm")
        return s

    def reflex_disarm(self, slot=None, *, durable=True):
        """Disarm one stop zone, or all of them. durable=True: as for reflex_arm."""
        self._call("REFLEX_ARM", REFLEX_REQ.pack(*(0,) * 6, 0, slot or 0, 2 if slot is None else 1))
        if durable:
            self._durable("reflex_disarm")

    def reflex_clear(self):
        """Release a latched e-stop."""
        self._call("REFLEX_ARM", REFLEX_REQ.pack(*(0,) * 6, 0, 0, 3))

    def sleep(self, *, budget_ms=50, min_age_s=600) -> dict:
        """Consolidate old memories into summaries (budget_ms=0: no time limit)."""
        _, merged, summaries, freed = SLEEP_RESP.unpack(self._call("SLEEP", SLEEP_REQ.pack(budget_ms, min_age_s)))
        return {"merged": merged, "summaries": summaries, "freed": freed}

    def forget(self, rid=None, *, box=None, frame_id=0, t_range=T_ANY) -> int:
        """Forget one memory by id, or everything in a box and time range. Embeddings are scrubbed."""
        if rid is None and box is None:
            raise ValueError("give an id or a box")
        payload = FORGET_REQ.pack(int(rid is not None), rid or 0, *(_box(box) if box else (0,) * 6), *t_range, frame_id)
        return struct.unpack_from("<I", self._call("FORGET", payload), 1)[0]

    # LOCI-DB: memory_stats
    def memory_stats(self) -> dict:
        keys = ("capacity", "live", "tombstoned", "summaries", "pinned", "memtable", "index_main",
                "remembers", "recalls", "last_recall_us", "reflex_rules")
        return dict(zip(keys, STATS_RESP.unpack(self._call("STATS"))[1:]))

    def _persist(self, action: int) -> dict:
        keys = ("enabled", "slots_total", "slots_live", "sectors", "sectors_active", "sectors_ready", "unsaved",
                "corrupt", "programs", "erases", "errors", "restored_records", "restored_rules", "repaired",
                "stall_max_us")
        return dict(zip(keys, PERSIST_RESP.unpack(self._call("PERSIST", bytes([action])))[1:]))

    def persist_status(self) -> dict:
        """What is on flash: pinned records and stop zones survive a reset. enabled=0: no journal."""
        return self._persist(0)

    def persist_wipe(self) -> dict:
        """Forget everything on flash (scrubbed). RAM is untouched; the next reset starts empty."""
        return self._persist(PERSIST_WIPE)

    def persist_sync(self) -> dict:
        """Write everything still owed to flash now (stop-zone changes, pinned records, forgets) and
        return the journal status: unsaved == 0 means all of it survives a reset."""
        try:
            return self._persist(PERSIST_SYNC)
        except PTError as err:
            if "bad argument" not in str(err):
                raise
        # Firmware from before PERSIST SYNC: its engine task writes rule changes within about 20 ms
        # of the reply (longer while it runs a query), so wait for that instead.
        deadline = time.monotonic() + 2.0
        while True:
            st = self.persist_status()
            if st["unsaved"] == 0 or time.monotonic() > deadline:
                return st
            time.sleep(0.01)

    def _durable(self, what: str):
        st = self.persist_sync()
        if st["enabled"] == 1 and st["unsaved"]:
            raise PTNotDurable(f"{what}: in effect, but {st['unsaved']} change(s) are not on flash yet "
                               "(journal busy or full); a reset now would undo them", st)

    def pose(self, pos, *, frame_id=0, heading=0, t_ns=0) -> bool:
        """Report the robot's pose (also the watchdog heartbeat). Returns True if the e-stop is asserted."""
        return bool(self._call("POSE", POSE_REQ.pack(*pos, frame_id, heading, t_ns))[1])


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: pt_client.py /dev/ttyACM0")
    dev = PTClient.serial(sys.argv[1])
    print(dev.memory_stats())
