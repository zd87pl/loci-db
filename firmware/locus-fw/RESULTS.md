# LOCUS bring-up results

First run of the LOCUS firmware on hardware, 2026-11-29. Every number is labelled **device**
(measured on the ESP32-P4 with `esp_timer`), **host** (measured on the Mac) or **cloud CPU** (the
README's 2.3 GHz Xeon VM figures). Host round-trip figures include Python, the USB-UART bridge and
the UART; they are not device figures.

## Board facts (device)

| Item | Value | How it was read |
|---|---|---|
| Board | Waveshare ESP32-P4-WIFI6 | flash ID matches its schematic (GD25Q256, 32 MB); not confirmed by eye |
| Chip | ESP32-P4, dual core + LP core, 400 MHz | esptool |
| Silicon revision | v3.2 (ROM `esp32p4-eco7-20260109`) | esptool, boot log |
| Flash | 32 MB, GigaDevice (0xC8 / 0x4019) | esptool flash_id |
| PSRAM | 32 MB, AP 256 Mbit, 200 MHz | boot log: `esp_psram: Found 32MB PSRAM device` |
| MAC | e8:f6:0a:e8:1c:88 | esptool |
| Security | secure boot off, flash encryption off | esptool get_security_info |
| Host link | CH343P USB-UART bridge on UART0 (GPIO37 TX, GPIO38 RX), `/dev/cu.usbmodem5CF71539241` | schematic, ioreg |

USB connectors, from the Waveshare schematic:

| Connector | Wired to |
|---|---|
| USB-C (the only one) | CH343P bridge to UART0, plus 5 V in |
| 4-pin MX1.25 socket | P4 USB 2.0 HS OTG, direct. Pin 1 is the raw 5 V rail with no load switch |
| Header pins 19 / 20 | GPIO24 (D-) / GPIO25 (D+), the USB-Serial/JTAG pins |

Pins used: `PIN_ESTOP_OUT` GPIO20 (header pin 35), `PIN_TRIGGER_IN` GPIO21 (pin 34), bench output
GPIO22 (pin 32). All three are header-only nets, clear of audio (9-13, 53), C6 SDIO/wake/reset
(14-19, 6, 54), SD (39-45), I2C (7, 8), strapping (34-38), JTAG (2-5) and USB (24-27).

## Toolchain

- ESP-IDF v5.5.6 in `~/esp/esp-idf-v5.5.6`, tools in `~/.espressif-v5.5.6` (separate from the v6.1 install).
- v5.5.6 defaults to chip revisions v3.01 to v3.99, which covers v3.2. `sdkconfig.defaults` now pins that
  (`# CONFIG_ESP32P4_SELECTS_REV_LESS_V3 is not set`, `CONFIG_ESP32P4_REV_MIN_301=y`) and 32 MB flash.
- Build: zero warnings, app image 254 KB (normal), 263 KB (benchmark).
- `CAPACITY` stays 98304 (32 MB PSRAM).

## Flash backup

`backup/esp32p4_e8f60ae81c88_full-flash_2026-11-29.bin`, 33,554,432 bytes, SHA-256
`c2d4ac0f25246b053d4d25f62580578a5f2b2a37002f7cda7a9d3a548702fde0`. Taken before the first flash and
verified against the chip (`verify_flash`: digest matched). It is git-ignored: it holds the previous
firmware's NVS, which may contain credentials.

Restore (overwrites LOCUS with the previous firmware):

```
~/.espressif-v5.5.6/python_env/idf5.5_py3.14_env/bin/python -m esptool --chip esp32p4 -p /dev/cu.usbmodem5CF71539241 -b 921600 write_flash 0x0 ~/code/locus-fw/backup/esp32p4_e8f60ae81c88_full-flash_2026-11-29.bin
```

## Boot log (device, normal build)

```
I (25) boot: ESP-IDF v5.5.6 2nd stage bootloader
I (27) boot: chip revision: v3.2
I (33) boot.esp32p4: SPI Flash Size : 32MB
I (348) esp_psram: Found 32MB PSRAM device
I (348) esp_psram: Speed: 200MHz
I (1193) esp_psram: SPI SRAM memory test OK
I (1205) cpu_start: cpu freq: 400000000 Hz
I (1233) efuse_init: Min chip rev:     v3.1
I (1237) efuse_init: Max chip rev:     v3.99
I (1241) efuse_init: Chip rev:         v3.2
I (1273) esp_psram: Adding pool of 32768K of PSRAM memory to heap allocator
I (1314) locus: PSRAM: 32 MB
I (1320) locus: LOCUS dev kit ready: 98304 records x 256 B, PT-ISA v1 over UART0, PT-ISA baud 921600
```

(Excerpt from the first boot; the baud in the last line is now 6000000.)

## Correctness

| Check | Result |
|---|---|
| host: `cd sim && make test` | 16 unit tests, the Python end-to-end test and the client resync test pass |
| device: `host/test_device.py` | all pass: recall vs brute force (15 queries), where, novelty, trajectory, reflex latch and clear, forget, sleep accounting |
| device: 50 random recalls vs brute force, inside `main/bench.c`, 98,304 records | 50/50 match, 762 hits |
| device: watchdog | rule armed, POSE at 50 Hz stays clear; 300 ms without POSE gives estop=1; it latches; clears; with nothing armed, silence is not an e-stop |
| device: watchdog arming | arming 300 ms after the last POSE does not trip at once; armed with no POSE at all trips |

The watchdog tests check the outcome after a 300 ms gap. The exact trip time (100 ms plus up to one
1 ms tick, by design) was not measured.

## Benchmark: device vs host vs cloud CPU

The table below is the scalar C engine, as first measured. The SIMD dot product added afterwards
changes the recall rows; see "Stretch 2" further down for the current device numbers.

Same synthetic generator and query shapes as `sim/test_core.c`, 50 x 50 x 3 m space, auto novelty on,
`PT_REFINE_DIV` = 1. The device holds 98,304 records (its capacity); host and cloud CPU hold 120,000.

| Operation | device p50 | device p99 | host p50 (M5 Max) | cloud CPU p50 | device vs cloud CPU |
|---|---|---|---|---|---|
| Insert, with automatic novelty | 3,687 records/s | | 173,418 records/s | 92,000 records/s | 25x slower |
| Recall, 1 m box | 204 us | 383 us | 4.0 us | 11 us | 19x slower |
| Recall, 5 x 5 x 3 m box | 5,248 us | 5,978 us | 31 us | 172 us | 31x slower |
| Recall, whole memory | 409 ms | 409 ms | 0.36 ms | 2.0 ms | 205x slower |
| Novelty, 300 mm | 136 us | 232 us | 4.0 us | 6.5 us | 21x slower |
| Sleep pass | 41.1 ms (128 merged into 64) | | 0.3 ms (130 into 64) | not given | |

- Box queries, novelty and insert are inside the expected 10-30x range (the 5 x 5 x 3 m box is just over).
- A whole-memory recall is about 205x slower. It costs about 4.2 us per record (409 ms / 98,304), and
  the 5 x 5 x 3 m box costs about the same per candidate. Whether that is the scalar int8 dot product or
  PSRAM reads was not separated.

### PT_REFINE_DIV on the device

| PT_REFINE_DIV | insert (records/s) | recall 1 m p50 | recall 5 x 5 x 3 m p50 | novelty p50 |
|---|---|---|---|---|
| 1 (kept) | 3,689 | 204 us | 5,256 us | 137 us |
| 2 | 1,911 | 357 us | 5,701 us | 374 us |
| 4 | 647 | 1,076 us | 8,047 us | 1,369 us |

1 is fastest on the P4 as well, so the default is unchanged.

### 64-byte alignment of the PSRAM allocations (device, before / after)

| Operation | before | after |
|---|---|---|
| Insert | 3,656 records/s | 3,689 records/s |
| Recall, 1 m box p50 | 215 us | 204 us |
| Recall, 5 x 5 x 3 m box p50 | 5,265 us | 5,256 us |
| Recall, whole memory p50 | 407 ms | 409 ms |
| Novelty p50 | 141 us | 137 us |

A small gain on the smallest queries, none elsewhere. Kept because `pt_record_t` needs 8-byte alignment
and `heap_caps_malloc` only guarantees 4.

## Stretch 2: SIMD int8 dot product (device, before / after)

`main/pt_dot_pie.S` uses the P4's vector extension (`esp.vmulas.s8.xacc`, 16 int8 products per
instruction, 8 steps for 128 dimensions). It is installed through a new hook,
`pt_engine_set_dot()`, only after a self-test at boot has compared it with the C loop on the actual
chip (3,538 cases: extremes, one-hot at each of the 128 positions, random data). The engine calls it
only when both vectors are 16-byte aligned and keeps an aligned copy of the query vector; otherwise
it uses the C loop, which stays the reference.

Where the time went before (device, whole-memory recall over 98,304 records):

| Part | per record | whole memory |
|---|---|---|
| Gate only (first 64 bytes of each record, no dot product) | 0.62 us | 61 ms |
| Scalar dot product alone, in internal RAM | 2.62 us | 257 ms |
| Full recall | 4.16 us | 409 ms |

Before / after:

| Operation | scalar C (before) | SIMD (after) | change |
|---|---|---|---|
| Dot product alone, internal RAM | 2.62 us | 0.108 us | 24x faster |
| Recall, whole memory p50 | 409 ms | 171 ms | 2.4x faster |
| Recall, 5 x 5 x 3 m box p50 / p99 | 5,248 / 5,978 us | 2,878 / 3,640 us | 1.8x faster |
| Recall, 1 m box p50 / p99 | 204 / 383 us | 171 / 344 us | 1.2x faster |
| Recall with a label filter, 1 record in 8 matches | 105 ms | 75 ms | 1.4x faster |
| Novelty p50 | 136 us | 135 us | unchanged (it does not use this dot product) |
| Insert | 3,687 records/s | 3,685 records/s | unchanged |

- **Bit-exact:** boot self-test 0 mismatches; 2,000 further random comparisons inside the benchmark, 0
  mismatches; 50/50 recalls match brute force with the kernel installed; `test_device.py` passes.
- **Against the cloud CPU,** whole-memory recall is now about 85x slower (171 ms vs 2.0 ms), down from 205x.
- **What is left** in a whole-memory recall is about 1.7 us per record, of which 0.6 us is the gate. The
  rest is reading the 128-byte embedding from PSRAM and the top-k bookkeeping; the dot product itself is
  now about 0.1 us.
- **Not tested:** two tasks using the vector registers at once (only the engine task and the boot
  self-test use them), and chip revisions below 3.0, where the instruction encodings differ and the
  kernel is not built.

## Persistence, layer 1 (2026-11-29)

Pinned records (pinned by TAG, or stored with a negative valence), armed stop zones, the id counter
and the time origin are journalled to a raw 2 MiB flash partition (`ptjournal`, 0x200000) and
replayed at boot. Ordinary memories still live in RAM only. Code: `components/pt_core/pt_journal.c`
(the log) and `pt_persist.c` (what is logged), `partitions.csv`, new `PERSIST` op (0x0C).

Design in brief: fixed 272-byte slots, 15 per 4 KiB sector, each with its own CRC; sectors used as
a ring with three spares; an entry is replaced by writing the new one and then killing the old one;
a kill programs the state byte to zero and then zeroes the whole slot in place, and only counts
when flash reads back dead and zeroed.

### What a flash operation costs on this chip (device)

| Measurement | Value |
|---|---|
| Task stall for one journal write (272-byte program plus read-back) | 1.5 ms (1,518 to 1,558 us over three runs) |
| Task stall for one sector erase | 34.7 ms (largest seen over 9 erases) |
| Journal open at boot, empty | 24 to 26 ms |
| Journal open at boot, 71 records and 1 rule | 36 ms |
| Journal size | 7,680 slots in 512 sectors; records may fill three quarters (5,760) |

The stall is how long tasks on both cores are frozen, measured by a 1 ms task timer on the device
and read through `PERSIST` status. The ESP-IDF source confirms the mechanism: with code executing
from flash, every flash write or erase disables the cache and stops both cores, leaving only IRAM
interrupts. The datasheet maximum for a sector erase is 400 ms, far above the 34.7 ms seen here.

Consequences built into the design:

- **No erase while a stop zone is armed.** Eight sectors are kept erased ahead of the head; writes
  use those. When they run out, a pinned record stays in RAM, is counted as `unsaved`, and is written
  once nothing is armed.
- **The watchdog runs from the timer interrupt, in IRAM**, so it keeps time through a flash stall.
  The UART receive interrupt is in IRAM too.
- **The e-stop line is asserted from the first line of `app_main`** and released only after replay,
  and only if no stop zone was restored. With restored zones the board comes up stopped until the
  host sends CLEAR_ESTOP.

### Tests

| Test | Where | Result |
|---|---|---|
| Power cut after every programmed byte (700 operations), and again during recovery | host, simulated NOR | 235,451 cut points: always the state before or after the interrupted operation; forgotten payloads absent from the raw image |
| 1 program in 40 failing or silently doing nothing, 8,000 operations | host | 15 calls reported failure, none reported success falsely |
| 6,000 operations with 680 power cuts, reboot and retry | host | final state exact |
| Erase gate closed | host | no erase; pre-erased sectors used, then BUSY; forgetting still works |
| Work per call at 70% full, 60,000 rewrites | host | at most 46 programs and 1 erase in one call |
| Pin, reset, forget, unpin, re-tag, disarm, wipe; ids across resets | host and **device** | pass; restored records match byte for byte (host check) |
| 40 pinned REMEMBERs | **device** | each journalled before its reply; host round trip p50 2.2 ms, max 2.5 ms (1.3 ms unpinned) |
| 30 more dangers with a stop zone armed | **device** | no erase, no false e-stop, longest stall 1.56 ms |
| Reset through RTS in the middle of a journal write, 40 times | **device** | all 558 acknowledged records came back every time; 28 in-flight writes had landed, 4 torn entries repaired at boot |
| `test_device.py`, `bench_link.py` | **device** | pass; link figures unchanged (REMEMBER p50 1.30 ms, 767 records/s) |

The device reset test is a reset, not a power cut: the flash chip stays powered. A real power
cut during a program is covered only by the simulator.

### Limits and open points

1. Not shown on the device: that the trigger interrupt and the interrupt-driven watchdog actually
   fire during a flash stall. It follows from the source; it was not measured.
2. A stop zone is not disarmed when the record it was made from is forgotten.
3. If the journal cannot be opened at boot the firmware runs without persistence; forgets made in
   that session are undone at the next good boot, and ids restart.
4. With the pre-erased sectors used up while armed, pinned records wait in RAM and are lost if the
   power fails first. They are visible as `unsaved` in `PERSIST` status.
5. `REFLEX_ARM` replies before the rule is on flash (the write happens on the engine task, up to
   about 20 ms later). `unsaved` shows whether it has landed.
6. An entry whose CRC fails for a reason other than a torn write is scrubbed and counted as
   `corrupt`: a single bad bit loses that record.
7. Two power cuts in consecutive compactions with a fully live victim sector could in theory leave
   the ring without a spare; three spares make it unlikely, not impossible. The journal would then
   report FULL; nothing would be lost.
8. Layer 2 (consolidated summaries on flash) is not started.

## Link: round trips and throughput (host)

`host/bench_link.py`, one request at a time, 3,000 REMEMBERs then 1,000 STATS and 1,000 RECALLs
(1 m box, k=8, 3,000 records in memory). Zero errors at every rate.

| UART0 baud | STATS p50 / p99 | REMEMBER p50 / p99 | RECALL p50 / p99 | REMEMBER throughput |
|---|---|---|---|---|
| 921,600 | 1,244 / 1,328 us | 4,058 / 4,369 us | 7,071 / 7,663 us | 246 records/s |
| 2,000,000 | 736 / 849 us | 2,313 / 2,588 us | 3,948 / 4,458 us | 432 records/s |
| 3,000,000 | 599 / 702 us | 1,797 / 2,078 us | 2,999 / 3,445 us | 555 records/s |
| 4,000,000 | 488 / 581 us | 1,502 / 1,765 us | 2,564 / 2,973 us | 662 records/s |
| 6,000,000 (kept) | 423 / 549 us | 1,286 / 1,592 us | 2,093 / 2,553 us | 772 records/s |

- Soak at 6 Mbaud: 20,000 whole-memory RECALLs with 1.3 kB replies, each top score checked, 0 errors.
- RECALL round trips at 6 Mbaud with 98,240 records on the device: 1 m box 2,057 / 2,370 us,
  5 x 5 x 3 m box 7,340 / 8,164 us, whole memory 412 / 412 ms.
- REMEMBER throughput is far below the README's 4,000 records/s estimate for USB-Serial/JTAG. A 266-byte
  request alone takes 0.44 ms on the wire at 6 Mbaud. Pipelined requests were not tried.

## Reflex and watchdog

Reflex latency, trigger edge to e-stop pin driven high (device, CPU cycles at 400 MHz, 1,000 trials per
run, 0 missed in every run):

| Run | min | p50 | p99 | max | p50 | p99 |
|---|---|---|---|---|---|---|
| 1 | 776 | 784 | 816 | 861 | 1.96 us | 2.04 us |
| 2 | 784 | 796 | 821 | 842 | 1.99 us | 2.05 us |
| 3 | 764 | 784 | 820 | 861 | 1.96 us | 2.05 us |

- **How it was measured:** no jumper was available, so the trigger pin (GPIO21) was switched to
  input+output and drove itself. The pad level raises the same rising-edge interrupt, so the whole
  interrupt path is timed; only the external wire is left out. The figure includes the `gpio_set_level`
  call that raises the line, and ends when the ISR has written the e-stop pin.
- **Conditions:** an idle system (no UART traffic, engine idle). Latency while core 0 is inside a
  critical section or another interrupt was not measured, and nothing was checked with a scope.
- **With a jumper** from GPIO22 (pin 32) to GPIO21 (pin 34), `main/bench.c` uses the wire instead.
- **Trigger line already high when a rule is armed:** the e-stop asserted 272, 712, 710 and 1,018 us after
  arming in four runs (the 1 ms tick samples the level). Before the fix it never asserted.
- **A later run** (with the SIMD build) gave min 785, p50 785, p99 812, max 2,135 cycles: one trial in
  1,000 took 5.3 us.
- **Watchdog:** passes the tests above.

## Bugs found and fixed

| Bug | Where | Fix | Test |
|---|---|---|---|
| Watchdog was inert until the first POSE, so a host that armed a rule and hung was never caught; and a rule armed more than 100 ms after the last POSE tripped the e-stop within 1 ms | `main/main.c` | the silence window starts at the last POSE or at arming, whichever is later | `test_device.py`: failed on the old firmware at the new arming check, passes now |
| CLEAR_ESTOP released the e-stop line after dropping the lock; a trigger or watchdog e-stop in between left the flag latched and the line low | `pt_proto.c` | the line is released under the lock | sim: `test_clear_estop_locked` |
| A frame cut short or with a corrupt length made the parser swallow the following frames, POSE included | `pt_proto.c`, `main/main.c` | `pt_proto_reset()`, called after 50 ms of idle line | sim: `test_proto_idle_reset` |
| The client stayed out of step for good after one timeout, late reply or corrupt byte | `host/pt_client.py` | drains stale input, scans for the magic, skips bad-CRC and stale frames | `host/test_client_resync.py` |
| 64-bit `s_last_pose_us` was written and read without a lock; on rv32 the store is two writes (low word first), so a torn read could latch a spurious e-stop | `main/main.c` | both accesses under the spinlock | by inspection of the generated code; not reproducible on demand |
| The trigger interrupt is edge-only: a line already high when a rule is armed never stopped the robot | `main/main.c` | the 1 ms tick also samples the pin level | device: checked in `main/bench.c`, e-stop about 1 ms after arming at most |
| PSRAM allocations were only 4-byte aligned | `main/main.c` | `heap_caps_aligned_alloc(64, ...)` | benchmark before / after above |

The last four came from a code review, not from a failing run.

## Other code changes

- **Transport:** PT-ISA moved from USB-Serial/JTAG to UART0, because the board's only USB-C port is the
  UART bridge. The boot log and benchmark print at 115200 baud; after the "LOCUS dev kit ready" line the
  log is silenced and UART0 switches to `CONFIG_LOCUS_UART_BAUD`. `PTClient.serial()` resets the board,
  keeps the boot log in `.t.boot_log` and follows the switch.
- **SIMD:** `main/pt_dot_pie.S`, `main/pt_dot_pie.c` (self-test), `CONFIG_LOCUS_PIE_DOT` (default on),
  `pt_engine_set_dot()` in `pt_core`, sim test `test_fast_dot`.
- **New files:** `main/bench.c`, `main/bench.h`, `main/Kconfig.projbuild` (`LOCUS_UART_BAUD`,
  `LOCUS_BENCH`, `LOCUS_REFINE_DIV`), `host/test_device.py`, `host/bench_link.py`,
  `host/test_client_resync.py`.
- **`sim/Makefile`:** recipes use tabs; macOS's GNU Make 3.81 has no `.RECIPEPREFIX`.
- **`sim/test_core.c`:** `(void)cand;` for Apple clang 21 under `-Werror`; two new tests.
- **Benchmark build:** `idf.py -B build-bench -D SDKCONFIG=build-bench/sdkconfig -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;build-bench.cfg"`
  with `CONFIG_LOCUS_BENCH=y` and `CONFIG_ESP_TASK_WDT_EN=n` in `build-bench.cfg`.

## Pipelined client and the full-scan gate (2026-11-30)

Two changes on branch `perf/scan-gate-pipelining`: `28212ca` (client) and `59519aa` (engine). Same board
(ESP32-P4 rev v3.2, MAC e8:f6:0a:e8:1c:88). The f22b832 images are kept in `backup/fw-f22b832/`, and
only the app partition was rewritten (`idf.py app-flash`); the journal was not touched.

### Client: C CRC and `remember_many()` (host)

`crc16()` now calls `binascii.crc_hqx`, the same CRC-16/CCITT-FALSE in C: 130 us -> 0.75 us for a
264-byte frame on the Mac. `remember_many()` keeps up to 4 REMEMBERs in flight, matches replies by
sequence number and sends BUSY ones again (`host/test_client_pipeline.py`, in `make test`). Both columns
are `host/bench_link.py` on firmware f22b832 at 6 Mbaud:

| Host round trip | before | after |
|---|---|---|
| STATS p50 / p99 | 420 / 551 us | 381 / 463 us |
| REMEMBER p50 / p99 | 1,329 / 1,602 us | 1,034 / 1,261 us |
| RECALL, 1 m box, 3,000 records, p50 / p99 | 2,123 / 2,564 us | 1,640 / 1,903 us |
| REMEMBER, one at a time | 754 records/s | 954 records/s |
| REMEMBER, 4 in flight (`remember_many`) | not possible | 2,023 records/s |

- Requests in flight, with prebuilt frames (host, f22b832): 1: 1,016/s; 2: 1,824/s; 3: 2,046/s; 4: 2,017/s;
  5: 2,034/s; 8: 2,036/s. No BUSY reply at any setting. A 266-byte request takes 0.443 ms on the wire at
  6 Mbaud, so about 2,256/s is the ceiling; 4 in flight reaches 90% of it.
- On 59519aa the same benchmark gives REMEMBER p50 1,025 us, 961/s one at a time and 2,016/s with 4 in flight.

### Engine: full scans with no box and no time window skip line 0 (device)

`visit_all()` ran the line-0 gate on every record even with no box and no time window, only to reject
tombstones that the dead bitmap already marks. It now skips the gate in that case.

`host/bench_scan.py` resets the board, fills it to capacity (98,304 records, seeded, 50 x 50 x 3 m, 8 labels,
50 trajectories) and runs the same 160 queries on each firmware. RECALL figures are the engine's own
`last_recall_us` (device). WHERE and TRAJ have no device timer, so theirs are host round trips.

| Query | f22b832 p50 / p99 | 59519aa p50 / p99 | Change |
|---|---|---|---|
| Recall, whole memory (device) | 171.1 / 171.3 ms | 123.5 / 124.4 ms | 28% less |
| Recall, whole memory, label filter (device) | 76.8 / 77.0 ms | 73.7 / 74.1 ms | 4% less (label is on line 0) |
| Recall, whole memory, time window (device) | 113.8 / 114.0 ms | 114.8 / 115.0 ms | unchanged: the gate still runs |
| Recall, 1 m box (device) | 0.18 / 0.28 ms | 0.18 / 0.28 ms | unchanged: other path |
| Recall, 5 x 5 x 3 m box (device) | 3.39 / 4.02 ms | 3.41 / 4.01 ms | unchanged: other path |
| WHERE, whole memory (host round trip) | 171.7 / 171.8 ms | 124.4 / 124.7 ms | 28% less |
| Trajectory (host round trip) | 105.9 / 106.2 ms | 62.0 / 62.4 ms | 41% less (now reads line 3 only) |

- All 160 answers are identical on both firmwares (`--compare`), and `host/test_device.py` passes on 59519aa.
- Whole-memory recall is now about 62x slower than the cloud CPU (123.5 ms vs 2.0 ms), down from 85x. The
  estimate before the change was about 35% less; the device gives 28%. What is left is 1.26 us per
  record, of which the dot product is about 0.1 us; most of the rest is likely the two PSRAM lines of the
  embedding.
- sim: `test_full_scan_gate` runs 300 recalls and WHEREs and 8 trajectories with and without a
  gate-forcing time window, after forgets by id and by box, SLEEP, eviction and slot reuse: identical
  answers, equal to brute force, no forgotten id. Clean under AddressSanitizer and UBSan; `make test` passes.

### Other measurements (host, 2026-11-30)

| Check | Result |
|---|---|
| Watchdog trip point: gap between a POSE reply and the next POSE, rule armed, 4 trials per gap | 95, 98 and 99.5 ms: no e-stop. 100.5 ms: 2 of 4. 102 and 105 ms: 4 of 4. Matches 100 ms plus up to one 1 ms tick. |
| POSE round trip, idle | p50 304 us, p99 397 us, max 413 us |
| POSE round trip while whole-memory recalls run (20,000 records, 3,251 POSEs) | p50 342 us, p99 871 us, max 3,951 us. The worst cases fit a POSE reply queued behind a 1.3 kB RECALL reply on the shared UART (2.2 ms on the wire). |
| Whole-memory recall at 20,000 records (device, f22b832) | 36.6 ms, 1.83 us per record: the same per-record cost as at 98,304 |

### Found on the way

- `test_device.py` disarms its last stop zone and closes the port straight away. Reopening the port resets
  the board (macOS), and in one of the two runs today the reset came before the engine task had written
  the disarm to flash: the board booted with that zone restored and the e-stop held. It was released with
  CLEAR_ESTOP and a disarm, after waiting for PERSIST `unsaved` = 0. See open issue 10.

## Durable stop zones and faster box queries (2026-11-30)

Same branch: `4ff6de1` (durability), `53de08b` and `ac87734` (box queries). ac87734 is on the board.

### A stop zone change survives a reset right after it (device)

REFLEX_ARM is answered on the fast path, and the engine task wrote the rule to flash up to 20 ms later,
so a reset in between undid the change. Now:

- **PERSIST action SYNC (2).** The engine task writes everything still owed (kills, then rules, then
  pinned records and counters; never an erase) before it answers. `unsaved` in the reply counts what
  could not be written.
- **The client waits by default.** `reflex_arm`, `reflex_disarm` and `tag` use `durable=True`: they send
  SYNC and raise `PTNotDurable` if the journal could not write. Firmware without SYNC is handled by
  polling the status.
- **An idle engine task starts the write at once.** A rule change on the fast path now wakes it.

`host/test_device_durable.py` arms a zone and closes the port at once (reopening resets the board),
checks the zone at boot, then does the same for a disarm:

| Firmware and client | Arm lost | Disarm lost | Arm/disarm round trip (host) |
|---|---|---|---|
| 59519aa, client does not wait | 10 of 10 | 10 of 10 | p50 0.35 ms |
| 4ff6de1, client does not wait (engine wake only) | 0 of 10 | 0 of 10 | p50 0.41 ms |
| 4ff6de1 and ac87734, client waits for SYNC (default) | 0 of 10 | 0 of 10 | p50 1.48 ms, max 1.61 ms |

The wake alone was enough here because the engine was idle. While it runs a long query the window is
as long as that query, so SYNC is the guarantee. sim: `test_persist` shows the loss without SYNC and the
survival with it; `host/test_client_durable.py` covers the client side. Closes open issue 10.

### Box queries and novelty (device)

The bench build now times every box scan: PT_PROFILE counters in `visit_box`, printed by `main/bench.c`.
The earlier benchmark only ran with an empty memtable, because N is a multiple of its size. The new
steady-state rows have 512 entries in it, as in normal operation. Everything here is the bench build,
98,304 records, PT_REFINE_DIV=1.

Where a box scan's time went before the change (device, us per query):

| Query | Decompose box | Index seeks | Candidate scan | Memtable scan | Total |
|---|---|---|---|---|---|
| 1 m box, memtable empty | 62.4 | 27.8 | 86.4 | 0.4 | 177.3 |
| Novelty, memtable empty | 87.0 | 29.8 | 23.2 | 0.0 | 140.4 |
| 1 m box, 512 in the memtable | 63.2 | 27.4 | 84.7 | 108.3 | 283.9 |
| Novelty, 512 in the memtable | 86.5 | 27.5 | 22.4 | 112.2 | 248.9 |

The binary-search seeks, which the estimate before measuring blamed, were the smallest part. Changes:

1. **Sorted memtable.** It is kept sorted (binary insert, memmove in internal SRAM), and box queries
   binary-search it per range. `flush_mem` no longer sorts it.
2. **Cheaper decomposition.**
   - An unrolled 3D Hilbert key with a bit-spreading interleave, equal to the old loop on 604,680 keys.
   - Each emitted cell's key is computed at that cell's own level.
   - Small boxes list their cells directly instead of walking down from the root.
   - Small outputs are insertion-sorted.
   - The ranges are identical to before on 20,000 random boxes.
3. **Fence.** Every 32nd main-index key is copied to internal SRAM (24 KB), so a seek reads one
   512-byte block of the PSRAM index. The operation that changed the index rebuilds it.
4. **No needless 64-bit division.** A 32-bit divide in `to_cell`, and no 64-bit divide for an open
   upper time bound.

After, same build and benchmark (device, us per query):

| Query | Decompose box | Index seeks | Candidate scan | Memtable scan | Total |
|---|---|---|---|---|---|
| 1 m box, memtable empty | 13.8 | 10.6 | 88.0 | 0.0 | 112.7 |
| Novelty, memtable empty | 20.1 | 10.1 | 23.2 | 0.0 | 53.8 |
| 1 m box, 512 in the memtable | 13.9 | 10.4 | 87.4 | 3.0 | 114.9 |
| Novelty, 512 in the memtable | 20.0 | 9.8 | 22.4 | 3.2 | 55.7 |

Latency (device, bench build, p50 / p99):

| Operation | Before | Changes 1 and 2 | All four |
|---|---|---|---|
| Insert, with automatic novelty | 3,552 records/s | 6,847 records/s | 9,393 records/s |
| Novelty, memtable empty | 137 / 234 us | 99 / 168 us | 53 / 101 us |
| Novelty, 512 in the memtable | 245 / 362 us | 97 / 173 us | 55 / 104 us |
| Recall, 1 m box, memtable empty | 175 / 354 us | 148 / 285 us | 116 / 227 us |
| Recall, 1 m box, 512 in the memtable | 282 / 472 us | 151 / 284 us | 119 / 234 us |
| Recall, 5 x 5 x 3 m box | 2,959 / 3,743 us | 2,852 / 3,575 us | 2,858 / 3,584 us |
| Recall, whole memory | 120.9 ms | 121.6 ms | 122.3 ms |
| Sleep pass | 57.3 ms | 56.3 ms | 57.3 ms |
| 50 random recalls vs brute force | 50/50 | 50/50 | 50/50 |

- **PT_REFINE_DIV, re-measured on top.** 2 gives a 1 m box at 144 / 238 us, novelty 148 / 190 us and
  inserts at 4,884/s: fewer candidates, but the decomposition costs more than that saves. 1 stays.
- **Over PT-ISA at capacity** (`host/bench_scan.py`, device `last_recall_us`): 1 m box p50 0.18 -> 0.12 ms
  and p99 0.28 -> 0.23 ms; 5 x 5 x 3 m box 3.39 -> 3.19 ms. All 160 answers are identical to f22b832.
- **Lazy fence rebuild, fixed.** The first version (53de08b) rebuilt the fence in the next query, which
  showed as a 1.64 ms maximum for a 1 m box. ac87734 rebuilds it where the index changes.
- **Link on ac87734** (host, `bench_link.py`): REMEMBER p50 880 us, 1,128 records/s one at a time,
  2,032/s with 4 in flight; RECALL, 1 m box, 3,000 records, p50 1,371 us.
- **Against the chip report's proposed G0 gate:**
  - REMEMBER passes: 2,032/s over the link, 9,393/s in the engine.
  - Novelty is at the line: 101 us p99 with the memtable empty, 104 us with 512 entries, against 100 us.
  - A 1 m recall passes at p50 (116-119 us) but not at p99 (227-234 us). What is left is the candidate
    scan: 72 index entries and line-0 reads for 13 hits, about 0.85 us each (open issue 11).
- **Checks:** sim `make test` passes, and test_core and test_persist are clean under AddressSanitizer
  and UBSan. On ac87734, `test_device.py` passes and `test_device_durable.py` loses nothing.

## ESP32-S3 port (2026-12-01)

The same firmware on a Waveshare ESP32-S3 board, branch `port/esp32s3` (528264d).

### Board facts (device)

| Item | Value | How it was read |
|---|---|---|
| Board | Waveshare, ESP32-S3FH4R2; its factory app (Arduino: RGB LED over RMT, Wi-Fi) fits the ESP32-S3-Zero | esptool, the backup; not confirmed by eye |
| Chip | ESP32-S3 (QFN56) rev v0.2, dual-core Xtensa LX7, 240 MHz | esptool |
| Flash | 4 MB in the package, XMC (0x46 / 0x4016), quad, 3.3 V | esptool flash_id |
| PSRAM | 2 MB in the package, AP 3.3 V, quad, run at 80 MHz | esptool, boot log |
| MAC | a0:f2:62:ea:d1:f8 | esptool |
| Host link | the chip's USB Serial/JTAG (GPIO19/20), the board's only USB-C; Espressif 303a:1001, `/dev/cu.usbmodem2101` | ioreg |

Backup before the first flash: `backup/esp32s3_a0f262ead1f8_full-flash_2026-12-01.bin`, 4,194,304 B,
SHA-256 `f4789388bf03f1de...2c53d7d5`, checked against the chip with `esptool verify_flash`. It held
the Arduino app in `app0` (Arduino core on ESP-IDF v4.4.6) and an empty `app1`, `spiffs` and `coredump`, so
the range LOCUS uses for `ptjournal` (0x200000 to 0x3FFFFF) was blank and the first boot erased nothing.

### What the port changed

- `sdkconfig.defaults` keeps the options every target shares; `sdkconfig.defaults.esp32p4` and
  `sdkconfig.defaults.esp32s3` hold the rest. A P4 config generated from the new files equals one
  from the old file except for four new LOCUS options, which take the old hard-coded values.
- The PT-ISA link is the console port: UART0 on the P4, USB Serial/JTAG on the S3. USB has no line
  rate, so the S3 reports 115200 in its ready line and the host stays there.
- `CONFIG_LOCUS_CAPACITY` (P4 98,304; 0 = sized at boot from the free PSRAM after the journal's
  share) and `CONFIG_LOCUS_PIN_*` (P4 GPIO20/21/22, S3 GPIO4/5/6, clear of USB, the in-package flash
  and PSRAM, strapping pins and the S3-Zero's LED on GPIO21).
- The S3 runs the C dot product: the PIE kernel is P4 assembly.

### Boot (device)

Capacity 6,144 records (2,046 KB of PSRAM free before the store, the journal's 134 KB kept back);
the journal opens in 31 ms empty and 44 ms with 71 records; the ready line is logged at 316 ms.
The P4 holds 16 times as many records.

### Tests on the board (device, host round trips where noted)

| Test | Result |
|---|---|
| `test_device.py` | pass: recall matches brute force, novelty, trajectory, reflex, forget, sleep; with a rule armed and no POSE for 300 ms the watchdog has tripped and latched |
| `test_device_persist.py` | pass: 71 pinned records and the stop zone back after a reset; no erase and no false e-stop while armed; longest task stall while writing 1,409 us (device) |
| `test_device_durable.py`, 10 cycles with SYNC | arm lost 0 times, disarm lost 0 times; round trip p50 1.41 ms (host) |
| `test_device_reset_midwrite.py`, 25 rounds | all 349 acknowledged records back every time; 2 torn entries repaired at boot |

### Link (host, `bench_link.py`)

| | ESP32-S3, USB Serial/JTAG (528264d) | ESP32-P4, UART0 at 6 Mbaud (ac87734) |
|---|---|---|
| STATS p50 / p99 | 201 / 292 us | not measured on ac87734 (381 / 463 us on 28212ca) |
| REMEMBER p50 / p99 | 953 / 1,413 us | 880 us p50 |
| RECALL, 1 m box, 3,000 records, p50 / p99 | 1,225 / 1,462 us | 1,371 us p50 |
| REMEMBER, one at a time | 1,014 records/s | 1,128 records/s |
| REMEMBER, 4 in flight (`remember_many`) | 2,310 records/s | 2,032 records/s |

One request at a time the S3's round trips are within 10% of the P4's, and STATS is faster; with 4
in flight REMEMBER is 14% faster than over the P4's 6 Mbaud UART.

### Queries at capacity (device, `bench_scan.py` on 5c6b3ac)

The same seeded data and queries as on the P4, but 6,144 records in the same 50 x 50 x 3 m space, so
box queries meet 1/16 of the candidates. Times are the device's `last_recall_us` unless marked.
Answers saved to `backup/scan_s3_5c6b3ac.json` for later `--compare` runs on the S3.

| Query | ESP32-S3, 6,144 records | ESP32-P4, 98,304 records |
|---|---|---|
| Fill to capacity, 4 in flight (host) | 2,300 records/s | |
| Recall, whole memory, p50 / p99 | 52.44 / 52.94 ms | 123.5 / 124.4 ms (59519aa) |
| Recall, whole memory, label filter | 20.32 / 20.70 ms | 73.7 / 74.1 ms |
| Recall, whole memory, time window | 13.26 / 13.27 ms | 114.8 / 115.0 ms |
| Recall, 1 m box | 0.07 / 0.12 ms | 0.12 / 0.23 ms (53de08b) |
| Recall, 5 x 5 x 3 m box | 1.29 / 1.41 ms | 3.19 ms p50 |
| WHERE, whole memory (host round trip) | 52.31 / 52.41 ms | 124.4 / 124.7 ms |
| TRAJ (host round trip) | 17.08 / 17.48 ms | |

A whole-memory recall costs 8.5 us per record on the S3 and 1.26 us on the P4: no SIMD dot product,
quad PSRAM at 80 MHz instead of 200 MHz, and 240 MHz cores instead of 400 MHz.

### Found on the way

- On the S3's USB Serial/JTAG, RTS going high resets the chip at once, and it boots while RTS is still
  high: the ROM banner arrived 50 ms into a 1 s pulse. `pt_client.py` flushed its input inside the
  pulse, which threw the start of the boot log away: with a flush during or just after the pulse the
  banner was lost in 6 of 6 trials, without one it arrived in 7 of 7. It now flushes before the pulse.
- Opening the port resets the S3 too, as on the P4.
- ESP-IDF's `export.sh` only puts the toolchains of the targets in `idf-env.json` on PATH, and that file
  lists `esp32p4` only, so the newly installed Xtensa compiler was added to PATH by hand for these
  builds. `install.sh esp32s3` would register the target properly (and also fetch the Xtensa GDB).

## Open issues

1. Reflex latency (about 2 us) was measured with the trigger pin driving itself on an idle system. It has
   not been measured over a wire, under load, or with a scope.
2. Whole-memory recall is still about 62x slower than the cloud CPU (123.5 ms, device) after the SIMD dot
   product and the full-scan gate skip. What is left is mostly PSRAM reads of the embeddings; a layout
   that packs embeddings separately, DMA into internal RAM, or a prefilter would be next.
3. With 4 requests in flight (`remember_many`) REMEMBER reaches about 2,020 records/s, 90% of what 6 Mbaud
   can carry. More needs the HS USB port.
4. Opening the serial port on macOS resets the board, even with DTR and RTS released. Pinned records
   and stop zones now survive that (see Persistence); ordinary memories are still lost on every reconnect.
5. GPIO20 has no pull resistor on the board, so the e-stop line floats while the chip is in reset. The
   firmware now drives it high (stop) from the first line of `app_main` until memory is restored.
6. `main/bench.c` carries its own copy of the generator and brute-force check from `sim/test_core.c`.
7. The newer esptool (5.3.dev2, from the IDF v6.1 environment) drops the stream when reading flash at
   460800 baud and above on this board. esptool 4.14 from the v5.5.6 environment reads at 921600.
8. The board model was identified from its flash ID and schematic, not by looking at it.
9. The benchmark build leaves the task watchdog off; a 9 s brute-force pass would trip it.
10. Fixed in 4ff6de1: REFLEX_ARM and its disarm were acknowledged before they were on flash, and a reset
    within about 20 ms undid them. The client now waits for PERSIST SYNC by default. A host that sends
    REFLEX_ARM without SYNC still gets the reply before the write.
11. Box queries spend most of their time on candidates outside the box: a 1 m box reads 72 index entries
    and their records' line 0 for 13 hits. The cell coordinates (or the frame) in the index entry would
    reject most of them without touching the record.
12. ESP32-S3: the on-device benchmark build (`CONFIG_LOCUS_BENCH=y`) hung the board on its first run,
    and its USB went with it. The port stayed listed, but no RTS reset, esptool connection or JTAG
    request (OpenOCD could not read a string descriptor) got an answer. It took a power cycle with BOOT
    held to recover. The capture had received about 1.5 kB of the console, roughly the ROM and
    bootloader lines, when the output stopped. Not explained yet. The same `bench.c` built for the Mac
    against the same engine finishes at 6,144 records in 0.26 s (host), so the engine is not looping.
    The normal build ran every device test above and `bench_scan.py` at capacity (30 whole-memory
    recalls among 160 queries) without a hang, so long PSRAM scans are not the trigger either. Until
    this is understood the S3 has no on-device numbers for novelty, insert rate or reflex latency.
