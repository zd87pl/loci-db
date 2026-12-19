# locus-fw: LOCUS dev kit firmware (PT-ISA v0.1)

Turns an ESP32-P4 (or, with 1/16 of the memory, an ESP32-S3) into a Perception Tensor co-processor
that sits next to a Raspberry Pi or Jetson. It remembers what the robot saw, where and when; answers box, time and label queries;
scores surprise; consolidates old memories while idle; and runs a reflex path that can hold an
e-stop line even if the host's Linux hangs.

## Status

| Part | State |
|---|---|
| `components/pt_core/` engine + protocol | Compiles warning-free (`-Wall -Wextra -Werror`) for x86-64 and 32-bit RISC-V (rv32imafc, the P4's ISA class). All unit tests pass, also under AddressSanitizer and UBSan. |
| `host/` Python client | End-to-end test passes against the simulator. |
| Whole firmware | Builds with ESP-IDF v5.5.6 for `esp32p4` and `esp32s3` with zero warnings. Runs on a Waveshare ESP32-P4-WIFI6 (ESP32-P4 rev v3.2) and on a Waveshare ESP32-S3 board (ESP32-S3FH4R2, rev v0.2, 6,144 records): all device tests pass on both, see [RESULTS.md](RESULTS.md). ESP-IDF v6.x is untested. |
| Benchmarks | The table below is from a 2.3 GHz Xeon VM, **not the P4**. Measured on the P4 ([RESULTS.md](RESULTS.md)): novelty 53 µs, 1 m box 116 µs, insert 9,393 records/s (8–17× slower than the cloud CPU for box queries, novelty and insert), whole-memory recall 122 ms (about 61× slower). |

## Layout

```
components/pt_core/   portable C11 engine, no ESP-IDF dependencies
  include/pt_record.h   the 256-byte record (static asserts pin every offset)
  include/pt_isa.h      opcodes and packed wire structs
  pt_engine.c           storage, Hilbert index, REMEMBER/RECALL/NOVELTY/TRAJ/WHERE/TAG/SLEEP/FORGET/STATS
  pt_hilbert.c          3D/4D Hilbert keys, box -> key-range decomposition
  pt_proto.c            framing, CRC, dispatch
  pt_reflex.c           reflex rules (stop zones)
main/main.c           ESP32-P4 / ESP32-S3: two cores, link (UART0 or USB Serial/JTAG), e-stop GPIO interrupt, host watchdog
sdkconfig.defaults*   shared options, then .esp32p4 and .esp32s3 per target
sim/                  same engine over stdin/stdout, unit tests, benchmark
host/pt_client.py     Python client; method names match LOCI-DB
```

## Run the tests (any Linux or macOS machine)

```
cd sim
make test      # unit tests against brute force + Python end-to-end test
make bench     # benchmark
```

## Build and flash (ESP32-P4)

```
. $IDF_PATH/export.sh            # ESP-IDF v5.5 (built and tested with v5.5.6)
idf.py set-target esp32p4
idf.py build flash
python3 host/pt_client.py /dev/ttyACM0     # resets the board, prints memory stats
python3 host/test_device.py /dev/ttyACM0   # end-to-end and watchdog tests on the board
python3 host/bench_link.py /dev/ttyACM0    # host-side round-trip latency and throughput
python3 host/bench_scan.py /dev/ttyACM0 --save a.json   # fill to capacity, time queries on the device
python3 host/bench_scan.py /dev/ttyACM0 --compare a.json   # same on new firmware: answers must match
```

Measured results on the Waveshare ESP32-P4-WIFI6 are in [RESULTS.md](RESULTS.md). The on-device
benchmark is `main/bench.c`, enabled with `CONFIG_LOCUS_BENCH=y`.

Before flashing, set `CONFIG_LOCUS_PIN_ESTOP_OUT` and `CONFIG_LOCUS_PIN_TRIGGER_IN` (`idf.py menuconfig`,
menu LOCUS) to free pins on your board. Also check your PSRAM size: `CONFIG_LOCUS_CAPACITY` 98304
needs the 32 MB part, so use 40960 on 16 MB, or 0 to size the store at boot.
On the Waveshare ESP32-P4-WIFI6 the only USB-C port is a CH343 bridge on UART0, so UART0 carries
both: the boot log as text at 115200 baud, then PT-ISA frames at `CONFIG_LOCUS_UART_BAUD`
(6 Mbaud by default). `pt_client.py` follows the switch.

## Build and flash (ESP32-S3)

Tested on a Waveshare ESP32-S3 board with an ESP32-S3FH4R2 (4 MB flash, 2 MB PSRAM, native USB only,
like the ESP32-S3-Zero). The S3 build lives in its own build directory, so the P4 build is untouched.

```
./install.sh esp32s3                     # once, in the ESP-IDF directory: the Xtensa toolchain
. $IDF_PATH/export.sh
idf.py -B build-s3 -D SDKCONFIG=build-s3/sdkconfig -D IDF_TARGET=esp32s3 build
idf.py -B build-s3 -D SDKCONFIG=build-s3/sdkconfig -D IDF_TARGET=esp32s3 -p /dev/cu.usbmodemXXXX flash
python3 host/test_device.py /dev/cu.usbmodemXXXX     # the same host tools as for the P4
```

- The board's USB-C port is the chip's own USB Serial/JTAG. It carries the boot log, then PT-ISA
  frames; there is no baud rate to switch, and opening the port resets the board.
- Capacity is sized at boot from the free PSRAM (`CONFIG_LOCUS_CAPACITY=0`): 6,144 records with 2 MB.
- E-stop out GPIO4, trigger in GPIO5, bench drive GPIO6 (`CONFIG_LOCUS_PIN_*`). GPIO19/20 are the
  USB port, 26-32 the in-package flash and PSRAM, 21 the ESP32-S3-Zero's RGB LED.
- The dot product is the C loop; the PIE kernel in `main/pt_dot_pie.S` is ESP32-P4 code.
- The on-device benchmark build hung this board on its first run (RESULTS.md, open issue 12).

## How the P4 is used

| Where | What |
|---|---|
| Core 0, `pt_comm` | Reads frames from UART0. `POSE` and `REFLEX_ARM` are handled immediately and never wait behind memory work. |
| Core 1, `pt_engine` | Every memory operation, one at a time (the engine is single-threaded by design). |
| PSRAM | Records (24 MB), the sorted Hilbert index (16 B per record), free list. |
| Flash, `ptjournal` (2 MiB) | Pinned records, armed stop zones and the id counter survive a reset (`pt_journal.c`, `pt_persist.c`). Ordinary memories do not. |
| Internal SRAM | Memtable (recent inserts), 1-bit-per-slot dead map, query scratch. |
| GPIO interrupt (IRAM) | Rising edge on the trigger pin while any rule is armed drives the e-stop pin high, in microseconds. |
| `esp_timer`, 1 ms | Host watchdog: from the moment a rule is armed, no `POSE` for 100 ms means e-stop. Also samples the trigger pin level. |

## How a query works

1. The box (mm) is converted to 4096³ Hilbert cells and covered with a few dozen sorted key ranges.
2. Each range is a binary search plus a sequential scan of the index. No record is touched yet.
3. For each candidate, only line 0 (64 B) is read: exact position, frame, time, label, tombstone.
4. Only survivors pay for the 128 B embedding read and the dot product.

## PT-ISA v0.1 on the wire

Frame: `'P' 'T' | ver | op | seq u16 | len u16 | payload | crc16`, little-endian, CRC-16/CCITT-FALSE
over `ver..payload`. Replies use `op | 0x80`, the same `seq`, and a status byte first.

| Op | Code | LOCI-DB | Request | Reply |
|---|---|---|---|---|
| REMEMBER | 0x01 | remember | 256 B record | id, novelty |
| RECALL | 0x02 | recall | query (208 B) | up to 32 hits x 40 B |
| NOVELTY | 0x03 | novelty | record + optional predicted embedding | novelty 0–255 |
| TRAJ | 0x04 | trajectory | traj id, time range | up to 64 hits, in sequence order |
| WHERE | 0x05 | (keys demo) | query | hits, newest first |
| TAG | 0x06 | new | id, valence, pin, reflex, radius | reflex rule slot |
| REFLEX_ARM | 0x07 | new | box, frame, slot, action | slot |
| SLEEP | 0x08 | raw → summary aging | budget ms, min age s | merged, summaries, freed |
| FORGET | 0x09 | new | id, or box + time | count |
| STATS | 0x0A | memory_stats | none | counters |
| PERSIST | 0x0C | new | action: status, wipe, or sync (write what is owed, then answer) | journal status: live, unsaved, errors, restored at boot, longest stall |
| POSE | 0x0B | new | pose, heading, time | e-stop state |

## Benchmark (2.3 GHz Xeon VM, 120,000 records in a 50 × 50 × 3 m space)

| Operation | p50 | p99 |
|---|---|---|
| Insert, with automatic novelty | 92,000 records/s | |
| Recall, 1 m box (~16 candidates) | 11 µs | 42 µs |
| Recall, 5 × 5 × 3 m box (~1,200 candidates) | 172 µs | 307 µs |
| Recall over all 120,000 records | 2.0 ms | 8.2 ms |
| Novelty, 300 mm neighbourhood | 6.5 µs | 13 µs |

For comparison, LOCI-DB's published Python/Qdrant spatial box query is 97.5 ms at N=100 and
580 ms at N=1,000 (on different hardware).

## Known gaps and next steps

1. First build and flash on the Waveshare kit; then measure recall p50/p99, insert rate, and
   trigger-to-e-stop latency with a scope.
2. Switch the transport to TinyUSB on the USB 2.0 High-Speed port. USB-Serial/JTAG is full speed
   (12 Mbps, about 4,000 records/s), which is fine for bring-up.
3. Done: a SIMD dot product using the P4's AI instruction extensions (`main/pt_dot_pie.S`), 24x faster
   than the C loop on the device. Not done: the query vector and top-k in the 8 KB TCM.
4. An id → slot hash map. TAG and FORGET by id are linear scans today.
5. `PT_REFINE_DIV` (in `pt_hilbert.c`) trades range count against candidate count. Measured on the P4
   on 2026-11-29 and again after the 2026-11-30 index work: 1 is fastest. What a 1 m box query spends
   now is mostly candidates outside the box (RESULTS.md, open issue 11).
6. SLEEP writes at most 64 summaries per call, so call it repeatedly while idle or charging.
7. The 4D key's time axis covers about 68 hours at 60 s cells; widen `t_cell_ns` for longer runs.
8. A ROS 2 bridge on the Pi: odometry and OAK-D embeddings become `REMEMBER` and `POSE` calls.
9. `crc32` is sealed at write and on TAG. Counters that change in RAM (decay, replays) are re-sealed
   only when a record is exported.
