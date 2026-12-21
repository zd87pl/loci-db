# LOCUS hardware co-processor (ESP32-P4 & ESP32-S3)

Firmware, host tools, and measured board numbers. Source: [`../firmware/locus-fw/`](../firmware/locus-fw/).

LOCUS turns an ESP32 into a Perception Tensor co-processor that sits next to a Raspberry Pi or Jetson. It remembers what the robot saw, where and when; answers box, time and label queries; scores surprise; consolidates old memories while idle; and runs a reflex path that can hold an e-stop line even if the host's Linux hangs.

Firmware, the Python client (`host/pt_client.py`, method names aligned with LOCI), the robot bridge, the simulator and the bring-up log:

- Source and flash instructions: [`../firmware/locus-fw/README.md`](../firmware/locus-fw/README.md)
- Measured board results: [`../firmware/locus-fw/RESULTS.md`](../firmware/locus-fw/RESULTS.md)
- Bridge from OAK-D detections and ROS 2 pose into LOCUS: [`../firmware/locus-fw/host/locus_bridge/README.md`](../firmware/locus-fw/host/locus_bridge/README.md)

**Boards that have run the firmware** (from `RESULTS.md`):

| | ESP32-P4 | ESP32-S3 |
|:--|:--|:--|
| Board tested | Waveshare ESP32-P4-WIFI6, ESP32-P4 rev v3.2, 32 MB flash, 32 MB PSRAM | Waveshare ESP32-S3FH4R2 rev v0.2, 4 MB flash, 2 MB PSRAM |
| Capacity | 98,304 records × 256 B | 6,144 records, sized at boot from free PSRAM |
| Host link | UART0 via CH343, 6 Mbaud after the boot log | native USB Serial/JTAG |
| Dot product | P4 PIE SIMD kernel, bit-exact vs the C loop at boot | C loop (PIE assembly is P4-only) |
| Device tests | `test_device.py`, persist, durable stop zones, reset mid-write | same host tests; all passed on the board |

**On-device numbers, ESP32-P4** (bench build, 98,304 records, `esp_timer`; latest figures in `RESULTS.md` after the 2026-11-30 box-query work):

| Operation | Result |
|:--|:--|
| Novelty, 300 mm neighbourhood, memtable empty | **53 µs p50 / 101 µs p99** |
| Novelty, 512 entries in the memtable | 55 µs p50 / 104 µs p99 |
| Recall, 1 m box, memtable empty | **116 µs p50 / 227 µs p99** |
| Recall, 1 m box, 512 in the memtable | 119 µs p50 / 234 µs p99 |
| Recall, 5 × 5 × 3 m box | 2,858 µs p50 / 3,584 µs p99 |
| Insert, with automatic novelty | **9,393 records/s** |
| Recall, whole memory | 122.3 ms p50 |
| Reflex, trigger edge → e-stop pin high | p50 **1.96–1.99 µs**, p99 2.04–2.05 µs over 1,000 trials, 0 misses. Measured with the trigger pin driving itself on an idle system; not yet scoped over a wire or under load. |
| Host watchdog | rule armed, no `POSE` for 100 ms (+ up to one 1 ms tick) asserts e-stop |
| Durable persistence | pinned records, armed stop zones and the id counter journalled to a 2 MiB flash partition; ordinary memories stay in RAM. With `PERSIST SYNC`, 10/10 arm and disarm cycles survived an immediate reset. |

**On-device numbers, ESP32-S3** (6,144 records, same 50 × 50 × 3 m synthetic space, so box queries meet about 1/16 of the P4's candidates):

| Operation | Result |
|:--|:--|
| Recall, 1 m box | 0.07 ms p50 / 0.12 ms p99 |
| Recall, 5 × 5 × 3 m box | 1.29 ms p50 / 1.41 ms p99 |
| Recall, whole memory | 52.44 ms p50 / 52.94 ms p99 |
| Fill to capacity, 4 REMEMBERs in flight (host) | 2,300 records/s |
| Link, `remember_many` 4 in flight (host) | 2,310 records/s |

The S3 on-device benchmark build (`CONFIG_LOCUS_BENCH=y`) hung the board on its first run, so `RESULTS.md` has **no S3 on-device figures for novelty, insert rate or reflex latency**. The normal S3 build ran the device tests and `bench_scan.py` at capacity without a hang.

**Host link on the P4** (includes Python, USB-UART and the UART; not a device figure): at 6 Mbaud, REMEMBER p50 880 µs, 1,128 records/s one at a time, **2,032 records/s** with 4 in flight (`remember_many`).

Flash the P4 (ESP-IDF v5.5.6; details and PSRAM/capacity notes in the firmware README):

```bash
cd firmware/locus-fw
. $IDF_PATH/export.sh
idf.py set-target esp32p4
idf.py build flash
python3 host/pt_client.py /dev/ttyACM0
python3 host/test_device.py /dev/ttyACM0
```
