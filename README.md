<p align="center">
  <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/assets/loci-banner.png" alt="LOCI: spatial memory for Physical AI" width="100%">
</p>

<p align="center">
  <b>Spatial memory for Physical AI.</b><br>
  Robots, drones, wearables and world models remember <i>what</i> they saw, <i>where</i> and <i>when</i>, and notice what's new.
</p>

<p align="center">
  <a href="https://github.com/zd87pl/loci-db/actions/workflows/ci.yml"><img src="https://github.com/zd87pl/loci-db/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/loci-stdb/"><img src="https://img.shields.io/pypi/v/loci-stdb.svg?label=pypi%3A%20loci-stdb" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License: Apache 2.0"></a>
  <a href="docs/MCP_SERVER.md"><img src="https://img.shields.io/badge/MCP-server-8A2BE2" alt="MCP server"></a>
  <a href="firmware/esp32-p4-client/"><img src="https://img.shields.io/badge/hardware-ESP32--P4%20pendant-orange" alt="ESP32-P4 pendant prototype"></a>
  <a href="https://github.com/zd87pl/loci-db/stargazers"><img src="https://img.shields.io/github/stars/zd87pl/loci-db?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#three-demos-you-can-run-today">Demos</a> ·
  <a href="#the-pendant-a-spatial-memory-you-can-wear">The pendant</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#faq">FAQ</a> ·
  <a href="ROADMAP.md">Roadmap</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/assets/loci-demo.gif" alt="A simulated warehouse robot builds spatial memory while it patrols, then answers place-and-time and similarity queries" width="100%">
  <br>
  <sub>A warehouse robot builds memory as it patrols, then answers <i>"what happened in this aisle?"</i> and <i>"where have I seen this before?"</i> Runs locally in about 30 seconds: <a href="#three-demos-you-can-run-today">run the demo</a>.</sub>
</p>

---

## In one minute

LOCI is three things that fit together:

1. **A library.** `pip install loci-stdb` gives any embedding an address in space and time, with one query that combines *similarity*, *where* and *when*, plus a calibrated **"is this new?"** score. In-process by default; [Qdrant](https://qdrant.tech) when you need persistence and scale.
2. **A working assistant.** Point a camera around a room and ask out loud *"where did I leave my cup?"* The answer comes from the memory, not from guessing: *"Your cup was last seen in the center, in the middle area. That was 3 hours ago. It's to the left of the scissors."*
3. **A device.** An ESP32-P4 board (listed from about US$19, camera kits for more) with a camera and a speaker runs that assistant as a thin client, keeps working from a microSD card and an on-device speech recogniser when the network is gone, and reaches its host anywhere through a Cloudflare Tunnel. It is the prototype of a **pendant for blind and visually impaired people**, and everything about it is in this repository.

No cloud account is required for any of the three. Camera frames never leave your LAN unless you choose to publish the host.

## Why LOCI?

Physical AI runs on memory. A robot that forgets where it saw the pallet, a drone that can't tell what changed since yesterday's flight, a person who can't see where the keys went: each needs to remember **what** was perceived, **where**, and **when**.

Vector databases store the *what*. LOCI stores all three, indexes them together, and answers the questions embodied systems actually ask:

| The question | The LOCI call |
|:--|:--|
| *"Where did I last see the red toolbox?"* | `query(vector)` returns the matching memory with its `(x, y, z, t)` |
| *"What happened in aisle 3 in the last 10 minutes?"* | `query(vector, spatial_bounds=..., time_window_ms=...)` |
| *"Is what I'm about to see new?"* | `predict_and_retrieve(...)`, which returns a **novelty score** in `[0, 1]` |
| *"How did I get here?"* | `get_trajectory(...)` / `get_causal_context(...)` |

|  | Plain vector DB | LLM agent memory | **LOCI** | LOCI Cloud |
|:--|:--|:--|:--|:--|
| Built for | any embedding | chat and text facts | **sensor and world-model embeddings in space and time** | the same, shared by devices and fleets |
| `(x, y, z, t)` as a first-class index | payload filters you wire up yourself | not applicable | **Hilbert-bucketed 4D address** | yes, the same address |
| Space + time + similarity in one call | DIY | not applicable | **one `query(...)`** | yes, same results |
| "Is this new?" | not built in | not built in | **calibrated novelty score** | yes, the same score |
| Trajectories and causal links | not built in | not built in | **built in** | yes |
| Memory that ages gracefully | TTL / delete | varies | **episodic → summary consolidation, bounded storage** | yes, the same summaries |
| Infra needed to try it | a server | varies | **none** (in-process), or Qdrant for production | a project key |

The LOCI Cloud column covers what `LociClient` cloud mode does against the managed service ([cloud/workers](cloud/workers/README.md)). "Yes" means a shared conformance suite runs the same golden cases through the library and the service in CI. What comes next (robot clients, scale, fleets) is in [docs/CLOUD_PLATFORM_DESIGN.md](docs/CLOUD_PLATFORM_DESIGN.md) §11.

## Quick start

No server, no Docker, no GPU:

```bash
pip install loci-stdb
```

```python
import time
import numpy as np
from loci import LocalLociClient, WorldState

rng = np.random.default_rng(0)
memory = LocalLociClient(vector_size=64)  # in-process: no server, no Docker

# A robot drives down a corridor. Each step it stores WHAT it sees
# (any embedding: CLIP, DINOv2, V-JEPA 2, ...), WHERE, and WHEN.
t0 = int(time.time() * 1000)
mug = rng.normal(size=64)
for step in range(100):
    seen = mug if step == 42 else rng.normal(size=64)  # passes a mug at step 42
    memory.insert(WorldState(
        x=step / 100, y=0.5, z=0.0,          # where (normalised to [0, 1])
        timestamp_ms=t0 + step * 100,         # when
        vector=seen.tolist(),                 # what
        scene_id="corridor",
        metadata={"step": step},
    ))

# "Where did I see this mug?"
hit = memory.query(vector=mug.tolist(), limit=1)[0]
print(f"mug seen at x={hit.x:.2f}, step {hit.metadata['step']}")   # x=0.42, step 42

# "What did I see in this part of the corridor, in the first 5 seconds?"
region = {"x_min": 0.3, "x_max": 0.5, "y_min": 0, "y_max": 1, "z_min": 0, "z_max": 1}
recent = memory.query(vector=mug.tolist(), spatial_bounds=region,
                      time_window_ms=(t0, t0 + 5_000), limit=3)

# "Is this new?" Novelty is 0 for familiar scenes and close to 1 for unseen ones.
for name, view in [("the mug", mug), ("something new", rng.normal(size=64))]:
    r = memory.predict_and_retrieve(context_vector=view.tolist(), predictor_fn=lambda v: v,
                                    current_position=(0.42, 0.5, 0.0))
    print(f"{name}: novelty={r.prediction_novelty:.2f}")   # the mug: 0.00, something new: 0.69
```

Swap `LocalLociClient` for `LociClient("http://localhost:6333", ...)` to use the same code on a persistent Qdrant backend (see [Production setup](#production-setup)). Three runnable scripts in [`examples/`](examples/) cover local use, Qdrant use and predict-then-retrieve.

## Three demos you can run today

| | What it shows | Run it |
|:--|:--|:--|
| **Warehouse robot** (the GIF above) | A simulated robot patrols, builds memory, then answers place-and-time and similarity questions. Five guided steps, in-process, no keys. | `pip install -e . fastapi "uvicorn[standard]"` then `uvicorn demo.app.main:app` and open `http://localhost:8000` |
| **Room assistant** ([`demo_spatial/`](demo_spatial/)) | Your phone's camera watches a room; you ask out loud where things are. Local Whisper for speech in, local or edge TTS for speech out; a VLM is optional. | `demo_spatial/run_demo.sh` and open the HTTPS URL it prints on your phone |
| **Handheld** ([design](docs/HANDHELD_DEMO_DESIGN.md)) | Raspberry Pi 5 + OAK-D Lite: stereo depth gives objects metric positions, AprilTags anchor rooms, answers say *"on the kitchen table"*. | `deploy/handheld/` |
| **Pendant thin client** ([docs](docs/ESP32_THIN_CLIENT_DEMO.md), [firmware](firmware/esp32-p4-client/)) | An ESP32-P4 board streams frames to a host that runs YOLO, LOCI and voice; answers play from the board's speaker. Works offline from its microSD card. | `demo_spatial/run_esp32_demo.sh` on the host, `idf.py flash` on the board |

The assistant demos share one backend ([`demo_spatial/app/`](demo_spatial/app/)): camera frames become detections, detections become LOCI observations with a place and a time, and questions are answered from that memory in plain language with relative positions (*"to the left of the scissors"*) and elapsed time (*"3 hours ago"*).

## The pendant: a spatial memory you can wear

The question that started this repository was not about robots. It was *"where did I put my cup?"*, asked by people who cannot see the cup. A phone in the hand is not an answer to that; something worn and hands-free is. So the room assistant was shrunk onto a board you can hang around a neck.

```mermaid
flowchart LR
  subgraph board ["ESP32-P4 board on the neck"]
    CAM["OV5647 camera<br/>1280x960, 2 fps JPEG"] --> LINK
    MIC["microphone<br/>push-to-talk"] --> LINK["HTTPS keep-alive<br/>device token"]
    SD[("microSD<br/>backlog, cached answers,<br/>dataset")] <--> LINK
    SD --> SR["ESP-SR MultiNet7<br/>on-device commands"]
    SR --> SPK["speaker"]
  end
  LINK -->|"LAN or Cloudflare Tunnel"| YOLO
  subgraph host ["Host: laptop, Pi or server"]
    YOLO["YOLOv8n"] --> LOCI[("LOCI spatial memory")]
    STT["faster-whisper"] --> ANSWER["answer in words"]
    LOCI --> ANSWER --> TTS["TTS as 16 kHz PCM"]
  end
  TTS --> SPK
```

**What the prototype does today** (Waveshare ESP32-P4-NANO: ESP32-P4, 32 MB PSRAM, OV5647 camera, ES8311 codec with speaker and microphone, ESP32-C6 for Wi-Fi):

- Streams 1280×960 frames to the host at 2 fps over one keep-alive connection, with the host running detection, the LOCI memory, speech-to-text and text-to-speech. Nothing heavy runs on the board.
- Push the button, ask *"where is my cup?"*, and the answer plays from the board's speaker about 1.3 s after you let go.
- **Loses the network and keeps working.** Frames are stored on the microSD card and uploaded later with their original timestamps, so the memory has no holes. The spoken summary of the memory and one spoken answer per remembered object are cached on the card. An on-device recogniser (Espressif's MultiNet7, no wake word, no cloud) understands *"where is my cup"* for every remembered object and plays the cached answer, host or no host.
- **Reaches its host from anywhere.** The host sits behind a Cloudflare Tunnel; the board talks HTTPS with a device token and switches between the LAN address and the public hostname from its console, no reflash. From outside the LAN only the board's endpoints exist; the rest of the demo stays private.
- Records every Nth frame with its detections as a training set, and a tool turns that into a YOLO dataset to fine-tune a detector on *your* objects.

**Measured on the desk** (all numbers from the logs, details in the [thin-client doc](docs/ESP32_THIN_CLIENT_DEMO.md) and the [board README](firmware/esp32-p4-client/README.md)):

| Path | Result |
|:--|:--|
| Frame round trip on the LAN | 70 to 240 ms per 110 to 140 kB frame |
| Frame round trip through the Cloudflare Tunnel | about 200 to 400 ms, TLS verified against the IDF certificate bundle |
| Host detection | YOLOv8n, 74 ms per frame at inference size 960 on an M-series laptop |
| Typed or spoken question, answer playing on the board | about 1.3 s after the question |
| On-device recognition with the host switched off | *"where is my cup"* recognised with p = 0.81 in 730 ms on 4 s of audio, cached answer played from the card |
| Outage | frames to the card, uploaded on reconnect; six hundred backlog frames drained while live frames kept flowing |

**What it is not yet.** This is a development board with a camera ribbon, not a product: no enclosure, no battery measurement, no clinical or user study. The detector knows the 80 COCO classes, so it finds cups and scissors but not keys or glasses; open-vocabulary detection is the next quality step. The next hardware stage is a phone-tethered pendant, then a standalone one on LTE.

**Other boards.** The same host protocol and most of the firmware also run on ESP32-S3 camera boards (Meshnology W11, Seeed XIAO ESP32S3 Sense) in [`firmware/esp32-s3-client/`](firmware/esp32-s3-client/), which share the host link, microSD memory and offline commands with the P4 through [`firmware/common/`](firmware/common/); [docs/MESHOLOGY_EVALUATION.md](docs/MESHOLOGY_EVALUATION.md) measures the S3 against the P4 as a pendant base. A smaller PlatformIO sketch in [`firmware/esp32-cam-client/`](firmware/esp32-cam-client/) streams frames and plays answers from an AI-Thinker ESP32-CAM, XIAO Sense or Freenove S3 CAM without the offline features.

**If you would wear one, or build one.** Everything needed to reproduce the prototype is here: firmware, host, protocol, pin maps, the pitfalls we hit on the way (several of them in ESP-IDF itself). Tell us in [Discussions](https://github.com/zd87pl/loci-db/discussions) what you would need from a pendant; that conversation decides whether this becomes a kit or a crowdfunded device.

## How it works

LOCI is a memory layer on top of [Qdrant](https://qdrant.tech), with an in-process backend for zero-infra use. Three primitives make space and time first-class:

### 1. Multi-resolution Hilbert bucketing

`(x, y, z, t)` is encoded on a 4D Hilbert curve at several resolutions (p = 4,
8, 12). A spatial bounding box becomes an integer pre-filter on the curve,
combined in the same backend filter with exact coordinate, time and
confidence range conditions so top-k is selected only among eligible points;
an exact payload post-filter is the final geometric check, so there are no
false negatives at box boundaries. With `adaptive=True`, dense regions are
promoted to finer resolutions at query time. On Qdrant collections that have
FLOAT indexes on `x`, `y`, `z` (every collection LOCI creates today), the
indexed coordinate ranges are the filter and the curve pre-filter is left out:
it selects the same points and measured 1.2 to 3 times slower at one million
records. Collections without those indexes keep the curve pre-filter. The
in-process backend still receives it and picks its candidate rows with its own
Morton-ordered index over `x`, `y`, `z`.

```
         Naive Qdrant               LOCI
    ┌──────────────────┐     ┌──────────────────┐
    │ x_min ≤ x ≤ x_max│     │                  │
    │ y_min ≤ y ≤ y_max│ →   │ hilbert_r4 ∈ {…} │
    │ z_min ≤ z ≤ z_max│     │ + exact ranges   │
    └──────────────────┘     └──────────────────┘
```

The diagram shows the curve pre-filter as it is sent to collections without
coordinate indexes. On indexed Qdrant collections the request is the left-hand
side: three indexed ranges, plus an exact search when the box is small.

### 2. Bounded storage that ages like memory

All raw states live in one **`loci_data`** collection and consolidated summaries in one **`loci_summary`** collection, so the collection count stays fixed however long you ingest. Epochs (default 5 s) are **logical**: the unit of consolidation and of Hilbert t-normalisation. Time-windowed queries use an indexed `timestamp_ms` range filter. With a `ConsolidationPolicy`, old episodes fold into per-scene summaries instead of being deleted: recent memory stays sharp, old memory becomes gist, and storage stays bounded.

### 3. Predict-then-retrieve with novelty detection

One atomic call composes your world model with memory search and returns analogs plus a **novelty score**:

```python
result = client.predict_and_retrieve(
    context_vector=current_embedding,
    predictor_fn=my_world_model,
    future_horizon_ms=2000,
    current_position=(0.5, 0.3, 0.8),
)
print(f"Novelty: {result.prediction_novelty:.2f}")
# 0.0 = "I've seen this before"
# 1.0 = "This is new territory"
```

By default this searches stored history for analogs of the predicted future. Pass `search_time_window_ms=(start, end)` to restrict retrieval to an absolute time range.

### Architecture

```
┌───────────────────────────────────────────────┐
│              Application Layer                │
│  LociClient / AsyncLociClient / LocalLociClient│
│  insert · query · predict_and_retrieve        │
│  REST server · MCP server · CLI               │
│  demos: warehouse · room assistant · pendant  │
├───────────────────────────────────────────────┤
│              Retrieval Layer                  │
│  predict.py — predict-then-retrieve + novelty │
│  funnel.py  — multi-scale coarse→fine search  │
├───────────────────────────────────────────────┤
│           Indexing & Routing Layer            │
│  spatial/  — multi-res Hilbert + overlap      │
│  temporal/ — logical epochs: consolidation,   │
│              retention, decay scoring         │
├───────────────────────────────────────────────┤
│              Adapters Layer                   │
│  V-JEPA 2 · DreamerV3 · Generic numpy/torch  │
├───────────────────────────────────────────────┤
│              Storage Layer                    │
│  Qdrant — two bounded collections per tenant: │
│    loci_data (raw) + loci_summary (aged)      │
│  MemoryStore (in-process, no infra needed)    │
└───────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design.

## Performance

We publish what we measure, including where LOCI loses. A spatial box query over **1,000,000 records** returns in under 20 ms at p95 on one machine, on both backends, with results checked against brute force on every timed query.

All numbers below: Apple M5 Max (18 cores, 128 GB), Python 3.12, 200 timed queries after 20 warm-up, `limit=10`, decay off so results can be compared with brute force. "dim" is the vector size. Two datasets: **uniform** (random points in a 100 x 100 x 5 m site over 30 days) and **patrol** (four robots re-observing the same objects lap after lap). Qdrant is server 1.18.3 in Docker on the same machine (8 GB VM). Source: `benchmarks/results/spatial_scale_final.json`; the full report with before/after, memory and everything that did not work is [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

**In-process (`LocalLociClient`), dim 128, p50 / p95 in ms.** Every query returned exactly the brute-force top-k.

| Query | uniform 100k | patrol 100k | uniform 1M | patrol 1M |
|:--|--:|--:|--:|--:|
| Small box (2 m cube) | 0.21 / 0.27 | 0.28 / 0.33 | 0.38 / 0.45 | 0.46 / 0.60 |
| Medium box (1% of the site) | 0.60 / 0.71 | 0.53 / 0.61 | 1.85 / 2.03 | 1.65 / 1.94 |
| Wide box (10% of the site) | 1.59 / 1.80 | 1.46 / 1.65 | 7.01 / 7.45 | 6.87 / 7.34 |
| Small box + 1 h window | 0.16 / 0.20 | 0.16 / 0.20 | 0.17 / 0.22 | 0.18 / 0.24 |
| Label only (`scene_id` filter, no box) | 0.49 / 0.58 | 0.18 / 0.64 | 3.99 / 4.37 | 2.10 / 5.14 |
| "What changed" pair (two queries, limit 500 each) | 0.59 / 0.70 | 0.60 / 0.78 | 1.32 / 1.54 | 1.44 / 1.88 |

**Qdrant (`LociClient`), 1M records, p50 / p95 in ms (recall@10 against brute force).** Warm pass; see the notes below.

| Query | uniform dim 128 | patrol dim 128 | uniform dim 512 | patrol dim 512 |
|:--|--:|--:|--:|--:|
| Small box | 2.80 / 4.18 (1.000) | 3.62 / 4.46 (1.000) | 5.73 / 6.56 (1.000) | 4.91 / 6.72 (1.000) |
| Medium box | 4.38 / 5.88 (1.000) | 5.09 / 6.08 (1.000) | 8.36 / 9.78 (1.000) | 6.92 / 8.18 (1.000) |
| Wide box | 8.55 / 9.62 (1.000) | 11.01 / 11.90 (1.000) | 18.27 / 19.65 (1.000) | 17.15 / 18.41 (1.000) |
| Small box + 1 h window | 1.34 / 1.67 (1.000) | 1.44 / 1.57 (1.000) | 1.60 / 1.86 (1.000) | 1.60 / 1.80 (1.000) |
| Label only | 4.48 / 5.47 (1.000) | 3.45 / 4.99 (0.995) | 6.31 / 7.51 (0.498) | 5.31 / 6.80 (0.982) |
| "What changed" pair | 9.34 / 11.26 (1.000) | 8.65 / 11.61 (1.000) | 13.34 / 15.15 (1.000) | 13.97 / 19.70 (1.000) |

At 100k records and dim 128 on Qdrant, p95 is 1.50 to 6.73 ms across the same six queries and both datasets, with recall 1.000.

Insert rate: in-process `insert_batch` loads 1M records at 94,478 records/s (uniform) and 68,942 records/s (patrol), dim 128. Against Qdrant, `insert_batch` in chunks of 1,000 runs at about 11,000 records/s (10k and 100k records, dim 128, uniform data); data where most records link to a stored predecessor is slower.

Memory, in-process: about 3.5 KB per record at 1M and dim 128 (3.64 GB in total), about 8.5 KB per record at dim 512 (8.63 GB).

What these numbers do not say:

- **The Qdrant numbers are a warm pass.** The four 1M collections do not fit together in the 8 GB Docker VM's page cache. On the first pass after switching collection, the "what changed" pair at dim 512 took 20.58 ms p95 (uniform) and 25.35 ms (patrol).
- **Label-only search on Qdrant is approximate (HNSW).** Recall is 0.498 on uniform dim 512, the same as before this work. Box queries are searched exactly when the collection has `x` / `y` / `z` indexes and the box is estimated to hold at most 250,000 points and 64 million vector components (125,000 points at dim 512); larger boxes stay approximate.
- **One machine, synthetic data, one query stream.** No concurrent load, no Raspberry Pi numbers yet, no cloud path. In-process latency was measured at dim 128 only.

### Where LOCI is still slower than plain Qdrant

A LOCI query on Qdrant is slower than a hand-written `query_points` call with the same float-range filter, in every scenario we measured: by 0.25 to 2.3 ms at p50 (1M records, dim 128 and 512, same machine).

| Query, 1M records | LOCI p50 | Plain Qdrant, exact search, p50 | Gap |
|:--|--:|--:|--:|
| Small box, dim 128 | 2.51 to 2.64 ms | 1.60 to 1.68 ms | +0.9 to 1.0 ms |
| Medium box, dim 128 | 4.31 to 4.42 ms | 2.97 to 3.37 ms | +1.0 to 1.3 ms |
| Wide box, dim 128 | 8.29 to 10.62 ms | 7.53 to 9.52 ms | +0.8 to 1.1 ms |
| Small box + 1 h window, dim 128 | 1.73 to 1.75 ms | 1.18 ms | +0.6 ms |
| "What changed" pair, dim 128 | 7.57 to 8.00 ms | 6.06 to 6.38 ms | +1.5 to 1.6 ms |
| Small box, dim 512 | 3.53 to 3.64 ms | 2.19 to 2.24 ms | +1.3 to 1.4 ms |
| Medium box, dim 512 | 6.17 to 6.42 ms | 4.46 to 4.65 ms | +1.7 to 1.8 ms |
| Wide box, dim 512 | 16.35 to 17.26 ms | 14.88 to 15.77 ms | +1.5 ms |
| Small box + 1 h window, dim 512 | 1.88 ms | 1.35 to 1.41 ms | +0.5 ms |
| "What changed" pair, dim 512 | 13.39 to 13.54 ms | 11.92 to 12.15 ms | +1.4 to 1.5 ms |
| Label only, dim 128 and 512 | 3.71 to 11.49 ms | 3.22 to 9.17 ms (default search) | +0.25 to 2.3 ms |

Ranges cover the uniform and patrol datasets. These come from a separate back-to-back comparison, so the LOCI column differs a little from the table above. Where the gap comes from:

- **A probe for the summary collection on every query**: 0.46 to 0.79 ms at p50 while no summary collection exists.
- **A 3x over-fetch**: LOCI asks for 30 points with vectors to return 10, which costs 0.4 to 1.1 ms.
- **Client-side work**: 0.1 to 0.2 ms of Python for the exact post-filter and the conversion to `WorldState`.
- **Exact search on wide boxes**: against plain Qdrant with default (approximate) search, the wide box is up to 8 ms slower at dim 512. In exchange recall@10 is 1.000 where the default search gave 0.45 to 0.93.

What LOCI adds for that cost is in [Why LOCI](#why-loci); raw speed over a plain filtered search is not on the list.

```bash
python benchmarks/bench_spatial_scale.py --backend local --dataset uniform --sizes 1000000 --label mine   # in-process
docker compose -f benchmarks/docker-compose.yml up -d                                        # Qdrant 1.18.3 on localhost:6333
python benchmarks/bench_spatial_scale.py --backend qdrant --dataset patrol --sizes 1000000 --phase load --label mine
python benchmarks/bench_spatial_scale.py --backend qdrant --dataset patrol --sizes 1000000 --phase query --label mine
python benchmarks/world_model_harness.py --quick  # world-model proof harness
python benchmarks/vs_naive_qdrant.py              # older LOCI vs naive Qdrant comparison (in-memory)
```

Results are written to `benchmarks/results/` (`spatial_scale_<label>.json`). Keep the `--label`: the default label is `baseline`, which would merge your run into the checked-in `spatial_scale_baseline.json`. Add `--dim 512` for the larger vector size, and run the Qdrant query phase twice if you want warm numbers. See [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) for the method and [RFC-0001](docs/RFC-0001-memory-for-world-models.md) for where we think the real moat is.

<details>
<summary><b>How does LOCI compare to SpatCode and TANNS?</b></summary>

**SpatCode** (WWW 2026, arXiv 2601.09530) encodes coordinates into the embedding space for soft/fuzzy retrieval via RoPE-style positional encoding. LOCI uses Hilbert bucketing for **exact geometric range queries** with deterministic behavior. Use SpatCode when semantic proximity matters (e.g. "find images taken near this location"). Use LOCI when physical boundaries matter (e.g. "find all observations within this 3D bounding box in the last 5 seconds").

**TANNS** (ICDE 2025) builds a single graph managing all timestamps internally with a Timestamp Graph structure. LOCI uses payload-indexed time filtering over a bounded raw + summary collection pair, with episodic-to-semantic consolidation as data ages. Use TANNS for single-session temporal ANN where all data fits in one graph. Use LOCI when you need cross-session persistence, multi-agent memory sharing, bounded-storage memory aging, or predict-then-retrieve.

More in [docs/NOVELTY.md](docs/NOVELTY.md).
</details>

## What you can build

- **Assistive wearables**: *"where did I leave my keys?"*, answered from memory, hands-free (see [the pendant](#the-pendant-a-spatial-memory-you-can-wear)).
- **Robot fleets and warehouses**: shared memory of where things are, plus *"what changed since the last patrol?"*
- **Drones and inspection**: geo-temporal recall of defects and anomalies across flights.
- **Autonomous vehicles and mobile robots**: retrieve scenes by place and time for replay, debugging, and edge-case mining.
- **World models** (V-JEPA 2, DreamerV3, ...): predict-then-retrieve memory for imagination rollouts, with a novelty signal for safety monitors and exploration.
- **LLM agents with a body**: give Claude or any MCP client a spatial memory.

## MCP server: spatial memory for agents

LOCI ships a [Model Context Protocol](https://modelcontextprotocol.io) server, so Claude Desktop, Claude Code, or any MCP client gets five tools: `remember`, `recall`, `novelty`, `trajectory`, and `memory_stats`.

```bash
pip install "loci-stdb[mcp]"
claude mcp add loci-memory --env LOCI_MCP_MODE=local -- loci-mcp
```

Backends: `local` (in-memory), `qdrant` (persistent), or `cloud`. See [docs/MCP_SERVER.md](docs/MCP_SERVER.md) for Claude Desktop config, the env table, the tool reference, and agent recipes.

## Production setup

<details>
<summary><b>Docker (REST API + Qdrant)</b></summary>

```bash
docker compose up
```

This starts the LOCI REST API on `http://localhost:8000` (interactive docs at `/docs`) and Qdrant on `http://localhost:6333`, with Qdrant data persisted in a named volume.

```bash
# Health check
curl http://localhost:8000/health

# Insert a world state. The vector length must match the server's
# LOCI_VECTOR_SIZE (512 in docker-compose.yml). Wrong-length vectors are
# rejected with HTTP 422, so the payload is generated rather than hand-typed:
python3 -c 'import json; print(json.dumps({
    "x": 0.5, "y": 0.3, "z": 0.8,
    "timestamp_ms": 1700000000000,
    "vector": [0.1] * 512,
    "scene_id": "s1"}))' \
  | curl -X POST http://localhost:8000/insert \
      -H 'Content-Type: application/json' -d @-

# Query by vector similarity. Spatial bounds and the time window are optional;
# omit them to search everything:
python3 -c 'import json; print(json.dumps({
    "vector": [0.1] * 512,
    "x_min": 0.0, "x_max": 1.0, "y_min": 0.0, "y_max": 1.0,
    "z_min": 0.0, "z_max": 1.0,
    "limit": 10}))' \
  | curl -X POST http://localhost:8000/query \
      -H 'Content-Type: application/json' -d @-
```
</details>

<details>
<summary><b>Python client on Qdrant</b></summary>

```bash
pip install loci-stdb
docker run -p 6333:6333 qdrant/qdrant
```

```python
from loci import LociClient, WorldState

client = LociClient(
    "http://localhost:6333",
    vector_size=512,
    epoch_size_ms=5000,
    distance="cosine",
)

# Insert world states
state = WorldState(
    x=0.5, y=0.3, z=0.8,
    timestamp_ms=1700000000000,
    vector=[0.1] * 512,
    scene_id="warehouse_sim",
    scale_level="patch",
)
state_id = client.insert(state)

# Batch insert (one bulk Qdrant upsert)
ids = client.insert_batch(states)

# Spatiotemporal query with overlap factor
results = client.query(
    vector=query_embedding,
    spatial_bounds={"x_min": 0.2, "x_max": 0.8,
                    "y_min": 0.0, "y_max": 1.0,
                    "z_min": 0.0, "z_max": 1.0},
    time_window_ms=(start_ms, end_ms),
    limit=10,
    overlap_factor=1.2,  # 20% expanded search for boundary recall
)

# Predict-then-retrieve with novelty scoring
result = client.predict_and_retrieve(
    context_vector=current_embedding,
    predictor_fn=my_world_model,
    future_horizon_ms=2000,
    current_position=(0.5, 0.3, 0.8),
)

# Trajectory reconstruction via scroll API
trajectory = client.get_trajectory(state_id, steps_back=20, steps_forward=20)

# Episodic context window
context = client.get_causal_context(state_id, window_ms=5000)
```

Upgrading a deployment created before the bounded two-collection layout? Run `loci migrate-layout --qdrant-url http://localhost:6333` once (see [CHANGELOG.md](CHANGELOG.md); this was a breaking storage-layout change).
</details>

<details>
<summary><b>LOCI Cloud (managed, on Cloudflare)</b></summary>

The same client talks to a LOCI Cloud project when given its URL and key. To get them, run `cloud/workers/scripts/bootstrap.py --sdk`, or ask the operator.

```python
from loci import ConsolidationPolicy, LociClient

client = LociClient(base_url="https://<worker>/p/<ref>", api_key="loci_sk_...", vector_size=512,
                    consolidation_policy=ConsolidationPolicy(raw_window_epochs=720))  # ages on the server
ids = client.insert_batch(states)
hits = client.query(vector=v, spatial_bounds=region, time_window_ms=(t0, t1), limit=10)
path = client.get_trajectory(ids[0], steps_back=5, steps_forward=5)
result = client.predict_and_retrieve(context_vector=v, predictor_fn=model, current_position=(x, y, z))
coarse_to_fine = client.funnel_query(vector=v, limit=10)
```

See [cloud/workers/README.md](cloud/workers/README.md) for the quickstart, the API, limits and which methods cloud mode supports.
</details>

<details>
<summary><b>Async API and world-model adapters</b></summary>

```python
from loci import AsyncLociClient

async with AsyncLociClient(
    "http://localhost:6333",
    vector_size=512,
    distance="cosine",
) as client:
    await client.insert(state)
    results = await client.query(vector=query_embedding, limit=10)
```

```python
from loci.adapters.vjepa2 import VJEPA2Adapter
from loci.adapters.dreamer import DreamerV3Adapter
from loci.adapters.generic import GenericAdapter

# V-JEPA 2
adapter = VJEPA2Adapter()
states = adapter.batch_clip_to_states(clip_output, ts, scene_id)

# DreamerV3
adapter = DreamerV3Adapter()
ws = adapter.rssm_to_world_state(h_t, z_t, position, ts, scene_id)

# Generic numpy/torch
adapter = GenericAdapter(expected_dim=512)
ws = adapter.from_numpy(embedding, position, ts, scene_id)
```

These helpers convert model outputs you already have into `WorldState`
objects; they do not load or run a model. The V-JEPA 2 helper maps tubelet
grid indices to normalised coordinates, not calibrated 3D positions, so your
application defines and validates that mapping.

See [docs/WORLD_MODEL_INTEGRATION.md](docs/WORLD_MODEL_INTEGRATION.md) for
integration guides.
</details>

## FAQ

**Isn't this just a vector database with a few payload filters?**
You can build the first 20 % with payload filters, and we did. The rest is what the filters don't give you: a 4D Hilbert address on every record with geometric range queries that are checked exactly, a novelty score calibrated against what the memory has already seen, consolidation that turns old episodes into summaries instead of deleting them, and trajectory and causal links between observations. The [comparison table](#why-loci) is the honest version of this answer.

**Does my camera stream go to the cloud?**
Not unless you publish the host. The demos run on your laptop or Pi; frames stay on the LAN. The pendant's optional online mode publishes only the board's endpoints through a Cloudflare Tunnel, behind a device token, and the board falls back to its card and on-device recogniser when that link is gone.

**Do I need a GPU?**
No. The in-process library is pure Python with optional Rust primitives, the demos run YOLOv8n and faster-whisper on a laptop CPU, and the board does nothing heavy at all.

**Is it a product or a library?**
A library first (Apache 2.0, on PyPI), with reference demos and one piece of reference hardware. Whether the pendant becomes a kit or a device is being decided in the open; see [Discussions](https://github.com/zd87pl/loci-db/discussions).

**What does it cost to build the pendant prototype?**
One Waveshare ESP32-P4-NANO (the maker lists the bare board from about US$19 and the kits with the OV5647 camera up to about US$87), a microSD card and a small 8 Ω speaker. The host is any laptop, a Raspberry Pi 5, or a small server.

**How mature is it?**
Alpha. 1,300+ tests, CI on Python 3.11 and 3.12, a changelog that records breaking changes (there was one in 0.4, with a migration command). Read [docs/IMPLEMENTATION_READINESS.md](docs/IMPLEMENTATION_READINESS.md) before you bet a deployment on it.

## Roadmap and contributing

LOCI is young, and the most useful contributions right now are **integrations with the tools physical-AI builders already use** and **eyes on the pendant**:

- an **open-vocabulary detector** path (YOLO-World, OWLv2) so *"where are my keys"* works for objects COCO never heard of
- a **ROS 2** node that turns odometry + camera embeddings into LOCI memories
- a **LeRobot** dataset loader and policy-memory example
- **NVIDIA Isaac Sim** and **Habitat** examples with real embeddings
- a **world-model memory benchmark** ([RFC-0001](docs/RFC-0001-memory-for-world-models.md) R3)
- for the pendant: event-driven capture for cellular links, a wake word, battery measurements, an enclosure

Pick one up, open an issue to discuss it, or see [CONTRIBUTING.md](CONTRIBUTING.md) and [ROADMAP.md](ROADMAP.md).

```bash
git clone https://github.com/zd87pl/loci-db.git
cd loci-db
pip install -e ".[dev]"
pytest tests/ -v

# Linting & formatting (must pass in CI)
ruff check loci/ tests/
ruff format --check loci/ tests/
mypy loci/
```

## Why "LOCI"?

The [method of loci](https://en.wikipedia.org/wiki/Method_of_loci) is the 2,500-year-old memory-palace technique: you remember things by placing them somewhere in space and walking back to them later. LOCI does the same for machines. Every memory has a place and a time, and that address is how you find it again.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): system design
- [docs/ESP32_THIN_CLIENT_DEMO.md](docs/ESP32_THIN_CLIENT_DEMO.md): the pendant thin client, protocol and measurements
- [firmware/esp32-p4-client/README.md](firmware/esp32-p4-client/README.md): board facts, flashing, online mode, troubleshooting
- [firmware/esp32-s3-client/README.md](firmware/esp32-s3-client/README.md) and [docs/MESHOLOGY_EVALUATION.md](docs/MESHOLOGY_EVALUATION.md): the ESP32-S3 client and how it compares with the P4
- [docs/HANDHELD_DEMO_DESIGN.md](docs/HANDHELD_DEMO_DESIGN.md): the Pi 5 + OAK-D Lite handheld
- [docs/MCP_SERVER.md](docs/MCP_SERVER.md): MCP server reference
- [docs/WORLD_MODEL_INTEGRATION.md](docs/WORLD_MODEL_INTEGRATION.md): world-model integration guides
- [docs/NOVELTY.md](docs/NOVELTY.md): novelty claims vs prior art
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md): benchmark replication guide
- [docs/IMPLEMENTATION_READINESS.md](docs/IMPLEMENTATION_READINESS.md): pilot scope, evidence and delivery gates
- [docs/RFC-0001-memory-for-world-models.md](docs/RFC-0001-memory-for-world-models.md): strategic direction

## Citation

If LOCI helps your research, please cite it (GitHub's **"Cite this repository"** button uses [CITATION.cff](CITATION.cff)):

```bibtex
@software{loci2026,
  title  = {LOCI: Spatial Memory for Physical AI},
  author = {Dyras, Zygmunt},
  year   = {2026},
  url    = {https://github.com/zd87pl/loci-db}
}
```

## License

Apache 2.0. Created by [Zygmunt Dyras](https://github.com/zd87pl).

If you're building for the physical world, or for someone who can't see it, **⭐ star the repo** to follow along. It genuinely helps other robotics, assistive-tech and world-model builders find LOCI.
