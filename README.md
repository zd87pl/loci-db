# LOCI (loci-stdb) — 4D spatial memory for robots & physical AI

LOCI (loci-stdb) gives robots and physical AI a 4D `(x, y, z, t)` memory of *what* they saw, *where* and *when*, so "where is the mug?" becomes a recall instead of a re-scan of every room. Open source (Apache-2.0) with a Rust core and Python library; repo `loci-db`, PyPI `loci-stdb` (the `loci` package on PyPI is unrelated).

<p align="center">
  <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/images/unitree_g1_loci_demo.gif" alt="Unitree G1 humanoid split-screen, 'Where is the mug?': on the left the VLM-Only humanoid keeps re-scanning rooms while its VLM call counter climbs; on the right LOCI + VLM recalls the mug from glowing cyan memory nodes, walks straight to the desk, and finishes with 2 VLM calls vs. 33" width="100%">
  <br>
  <sub><b>Unitree G1 humanoid, "Where is the mug?"</b> (<a href="examples/humanoid_mug_demo/">examples/humanoid_mug_demo/</a>). Left: VLM-Only keeps re-scanning rooms. Right: LOCI + VLM recalls where the mug was and walks straight to the desk. <b>2 vs. 33</b> VLM calls (93.94% fewer) on this run; 12/12 recall across all 12 trials. <a href="#how-to-read-these-numbers">How to read these numbers</a>.</sub>
</p>

<p align="center">
  <a href="https://github.com/zd87pl/loci-db/actions/workflows/ci.yml"><img src="https://github.com/zd87pl/loci-db/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/loci-stdb/"><img src="https://img.shields.io/pypi/v/loci-stdb.svg?label=pypi%3A%20loci-stdb" alt="PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License: Apache 2.0"></a>
  <a href="docs/MCP_SERVER.md"><img src="https://img.shields.io/badge/MCP-server-8A2BE2" alt="MCP server"></a>
  <a href="firmware/esp32-p4-client/"><img src="https://img.shields.io/badge/hardware-ESP32--P4%20pendant-orange" alt="ESP32-P4 pendant prototype"></a>
  <a href="firmware/locus-fw/"><img src="https://img.shields.io/badge/LOCUS-ESP32--P4%20%2F%20S3-blueviolet" alt="LOCUS co-processor firmware"></a>
  <a href="https://github.com/zd87pl/loci-db/stargazers"><img src="https://img.shields.io/github/stars/zd87pl/loci-db?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#60-second-quickstart">60-second quickstart</a> ·
  <a href="#fleet-world-model">Fleet world model</a> ·
  <a href="#whats-new-in-060">What's new in 0.6.0</a> ·
  <a href="#why-loci-loci-stdb">Why LOCI</a> ·
  <a href="#why-not-qdrant-pgvector-or-sqlite-vec">Comparison</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="docs/LOCUS.md">LOCUS</a> ·
  <a href="#demos-you-can-run-today">Demos</a> ·
  <a href="docs/PENDANT.md">The pendant</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#faq">FAQ</a> ·
  <a href="ROADMAP.md">Roadmap</a>
</p>

**Links:** [Project page](https://loci-db.pages.dev) · Essays by Zygmunt Dyras: [Memory in Layers: How LOCUS and LOCI Give a Robot Reflexes, Recall and a Long Memory](https://zygmuntdyras.com/memory-in-layers-locus-loci/) · [Renaissance v2: Building Is Almost Free. Distribution and Judgment Are Not.](https://zygmuntdyras.com/renaissance-v2-building-distribution-judgment/)

## Fleet world model

Fine-tuning every weight of a VLM when a warehouse changes means shipping gigabytes, and it breaks 64 KB content-defined chunk deduplication (Hugging Face Xet included). I keep one frozen base, [`Qwen/Qwen2.5-VL-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), cached on each robot. Memory is split in two: a hippocampus that writes only what changed, and a neocortex that, while the robot is idle ("sleep"), fine-tunes a small per-site LoRA on that delta.

One RTX 4090 run. Scene: a 3D MuJoCo warehouse, **Wherebase Facility-07**, 150 frames, `loci-stdb` 0.6.0, `facebook/dinov2-small`. `scout-01` sees three physical changes: the `Wherebase-Unit-7` crate arrives in Bay 2, the `HAZ-B-02` barricade blocks Aisle B, and a blue pallet moves from Bay 1 to Bay 3.

| Stage | What it does | Measured |
|:--|:--|:--|
| **1. Hippocampus** | `loci.diff()` keeps an append-only shard. Unchanged frames never enter the update. | **146/150** frames skipped (**97.33%**). **3/3** changes recalled (F1 **0.8571**). Shard is **3.67 KB**, 4 events. |
| **2. Neocortex (sleep)** | 4-bit NF4 QLoRA (`r=16`, `α=32`) trained only on that shard. 37.15M trainable params, 0.98% of 3.79B. | **93.8 s**, 3 epochs, 21 steps. Held-out 3D camera VQA: **6/14 (42.8%)** frozen base → **10/14 (71.4%)** with the site LoRA + LOCI 4D RAG (**+28.6 pp**). |
| **3. Fleet sync** | `picker-02` and `inspector-03` pull the unmerged LoRA plus the shard from a [Hugging Face Bucket](https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo). The cached base is not in the transfer. | **148.72 MB + 3.67 KB** against a **6.20 GB** full-weight sync. **97.60%** less to transfer (**41.69×**). |
| **4. Live recall** | Those two robots answer without patrolling the aisles `scout-01` walked. | *"Where is Wherebase-Unit-7?"*, *"What changed in Aisle B?"*, *"Where was the blue logistics pallet moved?"* — exact `(x, y, z, t)`. |

F1 is 0.8571 because the pallet move is two events in the shard (left Bay 1, arrived Bay 3): 4 events for 3 physical changes, and recall is 3/3. The 41.69× figure is the incremental sync, from the run manifest (`lora_bytes` 148,719,191 + `delta_shard_bytes` 3,668, against a 6,200,000,000-byte base). A robot that does not already have the base still downloads that base once.

This run fine-tunes a real VLM. The simulator demos further down still use stand-in oracles ([how to read those numbers](#how-to-read-these-numbers)).

Clip and project page: [loci-db.pages.dev](https://loci-db.pages.dev). Coordinates, manifest arithmetic, and what is actually in the bucket: [`docs/fleet-world-model-demo.md`](docs/fleet-world-model-demo.md).

## 60-Second Quickstart

Install, then store a pose, score novelty, and recall — in process, on CPU:

```bash
pip install loci-stdb
# or, from a clone: pip install -e .
python examples/quickstart_60s.py
```

```python
import numpy as np
from loci import Loci

mug = np.eye(16)[0]
memory = Loci(vector_size=16)                            # no Docker, no server
memory.observe((0.22, 0.30, 0.45), embedding=mug, metadata={"label": "mug"})
hit = memory.novelty((0.74, 0.62, 0.45), embedding=mug)   # 0 familiar, 1 new
print(hit.score, f"{hit.latency_ms:.3f} ms", hit.is_novel)
print(memory.recall((0.22, 0.30, 0.45), radius=0.08)[0].metadata)
```

`xyz` is normalised `[0, 1]` by default. Pass `world_bounds=` (metres) for robot frames. Defaults (`radius=0.08`, Hilbert order 8) come from the 3D room evals so neighbouring stations stay in separate cells.

Robotics drop-ins (each runs with `--dry-run` if the stack is not installed):

- ROS 2 Humble / Jazzy: [`examples/ros2_novelty_node.py`](examples/ros2_novelty_node.py)
- ROS 2 memory node (odometry + camera → recall / novelty): [`examples/ros2_node/`](examples/ros2_node/)
- NVIDIA Isaac Lab: [`examples/isaac_lab_memory_hook.py`](examples/isaac_lab_memory_hook.py)
- NVIDIA Isaac Sim noisy workshop (DINOv2 + LOCI): [`examples/isaac_sim_noisy_workshop/`](examples/isaac_sim_noisy_workshop/)
- LeRobot / PyTorch: [`examples/lerobot_memory_hook.py`](examples/lerobot_memory_hook.py)
- LeRobot dataset loader + policy memory: [`examples/lerobot_memory/`](examples/lerobot_memory/)

## `loci[vision]` — raw RGB frames in, text recall out

The base install stores embeddings you already have. Optional vision extras
encode camera frames for you:

```bash
pip install "loci-stdb[vision]"       # DINOv2 + SigLIP / OpenCLIP (GPU or CPU)
pip install "loci-stdb[vision-onnx]"  # ONNX Runtime only: Jetson, RPi 5, CPU
```

```python
from loci import Loci
from loci.encoders import SigLIPEncoder

memory = Loci(encoder=SigLIPEncoder())          # open-vocabulary image + text
memory.observe_image((0.22, 0.30, 0.45), "mug.jpg", metadata={"label": "mug"})
hit = memory.recall_text("mug")[0]              # where / when it was last seen
print(hit.x, hit.y, hit.z, hit.timestamp_ms)
```

Use `DINOv2Encoder` when you want lighting- and viewpoint-robust novelty for
`NoveltyVLMGate`. Use `OnnxEncoder("encoder.onnx")` on edge boxes that should
not ship PyTorch. `observe_image` accepts a `PIL.Image`, HWC `numpy` array,
file path, or `torch.Tensor`. Existing `observe(embedding=...)` calls are
unchanged.

Rerun Viewer (optional extra; LeRobot / Unitree / MuJoCo / cuVSLAM recordings):

```bash
pip install "loci-stdb[rerun]"
loci replay recording.rrd --json
```

```python
from loci.integrations.rerun import RerunBridge

bridge = RerunBridge(spawn=True)          # or connect_grpc=True / save_path="run.rrd"
bridge.attach_client(memory.client)       # existing LocalLociClient.insert loops
```

Foxglove / MCAP recordings (optional extra; pose + camera topics):

```bash
pip install "loci-stdb[mcap]"
loci import-mcap recording.mcap --json
```

```python
from loci.integrations.mcap import import_mcap

client, summary, states = import_mcap("recording.mcap")
print(summary.frames_ingested, states[0].metadata["xyz_m"])
hit = client.query(vector=states[0].vector, limit=1)[0]
```

`import_mcap` aligns each image / embedding frame to the nearest pose by
timestamp, maps metres into `[0, 1]` (auto-fit or `world_bounds=`), keeps the
raw pose in `metadata["xyz_m"]`, and batch-inserts into `LocalLociClient`.
Default embeddings are a deterministic offline descriptor; pass a
`loci[vision]` encoder as `embedder=` to encode camera frames.

## What's new in 0.6.0

| Capability | What you get | Try it | Docs |
|:--|:--|:--|:--|
| **`loci[vision]`** | Optional DINOv2, SigLIP / OpenCLIP, and ONNX Runtime encoders. `observe_image` / `recall_text` take raw RGB frames. | `pip install "loci-stdb[vision]"` | [vision extras](#locivision--raw-rgb-frames-in-text-recall-out) |
| **`loci[rerun]`** | Rerun Viewer bridge plus offline `.rrd` replay into 4D memory. | `pip install "loci-stdb[rerun]"` then `loci replay recording.rrd` | [Rerun Viewer](#locivision--raw-rgb-frames-in-text-recall-out) |
| **`loci[mcap]`** | Foxglove / MCAP importer: pose + camera topics, nearest-timestamp alignment, batch insert. | `pip install "loci-stdb[mcap]"` then `loci import-mcap recording.mcap` | [MCAP importer](#locivision--raw-rgb-frames-in-text-recall-out) |
| **LeRobot loader** | Dataset loader and policy-memory example: episodes become `WorldState`s, held-out frames are scored with `query_scored` and `predict_and_retrieve`. | `python examples/lerobot_memory/policy_memory.py` | [`examples/lerobot_memory/`](examples/lerobot_memory/) |
| **ROS 2 node** | Odometry / tf2 pose + `sensor_msgs/Image` → 4D memories, with recall and novelty queries. Dry-run works without ROS 2. | [`examples/ros2_node/`](examples/ros2_node/) | [`examples/ros2_node/README.md`](examples/ros2_node/README.md) |
| **`loci-core` 0.3.0 wheels** | Optional Rust speed-up with prebuilt wheels on PyPI (manylinux x86_64 / aarch64, macOS arm64, CPython 3.10–3.12). | `pip install loci-core` | [`loci-core/README.md`](loci-core/README.md) |

## Install

No server, no Docker, no GPU:

```bash
pip install loci-stdb
loci demo
pip install loci-core            # optional Rust speed-up (prebuilt wheels on PyPI, 0.3.0)
pip install "loci-stdb[vision]"  # optional DINOv2 / SigLIP / OpenCLIP encoders
pip install "loci-stdb[rerun]"   # optional Rerun Viewer bridge + loci replay
pip install "loci-stdb[mcap]"    # optional Foxglove / MCAP importer + loci import-mcap
```

Optional Rust speed-up: `pip install loci-core` (prebuilt wheels on PyPI, 0.3.0).

To develop against the latest `main` instead, install from GitHub: `pip install git+https://github.com/zd87pl/loci-db`.

```text
LOCI 60-second local demo (in-memory, zero external services)

Scene: room (16-d deterministic embeddings, cosine distance)
  Baseline pass  (t=0s):   6 observations indexed
  Follow-up pass (t=+10s): 7 observations indexed

4D spatial query — desk zone x:[0.0, 0.5] y:[0.0, 0.5] z:[0.0, 1.0]
  t=0s   (0.06 ms): desk_chair, laptop, mug
  t=+10s (0.04 ms): desk_chair, laptop, red_toolbox

Predict-then-retrieve novelty (vs t=0s baseline, radius=0.25)
  desk_chair   @(0.18, 0.20, 0.40)  novelty=0.00  familiar
  red_toolbox  @(0.30, 0.35, 0.45)  novelty=1.00  NEW
  mug          @(0.74, 0.62, 0.45)  novelty=1.00  MOVED (was @(0.22, 0.30, 0.45))

Temporal diff (t=0s -> t=+10s)
  UNCHANGED (5): backpack, box, desk_chair, laptop, plant
  MOVED     (1): mug (0.22, 0.30, 0.45) -> (0.74, 0.62, 0.45)
  ADDED     (1): red_toolbox (0.30, 0.35, 0.45)

Done in 1.07 ms.

Next steps:
  1. Embed in Python: from loci import LocalLociClient, WorldState
  2. Connect agents:  loci-mcp
  3. Scale out:       swap LocalLociClient for LociClient (Qdrant)
```

Timings vary slightly by machine; pass `loci demo --json` for structured JSON output. The Python API is shown in [Use it from Python](#use-it-from-python).

## In one minute

Physical AI fails when it forgets. A robot that cannot recall where it last saw the pallet, a drone that cannot tell what changed since yesterday, a person who cannot see where the keys went: each needs a memory of **what** was perceived, **where**, and **when**. Vector databases store the *what*. LOCI stores all three, indexes them together, and answers the questions embodied systems actually ask.

LOCI is four things that fit together:

1. **A library.** `pip install loci-stdb` gives any embedding an address in space and time, with one query that combines *similarity*, *where* and *when*, plus a calibrated **"is this new?"** score. In-process by default; [Qdrant](https://qdrant.tech) when you need persistence and scale.
2. **A working assistant.** Point a camera around a room and ask out loud *"where did I leave my cup?"* The answer comes from the memory, not from guessing: *"Your cup was last seen in the center, in the middle area. That was 3 hours ago. It's to the left of the scissors."*
3. **A wearable thin client.** An ESP32-P4 board with a camera and a speaker runs that assistant as a pendant prototype, keeps working from a microSD card when the network is gone, and reaches its host through a Cloudflare Tunnel.
4. **LOCUS, an on-robot co-processor.** The same spatial-temporal idea, compiled onto an ESP32-P4 or ESP32-S3 that sits next to a Pi or Jetson: box queries, novelty, durable stop zones, and a reflex path that can hold an e-stop even if the host Linux hangs. Firmware, host tools and measured board numbers live in [`firmware/locus-fw/`](firmware/locus-fw/).

No cloud account is required to try the library, the demos, or the pendant. Camera frames never leave your LAN unless you choose to publish the host.

<a id="why-loci"></a>

## Why LOCI (loci-stdb)?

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

### Why not Qdrant, pgvector, or sqlite-vec?

They solve a different problem, and LOCI can sit on top of one of them. Qdrant, pgvector and sqlite-vec find the vectors most similar to a query vector, and each lets you attach metadata filters. LOCI uses Qdrant as its persistent backend (and its own in-process `MemoryStore` otherwise), so it is not trying to beat them at nearest-neighbour search.

What LOCI adds is the part you would otherwise write and maintain yourself:

- **A 4D address on every record.** `(x, y, z, t)` is encoded on a multi-resolution 4D Hilbert curve. A bounding box plus a time window becomes one filtered query together with similarity, and an exact geometric check removes boundary false positives without dropping true hits (see [How it works](#how-it-works)).
- **Predict-then-retrieve novelty.** `predict_and_retrieve(...)` takes your world model's prediction, looks for analogs near the current position, and returns a novelty score in `[0, 1]`. The simulator demos below use that score to decide when a view is worth a VLM call.
- **Memory that ages instead of growing.** With a `ConsolidationPolicy`, old episodes are folded into per-scene summaries rather than deleted, in a fixed pair of collections.
- **Trajectories and causal context.** `get_trajectory(...)` and `get_causal_context(...)` walk the observations around a memory in time.

If you only need similarity search, use a vector database directly. LOCI is for when the question also has a *where*, a *when*, or an *is this new?*.

## Architecture

The stack is one memory model at four distances from the robot:

```mermaid
flowchart TB
  subgraph apps ["Applications"]
    LIB["Python library<br/>LocalLociClient / LociClient"]
    MCP["MCP server<br/>remember · recall · novelty"]
    DEMOS["Demos<br/>warehouse · room · handheld · pendant"]
  end
  subgraph cloud ["LOCI Cloud"]
    CF["Cloudflare Workers + Durable Objects<br/>one space per tenant"]
  end
  subgraph edge ["On the robot / on the body"]
    PENDANT["ESP32 thin clients<br/>P4 / S3 / CAM: camera, voice, SD"]
    LOCUS["LOCUS co-processor<br/>ESP32-P4 / ESP32-S3<br/>PT-ISA v0.1"]
  end
  LIB --> CF
  MCP --> LIB
  DEMOS --> LIB
  PENDANT -->|"HTTPS frames, answers, device token"| DEMOS
  PENDANT -->|"cloud mode"| CF
  LOCUS -->|"UART / USB Serial: REMEMBER, RECALL, NOVELTY, POSE"| DEMOS
```

| Layer | What it is | Where it lives |
|:--|:--|:--|
| **LOCI DB core** | 4D `(x, y, z, t)` memory: insert, box/time/label query, novelty, trajectories, consolidation. In-process `MemoryStore` or Qdrant. | [`loci/`](loci/), [`loci-core/`](loci-core/) |
| **LOCI Cloud** | Same client API on Cloudflare Workers, D1 and one Durable Object per space. | [`cloud/workers/`](cloud/workers/) |
| **ESP32 thin clients** | Camera boards that stream frames to a host (or run cloud mode) and keep a microSD backlog offline. | [`firmware/esp32-p4-client/`](firmware/esp32-p4-client/), [`firmware/esp32-s3-client/`](firmware/esp32-s3-client/), [`firmware/esp32-cam-client/`](firmware/esp32-cam-client/) |
| **LOCUS** | Perception Tensor co-processor: on-device spatial memory, novelty, persistence, reflex/e-stop. | [`firmware/locus-fw/`](firmware/locus-fw/) |

The library is the source of truth for the `(x, y, z, t)` address. LOCUS reimplements the same operations on the MCU (`remember`, `recall`, `novelty`, `trajectory`, `memory_stats`) over a packed 256-byte record and a binary PT-ISA link, so a robot can keep a local memory even when the host is busy or unreachable.

## Use it from Python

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

Swap `LocalLociClient` for `LociClient("http://localhost:6333", ...)` to use the same code on a persistent Qdrant backend (see [Production setup](docs/PRODUCTION_SETUP.md)). Three runnable scripts in [`examples/`](examples/) cover local use, Qdrant use and predict-then-retrieve.

### Spatial diff: git diff for physical space

Compare two time windows and return only the 3D Hilbert cells whose representative embeddings drifted past `threshold` (or appeared/disappeared):

```python
diff = client.diff(t1, t2, threshold=0.1)  # accepts radius=..., region=..., reduce="mean"|"latest"|"medoid"
print(diff)                                # git-diff-style text output (use diff.to_dict() for JSON)
```

```text
diff --loci t1=[1700000000000,1700000000000] t2=[1700000010000,1700000010000] resolution=4 metric=cosine threshold=0.1 reduce=mean
@@ cell (2, 4, 7) hilbert=0x0183 pos=(0.150, 0.250, 0.450) @@
- disappeared  id=375a9b88-a50b-405c-b747-cf2f10a23093  t=1700000000000ms  n=1  label='mug'
@@ cell (11, 5, 7) hilbert=0x0e87 pos=(0.750, 0.350, 0.450) @@
+ appeared     id=15305fcb-ef00-4005-9e3d-e4f899305376  t=1700000010000ms  n=1  label='mug'
summary: 0 changed, 1 appeared, 1 disappeared, 5 unchanged (7 cells compared, 12 states, 0.39 ms)
```

State UUIDs and elapsed time vary per run. See [`examples/spatial_diff_demo.py`](examples/spatial_diff_demo.py) (supports `--json`) for a full runnable example covering a moved object, a `region`-scoped diff, and an in-place change (`~`).

LOCUS, with no board attached (simulator + host tests):

```bash
cd firmware/locus-fw/sim
make test      # C unit tests + Python end-to-end against the simulator
```

## Demos you can run today

### Robotics and simulator demos

| Demo | What it shows | Result |
|:--|:--|:--|
| **Fleet world model** ([section](#fleet-world-model), [walkthrough](docs/fleet-world-model-demo.md)) | `scout-01` patrols a MuJoCo warehouse. LOCI keeps a 3.67 KB delta, a per-site QLoRA trains on that delta, and two peers sync it from a Hugging Face Bucket. | 146/150 frames skipped; VQA 6/14 → 10/14; sync 41.69× smaller than full weights. [Clip](https://loci-db.pages.dev) · [bucket](https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo) |
| **Unitree G1 humanoid: "Where is the mug?"** ([`examples/humanoid_mug_demo/`](examples/humanoid_mug_demo/)) | A humanoid patrols a four-room loft and remembers where it saw the mug; later the mug has moved, and LOCI tells it where to look instead of re-scanning every room. Rendered in Blender 5.3.1 PBR. The split-screen GIF is at the top of this README. | 93.94% fewer VLM calls (2 vs. 33) and 81.82% fewer navigation steps (6 vs. 33) on the featured run; 12/12 recall and 89.74% fewer VLM calls across 12 trials; 0.086 ms median LOCI latency |
| **Isaac Sim noisy workshop** ([`examples/isaac_sim_noisy_workshop/`](examples/isaac_sim_noisy_workshop/)) | A 50 s Unitree G1 patrol of a noisy RTX workshop (lighting storm, workers, jitter). Real DINOv2 embeddings plus `AnchorMemory` and `NoveltyVLMGate` decide when to wake a VLM. | 40 naive / 16 raw DINOv2 / **2** DINOv2+LOCI VLM calls; **0** false wakeups; **2/2** relocations caught |
| **Walking quadruped: LOCI-fitness RL** ([`examples/walking_fitness_demo/`](examples/walking_fitness_demo/)) | A MuJoCo quadruped trained with LOCI novelty as an intrinsic fitness signal, compared with the same trainer without it. | 96.25% vs. 23.75% goal solve rate across 8 seeds (+72.50 pp); 0.109 ms mean LOCI latency |
| **AI2-THOR 3D indoor patrol and 4D recall** ([`examples/ai2thor_benchmark/`](examples/ai2thor_benchmark/)) | A robot patrols a photorealistic AI2-THOR kitchen (`FloorPlan1`), flags what changed between passes, and returns to where it saw objects. | 65.0% fewer VLM calls; 1.000 change F1; 100% label-free 4D recall; 0.32 ms mean retrieval |
| **MuJoCo 4-room exploration and target search** ([`examples/mujoco_benchmark/`](examples/mujoco_benchmark/)) | A MuJoCo robot explores four rooms and searches for a target, with and without LOCI memory (MuJoCo 4.2.0). | 18.40% vs. 9.62% exploration coverage; 30.0% vs. 12.0% target-search success; 84.85% fewer VLM calls on repeat passes; 0.078 ms mean retrieval |
| **EmbodiedMemory-Bench × LOCI v2** ([`examples/embodied_memory_bench/`](examples/embodied_memory_bench/), [results](docs/embodied-memory-bench.md)) | Structured object-state, owner-habit, compact prompt, and ProbeGuard memory on a clean 188-episode held-out EmbodiedMemory-Bench split with `Qwen3-VL-8B-Instruct`. | `loci_v2_compact` **81/188 (43.1%)** vs `full_context` 43/188 (22.9%), 32,763 prompt tokens/episode (−52.7%), 30.9 ms retrieval; McNemar `p = 3.24e-8` |

<p align="center">
<img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/images/walking_fitness_convergence.png" alt="Walking quadruped LOCI-fitness RL convergence over 8 seeds: goal solve rate 23.8% baseline vs 96.2% with LOCI novelty" width="100%"><br>
<sub><b>Walking quadruped, LOCI-fitness RL</b> (<a href="examples/walking_fitness_demo/">examples/walking_fitness_demo/</a>). Same pure-NumPy PPO trainer, 8 seeds &times; 320 episodes, in a MuJoCo 4-room maze. Adding LOCI novelty as an intrinsic reward (<code>r = task + &beta; &middot; novelty</code>) raised the final goal solve rate from 23.75% to 96.25% and room coverage from 58.0% to 98.3%. Shaded bands are &plusmn;1 std across seeds; the baseline std is large (0.41) because 6 of 8 baseline seeds never solved the task.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/images/walking_fitness_keyframe.png" alt="MuJoCo quadruped mid-stride between room 3 and room 4, with a glowing goal marker" width="100%"><br>
<sub><b>The quadruped in the maze</b>, mid-stride from room 3 to room 4. The LOCI-fitness policy reached the goal in 54.4 steps on average, vs. 104.9 for the baseline (episodes are capped at 120 steps).</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/images/ai2thor_loci_keyframe.png" alt="AI2-THOR FloorPlan1 kitchen on a mutation patrol: change detected banner, top-down patrol map, and LOCI novelty trace" width="100%"><br>
<sub><b>AI2-THOR patrol and change detection</b> (<a href="examples/ai2thor_benchmark/">examples/ai2thor_benchmark/</a>, <code>FloorPlan1</code>, AI2-THOR 5.0.0). On repeat passes, views that LOCI scores as familiar skip the oracle VLM; novelty spikes trigger it and flag what changed. 21 vs. 60 VLM/oracle calls (65.0% fewer), change F1 1.00.</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/images/mujoco_loci_keyframe.png" alt="MuJoCo four-room arena, split screen: baseline always calls the VLM, LOCI calls it only on novelty spikes" width="100%"><br>
<sub><b>MuJoCo 4-room patrol</b> (<a href="examples/mujoco_benchmark/">examples/mujoco_benchmark/</a>, MuJoCo 4.2.0). Left: the baseline calls the simulated VLM at every step. Right: LOCI calls it only when novelty crosses the threshold. On repeat passes (2 and 3), 20 vs. 132 calls (84.85% fewer).</sub>
    </td>
  </tr>
</table>

<a id="how-to-read-these-numbers"></a>

**How to read these numbers.** The four original demos ran `loci-stdb` 0.4.0 on the in-process `LocalLociClient`, in simulation. They measure LOCI's memory and novelty gating, not perception. The Isaac Sim noisy workshop run uses real DINOv2 embeddings; inspect [`examples/isaac_sim_noisy_workshop/benchmark_summary.json`](examples/isaac_sim_noisy_workshop/benchmark_summary.json). The [fleet world model](#fleet-world-model) is a separate measurement: a real `Qwen2.5-VL-3B-Instruct` QLoRA on one RTX 4090. The caveats below cover the simulator demos. The fleet run's limits are in [`docs/fleet-world-model-demo.md`](docs/fleet-world-model-demo.md).

- **Descriptors are deterministic, not learned vision models, in the original four demos.** The Unitree demo uses seeded 128-d scene-feature vectors, AI2-THOR uses NumPy/OpenCV colour and gradient descriptors, MuJoCo uses a 96-d visual + lidar embedding, and the quadruped uses a 32-d vector built from its sensors. Results show what the memory layer does given a usable descriptor; they are not end-to-end perception results. The Isaac Sim workshop example is the exception: it encodes egocentric frames with `vit_small_patch14_dinov2.lvd142m`.
- **"VLM calls" are calls to a stand-in.** No live VLM API is called. In the Unitree demo, latency and cost are modeled at 1.2 s and $0.004 per call; the MuJoCo patrol uses MuJoCo's line-of-sight `visible_objects()` as the oracle; AI2-THOR gates an oracle the same way. In the Isaac Sim workshop, a "VLM call" is a `NoveltyVLMGate` wakeup. Call counts are measured; seconds and dollars saved are modeled.
- **Small samples.** The Unitree suite has 12 trials, the quadruped 8 seeds, and the MuJoCo RL benchmark 5 seeds. Each demo's README and `output/benchmark_results.json` has the full configuration, per-seed results and reproduction commands.

The other demos:

<p align="center">
  <img src="https://raw.githubusercontent.com/zd87pl/loci-db/main/docs/assets/loci-demo.gif" alt="A simulated warehouse robot builds spatial memory while it patrols, then answers place-and-time and similarity queries" width="100%">
  <br>
  <sub>A warehouse robot builds memory as it patrols, then answers <i>"what happened in this aisle?"</i> and <i>"where have I seen this before?"</i> Runs locally in about 30 seconds; see <a href="#demos-you-can-run-today">Demos</a>.</sub>
</p>

| | What it shows | Run it |
|:--|:--|:--|
| **60-second terminal demo** | 4D spatial-temporal recall, predict-then-retrieve novelty, and temporal diff in ~1 ms with zero extra deps. | `loci demo` (or `loci demo --json`) |
| **Rerun Viewer + `.rrd` replay** | Stream LOCI observations, novelty, anchors, and scene diffs into Rerun, or ingest an existing recording. | `pip install "loci-stdb[rerun]"` then `loci replay recording.rrd` |
| **Foxglove / MCAP import** | Ingest `.mcap` pose + camera topics into 4D memory with nearest-timestamp alignment. | `pip install "loci-stdb[mcap]"` then `loci import-mcap recording.mcap` |
| **60-second `Loci` SDK** | `observe` / `novelty` / `recall` in process, plus ROS 2, Isaac Lab, and LeRobot dry-run hooks. | `python examples/quickstart_60s.py` |
| **Isaac Sim noisy workshop** ([`examples/isaac_sim_noisy_workshop/`](examples/isaac_sim_noisy_workshop/)) | 50 s Unitree G1 workshop with lighting noise, workers, and two object relocations. Checked-in summary: 40 / 16 / 2 VLM calls, 0 false wakeups, 2/2 relocations. | Inspect `benchmark_summary.json`, or run `run_noisy_workshop.py` with Isaac Sim 6.2 + CUDA |
| **VLM wakeup gate** ([docs](docs/vlm_wakeup.md)) | Novelty-triggered gate over 1,000 simulated frames @ 1 fps: 99.7% fewer VLM calls (3/1000), 3/3 recall, 0 false wakeups. | `python examples/vlm_wakeup_demo.py` (or `--json`) |
| **Jev System-1 gate** ([docs](docs/jev_wakeup.md)) | Same LOCI novelty check, then typed Jev `Choice` / `Noul` / `Score` / `Box` answers and a hard `act` / `ignore` / `escalate` route. Offline mock needs no API key. | `python examples/jev_gate_demo.py` (or `--json`) |
| **Self-grading spatial memory** ([docs](docs/self_grade.md)) | Repeat passes raise the quiet-pass ratio; a stale `where("mug")` retrieval or a forced safety probe that finds a silent move is caught and repairs memory. Each zone keeps its own novelty `trigger_threshold`. | `pytest tests/test_self_grade.py` |
| **Fleet-memory reuse** ([docs](docs/fleet_memory.md)) | A clean repeat fault reuses a stored `act` without waking the model. A crate slip plus a new spill is a compound anomaly and wakes the model. | `pytest tests/test_fleet_memory.py` |
| **Hilbert-Range Merkle Sync** ([docs](docs/hilbert-merkle-sync.md)) | Two robots share 10,000 128-d states; 5 moved objects sync in 6 rounds. | `python examples/merkle_fleet_sync_demo.py` |
| **4D spatial diff** | `client.diff(t1, t2)` prints git-diff-style cell changes for a moved mug, a region, and an in-place edit. | `python examples/spatial_diff_demo.py` (or `--json`) |
| **Memory consolidation** ([docs](docs/MEMORY_CONSOLIDATION.md)) | Two-tier `AnchorMemory` with Ebbinghaus decay; transients stay buffered, persistent moves promote. | `python examples/memory_consolidation.py` |
| **Warehouse robot** (the GIF above) | A simulated robot patrols, builds memory, then answers place-and-time and similarity questions. Five guided steps, in-process, no keys. | `pip install -e . fastapi "uvicorn[standard]"` then `uvicorn demo.app.main:app` and open `http://localhost:8000` |
| **Room assistant** ([`demo_spatial/`](demo_spatial/)) | Your phone's camera watches a room; you ask out loud where things are. Local Whisper for speech in, local or edge TTS for speech out; a VLM is optional. | `demo_spatial/run_demo.sh` and open the HTTPS URL it prints on your phone |
| **Handheld** ([design](docs/HANDHELD_DEMO_DESIGN.md)) | Raspberry Pi 5 + OAK-D Lite: stereo depth gives objects metric positions, AprilTags anchor rooms, answers say *"on the kitchen table"*. | `deploy/handheld/` |
| **Pendant thin client** ([docs](docs/ESP32_THIN_CLIENT_DEMO.md), [firmware](firmware/esp32-p4-client/)) | An ESP32-P4 board streams frames to a host that runs YOLO, LOCI and voice; answers play from the board's speaker. Works offline from its microSD card. | `demo_spatial/run_esp32_demo.sh` on the host, `idf.py flash` on the board |
| **LOCUS simulator** ([firmware](firmware/locus-fw/), [results](firmware/locus-fw/RESULTS.md)) | The same PT-ISA engine as the ESP32 firmware, over stdin/stdout. Host tests cover remember/recall/novelty, persistence and the robot bridge. | `cd firmware/locus-fw/sim && make test` |

The assistant demos share one backend ([`demo_spatial/app/`](demo_spatial/app/)): camera frames become detections, detections become LOCI observations with a place and a time, and questions are answered from that memory in plain language with relative positions (*"to the left of the scissors"*) and elapsed time (*"3 hours ago"*).

## LOCUS hardware co-processor (ESP32-P4 & ESP32-S3)

LOCUS turns an ESP32 into a Perception Tensor co-processor next to a Raspberry Pi or Jetson: on-device remember / recall / novelty, durable stop zones, and a reflex path that can hold an e-stop even if the host Linux hangs. On the ESP32-P4, a 1 m box recall at 98,304 records is **116 µs p50**. Firmware, flash steps, and full board tables: [`docs/LOCUS.md`](docs/LOCUS.md), [`firmware/locus-fw/`](firmware/locus-fw/).

## The pendant: a spatial memory you can wear

The question that started this repository was *"where did I put my cup?"*. I shrunk the room assistant onto an ESP32-P4 board you can hang around a neck: camera frames go to a host that runs detection, LOCI, and voice; answers play from the board speaker in about 1.3 s; the microSD card keeps working when the network drops. Prototype details, measurements, and other boards: [`docs/PENDANT.md`](docs/PENDANT.md).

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

All raw states live in one **`loci_data`** collection and consolidated summaries in one **`loci_summary`** collection, so the collection count stays fixed however long you ingest. Epochs (default 5 s) are **logical**: the unit of consolidation and of Hilbert t-normalisation. Time-windowed queries use an indexed `timestamp_ms` range filter. With a `ConsolidationPolicy`, old episodes fold into per-scene summaries instead of being deleted: recent memory stays sharp, old memory becomes gist, and storage stays bounded. For online, per-observation consolidation before epoch boundaries, see [`AnchorMemory`](docs/MEMORY_CONSOLIDATION.md) — a two-tier working ring buffer plus persistence-gated spatial anchors with Ebbinghaus decay (walkthrough in [`examples/memory_consolidation.py`](examples/memory_consolidation.py)), available standalone or via `LocalLociClient(anchor_policy=...)`.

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

### Library internals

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

I publish what I measure. Library numbers below are taken from the checked-in spatial-scale runs, not from a re-benchmark on this README's machine. LOCUS numbers are the on-device figures in [`firmware/locus-fw/RESULTS.md`](firmware/locus-fw/RESULTS.md).

### LOCI library (spatial scale)

Source: [`benchmarks/results/spatial_scale_phase2.json`](benchmarks/results/spatial_scale_phase2.json) (in-process) and [`benchmarks/results/spatial_scale_phase3.json`](benchmarks/results/spatial_scale_phase3.json) (Qdrant). Machine recorded in those files: Apple M5 Max, 18 cores, 128 GB, Python 3.12.13. Each cell: 200 timed queries after 20 warm-up, `limit=10`, decay off, seed 42. Two datasets: **uniform** (random points in a 100 × 100 × 5 m site over 30 days) and **patrol** (four robots re-observing the same objects). Every box query in the tables below returned recall 1.000 against brute force.

**In-process (`LocalLociClient`), dim 128, p50 / p95 in ms.**

| Query | uniform 100k | patrol 100k | uniform 1M | patrol 1M |
|:--|--:|--:|--:|--:|
| Small box (2 m cube) | 0.21 / 0.26 | 0.28 / 0.34 | 0.43 / 0.52 | 0.41 / 0.53 |
| Medium box (1% of the site) | 0.58 / 0.65 | 0.52 / 0.60 | 1.82 / 2.00 | 1.53 / 1.79 |
| Wide box (10% of the site) | 1.49 / 1.70 | 1.37 / 1.50 | 6.42 / 6.93 | 6.11 / 6.43 |
| Small box + 1 h window | 0.16 / 0.21 | 0.15 / 0.19 | 0.17 / 0.22 | 0.17 / 0.23 |
| Label only (`scene_id` filter, no box) | 0.49 / 0.55 | 0.17 / 0.55 | 3.77 / 4.26 | 1.86 / 4.65 |
| "What changed" pair (two queries, limit 500 each) | 0.59 / 0.70 | 0.60 / 0.77 | 1.28 / 1.49 | 1.28 / 1.63 |

In-process `insert_batch` at 1M records, dim 128: **99,213 records/s** (uniform) and **82,510 records/s** (patrol).

**Qdrant (`LociClient`), 1M records, p50 / p95 in ms (recall@10).** Qdrant server 1.18.3.

| Query | uniform dim 128 | patrol dim 128 | uniform dim 512 | patrol dim 512 |
|:--|--:|--:|--:|--:|
| Small box | 2.98 / 4.26 (1.000) | 3.10 / 4.07 (1.000) | 3.82 / 4.40 (1.000) | 3.86 / 4.48 (1.000) |
| Medium box | 3.67 / 4.34 (1.000) | 4.50 / 5.16 (1.000) | 5.90 / 6.87 (1.000) | 5.82 / 6.86 (1.000) |
| Wide box | 8.08 / 9.18 (1.000) | 9.62 / 10.53 (1.000) | 16.98 / 17.77 (1.000) | 15.73 / 16.90 (1.000) |
| Small box + 1 h window | 1.48 / 1.66 (1.000) | 1.30 / 1.51 (1.000) | 1.36 / 1.58 (1.000) | 1.52 / 1.75 (1.000) |
| Label only | 3.36 / 4.06 (1.000) | 3.18 / 4.32 (0.995) | 5.11 / 6.27 (**0.498**) | 4.48 / 5.62 (0.982) |
| "What changed" pair | 8.22 / 10.07 (1.000) | 8.09 / 11.23 (1.000) | 11.72 / 13.33 (1.000) | 12.73 / 17.89 (1.000) |

At 100k records and dim 128 on Qdrant, p95 is 1.41 to 5.96 ms across the same six queries and both datasets, with recall 1.000.

What these numbers do not say:

- **One machine, synthetic data, one query stream.** Phase 2 provenance records commit `c9ebc23` (dirty); phase 3 records `2d7ff5b` (dirty). Later review fixes landed on `main`; re-run the script on your hardware before quoting a number as current HEAD.
- **Label-only search on Qdrant is approximate (HNSW).** Recall is 0.498 on uniform dim 512 at 1M.
- **No concurrent load, no Raspberry Pi numbers, no cloud path** in these files.

```bash
python benchmarks/bench_spatial_scale.py --backend local --dataset uniform --sizes 1000000 --label mine
python benchmarks/world_model_harness.py --quick
python benchmarks/vs_naive_qdrant.py
```

See [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) and [benchmarks/BASELINE.md](benchmarks/BASELINE.md).

### LOCUS on the MCU

Same class of question, different computer: a 1 m box recall on the ESP32-P4 at 98,304 records is **116 µs p50** on the device. That is a local co-processor path, not a replacement for the library's million-record Qdrant store. Full tables: [`docs/LOCUS.md`](docs/LOCUS.md).

<details>
<summary><b>How does LOCI compare to SpatCode and TANNS?</b></summary>

**SpatCode** (WWW 2026, arXiv 2601.09530) encodes coordinates into the embedding space for soft/fuzzy retrieval via RoPE-style positional encoding. LOCI uses Hilbert bucketing for **exact geometric range queries** with deterministic behavior. Use SpatCode when semantic proximity matters (e.g. "find images taken near this location"). Use LOCI when physical boundaries matter (e.g. "find all observations within this 3D bounding box in the last 5 seconds").

**TANNS** (ICDE 2025) builds a single graph managing all timestamps internally with a Timestamp Graph structure. LOCI uses payload-indexed time filtering over a bounded raw + summary collection pair, with episodic-to-semantic consolidation as data ages. Use TANNS for single-session temporal ANN where all data fits in one graph. Use LOCI when you need cross-session persistence, multi-agent memory sharing, bounded-storage memory aging, or predict-then-retrieve.

More in [docs/NOVELTY.md](docs/NOVELTY.md).
</details>

## What you can build

- **Assistive wearables**: *"where did I leave my keys?"*, answered from memory, hands-free (see [the pendant](docs/PENDANT.md)).
- **Robot fleets and warehouses**: shared memory of where things are, plus *"what changed since the last patrol?"* The measured version (hippocampus delta, per-site LoRA, bucket sync) is [Fleet world model](#fleet-world-model).
- **On-robot local memory and e-stop**: LOCUS on an ESP32 next to the Pi, holding stop zones even if the host hangs (see [LOCUS](docs/LOCUS.md)).
- **Drones and inspection**: geo-temporal recall of defects and anomalies across flights.
- **Autonomous vehicles and mobile robots**: retrieve scenes by place and time for replay, debugging, and edge-case mining.
- **World models** (V-JEPA 2, DreamerV3, ...): predict-then-retrieve memory for imagination rollouts, with a novelty signal for safety monitors and exploration.
- **LLM agents with a body**: give Claude or any MCP client a spatial memory.

## MCP server: spatial memory for agents

`pip install loci-stdb` ships `loci-mcp`, a stdlib stdio MCP server with five structured 4D tools (`loci_observe`, `loci_novelty`, `loci_recall`, `loci_diff`, `loci_stats`) plus the legacy remember / recall / novelty tools. Point Claude, Cursor, or another MCP client at `loci-mcp`. Setup, hosted remote MCP, and schemas: [`docs/CLOUD_MCP.md`](docs/CLOUD_MCP.md), [`docs/MCP_SERVER.md`](docs/MCP_SERVER.md).

## Production setup

The library runs in-process with no server. For persistence, scale, or a managed endpoint: Docker REST + Qdrant, the Python `LociClient` on Qdrant, LOCI Cloud on Cloudflare, and the async / world-model adapters. Commands and snippets: [`docs/PRODUCTION_SETUP.md`](docs/PRODUCTION_SETUP.md).

## Repository layout

```
loci/                      Python library: clients, Hilbert index, novelty, MCP, Rerun bridge, MCAP importer
loci-core/                 optional Rust primitives
cloud/workers/             LOCI Cloud: Workers, D1, Durable Objects
firmware/
  common/                  shared thin-client link, SD memory, on-device detect
  esp32-p4-client/         pendant / thin client (Waveshare ESP32-P4-NANO)
  esp32-s3-client/         ESP32-S3 camera thin client
  esp32-cam-client/        PlatformIO sketch for ESP32-CAM class boards
  locus-fw/                LOCUS PT-ISA co-processor (P4 and S3)
demo/                      warehouse robot web demo
demo_spatial/              room assistant + ESP32 host
deploy/handheld/           Pi 5 + OAK-D Lite
benchmarks/                retrieval and spatial-scale benchmarks
docs/                      design notes, fleet world-model demo, LOCUS, pendant, MCP, production setup, cloud design
examples/                  local, Qdrant, SDK quickstarts, spatial diff, Merkle sync, VLM/Jev gates, Isaac Sim workshop, EmbodiedMemory-Bench LOCI v2
```

## FAQ

**Isn't this just a vector database with a few payload filters?**
You can build the first 20 % with payload filters, and I did. The rest is what the filters don't give you: a 4D Hilbert address on every record with geometric range queries that are checked exactly, a novelty score calibrated against what the memory has already seen, consolidation that turns old episodes into summaries instead of deleting them, and trajectory and causal links between observations. The [comparison table](#why-loci) is the honest version of this answer.

**Does my camera stream go to the cloud?**
Not unless you publish the host. The demos run on your laptop or Pi; frames stay on the LAN. The pendant's optional online mode publishes only the board's endpoints through a Cloudflare Tunnel, behind a device token, and the board falls back to its card and on-device recogniser when that link is gone.

**Do I need a GPU?**
No. The in-process library is pure Python with optional Rust primitives, the demos run YOLOv8n and faster-whisper on a laptop CPU, and the pendant board streams frames rather than running the detector. LOCUS runs its own integer engine on the ESP32; it does not need a GPU either.

**Is it a product or a library?**
A library first (Apache 2.0, on PyPI), with reference demos and two hardware tracks: the pendant thin client, and the LOCUS co-processor firmware. Whether the pendant becomes a kit or a device is being decided in the open; see [Discussions](https://github.com/zd87pl/loci-db/discussions).

**What does it cost to build the pendant prototype?**
One Waveshare ESP32-P4-NANO (the maker lists the bare board from about US$19 and the kits with the OV5647 camera up to about US$87), a microSD card and a small 8 Ω speaker. The host is any laptop, a Raspberry Pi 5, or a small server.

**How mature is it?**
Alpha. 2,000+ tests (`pytest tests/`: 2,403 passed, 40 skipped on this tree), CI on Python 3.11 and 3.12, a changelog that records breaking changes (there was one in 0.4, with a migration command). Read [docs/IMPLEMENTATION_READINESS.md](docs/IMPLEMENTATION_READINESS.md) before you bet a deployment on it. LOCUS has passed simulator tests and on-device tests on one P4 board and one S3 board; several open issues are listed at the end of [`firmware/locus-fw/RESULTS.md`](firmware/locus-fw/RESULTS.md).

## Roadmap and contributing

LOCI is young, and the most useful contributions right now are **integrations with the tools physical-AI builders already use** and **eyes on the pendant and LOCUS**:

- an **open-vocabulary detector** path (YOLO-World, OWLv2) so *"where are my keys"* works for objects COCO never heard of
- a **ROS 2** node that turns odometry + camera embeddings into LOCI memories ([`examples/ros2_node/`](examples/ros2_node/))
- a **LeRobot** dataset loader and policy-memory example ([`examples/lerobot_memory/`](examples/lerobot_memory/))
- **NVIDIA Isaac Sim** noisy-workshop benchmark with real DINOv2 embeddings ([`examples/isaac_sim_noisy_workshop/`](examples/isaac_sim_noisy_workshop/)); Habitat is still open
- a **world-model memory benchmark** ([RFC-0001](docs/RFC-0001-memory-for-world-models.md) R3)
- for the pendant: event-driven capture for cellular links, a wake word, battery measurements, an enclosure
- for LOCUS: HS USB transport, scoped reflex latency, S3 on-device novelty/insert/reflex numbers, a robot-tested `ros_relay.py`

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

# LOCUS simulator (no board required)
cd firmware/locus-fw/sim && make test
```

## Why "LOCI"?

The [method of loci](https://en.wikipedia.org/wiki/Method_of_loci) is the 2,500-year-old memory-palace technique: you remember things by placing them somewhere in space and walking back to them later. LOCI does the same for machines. Every memory has a place and a time, and that address is how you find it again.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): system design
- [docs/fleet-world-model-demo.md](docs/fleet-world-model-demo.md): multi-robot fleet world model (LOCI hippocampus, per-site VLM LoRA, Hugging Face Bucket / Xet sync) and the RTX 4090 numbers
- [docs/hilbert-merkle-sync.md](docs/hilbert-merkle-sync.md): bandwidth-minimal Hilbert-Range Merkle Sync for multi-robot and edge-to-cloud fleets
- [docs/MEMORY_CONSOLIDATION.md](docs/MEMORY_CONSOLIDATION.md): two-tier spatial anchor memory, Ebbinghaus decay, and noisy-room benchmark
- [docs/LOCUS.md](docs/LOCUS.md): LOCUS hardware co-processor, board numbers, flash steps
- [firmware/locus-fw/README.md](firmware/locus-fw/README.md) and [firmware/locus-fw/RESULTS.md](firmware/locus-fw/RESULTS.md): LOCUS firmware, flash steps, on-device measurements
- [docs/PENDANT.md](docs/PENDANT.md): the wearable pendant prototype
- [docs/ESP32_THIN_CLIENT_DEMO.md](docs/ESP32_THIN_CLIENT_DEMO.md): the pendant thin client, protocol and measurements
- [firmware/esp32-p4-client/README.md](firmware/esp32-p4-client/README.md): board facts, flashing, online mode, troubleshooting
- [firmware/esp32-s3-client/README.md](firmware/esp32-s3-client/README.md) and [docs/MESHOLOGY_EVALUATION.md](docs/MESHOLOGY_EVALUATION.md): the ESP32-S3 client and how it compares with the P4
- [cloud/workers/README.md](cloud/workers/README.md): LOCI Cloud quickstart
- [docs/HANDHELD_DEMO_DESIGN.md](docs/HANDHELD_DEMO_DESIGN.md): the Pi 5 + OAK-D Lite handheld
- [docs/CLOUD_MCP.md](docs/CLOUD_MCP.md): MCP setup for agents, including hosted remote MCP
- [docs/MCP_SERVER.md](docs/MCP_SERVER.md): MCP server reference
- [docs/PRODUCTION_SETUP.md](docs/PRODUCTION_SETUP.md): Docker, Qdrant, LOCI Cloud, async API
- [docs/WORLD_MODEL_INTEGRATION.md](docs/WORLD_MODEL_INTEGRATION.md): world-model integration guides
- [docs/vlm_wakeup.md](docs/vlm_wakeup.md): novelty-triggered VLM wakeup gate, demo results, and LOCUS firmware mapping
- [docs/jev_wakeup.md](docs/jev_wakeup.md): novelty-triggered Jev System-1 gate with typed decisions and calibrated routing
- [docs/self_grade.md](docs/self_grade.md): closed-loop spatial memory self-grading (quiet-pass ratio, expectation violations, forced-probe silent misses, per-zone trigger threshold, safety floor)
- [docs/fleet_memory.md](docs/fleet_memory.md): fleet-memory decision reuse and the compound-anomaly guardrail that keeps a leaking crate from skipping the VLM
- [docs/NOVELTY.md](docs/NOVELTY.md): novelty claims vs prior art
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md): benchmark replication guide
- [docs/embodied-memory-bench.md](docs/embodied-memory-bench.md): LOCI v2 EmbodiedMemory-Bench held-out results, methodology, and caveats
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
