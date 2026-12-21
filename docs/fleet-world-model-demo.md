# Multi-robot fleet world model

LOCI as the hippocampus, a per-site VLM LoRA as the neocortex, and a Hugging Face Bucket as the fleet bus. This note is the walkthrough behind the [README section](../README.md#fleet-world-model). The numbers are from one RTX 4090 run on a 3D MuJoCo warehouse. I am publishing the measurement, the public shard, and the arithmetic, so the headline ratios can be checked without rerunning the GPU job.

**Watch:** [loci-db.pages.dev](https://loci-db.pages.dev) (project page, embedded clip).
**Bucket:** [huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo](https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo).

## Why I split memory this way

A warehouse change used to mean fine-tuning the whole VLM and shipping the new weights to every robot. For `Qwen/Qwen2.5-VL-3B-Instruct` that payload is 6.20 GB (`base_model_bytes` 6,200,000,000 in the run manifest). A full-weight update also rewrites tensors across the file, so 64 KB content-defined chunks (Hugging Face Xet and the same family of dedup) stop matching the base that is already on the robot.

I keep that base frozen and cached once per robot. Two roles sit on top of it:

1. **Hippocampus.** `loci-stdb` 0.6.0 plus `facebook/dinov2-small` (384-d). `scout-01` patrols. LOCI drops frames that are still familiar and emits an append-only delta of what changed.
2. **Neocortex, during sleep.** A 4-bit NF4 QLoRA adapter, trained only on that delta. Peers download the unmerged adapter and keep the frozen 3B base they already have.

`picker-02` and `inspector-03` then answer spatial questions about aisles only `scout-01` walked, because the delta carries `(x, y, z, t)` and the adapter carries the site's language.

```mermaid
flowchart LR
  cam["scout-01<br/>150 MuJoCo frames"] --> dino["DINOv2-small<br/>384-d"]
  dino --> hip["Hippocampus<br/>loci-stdb 0.6.0"]
  hip -->|"146 familiar frames"| skip["no weight update"]
  hip -->|"4 events<br/>3.67 KB JSONL"| sleep["Sleep: NF4 QLoRA<br/>frozen Qwen2.5-VL-3B"]
  sleep --> bucket["Hugging Face Bucket<br/>Xet"]
  bucket --> peers["picker-02<br/>inspector-03"]
  peers --> answer["frozen base + site LoRA<br/>+ LOCI 4D RAG"]
```

## The run

| | |
|:--|:--|
| Scene | Wherebase Facility-07, 3D MuJoCo warehouse, 150 frames |
| Scout | `scout-01` |
| Peers | `picker-02`, `inspector-03` |
| Memory | `loci-stdb==0.6.0`, in-process. The manifest names the backend as `LocalLociClient` + `Loci` + `HilbertMerkleTree` |
| Visual encoder | `facebook/dinov2-small`, 384-d, stored int8 in the shard |
| Base VLM | `Qwen/Qwen2.5-VL-3B-Instruct`, 3.79B parameters, left frozen |
| Adapter | 4-bit NF4 QLoRA, `r=16`, `α=32`, 37.15M trainable parameters (0.98% of 3.79B) |
| Trainer stack on the card | PEFT 0.22.0 (the card body itself is the stock template; the metrics are in this note and in `delta_manifest.json`) |
| GPU | one RTX 4090 |
| World bounds in the manifest | `x` [-1.6, 1.65], `y` [-1.15, 1.4], `z` [-1.0, 1.0] |

Three physical changes are scripted into the patrol:

1. The `Wherebase-Unit-7` crate arrives in Bay 2.
2. The `HAZ-B-02` hazard barricade blocks Aisle B.
3. A blue logistics pallet moves from Bay 1 to Bay 3.

## 1. Hippocampus

LOCI scores each DINOv2 frame against memory already stored at that place. Familiar frames are skipped. Novel ones become rows in an append-only shard.

| | |
|:--|--:|
| Frames | 150 |
| Skipped | 146 (97.33%) |
| Events written | 4 |
| Change recall | 3/3 (100%) |
| Change F1 | 0.8571 |
| Shard size | 3,668 bytes (3.67 KB) |

97.33% is 146/150 exactly. The four kept frames are the four events below, so the skip count and the shard agree.

F1 is 0.8571 because the pallet move is stored as two events (vacated Bay 1, arrived Bay 3). That is 4 events for 3 physical changes. Recall of the three changes is 3/3. With precision 3/4 and recall 1, F1 = 2 × 0.75 × 1 / 1.75 = 0.85714, which rounds to the reported 0.8571.

In the library, spatial comparison is `LocalLociClient.diff()` (see [Spatial diff](../README.md#spatial-diff-git-diff-for-physical-space) and [`examples/spatial_diff_demo.py`](../examples/spatial_diff_demo.py)). That call prints a cell-level text diff. The fleet file is a different encoding of the same idea: JSONL, schema `loci-fleet-delta/1`, one event per line, with the int8 embedding inline. I call that file the `loci.diff()` shard in the README.

Published shard: [`loci_delta_v1.jsonl`](https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo/resolve/loci_delta_v1.jsonl?download=true). Coordinates below are the `x, y, z, t` fields in that file (world frame). `norm_xyz` is the `[0, 1]` address stored beside them. `z` is 0.0 on every event in this slice.

| seq | event | place | `(x, y, z, t)` | novelty | frame | shard summary |
|--:|:--|:--|:--|--:|--:|:--|
| 1 | `insert` | Bay 2, `Wherebase-Unit-7` | (1.12, 0.46, 0.0, 34.5) | 0.8806 | 69 | Teal/gold industrial crate appearance detected in Bay 2 |
| 2 | `hazard` | Aisle B, `HAZ-B-02` | (0.0, 0.8, 0.0, 50.5) | 0.913 | 101 | Orange/white hazard obstruction detected in Aisle B |
| 3 | `relocate` | Bay 3, blue pallet arrives | (1.15, -0.65, 0.0, 63.5) | 0.9353 | 127 | Blue logistics pallet arrived in Bay 3 |
| 4 | `relocate` | Bay 1, blue pallet leaves | (-0.75, 0.25, 0.0, 66.0) | 0.7687 | 132 | Blue logistics pallet vacated in Bay 1 |

Each line also carries `robot_id: scout-01`, `embedding_dim: 384`, `metadata.embed_quant: int8`, and a base64 int8 embedding. The embeddings stay in the shard.

## 2. Neocortex (sleep)

The adapter trains on the novel delta only. The base stays frozen.

| | |
|:--|:--|
| Method | 4-bit NF4 QLoRA |
| Rank / alpha | `r=16`, `α=32` |
| Trainable parameters | 37.15M (0.98% of 3.79B) |
| Epochs / optimizer steps | 3 / 21 |
| Wall time | 93.8 s on one RTX 4090 |
| Held-out 3D camera VQA, frozen base | 6/14 = 42.8% |
| Same items, site LoRA + LOCI 4D RAG | 10/14 = 71.4% |
| Lift | +28.6 percentage points (4 more correct answers) |

21 steps across 3 epochs is the delta. The 146 skipped frames never enter the optimizer, which is why the 4090 spends 93.8 s on this update.

The held-out set is 14 questions. +28.6 pp is the result on that set.

## 3. Fleet sync

`picker-02` and `inspector-03` sync the unmerged adapter and the shard. The frozen base is already on the peer, so this transfer is those two artifacts.

The manifest is [`delta_manifest.json`](https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo/resolve/delta_manifest.json?download=true):

| field | value |
|:--|--:|
| `lora_bytes` | 148,719,191 (148.72 MB) |
| `delta_shard_bytes` | 3,668 (3.67 KB) |
| `total_delta_bytes` | 148,722,859 |
| `base_model_bytes` | 6,200,000,000 (6.20 GB) |
| `compression_ratio` | 41.69 |
| `event_count` | 4 |

`6,200,000,000 / 148,722,859 = 41.688`, reported as 41.69×. Bandwidth saved is `1 - 148,722,859 / 6,200,000,000 = 97.601%`, reported as 97.60%. Both ratios use the manifest, and both count only the incremental sync.

What the bucket listing contained when I read it (21 Dec 2026):

| path | bytes |
|:--|--:|
| `site_lora/adapter_model.safetensors` | 79,119,360 |
| `site_lora/README.md` | 5,208 |
| `loci_delta_v1.jsonl` | 3,668 |
| `delta_manifest.json` | 554 |
| bucket total (`size` from the bucket API) | 79,128,790 (the UI shows 79.1 MB) |

The 41.69× figure uses `lora_bytes` from the manifest (148,719,191). A download of `site_lora/adapter_model.safetensors` today returns 79,119,360 bytes. Those are two different sizes for the adapter: the ratio quotes the manifest, and the file listing quotes the object that is actually in the bucket.

Xet is why the split matters even after the adapter is small. A merged fine-tune produces a new multi-gigabyte weight file whose 64 KB chunks no longer match the cached base, so every peer pays for the whole model again. An unmerged LoRA is a new object. The base chunks stay shared.

This transfer is a bucket upload of the adapter and the shard. Hilbert-Range Merkle Sync is a separate protocol for `WorldState` trees; its measurement (10,000 states, 5 moves, 22.1 KB vs 11.47 MB) is in [hilbert-merkle-sync.md](hilbert-merkle-sync.md). The manifest lists `HilbertMerkleTree` as part of the in-process backend. The 41.69× figure counts `base_model_bytes / total_delta_bytes`.

## 4. Live recall

`picker-02` and `inspector-03` answer from the shard plus the site adapter. Their copy of the patrol is the four events. The three queries I checked resolve to the coordinates in the shard:

| query | answer in the shard |
|:--|:--|
| *"Where is Wherebase-Unit-7?"* | Bay 2, (1.12, 0.46, 0.0, t=34.5), event 1 |
| *"What changed in Aisle B?"* | `HAZ-B-02` barricade, (0.0, 0.8, 0.0, t=50.5), event 2 |
| *"Where was the blue logistics pallet moved?"* | left Bay 1 at (-0.75, 0.25, 0.0, t=66.0); arrived Bay 3 at (1.15, -0.65, 0.0, t=63.5) |

I report the shard fields as stored. The arrival row is timestamped 63.5 and the vacancy row 66.0.

## Check the arithmetic

No GPU required. Download the manifest and confirm:

- `146 / 150 = 0.97333…` → 97.33% skipped.
- `6 / 14 = 0.42857…` → 42.8%. `10 / 14 = 0.71428…` → 71.4%. The gap is `4 / 14 = 0.28571…` → +28.6 pp.
- `37.15e6 / 3.79e9 = 0.009802` → 0.98% of parameters trainable.
- `6.2e9 / (148719191 + 3668) = 41.688` → 41.69×.
- `1 - 148722859 / 6.2e9 = 0.97601` → 97.60% less bandwidth on the incremental sync.
- Precision 3/4 and recall 1 give F1 0.85714 → 0.8571.
- `79119360 + 5208 + 3668 + 554 = 79128790`, the bucket `size` I read.

## Where the artifacts live

The MuJoCo scene, the patrol log, the QLoRA training script, and the weight files stay with the run. This git tree documents the measurement and links the bucket. The public artifacts are the four bucket objects above. `pip install loci-stdb==0.6.0` is the memory library that run used. Downloading Qwen and launching the NF4 job are separate from that install.

To re-read the delta after a `pip install`:

```bash
curl -fsSL -o delta_manifest.json \
  "https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo/resolve/delta_manifest.json?download=true"
curl -fsSL -o loci_delta_v1.jsonl \
  "https://huggingface.co/buckets/0x7d0/loci-fleet-world-model-demo/resolve/loci_delta_v1.jsonl?download=true"
python -c "import json,pathlib; m=json.loads(pathlib.Path('delta_manifest.json').read_text()); print(m['event_count'], m['lora_bytes'], m['total_delta_bytes'], m['compression_ratio'])"
```

## Limits of this measurement

- One facility, 150 frames, 3 scripted changes, 14 VQA items, one GPU. A second site can miss the +28.6 pp.
- The VQA lift is 4 additional correct answers out of 14.
- The bandwidth ratio counts a peer that already has the frozen base. The first robot to cache `Qwen2.5-VL-3B-Instruct` still pays the 6.20 GB.
- `z = 0` for every event in this warehouse slice.
- Pose error still moves a static scene across cells. The fleet run used the simulator's poses.
- The adapter card under `site_lora/README.md` is the unmodified PEFT template. The metrics live in this note and in `delta_manifest.json`.

## Related

- [README fleet section](../README.md#fleet-world-model)
- [Spatial diff](../README.md#spatial-diff-git-diff-for-physical-space) and [`examples/spatial_diff_demo.py`](../examples/spatial_diff_demo.py)
- [Novelty-triggered VLM wakeup](vlm_wakeup.md) — when to call a VLM at all, which is the filter in front of this sleep step
- [Hilbert-Range Merkle Sync](hilbert-merkle-sync.md) — a different fleet transport, for `WorldState` trees
- [World-model integration](WORLD_MODEL_INTEGRATION.md)
