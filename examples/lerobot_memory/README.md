# LeRobot dataset loader and policy-memory example

Load a [LeRobot](https://github.com/huggingface/lerobot) dataset into
[LOCI](../../README.md) and ask spatial memory *"have I seen this situation
before, and where / when?"*. Each camera frame becomes a 4D `WorldState`
`(x, y, z, t)` plus an image embedding. Held-out frames are scored with
`query_scored` and `predict_and_retrieve`.

The default path is **offline**: a tiny synthetic fixture shaped like
LeRobot samples, plus a deterministic NumPy image descriptor. No Hub
download, no GPU, and no `lerobot` install.

## Quickstart

From the repository root, with the base library installed (`pip install -e .`
or `pip install loci-stdb`):

```bash
python examples/lerobot_memory/policy_memory.py
```

That command:

1. Builds a 3-episode synthetic dataset (`fixture.py`) with CHW images,
   `observation.state`, `episode_index`, `frame_index`, and FPS = 10.
2. Converts every frame to a `WorldState` (`loader.py`).
3. Inserts the first two episodes with `LocalLociClient.insert_batch`.
4. Queries held-out frames from the last episode (`query_scored` and
   `predict_and_retrieve`) and prints top matches as
   **episode + timestamp + score**, plus novelty.
5. Replays the first stored episode with `get_trajectory` (`scene_id` is the
   episode identifier).

## Colab-friendly usage

In a Colab notebook (CPU is enough for the default path):

```python
# Cell 1 — install
!pip install -q loci-stdb
!git clone -q https://github.com/zd87pl/loci-db.git
%cd loci-db

# Cell 2 — offline policy-memory demo (synthetic fixture, no downloads)
!python examples/lerobot_memory/policy_memory.py
```

The same conversion API works in a cell without the CLI:

```python
from examples.lerobot_memory import build_synthetic_dataset, load_world_states
from loci import LocalLociClient

dataset = build_synthetic_dataset()
states = load_world_states(dataset)
client = LocalLociClient(vector_size=len(states[0].vector), decay_lambda=0.0)
client.insert_batch(states[:8])
hits = client.query_scored(vector=states[-1].vector, limit=3)
for hit in hits:
    print(hit.state.scene_id, hit.state.timestamp_ms, round(hit.score, 3))
```

## Frame → `WorldState`

| `WorldState` field | Source |
| --- | --- |
| `vector` | Image embedding. Default: deterministic offline descriptor (`embeddings.offline_image_descriptor`, 32-D, L2-normalised). Optional learned encoder via `--encoder dinov2` or `--encoder siglip` after `pip install "loci-stdb[vision]"`. If a frame has no camera key, the loader falls back to a padded `observation.state` descriptor. |
| `x, y, z` | Robot / end-effector position, min-max normalised to `[0, 1]` across the loaded frames. Raw values stay in `metadata["raw_position"]`. |
| `timestamp_ms` | `round(frame_index * 1000 / fps)` from the frame index and dataset FPS. The dataset `timestamp` (seconds) is kept in metadata. |
| `scene_id` | Episode identifier (`episode_{index}`, or `{repo_id}/episode_{index}`), so `get_trajectory` can replay one episode. |
| `scale_level` | `"frame"` |
| `metadata` | `episode_index`, `frame_index`, `fps`, `raw_position`, `position_source`, `position_key`, `image_key`, `embedding`. |

### Position keys and fallback

The loader reads the first present key among:

1. `observation.ee_pos` / `observation.eef_pos` / `observation.end_effector`
2. `observation.environment_state`
3. `observation.state`

The first three values of that vector are treated as `x, y, z`.

| Dataset shape | What LOCI stores | `metadata["position_source"]` |
| --- | --- | --- |
| 3-D end-effector or state | min-max `x, y, z` | `end_effector` or `state_xyz` |
| 2-D planar state (e.g. PushT agent `x, y`) | min-max `x, y`; **`z = 0.5`** | `planar_xy` |
| 1-D state | min-max `x`; **`y = z = 0.5`** | `scalar_x` |
| No position / state key | **`(0.5, 0.5, 0.5)`** — centre of the normalised cube | `fallback_center` |

A constant axis (min == max) also maps to `0.5`. Fallback notes are written
to `metadata["position_fallback"]`.

Camera keys: `observation.image`, `observation.images`, or the first
`observation.images.*` key. CHW (LeRobot / torch) and HWC arrays are both
accepted.

## Public LeRobot datasets (optional)

`lerobot` is **not** a base dependency. Loading a Hub repo needs Python 3.12+
and the dataset extra:

```bash
pip install "loci-stdb[lerobot]"
# equivalent:
pip install "loci-stdb" "lerobot[dataset]"
```

Then index a few episodes of a small public set (this downloads from the
Hugging Face Hub):

```bash
python examples/lerobot_memory/policy_memory.py --dataset lerobot/pusht --episodes 0 1 2 --max-frames 120
```

Learned embeddings (downloads vision weights on first use):

```bash
pip install "loci-stdb[vision]"
python examples/lerobot_memory/policy_memory.py --encoder dinov2
```

## Layout

| File | Role |
| --- | --- |
| [`loader.py`](loader.py) | Iterate episodes/frames, convert to `WorldState`, optional `LeRobotDataset` open. |
| [`embeddings.py`](embeddings.py) | Offline image descriptor and optional encoder hook. |
| [`fixture.py`](fixture.py) | Synthetic LeRobot-shaped dataset used by the quickstart and tests. |
| [`policy_memory.py`](policy_memory.py) | Insert with `insert_batch`, query held-out frames, print matches and novelty. |

Unit tests live in [`tests/test_lerobot_memory.py`](../../tests/test_lerobot_memory.py)
and never download a dataset.
