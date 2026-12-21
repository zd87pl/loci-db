# Production setup

Docker, Qdrant, LOCI Cloud, the async client, and world-model adapters. The in-process library needs none of this; start with `pip install loci-stdb`.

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

Upgrading a deployment created before the bounded two-collection layout? Run `loci migrate-layout --qdrant-url http://localhost:6333` once (see [CHANGELOG.md](../CHANGELOG.md); this was a breaking storage-layout change).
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

See [cloud/workers/README.md](../cloud/workers/README.md) for the quickstart, the API, limits and which methods cloud mode supports.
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

See [WORLD_MODEL_INTEGRATION.md](WORLD_MODEL_INTEGRATION.md) for
integration guides.
</details>
