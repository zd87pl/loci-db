# Fleet-memory decision reuse

The 64-bay dark-factory loop gates every camera locally, asks the heavy
model only about a first-time fault, and answers a later matching fault
from fleet memory. That fast path is useful only when the second event is
the same fault. A crate that slipped *and* started leaking is a compound
anomaly: reusing Bay 10's `act` would skip the model and miss the spill.

`FleetMemory` stores the spatial-delta signature of each model decision.
Lookup reuses a stored `act` / `ignore` / `escalate` route only when every
current delta is explained by that signature. An unexplained secondary
delta refuses the fast path and wakes the VLM / Jev model.

## Guardrail

A global frame embedding is not enough to skip the model. Two crate slips
can look alike even when one frame also contains a leak. Reuse therefore
requires tile- or cell-level `SpatialDelta` records:

1. Find a stored decision whose primary delta matches the current fault
   (cosine ≥ `match_threshold`, default `0.92`). Cross-bay reuse is
   allowed: Bay 19 can match Bay 10 even though the cells differ.
2. Compare every current delta against the stored signature.
3. If any current delta is unexplained, return `compound_anomaly` and do
   **not** reuse.
4. If the observation has no spatial deltas, return
   `missing_spatial_deltas` and do **not** reuse.

Clean repeat (Bay 19 crate slip matching Bay 10) still hits the fast path.
The leaking second crate wakes the model so `escalate` is not skipped.

## Quick start

```python
from loci import FleetMemory, NoveltyJevGate, SpatialDelta

memory = FleetMemory()
gate = NoveltyJevGate(fleet_memory=memory, mock=True, vector_size=8)

crate_slip = SpatialDelta(
    cell=(1, 1, 1),
    embedding=crate_slip_embedding,
    kind="changed",
    label="crate_slip",
)
first = gate.observe(
    frame, bay10_xyz, t=2_000, embedding=crate_slip_embedding,
    spatial_deltas=[crate_slip], source="bay-10",
)

repeat = gate.observe(
    frame, bay19_xyz, t=3_000, embedding=crate_slip_embedding,
    spatial_deltas=[SpatialDelta(
        cell=(5, 5, 1), embedding=crate_slip_embedding,
        kind="changed", label="crate_slip",
    )],
    source="bay-19",
)
assert repeat.fleet_memory_hit and not repeat.jev_called

leak = SpatialDelta(
    cell=(5, 6, 1), embedding=spill_embedding,
    kind="appeared", label="spill",
)
compound = gate.observe(
    frame, bay19_xyz, t=4_000, embedding=crate_slip_embedding,
    spatial_deltas=[
        SpatialDelta(cell=(5, 5, 1), embedding=crate_slip_embedding,
                     kind="changed", label="crate_slip"),
        leak,
    ],
    source="bay-19",
)
assert compound.jev_called and compound.fleet_memory_reason == "compound_anomaly"
```

`NoveltyJevGate` records a decision into fleet memory after a successful
model call when spatial deltas are present. Quiet novelty passes never
consult fleet memory.

## Lookup reasons

| Reason | Reuse | Meaning |
|:--|:--:|:--|
| `reuse` | yes | Every current delta is explained by a stored signature. |
| `compound_anomaly` | no | Primary fault matched, but a secondary delta is unexplained. |
| `missing_spatial_deltas` | no | No cell/tile deltas were supplied; fail closed. |
| `no_match` | no | No stored decision matched the primary fault. |
| `empty_memory` | no | Nothing has been remembered yet. |

See [`tests/test_fleet_memory.py`](../tests/test_fleet_memory.py) for the
clean Bay 19 repeat and the leaking-crate regression.
