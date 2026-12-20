# Hilbert-Range Merkle Sync

Bandwidth-minimal synchronization for 4D spatiotemporal memories (`WorldState`) across multi-robot fleets and edge-to-Wherebase links. Implemented in [`loci/sync/merkle.py`](../loci/sync/merkle.py) with **zero new runtime dependencies** (Python stdlib `hashlib`, `json`, `struct`, `uuid`, plus existing `numpy`, `loci.spatial.hilbert`, and `loci.temporal.sharding`).

## Overview & Motivation

Robots, drones, and wearables sharing a LOCI memory frequently reconnect over constrained links after patrolling, moving objects, or observing only a few new scenes. Sending a full snapshot of 10,000 128-d `WorldState` records transfers ~11.5 MB even when only 5 objects moved.

Hilbert-Range Merkle Sync builds a canonical, insertion-order-independent Merkle tree over epoch-stable 4D Hilbert keys. Two peers exchange 32-byte root hashes first, descend only into differing radix sub-ranges, skip matching subtrees in O(1), and transfer only missing or modified records. On 10,000 128-d states with 5 moved objects, sync transfers **22.1 KB vs 11.47 MB** (**99.81% bandwidth reduction**) in **6 rounds** and **~0.35 ms**.

## Canonical 4D Hilbert Key Ordering

Every `WorldState` maps to an epoch-stable integer key via `hilbert_key_for_state(state, *, resolution_order=12, epoch_size_ms=5000)`:

```text
key = (epoch_id << (4 * resolution_order)) | h4d
```

where `epoch_id = timestamp_ms // epoch_size_ms` (via `loci.temporal.sharding.epoch_id`) and `h4d` is the 4D Hilbert distance over `(x, y, z, t_norm)` at `resolution_order` bits per axis.

- **Immutable historical subtrees:** `t_norm` is normalized *within its own epoch* (`clamp((timestamp_ms - epoch_id * epoch_size_ms) / epoch_size_ms, 0.0, 1.0)`), rather than across a global rolling time range. Future observations land in higher epochs and never shift existing leaf keys or historical subtree hashes.
- **Fast path & fallbacks:** `HilbertMerkleTree.from_states()` uses the vectorized NumPy encoder `loci.spatial.hilbert._hilbert_distances_4d` when `resolution_order <= 16`, the optional Rust extension is not loaded, and timestamps/epoch size fit in signed `int64` (using `np.rint` to match Python's round-half-to-even). Otherwise it falls back to per-state `hilbert_key_for_state()` (using the Rust extension when available, or pure Python for arbitrary orders such as `resolution_order=18`).
- **Canonical leaf ordering:** Leaves are sorted deterministically by:

  ```text
  sort_key = (hilbert_key, timestamp_ms, state_id, content_hash)
  ```

  Trees built from the same state set in any insertion order produce the exact same root hash.

## Tree Structure & Domain-Separated Hashing

`HilbertMerkleTree` is a **compressed base-`k` sparse radix Merkle tree** (`k = branching_factor`, supporting any `k >= 2`, including non-powers of 2):

- **Fixed block boundaries:** Each internal node covers the smallest power-of-`k` aligned block `(base, depth, span)` enclosing its keys, rather than splitting at positional medians. Inserting, deleting, or moving a state mutates only its own O(log_k N) root-to-leaf path without shifting sibling bucket boundaries.
- **Path compression:** Every internal node has at least two populated child slots (zero single-child chain overhead). A leaf bucket stops splitting when `len(leaves) <= leaf_bucket_size` or all leaves share the same `hilbert_key`.
- **Domain-separated SHA-256 digests:**

| Constant | Byte | Scope |
|---|---|---|
| `LEAF_DOMAIN` | `0x00` | Leaf digest: `(hilbert_key, timestamp_ms, state_id, content_hash)` |
| `NODE_DOMAIN` | `0x01` | Sub-tagged `0x00` for multi-leaf buckets (leaf count + child leaf digests; single-leaf buckets reuse the leaf digest directly) and `0x01` for internal nodes (`base`, `depth`, child count, sorted `(slot, child.digest)` pairs) |
| `EMPTY_DOMAIN` | `0x02` | `EMPTY_ROOT_HASH = sha256(b"\x02")` for empty trees |
| `CONTENT_DOMAIN` | `0x03` | Semantic content hash of `canonical_state_bytes(state)` |

`canonical_state_bytes(state)` encodes `(x, y, z, timestamp_ms, vector, scene_id, scale_level, confidence, metadata)` as little-endian IEEE 754 `float64` values plus sorted-key compact JSON metadata. It excludes store-assigned `id` and causal links (`prev_state_id`, `next_state_id`). Wire transfer (`serialize_state(state)`) prepends `id`, `prev_state_id`, and `next_state_id` to those canonical bytes.

### Defaults

| Constant | Value | Meaning |
|---|---:|---|
| `DEFAULT_BRANCHING_FACTOR` | `8` | Radix branching factor `k` |
| `DEFAULT_LEAF_BUCKET_SIZE` | `16` | Max leaves per bucket (unless all share one `hilbert_key`) |
| `DEFAULT_RESOLUTION_ORDER` | `12` | Bits per axis in 4D Hilbert encoding (48-bit `h4d`) |
| `DEFAULT_EPOCH_SIZE_MS` | `5000` | Logical epoch width in milliseconds |

## Bisection Sync Protocol & Wire-Byte Accounting

Both peers must share the same tree configuration `(branching_factor, leaf_bucket_size, resolution_order, epoch_size_ms)`; mismatched configurations raise `ValueError`.

1. **Round 1 — root comparison:** Exchange the two 32-byte root digests (`control_bytes = 64`, `payload_bytes = 0`, `nodes_compared = 1`). If equal, sync finishes immediately with `root_matched = True`.
2. **Level-by-level BFS bisection:** Maintain a queue of differing `(node_a, node_b)` pairs, incrementing `rounds` once per BFS level:
   - Matching digests skip the entire subtree in O(1).
   - Disjoint spans emit each side's subtree leaves directly without further descent.
   - Internal nodes at the same `(base, depth)` exchange child directories (`40 B` per child descriptor: 8-byte slot/prefix tag + 32-byte SHA-256 digest), queuing only shared slots whose child digests differ.
   - Nodes at mismatched depths (or an internal node covering a leaf bucket within a single child slot) descend straight into the enclosing slot using the canonical base-`k` layout.
3. **Bucket manifest reconciliation:** When traversal bottoms out at leaf buckets (or overlapping ranges that cannot descend further), peers exchange the 32-byte digest of every leaf in both buckets (`32 B * (len(a) + len(b))`), diff with digest multiplicity preserved, and serialize only differing `WorldState` records into `SyncDelta.states` via `serialize_state()`.

Two entry points expose the protocol over a single shared BFS traversal:

- `sync_diff(local_tree, remote_tree, *, direction="local_to_remote", include_removals=False) -> SyncDelta`
- `sync_bidirectional(tree_a, tree_b) -> tuple[SyncDelta, SyncDelta]` (returns `(delta_a_to_b, delta_b_to_a)`)

### `SyncStats` Telemetry

`SyncDelta.stats` is a frozen `SyncStats` dataclass with:

| Field | Description |
|---|---|
| `rounds` | Protocol round-trips (1 if roots match) |
| `control_bytes` | Root hashes, child descriptors (40 B each), and bucket digests (32 B each) |
| `payload_bytes` | Serialized transferred states (+ UTF-8 byte lengths of `removed_ids` when included) |
| `total_bytes` | `control_bytes + payload_bytes` |
| `states_transferred` | `len(delta.states)` |
| `full_sync_bytes` | Lazily cached sum of `len(serialize_state(s))` for all source-tree states |
| `bandwidth_reduction_pct` | `(1.0 - total_bytes / full_sync_bytes) * 100.0` (0.0 if empty) |
| `elapsed_ms` | Protocol wall time in ms (`full_sync_bytes` is cached before timing starts) |
| `nodes_compared` | Tree nodes compared during root check and BFS descent |
| `buckets_transferred` | Differing leaf buckets or unmatched subtrees materialized |
| `root_matched` | `True` when Round 1 root hashes were identical |

## Conflict Resolution & Idempotency

`apply_delta(target, delta, *, conflict_key="id", resolution_order=12, epoch_size_ms=5000, key_fn=None)` is `@overload`-typed:

- **`LocalLociClient` target:** Mutates the client in place (validates vector dimensions, preserves exact state IDs, recomputes `hilbert_r*` payloads, deletes superseded/removed IDs) and returns the number of changed states (`int`). Uses `target._epoch_size_ms`.
- **`Iterable[WorldState]` target:** Leaves input untouched and returns a new canonically sorted `list[WorldState]`.

### Conflict Keys & Winner Ordering

| `conflict_key` / `key_fn` | Key used to group competing states |
|---|---|
| `"id"` (default) | `("id", state.id)`, falling back to `("hilbert", hk, state.scene_id)` if `state.id` is empty |
| `"location"` | `("hilbert", hk, state.scene_id)` |
| `key_fn=fn` | Arbitrary hashable key returned by `fn(state)` (overrides `conflict_key`) |

Competing states sharing a conflict key are resolved by a strict total winner order (highest wins):

```text
rank = (timestamp_ms, hilbert_key, content_hash)
```

- **Exact semantic tie:** When an incoming state has the exact same `(timestamp_ms, hilbert_key, content_hash)` rank as the existing state (for example under `conflict_key="location"` or a custom `key_fn`), the existing state is retained as an idempotent no-op.
- **Idempotency:** Applying the same `SyncDelta` multiple times produces zero additional changes and the same Merkle root.
- **`include_removals` & moved objects:** When `include_removals=True`, `sync_diff()` only places an ID in `delta.removed_ids` if it exists on the target side and is **absent** from both the source tree (`source_ids`) and `delta.states` (`transferred_ids`). Moving an object (same `id`, new coordinates/timestamp) therefore updates it in place rather than deleting it. `apply_delta()` also prevents any ID in `incoming` or belonging to a surviving winner from being deleted.

## Tuned Defaults & Benchmark Results

Defaults are pinned to **`DEFAULT_BRANCHING_FACTOR = 8`** and **`DEFAULT_LEAF_BUCKET_SIZE = 16`**.

### Reproduction

```bash
uv run python benchmarks/merkle_sync_tuning.py
uv run python examples/merkle_fleet_sync_demo.py
```

### Parameter Sweep (20 Combinations)

Workload: 10,000 `WorldState` records, 128-d float vectors, 20 epochs (`epoch_size_ms=5000`), `resolution_order=12`, 5 moved objects across distinct epochs/coordinates (`seed=42`), `include_removals=True`. Build time averaged over 3 runs; sync time averaged over 5 runs.

| bf | bucket | build_ms | height | rounds | control_B | payload_B | total_B | full_sync_B | reduction_% | sync_ms | nodes_cmp | buckets_tx |
|---:|-------:|---------:|-------:|-------:|----------:|----------:|--------:|------------:|------------:|--------:|----------:|-----------:|
| 2 | 4 | 72.12 | 15 | 15 | 14,576 | 5,744 | 20,320 | 11,468,900 | 99.8228% | 0.388 | 157 | 5 |
| 2 | 8 | 68.59 | 14 | 14 | 15,040 | 5,744 | 20,784 | 11,468,900 | 99.8188% | 0.464 | 138 | 5 |
| 2 | 16 | 62.08 | 12 | 13 | 18,176 | 5,744 | 23,920 | 11,468,900 | 99.7914% | 0.380 | 114 | 5 |
| 2 | 32 | 60.21 | 10 | 12 | 21,184 | 5,744 | 26,928 | 11,468,900 | 99.7652% | 0.477 | 102 | 5 |
| 2 | 64 | 58.83 | 9 | 11 | 29,344 | 5,744 | 35,088 | 11,468,900 | 99.6941% | 0.411 | 88 | 5 |
| 4 | 4 | 69.01 | 9 | 9 | 14,136 | 5,744 | 19,880 | 11,468,900 | 99.8267% | 0.356 | 157 | 5 |
| 4 | 8 | 63.15 | 8 | 9 | 14,288 | 5,744 | 20,032 | 11,468,900 | 99.8253% | 0.382 | 139 | 5 |
| 4 | 16 | 59.80 | 7 | 8 | 15,008 | 5,744 | 20,752 | 11,468,900 | 99.8191% | 0.353 | 120 | 5 |
| 4 | 32 | 59.28 | 6 | 8 | 19,296 | 5,744 | 25,040 | 11,468,900 | 99.7817% | 0.386 | 104 | 5 |
| 4 | 64 | 57.73 | 5 | 7 | 25,504 | 5,744 | 31,248 | 11,468,900 | 99.7275% | 0.391 | 84 | 5 |
| 8 | 4 | 66.46 | 6 | 7 | 16,280 | 5,744 | 22,024 | 11,468,900 | 99.8080% | 0.355 | 190 | 5 |
| 8 | 8 | 62.50 | 5 | 7 | 16,120 | 5,744 | 21,864 | 11,468,900 | 99.8094% | 0.357 | 165 | 5 |
| **8** | **16** | **62.28** | **5** | **6** | **16,368** | **5,744** | **22,112** | **11,468,900** | **99.8072%** | **0.351** | **137** | **5** |
| 8 | 32 | 58.29 | 4 | 6 | 16,368 | 5,744 | 22,112 | 11,468,900 | 99.8072% | 0.339 | 137 | 5 |
| 8 | 64 | 61.15 | 4 | 6 | 21,168 | 5,744 | 26,912 | 11,468,900 | 99.7653% | 0.366 | 121 | 5 |
| 16 | 4 | 63.31 | 5 | 6 | 20,136 | 5,744 | 25,880 | 11,468,900 | 99.7743% | 0.356 | 232 | 5 |
| 16 | 8 | 65.22 | 5 | 6 | 20,136 | 5,744 | 25,880 | 11,468,900 | 99.7743% | 0.370 | 232 | 5 |
| 16 | 16 | 62.34 | 4 | 6 | 20,136 | 5,744 | 25,880 | 11,468,900 | 99.7743% | 0.380 | 232 | 5 |
| 16 | 32 | 61.09 | 4 | 6 | 22,816 | 5,744 | 28,560 | 11,468,900 | 99.7510% | 0.359 | 176 | 5 |
| 16 | 64 | 55.42 | 3 | 5 | 27,104 | 5,744 | 32,848 | 11,468,900 | 99.7136% | 0.356 | 104 | 5 |

**Rationale:** `bf=4, bucket=4` achieves the lowest `total_bytes` (`19,880 B`) but needs 9 rounds; `bf=16, bucket=64` achieves the fewest rounds (`5`) but increases `total_bytes` to `32,848 B`. `bf=8, bucket=16` hits the balanced knee: identical wire cost (`22,112 B`, `6` rounds, `137` nodes compared, `99.8072%` reduction) as `bf=8, bucket=32` (within `0.012 ms` run-to-run noise: `0.351 ms` vs `0.339 ms`) while keeping leaf buckets smaller for finer-grained reconciliation.

Sweep sanity checks (defaults `bf=8, bucket=16`):
- **Identical:** `root_matched=True`, `rounds=1`, `control_bytes=64`, `payload_bytes=0`, `elapsed_ms=0.001`
- **Bidirectional 5+5:** `rounds=6`, `control_bytes=29,296`, `payload_A->B=10,332 B` (9 states), `payload_B->A=10,332 B` (9 states), `elapsed_ms=0.177`, converged root `c8fd2e81aaa83b16...`

### Fleet Sync Demo Output

From `uv run python examples/merkle_fleet_sync_demo.py` (`bf=8, bucket=16, resolution_order=12, epoch_size_ms=5000`; 10,000 128-d `WorldState`s, 20 epochs):

| Scenario | Rounds | Control | Payload | Total | Full Sync | Reduction | States | Nodes Cmp | Buckets Tx | Sync Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) Identical | 1 | 64 B | 0 B | 64 B | — | — | 0 | 1 | 0 | — |
| (b) Unidirectional (5 moved, A → B) | 6 | 18,352 B | 5,749 B | 24,101 B | 11,528,875 B | 99.7910% | 5 | 137 | 5 | 0.615 ms |
| (c) Bidirectional A → B (3 moved + 2 added each, 1 conflict) | 6 | 18,496 B | 8,069 B | 26,565 B | 11,531,195 B | 99.7696% | 7 | 145 | 12 | 0.133 ms |
| (c) Bidirectional B → A (same shared traversal) | 6 | 18,496 B | 8,069 B | 26,565 B | 11,531,195 B | 99.7696% | 7 | 145 | 12 | 0.164 ms |

- **(a) Identical:** `root_matched=True`, root `06aae6a8ff6eeeb8b3650e6645d06a581f22a7d29a7712945a8a4687137f8503`.
- **(b) Unidirectional:** exact post-sync root match `4c38b9f170e573efc0d5215f...`.
- **(c) Bidirectional:** conflict `obj-000400` resolved deterministically to `robot_b` (`t=1700000000829`), final state counts `A=10,004`, `B=10,004`, exact root match `9f5f5feed6a9b16a22d85fbd18405a7ea70c07557f81b7e445f8924c6429855e`.

## Usage Examples

### Standalone `HilbertMerkleTree` + `sync_diff` + `apply_delta`

```python
from loci import HilbertMerkleTree, WorldState, apply_delta, sync_diff

base = [
    WorldState(x=0.1, y=0.2, z=0.3, timestamp_ms=1_700_000_000_000,
               vector=[0.1, 0.2, 0.3, 0.4], scene_id="room", id="obj-1"),
    WorldState(x=0.5, y=0.5, z=0.5, timestamp_ms=1_700_000_000_100,
               vector=[0.5, 0.6, 0.7, 0.8], scene_id="room", id="obj-2"),
]
# Peer A moved obj-2 to a new position and later timestamp
states_a = [
    base[0],
    WorldState(x=0.8, y=0.4, z=0.2, timestamp_ms=1_700_000_001_000,
               vector=[0.5, 0.6, 0.7, 0.8], scene_id="room", id="obj-2"),
]
states_b = list(base)

tree_a = HilbertMerkleTree.from_states(states_a)
tree_b = HilbertMerkleTree.from_states(states_b)

delta = sync_diff(tree_a, tree_b, direction="local_to_remote", include_removals=True)
print(
    f"rounds={delta.stats.rounds} total={delta.stats.total_bytes}B "
    f"reduction={delta.stats.bandwidth_reduction_pct:.2f}% "
    f"removed={delta.removed_ids}"
)

# Returns a new canonically sorted list[WorldState] without mutating states_b
merged_b = apply_delta(states_b, delta)
assert HilbertMerkleTree.from_states(merged_b).root_hash == tree_a.root_hash
```

### Bidirectional Fleet Convergence (`sync_bidirectional`)

```python
from loci import HilbertMerkleTree, WorldState, apply_delta, sync_bidirectional

shared = WorldState(x=0.2, y=0.2, z=0.2, timestamp_ms=1_700_000_000_000,
                    vector=[1.0, 0.0, 0.0, 0.0], scene_id="hall", id="shared")
only_a = WorldState(x=0.3, y=0.4, z=0.1, timestamp_ms=1_700_000_000_500,
                    vector=[0.0, 1.0, 0.0, 0.0], scene_id="hall", id="from-a")
only_b = WorldState(x=0.7, y=0.6, z=0.2, timestamp_ms=1_700_000_000_600,
                    vector=[0.0, 0.0, 1.0, 0.0], scene_id="hall", id="from-b")

states_a = [shared, only_a]
states_b = [shared, only_b]

delta_a_to_b, delta_b_to_a = sync_bidirectional(
    HilbertMerkleTree.from_states(states_a),
    HilbertMerkleTree.from_states(states_b),
)

states_a = apply_delta(states_a, delta_b_to_a)
states_b = apply_delta(states_b, delta_a_to_b)

assert (
    HilbertMerkleTree.from_states(states_a).root_hash
    == HilbertMerkleTree.from_states(states_b).root_hash
)
```

### `LocalLociClient` Integration

```python
from loci import LocalLociClient, WorldState

client_a = LocalLociClient(vector_size=4)
client_b = LocalLociClient(vector_size=4)

# Insert on robot A (insert() assigns a UUID) and sync to robot B
client_a.insert(WorldState(x=0.1, y=0.2, z=0.3, timestamp_ms=1_700_000_000_000,
                           vector=[0.1, 0.2, 0.3, 0.4], scene_id="aisle-1"))
initial_delta = client_a.sync_diff(client_b, direction="local_to_remote")
client_b.apply_delta(initial_delta)  # mutates client_b in place, preserving IDs
assert client_a.merkle_tree().root_hash == client_b.merkle_tree().root_hash

# Robot A records a new observation; compute delta against a pre-built tree
client_a.insert(WorldState(x=0.8, y=0.7, z=0.3, timestamp_ms=1_700_000_006_000,
                           vector=[0.5, 0.4, 0.3, 0.2], scene_id="aisle-1"))
delta = client_a.sync_diff(client_b.merkle_tree(), direction="local_to_remote",
                           include_removals=True)
changed = client_b.apply_delta(delta)
assert changed == 1
assert client_a.merkle_tree().root_hash == client_b.merkle_tree().root_hash
assert client_b.apply_delta(delta) == 0  # idempotent
```
