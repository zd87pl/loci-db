# RFC-0002: Expandable World Bounds via Coordinate-Frame Generations

**Status:** Proposed
**Date:** 2026-12-23
**Scope:** Let a memory widen its `world_bounds` in any direction without rewriting stored points.

---

## 1. Problem

`world_bounds` is set once, when `Loci` is constructed. Every write is
normalised against it:

- `Loci._to_store_xyz` maps world coordinates into `[0, 1]` per axis, and
  `_normalize_axis` raises `ValueError` for a point outside the bounds
  (`loci/sdk.py`).
- `LocalLociClient.insert` encodes the `hilbert_r*` ids from those normalised
  `x`/`y`/`z` and the epoch-relative time (`loci/local_client.py`).

Both the stored coordinates and the Hilbert ids therefore depend on the bounds
in force at write time. A robot that leaves the mapped area cannot record what it
sees. The only remedy today is to build a new memory with wider bounds and
re-insert every point, using the `xyz_world` metadata that `Loci.observe` stores
when bounds are set. That costs a full pass over the store, changes every point
id and blocks writes while it runs.

## 2. Goals and non-goals

**Goals**

- Widen the bounds in any direction, by any factor, at any time.
- Never rewrite or re-index a stored point.
- Keep the Hilbert curve, its resolutions, the `MatchAny` cover filter and the
  exact `x`/`y`/`z` post-check unchanged.
- Return the same results a full re-insert into the wider bounds would return.

**Non-goals**

- Replacing the Hilbert curve (Morton, spiral and Gilbert are compared in §6).
- Switching to fixed-scale coordinates, such as integer cells of a set size.
- Shrinking bounds.

## 3. Proposal

The idea: instead of mapping stored points into a new frame, map each query into
the frame every point was written in.

### 3.1 Generations

A **generation** is a pair `(gen, world_bounds)`. Generation `0` is the bounds
the memory was created with. Each expansion appends a generation whose bounds
contain the previous ones. Converting between a generation's `[0, 1]` frame and
world coordinates is a per-axis affine map (offset and scale), so converting
between any two generations is too.

Generations are kept in a small registry owned by the client and persisted with
the store: a collection-level record for Qdrant and a field of the in-memory
store's metadata.

### 3.2 Writes

- Every new record gets an integer `gen` payload field set to the newest
  generation, indexed like `scene_id`.
- Coordinates and `hilbert_r*` ids are computed exactly as today, against that
  generation's bounds.
- Records without `gen`, written before this change, are read as generation `0`.
- Expanding the bounds only appends a registry entry; no stored record changes.

### 3.3 Queries

Today `LocalLociClient.query_scored` runs one search over the data collection
and one over the summary collection, then merges them before the exact
post-check. Generations extend that same fan-out. For each generation `g`:

1. Map the query box from world coordinates into `g`'s frame.
2. Clip the box to `[0, 1]`. If nothing is left, skip `g`: it holds no point
   inside the query.
3. Build the Hilbert cover with the existing `_hilbert_cover` and
   `HilbertIndex.query_buckets` (`loci/local_client.py`,
   `loci/spatial/hilbert.py`).
4. Filter `gen = g AND hilbert_rN ∈ cover AND` the exact `x`/`y`/`z` ranges in
   `g`'s frame, together with the time, scene and confidence conditions that
   apply today.

The per-generation candidates are merged and then go through the existing
post-check, decay re-rank and top-k. Because the Hilbert ids are matched by set
membership rather than by ranges, a cover built in one frame never has to line
up with another frame's grid.

### 3.4 Reads

`Loci._state_xyz` already converts a result back to world coordinates, using
`xyz_world` when present and `world_bounds` otherwise (`loci/sdk.py`). It looks
up the result's generation instead of the single `world_bounds`. Distances,
radii and the novelty search radius are then computed in world units as now.
Novelty scores do not depend on the frame.

## 4. Worked example

A memory starts with a 10 × 8 × 3 m room:

- Generation `0`: `x ∈ [0, 10]`, `y ∈ [0, 8]`, `z ∈ [0, 3]`.
- A mug observed at world `(9.5, 4.0, 1.0)` is stored as `(0.95, 0.5, 0.333)`
  with `gen = 0`.

The robot then maps the corridor on both sides and the bounds widen:

- Generation `1`: `x ∈ [-5, 20]`, `y ∈ [0, 8]`, `z ∈ [0, 3]`.
- The mug's record is unchanged.

A query at world `(10.5, 4.0, 1.0)` with radius 1 m covers world
`x ∈ [9.5, 11.5]`, `y ∈ [3, 5]`, `z ∈ [0, 2]`:

| Generation | Box in that frame (x) | After clipping | Searched? |
|---|---|---|---|
| 0 | `[0.95, 1.15]` | `[0.95, 1.0]` | yes, and finds the mug |
| 1 | `[0.58, 0.66]` | unchanged | yes, for points written after the expansion |

The mug is 1.0 m from the query point, so the exact post-check keeps it, exactly
as after a full re-insert into generation `1`.

## 5. Costs and trade-offs

- **Query fan-out.** One filtered search per generation that overlaps the query
  box. Generations that do not overlap are skipped before any search runs. With
  a handful of expansions this is a few small searches instead of one.
- **Coarser grids in newer generations.** Every generation has the same number
  of cells per axis, so wider bounds mean larger cells. In the example, an
  `r12` cell grows from about 2.4 mm to 6.1 mm along `x` (10 m vs 25 m over
  4 095 steps). Results stay correct because of the exact post-check, but the
  cover lets through more out-of-box candidates.
- **Optional compaction.** When a memory accumulates many generations, a
  background job can re-insert old generations into the newest one and delete
  the originals. This is the re-insert of today, but it is optional, can run
  incrementally and never blocks writes.
- **Summaries.** The summary collection has no Hilbert payload and is filtered
  by exact ranges only, so it needs the per-generation coordinate mapping but no
  cover.
- **Ids are stable.** No record is rewritten, so ids and the causal links
  (`prev_state_id`, `next_state_id`) survive an expansion.

## 6. Alternatives considered

| Alternative | Why not chosen |
|---|---|
| Full re-insert into wider bounds | A pass over the whole store, new ids, writes blocked while it runs. |
| Hilbert growth by 4 levels | Old ids survive only when each axis grows 16× (the sub-curve's rotation repeats every 4 levels in 4D), only towards the positive corner, and only with fixed-scale coordinates. |
| Morton curve with zigzag coordinates | Old ids survive every doubling in any direction, but this needs fixed-scale coordinates and a one-off re-index from Hilbert. |
| Spiral curve | Grows outward naturally, but has no practical, fast encoding beyond 2D. |
| Gilbert curve | Supports arbitrary box sizes, but the curve depends on the size, so resizing renumbers every cell. |
| Spatial tiling (one index per area) | Also avoids re-indexing, but every query near a tile edge must fan out across tiles, and the tile layout has to be designed up front. Generations need no layout. |

## 7. Open questions and validation plan

- **Generation limit.** How many generations before compaction is advised or
  automatic, judged by fan-out cost measured on real stores.
- **Qdrant filter shape.** One `should` over generations in a single search, or
  one search per generation. Measure both.
- **Other surfaces.** The cloud transport and the MCP tools must read the
  registry, and `Loci.recall` and novelty must accept points outside generation
  `0`.
- **API.** A method such as `Loci.expand_world_bounds(new_bounds)` that appends
  a generation and validates that the new bounds contain the previous ones.

Tests to add:

- Recall and novelty over a multi-generation memory match a memory with the same
  points re-inserted into the final bounds.
- Queries that straddle a generation boundary return points from every
  overlapping generation.
- Records without `gen` behave as generation `0`.
- A benchmark of query latency against the number of overlapping generations.
