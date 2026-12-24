# Closed-loop spatial memory self-grading

A robot that already holds a LOCI prior can grade that prior on later
passes through the same space **without offline human labels**. Three
online signals are enough:

1. **Quiet-pass / wake-up ratio (efficiency).** Across repeat visits to
   the same room or zone, a good spatial-memory prior should wake the
   VLM less often on unchanged scenes.
2. **Expectation-violation / stale-retrieval rate (accuracy).** When the
   agent queries memory (`where("mug")`), acts on the returned locus,
   and finds the object missing, moved, or in a different state, that
   mismatch is an automatic negative label.
3. **Forced-probe silent-miss rate (coverage).** After too many quiet
   passes, TTL expiry, or a confidence-floor drop, the grader forces a
   probe even if the scene still looks familiar. Each probe is scored
   against the stored prior so a silent move or change is caught even
   when nobody called `where()`.

`SpatialMemoryGrader` records those signals, feeds violations and probe
misses back into novelty-gate calibration and confidence decay, and
writes a targeted memory update plus `diff()` so the stale prior is
repaired.

## Quick start

```python
from loci import Loci, NoveltyVLMGate, SpatialMemoryGrader

memory = Loci(vector_size=8)
gate = NoveltyVLMGate(client=memory.client, vector_size=8)
grader = SpatialMemoryGrader(memory, gate=gate)

# Repeat passes through an unchanged kitchen.
grader.observe_pass((0.22, 0.30, 0.45), t=1_000, embedding=mug, zone="kitchen",
                    metadata={"label": "mug"})
grader.observe_pass((0.22, 0.30, 0.45), t=2_000, embedding=mug, zone="kitchen",
                    metadata={"label": "mug"})
print(grader.report().quiet_pass_ratio)          # rises as wake-ups drop

# Act on a retrieval, then grade the outcome.
hit = grader.where("mug", t=3_000)
result = grader.verify(
    "mug",
    observed_xyz=(0.74, 0.62, 0.45),              # mug was not at the desk
    observed_present=True,
    t=4_000,
    embedding=mug,
    zone="kitchen",
)
if result.violation:
    print(result.violation.reason, result.diff)

# A safety probe can also catch a silent move with no where() query.
probe = grader.observe_pass(
    (0.22, 0.30, 0.45), t=5_000, embedding=mug, zone="kitchen",
    metadata={"label": "mug"},
    observed_xyz=(0.74, 0.62, 0.45),
)
if probe.probe and probe.probe.miss:
    print(probe.probe.miss.reason, grader.report().probe_miss_rate)
```

`Loci.where(label)` is the SDK lookup used by the grader. Existing
`observe` / `novelty` / `recall` callers are unchanged.

## Safety floor

Self-grading must not hide rarely touched objects or walkway hazards:

- Confidence still decays with a half-life, and priors older than
  `memory_ttl_ms` cannot keep a zone quiet.
- The novelty-gate trigger is clamped to
  `[min_novelty_floor, max_trigger_threshold]` with
  `max_trigger_threshold < 1`. Repeat quiet passes cannot drive the
  gate to zero or to "never wake".
- After `max_quiet_passes` quiet visits, the grader forces a safety
  probe wake-up even if the scene looks familiar.
- Forced probes (`safety_probe`, `ttl_expired`, `confidence_floor`,
  `novelty_floor`) are scored against the stored prior. A clean probe
  restores zone confidence. A silent miss lowers the trigger toward the
  floor, penalises zone confidence, and repairs memory.
- A violation or probe miss can lower the trigger toward the floor so a
  stale prior wakes the VLM sooner; it cannot drop the threshold through
  the floor.

## Telemetry

`grader.report()` exposes:

| Field | Meaning |
|:--|:--|
| `quiet_pass_ratio` | Quiet graded passes / (quiet + wake-ups), global and per zone |
| `wakeup_ratio` | Complement of the quiet-pass ratio |
| `expectation_violation_rate` | Violations / retrievals |
| `forced_probes` / `probe_miss_rate` | Forced probes run, and silent misses / probes |
| `violations` | Expected locus/state versus observed reality |
| `probe_misses` | Silent changes caught by a forced probe |
| `trigger_threshold` | Currently calibrated novelty-gate threshold |
| `min_novelty_floor` / `max_trigger_threshold` | Safety clamps |

See [`tests/test_self_grade.py`](../tests/test_self_grade.py) for the
repeat-pass, stale-retrieval, forced-probe, and safety-floor scenarios.
