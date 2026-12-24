# Novelty-Triggered Jev System-1 Gate

`NoveltyVLMGate` wakes a heavy vision-language model when LOCI detects spatial novelty. Many robotics and physical-AI stacks, especially deterministic-safety controllers, need a faster typed decision instead of free-form VLM text. `NoveltyJevGate` keeps the same sub-millisecond Hilbert novelty check on the edge, then queries a **Jev** System-1 endpoint with typed primitives (`Choice`, `Noul`, `Score`, `Box`) and returns calibrated probabilities plus a hard `act` / `ignore` / `escalate` route.

The gate runs in-process on `LocalLociClient`. The default HTTP transport is stdlib `urllib`. Inject a custom client or callable for `typesafe_sdk.TypeSafeClient`, `jevany.JevClient`, local `SimpleJev`, or an offline stub.

## Architecture

```mermaid
flowchart TD
    IN["Incoming observation<br/>(frame, xyz, t, embedding)"] --> NOV["NoveltyVLMGate<br/>Hilbert lookup + novelty"]
    NOV --> Q{"novelty wakeup?"}
    Q -- no --> QUIET["JevGateDecision<br/>route=quiet, jev_called=False"]
    Q -- yes --> PACK["Package prior recall +<br/>current observation<br/>(+ optional SpatialDiffResult)"]
    PACK --> JEV["POST {base}/v1/systemone<br/>Choice / Noul / Score / Box"]
    JEV --> ROUTE["Hard thresholds on<br/>probability / confidence / score"]
    ROUTE --> OUT["act / ignore / escalate"]
```

Quiet passes never touch the network. Triggered frames send the prior recalled spatial state and the current observation (text, JSON, optional image) as Jev `state`.

## Quick start

`NoveltyJevGate` and its dataclasses are lazily exported from the top-level `loci` package:

```python
from loci import Choice, MockJevClient, Noul, NoveltyJevGate, Score

gate = NoveltyJevGate(
    jev_client=MockJevClient(),  # omit to use TYPESAFE_* env vars
    questions={
        "route": Choice(
            instructions="Choose the robot routing action.",
            criteria={
                "act": "The change is real; act now.",
                "ignore": "Noise or lighting; do nothing.",
                "escalate": "Ambiguous or safety-critical; review.",
            },
        ),
        "actionable": Noul(instructions="Is this a real, actionable event?"),
        "severity": Score(
            instructions="How severe is the change?",
            criteria=["negligible", "minor", "moderate", "severe"],
        ),
    },
    trigger_threshold=0.25,
    vector_size=8,
)

decision = gate.observe(
    frame="mug on desk",
    xyz=(0.25, 0.30, 0.55),
    t=1_000,
    embedding=mug_embedding,
    observation={"label": "mug"},
)
if decision.jev_called:
    print(decision.route, decision.answers["route"].probabilities)
```

Offline / mock mode needs no API key. Live mode reads:

| Variable | Role |
|:--|:--|
| `TYPESAFE_API_KEY` | Optional `Authorization: Bearer …` (omit for local `SimpleJev` / `JevAny`) |
| `TYPESAFE_BASE_URL` | Host root or full endpoint. Default `https://api.typesafe.ai` |
| `TYPESAFE_DEFAULT_MODEL` | Model id. Default `jev-latest` |

The client POSTs `{base_url}/v1/systemone`. A `base_url` that already ends in `/v1` or `/v1/systemone` is accepted. `SimpleJev` can also use `path="/v1/classifier"`.

## Wire protocol

Request JSON:

```json
{"state": {"prior": [], "observation": {}}, "model": "jev-latest", "questions": {"route": {"type": "choice", "instructions": "...", "criteria": {"act": "...", "ignore": "...", "escalate": "..."}}}}
```

| Primitive | Request | Response |
|:--|:--|:--|
| `Choice` | `type`, `instructions`, `criteria` map | `choice`, `probabilities`, `confidence` |
| `Noul` | `type`, `instructions`, optional `criteria.true/false` | `noul` = P(true) in `[0, 1]` (no separate confidence) |
| `Score` | `type`, `instructions`, 2–10 ordered `criteria` | `score`, `legend`, `probabilities`, `confidence` |
| `Box` | `type`, `instructions` | edges `top/bottom/left/right` + `confidence` (nested `box` or flat). Sends `TypeSafe-Danger-Zone-Images: true` when an image or Box question is present. |

Response JSON: `{"model": "...", "answers": {"<name>": {...}}}`.

## Routing

`RoutingPolicy` turns typed answers into a deterministic route:

1. If the `route` `Choice` is present and `confidence < min_confidence` (default `0.55`), **escalate**.
2. Else if `P(act) >= act_probability` (default `0.70`) and `act` is the mode, **act**.
3. Else if `P(ignore) >= ignore_probability` (default `0.70`), **ignore**.
4. Else **escalate**.
5. A `Noul` `actionable` probability can override a weak `act`, and a `Score` at or above `score_escalate_threshold` (default `2.5` on the default 4-level scale) forces **escalate**.

Quiet novelty passes return `route="quiet"` so callers can tell “never asked Jev” from “Jev said ignore”.

When `NoveltyJevGate` is constructed with a [`FleetMemory`](fleet_memory.md), a wakeup first looks up the current spatial-delta signature. A clean match reuses the stored route with `jev_called=False`. An unexplained secondary delta (compound anomaly) bypasses reuse and still calls Jev.

## Custom clients

```python
gate = NoveltyJevGate(jev_client=my_callable)          # payload dict -> response dict
gate = NoveltyJevGate(jev_client=typesafe_client)      # .system_one(...)
gate = NoveltyJevGate(jev_client=JevClient(base_url="http://127.0.0.1:8008"))
```

## Runnable demo

[`examples/jev_gate_demo.py`](../examples/jev_gate_demo.py) seeds a desk view, repeats it (quiet, no Jev call), then wakes Jev on a mug, a lighting flicker, and an ambiguous hazard. Default mode is offline mock. `--live` or `TYPESAFE_*` env vars target a real endpoint.

```bash
python examples/jev_gate_demo.py
python examples/jev_gate_demo.py --json
python examples/jev_gate_demo.py --box
TYPESAFE_BASE_URL=http://127.0.0.1:8008 python examples/jev_gate_demo.py --live
```

The demo uses an identity JEPA-style `predictor_fn`. Swap in a V-JEPA 2 predictor when you have one; novelty scoring stays inside LOCI.

## See also

- [`loci/jev_wakeup.py`](../loci/jev_wakeup.py) — gate, primitives, HTTP client
- [`loci/vlm_wakeup.py`](../loci/vlm_wakeup.py) — novelty state machine reused by this gate
- [`docs/vlm_wakeup.md`](vlm_wakeup.md) — VLM wakeup gate
- [`tests/test_jev_wakeup.py`](../tests/test_jev_wakeup.py) — unit tests
- [TypeSafe System One API](https://docs.typesafe.ai/api/system-one)
