"""Observe raw images and recall by text against LOCI clients and gates."""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from loci.encoders.base import VisualEncoder, as_embedding_list
from loci.schema import WorldState

XYZ = Sequence[float]
Timestamp = int | float | datetime | None
_SECONDS_VS_MS_CUTOFF = 1e11


def _as_xyz(xyz: XYZ) -> tuple[float, float, float]:
    if len(xyz) != 3:
        raise ValueError(f"xyz must have length 3, got {len(xyz)}")
    return (float(xyz[0]), float(xyz[1]), float(xyz[2]))


def _as_timestamp_ms(t: Timestamp) -> int:
    if t is None:
        return int(time.time() * 1000)
    if isinstance(t, datetime):
        return int(t.timestamp() * 1000)
    if isinstance(t, bool) or not isinstance(t, (int, float)):
        raise ValueError(f"t must be a timestamp, datetime, or None, got {type(t)!r}")
    value = float(t)
    if value < 0:
        raise ValueError(f"t must be a non-negative timestamp, got {t}")
    if value < _SECONDS_VS_MS_CUTOFF:
        value *= 1000.0
    return int(value)


def _require_encoder(encoder: VisualEncoder | None) -> VisualEncoder:
    if encoder is None:
        raise ValueError(
            "encoder is required; pass encoder=... or construct Loci(encoder=SigLIPEncoder())"
        )
    return encoder


def encode_text_query(encoder: VisualEncoder, query: str) -> list[float]:
    """Encode *query* with an open-vocabulary encoder."""
    encode_text = getattr(encoder, "encode_text", None)
    if not callable(encode_text):
        raise TypeError(
            f"encoder {getattr(encoder, 'name', type(encoder).__name__)!r} does not "
            "support encode_text; use SigLIPEncoder / OpenCLIPEncoder for recall_text()"
        )
    try:
        encoded = encode_text(query)
    except NotImplementedError as exc:
        raise TypeError(
            f"encoder {getattr(encoder, 'name', type(encoder).__name__)!r} does not "
            "support encode_text; use SigLIPEncoder / OpenCLIPEncoder for recall_text()"
        ) from exc
    return as_embedding_list(encoded)


def world_state_from_image(
    encoder: VisualEncoder,
    xyz: XYZ,
    image: Any,
    t: Timestamp = None,
    metadata: dict[str, Any] | None = None,
    *,
    scene_id: str = "",
    confidence: float = 1.0,
    scale_level: str = "frame",
) -> WorldState:
    """Encode *image* and pack a :class:`~loci.schema.WorldState`."""
    x, y, z = _as_xyz(xyz)
    payload = dict(metadata) if metadata is not None else {}
    payload.setdefault("encoder", encoder.name)
    vector = as_embedding_list(encoder.encode_image(image))
    if len(vector) != encoder.dim:
        raise ValueError(f"encoder returned dim {len(vector)}, expected {encoder.dim}")
    return WorldState(
        x=x,
        y=y,
        z=z,
        timestamp_ms=_as_timestamp_ms(t),
        vector=vector,
        scene_id=scene_id,
        scale_level=scale_level,
        confidence=confidence,
        metadata=payload,
    )


def observe_image(
    memory: Any,
    xyz: XYZ,
    image: Any,
    t: Timestamp = None,
    metadata: dict[str, Any] | None = None,
    *,
    encoder: VisualEncoder | None = None,
    scene_id: str | None = None,
    confidence: float = 1.0,
) -> Any:
    """Encode *image* and store it on a LOCI client, SDK, anchors, or VLM gate.

    ``Loci.observe_image`` is preferred for new code. This helper accepts:

    - :class:`~loci.sdk.Loci`
    - :class:`~loci.local_client.LocalLociClient` / :class:`~loci.client.LociClient`
    - :class:`~loci.temporal.anchors.AnchorMemory`
    - :class:`~loci.vlm_wakeup.NoveltyVLMGate`
    """
    encoder = _require_encoder(encoder if encoder is not None else getattr(memory, "encoder", None))

    # Loci SDK keeps world-bounds mapping inside observe().
    if hasattr(memory, "observe") and hasattr(memory, "recall") and not hasattr(memory, "insert"):
        return memory.observe_image(
            xyz,
            image,
            t=t,
            metadata=metadata,
            encoder=encoder,
            scene_id=scene_id,
            confidence=confidence,
        )

    if _is_vlm_gate(memory):
        gate_t = 0 if t is None else t
        return observe_gate_image(memory, image, xyz, gate_t, encoder=encoder, metadata=metadata)

    state = world_state_from_image(
        encoder,
        xyz,
        image,
        t=t,
        metadata=metadata,
        scene_id="" if scene_id is None else scene_id,
        confidence=confidence,
    )
    if hasattr(memory, "insert"):
        if hasattr(memory, "observe_image"):
            return memory.observe_image(
                xyz,
                image,
                t=t,
                metadata=metadata,
                encoder=encoder,
                scene_id="" if scene_id is None else scene_id,
                confidence=confidence,
            )
        return memory.insert(state)
    if hasattr(memory, "observe") and _is_anchor_memory(memory):
        return memory.observe(state)
    raise TypeError(
        "observe_image() expects Loci, LocalLociClient, LociClient, AnchorMemory, or NoveltyVLMGate"
    )


def recall_text(
    memory: Any,
    query: str,
    *,
    encoder: VisualEncoder | None = None,
    xyz: XYZ | None = None,
    radius: float | None = None,
    spatial_bounds: dict[str, float] | None = None,
    time_window_ms: tuple[int, int] | None = None,
    limit: int = 10,
    scene_id: str | None = None,
) -> list[WorldState]:
    """Embed *query* and recall matching world states from *memory*."""
    encoder = _require_encoder(encoder if encoder is not None else getattr(memory, "encoder", None))
    vector = encode_text_query(encoder, query)

    if hasattr(memory, "recall") and hasattr(memory, "observe") and not hasattr(memory, "insert"):
        kwargs: dict[str, Any] = {"embedding": vector, "limit": limit}
        if scene_id is not None:
            kwargs["scene_id"] = scene_id
        if radius is not None:
            kwargs["radius"] = radius
        if time_window_ms is not None:
            kwargs["time_window"] = time_window_ms
        return list(memory.recall(xyz, **kwargs))

    if hasattr(memory, "recall_text"):
        return list(
            memory.recall_text(
                query,
                encoder=encoder,
                spatial_bounds=spatial_bounds,
                time_window_ms=time_window_ms,
                limit=limit,
                scene_id=scene_id,
            )
        )

    extra = {"scene_id": scene_id} if scene_id is not None else None
    query_kwargs: dict[str, Any] = {
        "vector": vector,
        "spatial_bounds": spatial_bounds,
        "time_window_ms": time_window_ms,
        "limit": limit,
    }
    query_scored = getattr(memory, "query_scored", None)
    query_plain = getattr(memory, "query", None)
    if callable(query_scored):
        if extra is not None:
            query_kwargs["_extra_payload_filter"] = extra
        hits = query_scored(**query_kwargs)
    elif callable(query_plain):
        hits = query_plain(**query_kwargs)
    else:
        raise TypeError("recall_text() expects Loci, LocalLociClient, or LociClient")
    states = [item.state if hasattr(item, "state") else item for item in hits]
    if scene_id is not None:
        states = [state for state in states if state.scene_id == scene_id]
    return states[:limit]


def observe_gate_image(
    gate: Any,
    image: Any,
    xyz: XYZ,
    t: Any,
    *,
    encoder: VisualEncoder,
    metadata: dict[str, Any] | None = None,
    roi: Any | None = None,
) -> Any:
    """Encode *image* and forward it to :meth:`NoveltyVLMGate.observe`."""
    embedding = as_embedding_list(encoder.encode_image(image))
    payload = dict(metadata) if metadata is not None else {}
    payload.setdefault("encoder", encoder.name)
    return gate.observe(image, xyz, t, embedding, roi=roi, metadata=payload)


def observe_anchor_image(
    memory: Any,
    xyz: XYZ,
    image: Any,
    t: Timestamp = None,
    metadata: dict[str, Any] | None = None,
    *,
    encoder: VisualEncoder,
    scene_id: str = "",
    now_ms: int | None = None,
) -> Any:
    """Encode *image* and ingest it into :class:`AnchorMemory`."""
    state = world_state_from_image(encoder, xyz, image, t=t, metadata=metadata, scene_id=scene_id)
    return memory.observe(state, now_ms=now_ms)


def _is_vlm_gate(memory: Any) -> bool:
    return type(memory).__name__ == "NoveltyVLMGate" or (
        hasattr(memory, "observe") and hasattr(memory, "stats") and hasattr(memory, "reset_stats")
    )


def _is_anchor_memory(memory: Any) -> bool:
    return type(memory).__name__ == "AnchorMemory" or (
        hasattr(memory, "observe") and hasattr(memory, "consolidate") and hasattr(memory, "policy")
    )
