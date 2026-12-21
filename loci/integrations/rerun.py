"""Rerun Viewer bridge and offline ``.rrd`` importer for LOCI.

Stream 4D spatial memory, novelty scores, VLM-gate decisions, anchor snapshots,
and scene diffs into Rerun Viewer, or ingest an existing ``.rrd`` recording
with ``loci replay``.

``rerun-sdk`` is optional. Importing this module never imports ``rerun``;
constructing :class:`RerunBridge` without an injected recorder, or reading a
real ``.rrd`` without a frame extractor, raises :class:`ImportError` with
``pip install "loci-stdb[rerun]"``.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loci.local_client import LocalLociClient, _payload_to_state
from loci.retrieval.predict import PredictRetrieveResult
from loci.schema import WorldState
from loci.sdk import DEFAULT_NOVELTY_THRESHOLD, Loci, NoveltyResult
from loci.temporal.anchors import AnchorMemory, SpatialAnchor
from loci.temporal.diff import SpatialDiffResult

INSTALL_HINT = 'Rerun integration requires rerun-sdk. Install with: pip install "loci-stdb[rerun]"'

DEFAULT_ENTITY_PREFIX = "loci"
_DEFAULT_VECTOR_SIZE = 16
_RELOCATION_RADIUS = 0.08
_JSON_FRAME_KEYS = ("frames", "observations", "records")

FrameExtractor = Callable[[Path], Sequence["RrdFrame"]]


def require_rerun() -> Any:
    """Import and return the ``rerun`` module, or raise a clear install hint."""
    try:
        import rerun as rr
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return rr


def _as_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _clamp01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _label_of(state: WorldState) -> str:
    label = state.metadata.get("label")
    if isinstance(label, str) and label:
        return label
    if state.scene_id:
        return state.scene_id
    return state.id or "observation"


def _position_embedding(
    x: float, y: float, z: float, dim: int = _DEFAULT_VECTOR_SIZE
) -> list[float]:
    """Deterministic fallback embedding derived from a 3D position."""
    vector = [0.0] * dim
    vector[0] = x
    vector[1] = y
    vector[2] = z
    if dim > 3:
        vector[3] = 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        vector[0] = 1.0
        return vector
    return [v / norm for v in vector]


def _normalize_xyz(
    xyz: tuple[float, float, float],
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None,
) -> tuple[float, float, float]:
    x, y, z = xyz
    if bounds is None:
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= z <= 1.0:
            return (x, y, z)
        return (_clamp01(x), _clamp01(y), _clamp01(z))
    mapped: list[float] = []
    for value, (lo, hi) in zip((x, y, z), bounds, strict=True):
        span = hi - lo
        mapped.append(_clamp01((value - lo) / span if span else 0.0))
    return (mapped[0], mapped[1], mapped[2])


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


# ---------------------------------------------------------------------------
# Recording frames
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RrdFrame:
    """One spatiotemporal sample extracted from a recording."""

    timestamp_ms: int
    frame: int
    xyz: tuple[float, float, float]
    vector: list[float]
    entity_path: str = ""
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplaySummary:
    """Outcome of ingesting a recording into LOCI."""

    path: str
    frames_ingested: int
    novelty_spikes: list[dict[str, Any]]
    relocations: list[dict[str, Any]]
    elapsed_ms: float
    output_path: str | None = None
    scene_id: str = "rerun"

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "frames_ingested": self.frames_ingested,
            "novelty_spikes": list(self.novelty_spikes),
            "relocations": list(self.relocations),
            "elapsed_ms": self.elapsed_ms,
            "output_path": self.output_path,
            "scene_id": self.scene_id,
            "novelty_spike_count": len(self.novelty_spikes),
            "relocation_count": len(self.relocations),
        }


def _frame_from_mapping(raw: Mapping[str, Any], index: int) -> RrdFrame:
    xyz_raw = raw.get("xyz") or raw.get("position") or raw.get("positions")
    if isinstance(xyz_raw, Sequence) and xyz_raw and isinstance(xyz_raw[0], Sequence):
        xyz_raw = xyz_raw[0]
    if not isinstance(xyz_raw, Sequence) or len(xyz_raw) < 3:
        raise ValueError(f"frame {index} is missing a length-3 xyz position")
    xyz = (
        _finite_float(xyz_raw[0]),
        _finite_float(xyz_raw[1]),
        _finite_float(xyz_raw[2]),
    )
    vector_raw = raw.get("vector") or raw.get("embedding")
    if isinstance(vector_raw, Sequence) and vector_raw and not isinstance(vector_raw, (str, bytes)):
        vector = [_finite_float(v) for v in vector_raw]
    else:
        vector = _position_embedding(*xyz)
    timestamp = raw.get("timestamp_ms", raw.get("t", index))
    timestamp_ms = int(_finite_float(timestamp, float(index)))
    if timestamp_ms < 0:
        timestamp_ms = 0
    frame_idx = int(_finite_float(raw.get("frame", index), float(index)))
    label = str(raw.get("label") or raw.get("scene_id") or "")
    metadata = dict(raw.get("metadata") or {})
    if label and "label" not in metadata:
        metadata["label"] = label
    entity_path = str(raw.get("entity_path") or raw.get("entity") or "")
    return RrdFrame(
        timestamp_ms=timestamp_ms,
        frame=frame_idx,
        xyz=xyz,
        vector=vector,
        entity_path=entity_path,
        label=label,
        metadata=metadata,
    )


def _load_json_frames(path: Path) -> list[RrdFrame] | None:
    """Parse a synthetic JSON recording used by tests and offline fixtures."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    stripped = text.lstrip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    rows: Any
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = None
        for key in _JSON_FRAME_KEYS:
            if key in payload:
                rows = payload[key]
                break
        if rows is None:
            return None
    else:
        return None
    if not isinstance(rows, list):
        raise ValueError(f"{path} JSON recording must contain a list of frames")
    return [_frame_from_mapping(row, idx) for idx, row in enumerate(rows) if isinstance(row, dict)]


def _column_name(column: Any) -> str:
    for attr in ("entity_path", "name"):
        value = getattr(column, attr, None)
        if callable(value):
            try:
                value = value()
            except TypeError:
                value = None
        if isinstance(value, str) and value:
            return value
    return str(column)


def _component_name(column: Any) -> str:
    value = getattr(column, "component_name", None)
    if callable(value):
        try:
            value = value()
        except TypeError:
            value = None
    return str(value) if value is not None else ""


def _iter_index_names(schema: Any) -> list[str]:
    names: list[str] = []
    index_columns = getattr(schema, "index_columns", None)
    columns = index_columns() if callable(index_columns) else index_columns
    if columns is None:
        try:
            columns = list(schema)
        except TypeError:
            columns = []
    for column in columns or []:
        name = _column_name(column)
        if name:
            names.append(name)
    return names


def _pick_timeline(schema: Any) -> str:
    names = _iter_index_names(schema)
    for candidate in ("timestamp_ms", "frame", "sim_time", "stable_time", "log_time"):
        if candidate in names:
            return candidate
    return names[0] if names else "log_time"


def _as_xyz_points(value: Any) -> list[tuple[float, float, float]]:
    if value is None:
        return []
    if hasattr(value, "as_py"):
        value = value.as_py()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Mapping):
        if all(k in value for k in ("x", "y", "z")):
            return [
                (
                    _finite_float(value["x"]),
                    _finite_float(value["y"]),
                    _finite_float(value["z"]),
                )
            ]
        return []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) >= 3 and all(isinstance(v, (int, float)) for v in value[:3]):
            return [(_finite_float(value[0]), _finite_float(value[1]), _finite_float(value[2]))]
        points: list[tuple[float, float, float]] = []
        for item in value:
            points.extend(_as_xyz_points(item))
        return points
    return []


def _row_timestamp_ms(row: Mapping[str, Any], timeline: str, index: int) -> int:
    raw = row.get(timeline, row.get("timestamp_ms", row.get("log_time", index)))
    if hasattr(raw, "as_py"):
        raw = raw.as_py()
    if hasattr(raw, "value"):
        raw = raw.value
    number = _finite_float(raw, float(index))
    # Nanosecond timestamps from Rerun temporal indexes.
    if number > 1e14:
        return int(number / 1_000_000)
    if number > 1e11:
        return int(number)
    if number > 1e9:
        return int(number * 1000)
    return max(0, int(number))


def _rows_from_view(view: Any) -> list[dict[str, Any]]:
    selected = view.select() if hasattr(view, "select") else view
    if hasattr(selected, "read_all"):
        table = selected.read_all()
        if hasattr(table, "to_pylist"):
            return list(table.to_pylist())
    if hasattr(selected, "to_pylist"):
        return list(selected.to_pylist())
    if hasattr(selected, "read_pandas"):
        frame = selected.read_pandas()
        return list(frame.to_dict(orient="records"))
    if isinstance(selected, Iterable) and not isinstance(selected, (str, bytes, Mapping)):
        rows: list[dict[str, Any]] = []
        for item in selected:
            if isinstance(item, Mapping):
                rows.append(dict(item))
        return rows
    raise ValueError("unable to read rows from the Rerun recording view")


def _entity_matches(entity_path: str, prefix: str | None) -> bool:
    if not prefix:
        return True
    cleaned = prefix.strip("/")
    path = entity_path.strip("/")
    return path == cleaned or path.startswith(cleaned + "/") or cleaned in path


def _extract_frames_from_rerun(path: Path, entity_prefix: str | None) -> list[RrdFrame]:
    rr = require_rerun()
    dataframe = getattr(rr, "dataframe", None)
    load_recording = getattr(dataframe, "load_recording", None) if dataframe is not None else None
    if not callable(load_recording):
        raise ImportError(INSTALL_HINT)

    recording = load_recording(str(path))
    schema = recording.schema() if hasattr(recording, "schema") else None
    timeline = _pick_timeline(schema) if schema is not None else "log_time"
    view = recording.view(index=timeline, contents="/**")
    rows = _rows_from_view(view)

    frames: list[RrdFrame] = []
    for index, row in enumerate(rows):
        timestamp_ms = _row_timestamp_ms(row, timeline, index)
        frame_idx = int(_finite_float(row.get("frame", index), float(index)))
        emitted = False
        for key, value in row.items():
            key_str = str(key)
            if key_str in {timeline, "log_time", "frame", "timestamp_ms", "row_id"}:
                continue
            # Column names often include the component suffix.
            if (
                entity_prefix
                and not _entity_matches(key_str, entity_prefix)
                and entity_prefix.strip("/") not in key_str
            ):
                continue
            points = _as_xyz_points(value)
            if not points:
                continue
            entity_path = key_str.split(":")[0]
            for point_i, xyz in enumerate(points):
                label = entity_path.rsplit("/", 1)[-1] or f"point_{point_i}"
                frames.append(
                    RrdFrame(
                        timestamp_ms=timestamp_ms,
                        frame=frame_idx,
                        xyz=xyz,
                        vector=_position_embedding(*xyz),
                        entity_path=entity_path,
                        label=label,
                        metadata={"label": label, "entity_path": entity_path},
                    )
                )
                emitted = True
        if not emitted:
            continue
    frames.sort(key=lambda item: (item.timestamp_ms, item.frame, item.entity_path))
    return frames


def extract_rrd_frames(
    path: str | Path,
    *,
    entity_prefix: str | None = None,
    frame_extractor: FrameExtractor | None = None,
    max_frames: int | None = None,
) -> list[RrdFrame]:
    """Extract spatiotemporal frames from an ``.rrd`` recording.

    Resolution order:
    1. Caller-supplied ``frame_extractor`` (tests / custom entity layouts).
    2. Synthetic JSON recordings (``.rrd`` files whose payload is JSON).
    3. ``rerun.dataframe.load_recording`` when ``rerun-sdk`` is installed.
    """
    recording_path = _as_path(path)
    if not recording_path.is_file():
        raise FileNotFoundError(f"recording not found: {recording_path}")

    if frame_extractor is not None:
        frames = list(frame_extractor(recording_path))
    else:
        json_frames = _load_json_frames(recording_path)
        if json_frames is not None:
            frames = json_frames
        else:
            frames = _extract_frames_from_rerun(recording_path, entity_prefix)

    if entity_prefix:
        frames = [
            frame
            for frame in frames
            if not frame.entity_path or _entity_matches(frame.entity_path, entity_prefix)
        ]
    if max_frames is not None:
        if max_frames < 0:
            raise ValueError(f"max_frames must be non-negative, got {max_frames}")
        frames = frames[:max_frames]
    return frames


# ---------------------------------------------------------------------------
# Rerun logging backend
# ---------------------------------------------------------------------------


class _ModuleBackend:
    """Adapter that logs through the live ``rerun`` module."""

    def __init__(self, rr: Any) -> None:
        self._rr = rr

    def set_time(self, *, timestamp_ms: int, frame: int | None) -> None:
        rr = self._rr
        seconds = timestamp_ms / 1000.0
        if hasattr(rr, "set_time_seconds"):
            rr.set_time_seconds("timestamp_ms", seconds)
        elif hasattr(rr, "set_time"):
            try:
                rr.set_time("timestamp_ms", duration=seconds)
            except TypeError:
                rr.set_time("timestamp_ms", timestamp=seconds)
        if frame is None:
            return
        if hasattr(rr, "set_time_sequence"):
            rr.set_time_sequence("frame", int(frame))
        elif hasattr(rr, "set_time"):
            rr.set_time("frame", sequence=int(frame))

    def log_points(
        self,
        entity_path: str,
        positions: Sequence[Sequence[float]],
        *,
        labels: Sequence[str] | None = None,
        colors: Sequence[Sequence[int]] | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if labels is not None:
            kwargs["labels"] = list(labels)
        if colors is not None:
            kwargs["colors"] = list(colors)
        self._rr.log(entity_path, self._rr.Points3D(list(positions), **kwargs))

    def log_line_strip(self, entity_path: str, positions: Sequence[Sequence[float]]) -> None:
        self._rr.log(entity_path, self._rr.LineStrips3D([list(positions)]))

    def log_scalar(self, entity_path: str, value: float) -> None:
        rr = self._rr
        scalar_cls = getattr(rr, "Scalars", None) or getattr(rr, "Scalar", None)
        if scalar_cls is None:
            raise RuntimeError("rerun SDK is missing Scalar/Scalars")
        self._rr.log(entity_path, scalar_cls(float(value)))

    def log_text(self, entity_path: str, text: str) -> None:
        text_cls = getattr(self._rr, "TextLog", None)
        if text_cls is None:
            self.log_scalar(entity_path, 1.0 if text else 0.0)
            return
        self._rr.log(entity_path, text_cls(text))


class RerunBridge:
    """Stream LOCI memory events into Rerun Viewer.

    Args:
        application_id: Rerun application id passed to ``rr.init``.
        spawn: Spawn a Rerun Viewer (``rr.init(..., spawn=True)``).
        connect_grpc: Connect to a running viewer. ``True`` uses the default
            address; a string is forwarded as the viewer URL / ``host:port``.
        save_path: Optional ``.rrd`` path passed to ``rr.save``.
        recorder: Injected backend used by tests. When set, ``rerun-sdk`` is
            not imported.
        entity_prefix: Root entity path (default ``loci``).
        recording_id: Optional Rerun recording id.
    """

    def __init__(
        self,
        application_id: str = "loci",
        *,
        spawn: bool = False,
        connect_grpc: str | bool | None = None,
        save_path: str | Path | None = None,
        recorder: Any | None = None,
        entity_prefix: str = DEFAULT_ENTITY_PREFIX,
        recording_id: str | None = None,
    ) -> None:
        self.application_id = application_id
        self.entity_prefix = entity_prefix.strip("/") or DEFAULT_ENTITY_PREFIX
        self._frame = 0
        self._trajectory: list[tuple[float, float, float]] = []
        self._backend: Any = recorder
        if recorder is None:
            rr = require_rerun()
            init_kwargs: dict[str, Any] = {"spawn": spawn}
            if recording_id is not None:
                init_kwargs["recording_id"] = recording_id
            rr.init(application_id, **init_kwargs)
            if connect_grpc:
                self._connect_viewer(rr, connect_grpc)
            if save_path is not None:
                rr.save(str(save_path))
            self._backend = _ModuleBackend(rr)
        self.paths = {
            "observations": f"{self.entity_prefix}/observations/points",
            "trajectory": f"{self.entity_prefix}/trajectory",
            "anchors": f"{self.entity_prefix}/anchors",
            "novelty": f"{self.entity_prefix}/novelty/score",
            "vlm_gate": f"{self.entity_prefix}/vlm_gate/triggered",
            "diffs_changed": f"{self.entity_prefix}/diffs/changed",
            "diffs_relocated": f"{self.entity_prefix}/diffs/relocated",
        }

    @staticmethod
    def _connect_viewer(rr: Any, target: str | bool) -> None:
        addr = None if target is True else str(target)
        if hasattr(rr, "connect_grpc"):
            if addr is None:
                rr.connect_grpc()
            else:
                rr.connect_grpc(addr)
            return
        connect = getattr(rr, "connect_tcp", None) or getattr(rr, "connect", None)
        if not callable(connect):
            raise RuntimeError("rerun SDK cannot connect to a viewer")
        if addr is None:
            connect()
        else:
            connect(addr)

    def _next_frame(self, frame: int | None) -> int:
        if frame is None:
            current = self._frame
            self._frame += 1
            return current
        self._frame = max(self._frame, int(frame) + 1)
        return int(frame)

    def _set_time(self, timestamp_ms: int, frame: int | None) -> int:
        resolved = self._next_frame(frame)
        backend = self._backend
        if hasattr(backend, "set_time"):
            backend.set_time(timestamp_ms=int(timestamp_ms), frame=resolved)
        return resolved

    def log_observation(
        self,
        state: WorldState,
        *,
        frame: int | None = None,
        novelty: float | None = None,
    ) -> None:
        """Log one :class:`~loci.schema.WorldState` as a 3D observation point."""
        self._set_time(state.timestamp_ms, frame)
        position = (float(state.x), float(state.y), float(state.z))
        self._trajectory.append(position)
        label = _label_of(state)
        self._backend.log_points(
            self.paths["observations"],
            [position],
            labels=[label],
        )
        if len(self._trajectory) >= 2:
            self._backend.log_line_strip(self.paths["trajectory"], self._trajectory)
        if novelty is not None:
            self._backend.log_scalar(self.paths["novelty"], float(novelty))

    def observe(
        self,
        state: WorldState,
        *,
        frame: int | None = None,
        novelty: float | None = None,
    ) -> None:
        """Alias of :meth:`log_observation` for patrol-loop call sites."""
        self.log_observation(state, frame=frame, novelty=novelty)

    def log_trajectory(
        self,
        states: Sequence[WorldState],
        *,
        frame: int | None = None,
    ) -> None:
        """Log a polyline through ``states`` on the trajectory entity path."""
        if not states:
            return
        last = states[-1]
        self._set_time(last.timestamp_ms, frame)
        positions = [(float(s.x), float(s.y), float(s.z)) for s in states]
        self._trajectory = list(positions)
        self._backend.log_line_strip(self.paths["trajectory"], positions)
        self._backend.log_points(
            self.paths["observations"],
            positions,
            labels=[_label_of(s) for s in states],
        )

    def log_novelty(
        self,
        result: PredictRetrieveResult | NoveltyResult | float,
        *,
        timestamp_ms: int | None = None,
        frame: int | None = None,
        xyz: tuple[float, float, float] | None = None,
    ) -> float:
        """Log a novelty score from a predict-retrieve or SDK novelty result."""
        if isinstance(result, PredictRetrieveResult):
            score = float(result.prediction_novelty)
            if timestamp_ms is None and result.results:
                timestamp_ms = result.results[0].timestamp_ms
            if xyz is None and result.results:
                hit = result.results[0]
                xyz = (hit.x, hit.y, hit.z)
        elif isinstance(result, NoveltyResult):
            score = float(result.score)
            if timestamp_ms is None:
                timestamp_ms = result.timestamp_ms
            if xyz is None:
                xyz = result.xyz
        else:
            score = float(result)
        ts = 0 if timestamp_ms is None else int(timestamp_ms)
        self._set_time(ts, frame)
        self._backend.log_scalar(self.paths["novelty"], score)
        if xyz is not None:
            self._backend.log_points(self.paths["observations"], [xyz], labels=["novelty"])
        return score

    def log_vlm_gate(
        self,
        decision: Any,
        *,
        frame: int | None = None,
    ) -> None:
        """Log a :class:`~loci.vlm_wakeup.GateDecision` (novelty + trigger flag)."""
        timestamp_ms = int(getattr(decision, "t", 0) or 0)
        resolved_frame = frame
        if resolved_frame is None and hasattr(decision, "frame_index"):
            resolved_frame = int(decision.frame_index)
        self._set_time(timestamp_ms, resolved_frame)
        score = float(getattr(decision, "novelty_score", 0.0) or 0.0)
        triggered = bool(getattr(decision, "triggered", False))
        self._backend.log_scalar(self.paths["novelty"], score)
        self._backend.log_scalar(self.paths["vlm_gate"], 1.0 if triggered else 0.0)
        xyz = getattr(decision, "xyz", None)
        if isinstance(xyz, Sequence) and len(xyz) == 3:
            reason = str(getattr(decision, "reason", "gate"))
            self._backend.log_points(
                self.paths["observations"],
                [(float(xyz[0]), float(xyz[1]), float(xyz[2]))],
                labels=[reason],
            )

    def log_anchors(
        self,
        memory: AnchorMemory | Sequence[SpatialAnchor],
        *,
        timestamp_ms: int | None = None,
        frame: int | None = None,
        now_ms: int | None = None,
    ) -> int:
        """Log an :class:`~loci.temporal.anchors.AnchorMemory` snapshot."""
        if isinstance(memory, AnchorMemory):
            anchors = memory.anchors(now_ms=now_ms)
        else:
            anchors = list(memory)
        ts = timestamp_ms
        if ts is None:
            ts = max((anchor.last_seen_ms for anchor in anchors), default=0)
        self._set_time(int(ts), frame)
        if not anchors:
            self._backend.log_points(self.paths["anchors"], [], labels=[])
            return 0
        positions = [(float(a.x), float(a.y), float(a.z)) for a in anchors]
        labels = [a.anchor_id for a in anchors]
        self._backend.log_points(self.paths["anchors"], positions, labels=labels)
        return len(anchors)

    def log_diff(
        self,
        diff: SpatialDiffResult | Any,
        *,
        timestamp_ms: int | None = None,
        frame: int | None = None,
    ) -> None:
        """Log a :class:`~loci.temporal.diff.SpatialDiffResult` (scene diff)."""
        changes = list(getattr(diff, "changes", ()) or ())
        ts = timestamp_ms
        if ts is None:
            t2 = getattr(diff, "t2", None)
            ts = int(t2[-1]) if isinstance(t2, tuple) and t2 else 0
        self._set_time(int(ts), frame)

        changed_pos: list[tuple[float, float, float]] = []
        changed_labels: list[str] = []
        relocated_pos: list[tuple[float, float, float]] = []
        relocated_labels: list[str] = []
        disappeared: list[Any] = []
        appeared: list[Any] = []

        for change in changes:
            kind = str(getattr(change, "kind", "changed"))
            position = getattr(change, "position", (0.0, 0.0, 0.0))
            xyz = (float(position[0]), float(position[1]), float(position[2]))
            label = kind
            snapshot = getattr(change, "after", None) or getattr(change, "before", None)
            metadata = getattr(snapshot, "metadata", None) if snapshot is not None else None
            if isinstance(metadata, Mapping) and metadata.get("label"):
                label = str(metadata["label"])
            if getattr(change, "radius_matched", False):
                relocated_pos.append(xyz)
                relocated_labels.append(label)
            changed_pos.append(xyz)
            changed_labels.append(f"{kind}:{label}")
            if kind == "disappeared":
                disappeared.append(change)
            elif kind == "appeared":
                appeared.append(change)

        for gone in disappeared:
            gone_meta = getattr(getattr(gone, "before", None), "metadata", {}) or {}
            gone_label = gone_meta.get("label") if isinstance(gone_meta, Mapping) else None
            if not gone_label:
                continue
            for new in appeared:
                new_meta = getattr(getattr(new, "after", None), "metadata", {}) or {}
                if isinstance(new_meta, Mapping) and new_meta.get("label") == gone_label:
                    before_pos = getattr(gone, "position", (0.0, 0.0, 0.0))
                    after_pos = getattr(new, "position", (0.0, 0.0, 0.0))
                    relocated_pos.extend(
                        [
                            (float(before_pos[0]), float(before_pos[1]), float(before_pos[2])),
                            (float(after_pos[0]), float(after_pos[1]), float(after_pos[2])),
                        ]
                    )
                    relocated_labels.extend([str(gone_label), str(gone_label)])
                    break

        self._backend.log_points(
            self.paths["diffs_changed"],
            changed_pos,
            labels=changed_labels,
        )
        self._backend.log_points(
            self.paths["diffs_relocated"],
            relocated_pos,
            labels=relocated_labels,
        )
        if relocated_pos:
            self._backend.log_line_strip(self.paths["diffs_relocated"], relocated_pos)

    def log_scene_diff(
        self,
        diff: SpatialDiffResult | Any,
        *,
        timestamp_ms: int | None = None,
        frame: int | None = None,
    ) -> None:
        """Alias of :meth:`log_diff` using the scene-diff wording."""
        self.log_diff(diff, timestamp_ms=timestamp_ms, frame=frame)

    def log_client(
        self,
        client: Any,
        *,
        include_anchors: bool = True,
        include_diff: bool = True,
    ) -> int:
        """Dump a :class:`~loci.local_client.LocalLociClient` or :class:`~loci.sdk.Loci`."""
        loci_client = client.client if isinstance(client, Loci) else client
        states = _collect_client_states(loci_client)
        for index, state in enumerate(states):
            self.log_observation(state, frame=index)
        if states:
            self.log_trajectory(states, frame=max(0, len(states) - 1))
        if include_anchors:
            memory = getattr(loci_client, "anchor_memory", None)
            if memory is None and isinstance(client, Loci):
                memory = getattr(getattr(client, "client", None), "anchor_memory", None)
            if isinstance(memory, AnchorMemory):
                self.log_anchors(memory)
        if include_diff and len(states) >= 2:
            times = sorted({state.timestamp_ms for state in states})
            if len(times) >= 2 and hasattr(loci_client, "diff"):
                midpoint = times[len(times) // 2]
                try:
                    diff = loci_client.diff(
                        times[0], times[-1] if times[-1] != times[0] else midpoint
                    )
                except (TypeError, ValueError):
                    diff = None
                if diff is not None:
                    self.log_diff(diff, timestamp_ms=times[-1])
        return len(states)

    def attach_client(self, client: Any) -> Any:
        """Wrap ``client.insert`` so every stored state is also logged.

        Existing patrol loops can attach Rerun in one line::

            RerunBridge(spawn=True).attach_client(client)
        """
        original = client.insert

        def _insert(state: WorldState, *args: Any, **kwargs: Any) -> Any:
            state_id = original(state, *args, **kwargs)
            logged = state
            if not getattr(state, "id", ""):
                logged = WorldState(
                    x=state.x,
                    y=state.y,
                    z=state.z,
                    timestamp_ms=state.timestamp_ms,
                    vector=list(state.vector),
                    scene_id=state.scene_id,
                    scale_level=state.scale_level,
                    confidence=state.confidence,
                    metadata=dict(state.metadata),
                    prev_state_id=state.prev_state_id,
                    next_state_id=state.next_state_id,
                    id=str(state_id),
                )
            self.log_observation(logged)
            return state_id

        client.insert = _insert
        return client

    def callback(self) -> Callable[..., None]:
        """Return a 1-argument hook ``hook(state)`` for existing patrol loops."""

        def _hook(state: WorldState, *args: Any, **kwargs: Any) -> None:
            novelty = kwargs.get("novelty")
            self.log_observation(state, novelty=novelty)

        return _hook


LociRerunBridge = RerunBridge


def attach_rerun_logging(
    client: Any,
    *,
    spawn: bool = False,
    recorder: Any | None = None,
    **kwargs: Any,
) -> RerunBridge:
    """Create a bridge and attach it to ``client.insert`` in one call."""
    bridge = RerunBridge(spawn=spawn, recorder=recorder, **kwargs)
    if hasattr(client, "insert"):
        bridge.attach_client(client)
    elif hasattr(client, "client") and hasattr(client.client, "insert"):
        bridge.attach_client(client.client)
    return bridge


def _collect_client_states(client: Any) -> list[WorldState]:
    data_collection = getattr(client, "_data_collection", None)
    scroll_all = getattr(client, "_scroll_all", None)
    data_ready = getattr(client, "_data_ready", True)
    if callable(scroll_all) and isinstance(data_collection, str) and data_ready:
        hits = scroll_all(collection=data_collection, order_by="timestamp_ms")
        return [_payload_to_state(hit["payload"], hit["id"], hit.get("vector")) for hit in hits]
    if hasattr(client, "recall"):
        recalled = client.recall(limit=10_000)
        return list(recalled)
    return []


# ---------------------------------------------------------------------------
# Offline importer
# ---------------------------------------------------------------------------


def _world_bounds_from_frames(
    frames: Sequence[RrdFrame],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
    if not frames:
        return None
    xs = [frame.xyz[0] for frame in frames]
    ys = [frame.xyz[1] for frame in frames]
    zs = [frame.xyz[2] for frame in frames]
    if (
        min(xs) >= 0.0
        and max(xs) <= 1.0
        and min(ys) >= 0.0
        and max(ys) <= 1.0
        and min(zs) >= 0.0
        and max(zs) <= 1.0
    ):
        return None

    def _axis(values: list[float]) -> tuple[float, float]:
        lo, hi = min(values), max(values)
        if hi <= lo:
            return (lo - 0.5, hi + 0.5)
        pad = 0.01 * (hi - lo)
        return (lo - pad, hi + pad)

    return (_axis(xs), _axis(ys), _axis(zs))


def ingest_rrd(
    path: str | Path,
    client: LocalLociClient | None = None,
    *,
    entity_prefix: str | None = None,
    novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
    max_frames: int | None = None,
    frame_extractor: FrameExtractor | None = None,
    scene_id: str = "rerun",
    radius: float = _RELOCATION_RADIUS,
) -> tuple[LocalLociClient, ReplaySummary, list[WorldState]]:
    """Ingest recording frames into an in-process LOCI client.

    Returns the client, a :class:`ReplaySummary`, and the stored states.
    """
    started = time.perf_counter()
    frames = extract_rrd_frames(
        path,
        entity_prefix=entity_prefix,
        frame_extractor=frame_extractor,
        max_frames=max_frames,
    )
    bounds = _world_bounds_from_frames(frames)
    vector_size = len(frames[0].vector) if frames else _DEFAULT_VECTOR_SIZE
    memory = client or LocalLociClient(
        vector_size=vector_size,
        decay_lambda=0.0,
        spatial_resolution=8,
    )

    stored: list[WorldState] = []
    spikes: list[dict[str, Any]] = []
    relocations: list[dict[str, Any]] = []
    last_pose: dict[str, tuple[tuple[float, float, float], int]] = {}

    for index, frame in enumerate(frames):
        xyz = _normalize_xyz(frame.xyz, bounds)
        vector = list(frame.vector) if frame.vector else _position_embedding(*xyz, dim=vector_size)
        if stored and len(vector) != len(stored[0].vector):
            vector = _position_embedding(*xyz, dim=len(stored[0].vector))
        novelty_score = 1.0
        if stored:
            result = memory.predict_and_retrieve(
                context_vector=vector,
                predictor_fn=lambda v: v,
                current_position=xyz,
                current_timestamp_ms=frame.timestamp_ms,
                spatial_search_radius=radius,
                limit=5,
                return_prediction=True,
                search_time_window_ms=(0, frame.timestamp_ms),
            )
            if isinstance(result, PredictRetrieveResult):
                novelty_score = float(result.prediction_novelty)
        label = frame.label or str(frame.metadata.get("label") or f"frame_{index}")
        metadata = dict(frame.metadata)
        metadata.setdefault("label", label)
        if frame.entity_path:
            metadata.setdefault("entity_path", frame.entity_path)
        metadata["novelty"] = novelty_score
        state = WorldState(
            x=xyz[0],
            y=xyz[1],
            z=xyz[2],
            timestamp_ms=frame.timestamp_ms,
            vector=vector,
            scene_id=scene_id,
            scale_level="frame",
            metadata=metadata,
        )
        state_id = memory.insert(state)
        stored_state = WorldState(
            x=state.x,
            y=state.y,
            z=state.z,
            timestamp_ms=state.timestamp_ms,
            vector=list(state.vector),
            scene_id=state.scene_id,
            scale_level=state.scale_level,
            confidence=state.confidence,
            metadata=dict(state.metadata),
            id=str(state_id),
        )
        stored.append(stored_state)

        if novelty_score >= novelty_threshold:
            spikes.append(
                {
                    "frame": frame.frame,
                    "timestamp_ms": frame.timestamp_ms,
                    "label": label,
                    "xyz": [xyz[0], xyz[1], xyz[2]],
                    "novelty": novelty_score,
                }
            )

        previous = last_pose.get(label)
        if previous is not None:
            prev_xyz, prev_ts = previous
            travelled = _distance(prev_xyz, xyz)
            if travelled > radius:
                relocations.append(
                    {
                        "label": label,
                        "from": [prev_xyz[0], prev_xyz[1], prev_xyz[2]],
                        "to": [xyz[0], xyz[1], xyz[2]],
                        "from_timestamp_ms": prev_ts,
                        "timestamp_ms": frame.timestamp_ms,
                        "distance": travelled,
                    }
                )
        last_pose[label] = (xyz, frame.timestamp_ms)

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    summary = ReplaySummary(
        path=str(_as_path(path)),
        frames_ingested=len(stored),
        novelty_spikes=spikes,
        relocations=relocations,
        elapsed_ms=elapsed_ms,
        scene_id=scene_id,
    )
    return memory, summary, stored


def _state_to_row(state: WorldState) -> dict[str, Any]:
    return {
        "id": state.id,
        "x": state.x,
        "y": state.y,
        "z": state.z,
        "timestamp_ms": state.timestamp_ms,
        "vector": list(state.vector),
        "scene_id": state.scene_id,
        "scale_level": state.scale_level,
        "confidence": state.confidence,
        "metadata": dict(state.metadata),
    }


def write_replay_output(
    output_path: str | Path,
    summary: ReplaySummary,
    states: Sequence[WorldState],
) -> Path:
    """Write ingested states to JSON or SQLite based on the output suffix."""
    path = _as_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = summary.to_dict()
        payload["states"] = [_state_to_row(state) for state in states]
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return path

    connection = sqlite3.connect(path)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS world_states (
                id TEXT PRIMARY KEY,
                x REAL NOT NULL,
                y REAL NOT NULL,
                z REAL NOT NULL,
                timestamp_ms INTEGER NOT NULL,
                vector TEXT NOT NULL,
                scene_id TEXT,
                scale_level TEXT,
                confidence REAL,
                metadata TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS novelty_spikes (
                frame INTEGER,
                timestamp_ms INTEGER,
                label TEXT,
                novelty REAL,
                xyz TEXT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS relocations (
                label TEXT,
                from_xyz TEXT,
                to_xyz TEXT,
                timestamp_ms INTEGER,
                distance REAL
            )
            """
        )
        connection.execute("DELETE FROM world_states")
        connection.execute("DELETE FROM novelty_spikes")
        connection.execute("DELETE FROM relocations")
        connection.executemany(
            """
            INSERT INTO world_states
            (id, x, y, z, timestamp_ms, vector, scene_id, scale_level, confidence, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    state.id,
                    state.x,
                    state.y,
                    state.z,
                    state.timestamp_ms,
                    json.dumps(list(state.vector)),
                    state.scene_id,
                    state.scale_level,
                    state.confidence,
                    json.dumps(state.metadata),
                )
                for state in states
            ],
        )
        connection.executemany(
            """
            INSERT INTO novelty_spikes (frame, timestamp_ms, label, novelty, xyz)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    spike["frame"],
                    spike["timestamp_ms"],
                    spike["label"],
                    spike["novelty"],
                    json.dumps(spike["xyz"]),
                )
                for spike in summary.novelty_spikes
            ],
        )
        connection.executemany(
            """
            INSERT INTO relocations (label, from_xyz, to_xyz, timestamp_ms, distance)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    item["label"],
                    json.dumps(item["from"]),
                    json.dumps(item["to"]),
                    item["timestamp_ms"],
                    item["distance"],
                )
                for item in summary.relocations
            ],
        )
        connection.commit()
    finally:
        connection.close()
    return path


def format_replay_report(summary: ReplaySummary) -> str:
    """Human-readable summary printed by ``loci replay``."""
    lines = [
        f"LOCI replay  {summary.path}",
        f"  frames ingested: {summary.frames_ingested}",
        f"  novelty spikes:  {len(summary.novelty_spikes)}",
        f"  relocations:     {len(summary.relocations)}",
        f"  elapsed:         {summary.elapsed_ms:.2f} ms",
    ]
    if summary.output_path:
        lines.append(f"  wrote:           {summary.output_path}")
    if summary.novelty_spikes:
        lines.append("Novelty spikes:")
        for spike in summary.novelty_spikes[:12]:
            xyz = spike["xyz"]
            lines.append(
                f"  t={spike['timestamp_ms']}ms  {spike['label']}  "
                f"novelty={spike['novelty']:.2f}  "
                f"@({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
            )
        extra = len(summary.novelty_spikes) - 12
        if extra > 0:
            lines.append(f"  … {extra} more")
    if summary.relocations:
        lines.append("Relocations:")
        for item in summary.relocations[:12]:
            src = item["from"]
            dst = item["to"]
            lines.append(
                f"  {item['label']}: "
                f"({src[0]:.3f}, {src[1]:.3f}, {src[2]:.3f}) -> "
                f"({dst[0]:.3f}, {dst[1]:.3f}, {dst[2]:.3f})"
            )
        extra = len(summary.relocations) - 12
        if extra > 0:
            lines.append(f"  … {extra} more")
    return "\n".join(lines)


def replay_rrd(
    path: str | Path,
    *,
    output: str | Path | None = None,
    entity_prefix: str | None = None,
    novelty_threshold: float = DEFAULT_NOVELTY_THRESHOLD,
    max_frames: int | None = None,
    spawn_viewer: bool = False,
    frame_extractor: FrameExtractor | None = None,
    recorder: Any | None = None,
    as_json: bool = False,
) -> ReplaySummary:
    """Ingest ``path`` and optionally persist / re-visualise the result."""
    _client, summary, states = ingest_rrd(
        path,
        entity_prefix=entity_prefix,
        novelty_threshold=novelty_threshold,
        max_frames=max_frames,
        frame_extractor=frame_extractor,
    )
    if output is not None:
        written = write_replay_output(output, summary, states)
        summary.output_path = str(written)
    if spawn_viewer:
        bridge_kwargs: dict[str, Any] = {}
        if recorder is not None:
            bridge_kwargs["recorder"] = recorder
        else:
            bridge_kwargs["spawn"] = True
        bridge = RerunBridge(**bridge_kwargs)
        for index, state in enumerate(states):
            novelty = state.metadata.get("novelty")
            score = float(novelty) if isinstance(novelty, (int, float)) else None
            bridge.log_observation(state, frame=index, novelty=score)
        if states:
            bridge.log_trajectory(states, frame=len(states) - 1)
    if as_json:
        # Returned for CLI callers that print JSON themselves.
        return summary
    return summary
