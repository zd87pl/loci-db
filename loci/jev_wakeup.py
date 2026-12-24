"""Novelty-triggered Jev System-1 decision gate built on LOCI spatial memory.

``NoveltyVLMGate`` wakes a heavy vision-language model when a scene changes.
``NoveltyJevGate`` reuses that same deterministic novelty state machine, then
asks a Jev System-1 endpoint typed questions (``Choice``, ``Noul``, ``Score``,
``Box``) and returns calibrated probabilities plus a hard routing decision
(``act`` / ``ignore`` / ``escalate``). Downstream robotics code never has to
parse free-form model text.

The HTTP transport uses the standard library. Inject a custom client or
callable for TypeSafe SDK objects, local ``JevAny`` / ``SimpleJev`` servers,
or offline test stubs.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, TypeGuard

from loci.fleet_memory import FaultSignature, FleetLookup, FleetMemory, signature_from_deltas
from loci.schema import WorldState
from loci.vlm_wakeup import (
    ROI,
    GateConfig,
    GateDecision,
    NoveltyVLMGate,
)

logger = logging.getLogger(__name__)

RouteName = Literal["act", "ignore", "escalate", "quiet"]
QuestionLike: TypeAlias = "Choice | Noul | Score | Box | Mapping[str, Any]"
JevCallable: TypeAlias = Callable[[dict[str, Any]], Any]

DEFAULT_TYPESAFE_BASE_URL = "https://api.typesafe.ai"
DEFAULT_TYPESAFE_MODEL = "jev-latest"
DEFAULT_SYSTEMONE_PATH = "/v1/systemone"
IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"
_VALID_ROUTES = ("act", "ignore", "escalate")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8"


class JevError(RuntimeError):
    """Raised when a Jev System-1 request or response cannot be used."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def _is_real_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_finite_unit(value: Any, name: str) -> float:
    if not _is_real_number(value) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    number = float(value)
    if not (0.0 <= number <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return number


def _require_instructions(value: Any) -> str | dict[str, Any] | list[Any]:
    if isinstance(value, str):
        if not value.strip():
            raise ValueError("instructions must be a non-empty string, object, or array")
        return value
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, list):
        return list(value)
    raise ValueError("instructions must be a string, object, or array")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": len(value)}
    return str(value)


def _world_state_summary(state: WorldState) -> dict[str, Any]:
    return {
        "id": state.id,
        "xyz": [state.x, state.y, state.z],
        "t": state.timestamp_ms,
        "scene_id": state.scene_id,
        "metadata": _jsonable(state.metadata),
    }


def _normalize_base_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"base_url must be http(s), got {base_url!r}")
    return url


def systemone_url(base_url: str, *, path: str = DEFAULT_SYSTEMONE_PATH) -> str:
    """Return the System-1 POST URL for *base_url*.

    Accepts a host root (``https://api.typesafe.ai``), a ``/v1`` prefix, or a
    full ``/v1/systemone`` endpoint. ``SimpleJev`` may also pass
    ``path="/v1/classifier"``.
    """
    root = _normalize_base_url(base_url)
    suffix = path if path.startswith("/") else f"/{path}"
    if root.endswith(suffix):
        return root
    if suffix.startswith("/v1/") and root.endswith("/v1"):
        return f"{root}{suffix[3:]}"
    return f"{root}{suffix}"


def _image_format(data: bytes) -> str:
    if data.startswith(_PNG_MAGIC):
        return "png"
    if data.startswith(_JPEG_MAGIC):
        return "jpeg"
    return "png"


def _as_image_bytes(image: Any) -> tuple[bytes, str] | None:
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image)
        if not data:
            return None
        return data, _image_format(data)
    return None


# ---------------------------------------------------------------------------
# Typed System-1 primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Choice:
    """System-1 ``choice`` question: pick one option from a named set."""

    instructions: str | dict[str, Any] | list[Any]
    criteria: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", _require_instructions(self.instructions))
        if not isinstance(self.criteria, Mapping) or not self.criteria:
            raise ValueError("Choice.criteria must be a non-empty mapping of option -> description")
        cleaned: dict[str, Any] = {}
        for key, desc in self.criteria.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Choice option names must be non-empty strings, got {key!r}")
            cleaned[key] = desc
        object.__setattr__(self, "criteria", cleaned)

    def to_dict(self) -> dict[str, Any]:
        """Return the wire-format question object."""
        return {
            "type": "choice",
            "instructions": _jsonable(self.instructions),
            "criteria": _jsonable(dict(self.criteria)),
        }


@dataclass(frozen=True)
class Noul:
    """System-1 ``noul`` question: calibrated P(true) in ``[0, 1]``."""

    instructions: str | dict[str, Any] | list[Any]
    criteria: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", _require_instructions(self.instructions))
        if self.criteria is None:
            return
        if not isinstance(self.criteria, Mapping):
            raise ValueError("Noul.criteria must be a mapping with optional 'true' / 'false' keys")
        unknown = set(self.criteria) - {"true", "false"}
        if unknown:
            raise ValueError(
                f"Noul.criteria keys must be 'true' and/or 'false', got {sorted(unknown)}"
            )
        object.__setattr__(self, "criteria", dict(self.criteria))

    def to_dict(self) -> dict[str, Any]:
        """Return the wire-format question object."""
        payload: dict[str, Any] = {
            "type": "noul",
            "instructions": _jsonable(self.instructions),
        }
        if self.criteria is not None:
            payload["criteria"] = _jsonable(dict(self.criteria))
        return payload


@dataclass(frozen=True)
class Score:
    """System-1 ``score`` question: ordered 2–10 descriptive levels."""

    instructions: str | dict[str, Any] | list[Any]
    criteria: Sequence[Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", _require_instructions(self.instructions))
        if isinstance(self.criteria, (str, bytes, bytearray)) or not isinstance(
            self.criteria, Sequence
        ):
            raise ValueError("Score.criteria must be an ordered sequence of 2 to 10 levels")
        levels = list(self.criteria)
        if not (2 <= len(levels) <= 10):
            raise ValueError(f"Score.criteria must contain 2 to 10 levels, got {len(levels)}")
        object.__setattr__(self, "criteria", levels)

    def to_dict(self) -> dict[str, Any]:
        """Return the wire-format question object."""
        return {
            "type": "score",
            "instructions": _jsonable(self.instructions),
            "criteria": _jsonable(list(self.criteria)),
        }


@dataclass(frozen=True)
class Box:
    """System-1 ``box`` question: localize a target in an image."""

    instructions: str | dict[str, Any] | list[Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", _require_instructions(self.instructions))

    def to_dict(self) -> dict[str, Any]:
        """Return the wire-format question object."""
        return {
            "type": "box",
            "instructions": _jsonable(self.instructions),
        }


def question_to_dict(question: QuestionLike) -> dict[str, Any]:
    """Serialize a typed primitive or a raw question mapping."""
    if isinstance(question, (Choice, Noul, Score, Box)):
        return question.to_dict()
    if isinstance(question, Mapping):
        payload = dict(question)
        qtype = payload.get("type")
        if qtype not in {"choice", "noul", "score", "box"}:
            raise ValueError(f"question type must be choice/noul/score/box, got {qtype!r}")
        if "instructions" not in payload:
            raise ValueError("question mapping must include 'instructions'")
        return payload
    raise TypeError(f"unsupported question type: {type(question).__name__}")


def questions_to_dict(questions: Mapping[str, QuestionLike]) -> dict[str, dict[str, Any]]:
    """Serialize a named question map for ``POST /v1/systemone``."""
    if not questions:
        raise ValueError("questions must be a non-empty mapping")
    return {str(name): question_to_dict(question) for name, question in questions.items()}


def default_questions(*, include_box: bool = False) -> dict[str, Choice | Noul | Score | Box]:
    """Robotics-oriented default System-1 questions for a novelty wakeup."""
    questions: dict[str, Choice | Noul | Score | Box] = {
        "route": Choice(
            instructions=(
                "Given `prior` recalled spatial memory and `observation` of the current "
                "view, choose the robot routing action."
            ),
            criteria={
                "act": "The spatial change is real and the robot should act on it now.",
                "ignore": "The change is noise, lighting, or otherwise not actionable.",
                "escalate": ("The change is ambiguous or safety-critical and needs slower review."),
            },
        ),
        "actionable": Noul(
            instructions="Is the observed spatial change a real, actionable event?",
            criteria={
                "true": "A physical object appeared, moved, disappeared, or became unsafe.",
                "false": "The view is familiar, or the difference is sensor noise.",
            },
        ),
        "severity": Score(
            instructions=(
                "How severe is the observed spatial change for robot safety and task progress?"
            ),
            criteria=[
                "Negligible: lighting, compression, or an unchanged scene.",
                "Minor: a small, non-blocking change.",
                "Moderate: a task-relevant object appeared, moved, or disappeared.",
                "Severe: a safety-critical obstacle, hazard, or blocked path.",
            ],
        ),
    }
    if include_box:
        questions["visible"] = Noul(
            instructions="Is the changed object visible in `photo`?",
        )
        questions["locate"] = Box(
            instructions="the changed object in `photo`",
        )
    return questions


# ---------------------------------------------------------------------------
# Answers, responses, routing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChoiceAnswer:
    """Parsed ``choice`` answer."""

    choice: str
    probabilities: dict[str, float]
    confidence: float
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "type": "choice",
            "choice": self.choice,
            "probabilities": dict(self.probabilities),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class NoulAnswer:
    """Parsed ``noul`` answer. ``noul`` is P(true) in ``[0, 1]``."""

    noul: float
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {"type": "noul", "noul": self.noul}


@dataclass(frozen=True)
class ScoreAnswer:
    """Parsed ``score`` answer."""

    score: float
    legend: Any
    probabilities: dict[str, float]
    confidence: float
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "type": "score",
            "score": self.score,
            "legend": _jsonable(self.legend),
            "probabilities": dict(self.probabilities),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class BoxAnswer:
    """Parsed ``box`` answer. Edges are fractions of image width / height."""

    top: float
    bottom: float
    left: float
    right: float
    confidence: float
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "type": "box",
            "top": self.top,
            "bottom": self.bottom,
            "left": self.left,
            "right": self.right,
            "confidence": self.confidence,
            "box": {
                "top": self.top,
                "bottom": self.bottom,
                "left": self.left,
                "right": self.right,
            },
        }


ParsedAnswer = ChoiceAnswer | NoulAnswer | ScoreAnswer | BoxAnswer


def _as_prob_map(value: Any, name: str) -> dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise JevError(f"{name} must be a non-empty probability mapping")
    out: dict[str, float] = {}
    for key, raw in value.items():
        if not _is_real_number(raw) or not math.isfinite(float(raw)):
            raise JevError(f"{name}[{key!r}] must be a finite float, got {raw!r}")
        out[str(key)] = float(raw)
    return out


def parse_answer(raw: Any, *, expected_type: str | None = None) -> ParsedAnswer:
    """Parse one System-1 answer object into a typed dataclass."""
    if not isinstance(raw, Mapping):
        raise JevError(f"answer must be an object, got {type(raw).__name__}")
    payload = dict(raw)
    qtype = str(payload.get("type") or expected_type or "")
    if expected_type and qtype and qtype != expected_type:
        raise JevError(f"answer type {qtype!r} does not match question type {expected_type!r}")
    if not qtype:
        if "choice" in payload:
            qtype = "choice"
        elif "noul" in payload:
            qtype = "noul"
        elif "score" in payload:
            qtype = "score"
        elif "box" in payload or {"top", "bottom", "left", "right"} <= set(payload):
            qtype = "box"
        else:
            raise JevError("answer is missing a recognizable type")

    if qtype == "choice":
        choice = payload.get("choice")
        if not isinstance(choice, str) or not choice:
            raise JevError("choice answer must include a non-empty 'choice' string")
        confidence = payload.get("confidence", 0.0)
        if not _is_real_number(confidence):
            raise JevError(f"choice confidence must be a float, got {confidence!r}")
        return ChoiceAnswer(
            choice=choice,
            probabilities=_as_prob_map(payload.get("probabilities"), "probabilities"),
            confidence=float(confidence),
            raw=payload,
        )
    if qtype == "noul":
        noul = payload.get("noul")
        if not _is_real_number(noul) or not math.isfinite(float(noul)):
            raise JevError(f"noul answer must include a finite 'noul' probability, got {noul!r}")
        value = float(noul)
        if not (0.0 <= value <= 1.0):
            raise JevError(f"noul probability must be in [0, 1], got {value}")
        return NoulAnswer(noul=value, raw=payload)
    if qtype == "score":
        score = payload.get("score")
        if not _is_real_number(score) or not math.isfinite(float(score)):
            raise JevError(f"score answer must include a finite 'score', got {score!r}")
        confidence = payload.get("confidence", 0.0)
        if not _is_real_number(confidence):
            raise JevError(f"score confidence must be a float, got {confidence!r}")
        probs_raw = payload.get("probabilities") or {}
        probabilities = (
            _as_prob_map(probs_raw, "probabilities")
            if isinstance(probs_raw, Mapping) and probs_raw
            else {}
        )
        return ScoreAnswer(
            score=float(score),
            legend=payload.get("legend"),
            probabilities=probabilities,
            confidence=float(confidence),
            raw=payload,
        )
    if qtype == "box":
        box_obj = payload.get("box")
        edges: Mapping[str, Any] = box_obj if isinstance(box_obj, Mapping) else payload
        try:
            top = float(edges["top"])
            bottom = float(edges["bottom"])
            left = float(edges["left"])
            right = float(edges["right"])
        except (KeyError, TypeError, ValueError) as exc:
            raise JevError("box answer must include top/bottom/left/right edges") from exc
        confidence = payload.get("confidence", 0.0)
        if not _is_real_number(confidence):
            raise JevError(f"box confidence must be a float, got {confidence!r}")
        return BoxAnswer(
            top=top,
            bottom=bottom,
            left=left,
            right=right,
            confidence=float(confidence),
            raw=payload,
        )
    raise JevError(f"unsupported answer type {qtype!r}")


@dataclass(frozen=True)
class JevResponse:
    """Parsed ``POST /v1/systemone`` response."""

    model: str
    answers: dict[str, ParsedAnswer]
    usage: dict[str, Any] | None
    raw: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "model": self.model,
            "answers": {name: answer.to_dict() for name, answer in self.answers.items()},
            "usage": _jsonable(self.usage) if self.usage is not None else None,
        }


def parse_response(
    payload: Any,
    *,
    questions: Mapping[str, Mapping[str, Any]] | None = None,
) -> JevResponse:
    """Parse a System-1 JSON response into :class:`JevResponse`."""
    if not isinstance(payload, Mapping):
        raise JevError(f"Jev response must be an object, got {type(payload).__name__}")
    raw = dict(payload)
    answers_raw = raw.get("answers")
    if not isinstance(answers_raw, Mapping):
        raise JevError("Jev response must include an 'answers' object")
    parsed: dict[str, ParsedAnswer] = {}
    for name, answer in answers_raw.items():
        expected = None
        if questions is not None and name in questions:
            expected = str(questions[name].get("type") or "") or None
        parsed[str(name)] = parse_answer(answer, expected_type=expected)
    usage = raw.get("usage")
    return JevResponse(
        model=str(raw.get("model") or ""),
        answers=parsed,
        usage=dict(usage) if isinstance(usage, Mapping) else None,
        raw=raw,
    )


@dataclass(frozen=True)
class RoutingPolicy:
    """Hard thresholds that turn calibrated Jev answers into a routing decision.

    Defaults prefer ``escalate`` whenever confidence or probability is not
    decisive, so a robot never has to interpret free-form text.
    """

    route_question: str = "route"
    noul_question: str | None = "actionable"
    score_question: str | None = "severity"
    act_option: str = "act"
    ignore_option: str = "ignore"
    escalate_option: str = "escalate"
    act_probability: float = 0.70
    ignore_probability: float = 0.70
    min_confidence: float = 0.55
    noul_act_threshold: float = 0.70
    noul_ignore_threshold: float = 0.30
    score_escalate_threshold: float | None = 2.5
    uncertain_route: Literal["act", "ignore", "escalate"] = "escalate"

    def __post_init__(self) -> None:
        for name in (
            "act_probability",
            "ignore_probability",
            "min_confidence",
            "noul_act_threshold",
            "noul_ignore_threshold",
        ):
            _require_finite_unit(getattr(self, name), name)
        if self.noul_ignore_threshold > self.noul_act_threshold:
            raise ValueError("noul_ignore_threshold must be <= noul_act_threshold")
        if self.uncertain_route not in _VALID_ROUTES:
            raise ValueError(f"uncertain_route must be one of {_VALID_ROUTES}")
        if self.score_escalate_threshold is not None and (
            not _is_real_number(self.score_escalate_threshold)
            or not math.isfinite(float(self.score_escalate_threshold))
        ):
            raise ValueError("score_escalate_threshold must be a finite float or None")


@dataclass(frozen=True)
class RoutingDecision:
    """Deterministic routing result derived from typed Jev answers."""

    route: Literal["act", "ignore", "escalate"]
    reason: str
    confidence: float | None
    probabilities: dict[str, float]
    noul: float | None = None
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return {
            "route": self.route,
            "reason": self.reason,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
            "noul": self.noul,
            "score": self.score,
        }


def route_answers(
    answers: Mapping[str, ParsedAnswer],
    policy: RoutingPolicy | None = None,
) -> RoutingDecision:
    """Apply hard thresholds to typed answers and return ``act`` / ``ignore`` / ``escalate``."""
    policy = policy or RoutingPolicy()
    noul_value: float | None = None
    score_value: float | None = None
    if policy.noul_question and policy.noul_question in answers:
        noul_answer = answers[policy.noul_question]
        if isinstance(noul_answer, NoulAnswer):
            noul_value = noul_answer.noul
    if policy.score_question and policy.score_question in answers:
        score_answer = answers[policy.score_question]
        if isinstance(score_answer, ScoreAnswer):
            score_value = score_answer.score

    choice_answer = answers.get(policy.route_question)
    decision: RoutingDecision
    if isinstance(choice_answer, ChoiceAnswer):
        probs = dict(choice_answer.probabilities)
        p_act = float(probs.get(policy.act_option, 0.0))
        p_ignore = float(probs.get(policy.ignore_option, 0.0))
        p_escalate = float(probs.get(policy.escalate_option, 0.0))
        if choice_answer.confidence < policy.min_confidence:
            decision = RoutingDecision(
                route="escalate",
                reason="low_confidence",
                confidence=choice_answer.confidence,
                probabilities=probs,
                noul=noul_value,
                score=score_value,
            )
        elif p_act >= policy.act_probability and p_act >= p_ignore and p_act >= p_escalate:
            decision = RoutingDecision(
                route="act",
                reason="choice_act",
                confidence=choice_answer.confidence,
                probabilities=probs,
                noul=noul_value,
                score=score_value,
            )
        elif p_ignore >= policy.ignore_probability and p_ignore >= p_act:
            decision = RoutingDecision(
                route="ignore",
                reason="choice_ignore",
                confidence=choice_answer.confidence,
                probabilities=probs,
                noul=noul_value,
                score=score_value,
            )
        else:
            decision = RoutingDecision(
                route=policy.uncertain_route,
                reason="choice_uncertain",
                confidence=choice_answer.confidence,
                probabilities=probs,
                noul=noul_value,
                score=score_value,
            )
    elif noul_value is not None:
        if noul_value >= policy.noul_act_threshold:
            route: Literal["act", "ignore", "escalate"] = "act"
            reason = "noul_act"
        elif noul_value <= policy.noul_ignore_threshold:
            route = "ignore"
            reason = "noul_ignore"
        else:
            route = policy.uncertain_route
            reason = "noul_uncertain"
        decision = RoutingDecision(
            route=route,
            reason=reason,
            confidence=None,
            probabilities={"true": noul_value, "false": 1.0 - noul_value},
            noul=noul_value,
            score=score_value,
        )
    elif score_value is not None:
        decision = RoutingDecision(
            route=policy.uncertain_route,
            reason="score_only",
            confidence=None,
            probabilities={},
            noul=noul_value,
            score=score_value,
        )
    else:
        decision = RoutingDecision(
            route=policy.uncertain_route,
            reason="no_routable_answer",
            confidence=None,
            probabilities={},
            noul=noul_value,
            score=score_value,
        )

    if (
        policy.score_escalate_threshold is not None
        and score_value is not None
        and score_value >= float(policy.score_escalate_threshold)
        and decision.route != "escalate"
    ):
        return RoutingDecision(
            route="escalate",
            reason="score_escalate",
            confidence=decision.confidence,
            probabilities=decision.probabilities,
            noul=decision.noul,
            score=score_value,
        )

    if noul_value is not None and decision.route == "act":
        if noul_value <= policy.noul_ignore_threshold:
            return RoutingDecision(
                route="ignore",
                reason="noul_overrides_act",
                confidence=decision.confidence,
                probabilities=decision.probabilities,
                noul=noul_value,
                score=decision.score,
            )
        if noul_value < policy.noul_act_threshold:
            return RoutingDecision(
                route="escalate",
                reason="noul_uncertain_act",
                confidence=decision.confidence,
                probabilities=decision.probabilities,
                noul=noul_value,
                score=decision.score,
            )
    return decision


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------


def _coerce_response_payload(result: Any) -> dict[str, Any]:
    if isinstance(result, JevResponse):
        return result.raw
    if isinstance(result, Mapping):
        return dict(result)
    answers = getattr(result, "answers", None)
    model = getattr(result, "model", "")
    if answers is not None:
        raw_answers: dict[str, Any] = {}
        if isinstance(answers, Mapping):
            items = answers.items()
        else:
            raise JevError("custom client answers must be a mapping")
        for name, answer in items:
            if isinstance(answer, Mapping):
                raw_answers[str(name)] = dict(answer)
            elif hasattr(answer, "to_dict"):
                raw_answers[str(name)] = dict(answer.to_dict())
            else:
                raw_answers[str(name)] = {
                    key: getattr(answer, key)
                    for key in (
                        "type",
                        "choice",
                        "probabilities",
                        "confidence",
                        "noul",
                        "score",
                        "legend",
                        "box",
                        "top",
                        "bottom",
                        "left",
                        "right",
                    )
                    if hasattr(answer, key)
                }
        usage = getattr(result, "usage", None)
        payload: dict[str, Any] = {"model": model, "answers": raw_answers}
        if usage is not None:
            payload["usage"] = (
                usage if isinstance(usage, Mapping) else getattr(usage, "__dict__", usage)
            )
        raw = getattr(result, "raw", None)
        return dict(raw) if isinstance(raw, Mapping) else payload
    raise JevError(f"custom Jev client returned unsupported type {type(result).__name__}")


class JevClient:
    """Stdlib HTTP client for TypeSafe Jev, local ``JevAny``, and ``SimpleJev``.

    Auth is optional: ``Authorization: Bearer <api_key>`` is sent only when a
    key is configured (constructor, or ``TYPESAFE_API_KEY``). Local servers
    may omit the key.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 10.0,
        path: str = DEFAULT_SYSTEMONE_PATH,
        user_agent: str | None = None,
    ) -> None:
        env_base = os.environ.get("TYPESAFE_BASE_URL")
        env_model = os.environ.get("TYPESAFE_DEFAULT_MODEL")
        env_key = os.environ.get("TYPESAFE_API_KEY")
        self.base_url = _normalize_base_url(base_url or env_base or DEFAULT_TYPESAFE_BASE_URL)
        self.api_key = api_key if api_key is not None else env_key
        self.model = model or env_model or DEFAULT_TYPESAFE_MODEL
        if not _is_real_number(timeout) or float(timeout) <= 0:
            raise ValueError(f"timeout must be a positive number, got {timeout!r}")
        self.timeout = float(timeout)
        self.path = path
        self.user_agent = user_agent or _default_user_agent()

    @property
    def endpoint(self) -> str:
        """Resolved ``POST`` URL."""
        return systemone_url(self.base_url, path=self.path)

    def build_request(
        self,
        state: Any,
        questions: Mapping[str, QuestionLike],
        *,
        model: str | None = None,
        assets: Mapping[str, Any] | None = None,
        enable_images: bool = False,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Return ``(url, headers, body)`` for a System-1 call."""
        body: dict[str, Any] = {
            "state": _jsonable(state),
            "model": model or self.model,
            "questions": questions_to_dict(questions),
        }
        if assets:
            body["assets"] = _jsonable(dict(assets))
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        needs_images = (
            enable_images
            or bool(assets)
            or any(
                question_to_dict(question).get("type") == "box" for question in questions.values()
            )
        )
        if needs_images:
            headers[IMAGES_HEADER] = "true"
        return self.endpoint, headers, body

    def systemone(
        self,
        state: Any,
        questions: Mapping[str, QuestionLike],
        *,
        model: str | None = None,
        assets: Mapping[str, Any] | None = None,
        enable_images: bool = False,
    ) -> JevResponse:
        """POST ``/v1/systemone`` and parse the typed response."""
        url, headers, body = self.build_request(
            state,
            questions,
            model=model,
            assets=assets,
            enable_images=enable_images,
        )
        payload = self._post(url, headers, body)
        return parse_response(payload, questions=body["questions"])

    def system_one(
        self,
        state: Any = None,
        questions: Mapping[str, QuestionLike] | None = None,
        *,
        model: str | None = None,
        assets: Mapping[str, Any] | None = None,
        enable_images: bool = False,
        **kwargs: Any,
    ) -> JevResponse:
        """Alias matching the TypeSafe SDK ``system_one`` method name."""
        if state is None:
            state = kwargs.get("state")
        if questions is None:
            questions = kwargs.get("questions")
        if questions is None:
            raise TypeError("system_one() requires questions")
        return self.systemone(
            state,
            questions,
            model=model or kwargs.get("model"),
            assets=assets,
            enable_images=enable_images,
        )

    def _post(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any]
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(url, data=data, method="POST")  # noqa: S310
        for key, value in headers.items():
            request.add_header(key, value)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:  # nosec B310 — scheme validated  # noqa: S310
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise JevError(
                f"Jev HTTP {exc.code} from {url}: {detail}",
                status_code=int(exc.code),
                body=detail,
            ) from exc
        except urllib.error.URLError as exc:
            raise JevError(f"Jev request to {url} failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise JevError(f"Jev request to {url} timed out") from exc
        try:
            parsed = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise JevError(f"Jev response from {url} was not JSON", body=raw) from exc
        if not isinstance(parsed, dict):
            raise JevError("Jev response JSON must be an object", body=raw)
        return parsed


def _default_user_agent() -> str:
    from loci import __version__

    return f"loci-python/{__version__}"


class MockJevClient:
    """Deterministic offline stand-in for tests and the quickstart demo.

    Answers are derived from the packaged LOCI state so the demo can run
    without an API key. Pass ``answers`` to pin a fixed response.
    """

    def __init__(
        self,
        answers: Mapping[str, Any] | None = None,
        *,
        model: str = "jev-mock",
        route: str | None = None,
    ) -> None:
        self._fixed = dict(answers) if answers is not None else None
        self.model = model
        self.route = route
        self.calls: list[dict[str, Any]] = []

    def systemone(
        self,
        state: Any,
        questions: Mapping[str, QuestionLike],
        *,
        model: str | None = None,
        assets: Mapping[str, Any] | None = None,
        enable_images: bool = False,
    ) -> dict[str, Any]:
        """Return a wire-format System-1 response without network I/O."""
        serialized = questions_to_dict(questions)
        record = {
            "state": state,
            "questions": serialized,
            "model": model or self.model,
            "assets": dict(assets) if assets else None,
            "enable_images": enable_images,
        }
        self.calls.append(record)
        answers = (
            self._fixed if self._fixed is not None else _mock_answers(state, serialized, self.route)
        )
        return {
            "model": model or self.model,
            "answers": answers,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }

    def system_one(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias matching the TypeSafe SDK method name."""
        return self.systemone(*args, **kwargs)

    def __call__(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Allow injection as a bare callable ``payload -> response``."""
        return self.systemone(
            payload.get("state"),
            payload.get("questions") or {},
            model=payload.get("model"),
            assets=payload.get("assets"),
        )


def _mock_answers(
    state: Any,
    questions: Mapping[str, Mapping[str, Any]],
    forced_route: str | None,
) -> dict[str, Any]:
    hint = ""
    novelty = 0.0
    if isinstance(state, Mapping):
        observation = state.get("observation")
        if isinstance(observation, Mapping):
            hint = str(observation.get("label") or observation.get("text") or "")
            novelty = float(observation.get("novelty_score") or 0.0)
        hint = hint or str(state.get("label") or "")
        novelty = float(state.get("novelty_score") or novelty)
    hint_l = hint.lower()
    if forced_route in _VALID_ROUTES:
        route = forced_route
    elif any(token in hint_l for token in ("glitch", "lighting", "noise", "flicker")):
        route = "ignore"
    elif any(token in hint_l for token in ("ambiguous", "unknown", "hazard", "unsafe")):
        route = "escalate"
    elif novelty >= 0.25 or hint_l:
        route = "act"
    else:
        route = "ignore"

    if route == "act":
        choice_probs = {"act": 0.86, "ignore": 0.08, "escalate": 0.06}
        noul = 0.91
        score = 2.1
        confidence = 0.84
    elif route == "ignore":
        choice_probs = {"act": 0.07, "ignore": 0.88, "escalate": 0.05}
        noul = 0.12
        score = 0.2
        confidence = 0.86
    else:
        choice_probs = {"act": 0.28, "ignore": 0.22, "escalate": 0.50}
        noul = 0.51
        score = 2.8
        confidence = 0.41

    answers: dict[str, Any] = {}
    for name, question in questions.items():
        qtype = question.get("type")
        if qtype == "choice":
            criteria = question.get("criteria") or {}
            keys = list(criteria) if isinstance(criteria, Mapping) else list(choice_probs)
            probabilities = {key: float(choice_probs.get(key, 0.0)) for key in keys}
            total = sum(probabilities.values()) or 1.0
            probabilities = {key: value / total for key, value in probabilities.items()}
            winner = max(probabilities, key=lambda key: probabilities[key])
            answers[name] = {
                "type": "choice",
                "choice": winner,
                "probabilities": probabilities,
                "confidence": confidence,
            }
        elif qtype == "noul":
            answers[name] = {"type": "noul", "noul": noul}
        elif qtype == "score":
            levels = list(question.get("criteria") or [])
            legend = {str(index): level for index, level in enumerate(levels)}
            answers[name] = {
                "type": "score",
                "score": score,
                "legend": legend,
                "probabilities": {str(index): 0.25 for index in range(len(levels) or 4)},
                "confidence": confidence,
            }
        elif qtype == "box":
            answers[name] = {
                "type": "box",
                "box": {"top": 0.22, "bottom": 0.61, "left": 0.30, "right": 0.58},
                "confidence": 0.77,
            }
        else:
            raise JevError(f"mock client cannot answer question type {qtype!r}")
    return answers


def invoke_jev_client(
    client: Any,
    *,
    state: Any,
    questions: Mapping[str, QuestionLike],
    model: str,
    assets: Mapping[str, Any] | None = None,
    enable_images: bool = False,
    request_body: Mapping[str, Any] | None = None,
) -> JevResponse:
    """Call an injected client, SDK object, or ``payload -> response`` callable."""
    serialized = questions_to_dict(questions)
    payload = (
        dict(request_body)
        if request_body is not None
        else {
            "state": _jsonable(state),
            "model": model,
            "questions": serialized,
        }
    )
    if assets and "assets" not in payload:
        payload["assets"] = _jsonable(dict(assets))

    result: Any
    if hasattr(client, "systemone") and callable(client.systemone):
        result = client.systemone(
            state,
            questions,
            model=model,
            assets=assets,
            enable_images=enable_images,
        )
    elif hasattr(client, "system_one") and callable(client.system_one):
        try:
            result = client.system_one(
                state=state,
                questions=questions,
                model=model,
            )
        except TypeError:
            result = client.system_one(state, questions, model)
    elif callable(client):
        result = client(payload)
    else:
        raise TypeError(
            "jev_client must be a JevClient, an object with systemone()/system_one(), or a callable"
        )
    return parse_response(_coerce_response_payload(result), questions=serialized)


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JevGateDecision:
    """Result of :meth:`NoveltyJevGate.observe`.

    Quiet novelty passes set ``route="quiet"`` and ``jev_called=False``.
    Triggered frames always include a hard ``act`` / ``ignore`` / ``escalate``
    route so downstream code never parses free text.
    """

    triggered: bool
    jev_called: bool
    route: RouteName
    reason: str
    novelty_score: float
    latency_ms: float
    novelty_latency_ms: float
    jev_latency_ms: float
    xyz: tuple[float, float, float]
    t: int
    frame_index: int
    cell: tuple[int, int, int]
    roi: ROI | None
    gate_decision: GateDecision
    routing: RoutingDecision | None = None
    answers: dict[str, ParsedAnswer] = field(default_factory=dict)
    jev_response: JevResponse | None = None
    state: dict[str, Any] | None = None
    prior: tuple[dict[str, Any], ...] = ()
    spatial_diff: dict[str, Any] | None = None
    error: Exception | None = None
    fleet_memory_hit: bool = False
    fleet_memory_reason: str | None = None
    fleet_lookup: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "triggered": self.triggered,
            "jev_called": self.jev_called,
            "route": self.route,
            "reason": self.reason,
            "novelty_score": self.novelty_score,
            "latency_ms": self.latency_ms,
            "novelty_latency_ms": self.novelty_latency_ms,
            "jev_latency_ms": self.jev_latency_ms,
            "xyz": list(self.xyz),
            "t": self.t,
            "frame_index": self.frame_index,
            "cell": list(self.cell),
            "roi": self.roi.to_dict() if self.roi is not None else None,
            "routing": self.routing.to_dict() if self.routing is not None else None,
            "answers": {name: answer.to_dict() for name, answer in self.answers.items()},
            "prior": list(self.prior),
            "spatial_diff": self.spatial_diff,
            "error": None if self.error is None else str(self.error),
            "fleet_memory_hit": self.fleet_memory_hit,
            "fleet_memory_reason": self.fleet_memory_reason,
            "fleet_lookup": self.fleet_lookup,
        }


@dataclass
class JevGateStats:
    """Running telemetry for :class:`NoveltyJevGate`."""

    frames_seen: int = 0
    quiet_passes: int = 0
    jev_calls: int = 0
    routes_act: int = 0
    routes_ignore: int = 0
    routes_escalate: int = 0
    jev_errors: int = 0
    fleet_hits: int = 0
    fleet_bypasses: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary."""
        return {
            "frames_seen": self.frames_seen,
            "quiet_passes": self.quiet_passes,
            "jev_calls": self.jev_calls,
            "routes_act": self.routes_act,
            "routes_ignore": self.routes_ignore,
            "routes_escalate": self.routes_escalate,
            "jev_errors": self.jev_errors,
            "fleet_hits": self.fleet_hits,
            "fleet_bypasses": self.fleet_bypasses,
        }


class NoveltyJevGate:
    """Wake a Jev System-1 model only when LOCI novelty exceeds threshold.

    Args:
        client: Optional LOCI client shared with :class:`NoveltyVLMGate`.
        jev_client: Optional :class:`JevClient`, SDK object, or callable.
            When omitted, a stdlib :class:`JevClient` is built from
            ``TYPESAFE_BASE_URL`` / ``TYPESAFE_API_KEY`` / ``TYPESAFE_DEFAULT_MODEL``.
            Pass :class:`MockJevClient` for offline runs.
        questions: Named System-1 questions. Defaults to :func:`default_questions`.
        routing: Hard-threshold policy for ``act`` / ``ignore`` / ``escalate``.
        config: Optional :class:`~loci.vlm_wakeup.GateConfig` for the novelty gate.
        api_key / base_url / model / timeout / path: HTTP client settings.
        include_diff: Attach a compact ``SpatialDiffResult`` summary on wakeup.
        include_box: Add default ``Box`` questions when an image is present.
        mock: If true and ``jev_client`` is omitted, use :class:`MockJevClient`.
        fleet_memory: Optional :class:`~loci.fleet_memory.FleetMemory`. On wakeup,
            a clean spatial-delta match reuses the stored route without calling
            Jev. An unexplained secondary delta bypasses reuse and wakes Jev.
        **config_overrides: Forwarded to :class:`NoveltyVLMGate`.
    """

    def __init__(
        self,
        client: Any = None,
        *,
        jev_client: Any = None,
        questions: Mapping[str, QuestionLike] | None = None,
        routing: RoutingPolicy | None = None,
        config: GateConfig | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 10.0,
        path: str = DEFAULT_SYSTEMONE_PATH,
        include_diff: bool = True,
        include_box: bool = False,
        mock: bool = False,
        error_policy: Literal["raise", "escalate"] = "raise",
        fleet_memory: FleetMemory | None = None,
        **config_overrides: Any,
    ) -> None:
        if error_policy not in {"raise", "escalate"}:
            raise ValueError("error_policy must be 'raise' or 'escalate'")
        self._gate = NoveltyVLMGate(client=client, config=config, **config_overrides)
        self._questions = dict(questions) if questions is not None else default_questions()
        questions_to_dict(self._questions)
        self._routing = routing or RoutingPolicy()
        self._include_diff = include_diff
        self._include_box = include_box
        self._error_policy = error_policy
        self._fleet_memory = fleet_memory
        self._model = model or os.environ.get("TYPESAFE_DEFAULT_MODEL") or DEFAULT_TYPESAFE_MODEL
        if jev_client is not None:
            self._jev = jev_client
        elif mock:
            self._jev = MockJevClient(model=self._model)
        else:
            self._jev = JevClient(
                base_url=base_url,
                api_key=api_key,
                model=self._model,
                timeout=timeout,
                path=path,
            )
        self._stats = JevGateStats()

    @property
    def client(self) -> Any:
        """Underlying LOCI client, or ``None`` before lazy initialization."""
        return self._gate.client

    @property
    def novelty_gate(self) -> NoveltyVLMGate:
        """Inner :class:`NoveltyVLMGate` that scores spatial novelty."""
        return self._gate

    @property
    def config(self) -> GateConfig:
        """Active novelty-gate configuration."""
        return self._gate.config

    @property
    def stats(self) -> JevGateStats:
        """Running Jev-gate statistics."""
        return self._stats

    @property
    def novelty_stats(self) -> Any:
        """Inner novelty-gate statistics."""
        return self._gate.stats

    def reset_stats(self) -> None:
        """Reset Jev-gate and inner novelty-gate telemetry."""
        self._stats = JevGateStats()
        self._gate.reset_stats()

    def observe(
        self,
        frame: Any,
        xyz: Any,
        t: Any,
        embedding: Any,
        *,
        roi: ROI | None = None,
        metadata: dict[str, Any] | None = None,
        observation: Any = None,
        image: Any = None,
        questions: Mapping[str, QuestionLike] | None = None,
        spatial_deltas: Sequence[Any] | None = None,
        source: str | None = None,
    ) -> JevGateDecision:
        """Score novelty and, on wakeup, query Jev and return a routing decision."""
        t0 = time.perf_counter()
        prior_states = self._recall_prior(xyz, t, embedding)
        gate_decision = self._gate.observe(frame, xyz, t, embedding, roi=roi, metadata=metadata)
        novelty_latency_ms = gate_decision.latency_ms
        self._stats.frames_seen += 1

        if not gate_decision.triggered:
            self._stats.quiet_passes += 1
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JevGateDecision(
                triggered=False,
                jev_called=False,
                route="quiet",
                reason=gate_decision.reason,
                novelty_score=gate_decision.novelty_score,
                latency_ms=latency_ms,
                novelty_latency_ms=novelty_latency_ms,
                jev_latency_ms=0.0,
                xyz=gate_decision.xyz,
                t=gate_decision.t,
                frame_index=gate_decision.frame_index,
                cell=gate_decision.cell,
                roi=gate_decision.roi,
                gate_decision=gate_decision,
                prior=tuple(_world_state_summary(state) for state in prior_states),
            )

        image_payload = image if image is not None else frame
        image_bytes = _as_image_bytes(image_payload)
        asked = dict(questions) if questions is not None else dict(self._questions)
        if self._include_box and image_bytes is not None:
            asked = {**default_questions(include_box=True), **asked}

        signature = self._fault_signature(
            spatial_deltas=spatial_deltas,
            observation=observation,
            metadata=metadata,
            embedding=embedding,
            source=source,
        )
        fleet_lookup = self._lookup_fleet(signature)
        if fleet_lookup is not None and fleet_lookup.reuse and fleet_lookup.route is not None:
            self._stats.fleet_hits += 1
            if fleet_lookup.route == "act":
                self._stats.routes_act += 1
            elif fleet_lookup.route == "ignore":
                self._stats.routes_ignore += 1
            else:
                self._stats.routes_escalate += 1
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return JevGateDecision(
                triggered=True,
                jev_called=False,
                route=fleet_lookup.route,
                reason="fleet_memory",
                novelty_score=gate_decision.novelty_score,
                latency_ms=latency_ms,
                novelty_latency_ms=novelty_latency_ms,
                jev_latency_ms=0.0,
                xyz=gate_decision.xyz,
                t=gate_decision.t,
                frame_index=gate_decision.frame_index,
                cell=gate_decision.cell,
                roi=gate_decision.roi,
                gate_decision=gate_decision,
                routing=None,
                prior=tuple(_world_state_summary(item) for item in prior_states),
                fleet_memory_hit=True,
                fleet_memory_reason=fleet_lookup.reason,
                fleet_lookup=fleet_lookup.to_dict(),
            )
        if fleet_lookup is not None and fleet_lookup.reason == "compound_anomaly":
            self._stats.fleet_bypasses += 1

        spatial_diff = self._maybe_diff(prior_states, gate_decision.t)
        state = self._package_state(
            frame=frame,
            observation=observation,
            metadata=metadata,
            gate_decision=gate_decision,
            prior_states=prior_states,
            spatial_diff=spatial_diff,
            has_image=image_bytes is not None,
        )
        assets = None
        enable_images = False
        if image_bytes is not None:
            placeholder = str(uuid.uuid4())
            data, fmt = image_bytes
            assets = {
                placeholder: {
                    "type": "image",
                    "format": fmt,
                    "data_base64": base64.b64encode(data).decode("ascii"),
                }
            }
            state["photo"] = placeholder
            enable_images = True

        jev_t0 = time.perf_counter()
        error: Exception | None = None
        response: JevResponse | None = None
        routing: RoutingDecision | None = None
        try:
            response = invoke_jev_client(
                self._jev,
                state=state,
                questions=asked,
                model=self._model,
                assets=assets,
                enable_images=enable_images,
            )
            routing = route_answers(response.answers, self._routing)
        except Exception as exc:
            error = exc
            self._stats.jev_errors += 1
            if self._error_policy == "raise":
                raise
            logger.warning("Jev System-1 call failed: %s", exc)
            routing = RoutingDecision(
                route="escalate",
                reason="jev_error",
                confidence=None,
                probabilities={},
            )
        jev_latency_ms = (time.perf_counter() - jev_t0) * 1000.0
        self._stats.jev_calls += 1
        assert routing is not None
        if routing.route == "act":
            self._stats.routes_act += 1
        elif routing.route == "ignore":
            self._stats.routes_ignore += 1
        else:
            self._stats.routes_escalate += 1

        if (
            error is None
            and self._fleet_memory is not None
            and signature is not None
            and signature.deltas
        ):
            self._fleet_memory.remember(
                signature,
                routing.route,
                source=signature.source,
                t=gate_decision.t,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return JevGateDecision(
            triggered=True,
            jev_called=True,
            route=routing.route,
            reason=routing.reason if error is None else "jev_error",
            novelty_score=gate_decision.novelty_score,
            latency_ms=latency_ms,
            novelty_latency_ms=novelty_latency_ms,
            jev_latency_ms=jev_latency_ms,
            xyz=gate_decision.xyz,
            t=gate_decision.t,
            frame_index=gate_decision.frame_index,
            cell=gate_decision.cell,
            roi=gate_decision.roi,
            gate_decision=gate_decision,
            routing=routing,
            answers=dict(response.answers) if response is not None else {},
            jev_response=response,
            state=state,
            prior=tuple(_world_state_summary(item) for item in prior_states),
            spatial_diff=spatial_diff,
            error=error,
            fleet_memory_hit=False,
            fleet_memory_reason=None if fleet_lookup is None else fleet_lookup.reason,
            fleet_lookup=None if fleet_lookup is None else fleet_lookup.to_dict(),
        )

    def _fault_signature(
        self,
        *,
        spatial_deltas: Sequence[Any] | None,
        observation: Any,
        metadata: dict[str, Any] | None,
        embedding: Any,
        source: str | None,
    ) -> FaultSignature | None:
        raw = spatial_deltas
        if raw is None and isinstance(observation, Mapping):
            maybe = observation.get("spatial_deltas")
            if maybe is not None:
                raw = maybe
        if raw is None and metadata is not None:
            maybe = metadata.get("spatial_deltas")
            if maybe is not None:
                raw = maybe
        if raw is None:
            return None
        vector: Sequence[float] | None
        try:
            vector = [float(v) for v in embedding]
        except (TypeError, ValueError):
            vector = None
        resolved_source = source
        if resolved_source is None and metadata is not None and metadata.get("source") is not None:
            resolved_source = str(metadata["source"])
        if (
            resolved_source is None
            and isinstance(observation, Mapping)
            and observation.get("source") is not None
        ):
            resolved_source = str(observation["source"])
        return signature_from_deltas(raw, source=resolved_source, embedding=vector)

    def _lookup_fleet(self, signature: FaultSignature | None) -> FleetLookup | None:
        if self._fleet_memory is None:
            return None
        if signature is None:
            return self._fleet_memory.lookup(FaultSignature(deltas=()))
        return self._fleet_memory.lookup(signature)

    def _recall_prior(self, xyz: Any, t: Any, embedding: Any) -> list[WorldState]:
        client = self._gate.client
        if client is None or not hasattr(client, "query"):
            return []
        try:
            coords = tuple(float(v) for v in xyz)
            vector = [float(v) for v in embedding]
            timestamp = int(t)
        except (TypeError, ValueError):
            return []
        if len(coords) != 3 or not vector:
            return []
        radius = float(self._gate.config.spatial_radius)
        bounds = {
            "x_min": max(0.0, coords[0] - radius),
            "x_max": min(1.0, coords[0] + radius),
            "y_min": max(0.0, coords[1] - radius),
            "y_max": min(1.0, coords[1] + radius),
            "z_min": max(0.0, coords[2] - radius),
            "z_max": min(1.0, coords[2] + radius),
        }
        window = (0, max(0, timestamp - 1)) if timestamp > 0 else None
        try:
            hits = client.query(
                vector=vector,
                spatial_bounds=bounds,
                time_window_ms=window,
                limit=self._gate.config.retrieval_limit,
            )
        except Exception as exc:  # noqa: BLE001 — prior recall is best-effort context
            logger.debug("prior recall failed: %s", exc)
            return []
        return list(hits)

    def _maybe_diff(
        self,
        prior_states: Sequence[WorldState],
        current_t: int,
    ) -> dict[str, Any] | None:
        if not self._include_diff or not prior_states:
            return None
        client = self._gate.client
        if client is None or not hasattr(client, "diff"):
            return None
        prior_t = max(state.timestamp_ms for state in prior_states)
        if prior_t == current_t:
            return None
        try:
            diff = client.diff(prior_t, current_t, threshold=0.1)
        except Exception as exc:  # noqa: BLE001 — diff is optional context for Jev
            logger.debug("spatial diff failed: %s", exc)
            return None
        summary = getattr(diff, "summary", None)
        payload: dict[str, Any] = {
            "t1": list(getattr(diff, "t1", (prior_t, prior_t))),
            "t2": list(getattr(diff, "t2", (current_t, current_t))),
            "changes": len(diff) if hasattr(diff, "__len__") else None,
        }
        if summary is not None:
            payload["summary"] = {
                "changed": getattr(summary, "changed", None),
                "appeared": getattr(summary, "appeared", None),
                "disappeared": getattr(summary, "disappeared", None),
                "unchanged": getattr(summary, "unchanged", None),
            }
        formatter = getattr(diff, "format", None)
        if callable(formatter):
            payload["text"] = formatter()
        return payload

    def _package_state(
        self,
        *,
        frame: Any,
        observation: Any,
        metadata: dict[str, Any] | None,
        gate_decision: GateDecision,
        prior_states: Sequence[WorldState],
        spatial_diff: dict[str, Any] | None,
        has_image: bool,
    ) -> dict[str, Any]:
        if observation is None:
            if isinstance(frame, (str, dict, list)):
                observation_payload: Any = frame
            else:
                observation_payload = {
                    "frame_type": type(frame).__name__,
                    "has_image": has_image,
                }
        else:
            observation_payload = observation
        packaged_observation: dict[str, Any]
        if isinstance(observation_payload, Mapping):
            packaged_observation = dict(observation_payload)
        else:
            packaged_observation = {"text": observation_payload}
        packaged_observation.setdefault("xyz", list(gate_decision.xyz))
        packaged_observation.setdefault("t", gate_decision.t)
        packaged_observation.setdefault("novelty_score", gate_decision.novelty_score)
        if metadata:
            packaged_observation.setdefault("metadata", _jsonable(metadata))
            if "label" in metadata:
                packaged_observation.setdefault("label", metadata["label"])
        state: dict[str, Any] = {
            "prior": [_world_state_summary(item) for item in prior_states],
            "observation": packaged_observation,
            "novelty_score": gate_decision.novelty_score,
            "xyz": list(gate_decision.xyz),
            "t": gate_decision.t,
            "cell": list(gate_decision.cell),
        }
        if gate_decision.roi is not None:
            state["roi"] = gate_decision.roi.to_dict()
        if spatial_diff is not None:
            state["spatial_diff"] = spatial_diff
        return state


__all__ = [
    "DEFAULT_SYSTEMONE_PATH",
    "DEFAULT_TYPESAFE_BASE_URL",
    "DEFAULT_TYPESAFE_MODEL",
    "Box",
    "BoxAnswer",
    "Choice",
    "ChoiceAnswer",
    "JevClient",
    "JevError",
    "JevGateDecision",
    "JevGateStats",
    "JevResponse",
    "MockJevClient",
    "Noul",
    "NoulAnswer",
    "NoveltyJevGate",
    "RoutingDecision",
    "RoutingPolicy",
    "Score",
    "ScoreAnswer",
    "default_questions",
    "invoke_jev_client",
    "parse_answer",
    "parse_response",
    "question_to_dict",
    "questions_to_dict",
    "route_answers",
    "systemone_url",
]
