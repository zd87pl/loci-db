"""Unit tests for the Novelty-Triggered Jev System-1 gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

from loci.jev_wakeup import (
    Box,
    Choice,
    JevClient,
    JevError,
    MockJevClient,
    Noul,
    NoveltyJevGate,
    RoutingPolicy,
    Score,
    default_questions,
    parse_answer,
    parse_response,
    route_answers,
    systemone_url,
)
from loci.local_client import LocalLociClient

REPO_ROOT = Path(__file__).resolve().parent.parent
VEC_SIZE = 8
ORIGIN = (0.25, 0.25, 0.25)


def _basis(index: int, dim: int = VEC_SIZE) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _make_client(vector_size: int = VEC_SIZE) -> LocalLociClient:
    return LocalLociClient(
        epoch_size_ms=5000,
        spatial_resolution=4,
        vector_size=vector_size,
        decay_lambda=0.0,
        distance="cosine",
    )


def _choice_answer(
    choice: str,
    probabilities: dict[str, float],
    confidence: float,
) -> dict[str, Any]:
    return {
        "type": "choice",
        "choice": choice,
        "probabilities": probabilities,
        "confidence": confidence,
    }


class _RecordingClient:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def systemone(
        self,
        state: Any,
        questions: Any,
        *,
        model: str | None = None,
        assets: Any = None,
        enable_images: bool = False,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "state": state,
                "questions": questions,
                "model": model,
                "assets": assets,
                "enable_images": enable_images,
            }
        )
        return self.response


# ---------------------------------------------------------------------------
# Primitives and URL helpers
# ---------------------------------------------------------------------------


def test_choice_noul_score_box_serialize_to_wire_format() -> None:
    choice = Choice(
        instructions="Route the change.",
        criteria={"act": "act now", "ignore": "do nothing", "escalate": "review"},
    )
    noul = Noul(
        instructions="Is this actionable?",
        criteria={"true": "physical change", "false": "noise"},
    )
    score = Score(instructions="Severity?", criteria=["low", "med", "high"])
    box = Box(instructions="the mug in `photo`")
    assert choice.to_dict()["type"] == "choice"
    assert noul.to_dict()["criteria"]["true"] == "physical change"
    assert score.to_dict()["criteria"] == ["low", "med", "high"]
    assert box.to_dict() == {"type": "box", "instructions": "the mug in `photo`"}


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Choice(instructions="x", criteria={}),
        lambda: Score(instructions="x", criteria=["only-one"]),
        lambda: Score(instructions="x", criteria=[str(i) for i in range(11)]),
        lambda: Noul(instructions="x", criteria={"maybe": "nope"}),
        lambda: Box(instructions=""),
    ],
)
def test_primitive_validation_rejects_bad_questions(factory: Any) -> None:
    with pytest.raises(ValueError):
        factory()


def test_systemone_url_accepts_host_v1_and_full_endpoint() -> None:
    assert systemone_url("https://api.typesafe.ai") == "https://api.typesafe.ai/v1/systemone"
    assert systemone_url("https://api.typesafe.ai/v1") == "https://api.typesafe.ai/v1/systemone"
    assert (
        systemone_url("https://api.typesafe.ai/v1/systemone")
        == "https://api.typesafe.ai/v1/systemone"
    )
    assert (
        systemone_url("http://127.0.0.1:8008", path="/v1/classifier")
        == "http://127.0.0.1:8008/v1/classifier"
    )


def test_parse_choice_noul_score_and_box_answers() -> None:
    choice = parse_answer(_choice_answer("act", {"act": 0.8, "ignore": 0.1, "escalate": 0.1}, 0.77))
    noul = parse_answer({"type": "noul", "noul": 0.91})
    score = parse_answer(
        {
            "type": "score",
            "score": 1.5,
            "legend": {"0": "low", "1": "high"},
            "probabilities": {"0": 0.4, "1": 0.6},
            "confidence": 0.7,
        }
    )
    nested_box = parse_answer(
        {
            "type": "box",
            "box": {"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.5},
            "confidence": 0.9,
        }
    )
    flat_box = parse_answer(
        {"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.5, "confidence": 0.9}
    )
    assert choice.choice == "act"
    assert noul.noul == pytest.approx(0.91)
    assert score.score == pytest.approx(1.5)
    assert nested_box.left == pytest.approx(0.2)
    assert flat_box.right == pytest.approx(0.5)


def test_parse_response_requires_answers_object() -> None:
    with pytest.raises(JevError):
        parse_response({"model": "jev-latest"})


# ---------------------------------------------------------------------------
# Routing thresholds
# ---------------------------------------------------------------------------


def test_route_choice_act_ignore_escalate_thresholds() -> None:
    policy = RoutingPolicy()
    act = route_answers(
        {
            "route": parse_answer(
                _choice_answer("act", {"act": 0.86, "ignore": 0.08, "escalate": 0.06}, 0.84)
            )
        },
        policy,
    )
    ignore = route_answers(
        {
            "route": parse_answer(
                _choice_answer("ignore", {"act": 0.07, "ignore": 0.88, "escalate": 0.05}, 0.86)
            )
        },
        policy,
    )
    low_conf = route_answers(
        {
            "route": parse_answer(
                _choice_answer("act", {"act": 0.80, "ignore": 0.10, "escalate": 0.10}, 0.40)
            )
        },
        policy,
    )
    uncertain = route_answers(
        {
            "route": parse_answer(
                _choice_answer("escalate", {"act": 0.34, "ignore": 0.33, "escalate": 0.33}, 0.60)
            )
        },
        policy,
    )
    assert act.route == "act"
    assert ignore.route == "ignore"
    assert low_conf.route == "escalate" and low_conf.reason == "low_confidence"
    assert uncertain.route == "escalate"


def test_route_noul_and_score_overlays() -> None:
    noul_act = route_answers({"actionable": parse_answer({"type": "noul", "noul": 0.91})})
    noul_ignore = route_answers({"actionable": parse_answer({"type": "noul", "noul": 0.10})})
    noul_mid = route_answers({"actionable": parse_answer({"type": "noul", "noul": 0.50})})
    score_force = route_answers(
        {
            "route": parse_answer(
                _choice_answer("act", {"act": 0.90, "ignore": 0.05, "escalate": 0.05}, 0.88)
            ),
            "severity": parse_answer(
                {
                    "type": "score",
                    "score": 2.8,
                    "legend": {},
                    "probabilities": {"0": 1.0},
                    "confidence": 0.8,
                }
            ),
        }
    )
    noul_override = route_answers(
        {
            "route": parse_answer(
                _choice_answer("act", {"act": 0.90, "ignore": 0.05, "escalate": 0.05}, 0.88)
            ),
            "actionable": parse_answer({"type": "noul", "noul": 0.10}),
        }
    )
    assert noul_act.route == "act"
    assert noul_ignore.route == "ignore"
    assert noul_mid.route == "escalate"
    assert score_force.route == "escalate" and score_force.reason == "score_escalate"
    assert noul_override.route == "ignore"


# ---------------------------------------------------------------------------
# Quiet passes vs novelty-triggered Jev calls
# ---------------------------------------------------------------------------


def test_quiet_pass_does_not_call_jev() -> None:
    mock = MockJevClient()
    gate = NoveltyJevGate(
        jev_client=mock,
        warmup_frames=1,
        vector_size=VEC_SIZE,
        trigger_threshold=0.25,
    )
    seed = gate.observe("empty", ORIGIN, 0, _basis(0), metadata={"label": "empty"})
    quiet = gate.observe("empty", ORIGIN, 1_000, _basis(0), metadata={"label": "empty"})
    assert seed.triggered is False and seed.jev_called is False and seed.route == "quiet"
    assert quiet.triggered is False and quiet.jev_called is False
    assert mock.calls == []
    assert gate.stats.quiet_passes == 2
    assert gate.stats.jev_calls == 0


def test_novelty_triggers_choice_noul_score_questions() -> None:
    mock = MockJevClient()
    gate = NoveltyJevGate(
        jev_client=mock,
        questions=default_questions(),
        warmup_frames=1,
        vector_size=VEC_SIZE,
    )
    gate.observe("empty", ORIGIN, 0, _basis(0), metadata={"label": "empty"})
    decision = gate.observe(
        "mug on desk",
        ORIGIN,
        1_000,
        _basis(1),
        metadata={"label": "mug"},
        observation={"label": "mug", "text": "mug appeared"},
    )
    assert decision.triggered is True
    assert decision.jev_called is True
    assert decision.route == "act"
    assert len(mock.calls) == 1
    asked = mock.calls[0]["questions"]
    assert asked["route"]["type"] == "choice"
    assert asked["actionable"]["type"] == "noul"
    assert asked["severity"]["type"] == "score"
    assert "choice" in decision.answers["route"].to_dict()
    assert decision.answers["actionable"].noul > 0.5
    assert decision.state is not None
    assert "prior" in decision.state and "observation" in decision.state
    assert decision.prior  # recalled the seed observation


def test_box_question_sends_image_asset_and_parses_edges() -> None:
    mock = MockJevClient()
    png = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf"
        b"\xc0\x00\x00\x00\x03\x00\x01\x00\x05\xfe\xd4\xef\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    gate = NoveltyJevGate(
        jev_client=mock,
        include_box=True,
        warmup_frames=1,
        vector_size=VEC_SIZE,
    )
    gate.observe(png, ORIGIN, 0, _basis(0))
    decision = gate.observe(png, ORIGIN, 1_000, _basis(1), image=png)
    assert decision.jev_called is True
    assert mock.calls[0]["enable_images"] is True
    assert mock.calls[0]["assets"]
    assert "locate" in mock.calls[0]["questions"]
    assert decision.answers["locate"].left == pytest.approx(0.30)


def test_routing_act_ignore_escalate_from_injected_answers() -> None:
    def _gate_with(route: str, probs: dict[str, float], confidence: float) -> NoveltyJevGate:
        client = _RecordingClient(
            {
                "model": "jev-test",
                "answers": {
                    "route": _choice_answer(route, probs, confidence),
                    "actionable": {
                        "type": "noul",
                        "noul": 0.9 if route == "act" else 0.1 if route == "ignore" else 0.5,
                    },
                    "severity": {
                        "type": "score",
                        "score": 1.0 if route != "escalate" else 1.2,
                        "legend": {},
                        "probabilities": {},
                        "confidence": confidence,
                    },
                },
            }
        )
        return NoveltyJevGate(
            jev_client=client,
            warmup_frames=0,
            vector_size=VEC_SIZE,
            include_diff=False,
        )

    act = _gate_with("act", {"act": 0.9, "ignore": 0.05, "escalate": 0.05}, 0.88)
    ignore = _gate_with("ignore", {"act": 0.05, "ignore": 0.9, "escalate": 0.05}, 0.88)
    escalate = _gate_with("escalate", {"act": 0.2, "ignore": 0.2, "escalate": 0.6}, 0.40)
    assert act.observe("a", ORIGIN, 0, _basis(0)).route == "act"
    assert ignore.observe("b", ORIGIN, 0, _basis(1)).route == "ignore"
    assert escalate.observe("c", ORIGIN, 0, _basis(2)).route == "escalate"


# ---------------------------------------------------------------------------
# HTTP request / response formatting and errors
# ---------------------------------------------------------------------------


class _JevHandler(BaseHTTPRequestHandler):
    last_headers: dict[str, str] = {}
    last_body: dict[str, Any] = {}
    status = 200
    response_body: dict[str, Any] | bytes = {
        "model": "jev-latest",
        "answers": {
            "route": _choice_answer("act", {"act": 0.9, "ignore": 0.05, "escalate": 0.05}, 0.8)
        },
    }

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).last_headers = {key: value for key, value in self.headers.items()}
        type(self).last_body = json.loads(raw.decode("utf-8"))
        payload = type(self).response_body
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def jev_server() -> Iterator[str]:
    _JevHandler.status = 200
    _JevHandler.response_body = {
        "model": "jev-latest",
        "answers": {
            "billing": {"type": "noul", "noul": 0.98},
        },
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), _JevHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)


def test_http_client_posts_systemone_payload_and_auth(jev_server: str) -> None:
    client = JevClient(base_url=jev_server, api_key="test-key", model="jev-latest")
    response = client.systemone(
        "hello",
        {"billing": Noul(instructions="Is this about billing?")},
    )
    assert urlparse(client.endpoint).path == "/v1/systemone"
    assert _JevHandler.last_body["state"] == "hello"
    assert _JevHandler.last_body["model"] == "jev-latest"
    assert _JevHandler.last_body["questions"]["billing"]["type"] == "noul"
    assert _JevHandler.last_headers["Authorization"] == "Bearer test-key"
    assert _JevHandler.last_headers["Content-Type"] == "application/json"
    assert response.answers["billing"].noul == pytest.approx(0.98)


def test_http_client_omits_auth_when_key_unset(
    jev_server: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    client = JevClient(base_url=jev_server, api_key=None)
    client.systemone("hello", {"billing": {"type": "noul", "instructions": "billing?"}})
    assert "Authorization" not in _JevHandler.last_headers


def test_http_client_sets_images_header_for_box(jev_server: str) -> None:
    _JevHandler.response_body = {
        "model": "jev-1.14.0",
        "answers": {
            "locate": {
                "type": "box",
                "box": {"top": 0.2, "bottom": 0.6, "left": 0.3, "right": 0.7},
                "confidence": 0.9,
            }
        },
    }
    client = JevClient(base_url=jev_server, api_key="k")
    response = client.systemone(
        {"photo": "abc"},
        {"locate": Box(instructions="the mug in `photo`")},
        assets={"abc": {"type": "image", "format": "png", "data_base64": "aaa"}},
        enable_images=True,
    )
    header_map = {key.lower(): value for key, value in _JevHandler.last_headers.items()}
    assert header_map["typesafe-danger-zone-images"] == "true"
    assert "assets" in _JevHandler.last_body
    assert response.answers["locate"].top == pytest.approx(0.2)


def test_http_client_raises_on_http_error(jev_server: str) -> None:
    _JevHandler.status = 401
    _JevHandler.response_body = b'{"error":"unauthorized"}'
    client = JevClient(base_url=jev_server, api_key="bad")
    with pytest.raises(JevError) as excinfo:
        client.systemone("x", {"q": Noul(instructions="?")})
    assert excinfo.value.status_code == 401


def test_http_client_raises_on_invalid_json(jev_server: str) -> None:
    _JevHandler.status = 200
    _JevHandler.response_body = b"not-json"
    client = JevClient(base_url=jev_server)
    with pytest.raises(JevError, match="not JSON"):
        client.systemone("x", {"q": Noul(instructions="?")})


def test_env_defaults_for_base_url_model_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_BASE_URL", "http://127.0.0.1:8008")
    monkeypatch.setenv("TYPESAFE_DEFAULT_MODEL", "jev-local")
    monkeypatch.setenv("TYPESAFE_API_KEY", "env-key")
    client = JevClient()
    assert client.endpoint == "http://127.0.0.1:8008/v1/systemone"
    assert client.model == "jev-local"
    assert client.api_key == "env-key"


def test_rejects_non_http_base_url() -> None:
    with pytest.raises(ValueError, match="http"):
        JevClient(base_url="file:///tmp/jev")


# ---------------------------------------------------------------------------
# Custom client / callable injection
# ---------------------------------------------------------------------------


def test_callable_client_injection() -> None:
    calls: list[dict[str, Any]] = []

    def stub(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload)
        return {
            "model": "stub",
            "answers": {
                "route": _choice_answer(
                    "ignore", {"act": 0.05, "ignore": 0.9, "escalate": 0.05}, 0.9
                ),
                "actionable": {"type": "noul", "noul": 0.1},
                "severity": {
                    "type": "score",
                    "score": 0.2,
                    "legend": {},
                    "probabilities": {},
                    "confidence": 0.9,
                },
            },
        }

    gate = NoveltyJevGate(jev_client=stub, warmup_frames=0, vector_size=VEC_SIZE)
    decision = gate.observe("novel", ORIGIN, 0, _basis(0), metadata={"label": "lighting"})
    assert calls and calls[0]["questions"]["route"]["type"] == "choice"
    assert decision.route == "ignore"


def test_system_one_sdk_style_client() -> None:
    class SdkClient:
        def __init__(self) -> None:
            self.seen: dict[str, Any] | None = None

        def system_one(self, *, state: Any, questions: Any, model: str) -> dict[str, Any]:
            self.seen = {"state": state, "questions": questions, "model": model}
            return {
                "model": model,
                "answers": {
                    name: (
                        _choice_answer("act", {"act": 0.9, "ignore": 0.05, "escalate": 0.05}, 0.9)
                        if getattr(question, "to_dict", None)
                        and question.to_dict()["type"] == "choice"
                        else {"type": "noul", "noul": 0.95}
                        if getattr(question, "to_dict", None)
                        and question.to_dict()["type"] == "noul"
                        else {
                            "type": "score",
                            "score": 1.0,
                            "legend": {},
                            "probabilities": {},
                            "confidence": 0.8,
                        }
                    )
                    for name, question in questions.items()
                },
            }

    sdk = SdkClient()
    gate = NoveltyJevGate(jev_client=sdk, warmup_frames=0, vector_size=VEC_SIZE)
    decision = gate.observe("novel", ORIGIN, 0, _basis(3), metadata={"label": "mug"})
    assert sdk.seen is not None
    assert decision.route == "act"


def test_jev_error_policy_escalate() -> None:
    def boom(_payload: dict[str, Any]) -> dict[str, Any]:
        raise JevError("down")

    gate = NoveltyJevGate(
        jev_client=boom,
        warmup_frames=0,
        vector_size=VEC_SIZE,
        error_policy="escalate",
    )
    decision = gate.observe("novel", ORIGIN, 0, _basis(0))
    assert decision.route == "escalate"
    assert decision.reason == "jev_error"
    assert decision.error is not None
    assert gate.stats.jev_errors == 1


def test_shared_local_client_and_spatial_diff_context() -> None:
    client = _make_client()
    mock = MockJevClient()
    gate = NoveltyJevGate(
        client=client,
        jev_client=mock,
        warmup_frames=1,
        vector_size=VEC_SIZE,
        include_diff=True,
    )
    gate.observe("empty", ORIGIN, 0, _basis(0), metadata={"label": "empty"})
    decision = gate.observe("mug", ORIGIN, 2_000, _basis(1), metadata={"label": "mug"})
    assert decision.jev_called is True
    assert decision.spatial_diff is not None
    assert "summary" in decision.spatial_diff


# ---------------------------------------------------------------------------
# Lazy import, demo, top-level exports
# ---------------------------------------------------------------------------


def test_lazy_import_does_not_load_qdrant_client() -> None:
    stmt = "import sys; from loci import NoveltyJevGate; assert 'qdrant_client' not in sys.modules"
    proc = subprocess.run(
        [sys.executable, "-c", stmt],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_demo_runs_offline_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "jev_gate_demo.py"), "--json", "--mock"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "TYPESAFE_API_KEY": "", "TYPESAFE_BASE_URL": ""},
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "mock"
    assert payload["quiet_passes"] >= 1
    assert payload["jev_calls"] >= 1
    routes = {event["route"] for event in payload["events"]}
    assert "quiet" in routes
    assert "act" in routes
