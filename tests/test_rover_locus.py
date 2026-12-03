"""LOCUS fast-path answers (no board): label resolution, phrasing, fall-through to the slow path."""

from __future__ import annotations

import time
from types import SimpleNamespace as N

import pytest

pytest.importorskip("cv2")

from demo_spatial.rover.answer import RoverAnswerer, locus_answer, resolve_label  # noqa: E402

NOW = int(time.time() * 1000)


class FakeLocus:
    ok = True
    last_query_ms = 1.2

    def where(self, label, k=4):
        if label != "chair":
            return []
        return [
            N(label="chair", x_m=2.0, y_m=1.0, z_m=0.4, t_ms=NOW - 40_000, novelty=10),
            N(label="chair", x_m=-1.0, y_m=1.0, z_m=0.4, t_ms=NOW - 300_000, novelty=5),
        ]

    def around(self, x, y, radius_m=25.0, k=32):
        return [
            N(label="tv", x_m=3.0, y_m=-1.0, z_m=1.0, t_ms=NOW - 5_000, novelty=1),
            N(label="chair", x_m=2.0, y_m=1.0, z_m=0.4, t_ms=NOW - 40_000, novelty=1),
            N(label="tv", x_m=3.0, y_m=-1.0, z_m=1.0, t_ms=NOW - 90_000, novelty=1),
        ]


@pytest.mark.parametrize(
    "spoken,label",
    [
        ("chair", "chair"),
        ("the chairs", "chair"),
        ("sofa", "couch"),
        ("my phone", "cell phone"),
        ("red mug", "cup"),
        ("fridge", "refrigerator"),
        ("dragon", None),
    ],
)
def test_resolve_label(spoken, label):
    assert resolve_label(spoken) == label


def test_where_is_answers_from_locus_with_place_time_and_move():
    out = locus_answer(FakeLocus(), "where is the chair?", (0.0, 0.0, 0.0), now_ms=NOW)
    assert out["labels"] == ["chair"]
    assert out["answer"].startswith("The chair is about 2 metres away, ahead on my left.")
    assert "40 seconds ago" in out["answer"] and "Before that" in out["answer"]


def test_unseen_object_and_listing():
    assert (
        locus_answer(FakeLocus(), "where is the backpack", None)["answer"]
        == "I haven't seen a backpack yet."
    )
    out = locus_answer(FakeLocus(), "what did you see?", (0.0, 0.0, 0.0), now_ms=NOW)
    assert out["answer"].startswith("I've seen 2 things: a TV") and out["labels"] == ["tv", "chair"]


def test_other_questions_and_unknown_objects_fall_through():
    assert locus_answer(FakeLocus(), "what changed?", None) is None
    assert locus_answer(FakeLocus(), "where is the dragon?", None) is None
    down = FakeLocus()
    down.ok = False
    assert locus_answer(down, "where is the chair?", None) is None


def test_answerer_uses_locus_first_and_reports_device_time():
    slow = []
    ans = RoverAnswerer(
        None,
        lambda t: slow.append(t) or {"answer": "slow"},
        lambda: (0.0, 0.0, 0.0),
        lambda p: p,
        env={"LOCI_ROVER_LLM": "off"},
        locus=FakeLocus,
    )
    out = ans("where is the chair?")
    assert out["engine"].startswith("LOCUS") and out["device_ms"] == 1.2 and not slow
    assert ans("what changed?")["answer"] == "slow" and slow == ["what changed?"]
