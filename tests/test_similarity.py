"""Vectorised cosine helpers must match the scalar implementations they replaced."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from loci.retrieval import similarity
from loci.retrieval.similarity import best_clamped_cosine, clamped_cosine, cosine_many


@pytest.fixture(autouse=True, params=["scalar", "vectorised"])
def path(request, monkeypatch):
    """Run every test through both the small-input loop and the NumPy path."""
    limit = 10**9 if request.param == "scalar" else 0
    monkeypatch.setattr(similarity, "_SCALAR_MAX_ELEMENTS", limit)
    return request.param


def reference_cosine(a, b) -> float:
    if a is None or b is None or len(a) != len(b) or len(a) == 0:
        return 0.0
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 0.0:
        return 0.0
    similarity = dot / denom
    return similarity if math.isfinite(similarity) else 0.0


def reference_clamped(a, b) -> float:
    return max(0.0, min(1.0, reference_cosine(a, b)))


finite = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@st.composite
def query_and_rows(draw):
    dim = draw(st.integers(min_value=1, max_value=64))
    query = draw(st.lists(finite, min_size=dim, max_size=dim))
    rows = draw(st.lists(st.lists(finite, min_size=dim, max_size=dim), max_size=12))
    return query, rows


@settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(query_and_rows())
def test_cosine_many_matches_reference(case) -> None:
    query, rows = case
    expected = [reference_cosine(query, row) for row in rows]
    np.testing.assert_allclose(cosine_many(query, rows), expected, rtol=1e-9, atol=1e-9)


@settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(query_and_rows())
def test_best_clamped_cosine_matches_reference(case) -> None:
    query, rows = case
    expected = max((reference_clamped(query, row) for row in rows), default=0.0)
    assert best_clamped_cosine(query, rows) == pytest.approx(expected, abs=1e-9)


def test_identical_and_orthogonal_vectors() -> None:
    basis = np.eye(4)
    assert clamped_cosine(basis[0], basis[0]) == pytest.approx(1.0)
    assert clamped_cosine(basis[0], basis[1]) == 0.0


def test_opposite_vectors_clamp_to_zero_but_stay_negative_unclamped() -> None:
    assert clamped_cosine([1.0, 0.0], [-1.0, 0.0]) == 0.0
    assert cosine_many([1.0, 0.0], [[-1.0, 0.0]])[0] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("query", "rows"),
    [
        ([1.0, 2.0], []),
        ([], [[1.0, 2.0]]),
        (None, [[1.0, 2.0]]),
        ([0.0, 0.0], [[1.0, 2.0]]),
        ([1.0, 2.0], [[0.0, 0.0]]),
    ],
)
def test_degenerate_inputs_score_zero(query, rows) -> None:
    assert best_clamped_cosine(query, rows) == 0.0
    assert not cosine_many(query, rows).any()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_values_score_zero(bad: float) -> None:
    assert clamped_cosine([bad, 1.0], [1.0, 1.0]) == 0.0
    assert clamped_cosine([1.0, 1.0], [bad, 1.0]) == 0.0


def test_mismatched_and_missing_rows_score_zero_without_hiding_valid_rows() -> None:
    rows = [[1.0, 0.0, 0.0], None, [1.0, 0.0], [0.6, 0.8, 0.0]]
    scores = cosine_many([1.0, 0.0, 0.0], rows)
    np.testing.assert_allclose(scores, [1.0, 0.0, 0.0, 0.6])


@pytest.mark.parametrize(
    "container",
    [list, tuple, lambda v: np.asarray(v, np.float32), lambda v: np.asarray(v, np.float64)],
)
def test_accepts_sequences_and_arrays(container) -> None:
    query = container([3.0, 4.0])
    rows = [container([3.0, 4.0]), container([4.0, -3.0])]
    np.testing.assert_allclose(cosine_many(query, rows), [1.0, 0.0], atol=1e-7)


def test_accepts_a_2d_array_of_rows() -> None:
    rows = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    expected = np.full(2, math.sqrt(0.5))
    np.testing.assert_allclose(cosine_many([1.0, 1.0], rows), expected, rtol=1e-6)


def test_tiny_but_nonzero_vectors_do_not_divide_by_zero() -> None:
    tiny = 1.5231304357588474e-121
    assert clamped_cosine([tiny], [tiny]) == pytest.approx(1.0)
    assert best_clamped_cosine([tiny, 0.0], [[tiny, 0.0]] * 40) == pytest.approx(1.0)
