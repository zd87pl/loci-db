"""Deterministic tests for the memory consolidation noisy-room benchmark."""

from __future__ import annotations

import json

from benchmarks.memory_consolidation_benchmark import (
    _parse_held_out_seeds,
    format_markdown,
    run_benchmark,
)


def test_benchmark_is_deterministic_for_identical_seed() -> None:
    first = run_benchmark(
        seed=42,
        held_out_seeds=(),
        warmup_seconds=20,
        steady_seconds=120,
        forget_phase_hours=18,
        num_bursts=10,
        num_glitches=15,
        num_inplace_moves=2,
        num_relocated_moves=2,
    )
    second = run_benchmark(
        seed=42,
        held_out_seeds=(),
        warmup_seconds=20,
        steady_seconds=120,
        forget_phase_hours=18,
        num_bursts=10,
        num_glitches=15,
        num_inplace_moves=2,
        num_relocated_moves=2,
    )

    assert first == second


def test_benchmark_sanity_and_json_output(tmp_path) -> None:
    output_path = tmp_path / "memory_consolidation_latest.json"

    result = run_benchmark(
        seed=42,
        held_out_seeds=(101, 202),
        output_path=output_path,
    )

    assert output_path.exists()
    persisted = json.loads(output_path.read_text(encoding="utf-8"))
    assert persisted["config"]["seed"] == 42
    assert persisted["config"]["held_out_seeds"] == [101, 202]
    assert persisted["storage"]["raw_observations"] >= 10_000
    assert persisted["storage"]["compression_ratio_total"] > 1.0
    assert persisted["storage"]["compression_ratio_peak"] > 1.0
    assert persisted["storage"]["byte_compression_ratio"] > 1.0
    assert persisted["novelty"]["transient_promoted_count"] == 0
    assert persisted["persistent_move_recall"]["recall"] == 1.0
    assert persisted["ebbinghaus_forgetting"]["forgotten_abandoned"] >= 1
    assert (
        persisted["ebbinghaus_forgetting"]["retained_reinforced"]
        == persisted["ebbinghaus_forgetting"]["expected_reinforced"]
    )
    assert "boundary_flip_rate" in persisted["jitter_diagnostics"]
    assert len(persisted["held_out_seeds"]["runs"]) == 2
    assert "compression_ratio_total" in persisted["held_out_seeds"]["aggregate"]
    neighbor = persisted["neighbor_matching"]
    assert neighbor["policy"]["match_neighbor_cells"] is True
    assert neighbor["train_seed"]["persistent_move_recall"]["recall"] == 1.0
    assert neighbor["train_seed"]["novelty"]["transient_promoted_count"] == 0
    assert (
        neighbor["train_seed"]["jitter_diagnostics"]["excess_promoted_anchors"]
        < persisted["jitter_diagnostics"]["excess_promoted_anchors"]
    )
    assert len(neighbor["held_out_seeds"]["runs"]) == 2
    assert "compression_ratio_peak" in neighbor["held_out_seeds"]["aggregate"]
    assert result["output_path"] == str(output_path)


def test_format_markdown_includes_headline_sections() -> None:
    result = run_benchmark(
        seed=42,
        held_out_seeds=(101,),
        warmup_seconds=20,
        steady_seconds=120,
        forget_phase_hours=18,
        num_bursts=10,
        num_glitches=15,
        num_inplace_moves=2,
        num_relocated_moves=2,
    )

    markdown = format_markdown(result)

    assert "LOCI Memory Consolidation Benchmark" in markdown
    assert "compression ratio (total)" in markdown
    assert "transient suppression vs raw" in markdown
    assert "persistent move recall" in markdown
    assert "boundary-flip rate" in markdown
    assert "Held-out seed aggregate" in markdown
    assert "match_neighbor_cells=True" in markdown
    assert "**Headline:**" in markdown


def test_parse_held_out_seeds_formats() -> None:
    assert _parse_held_out_seeds(None) == (101, 202, 303)
    assert _parse_held_out_seeds([]) == (101, 202, 303)
    assert _parse_held_out_seeds(["11", "22", "33"]) == (11, 22, 33)
    assert _parse_held_out_seeds(["11,22", "33"]) == (11, 22, 33)
