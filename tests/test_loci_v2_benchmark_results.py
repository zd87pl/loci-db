"""Checked-in EmbodiedMemory-Bench LOCI v2 summaries match the published figures."""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "examples" / "embodied_memory_bench" / "results"


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def test_clean_188_headline_numbers() -> None:
    summary = _load("summary_test_clean_188.json")
    assert summary["episodes"]["total"] == 188
    assert summary["files"]["episode_arm_files"] == 752
    assert summary["files"]["missing"] == 0
    arms = summary["arms"]
    assert arms["loci_v2_compact"]["success"] == 81
    assert arms["loci_v2"]["success"] == 75
    assert arms["full_context"]["success"] == 43
    assert arms["full_context_guard"]["success"] == 51
    assert round(arms["loci_v2_compact"]["prompt_tokens_per_episode"]) == 32763
    assert round(arms["loci_v2_compact"]["avg_retrieval_ms"], 1) == 30.9
    for arm in arms.values():
        assert arm["parse_errors"] == 0
        assert arm["infra_errors"] == 0
        assert arm["n"] == 188
    paired = {(row["a"], row["b"]): row["p"] for row in summary["paired_overall"]}
    assert paired[("loci_v2_compact", "full_context")] < 1e-7
    assert paired[("loci_v2_compact", "full_context_guard")] < 3e-5
    assert paired[("loci_v2", "full_context")] < 1e-6
    assert paired[("loci_v2", "full_context_guard")] < 4e-4


def test_excluded_twelve_are_balanced() -> None:
    excluded = _load("excluded_12_test.json")
    assert excluded["count"] == 12
    families = [row["family"] for row in excluded["episodes"]]
    assert families.count("l2_dynamic") == 3
    assert families.count("l2_interaction") == 3
    assert families.count("l2_passive") == 3
    assert families.count("l3_owner_habit") == 3


def test_dev_ablation_isolates_compact_fix() -> None:
    summary = _load("summary_ablation.json")
    arms = summary["n60"]["arms"]
    assert arms["loci_v2"]["success"] == 27
    assert arms["loci_v2_compact_orig"]["success"] == 21
    assert arms["loci_v2_compact_fixed"]["success"] == 26
    assert arms["loci_v2_no_guard"]["success"] == 21
    assert arms["full_context"]["success"] == 19
    passive = summary["passive_15"]
    assert passive["compact_orig"][-1] == 0
    assert passive["compact_fixed"][-1] == 5
