"""Render the checked-in EmbodiedMemory-Bench LOCI v2 result figures.

Usage:
    python -m examples.embodied_memory_bench.visualize_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DEFAULT_OUT = HERE / "output" / "embodied_memory_bench_results.png"
DOCS_OUT = HERE.parents[1] / "docs" / "images" / "embodied_memory_bench_results.png"

ARM_ORDER = ("full_context", "full_context_guard", "loci_v2", "loci_v2_compact")
ARM_LABELS = {
    "full_context": "full_context",
    "full_context_guard": "full_context\n+ guard",
    "loci_v2": "loci_v2",
    "loci_v2_compact": "loci_v2\ncompact",
}
FAMILY_ORDER = ("l2_passive", "l2_dynamic", "l2_interaction", "l3_owner_habit")
FAMILY_LABELS = {
    "l2_passive": "Passive",
    "l2_dynamic": "Dynamic",
    "l2_interaction": "Interaction",
    "l3_owner_habit": "Owner habit",
}
COLORS = {
    "full_context": "#6B7280",
    "full_context_guard": "#9CA3AF",
    "loci_v2": "#2563EB",
    "loci_v2_compact": "#0F766E",
}


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def render(out_path: Path) -> Path:
    test = _load("summary_test_clean_188.json")
    ablation = _load("summary_ablation.json")
    arms = test["arms"]

    fig = plt.figure(figsize=(14.5, 9.2), dpi=160, facecolor="#F8FAFC")
    grid = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    ax0 = fig.add_subplot(grid[0, 0])
    successes = [arms[a]["success"] for a in ARM_ORDER]
    rates = [100.0 * arms[a]["sr"] for a in ARM_ORDER]
    bars = ax0.bar(
        [ARM_LABELS[a] for a in ARM_ORDER],
        rates,
        color=[COLORS[a] for a in ARM_ORDER],
        width=0.72,
    )
    for bar, success, rate in zip(bars, successes, rates, strict=True):
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 1.2,
            f"{success}/188\n{rate:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111827",
        )
    ax0.set_ylim(0, 58)
    ax0.set_ylabel("Success rate (%)")
    ax0.set_title("Held-out test: 188 clean episodes")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    ax1 = fig.add_subplot(grid[0, 1])
    tokens = [arms[a]["prompt_tokens_per_episode"] / 1000.0 for a in ARM_ORDER]
    bars = ax1.bar(
        [ARM_LABELS[a] for a in ARM_ORDER],
        tokens,
        color=[COLORS[a] for a in ARM_ORDER],
        width=0.72,
    )
    for bar, tok in zip(bars, tokens, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            tok + 1.4,
            f"{tok:.1f}k",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax1.set_ylabel("Prompt tokens / episode (thousands)")
    ax1.set_title("Compact cuts prompt tokens 52.7% vs full_context")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2 = fig.add_subplot(grid[1, 0])
    x = range(len(FAMILY_ORDER))
    width = 0.18
    for i, arm in enumerate(ARM_ORDER):
        vals = [100.0 * arms[arm]["by_family"][fam]["sr"] for fam in FAMILY_ORDER]
        ax2.bar(
            [xi + (i - 1.5) * width for xi in x],
            vals,
            width=width,
            color=COLORS[arm],
            label=arm,
        )
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([FAMILY_LABELS[f] for f in FAMILY_ORDER])
    ax2.set_ylabel("Success rate (%)")
    ax2.set_ylim(0, 98)
    ax2.set_title("Family breakdown (47 episodes each)")
    ax2.legend(frameon=False, fontsize=8, ncol=4, loc="upper center")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax3 = fig.add_subplot(grid[1, 1])
    abl_arms = (
        "full_context",
        "full_context_guard",
        "loci_v2_no_guard",
        "loci_v2",
        "loci_v2_compact_orig",
        "loci_v2_compact_fixed",
    )
    abl_labels = (
        "full_context",
        "full_context\n+ guard",
        "loci_v2\nno guard",
        "loci_v2",
        "compact\noriginal",
        "compact\nfixed",
    )
    abl_success = [ablation["n60"]["arms"][a]["success"] for a in abl_arms]
    abl_colors = ["#6B7280", "#9CA3AF", "#93C5FD", "#2563EB", "#F59E0B", "#0F766E"]
    bars = ax3.bar(abl_labels, abl_success, color=abl_colors, width=0.72)
    for bar, success in zip(bars, abl_success, strict=True):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            success + 0.4,
            f"{success}/60",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax3.set_ylim(0, 36)
    ax3.set_ylabel("Successes")
    ax3.set_title("Dev ablation (60 episodes): guard + compact fix")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle(
        "LOCI v2 on EmbodiedMemory-Bench  ·  Qwen3-VL-8B-Instruct  ·  AI2-THOR 5.0.0",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.5,
        0.015,
        "Clean held-out split excludes 12 dev-exposed test episodes (3 per family). "
        "Paired McNemar: compact vs full_context p=3.24e-8. "
        "Interaction remains near zero across all arms. Source: summary_test_clean_188.json.",
        ha="center",
        fontsize=8,
        color="#475569",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--also-docs",
        action="store_true",
        help="Also write docs/images/embodied_memory_bench_results.png",
    )
    args = parser.parse_args(argv)
    path = render(args.out)
    print(path)
    if args.also_docs:
        docs_path = render(DOCS_OUT)
        print(docs_path)


if __name__ == "__main__":
    main()
