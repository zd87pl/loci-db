"""Publication-grade dark-theme charts and telemetry demo video for LOCI x MuJoCo.

All plots, KPIs, and video frames are rendered strictly from real benchmark
outputs and real MuJoCo RGB frames. Nothing is fabricated or stubbed.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Colorblind-safe dark-slate palette
# ---------------------------------------------------------------------------
BG_MAIN = "#0B0F17"
BG_VIDEO = "#070B12"
BG_HEADER = "#0C121E"
BG_PANEL = "#131A26"
BG_CARD = "#101724"
BG_VIEWPORT = "#090E18"
BORDER = "#263142"
BORDER_SUBTLE = "#1E293B"
GRID_COLOR = "#1F293A"

TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"
TEXT_DIM = "#64748B"

COLOR_LOCI = "#22D3EE"  # Cyan
COLOR_BASELINE = "#F97316"  # Coral / amber
COLOR_SAVINGS = "#34D399"  # Emerald
COLOR_F1 = "#A78BFA"  # Violet
COLOR_SPIKE = "#FB7185"  # Rose
COLOR_SKY = "#38BDF8"  # Sky blue
COLOR_WARN = "#FBBF24"  # Amber

VIDEO_W = 1280
VIDEO_H = 720


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _hex_rgba(hex_color: str, alpha: int) -> tuple[int, int, int, int]:
    r, g, b = _hex_rgb(hex_color)
    return (r, g, b, max(0, min(255, alpha)))


def _blend_rgb(c1: str, c2: str, t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _hex_rgb(c1)
    r2, g2, b2 = _hex_rgb(c2)
    return (
        int(round(r1 + (r2 - r1) * t)),
        int(round(g1 + (g2 - g1) * t)),
        int(round(b1 + (b2 - b1) * t)),
    )


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _safe_array(values: Any) -> np.ndarray:
    if values is None:
        return np.zeros(0, dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64).ravel()
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_meta(results: dict[str, Any]) -> dict[str, Any]:
    meta = results.get("metadata")
    return meta if isinstance(meta, dict) else {}


def _meta_get(results: dict[str, Any], key: str, default: Any = None) -> Any:
    meta = _extract_meta(results)
    if key in meta and meta[key] is not None:
        return meta[key]
    if key in results and results[key] is not None:
        return results[key]
    return default


def _extract_sections(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rl = results.get("rl") if isinstance(results.get("rl"), dict) else {}
    if not rl and "arms" in results:
        rl = results
    patrol = results.get("patrol") if isinstance(results.get("patrol"), dict) else {}
    if not patrol and "passes" in results:
        patrol = results
    return rl, patrol


def _pct_from_unit(val: float) -> float:
    return val * 100.0


# ---------------------------------------------------------------------------
# Font discovery (graceful macOS -> Linux -> PIL default fallback)
# ---------------------------------------------------------------------------
_SANS_REGULAR_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
    ("/System/Library/Fonts/Helvetica.ttc", 0),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", 0),
)

_SANS_MEDIUM_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
)

_SANS_BOLD_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    ("/System/Library/Fonts/Helvetica.ttc", 1),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
)

_MONO_REGULAR_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/System/Library/Fonts/Monaco.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
)

_MONO_BOLD_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/Menlo.ttc", 1),
    ("/System/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
)


@lru_cache(maxsize=64)
def _load_font(style: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates_map = {
        "regular": _SANS_REGULAR_CANDIDATES,
        "medium": _SANS_MEDIUM_CANDIDATES,
        "bold": _SANS_BOLD_CANDIDATES,
        "mono": _MONO_REGULAR_CANDIDATES,
        "mono_bold": _MONO_BOLD_CANDIDATES,
    }
    for path, idx in candidates_map.get(style, _SANS_REGULAR_CANDIDATES):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Matplotlib publication-grade 2x2 benchmark figure
# ---------------------------------------------------------------------------
def _configure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica Neue",
                "Avenir Next",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": True,
            "figure.facecolor": BG_MAIN,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "text.color": TEXT_PRIMARY,
            "legend.frameon": True,
            "legend.facecolor": "#0E1420",
            "legend.edgecolor": BORDER,
            "legend.fontsize": 8.2,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.75,
            "savefig.facecolor": BG_MAIN,
        }
    )


def _style_axis(ax: Any, *, grid_axis: str = "y") -> None:
    ax.set_facecolor(BG_PANEL)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(BORDER)
        ax.spines[spine_name].set_linewidth(0.95)
    ax.tick_params(colors=TEXT_MUTED, length=3.5, width=0.8)
    ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.65, color=GRID_COLOR, alpha=0.85)
    ax.set_axisbelow(True)


def _add_card_backdrop(
    fig: Any, axes_list: list[Any], *, pad_x: float = 0.012, pad_y: float = 0.018
) -> None:
    """Draw subtle rounded card frames behind grouped axes for a polished dashboard look."""
    fig.canvas.draw()
    xs0 = [ax.get_position().x0 for ax in axes_list]
    ys0 = [ax.get_position().y0 for ax in axes_list]
    xs1 = [ax.get_position().x1 for ax in axes_list]
    ys1 = [ax.get_position().y1 for ax in axes_list]
    # Include generous room for titles, y-labels, and x-labels
    x0 = max(0.010, min(xs0) - pad_x)
    y0 = max(0.056, min(ys0) - pad_y * 3.4)
    x1 = min(0.990, max(xs1) + pad_x)
    y1 = min(0.878, max(ys1) + pad_y * 2.35)
    for ax in axes_list:
        ax.set_zorder(2)
        ax.patch.set_visible(True)
    patch = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor="#0F1623",
        edgecolor=BORDER,
        linewidth=1.0,
        zorder=-1,
    )
    # Insert at front of figure patches and force figure background behind it
    fig.patches.insert(0, patch)


def _plot_panel_a_coverage(ax: Any, rl: dict[str, Any]) -> None:
    _style_axis(ax, grid_axis="both")
    arms = rl.get("arms", {}) if isinstance(rl.get("arms"), dict) else {}
    base_agg = arms.get("baseline", {}).get("aggregate", {})
    loci_agg = arms.get("loci", {}).get("aggregate", {})
    cfg = rl.get("config", {}) if isinstance(rl.get("config"), dict) else {}

    base_mean = _safe_array(base_agg.get("coverage_curve_mean"))
    base_std = _safe_array(base_agg.get("coverage_curve_std"))
    loci_mean = _safe_array(loci_agg.get("coverage_curve_mean"))
    loci_std = _safe_array(loci_agg.get("coverage_curve_std"))

    n_ep = max(len(base_mean), len(loci_mean))
    if n_ep == 0:
        ax.text(0.5, 0.5, "No RL coverage data", ha="center", va="center", color=TEXT_MUTED)
        ax.set_title(
            "A. Multi-Seed RL Exploration Coverage", loc="left", fontsize=11, fontweight="bold"
        )
        return

    episodes = np.arange(1, n_ep + 1)
    if len(base_std) != len(base_mean):
        base_std = np.zeros_like(base_mean)
    if len(loci_std) != len(loci_mean):
        loci_std = np.zeros_like(loci_mean)

    final_window = min(n_ep, max(1, _safe_int(cfg.get("final_window", 10), 10)))
    win_start = n_ep - final_window + 0.5
    ax.axvspan(win_start, n_ep + 0.4, color=COLOR_LOCI, alpha=0.06, zorder=0.5)
    ax.axvline(win_start, color=TEXT_DIM, linestyle=":", linewidth=1.0, zorder=0.6)

    if len(base_mean) > 0:
        ep_b = episodes[: len(base_mean)]
        ax.fill_between(
            ep_b,
            np.clip(base_mean - base_std, 0.0, 100.0),
            np.clip(base_mean + base_std, 0.0, 100.0),
            color=COLOR_BASELINE,
            alpha=0.17,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            ep_b,
            base_mean,
            color=COLOR_BASELINE,
            linewidth=2.2,
            label="Baseline (Sparse)",
            zorder=3,
        )

    if len(loci_mean) > 0:
        ep_l = episodes[: len(loci_mean)]
        ax.fill_between(
            ep_l,
            np.clip(loci_mean - loci_std, 0.0, 100.0),
            np.clip(loci_mean + loci_std, 0.0, 100.0),
            color=COLOR_LOCI,
            alpha=0.19,
            linewidth=0,
            zorder=2,
        )
        ax.plot(
            ep_l,
            loci_mean,
            color=COLOR_LOCI,
            linewidth=2.5,
            label="LOCI (Intrinsic Fitness)",
            zorder=4,
        )

    y_hi = max(
        float(np.max(base_mean + base_std)) if len(base_mean) else 10.0,
        float(np.max(loci_mean + loci_std)) if len(loci_mean) else 10.0,
        15.0,
    )
    ax.set_xlim(0.8, n_ep + 0.4)
    y_upper = min(116.0, max(y_hi * 1.24, 22.0))
    ax.set_ylim(0.0, y_upper)
    if y_upper > 100.0:
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Episode", fontsize=9.2, labelpad=5)
    ax.set_ylabel("Arena Coverage (%)", fontsize=9.2, labelpad=5)
    ax.set_title(
        "A. Multi-Seed RL Exploration Coverage  (mean ± 1 std)",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )

    ax.text(
        win_start + (n_ep + 0.4 - win_start) / 2.0,
        ax.get_ylim()[1] * 0.965,
        f"Last {final_window} ep",
        ha="center",
        va="top",
        fontsize=7.6,
        color=TEXT_MUTED,
        fontfamily="monospace",
    )

    loci_fin_m = _safe_float(loci_agg.get("final_coverage_mean"))
    loci_fin_s = _safe_float(loci_agg.get("final_coverage_std"))
    base_fin_m = _safe_float(base_agg.get("final_coverage_mean"))
    base_fin_s = _safe_float(base_agg.get("final_coverage_std"))
    delta_pp = loci_fin_m - base_fin_m
    delta_color = COLOR_SAVINGS if delta_pp >= 0 else COLOR_SPIKE
    sign = "+" if delta_pp >= 0 else ""

    badge_text = (
        f"Final {final_window}-ep mean ± std\n"
        f"LOCI: {loci_fin_m:.1f} ± {loci_fin_s:.1f}%\n"
        f"Base: {base_fin_m:.1f} ± {base_fin_s:.1f}%\n"
        f"Δ: {sign}{delta_pp:.1f} pp"
    )
    ax.text(
        0.025,
        0.955,
        badge_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        fontfamily="monospace",
        color=TEXT_PRIMARY,
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#0B111C",
            "edgecolor": delta_color,
            "linewidth": 0.9,
            "alpha": 0.92,
        },
        zorder=5,
    )

    leg = ax.legend(loc="lower right", frameon=True, fontsize=8.0)
    leg.get_frame().set_alpha(0.92)


def _plot_panel_b_target_search(ax_curve: Any, ax_steps: Any, rl: dict[str, Any]) -> None:
    _style_axis(ax_curve, grid_axis="both")
    _style_axis(ax_steps, grid_axis="y")

    arms = rl.get("arms", {}) if isinstance(rl.get("arms"), dict) else {}
    base_agg = arms.get("baseline", {}).get("aggregate", {})
    loci_agg = arms.get("loci", {}).get("aggregate", {})
    cfg = rl.get("config", {}) if isinstance(rl.get("config"), dict) else {}
    max_steps = max(1, _safe_int(cfg.get("max_steps", 60), 60))
    final_window = max(1, _safe_int(cfg.get("final_window", 10), 10))

    base_s = _safe_array(base_agg.get("success_curve_mean")) * 100.0
    base_s_std = _safe_array(base_agg.get("success_curve_std")) * 100.0
    loci_s = _safe_array(loci_agg.get("success_curve_mean")) * 100.0
    loci_s_std = _safe_array(loci_agg.get("success_curve_std")) * 100.0

    n_ep = max(len(base_s), len(loci_s))
    if n_ep > 0:
        episodes = np.arange(1, n_ep + 1)
        if len(base_s_std) != len(base_s):
            base_s_std = np.zeros_like(base_s)
        if len(loci_s_std) != len(loci_s):
            loci_s_std = np.zeros_like(loci_s)

        if len(base_s) > 0:
            ep_b = episodes[: len(base_s)]
            ax_curve.fill_between(
                ep_b,
                np.clip(base_s - base_s_std, 0.0, 100.0),
                np.clip(base_s + base_s_std, 0.0, 100.0),
                color=COLOR_BASELINE,
                alpha=0.16,
                linewidth=0,
            )
            ax_curve.plot(ep_b, base_s, color=COLOR_BASELINE, linewidth=2.1, label="Baseline")
        if len(loci_s) > 0:
            ep_l = episodes[: len(loci_s)]
            ax_curve.fill_between(
                ep_l,
                np.clip(loci_s - loci_s_std, 0.0, 100.0),
                np.clip(loci_s + loci_s_std, 0.0, 100.0),
                color=COLOR_LOCI,
                alpha=0.18,
                linewidth=0,
            )
            ax_curve.plot(ep_l, loci_s, color=COLOR_LOCI, linewidth=2.4, label="LOCI")

        y_top = max(
            float(np.max(base_s + base_s_std)) if len(base_s) else 20.0,
            float(np.max(loci_s + loci_s_std)) if len(loci_s) else 20.0,
            20.0,
        )
        ax_curve.set_xlim(0.8, n_ep + 0.4)
        s_upper = min(116.0, max(y_top * 1.25, 32.0))
        ax_curve.set_ylim(-2.0, s_upper)
        if s_upper > 100.0:
            ax_curve.set_yticks([0, 20, 40, 60, 80, 100])
        ax_curve.legend(loc="upper left", fontsize=7.8, frameon=True)
    else:
        ax_curve.text(0.5, 0.5, "No success curve", ha="center", va="center", color=TEXT_MUTED)

    ax_curve.set_xlabel("Episode", fontsize=9.0, labelpad=5)
    ax_curve.set_ylabel("Target Success Rate (%)", fontsize=9.0, labelpad=4)
    ax_curve.set_title(
        "B. Target-Search Success Rate",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )

    loci_succ = _safe_float(loci_agg.get("final_success_mean")) * 100.0
    base_succ = _safe_float(base_agg.get("final_success_mean")) * 100.0
    d_succ = loci_succ - base_succ
    d_col = COLOR_SAVINGS if d_succ >= 0 else COLOR_SPIKE
    sign = "+" if d_succ >= 0 else ""
    ax_curve.text(
        0.97,
        0.95,
        f"Final {final_window}-ep\n{loci_succ:.0f}% vs {base_succ:.0f}% ({sign}{d_succ:.0f} pp)",
        transform=ax_curve.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        fontfamily="monospace",
        color=TEXT_PRIMARY,
        bbox={
            "boxstyle": "round,pad=0.34",
            "facecolor": "#0B111C",
            "edgecolor": d_col,
            "linewidth": 0.85,
            "alpha": 0.90,
        },
    )

    # Right sub-panel: Final-window mean steps to target (+/- 1 std)
    base_steps_m = _safe_float(base_agg.get("final_steps_mean"))
    base_steps_s = _safe_float(base_agg.get("final_steps_std"))
    loci_steps_m = _safe_float(loci_agg.get("final_steps_mean"))
    loci_steps_s = _safe_float(loci_agg.get("final_steps_std"))

    xs = np.array([0, 1])
    means = [base_steps_m, loci_steps_m]
    stds = [base_steps_s, loci_steps_s]
    colors = [COLOR_BASELINE, COLOR_LOCI]

    bars = ax_steps.bar(xs, means, width=0.56, color=colors, alpha=0.9, edgecolor="none", zorder=3)
    ax_steps.errorbar(
        xs,
        means,
        yerr=stds,
        fmt="none",
        ecolor=TEXT_SECONDARY,
        elinewidth=1.3,
        capsize=4.5,
        capthick=1.2,
        zorder=4,
    )
    ax_steps.axhline(max_steps, color=TEXT_DIM, linestyle=":", linewidth=0.9, zorder=1)
    y_lim_steps = max(
        max_steps * 1.32, max(m + s for m, s in zip(means, stds, strict=True)) * 1.40, 10.0
    )
    ax_steps.set_ylim(0.0, y_lim_steps)
    ax_steps.set_xticks(xs)
    ax_steps.set_xticklabels(
        ["Base", "LOCI"], fontsize=8.8, fontweight="bold", color=TEXT_SECONDARY
    )
    ax_steps.set_ylabel("Mean Steps / Ep", fontsize=8.8, labelpad=3)
    ax_steps.set_title(
        f"Steps (Last {final_window} ep · cap {max_steps})",
        loc="left",
        fontsize=8.8,
        fontweight="bold",
        pad=10,
    )

    for bar, m, s in zip(bars, means, stds, strict=True):
        ax_steps.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + y_lim_steps * 0.03,
            f"{m:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=TEXT_PRIMARY,
            fontfamily="monospace",
        )

    saved_steps = base_steps_m - loci_steps_m
    if abs(saved_steps) >= 0.05:
        badge_col = COLOR_SAVINGS if saved_steps > 0 else TEXT_MUTED
        lbl = f"−{saved_steps:.1f} st" if saved_steps > 0 else f"+{abs(saved_steps):.1f} st"
        ax_steps.text(
            0.5,
            0.945,
            lbl,
            transform=ax_steps.transAxes,
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            fontfamily="monospace",
            color=badge_col,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#0B111C",
                "edgecolor": badge_col,
                "linewidth": 0.85,
                "alpha": 0.94,
            },
            zorder=5,
        )


def _plot_panel_c_vlm_calls(ax: Any, patrol: dict[str, Any]) -> None:
    _style_axis(ax, grid_axis="y")
    passes = patrol.get("passes", []) if isinstance(patrol.get("passes"), list) else []
    totals = patrol.get("totals", {}) if isinstance(patrol.get("totals"), dict) else {}

    labels: list[str] = []
    base_vals: list[int] = []
    loci_vals: list[int] = []
    saved_pcts: list[float] = []

    for p in passes:
        pid = _safe_int(p.get("pass_id"), 0)
        b = _safe_int(p.get("vlm_calls_baseline"), 0)
        lo = _safe_int(p.get("vlm_calls_loci"), 0)
        sv = (b - lo) / b * 100.0 if b > 0 else _safe_float(p.get("vlm_calls_saved_pct"), 0.0)
        tag = "Map" if pid == 1 else "Mutated"
        labels.append(f"Pass {pid}\n({tag})")
        base_vals.append(b)
        loci_vals.append(lo)
        saved_pcts.append(sv)

    p23_b = _safe_int(totals.get("pass23_vlm_calls_baseline"), 0)
    p23_l = _safe_int(totals.get("pass23_vlm_calls_loci"), 0)
    if p23_b > 0:
        p23_sv = (p23_b - p23_l) / p23_b * 100.0
        labels.append("Total\n(P2 + P3)")
        base_vals.append(p23_b)
        loci_vals.append(p23_l)
        saved_pcts.append(p23_sv)

    if not labels:
        ax.text(0.5, 0.5, "No patrol pass data", ha="center", va="center", color=TEXT_MUTED)
        ax.set_title(
            "C. VLM / Oracle Calls per Patrol Pass", loc="left", fontsize=10.8, fontweight="bold"
        )
        return

    x = np.arange(len(labels))
    w = 0.34
    bars_b = ax.bar(
        x - w / 2.0,
        base_vals,
        width=w,
        color=COLOR_BASELINE,
        alpha=0.88,
        label="Baseline (Always-VLM)",
        zorder=3,
    )
    bars_l = ax.bar(
        x + w / 2.0,
        loci_vals,
        width=w,
        color=COLOR_LOCI,
        alpha=0.94,
        label="LOCI (Novelty-Gated)",
        zorder=3,
    )

    # Subtle separator before Total (P2+P3)
    if p23_b > 0 and len(passes) >= 1:
        ax.axvline(len(passes) - 0.5, color=BORDER, linestyle="--", linewidth=1.1, zorder=1)

    y_max = max(max(base_vals), max(loci_vals), 1)
    ax.set_ylim(0, y_max * 1.30)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6, color=TEXT_SECONDARY)
    ax.set_ylabel("VLM / Oracle Calls", fontsize=9.2, labelpad=5)
    ax.set_title(
        "C. VLM / Oracle Calls per Patrol Pass  (Real LOS Oracle)",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )

    for b_bar, b_val in zip(bars_b, base_vals, strict=True):
        ax.text(
            b_bar.get_x() + b_bar.get_width() / 2.0,
            b_val + y_max * 0.022,
            f"{b_val}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=COLOR_BASELINE,
            fontfamily="monospace",
        )

    for i, (l_bar, l_val, sv) in enumerate(zip(bars_l, loci_vals, saved_pcts, strict=True)):
        cx = l_bar.get_x() + l_bar.get_width() / 2.0
        ax.text(
            cx,
            l_val + y_max * 0.022,
            f"{l_val}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=COLOR_LOCI,
            fontfamily="monospace",
        )
        if i == 0 and sv < 1.0:
            pill_lbl = "init"
            pill_col = TEXT_DIM
        elif sv > 0.0:
            pill_lbl = f"−{sv:.1f}%"
            pill_col = COLOR_SAVINGS
        else:
            pill_lbl = "0%"
            pill_col = TEXT_MUTED
        pill_y = l_val + y_max * 0.115
        ax.text(
            cx,
            pill_y,
            pill_lbl,
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            fontfamily="monospace",
            color=pill_col,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "#0B111C",
                "edgecolor": pill_col,
                "linewidth": 0.8,
                "alpha": 0.92,
            },
            zorder=5,
        )

    ax.legend(loc="upper left", fontsize=8.0, frameon=True)


def _plot_panel_d_detection_and_recall(
    ax_cd: Any,
    ax_rec: Any,
    patrol: dict[str, Any],
) -> None:
    _style_axis(ax_cd, grid_axis="y")
    _style_axis(ax_rec, grid_axis="y")

    cd = (
        patrol.get("change_detection", {})
        if isinstance(patrol.get("change_detection"), dict)
        else {}
    )
    ev = cd.get("event_level", {}) if isinstance(cd.get("event_level"), dict) else {}
    st = cd.get("step_level", {}) if isinstance(cd.get("step_level"), dict) else {}

    metrics = ["Precision", "Recall", "F1"]
    ev_vals = [
        _pct_from_unit(_safe_float(ev.get("precision"))),
        _pct_from_unit(_safe_float(ev.get("recall"))),
        _pct_from_unit(_safe_float(ev.get("f1"))),
    ]
    st_vals = [
        _pct_from_unit(_safe_float(st.get("precision"))),
        _pct_from_unit(_safe_float(st.get("recall"))),
        _pct_from_unit(_safe_float(st.get("f1"))),
    ]

    x = np.arange(len(metrics))
    w = 0.34
    bars_ev = ax_cd.bar(
        x - w / 2.0,
        ev_vals,
        width=w,
        color=COLOR_LOCI,
        alpha=0.92,
        label="Event-Level",
        zorder=3,
    )
    bars_st = ax_cd.bar(
        x + w / 2.0,
        st_vals,
        width=w,
        color=COLOR_F1,
        alpha=0.90,
        label="Step-Level",
        zorder=3,
    )

    ax_cd.set_ylim(0, 144)
    ax_cd.set_yticks([0, 20, 40, 60, 80, 100])
    ax_cd.set_xticks(x)
    ax_cd.set_xticklabels(metrics, fontsize=8.8, fontweight="bold", color=TEXT_SECONDARY)
    ax_cd.set_ylabel("Score (%)", fontsize=9.0, labelpad=4)
    ax_cd.set_title(
        "D. Change Detection (P / R / F1)",
        loc="left",
        fontsize=10.6,
        fontweight="bold",
        pad=10,
    )

    for b, v in zip(bars_ev, ev_vals, strict=True):
        ax_cd.text(
            b.get_x() + b.get_width() / 2.0,
            v + 2.5,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=COLOR_LOCI,
            fontfamily="monospace",
        )
    for b, v in zip(bars_st, st_vals, strict=True):
        ax_cd.text(
            b.get_x() + b.get_width() / 2.0,
            v + 2.5,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=COLOR_F1,
            fontfamily="monospace",
        )

    ev_tp, ev_fp, ev_fn = _safe_int(ev.get("tp")), _safe_int(ev.get("fp")), _safe_int(ev.get("fn"))
    ax_cd.text(
        0.025,
        0.96,
        f"Events: TP={ev_tp} FP={ev_fp} FN={ev_fn}",
        transform=ax_cd.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        fontfamily="monospace",
        color=TEXT_MUTED,
    )
    ax_cd.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.895),
        ncol=2,
        fontsize=7.5,
        frameon=True,
        columnspacing=1.0,
        handlelength=1.4,
    )

    # Right sub-panel: 4D Recall Navigation Steps Saved
    rec = patrol.get("recall_summary", {}) if isinstance(patrol.get("recall_summary"), dict) else {}
    rec_base = _safe_int(rec.get("total_nav_steps_baseline"), 0)
    rec_loci = _safe_int(rec.get("total_nav_steps_loci"), 0)
    saved_pct = (
        (rec_base - rec_loci) / rec_base * 100.0
        if rec_base > 0
        else _safe_float(rec.get("nav_steps_saved_pct"), 0.0)
    )
    loc_err = _safe_float(rec.get("mean_localization_error_m"), 0.0)
    hit_rate = _pct_from_unit(_safe_float(rec.get("recall_hit_rate"), 0.0))

    rx = np.array([0, 1])
    rvals = [rec_base, rec_loci]
    rbars = ax_rec.bar(
        rx,
        rvals,
        width=0.56,
        color=[COLOR_BASELINE, COLOR_LOCI],
        alpha=0.92,
        zorder=3,
    )
    ry_max = max(rec_base, rec_loci, 1)
    ax_rec.set_ylim(0, ry_max * 1.54)
    ax_rec.set_xticks(rx)
    ax_rec.set_xticklabels(
        ["Blind\nSweep", "LOCI\n4D+A*"], fontsize=8.4, fontweight="bold", color=TEXT_SECONDARY
    )
    ax_rec.set_ylabel("Total Nav Steps", fontsize=8.8, labelpad=3)
    ax_rec.set_title(
        "4D Recall Nav Steps",
        loc="left",
        fontsize=9.6,
        fontweight="bold",
        pad=10,
    )

    for bar, v in zip(rbars, rvals, strict=True):
        ax_rec.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + ry_max * 0.03,
            f"{v}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=TEXT_PRIMARY,
            fontfamily="monospace",
        )

    pill_col = COLOR_SAVINGS if saved_pct > 0 else TEXT_MUTED
    ax_rec.text(
        0.5,
        0.945,
        f"−{saved_pct:.1f}% steps" if saved_pct > 0 else f"{saved_pct:.1f}% steps",
        transform=ax_rec.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        fontfamily="monospace",
        color=pill_col,
        bbox={
            "boxstyle": "round,pad=0.30",
            "facecolor": "#0B111C",
            "edgecolor": pill_col,
            "linewidth": 0.9,
            "alpha": 0.94,
        },
        zorder=5,
    )
    ax_rec.text(
        0.5,
        0.825,
        f"err {loc_err:.2f}m · hit {hit_rate:.0f}%",
        transform=ax_rec.transAxes,
        ha="center",
        va="top",
        fontsize=7.0,
        fontfamily="monospace",
        color=TEXT_MUTED,
    )


def render_benchmark_chart(results: dict[str, Any], output_path: str | Path) -> Path:
    """Render a publication-grade 2x2 dark-theme summary chart from benchmark results."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib_style()

    rl, patrol = _extract_sections(results)

    fig = plt.figure(figsize=(14.0, 9.2), dpi=200, facecolor=BG_MAIN)
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.062,
        right=0.972,
        top=0.835,
        bottom=0.105,
        wspace=0.22,
        hspace=0.38,
    )

    ax_a = fig.add_subplot(outer[0, 0])
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 1], width_ratios=[1.55, 1.0], wspace=0.34
    )
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    ax_c = fig.add_subplot(outer[1, 0])
    gs_d = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1, 1], width_ratios=[1.35, 1.0], wspace=0.34
    )
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[0, 1])

    _plot_panel_a_coverage(ax_a, rl)
    _plot_panel_b_target_search(ax_b1, ax_b2, rl)
    _plot_panel_c_vlm_calls(ax_c, patrol)
    _plot_panel_d_detection_and_recall(ax_d1, ax_d2, patrol)

    # Header title block
    mode = str(_meta_get(results, "mode", "full")).upper()
    fig.text(
        0.042,
        0.948,
        "LOCI × MuJoCo Benchmark  —  4D Spatial Memory & Intrinsic Curiosity",
        fontsize=17.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        ha="left",
        va="center",
    )
    fig.text(
        0.042,
        0.910,
        (
            "Real MuJoCo 3D physics · 4-room multi-object patrol · "
            "LocalLociClient + PredictThenRetrieve (zero mocks)"
        ),
        fontsize=10.0,
        color=TEXT_MUTED,
        ha="left",
        va="center",
    )

    rl_cfg = rl.get("config", {}) if isinstance(rl.get("config"), dict) else {}
    seeds = rl_cfg.get("seeds") or _meta_get(results, "rl_seeds") or []
    n_seeds = (
        len(seeds)
        if isinstance(seeds, (list, tuple))
        else _safe_int(seeds, _safe_int(rl_cfg.get("num_seeds"), 0))
    )
    episodes = _safe_int(rl_cfg.get("episodes"), 0)
    badge_color = COLOR_LOCI if mode == "FULL" else COLOR_WARN
    fig.text(
        0.972,
        0.935,
        f"  {mode}  ·  {n_seeds} SEEDS  ",
        fontsize=8.6,
        fontweight="bold",
        fontfamily="monospace",
        color=badge_color,
        ha="right",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#0E1624",
            "edgecolor": badge_color,
            "linewidth": 1.1,
        },
    )

    # Subtle accent rule under header
    line_ax = fig.add_axes((0.042, 0.888, 0.930, 0.0025))
    line_ax.set_axis_off()
    grad = np.linspace(0.0, 1.0, 256).reshape(1, -1)
    c1 = np.array(_hex_rgb(COLOR_LOCI), dtype=np.float64) / 255.0
    c2 = np.array(_hex_rgb(COLOR_SAVINGS), dtype=np.float64) / 255.0
    c3 = np.array(_hex_rgb("#1E293B"), dtype=np.float64) / 255.0
    strip = np.where(
        grad[:, :, None] < 0.45,
        c1 + (c2 - c1) * (grad[:, :, None] / 0.45),
        c2 + (c3 - c2) * ((grad[:, :, None] - 0.45) / 0.55),
    )
    line_ax.imshow(strip, aspect="auto")

    # Footer metadata
    patrol_cfg = patrol.get("config", {}) if isinstance(patrol.get("config"), dict) else {}
    tau = _safe_float(patrol_cfg.get("novelty_threshold"), 0.0)
    loci_stats = (
        patrol.get("loci_query_stats", {})
        if isinstance(patrol.get("loci_query_stats"), dict)
        else {}
    )
    mean_ret_ms = _safe_float(loci_stats.get("mean_retrieval_ms"), 0.0)
    mj_ver = _meta_get(results, "mujoco_version", "unknown")
    loci_ver = _meta_get(results, "loci_version", "unknown")
    runtime_s = _safe_float(
        _meta_get(results, "total_runtime_s"),
        _safe_float(rl.get("runtime_s")) + _safe_float(patrol.get("runtime_s")),
    )
    footer_left = (
        f"Seeds: {n_seeds}  |  Episodes/seed: {episodes}  |  Novelty threshold τ: {tau:.3f}  "
        f"|  Mean LOCI retrieval: {mean_ret_ms:.2f} ms"
    )
    footer_right = f"MuJoCo {mj_ver}  ·  LOCI {loci_ver}  ·  Runtime {runtime_s:.1f}s"
    fig.text(
        0.042, 0.025, footer_left, fontsize=8.0, color=TEXT_DIM, fontfamily="monospace", ha="left"
    )
    fig.text(
        0.972, 0.025, footer_right, fontsize=8.0, color=TEXT_DIM, fontfamily="monospace", ha="right"
    )

    # Subtle panel frame accents (drawn behind all axes)
    _add_card_backdrop(fig, [ax_a], pad_x=0.044, pad_y=0.016)
    _add_card_backdrop(fig, [ax_b1, ax_b2], pad_x=0.036, pad_y=0.016)
    _add_card_backdrop(fig, [ax_c], pad_x=0.044, pad_y=0.016)
    _add_card_backdrop(fig, [ax_d1, ax_d2], pad_x=0.036, pad_y=0.016)
    line_ax.set_zorder(3)

    fig.savefig(out_path, dpi=200, facecolor=BG_MAIN)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Pillow HUD drawing helpers for 1280x720 telemetry video
# ---------------------------------------------------------------------------
def _ensure_rgb_image(arr: Any, fallback_size: tuple[int, int] = (640, 540)) -> Image.Image:
    if isinstance(arr, Image.Image):
        return arr.convert("RGB")
    if arr is None:
        return Image.new("RGB", fallback_size, _hex_rgb(BG_VIEWPORT))
    np_arr = np.asarray(arr)
    if np_arr.ndim != 3 or np_arr.shape[2] < 3:
        return Image.new("RGB", fallback_size, _hex_rgb(BG_VIEWPORT))
    if np_arr.dtype != np.uint8:
        scale = 255.0 if float(np.nanmax(np_arr)) <= 1.0 else 1.0
        np_arr = np.clip(np.nan_to_num(np_arr) * scale, 0, 255).astype(np.uint8)
    return Image.fromarray(np_arr[:, :, :3], mode="RGB")


def _fit_contain(
    img: Image.Image, target_w: int, target_h: int
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Scale img preserving aspect ratio inside (target_w, target_h) on BG_VIEWPORT."""
    canvas = Image.new("RGB", (target_w, target_h), _hex_rgb(BG_VIEWPORT))
    iw, ih = img.size
    if iw <= 0 or ih <= 0:
        return canvas, (0, 0, target_w, target_h)
    scale = min(target_w / iw, target_h / ih)
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas, (ox, oy, ox + nw, oy + nh)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fg: str,
    bg: str,
    border: str,
    pad_x: int = 10,
    pad_y: int = 5,
    anchor: str = "left",
    leading_dot: str | None = None,
    check_icon: bool = False,
    bolt_icon: bool = False,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    icon_w = 13 if (leading_dot or check_icon or bolt_icon) else 0
    w = tw + pad_x * 2 + icon_w
    h = th + pad_y * 2 + 1

    x, y = xy
    if anchor == "right":
        x0 = x - w
    elif anchor == "center":
        x0 = x - w // 2
    else:
        x0 = x
    y0 = y
    x1 = x0 + w
    y1 = y0 + h

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=h // 2,
        fill=_hex_rgb(bg),
        outline=_hex_rgb(border),
        width=1,
    )
    tx = x0 + pad_x
    cy = (y0 + y1) // 2
    if leading_dot:
        r = 3
        draw.ellipse((tx, cy - r, tx + r * 2, cy + r), fill=_hex_rgb(leading_dot))
        tx += icon_w
    elif check_icon:
        draw.line(
            [(tx, cy), (tx + 3, cy + 4), (tx + 9, cy - 4)],
            fill=_hex_rgb(fg),
            width=2,
        )
        tx += icon_w
    elif bolt_icon:
        pts = [
            (tx + 5, cy - 6),
            (tx, cy + 1),
            (tx + 4, cy + 1),
            (tx + 2, cy + 6),
            (tx + 8, cy - 1),
            (tx + 4, cy - 1),
        ]
        draw.polygon(pts, fill=_hex_rgb(fg))
        tx += icon_w

    ty = y0 + (h - th) // 2 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=_hex_rgb(fg))
    return (x0, y0, x1, y1)


def _draw_header(
    draw: ImageDraw.ImageDraw,
    *,
    phase_label: str,
    phase_color: str,
    phase_bg: str,
    right_readout: str,
) -> None:
    draw.rectangle((0, 0, VIDEO_W, 54), fill=_hex_rgb(BG_HEADER))
    draw.line([(0, 54), (VIDEO_W, 54)], fill=_hex_rgb("#223044"), width=1)

    # Subtle glowing brand square
    draw.rounded_rectangle(
        (16, 17, 36, 37), radius=5, fill=_hex_rgb("#0E2A3A"), outline=_hex_rgb(COLOR_LOCI), width=2
    )
    draw.ellipse((23, 24, 29, 30), fill=_hex_rgb(COLOR_LOCI))

    f_title = _load_font("bold", 19)
    f_sub = _load_font("regular", 14)
    f_pill = _load_font("mono_bold", 11)
    f_meta = _load_font("mono", 12)

    draw.text((46, 16), "LOCI × MuJoCo", font=f_title, fill=_hex_rgb(TEXT_PRIMARY))
    title_w = draw.textbbox((0, 0), "LOCI × MuJoCo", font=f_title)[2]
    sep_x = 46 + title_w + 14
    draw.line([(sep_x, 17), (sep_x, 38)], fill=_hex_rgb("#334155"), width=1)
    draw.text(
        (sep_x + 14, 19),
        "4D Spatial Memory & Intrinsic Curiosity",
        font=f_sub,
        fill=_hex_rgb(TEXT_MUTED),
    )

    # Far right timing/step readout
    draw.text(
        (VIDEO_W - 18, 20), right_readout, font=f_meta, fill=_hex_rgb(TEXT_SECONDARY), anchor="ra"
    )
    ro_w = draw.textbbox((0, 0), right_readout, font=f_meta)[2]

    _draw_pill(
        draw,
        (VIDEO_W - 18 - ro_w - 18, 16),
        phase_label,
        font=f_pill,
        fg=phase_color,
        bg=phase_bg,
        border=phase_color,
        pad_x=11,
        pad_y=5,
        anchor="right",
        leading_dot=phase_color,
    )


def _draw_arena_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    overview_img: Any,
    pov_img: Any,
    brand: str,
    subtitle: str,
    accent: str,
    border_highlight: str | None,
    header_right_text: str,
    room_label: str | None,
    status_pill: tuple[str, str, str, str, str] | None,
    toast_text: str | None,
    toast_color: str = COLOR_SPIKE,
    banner_center: tuple[str, str, str] | None = None,
) -> None:
    """Render one arena viewport card (Left Baseline or Right LOCI).

    status_pill: (text, fg, bg, border, icon_kind) where icon_kind in {"dot","check","bolt","none"}.
    """
    x0, y0, x1, y1 = box
    w = x1 - x0
    border_col = border_highlight if border_highlight else BORDER
    border_w = 2 if border_highlight else 1

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=10,
        fill=_hex_rgb(BG_CARD),
        outline=_hex_rgb(border_col),
        width=border_w,
    )

    # Panel header strip
    hdr_h = 34
    draw.rounded_rectangle((x0 + 1, y0 + 1, x1 - 1, y0 + hdr_h), radius=9, fill=_hex_rgb("#0E1522"))
    draw.rectangle((x0 + 1, y0 + hdr_h - 8, x1 - 1, y0 + hdr_h), fill=_hex_rgb("#0E1522"))
    draw.line([(x0 + 1, y0 + hdr_h), (x1 - 1, y0 + hdr_h)], fill=_hex_rgb(BORDER_SUBTLE), width=1)
    # Accent left bar
    draw.rounded_rectangle(
        (x0 + 10, y0 + 8, x0 + 15, y0 + hdr_h - 8), radius=2, fill=_hex_rgb(accent)
    )

    f_brand = _load_font("bold", 13)
    f_sub = _load_font("regular", 12)
    f_mono_b = _load_font("mono_bold", 11)
    f_micro = _load_font("mono_bold", 10)

    draw.text((x0 + 23, y0 + 9), brand, font=f_brand, fill=_hex_rgb(accent))
    bw = draw.textbbox((0, 0), brand, font=f_brand)[2]
    draw.text(
        (x0 + 23 + bw + 9, y0 + 10), f"— {subtitle}", font=f_sub, fill=_hex_rgb(TEXT_SECONDARY)
    )
    draw.text(
        (x1 - 12, y0 + 10),
        header_right_text,
        font=f_mono_b,
        fill=_hex_rgb(TEXT_PRIMARY),
        anchor="ra",
    )

    # Overview frame
    vx0, vy0 = x0 + 4, y0 + hdr_h + 4
    vx1, vy1 = x1 - 4, y1 - 4
    vw, vh = vx1 - vx0, vy1 - vy0
    fitted, _ = _fit_contain(_ensure_rgb_image(overview_img), vw, vh)
    canvas.paste(fitted, (vx0, vy0))

    # Re-create draw handle cleanly after paste
    draw = ImageDraw.Draw(canvas)

    # Top-left room tag
    if room_label:
        _draw_pill(
            draw,
            (vx0 + 8, vy0 + 8),
            room_label,
            font=f_micro,
            fg=TEXT_SECONDARY,
            bg="#0A101B",
            border=BORDER,
            pad_x=8,
            pad_y=4,
        )

    # Top-right live gate / VLM pill
    if status_pill is not None:
        st_text, st_fg, st_bg, st_bd, icon_kind = status_pill
        _draw_pill(
            draw,
            (vx1 - 8, vy0 + 8),
            st_text,
            font=f_micro,
            fg=st_fg,
            bg=st_bg,
            border=st_bd,
            pad_x=10,
            pad_y=4,
            anchor="right",
            leading_dot=st_fg if icon_kind == "dot" else None,
            check_icon=(icon_kind == "check"),
            bolt_icon=(icon_kind == "bolt"),
        )

    # Bottom-left Robot POV inset
    if pov_img is not None:
        pov_pil = _ensure_rgb_image(pov_img, fallback_size=(160, 120))
        pw, ph = 152, 114
        pov_resized = pov_pil.resize((pw, ph), Image.Resampling.LANCZOS)
        px0 = vx0 + 8
        py0 = vy1 - ph - 24
        draw.rounded_rectangle(
            (px0 - 2, py0 - 2, px0 + pw + 2, py0 + ph + 19),
            radius=6,
            fill=_hex_rgb("#090E18"),
            outline=_hex_rgb(accent),
            width=1,
        )
        canvas.paste(pov_resized, (px0, py0))
        draw = ImageDraw.Draw(canvas)
        draw.text((px0 + 6, py0 + ph + 3), "ROBOT POV", font=f_micro, fill=_hex_rgb(accent))
        draw.text(
            (px0 + pw - 6, py0 + ph + 3),
            "68° FOV",
            font=_load_font("mono", 9),
            fill=_hex_rgb(TEXT_DIM),
            anchor="ra",
        )

    # Active detected change toast (bottom-right of panel)
    if toast_text:
        f_toast = _load_font("mono_bold", 11)
        _draw_pill(
            draw,
            (vx1 - 8, vy1 - 34),
            toast_text,
            font=f_toast,
            fg="#FFF1F2" if toast_color == COLOR_SPIKE else TEXT_PRIMARY,
            bg="#3B1120" if toast_color == COLOR_SPIKE else "#0D2D27",
            border=toast_color,
            pad_x=11,
            pad_y=6,
            anchor="right",
            bolt_icon=(toast_color == COLOR_SPIKE),
            check_icon=(toast_color == COLOR_SAVINGS),
        )

    # Optional center arrival banner (Act 2)
    if banner_center is not None:
        b_txt, b_fg, b_bg = banner_center
        f_ban = _load_font("bold", 15)
        cx = (vx0 + vx1) // 2
        by = vy0 + 44
        _draw_pill(
            draw,
            (cx, by),
            b_txt,
            font=f_ban,
            fg=b_fg,
            bg=b_bg,
            border=b_fg,
            pad_x=16,
            pad_y=7,
            anchor="center",
            check_icon=True,
        )

    # Keep outer border sharp after paste
    draw.rounded_rectangle(
        (x0, y0, x1, y1), radius=10, outline=_hex_rgb(border_col), width=border_w
    )
    _ = w


def _draw_novelty_sparkline(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    novelties: list[float],
    spike_flags: list[bool],
    current_idx: int,
    threshold: float,
    *,
    dimmed: bool = False,
) -> None:
    """Draw anti-aliased 2x-supersampled scrolling novelty trace inside box."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (x0, y0, x1, y1), radius=10, fill=_hex_rgb(BG_CARD), outline=_hex_rgb(BORDER), width=1
    )

    cur_nov = novelties[current_idx] if 0 <= current_idx < len(novelties) else 0.0
    is_spike = (
        spike_flags[current_idx] if 0 <= current_idx < len(spike_flags) else (cur_nov >= threshold)
    )
    val_col = COLOR_SPIKE if is_spike else COLOR_LOCI

    f_hdr = _load_font("bold", 11)
    f_mono = _load_font("mono_bold", 11)
    f_leg = _load_font("mono", 10)

    draw.text(
        (x0 + 14, y0 + 10), "LOCI PREDICTION NOVELTY TRACE", font=f_hdr, fill=_hex_rgb(TEXT_MUTED)
    )
    readout = f"ν = {cur_nov:.3f}   τ = {threshold:.3f}"
    draw.text((x1 - 14, y0 + 10), readout, font=f_mono, fill=_hex_rgb(val_col), anchor="ra")

    # Supersampled plot area
    px0, py0 = x0 + 46, y0 + 34
    px1, py1 = x1 - 16, y1 - 24
    pw, ph = max(20, px1 - px0), max(20, py1 - py0)
    ss = 2
    plot_img = Image.new("RGBA", (pw * ss, ph * ss), _hex_rgba("#0B111C", 255))
    pd = ImageDraw.Draw(plot_img)

    n_total = max(1, len(novelties))
    max_nov = max(max(novelties, default=0.35), threshold * 1.6, 0.25)
    y_max = min(1.05, max_nov * 1.15) if max_nov <= 1.0 else max_nov * 1.15

    def to_xy(idx: int, val: float) -> tuple[float, float]:
        fx = (idx / max(1, n_total - 1)) if n_total > 1 else 0.5
        fy = max(0.0, min(1.0, val / max(y_max, 1e-6)))
        return (fx * (pw * ss - 12) + 6, (1.0 - fy) * (ph * ss - 14) + 7)

    # Subtle horizontal grid
    for frac in (0.25, 0.5, 0.75):
        gy = int(round((1.0 - frac) * (ph * ss - 14) + 7))
        pd.line([(0, gy), (pw * ss, gy)], fill=_hex_rgba(GRID_COLOR, 200), width=ss)

    # Dashed threshold line
    _, ty = to_xy(0, threshold)
    dash_w = 8 * ss
    gap_w = 5 * ss
    dx = 0
    while dx < pw * ss:
        pd.line(
            [(dx, ty), (min(pw * ss, dx + dash_w), ty)],
            fill=_hex_rgba(COLOR_WARN, 210),
            width=max(1, int(1.4 * ss)),
        )
        dx += dash_w + gap_w

    # Full trace preview (subtle ghost)
    if len(novelties) >= 2:
        ghost_pts = [to_xy(i, v) for i, v in enumerate(novelties)]
        pd.line(ghost_pts, fill=_hex_rgba("#334155", 130), width=max(1, int(1.2 * ss)))

    # Active trace up to current_idx with shaded fill
    end_i = min(len(novelties) - 1, max(0, current_idx))
    alpha_scale = 0.52 if dimmed else 1.0
    if end_i >= 0 and novelties:
        pts = [to_xy(i, novelties[i]) for i in range(end_i + 1)]
        if len(pts) >= 2:
            base_y = ph * ss - 2
            poly = [(pts[0][0], base_y), *pts, (pts[-1][0], base_y)]
            pd.polygon(poly, fill=_hex_rgba(COLOR_LOCI, int(38 * alpha_scale)))
            # Soft glow stroke
            pd.line(
                pts,
                fill=_hex_rgba(COLOR_LOCI, int(72 * alpha_scale)),
                width=int(5 * ss),
                joint="curve",
            )
            pd.line(
                pts,
                fill=_hex_rgba(COLOR_LOCI, int(240 * alpha_scale)),
                width=int(2.2 * ss),
                joint="curve",
            )

        # Glowing spike dots
        for i in range(end_i + 1):
            if i < len(spike_flags) and spike_flags[i]:
                sx, sy = to_xy(i, novelties[i])
                pd.ellipse(
                    (sx - 6 * ss, sy - 6 * ss, sx + 6 * ss, sy + 6 * ss),
                    fill=_hex_rgba(COLOR_SPIKE, int(70 * alpha_scale)),
                )
                pd.ellipse(
                    (sx - 3.1 * ss, sy - 3.1 * ss, sx + 3.1 * ss, sy + 3.1 * ss),
                    fill=_hex_rgba(COLOR_SPIKE, int(255 * alpha_scale)),
                )

        # Live head cursor dot
        hx, hy = pts[-1]
        if not dimmed:
            pd.line([(hx, 0), (hx, ph * ss)], fill=_hex_rgba(val_col, 90), width=ss)
            pd.ellipse(
                (hx - 7 * ss, hy - 7 * ss, hx + 7 * ss, hy + 7 * ss),
                fill=_hex_rgba(val_col, 85),
            )
            pd.ellipse(
                (hx - 3.6 * ss, hy - 3.6 * ss, hx + 3.6 * ss, hy + 3.6 * ss),
                fill=_hex_rgba("#FFFFFF", 255),
                outline=_hex_rgba(val_col, 255),
                width=ss,
            )

    down = plot_img.resize((pw, ph), Image.Resampling.LANCZOS).convert("RGB")
    canvas.paste(down, (px0, py0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((px0, py0, px1, py1), outline=_hex_rgb(BORDER_SUBTLE), width=1)

    # Y-axis labels
    draw.text((px0 - 6, py0 + 2), f"{y_max:.2f}", font=f_leg, fill=_hex_rgb(TEXT_DIM), anchor="ra")
    _, ty_px = to_xy(0, threshold)
    ty_clamped = max(py0 + 10, min(py1 - 10, py0 + ty_px / ss))
    draw.text((px0 - 6, ty_clamped - 5), "τ", font=f_leg, fill=_hex_rgb(COLOR_WARN), anchor="ra")
    draw.text((px0 - 6, py1 - 12), "0.0", font=f_leg, fill=_hex_rgb(TEXT_DIM), anchor="ra")

    # Compact legend strip bottom of card
    ly = y1 - 18
    lx = px0
    draw.line([(lx, ly + 5), (lx + 14, ly + 5)], fill=_hex_rgb(COLOR_LOCI), width=2)
    draw.text((lx + 19, ly - 1), "novelty", font=f_leg, fill=_hex_rgb(TEXT_MUTED))
    lx += 82
    draw.line([(lx, ly + 5), (lx + 14, ly + 5)], fill=_hex_rgb(COLOR_WARN), width=2)
    draw.text(
        (lx + 19, ly - 1), f"threshold τ={threshold:.2f}", font=f_leg, fill=_hex_rgb(TEXT_MUTED)
    )
    lx += 136
    draw.ellipse((lx, ly + 2, lx + 7, ly + 9), fill=_hex_rgb(COLOR_SPIKE))
    draw.text(
        (lx + 12, ly - 1), "novelty spike (invoke VLM)", font=f_leg, fill=_hex_rgb(TEXT_MUTED)
    )


def _draw_recall_race_bar(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    *,
    target_object: str,
    baseline_steps: int,
    loci_steps: int,
    max_steps_ref: int,
    loci_arrived: bool,
    baseline_found: bool,
    recall_meta: str,
) -> None:
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (x0, y0, x1, y1), radius=10, fill=_hex_rgb(BG_CARD), outline=_hex_rgb(BORDER), width=1
    )

    f_hdr = _load_font("bold", 11)
    f_lbl = _load_font("bold", 12)
    f_mono = _load_font("mono_bold", 12)
    f_sub = _load_font("mono", 10)

    draw.text(
        (x0 + 16, y0 + 12),
        "ACT 2 · 4D SPATIAL RECALL RACE PROGRESS",
        font=f_hdr,
        fill=_hex_rgb(TEXT_MUTED),
    )
    draw.text(
        (x1 - 16, y0 + 12),
        f"TARGET: {target_object}",
        font=f_mono,
        fill=_hex_rgb(COLOR_F1),
        anchor="ra",
    )

    ref = max(1, max_steps_ref, baseline_steps, loci_steps)
    bar_x0 = x0 + 162
    bar_x1 = x1 - 122
    bar_w = max(80, bar_x1 - bar_x0)

    # Row 1: Baseline blind patrol
    ry1 = y0 + 54
    draw.text((x0 + 16, ry1 + 4), "Baseline (Blind)", font=f_lbl, fill=_hex_rgb(COLOR_BASELINE))
    draw.rounded_rectangle(
        (bar_x0, ry1, bar_x1, ry1 + 26),
        radius=6,
        fill=_hex_rgb("#0B111C"),
        outline=_hex_rgb(BORDER_SUBTLE),
        width=1,
    )
    bw1 = max(8, int(round(bar_w * min(1.0, baseline_steps / ref))))
    draw.rounded_rectangle(
        (bar_x0 + 2, ry1 + 2, min(bar_x1 - 2, bar_x0 + bw1), ry1 + 24),
        radius=5,
        fill=_hex_rgb(COLOR_BASELINE),
    )
    b_tag = f"{baseline_steps:3d} st {'✓' if baseline_found else ''}"
    draw.text((bar_x1 + 12, ry1 + 6), b_tag, font=f_mono, fill=_hex_rgb(TEXT_PRIMARY))

    # Row 2: LOCI direct 4D recall path
    ry2 = y0 + 98
    draw.text((x0 + 16, ry2 + 4), "LOCI (4D + A*)", font=f_lbl, fill=_hex_rgb(COLOR_LOCI))
    draw.rounded_rectangle(
        (bar_x0, ry2, bar_x1, ry2 + 26),
        radius=6,
        fill=_hex_rgb("#0B111C"),
        outline=_hex_rgb(BORDER_SUBTLE),
        width=1,
    )
    bw2 = max(8, int(round(bar_w * min(1.0, loci_steps / ref))))
    fill_l = COLOR_SAVINGS if loci_arrived else COLOR_LOCI
    draw.rounded_rectangle(
        (bar_x0 + 2, ry2 + 2, min(bar_x1 - 2, bar_x0 + bw2), ry2 + 24),
        radius=5,
        fill=_hex_rgb(fill_l),
    )
    l_tag = f"{loci_steps:3d} st {'HIT!' if loci_arrived else ''}"
    draw.text((bar_x1 + 12, ry2 + 6), l_tag, font=f_mono, fill=_hex_rgb(fill_l))

    draw.line([(x0 + 16, y1 - 34), (x1 - 16, y1 - 34)], fill=_hex_rgb(BORDER_SUBTLE), width=1)
    draw.text((x0 + 16, y1 - 23), recall_meta, font=f_sub, fill=_hex_rgb(TEXT_MUTED))


def _draw_kpi_grid(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    cards: list[tuple[str, str, str, str]],
) -> None:
    """Draw 2x2 KPI cards inside box. Each tuple: (label, big_value, sublabel, accent_hex)."""
    x0, y0, x1, y1 = box
    gap = 12
    cw = (x1 - x0 - gap) // 2
    ch = (y1 - y0 - gap) // 2

    f_lbl = _load_font("bold", 10)
    f_val_lg = _load_font("mono_bold", 27)
    f_val_md = _load_font("mono_bold", 18)
    f_sub = _load_font("medium", 11)

    for idx, (lbl, val, sub, accent) in enumerate(cards[:4]):
        col = idx % 2
        row = idx // 2
        cx0 = x0 + col * (cw + gap)
        cy0 = y0 + row * (ch + gap)
        cx1 = cx0 + cw
        cy1 = cy0 + ch
        draw.rounded_rectangle(
            (cx0, cy0, cx1, cy1),
            radius=10,
            fill=_hex_rgb(BG_CARD),
            outline=_hex_rgb("#2E3E54"),
            width=1,
        )
        # Top accent stripe
        draw.rounded_rectangle(
            (cx0 + 12, cy0 + 1, cx0 + 70, cy0 + 4), radius=2, fill=_hex_rgb(accent)
        )
        draw.text((cx0 + 14, cy0 + 10), lbl.upper(), font=f_lbl, fill=_hex_rgb(TEXT_SECONDARY))
        val_font = f_val_lg if len(val) <= 8 else f_val_md
        val_y = cy0 + 25 if len(val) <= 8 else cy0 + 32
        draw.text((cx0 + 14, val_y), val, font=val_font, fill=_hex_rgb(accent))
        draw.text((cx0 + 14, cy1 - 21), sub, font=f_sub, fill=_hex_rgb(TEXT_MUTED))


def _format_event_toast(event: str | None) -> str | None:
    if not event:
        return None
    s = str(event).strip()
    if not s:
        return None
    return s.upper() if ":" in s else f"CHANGE: {s}"


def _build_intro_frame(results: dict[str, Any], progress: float) -> Image.Image:
    canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), _hex_rgb(BG_VIDEO))
    draw = ImageDraw.Draw(canvas)

    # Subtle glowing horizontal accent bar
    bar_w = int(round(360 * min(1.0, progress * 1.4)))
    cx = VIDEO_W // 2
    cy = VIDEO_H // 2 - 22

    # Grid texture accents (minimal)
    for gx in range(80, VIDEO_W, 120):
        draw.line([(gx, 0), (gx, VIDEO_H)], fill=_hex_rgb("#0E1522"), width=1)
    for gy in range(80, VIDEO_H, 120):
        draw.line([(0, gy), (VIDEO_W, gy)], fill=_hex_rgb("#0E1522"), width=1)

    draw.rounded_rectangle(
        (cx - 24, cy - 118, cx + 24, cy - 70),
        radius=12,
        fill=_hex_rgb("#0E2A3A"),
        outline=_hex_rgb(COLOR_LOCI),
        width=2,
    )
    draw.ellipse((cx - 8, cy - 102, cx + 8, cy - 86), fill=_hex_rgb(COLOR_LOCI))

    f_title = _load_font("bold", 48)
    f_sub = _load_font("regular", 20)
    f_chip = _load_font("mono_bold", 12)
    f_foot = _load_font("mono", 12)

    draw.text(
        (cx, cy - 26), "LOCI × MuJoCo", font=f_title, fill=_hex_rgb(TEXT_PRIMARY), anchor="mm"
    )
    draw.text(
        (cx, cy + 28),
        "4D Spatial Memory  ·  Novelty-Gated Perception  ·  Intrinsic Curiosity",
        font=f_sub,
        fill=_hex_rgb(TEXT_MUTED),
        anchor="mm",
    )
    draw.rounded_rectangle(
        (cx - bar_w // 2, cy + 58, cx + bar_w // 2, cy + 62), radius=2, fill=_hex_rgb(COLOR_LOCI)
    )

    chips = [
        ("MuJoCo 3D Physics", COLOR_BASELINE),
        ("LocalLociClient", COLOR_LOCI),
        ("PredictThenRetrieve", COLOR_SAVINGS),
        ("4-Room Arena", COLOR_F1),
    ]
    total_w = len(chips) * 182
    start_x = cx - total_w // 2 + 91
    for i, (txt, col) in enumerate(chips):
        _draw_pill(
            draw,
            (start_x + i * 182, cy + 92),
            txt,
            font=f_chip,
            fg=col,
            bg="#0E1522",
            border=col,
            pad_x=13,
            pad_y=7,
            anchor="center",
        )

    mj_ver = _meta_get(results, "mujoco_version", "unknown")
    loci_ver = _meta_get(results, "loci_version", "unknown")
    draw.text(
        (cx, VIDEO_H - 42),
        f"100% REAL SIMULATION  ·  MUJOCO {mj_ver}  ·  LOCI {loci_ver}",
        font=f_foot,
        fill=_hex_rgb(TEXT_DIM),
        anchor="mm",
    )
    return canvas


def _build_outro_frame(results: dict[str, Any], *, frame_idx: int, total_outro: int) -> Image.Image:
    canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), _hex_rgb(BG_VIDEO))
    draw = ImageDraw.Draw(canvas)

    _draw_header(
        draw,
        phase_label="BENCHMARK SUMMARY",
        phase_color=COLOR_SAVINGS,
        phase_bg="#063126",
        right_readout=f"SUMMARY  ·  {frame_idx + 1:02d}/{total_outro:02d}",
    )

    rl, patrol = _extract_sections(results)
    arms = rl.get("arms", {}) if isinstance(rl.get("arms"), dict) else {}
    b_agg = arms.get("baseline", {}).get("aggregate", {})
    l_agg = arms.get("loci", {}).get("aggregate", {})
    rl_cfg = rl.get("config", {}) if isinstance(rl.get("config"), dict) else {}
    seeds = rl_cfg.get("seeds") or _meta_get(results, "rl_seeds") or []
    n_seeds = len(seeds) if isinstance(seeds, (list, tuple)) else _safe_int(seeds, 0)
    fin_w = _safe_int(rl_cfg.get("final_window", 10), 10)

    totals = patrol.get("totals", {}) if isinstance(patrol.get("totals"), dict) else {}
    cd = (
        patrol.get("change_detection", {})
        if isinstance(patrol.get("change_detection"), dict)
        else {}
    )
    ev = cd.get("event_level", {}) if isinstance(cd.get("event_level"), dict) else {}
    st = cd.get("step_level", {}) if isinstance(cd.get("step_level"), dict) else {}
    rec = patrol.get("recall_summary", {}) if isinstance(patrol.get("recall_summary"), dict) else {}
    loci_stats = (
        patrol.get("loci_query_stats", {})
        if isinstance(patrol.get("loci_query_stats"), dict)
        else {}
    )

    cx = VIDEO_W // 2
    f_h = _load_font("bold", 34)
    f_sub = _load_font("regular", 16)
    draw.text(
        (cx, 128), "Verified Benchmark Results", font=f_h, fill=_hex_rgb(TEXT_PRIMARY), anchor="mm"
    )
    draw.text(
        (cx, 166),
        (
            f"Real MuJoCo 4-room physics · {n_seeds} RL seeds · "
            "real LocalLociClient & PredictThenRetrieve"
        ),
        font=f_sub,
        fill=_hex_rgb(TEXT_MUTED),
        anchor="mm",
    )

    # Row 1: 3 wide KPI cards; Row 2: 2 wide KPI cards centered
    l_cov = _safe_float(l_agg.get("final_coverage_mean"))
    b_cov = _safe_float(b_agg.get("final_coverage_mean"))
    d_cov = l_cov - b_cov

    l_suc = _safe_float(l_agg.get("final_success_mean")) * 100.0
    b_suc = _safe_float(b_agg.get("final_success_mean")) * 100.0
    d_suc = l_suc - b_suc

    p23_b = _safe_int(totals.get("pass23_vlm_calls_baseline"))
    p23_l = _safe_int(totals.get("pass23_vlm_calls_loci"))
    vlm_saved = (
        (p23_b - p23_l) / p23_b * 100.0
        if p23_b > 0
        else _safe_float(
            totals.get("pass23_vlm_calls_saved_pct"), _safe_float(totals.get("vlm_calls_saved_pct"))
        )
    )

    ev_f1 = _safe_float(ev.get("f1")) * 100.0
    st_f1 = _safe_float(st.get("f1")) * 100.0

    rec_b = _safe_int(rec.get("total_nav_steps_baseline"))
    rec_l = _safe_int(rec.get("total_nav_steps_loci"))
    rec_saved = (
        (rec_b - rec_l) / rec_b * 100.0
        if rec_b > 0
        else _safe_float(rec.get("nav_steps_saved_pct"))
    )
    loc_err = _safe_float(rec.get("mean_localization_error_m"))

    cards_row1 = [
        (
            f"RL COVERAGE (LAST {fin_w} EP)",
            f"{l_cov:.1f}%",
            f"vs {b_cov:.1f}% base  ({d_cov:+.1f} pp)",
            COLOR_LOCI,
        ),
        (
            f"RL TARGET SUCCESS (LAST {fin_w} EP)",
            f"{l_suc:.1f}%",
            f"vs {b_suc:.1f}% base  ({d_suc:+.1f} pp)",
            COLOR_SKY,
        ),
        (
            "VLM CALLS SAVED (P2 + P3)",
            f"{vlm_saved:.1f}%",
            f"{p23_l} LOCI vs {p23_b} Baseline calls",
            COLOR_SAVINGS,
        ),
    ]
    cards_row2 = [
        (
            "CHANGE DETECTION F1",
            f"{ev_f1:.1f}%",
            f"Event-level F1  ·  Step-level F1: {st_f1:.1f}%",
            COLOR_F1,
        ),
        (
            "4D RECALL STEPS SAVED",
            f"{rec_saved:.1f}%",
            f"{rec_l} vs {rec_b} blind steps  ·  err {loc_err:.2f} m",
            COLOR_SAVINGS,
        ),
    ]

    f_clbl = _load_font("bold", 12)
    f_cval = _load_font("mono_bold", 44)
    f_csub = _load_font("mono", 12)

    cw1, ch1, gap1 = 382, 168, 24
    sx1 = cx - (3 * cw1 + 2 * gap1) // 2
    sy1 = 216
    for i, (lbl, val, sub, acc) in enumerate(cards_row1):
        bx0 = sx1 + i * (cw1 + gap1)
        by0 = sy1
        bx1, by1 = bx0 + cw1, by0 + ch1
        draw.rounded_rectangle(
            (bx0, by0, bx1, by1),
            radius=14,
            fill=_hex_rgb(BG_CARD),
            outline=_hex_rgb(BORDER),
            width=1,
        )
        draw.rounded_rectangle(
            (bx0 + 22, by0 + 1, bx0 + 108, by0 + 5), radius=2, fill=_hex_rgb(acc)
        )
        draw.text((bx0 + 24, by0 + 22), lbl, font=f_clbl, fill=_hex_rgb(TEXT_MUTED))
        draw.text((bx0 + 24, by0 + 54), val, font=f_cval, fill=_hex_rgb(acc))
        draw.text((bx0 + 24, by1 - 36), sub, font=f_csub, fill=_hex_rgb(TEXT_SECONDARY))

    cw2, ch2, gap2 = 460, 168, 28
    sx2 = cx - (2 * cw2 + gap2) // 2
    sy2 = sy1 + ch1 + 24
    for i, (lbl, val, sub, acc) in enumerate(cards_row2):
        bx0 = sx2 + i * (cw2 + gap2)
        by0 = sy2
        bx1, by1 = bx0 + cw2, by0 + ch2
        draw.rounded_rectangle(
            (bx0, by0, bx1, by1),
            radius=14,
            fill=_hex_rgb(BG_CARD),
            outline=_hex_rgb(BORDER),
            width=1,
        )
        draw.rounded_rectangle(
            (bx0 + 22, by0 + 1, bx0 + 108, by0 + 5), radius=2, fill=_hex_rgb(acc)
        )
        draw.text((bx0 + 24, by0 + 22), lbl, font=f_clbl, fill=_hex_rgb(TEXT_MUTED))
        draw.text((bx0 + 24, by0 + 54), val, font=f_cval, fill=_hex_rgb(acc))
        draw.text((bx0 + 24, by1 - 36), sub, font=f_csub, fill=_hex_rgb(TEXT_SECONDARY))

    # Footer metadata strip
    mode = str(_meta_get(results, "mode", "full")).upper()
    mj_ver = _meta_get(results, "mujoco_version", "unknown")
    loci_ver = _meta_get(results, "loci_version", "unknown")
    ret_ms = _safe_float(loci_stats.get("mean_retrieval_ms"))
    stored = _safe_int(loci_stats.get("stored_states"))
    runtime_s = _safe_float(
        _meta_get(results, "total_runtime_s"),
        _safe_float(rl.get("runtime_s")) + _safe_float(patrol.get("runtime_s")),
    )
    draw.line(
        [(60, VIDEO_H - 68), (VIDEO_W - 60, VIDEO_H - 68)], fill=_hex_rgb(BORDER_SUBTLE), width=1
    )
    draw.text(
        (cx, VIDEO_H - 40),
        f"MODE: {mode}   ·   MEAN RETRIEVAL: {ret_ms:.2f} ms   ·   STORED STATES: {stored}   ·   "
        f"MUJOCO {mj_ver}   ·   LOCI {loci_ver}   ·   RUNTIME {runtime_s:.1f}s",
        font=_load_font("mono", 12),
        fill=_hex_rgb(TEXT_DIM),
        anchor="mm",
    )
    return canvas


def _composite_patrol_frame(
    frame: dict[str, Any],
    *,
    frame_idx: int,
    total_patrol: int,
    novelties: list[float],
    spike_flags: list[bool],
    threshold: float,
    toast_override: str | None,
    video_time_s: float,
) -> Image.Image:
    canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), _hex_rgb(BG_VIDEO))
    draw = ImageDraw.Draw(canvas)

    sim_step = _safe_int(frame.get("step_idx"), frame_idx)
    _draw_header(
        draw,
        phase_label="ACT 1 · PASS 2 CHANGE DETECTION",
        phase_color=COLOR_LOCI,
        phase_bg="#0A2835",
        right_readout=(
            f"STEP {sim_step:03d}  ·  {frame_idx + 1:03d}/{total_patrol:03d}  "
            f"·  {video_time_s:04.1f}s"
        ),
    )

    room = str(frame.get("room", ""))
    room_lbl = f"ROOM: {room}" if room else None
    vlm_b_called = bool(frame.get("vlm_called_baseline", True))
    vlm_l_called = bool(frame.get("vlm_called_loci", False))
    is_spike = bool(frame.get("novelty_spike", False))

    b_cum = _safe_int(frame.get("vlm_calls_baseline_cum"), frame_idx + 1)
    l_cum = _safe_int(frame.get("vlm_calls_loci_cum"), 0)
    saved_pct = _safe_float(
        frame.get("vlm_saved_pct"),
        ((b_cum - l_cum) / b_cum * 100.0) if b_cum > 0 else 0.0,
    )
    cov_pct = _safe_float(frame.get("coverage_pct"), 0.0)
    spikes_cum = _safe_int(frame.get("novelty_spikes_cum"), 0)
    changes_cum = _safe_int(frame.get("changes_detected_cum"), 0)

    pulse_on = (frame_idx % 2 == 0) or vlm_b_called
    b_pill = (
        ("VLM CALL", "#FFF7ED", "#7C2D12", COLOR_BASELINE, "dot")
        if vlm_b_called
        else ("IDLE", TEXT_MUTED, "#0E1522", BORDER, "none")
    )
    _draw_arena_panel(
        canvas,
        draw,
        (16, 64, 630, 518),
        overview_img=frame.get("overview_baseline"),
        pov_img=frame.get("pov_baseline"),
        brand="BASELINE",
        subtitle="Stateless · Always-VLM",
        accent=COLOR_BASELINE,
        border_highlight=COLOR_BASELINE if (vlm_b_called and pulse_on and is_spike) else None,
        header_right_text=f"VLM: {b_cum:03d}",
        room_label=room_lbl,
        status_pill=b_pill,
        toast_text=None,
    )

    if is_spike or vlm_l_called:
        l_pill = ("NOVELTY SPIKE · CALL VLM", "#FFE4E6", "#651428", COLOR_SPIKE, "bolt")
        l_border: str | None = COLOR_SPIKE
    else:
        l_pill = ("MEMORY HIT · SKIP VLM", COLOR_SAVINGS, "#063A2C", COLOR_SAVINGS, "check")
        l_border = None

    toast = _format_event_toast(toast_override if toast_override else frame.get("active_event"))
    _draw_arena_panel(
        canvas,
        draw,
        (650, 64, 1264, 518),
        overview_img=frame.get("overview_loci"),
        pov_img=frame.get("pov_loci"),
        brand="LOCI",
        subtitle="4D Memory + Novelty Gate",
        accent=COLOR_LOCI,
        border_highlight=l_border,
        header_right_text=f"VLM: {l_cum:03d}",
        room_label=room_lbl,
        status_pill=l_pill,
        toast_text=toast,
        toast_color=COLOR_SPIKE,
    )

    _draw_novelty_sparkline(
        canvas,
        (16, 528, 760, 708),
        novelties=novelties,
        spike_flags=spike_flags,
        current_idx=frame_idx,
        threshold=threshold,
        dimmed=False,
    )

    draw = ImageDraw.Draw(canvas)
    skipped = max(0, b_cum - l_cum)
    cards = [
        ("Coverage", f"{cov_pct:.1f}%", "4-room patrol loop", COLOR_SKY),
        ("Novelty Spikes", f"{spikes_cum}", f"vs {b_cum} baseline calls", COLOR_SPIKE),
        ("VLM Calls Saved", f"{saved_pct:.1f}%", f"{skipped} calls skipped", COLOR_SAVINGS),
        ("Changes Detected", f"{changes_cum}", "moved / added / removed", COLOR_F1),
    ]
    _draw_kpi_grid(draw, (774, 528, 1264, 708), cards)
    return canvas


def _composite_recall_frame(
    frame: dict[str, Any],
    *,
    frame_idx: int,
    total_recall: int,
    max_steps_ref: int,
    results: dict[str, Any],
    video_time_s: float,
) -> Image.Image:
    canvas = Image.new("RGB", (VIDEO_W, VIDEO_H), _hex_rgb(BG_VIDEO))
    draw = ImageDraw.Draw(canvas)

    target = str(frame.get("target_object", "target"))
    b_steps = _safe_int(frame.get("baseline_steps"), frame_idx)
    l_steps = _safe_int(frame.get("loci_steps"), frame_idx)
    l_arrived = bool(frame.get("loci_arrived", False))
    b_found = bool(frame.get("baseline_found", False))
    phase_txt = str(frame.get("phase_label") or "ACT 2 · 4D SPATIAL RECALL RACE")

    _draw_header(
        draw,
        phase_label=phase_txt.upper()
        if "ACT 2" in phase_txt.upper()
        else "ACT 2 · 4D SPATIAL RECALL RACE",
        phase_color=COLOR_F1,
        phase_bg="#241645",
        right_readout=f"RACE  ·  {frame_idx + 1:03d}/{total_recall:03d}  ·  {video_time_s:04.1f}s",
    )

    b_pill = (
        ("TARGET FOUND", COLOR_SAVINGS, "#063A2C", COLOR_SAVINGS, "check")
        if b_found
        else ("BLIND SWEEP", "#FFF7ED", "#7C2D12", COLOR_BASELINE, "dot")
    )
    _draw_arena_panel(
        canvas,
        draw,
        (16, 64, 630, 518),
        overview_img=frame.get("overview_baseline"),
        pov_img=frame.get("pov_baseline"),
        brand="BASELINE",
        subtitle="Blind Patrol Search",
        accent=COLOR_BASELINE,
        border_highlight=None,
        header_right_text=f"STEPS: {b_steps:03d}",
        room_label=f"SEARCH: {target}",
        status_pill=b_pill,
        toast_text=None,
        banner_center=("FOUND" if b_found else None, COLOR_SAVINGS, "#063A2C") if b_found else None,
    )

    l_pill = (
        ("4D RECALL ARRIVED", COLOR_SAVINGS, "#063A2C", COLOR_SAVINGS, "check")
        if l_arrived
        else ("A* DIRECT PATH", COLOR_LOCI, "#0A2835", COLOR_LOCI, "dot")
    )
    _draw_arena_panel(
        canvas,
        draw,
        (650, 64, 1264, 518),
        overview_img=frame.get("overview_loci"),
        pov_img=frame.get("pov_loci"),
        brand="LOCI",
        subtitle="4D Recall + Doorway A*",
        accent=COLOR_LOCI,
        border_highlight=COLOR_SAVINGS if l_arrived else COLOR_LOCI,
        header_right_text=f"STEPS: {l_steps:03d}",
        room_label=f"TARGET: {target}",
        status_pill=l_pill,
        toast_text=f"RECALLED: {target}" if l_arrived else None,
        toast_color=COLOR_SAVINGS,
        banner_center=("ARRIVED!", COLOR_SAVINGS, "#053327") if l_arrived else None,
    )

    _, patrol = _extract_sections(results)
    loci_stats = (
        patrol.get("loci_query_stats", {})
        if isinstance(patrol.get("loci_query_stats"), dict)
        else {}
    )
    rec_sum = (
        patrol.get("recall_summary", {}) if isinstance(patrol.get("recall_summary"), dict) else {}
    )
    loc_err = _safe_float(rec_sum.get("mean_localization_error_m"))
    ret_ms = _safe_float(loci_stats.get("mean_retrieval_ms"))
    h_ids = _safe_float(loci_stats.get("mean_hilbert_ids"))
    mean_cands = _safe_float(loci_stats.get("mean_candidates"))
    filter_meta = (
        f"avg Hilbert cells: {h_ids:.1f}" if h_ids > 0 else f"avg candidates: {mean_cands:.1f}"
    )
    recall_meta = (
        f"4D lookup: {ret_ms:.2f} ms  ·  {filter_meta}  ·  mean localization error: {loc_err:.2f} m"
    )
    _draw_recall_race_bar(
        canvas,
        (16, 528, 760, 708),
        target_object=target,
        baseline_steps=b_steps,
        loci_steps=l_steps,
        max_steps_ref=max_steps_ref,
        loci_arrived=l_arrived,
        baseline_found=b_found,
        recall_meta=recall_meta,
    )

    saved_pct = ((b_steps - l_steps) / b_steps * 100.0) if b_steps > 0 else 0.0
    if not l_arrived and not b_found:
        saved_lbl = f"{max(0.0, saved_pct):.0f}%" if b_steps > l_steps else "racing"
    else:
        saved_lbl = f"{saved_pct:.1f}%"

    draw = ImageDraw.Draw(canvas)
    cards = [
        ("LOCI Steps", f"{l_steps}", "direct A* doorway path", COLOR_LOCI),
        ("Baseline Steps", f"{b_steps}", "blind room sweep", COLOR_BASELINE),
        ("Steps Saved", saved_lbl, "recalled vs blind", COLOR_SAVINGS),
        ("Recall Target", target, "4D spatial lookup", COLOR_F1),
    ]
    _draw_kpi_grid(draw, (774, 528, 1264, 708), cards)
    return canvas


def _build_weighted_schedule(
    weights: list[float],
    target_frames: int,
) -> list[int]:
    """Map source indices monotonically onto target_frames using importance weights."""
    n = len(weights)
    if n == 0 or target_frames <= 0:
        return []
    if n == 1:
        return [0] * target_frames
    w_arr = np.maximum(0.1, np.asarray(weights, dtype=np.float64))
    cdf = np.cumsum(w_arr)
    cdf /= cdf[-1]
    targets = np.linspace(0.0, 1.0 - 1e-9, target_frames)
    idxs = np.searchsorted(cdf, targets, side="right")
    return [int(min(n - 1, max(0, i))) for i in idxs]


def _crossfade(img_a: Image.Image, img_b: Image.Image, alpha: float) -> Image.Image:
    t = max(0.0, min(1.0, alpha))
    if t <= 0.0:
        return img_a
    if t >= 1.0:
        return img_b
    return Image.blend(img_a, img_b, t)


def render_demo_video(
    video_bundle: dict[str, Any],
    results: dict[str, Any],
    output_video_path: str | Path,
    output_keyframe_path: str | Path,
    *,
    fps: int = 24,
) -> tuple[Path, Path]:
    """Render a sleek 1280x720 H.264 demo video and save the composited peak keyframe PNG."""
    fps = max(12, int(fps))
    video_path = Path(output_video_path)
    keyframe_path = Path(output_keyframe_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    keyframe_path.parent.mkdir(parents=True, exist_ok=True)

    patrol_frames: list[dict[str, Any]] = list(video_bundle.get("patrol_frames") or [])
    recall_frames: list[dict[str, Any]] = list(video_bundle.get("recall_frames") or [])
    threshold = _safe_float(video_bundle.get("threshold"), 0.18)

    novelties = [_safe_float(f.get("novelty"), 0.0) for f in patrol_frames]
    spike_flags = [
        bool(f.get("novelty_spike", False))
        or (n >= threshold and bool(f.get("vlm_called_loci", False)))
        for f, n in zip(patrol_frames, novelties, strict=True)
    ]

    # Extend active event toast across a short hold window so viewers can read it cleanly
    toast_overrides: list[str | None] = [None] * len(patrol_frames)
    last_ev: str | None = None
    hold_left = 0
    for i, f in enumerate(patrol_frames):
        ev = f.get("active_event")
        if ev:
            last_ev = str(ev)
            hold_left = 6
        if hold_left > 0 and last_ev:
            toast_overrides[i] = last_ev
            hold_left -= 1

    keyframe_idx = 0
    if patrol_frames:
        raw_kf = _safe_int(video_bundle.get("keyframe_index"), 0)
        keyframe_idx = max(0, min(len(patrol_frames) - 1, raw_kf))

    # Pacing targeting ~20.2s at 24 fps (~485 frames)
    intro_count = max(10, int(round(0.6 * fps)))
    outro_count = max(36, int(round(2.4 * fps)))
    if patrol_frames and recall_frames:
        act1_count = int(round(11.8 * fps))
        act2_count = int(round(5.4 * fps))
    elif patrol_frames:
        act1_count = int(round(16.0 * fps))
        act2_count = 0
    elif recall_frames:
        act1_count = 0
        act2_count = int(round(15.0 * fps))
    else:
        act1_count = 0
        act2_count = 0

    # Save exact composited keyframe first
    if patrol_frames:
        kf_img = _composite_patrol_frame(
            patrol_frames[keyframe_idx],
            frame_idx=keyframe_idx,
            total_patrol=len(patrol_frames),
            novelties=novelties,
            spike_flags=spike_flags,
            threshold=threshold,
            toast_override=toast_overrides[keyframe_idx],
            video_time_s=(intro_count + act1_count * (keyframe_idx / max(1, len(patrol_frames))))
            / fps,
        )
    elif recall_frames:
        kf_max_ref = max((_safe_int(f.get("baseline_steps"), 0) for f in recall_frames), default=1)
        kf_img = _composite_recall_frame(
            recall_frames[-1],
            frame_idx=len(recall_frames) - 1,
            total_recall=len(recall_frames),
            max_steps_ref=max(1, kf_max_ref),
            results=results,
            video_time_s=intro_count / fps,
        )
    else:
        kf_img = _build_outro_frame(results, frame_idx=0, total_outro=1)
    kf_img.save(keyframe_path, format="PNG")

    # Build weighted schedules so novelty spikes breathe smoothly (~1.5x slower)
    patrol_weights: list[float] = []
    for i in range(len(patrol_frames)):
        if i == keyframe_idx:
            patrol_weights.append(2.2)
        elif spike_flags[i]:
            patrol_weights.append(1.55)
        else:
            patrol_weights.append(1.0)
    act1_schedule = _build_weighted_schedule(patrol_weights, act1_count)

    # Recall race: brief hold on final arrival frame
    recall_hold = max(4, int(round(0.75 * fps))) if recall_frames else 0
    recall_body_count = max(0, act2_count - recall_hold)
    act2_schedule = _build_weighted_schedule([1.0] * len(recall_frames), recall_body_count)
    if recall_frames:
        act2_schedule.extend([len(recall_frames) - 1] * recall_hold)

    max_recall_steps_ref = max(
        [
            max(_safe_int(f.get("baseline_steps"), 0), _safe_int(f.get("loci_steps"), 0))
            for f in recall_frames
        ],
        default=1,
    )

    # X/Twitter-ready H.264 MP4: 16:9 1280x720, libx264, yuv420p, High@L4.0, faststart
    writer = imageio.get_writer(
        str(video_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        macro_block_size=16,
        output_params=[
            "-movflags",
            "+faststart",
            "-crf",
            "20",
            "-preset",
            "medium",
            "-profile:v",
            "high",
            "-level",
            "4.0",
        ],
    )
    try:
        global_frame = 0
        fade_len = max(4, int(round(0.32 * fps)))

        # Precompute first Act 1 / Act 2 frame for crisp intro fade
        first_action_img: Image.Image | None = None
        if patrol_frames:
            first_action_img = _composite_patrol_frame(
                patrol_frames[0],
                frame_idx=0,
                total_patrol=len(patrol_frames),
                novelties=novelties,
                spike_flags=spike_flags,
                threshold=threshold,
                toast_override=toast_overrides[0],
                video_time_s=intro_count / fps,
            )
        elif recall_frames:
            first_action_img = _composite_recall_frame(
                recall_frames[0],
                frame_idx=0,
                total_recall=len(recall_frames),
                max_steps_ref=max(1, max_recall_steps_ref),
                results=results,
                video_time_s=intro_count / fps,
            )

        # Intro slate
        for i in range(intro_count):
            intro_img = _build_intro_frame(results, i / max(1, intro_count - 1))
            if first_action_img is not None and i >= intro_count - fade_len:
                alpha = (i - (intro_count - fade_len) + 1) / (fade_len + 1)
                intro_img = _crossfade(intro_img, first_action_img, alpha)
            writer.append_data(np.asarray(intro_img, dtype=np.uint8))
            global_frame += 1

        # Act 1: Pass 2 Change Detection Patrol (cache last rendered source frame!)
        last_src_img: Image.Image | None = None
        last_p_idx = -1
        for p_idx in act1_schedule:
            if p_idx != last_p_idx or last_src_img is None:
                last_src_img = _composite_patrol_frame(
                    patrol_frames[p_idx],
                    frame_idx=p_idx,
                    total_patrol=len(patrol_frames),
                    novelties=novelties,
                    spike_flags=spike_flags,
                    threshold=threshold,
                    toast_override=toast_overrides[p_idx],
                    video_time_s=global_frame / fps,
                )
                last_p_idx = p_idx
            writer.append_data(np.asarray(last_src_img, dtype=np.uint8))
            global_frame += 1

        # Act 2: 4D Spatial Recall Navigation Race
        prev_act_end = last_src_img
        last_r_img: Image.Image | None = None
        last_r_idx = -1
        for pos, r_idx in enumerate(act2_schedule):
            if r_idx != last_r_idx or last_r_img is None:
                last_r_img = _composite_recall_frame(
                    recall_frames[r_idx],
                    frame_idx=r_idx,
                    total_recall=len(recall_frames),
                    max_steps_ref=max(1, max_recall_steps_ref),
                    results=results,
                    video_time_s=global_frame / fps,
                )
                last_r_idx = r_idx
            out_img = last_r_img
            if prev_act_end is not None and pos < fade_len:
                out_img = _crossfade(prev_act_end, last_r_img, (pos + 1) / (fade_len + 1))
            writer.append_data(np.asarray(out_img, dtype=np.uint8))
            global_frame += 1

        # Outro scoreboard slate with smooth cross-fade from last action frame
        last_action_img = last_r_img if last_r_img is not None else last_src_img
        outro_base = _build_outro_frame(results, frame_idx=outro_count - 1, total_outro=outro_count)
        for i in range(outro_count):
            out_img = outro_base
            if last_action_img is not None and i < fade_len:
                out_img = _crossfade(last_action_img, outro_base, (i + 1) / (fade_len + 1))
            writer.append_data(np.asarray(out_img, dtype=np.uint8))
            global_frame += 1
    finally:
        writer.close()

    return video_path, keyframe_path
