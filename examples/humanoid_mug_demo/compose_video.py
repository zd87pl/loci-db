"""Composite split-screen demo video and 2x2 editorial benchmark chart.

Reads ``trajectory.json``, ``benchmark_results.json``, and paired Blender frame
directories (``frames_left/``, ``frames_right/``) to produce:

1. ``humanoid_mug_loci_demo.mp4`` (1280x720, 30 fps, silent H.264 yuv420p,
   faststart, 25.0 s = 750 frames with final 3 s frosted-glass summary banner).
2. ``humanoid_mug_benchmark.png`` (2400x1350, 2x HiDPI dark editorial 2x2 chart).

Both ``composite_frame`` and ``generate_benchmark_chart`` are importable so unit
tests can verify HUD rendering and chart generation without Blender or FFmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Paths & video geometry
# ---------------------------------------------------------------------------

DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = DEMO_DIR / "output"
DEFAULT_TRAJECTORY = DEFAULT_OUTPUT_DIR / "trajectory.json"
DEFAULT_BENCHMARK = DEFAULT_OUTPUT_DIR / "benchmark_results.json"
DEFAULT_LEFT_DIR = DEFAULT_OUTPUT_DIR / "frames_left"
DEFAULT_RIGHT_DIR = DEFAULT_OUTPUT_DIR / "frames_right"
DEFAULT_VIDEO = DEFAULT_OUTPUT_DIR / "humanoid_mug_loci_demo.mp4"
DEFAULT_CHART = DEFAULT_OUTPUT_DIR / "humanoid_mug_benchmark.png"
DEFAULT_FFMPEG = "/opt/homebrew/bin/ffmpeg"

FRAME_W = 1280
FRAME_H = 720
PANEL_W = 640
PANEL_H = 720
TOP_BAR_H = 52
BOTTOM_BAR_H = 34
DEFAULT_FPS = 30
DEFAULT_TOTAL_FRAMES = 750
DEFAULT_ACT1_END = 149
DEFAULT_TRANSITION_END = 209
DEFAULT_ACT2_END = 659
NOVELTY_FLASH_FRAMES = 18
VLM_FLASH_FRAMES = 6
MATCH_FLASH_FRAMES = 10

# ---------------------------------------------------------------------------
# wherebase.io dark editorial palette
# ---------------------------------------------------------------------------

HEX_OBSIDIAN = "#0B0E14"
HEX_CARD = "#121722"
HEX_BORDER = "#243044"
HEX_SLATE = "#94A3B8"
HEX_SLATE_DIM = "#64748B"
HEX_WHITE = "#F8FAFC"
HEX_AMBER = "#F59E0B"
HEX_CYAN = "#00E5FF"
HEX_GOLD = "#FBBF24"
HEX_EMERALD = "#10B981"
HEX_TERRACOTTA = "#D95338"

RGBA = tuple[int, int, int, int]


def _hex_rgba(value: str, alpha: int = 255) -> RGBA:
    cleaned = value.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
        alpha,
    )


C_OBSIDIAN = _hex_rgba(HEX_OBSIDIAN)
C_CARD = _hex_rgba(HEX_CARD, 214)  # ~84% alpha
C_BORDER = _hex_rgba(HEX_BORDER)
C_SLATE = _hex_rgba(HEX_SLATE)
C_SLATE_DIM = _hex_rgba(HEX_SLATE_DIM)
C_WHITE = _hex_rgba(HEX_WHITE)
C_AMBER = _hex_rgba(HEX_AMBER)
C_CYAN = _hex_rgba(HEX_CYAN)
C_GOLD = _hex_rgba(HEX_GOLD)
C_EMERALD = _hex_rgba(HEX_EMERALD)
C_TERRACOTTA = _hex_rgba(HEX_TERRACOTTA)

ROOM_SHORT_LABELS: dict[str, str] = {
    "living_lounge": "Liv",
    "kitchen_island": "Kit",
    "home_office": "Off",
    "dining_nook": "Din",
}

ROOM_DISPLAY_LABELS: dict[str, str] = {
    "living_lounge": "LIVING",
    "kitchen_island": "KITCHEN",
    "home_office": "OFFICE",
    "dining_nook": "DINING",
}

ROOM_TITLE_LABELS: dict[str, str] = {
    "living_lounge": "Living Lounge",
    "kitchen_island": "Kitchen Island",
    "home_office": "Home Office",
    "dining_nook": "Dining Nook",
}

# ---------------------------------------------------------------------------
# Typography loader with macOS fallbacks
# ---------------------------------------------------------------------------

FONT_TYPE = ImageFont.FreeTypeFont | ImageFont.ImageFont

_SANS_CANDIDATES: list[tuple[str, dict[str, int]]] = [
    (
        "/System/Library/Fonts/Avenir Next.ttc",
        {"bold": 0, "demi": 2, "medium": 5, "regular": 7, "heavy": 8},
    ),
    (
        "/System/Library/Fonts/HelveticaNeue.ttc",
        {"bold": 1, "demi": 1, "medium": 10, "regular": 0, "heavy": 1},
    ),
]

_MONO_CANDIDATES: list[tuple[str, dict[str, int]]] = [
    ("/System/Library/Fonts/Menlo.ttc", {"regular": 0, "bold": 1}),
    ("/System/Library/Fonts/Courier.ttc", {"regular": 0, "bold": 1}),
]


def _load_font(
    candidates: list[tuple[str, dict[str, int]]],
    weight: str,
    size: int,
) -> FONT_TYPE:
    for path_str, index_map in candidates:
        path = Path(path_str)
        if path.exists():
            idx = index_map.get(weight, 0)
            try:
                return ImageFont.truetype(str(path), size=size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


@dataclass(frozen=True)
class FontPack:
    """Preloaded PIL font bundle shared across frames."""

    wordmark: FONT_TYPE
    title: FONT_TYPE
    title_bold: FONT_TYPE
    label: FONT_TYPE
    label_demi: FONT_TYPE
    tiny: FONT_TYPE
    mono_tiny: FONT_TYPE
    mono_sm: FONT_TYPE
    mono_md: FONT_TYPE
    mono_lg: FONT_TYPE
    mono_xl: FONT_TYPE
    banner_eyebrow: FONT_TYPE
    banner_headline: FONT_TYPE
    banner_sub: FONT_TYPE
    banner_kpi: FONT_TYPE
    banner_kpi_label: FONT_TYPE
    banner_table_hdr: FONT_TYPE
    banner_table: FONT_TYPE
    banner_table_bold: FONT_TYPE


def load_fonts() -> FontPack:
    """Load crisp macOS fonts with safe fallbacks for headless environments."""
    return FontPack(
        wordmark=_load_font(_SANS_CANDIDATES, "bold", 17),
        title=_load_font(_SANS_CANDIDATES, "medium", 12),
        title_bold=_load_font(_SANS_CANDIDATES, "demi", 11),
        label=_load_font(_SANS_CANDIDATES, "regular", 10),
        label_demi=_load_font(_SANS_CANDIDATES, "demi", 10),
        tiny=_load_font(_SANS_CANDIDATES, "medium", 9),
        mono_tiny=_load_font(_MONO_CANDIDATES, "bold", 9),
        mono_sm=_load_font(_MONO_CANDIDATES, "regular", 10),
        mono_md=_load_font(_MONO_CANDIDATES, "bold", 11),
        mono_lg=_load_font(_MONO_CANDIDATES, "bold", 16),
        mono_xl=_load_font(_MONO_CANDIDATES, "bold", 17),
        banner_eyebrow=_load_font(_MONO_CANDIDATES, "bold", 11),
        banner_headline=_load_font(_SANS_CANDIDATES, "bold", 28),
        banner_sub=_load_font(_SANS_CANDIDATES, "regular", 13),
        banner_kpi=_load_font(_MONO_CANDIDATES, "bold", 27),
        banner_kpi_label=_load_font(_SANS_CANDIDATES, "demi", 10),
        banner_table_hdr=_load_font(_SANS_CANDIDATES, "demi", 11),
        banner_table=_load_font(_MONO_CANDIDATES, "regular", 12),
        banner_table_bold=_load_font(_MONO_CANDIDATES, "bold", 12),
    )


# ---------------------------------------------------------------------------
# JSON / telemetry access helpers
# ---------------------------------------------------------------------------


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _as_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else default
    return default


def _as_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(round(value))
    return default


def _room_short(room_key: str) -> str:
    return ROOM_SHORT_LABELS.get(room_key, room_key[:3].title() if room_key else "?")


def _room_caps(room_key: str) -> str:
    return ROOM_DISPLAY_LABELS.get(room_key, room_key.replace("_", " ").upper()[:8] or "—")


def _room_title(room_key: str) -> str:
    return ROOM_TITLE_LABELS.get(room_key, room_key.replace("_", " ").title() or "Unknown")


def _fit_panel(img: Image.Image, target_w: int = PANEL_W, target_h: int = PANEL_H) -> Image.Image:
    rgb = img.convert("RGB")
    if rgb.size == (target_w, target_h):
        return rgb
    src_w, src_h = rgb.size
    scale = max(target_w / src_w, target_h / src_h)
    new_w = max(target_w, round(src_w * scale))
    new_h = max(target_h, round(src_h * scale))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return resized.crop((left, top, left + target_w, top + target_h))


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: FONT_TYPE) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_text_y_centered(
    draw: ImageDraw.ImageDraw,
    x: float,
    y_center: float,
    text: str,
    font: FONT_TYPE,
    fill: RGBA,
    *,
    anchor_x: str = "l",
) -> None:
    draw.text((x, y_center), text, font=font, fill=fill, anchor=f"{anchor_x}m")


def _smoothstep(t: float) -> float:
    clamped = max(0.0, min(1.0, t))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def _zoom_canvas(img: Image.Image, factor: float) -> Image.Image:
    if factor <= 1.0001:
        return img
    w, h = img.size
    crop_w = w / factor
    crop_h = h / factor
    x0 = (w - crop_w) * 0.5
    y0 = (h - crop_h) * 0.5
    cropped = img.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    return cropped.resize((w, h), Image.Resampling.BICUBIC)


def _extract_benchmark_metrics(benchmark: dict[str, Any]) -> dict[str, Any]:
    """Normalize key summary fields from benchmark_results.json with safe defaults."""
    meta = _as_dict(benchmark.get("metadata"))
    agg = _as_dict(benchmark.get("aggregate"))
    feat = _as_dict(benchmark.get("featured"))
    static = _as_dict(benchmark.get("static_control"))
    trials = [_as_dict(t) for t in _as_list(benchmark.get("trials"))]

    vlm_lat_unit = _as_float(meta.get("modeled_vlm_latency_s_per_call"), 1.2)
    vlm_cost_unit = _as_float(meta.get("modeled_vlm_cost_usd_per_call"), 0.004)
    novelty_threshold = _as_float(meta.get("novelty_threshold"), 0.12)
    loci_version = str(meta.get("loci_version", "0.4.0"))
    rust_active = bool(meta.get("rust_hilbert_active", True))
    vector_dim = _as_int(meta.get("vector_dim"), 128)

    # Derive trial aggregates when omitted by synthetic unit-test fixtures.
    trial_vlm_total = sum(
        _as_int(t.get("vlm_only_calls", t.get("vlm_calls_baseline", 0))) for t in trials
    )
    trial_loci_total = sum(_as_int(t.get("loci_vlm_calls", t.get("loci_calls", 0))) for t in trials)

    total_vlm_calls = _as_int(
        agg.get("total_vlm_only_calls", agg.get("vlm_only_total_calls", trial_vlm_total))
    )
    total_loci_calls = _as_int(
        agg.get("total_loci_vlm_calls", agg.get("loci_total_calls", trial_loci_total))
    )
    vlm_calls_saved_pct = _as_float(
        agg.get("vlm_calls_saved_pct"),
        ((total_vlm_calls - total_loci_calls) / total_vlm_calls * 100.0)
        if total_vlm_calls > 0
        else 0.0,
    )

    total_vlm_lat_s = _as_float(agg.get("vlm_only_total_latency_s"), total_vlm_calls * vlm_lat_unit)
    total_loci_lat_s = _as_float(
        agg.get("loci_vlm_total_latency_s", agg.get("loci_total_latency_s")),
        total_loci_calls * vlm_lat_unit,
    )
    lat_saved_s = _as_float(
        agg.get("cumulative_latency_saved_s"), total_vlm_lat_s - total_loci_lat_s
    )

    total_vlm_cost = _as_float(agg.get("vlm_only_total_cost_usd"), total_vlm_calls * vlm_cost_unit)
    total_loci_cost = _as_float(agg.get("loci_total_cost_usd"), total_loci_calls * vlm_cost_unit)
    cost_saved = _as_float(agg.get("est_cost_saved_usd"), total_vlm_cost - total_loci_cost)

    recall_acc = _as_float(agg.get("recall_accuracy"), 1.0)
    num_trials = _as_int(agg.get("num_trials"), len(trials) or 12)
    recall_hits = _as_int(agg.get("recall_hits"), round(recall_acc * num_trials))

    lat_p50 = _as_float(agg.get("loci_latency_p50_ms"), 0.0)
    lat_p95 = _as_float(agg.get("loci_latency_p95_ms"), 0.0)
    lat_mean = _as_float(agg.get("loci_latency_mean_ms"), 0.0)
    total_queries = _as_int(agg.get("total_queries"), 0)

    feat_source = str(feat.get("source_room", "kitchen_island"))
    feat_dest = str(feat.get("dest_room", "home_office"))
    feat_vlm_calls = _as_int(feat.get("vlm_only_calls", feat.get("vlm_calls_baseline", 0)))
    feat_loci_calls = _as_int(feat.get("loci_vlm_calls", feat.get("loci_calls", 0)))
    feat_saved_pct = (
        ((feat_vlm_calls - feat_loci_calls) / feat_vlm_calls * 100.0) if feat_vlm_calls > 0 else 0.0
    )

    recalled_score = _as_float(feat.get("recalled_source_score"), 0.0)
    static_spikes = _as_int(static.get("novelty_spikes", 0))
    static_calls = _as_int(static.get("vlm_calls", 0))

    return {
        "loci_version": loci_version,
        "rust_active": rust_active,
        "vector_dim": vector_dim,
        "novelty_threshold": novelty_threshold,
        "vlm_lat_unit": vlm_lat_unit,
        "vlm_cost_unit": vlm_cost_unit,
        "num_trials": num_trials,
        "total_vlm_calls": total_vlm_calls,
        "total_loci_calls": total_loci_calls,
        "vlm_calls_saved_pct": vlm_calls_saved_pct,
        "total_vlm_lat_s": total_vlm_lat_s,
        "total_loci_lat_s": total_loci_lat_s,
        "lat_saved_s": lat_saved_s,
        "total_vlm_cost": total_vlm_cost,
        "total_loci_cost": total_loci_cost,
        "cost_saved": cost_saved,
        "recall_acc": recall_acc,
        "recall_hits": recall_hits,
        "lat_mean_ms": lat_mean,
        "lat_p50_ms": lat_p50,
        "lat_p95_ms": lat_p95,
        "total_queries": total_queries,
        "feat_source": feat_source,
        "feat_dest": feat_dest,
        "feat_vlm_calls": feat_vlm_calls,
        "feat_loci_calls": feat_loci_calls,
        "feat_saved_pct": feat_saved_pct,
        "recalled_source_score": recalled_score,
        "static_spikes": static_spikes,
        "static_calls": static_calls,
        "trials": trials,
        "feat": feat,
    }


def _safe_frame_dict(frames: list[Any], idx: int) -> dict[str, Any]:
    if not frames:
        return {}
    clamped = max(0, min(len(frames) - 1, idx))
    return _as_dict(frames[clamped])


def _recent_event(frames: list[Any], idx: int, key: str, window: int) -> bool:
    start = max(0, idx - window + 1)
    return any(bool(_safe_frame_dict(frames, j).get(key)) for j in range(start, idx + 1))


def _latest_nonzero_ms(frames: list[Any], idx: int) -> float:
    for j in range(min(idx, len(frames) - 1), -1, -1):
        val = _as_float(_safe_frame_dict(frames, j).get("loci_latency_ms"), 0.0)
        if val > 0.0:
            return val
    return 0.0


def _memory_node_count(trajectory: dict[str, Any], frame_idx: int) -> int:
    nodes = _as_list(trajectory.get("memory_nodes"))
    count = 0
    for node in nodes:
        if _as_int(_as_dict(node).get("frame_added"), 10**9) <= frame_idx:
            count += 1
    return count


# ---------------------------------------------------------------------------
# HUD drawing primitives
# ---------------------------------------------------------------------------


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    fill: RGBA,
    outline: RGBA,
    dot_color: RGBA | None = None,
    text: str,
    font: FONT_TYPE,
    text_color: RGBA,
    outline_width: int = 1,
    center_text: bool = False,
) -> None:
    radius = h // 2
    draw.rounded_rectangle(
        (x, y, x + w, y + h),
        radius=radius,
        fill=fill,
        outline=outline,
        width=outline_width,
    )
    mid_y = y + h / 2.0
    if center_text and dot_color is None:
        _draw_text_y_centered(draw, x + w / 2.0, mid_y, text, font, text_color, anchor_x="m")
        return
    if dot_color is not None:
        tw, _ = _text_size(draw, text, font)
        content_w = 8 + 7 + tw if center_text else tw
        sx = x + (w - content_w) / 2.0 if center_text else x + 11.0
        draw.ellipse((sx, mid_y - 3.5, sx + 7, mid_y + 3.5), fill=dot_color)
        _draw_text_y_centered(draw, sx + 13.0, mid_y, text, font, text_color, anchor_x="l")
    else:
        _draw_text_y_centered(draw, x + 11.0, mid_y, text, font, text_color, anchor_x="l")


def _draw_top_bar(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    frame_idx: int,
    fps: int,
    act1_end: int,
    transition_end: int,
    act2_end: int,
    metrics: dict[str, Any],
) -> None:
    draw.rectangle((0, 0, FRAME_W, TOP_BAR_H), fill=_hex_rgba(HEX_OBSIDIAN, 236))
    draw.line((0, TOP_BAR_H - 1, FRAME_W, TOP_BAR_H - 1), fill=C_BORDER, width=1)

    mid_y = TOP_BAR_H / 2.0
    # Left wordmark
    draw.ellipse((18, mid_y - 4, 26, mid_y + 4), fill=C_CYAN)
    _draw_text_y_centered(draw, 33, mid_y, "wherebase", fonts.wordmark, C_WHITE)
    wb_w, _ = _text_size(draw, "wherebase", fonts.wordmark)
    _draw_text_y_centered(draw, 33 + wb_w, mid_y, ".io", fonts.wordmark, C_CYAN)
    io_w, _ = _text_size(draw, ".io", fonts.wordmark)
    sep_x = 33 + wb_w + io_w + 14
    draw.line((sep_x, 16, sep_x, TOP_BAR_H - 16), fill=C_BORDER, width=1)
    _draw_text_y_centered(
        draw,
        sep_x + 14,
        mid_y,
        'Unitree G1 · "Where is the mug?"',
        fonts.title,
        C_SLATE,
    )

    # Center dynamic act badge
    if frame_idx <= act1_end:
        act_label = "ACT 1 · INITIAL PATROL"
        dot_c = C_SLATE
        border_c = _hex_rgba(HEX_SLATE, 130)
        fill_c = _hex_rgba(HEX_CARD, 230)
        pill_w = 210
    elif frame_idx <= transition_end:
        act_label = "MUG RELOCATED"
        dot_c = C_TERRACOTTA
        border_c = _hex_rgba(HEX_TERRACOTTA, 200)
        fill_c = _hex_rgba("#291410", 230)
        pill_w = 164
    elif frame_idx <= act2_end:
        act_label = "ACT 2 · WHERE IS THE MUG?"
        dot_c = C_CYAN
        border_c = _hex_rgba(HEX_CYAN, 175)
        fill_c = _hex_rgba("#09212A", 232)
        pill_w = 236
    else:
        act_label = "RESULTS · 12-TRIAL SUMMARY"
        dot_c = C_EMERALD
        border_c = _hex_rgba(HEX_EMERALD, 175)
        fill_c = _hex_rgba("#09231B", 232)
        pill_w = 240

    _draw_pill(
        draw,
        (FRAME_W - pill_w) // 2,
        11,
        pill_w,
        30,
        fill=fill_c,
        outline=border_c,
        dot_color=dot_c,
        text=act_label,
        font=fonts.title_bold,
        text_color=C_WHITE,
        center_text=True,
    )

    # Right LOCI version badge + timer
    t_s = frame_idx / max(fps, 1)
    timer_text = f"t = {t_s:04.1f}s"
    _draw_text_y_centered(
        draw, FRAME_W - 18, mid_y, timer_text, fonts.mono_md, C_SLATE, anchor_x="r"
    )
    tw, _ = _text_size(draw, timer_text, fonts.mono_md)
    ver_label = f"LOCI {metrics['loci_version']}"
    badge_w = 98
    _draw_pill(
        draw,
        FRAME_W - 18 - tw - 12 - badge_w,
        14,
        badge_w,
        24,
        fill=_hex_rgba("#08242C", 242),
        outline=_hex_rgba(HEX_CYAN, 175),
        text=ver_label,
        font=fonts.mono_md,
        text_color=C_CYAN,
        center_text=True,
    )


def _draw_bottom_bar(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    frame_idx: int,
    total_frames: int,
    fps: int,
    act1_end: int,
    transition_end: int,
    act2_end: int,
    metrics: dict[str, Any],
) -> None:
    y0 = FRAME_H - BOTTOM_BAR_H
    draw.rectangle((0, y0, FRAME_W, FRAME_H), fill=_hex_rgba(HEX_OBSIDIAN, 240))

    # Timeline progress track along top edge of bottom bar
    track_h = 3
    draw.rectangle((0, y0, FRAME_W, y0 + track_h), fill=_hex_rgba("#1E293B", 255))
    denom = max(total_frames - 1, 1)
    progress_x = round((min(frame_idx, denom) / denom) * FRAME_W)
    if frame_idx <= act1_end:
        prog_color = C_CYAN
    elif frame_idx <= transition_end:
        prog_color = C_TERRACOTTA
    elif frame_idx <= act2_end:
        prog_color = C_CYAN
    else:
        prog_color = C_EMERALD
    if progress_x > 0:
        draw.rectangle((0, y0, progress_x, y0 + track_h), fill=prog_color)

    for marker in (act1_end, transition_end, act2_end):
        mx = round((marker / denom) * FRAME_W)
        draw.rectangle((mx, y0, mx + 2, y0 + track_h), fill=C_WHITE)

    mid_y = y0 + track_h + (BOTTOM_BAR_H - track_h) / 2.0
    footnote = (
        f"*VLM latency {metrics['vlm_lat_unit']:.1f}s & "
        f"${metrics['vlm_cost_unit']:.3f}/call modeled"
        " · LOCI latency measured live (LocalLociClient, Rust Hilbert)"
    )
    _draw_text_y_centered(draw, 18, mid_y, footnote, fonts.label, C_SLATE)

    route = f"{_room_title(metrics['feat_source'])} \u2192 {_room_title(metrics['feat_dest'])}"
    right_meta = f"{route}  ·  {total_frames / max(fps, 1):.1f}s @ {fps} fps"
    _draw_text_y_centered(
        draw, FRAME_W - 18, mid_y, right_meta, fonts.mono_sm, C_SLATE_DIM, anchor_x="r"
    )


def _draw_left_hud(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    frame_idx: int,
    left_frames: list[Any],
    left_data: dict[str, Any],
    act1_end: int,
    transition_end: int,
) -> None:
    x, y, w, h = 16, TOP_BAR_H + 12, 278, 84
    vlm_flash = _recent_event(left_frames, frame_idx, "is_vlm_call", VLM_FLASH_FRAMES)
    card_outline = _hex_rgba(HEX_AMBER, 175) if vlm_flash else C_BORDER

    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=10, fill=C_CARD, outline=card_outline, width=1
    )
    # Amber accent bar along left edge
    draw.rounded_rectangle((x, y + 8, x + 4, y + h - 8), radius=2, fill=C_AMBER)

    _draw_text_y_centered(draw, x + 15, y + 17, "VLM-ONLY HUMANOID", fonts.title_bold, C_WHITE)
    room_txt = _room_caps(str(left_data.get("room", "")))
    _draw_text_y_centered(
        draw, x + w - 12, y + 17, room_txt, fonts.mono_tiny, C_SLATE, anchor_x="r"
    )
    draw.line((x + 12, y + 30, x + w - 12, y + 30), fill=_hex_rgba(HEX_BORDER, 210), width=1)

    vlm_calls = _as_int(left_data.get("vlm_calls"), 0)
    latency_s = _as_float(left_data.get("latency_s"), 0.0)
    cost_usd = _as_float(left_data.get("cost_usd"), 0.0)

    cols = [
        (x + 15, "VLM CALLS", f"{vlm_calls:d}", C_AMBER if vlm_calls > 0 else C_WHITE),
        (x + 102, "LATENCY (s)*", f"{latency_s:0.1f}", C_WHITE),
        (x + 194, "EST. COST ($)*", f"{cost_usd:0.3f}", C_WHITE),
    ]
    for cx, lbl, val, col in cols:
        _draw_text_y_centered(draw, cx, y + 44, lbl, fonts.tiny, C_SLATE)
        _draw_text_y_centered(draw, cx, y + 65, val, fonts.mono_lg, col)

    # Dynamic status pill beneath card
    py = y + h + 8
    mug_found = bool(left_data.get("mug_found"))

    # Dynamic pill widths hug text cleanly with symmetric horizontal padding
    def _auto_pill(
        text: str,
        font: FONT_TYPE,
        *,
        fill: RGBA,
        outline: RGBA,
        dot_color: RGBA,
        text_color: RGBA,
    ) -> None:
        tw, _ = _text_size(draw, text, font)
        pw = max(120, tw + 38)
        _draw_pill(
            draw,
            x,
            py,
            pw,
            24,
            fill=fill,
            outline=outline,
            dot_color=dot_color,
            text=text,
            font=font,
            text_color=text_color,
        )

    if vlm_flash and not mug_found:
        pulse = 0.5 + 0.5 * math.sin(frame_idx * 1.4)
        alpha_fill = int(205 + 40 * pulse)
        _auto_pill(
            "CALLING VLM...",
            fonts.mono_md,
            fill=_hex_rgba("#382307", alpha_fill),
            outline=C_AMBER,
            dot_color=C_AMBER,
            text_color=C_GOLD,
        )
    elif mug_found:
        _auto_pill(
            "MUG LOCATED ✓",
            fonts.mono_md,
            fill=_hex_rgba("#1A2029", 220),
            outline=_hex_rgba(HEX_SLATE, 160),
            dot_color=C_AMBER,
            text_color=C_WHITE,
        )
    elif frame_idx <= act1_end:
        _auto_pill(
            "PATROL · NO MEMORY",
            fonts.mono_tiny,
            fill=_hex_rgba(HEX_CARD, 210),
            outline=_hex_rgba(HEX_BORDER, 220),
            dot_color=C_SLATE,
            text_color=C_SLATE,
        )
    elif frame_idx <= transition_end:
        _auto_pill(
            "STANDBY · BLIND",
            fonts.mono_tiny,
            fill=_hex_rgba(HEX_CARD, 210),
            outline=_hex_rgba(HEX_TERRACOTTA, 140),
            dot_color=C_TERRACOTTA,
            text_color=C_SLATE,
        )
    else:
        _auto_pill(
            "SEARCHING ROOMS",
            fonts.mono_tiny,
            fill=_hex_rgba("#271A08", 215),
            outline=_hex_rgba(HEX_AMBER, 130),
            dot_color=C_AMBER,
            text_color=C_SLATE,
        )


def _draw_right_hud(
    draw: ImageDraw.ImageDraw,
    fonts: FontPack,
    frame_idx: int,
    trajectory: dict[str, Any],
    right_frames: list[Any],
    right_data: dict[str, Any],
    act1_end: int,
    transition_end: int,
    novelty_threshold: float,
    recalled_score: float = 0.0,
) -> None:
    x, y, w, h = PANEL_W + 16, TOP_BAR_H + 12, 336, 90
    spike_flash = _recent_event(right_frames, frame_idx, "is_novelty_spike", NOVELTY_FLASH_FRAMES)
    match_flash = _recent_event(right_frames, frame_idx, "is_match", MATCH_FLASH_FRAMES)
    mug_found = bool(right_data.get("mug_found"))
    card_outline = (
        _hex_rgba(HEX_GOLD, 210)
        if spike_flash and not mug_found
        else _hex_rgba(HEX_CYAN, 175)
        if mug_found
        else C_BORDER
    )

    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=10, fill=C_CARD, outline=card_outline, width=1
    )
    # Cyan accent bar along left edge
    draw.rounded_rectangle((x, y + 8, x + 4, y + h - 8), radius=2, fill=C_CYAN)

    _draw_text_y_centered(draw, x + 15, y + 17, "LOCI + VLM HUMANOID", fonts.title_bold, C_WHITE)
    room_txt = _room_caps(str(right_data.get("room", "")))
    _draw_text_y_centered(draw, x + w - 12, y + 17, room_txt, fonts.mono_tiny, C_CYAN, anchor_x="r")
    draw.line((x + 12, y + 30, x + w - 12, y + 30), fill=_hex_rgba(HEX_BORDER, 210), width=1)

    vlm_calls = _as_int(right_data.get("vlm_calls"), 0)
    cur_ms = _as_float(right_data.get("loci_latency_ms"), 0.0)
    shown_ms = cur_ms if cur_ms > 0.0 else _latest_nonzero_ms(right_frames, frame_idx)
    novelty = _as_float(right_data.get("novelty"), 0.0)
    nodes_count = _memory_node_count(trajectory, frame_idx)
    if frame_idx <= transition_end:
        recall_str = f"{nodes_count} st"
    elif mug_found:
        recall_str = "HIT"
    elif recalled_score > 0.0:
        recall_str = f"{recalled_score:0.2f}"
    else:
        recall_str = "ACTIVE"
    recall_color = C_CYAN if mug_found else C_EMERALD if frame_idx > transition_end else C_WHITE
    nov_color = (
        C_GOLD
        if novelty >= novelty_threshold
        else C_EMERALD
        if frame_idx > transition_end
        else C_SLATE
    )

    cols = [
        (x + 15, "VLM CALLS", f"{vlm_calls:d}", C_CYAN if vlm_calls <= 2 else C_WHITE),
        (x + 86, "LOCI LAT. (ms)", f"{shown_ms:0.2f}" if shown_ms > 0 else "—", C_WHITE),
        (x + 181, "NOVELTY", f"{novelty:0.2f}", nov_color),
        (x + 252, "4D RECALL", recall_str, recall_color),
    ]
    for cx, lbl, val, col in cols:
        _draw_text_y_centered(draw, cx, y + 43, lbl, fonts.tiny, C_SLATE)
        _draw_text_y_centered(draw, cx, y + 63, val, fonts.mono_lg, col)

    # Subtle bottom novelty gauge inside card (0.00 -> 0.35 scale with threshold tick)
    gx0, gx1 = x + 15, x + w - 14
    gy = y + h - 10
    gw = gx1 - gx0
    max_nov = 0.35
    draw.rounded_rectangle((gx0, gy, gx1, gy + 4), radius=2, fill=_hex_rgba("#1E293B", 230))
    fill_frac = min(1.0, max(0.0, novelty / max_nov))
    if fill_frac > 0.01:
        fill_col = C_GOLD if novelty >= novelty_threshold else C_EMERALD
        draw.rounded_rectangle(
            (gx0, gy, gx0 + max(4, round(gw * fill_frac)), gy + 4),
            radius=2,
            fill=fill_col,
        )
    tx = gx0 + round(gw * min(1.0, novelty_threshold / max_nov))
    draw.line((tx, gy - 2, tx, gy + 6), fill=C_WHITE, width=1)

    # Dynamic status pill beneath card
    py = y + h + 8

    def _auto_pill_r(
        text: str,
        font: FONT_TYPE,
        *,
        fill: RGBA,
        outline: RGBA,
        dot_color: RGBA,
        text_color: RGBA,
    ) -> None:
        tw, _ = _text_size(draw, text, font)
        pw = max(120, tw + 38)
        _draw_pill(
            draw,
            x,
            py,
            pw,
            24,
            fill=fill,
            outline=outline,
            dot_color=dot_color,
            text=text,
            font=font,
            text_color=text_color,
        )

    if spike_flash and mug_found:
        _auto_pill_r(
            "SPIKE \u2192 MUG LOCATED ✓",
            fonts.mono_md,
            fill=_hex_rgba("#2B2208", 236),
            outline=C_GOLD,
            dot_color=C_CYAN,
            text_color=C_GOLD,
        )
    elif mug_found:
        _auto_pill_r(
            "MUG LOCATED ✓",
            fonts.mono_md,
            fill=_hex_rgba("#072730", 232),
            outline=C_CYAN,
            dot_color=C_CYAN,
            text_color=C_CYAN,
        )
    elif spike_flash:
        _auto_pill_r(
            "NOVELTY SPIKE \u2192 VLM",
            fonts.mono_md,
            fill=_hex_rgba("#2E2307", 236),
            outline=C_GOLD,
            dot_color=C_GOLD,
            text_color=C_GOLD,
        )
    elif frame_idx <= act1_end:
        _auto_pill_r(
            "INDEXING 4D MEMORY",
            fonts.mono_tiny,
            fill=_hex_rgba("#08232C", 218),
            outline=_hex_rgba(HEX_CYAN, 130),
            dot_color=C_CYAN,
            text_color=C_CYAN,
        )
    elif frame_idx <= transition_end:
        _auto_pill_r(
            "AWAITING RE-CHECK",
            fonts.mono_tiny,
            fill=_hex_rgba(HEX_CARD, 212),
            outline=_hex_rgba(HEX_TERRACOTTA, 140),
            dot_color=C_TERRACOTTA,
            text_color=C_SLATE,
        )
    else:
        pill_fill = _hex_rgba("#072A20", 234) if match_flash else _hex_rgba("#07221A", 214)
        _auto_pill_r(
            "MEMORY MATCH · 0 VLM",
            fonts.mono_md,
            fill=pill_fill,
            outline=C_EMERALD,
            dot_color=C_EMERALD,
            text_color=C_EMERALD,
        )


def _draw_summary_banner(
    base_rgb: Image.Image,
    fonts: FontPack,
    metrics: dict[str, Any],
    fade: float,
) -> Image.Image:
    """Render dark frosted-glass summary card over a gently blurred/zoomed frame."""
    # Blur background slightly inside banner region for crisp frosted-glass depth.
    blurred = base_rgb.filter(ImageFilter.GaussianBlur(radius=6.0))
    scrim = Image.new("RGBA", (FRAME_W, FRAME_H), _hex_rgba(HEX_OBSIDIAN, round(155 * fade)))
    backdrop = Image.alpha_composite(
        Image.blend(base_rgb, blurred, alpha=0.82 * fade).convert("RGBA"),
        scrim,
    )

    overlay = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    bx0, by0, bx1, by1 = 112, 86, FRAME_W - 112, FRAME_H - 64
    bw = bx1 - bx0
    alpha_card = round(226 * fade)
    draw.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=18,
        fill=_hex_rgba("#0F1520", alpha_card),
        outline=_hex_rgba(HEX_BORDER, round(240 * fade)),
        width=2,
    )
    # Top dual accent strip (amber left -> cyan right)
    mid_x = bx0 + bw // 2
    draw.rounded_rectangle(
        (bx0 + 20, by0, mid_x - 2, by0 + 4),
        radius=2,
        fill=_hex_rgba(HEX_AMBER, round(240 * fade)),
    )
    draw.rounded_rectangle(
        (mid_x + 2, by0, bx1 - 20, by0 + 4),
        radius=2,
        fill=_hex_rgba(HEX_CYAN, round(240 * fade)),
    )

    a_txt = round(255 * fade)
    _draw_text_y_centered(
        draw,
        FRAME_W / 2.0,
        by0 + 34,
        f"WHEREBASE.IO  ·  LOCI {metrics['loci_version']}  ·  UNITREE G1 BENCHMARK",
        fonts.banner_eyebrow,
        _hex_rgba(HEX_CYAN, a_txt),
        anchor_x="m",
    )
    _draw_text_y_centered(
        draw,
        FRAME_W / 2.0,
        by0 + 76,
        "Spatial Memory Replaces Brute-Force VLM Polling",
        fonts.banner_headline,
        _hex_rgba(HEX_WHITE, a_txt),
        anchor_x="m",
    )
    sub = (
        f"Featured: {_room_title(metrics['feat_source'])} -> {_room_title(metrics['feat_dest'])}"
        f"  ·  {metrics['num_trials']}-Trial All-Pairs Relocation Suite"
        f"  ·  {'Rust Hilbert Active' if metrics['rust_active'] else 'Python Backend'}"
    )
    _draw_text_y_centered(
        draw,
        FRAME_W / 2.0,
        by0 + 110,
        sub,
        fonts.banner_sub,
        _hex_rgba(HEX_SLATE, a_txt),
        anchor_x="m",
    )

    # 4 Hero KPI tiles
    gap = 16
    inner_w = bw - 64
    tile_w = (inner_w - 3 * gap) // 4
    tile_y0 = by0 + 142
    tile_h = 114
    kpis = [
        (
            "VLM CALLS SAVED",
            f"{metrics['vlm_calls_saved_pct']:.1f}%",
            f"{metrics['total_loci_calls']} vs {metrics['total_vlm_calls']}"
            f" calls ({metrics['num_trials']} trials)",
            HEX_CYAN,
        ),
        (
            "4D RECALL ACCURACY",
            f"{metrics['recall_acc'] * 100:.0f}%",
            f"{metrics['recall_hits']}/{metrics['num_trials']} relocation pairs",
            HEX_EMERALD,
        ),
        (
            "LOCI P50 / P95",
            f"{metrics['lat_p50_ms']:.3f} ms",
            f"p95 {metrics['lat_p95_ms']:.3f} ms · measured live",
            HEX_WHITE,
        ),
        (
            "COST SAVED (12 TRIALS)*",
            f"${metrics['cost_saved']:.2f}",
            f"{metrics['lat_saved_s']:.0f}s latency saved*",
            HEX_GOLD,
        ),
    ]
    for i, (label, big_val, sub_txt, accent) in enumerate(kpis):
        tx0 = bx0 + 32 + i * (tile_w + gap)
        draw.rounded_rectangle(
            (tx0, tile_y0, tx0 + tile_w, tile_y0 + tile_h),
            radius=12,
            fill=_hex_rgba(HEX_CARD, round(235 * fade)),
            outline=_hex_rgba(accent, round(105 * fade)),
            width=1,
        )
        draw.rounded_rectangle(
            (tx0 + 14, tile_y0, tx0 + 58, tile_y0 + 3),
            radius=1,
            fill=_hex_rgba(accent, round(220 * fade)),
        )
        _draw_text_y_centered(
            draw,
            tx0 + 16,
            tile_y0 + 24,
            label,
            fonts.banner_kpi_label,
            _hex_rgba(HEX_SLATE, a_txt),
        )
        _draw_text_y_centered(
            draw,
            tx0 + 16,
            tile_y0 + 62,
            big_val,
            fonts.banner_kpi,
            _hex_rgba(accent, a_txt),
        )
        _draw_text_y_centered(
            draw,
            tx0 + 16,
            tile_y0 + 93,
            sub_txt,
            fonts.label,
            _hex_rgba(HEX_SLATE, a_txt),
        )

    # Compact comparison table
    tab_x0 = bx0 + 32
    tab_x1 = bx1 - 32
    tab_y0 = tile_y0 + tile_h + 24
    row_h = 44
    col_x = [tab_x0 + 18, tab_x0 + 365, tab_x0 + 565, tab_x0 + 765]

    draw.rounded_rectangle(
        (tab_x0, tab_y0, tab_x1, tab_y0 + row_h * 5),
        radius=12,
        fill=_hex_rgba(HEX_OBSIDIAN, round(170 * fade)),
        outline=_hex_rgba(HEX_BORDER, round(210 * fade)),
        width=1,
    )

    headers = [
        ("BENCHMARK METRIC", HEX_SLATE),
        ("VLM-ONLY", HEX_AMBER),
        ("LOCI + VLM", HEX_CYAN),
        ("SAVED / RESULT", HEX_EMERALD),
    ]
    for cx, (hdr, hcol) in zip(col_x, headers, strict=True):
        _draw_text_y_centered(
            draw, cx, tab_y0 + row_h * 0.5, hdr, fonts.banner_table_hdr, _hex_rgba(hcol, a_txt)
        )

    rows = [
        (
            f"Featured ({_room_short(metrics['feat_source'])}"
            f" -> {_room_short(metrics['feat_dest'])}) VLM Calls",
            f"{metrics['feat_vlm_calls']} calls",
            f"{metrics['feat_loci_calls']} calls",
            f"-{metrics['feat_saved_pct']:.1f}% calls",
        ),
        (
            f"{metrics['num_trials']}-Trial Total VLM Calls",
            f"{metrics['total_vlm_calls']} calls",
            f"{metrics['total_loci_calls']} calls",
            f"-{metrics['vlm_calls_saved_pct']:.1f}% calls",
        ),
        (
            f"{metrics['num_trials']}-Trial Modeled Latency / Cost*",
            f"{metrics['total_vlm_lat_s']:.1f}s / ${metrics['total_vlm_cost']:.2f}",
            f"{metrics['total_loci_lat_s']:.1f}s / ${metrics['total_loci_cost']:.2f}",
            f"{metrics['lat_saved_s']:.1f}s / ${metrics['cost_saved']:.2f}",
        ),
        (
            "Static Control (mug unmoved)",
            "—",
            f"{metrics['static_calls']} VLM calls",
            f"{metrics['static_spikes']} false spikes",
        ),
    ]
    for r_idx, (metric_lbl, left_val, right_val, delta_val) in enumerate(rows, start=1):
        ry = tab_y0 + r_idx * row_h
        draw.line(
            (tab_x0 + 12, ry, tab_x1 - 12, ry),
            fill=_hex_rgba(HEX_BORDER, round(155 * fade)),
            width=1,
        )
        mid_y = ry + row_h * 0.5
        _draw_text_y_centered(
            draw, col_x[0], mid_y, metric_lbl, fonts.banner_table, _hex_rgba(HEX_WHITE, a_txt)
        )
        _draw_text_y_centered(
            draw, col_x[1], mid_y, left_val, fonts.banner_table, _hex_rgba(HEX_AMBER, a_txt)
        )
        _draw_text_y_centered(
            draw, col_x[2], mid_y, right_val, fonts.banner_table_bold, _hex_rgba(HEX_CYAN, a_txt)
        )
        _draw_text_y_centered(
            draw, col_x[3], mid_y, delta_val, fonts.banner_table_bold, _hex_rgba(HEX_EMERALD, a_txt)
        )

    footer_note = (
        f"*Modeled frontier VLM: {metrics['vlm_lat_unit']:.1f}s/call & "
        f"${metrics['vlm_cost_unit']:.3f}/call."
        f" Embeddings: deterministic {metrics['vector_dim']}-d vectors."
        " LOCI latencies measured live."
    )
    _draw_text_y_centered(
        draw,
        FRAME_W / 2.0,
        by1 - 24,
        footer_note,
        fonts.label,
        _hex_rgba(HEX_SLATE, a_txt),
        anchor_x="m",
    )

    return Image.alpha_composite(backdrop, overlay)


# ---------------------------------------------------------------------------
# Public frame compositor API
# ---------------------------------------------------------------------------


def composite_frame(
    left_img: Image.Image,
    right_img: Image.Image,
    frame_idx: int,
    trajectory: dict[str, Any],
    benchmark: dict[str, Any],
    *,
    fonts: FontPack | None = None,
    hold_source: tuple[Image.Image, Image.Image] | None = None,
) -> Image.Image:
    """Compose a single 1280x720 RGB split-screen frame with wherebase.io HUD.

    Frames ``0..act2_end`` show live split-screen panels with top bar, HUD cards,
    dynamic status pills, and bottom honesty/progress bar. Frames above
    ``act2_end`` smoothly zoom the held final frame (``1.00 -> 1.03``) behind a
    dark frosted-glass benchmark summary banner.
    """
    active_fonts = fonts or load_fonts()
    metrics = _extract_benchmark_metrics(benchmark)

    fps = _as_int(trajectory.get("fps"), DEFAULT_FPS)
    total_frames = _as_int(trajectory.get("total_frames"), DEFAULT_TOTAL_FRAMES)
    act1_end = _as_int(trajectory.get("act1_end"), DEFAULT_ACT1_END)
    transition_end = _as_int(trajectory.get("transition_end"), DEFAULT_TRANSITION_END)
    act2_end = _as_int(trajectory.get("act2_end"), DEFAULT_ACT2_END)
    novelty_threshold = _as_float(trajectory.get("novelty_threshold"), metrics["novelty_threshold"])

    is_summary = frame_idx > act2_end
    src_left, src_right = (
        hold_source if (is_summary and hold_source is not None) else (left_img, right_img)
    )

    canvas_rgb = Image.new("RGB", (FRAME_W, FRAME_H), C_OBSIDIAN[:3])
    canvas_rgb.paste(_fit_panel(src_left), (0, 0))
    canvas_rgb.paste(_fit_panel(src_right), (PANEL_W, 0))

    # Crisp 2 px divider between panels
    div_draw = ImageDraw.Draw(canvas_rgb)
    div_draw.rectangle((PANEL_W - 1, 0, PANEL_W, FRAME_H), fill=C_BORDER[:3])

    if is_summary:
        hold_len = max(1, total_frames - 1 - act2_end)
        prog = max(0.0, min(1.0, (frame_idx - act2_end) / hold_len))
        zoom = 1.0 + 0.03 * _smoothstep(prog)
        canvas_rgb = _zoom_canvas(canvas_rgb, zoom)
        fade = _smoothstep((frame_idx - act2_end) / 10.0)
        composed = _draw_summary_banner(canvas_rgb, active_fonts, metrics, fade)
    else:
        composed = canvas_rgb.convert("RGBA")
        hud = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
        hud_draw = ImageDraw.Draw(hud)
        left_frames = _as_list(trajectory.get("left"))
        right_frames = _as_list(trajectory.get("right"))
        left_data = _safe_frame_dict(left_frames, frame_idx)
        right_data = _safe_frame_dict(right_frames, frame_idx)
        _draw_left_hud(
            hud_draw, active_fonts, frame_idx, left_frames, left_data, act1_end, transition_end
        )
        _draw_right_hud(
            hud_draw,
            active_fonts,
            frame_idx,
            trajectory,
            right_frames,
            right_data,
            act1_end,
            transition_end,
            novelty_threshold,
            recalled_score=metrics["recalled_source_score"],
        )
        composed = Image.alpha_composite(composed, hud)

    chrome = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
    chrome_draw = ImageDraw.Draw(chrome)
    _draw_top_bar(
        chrome_draw,
        active_fonts,
        frame_idx,
        fps,
        act1_end,
        transition_end,
        act2_end,
        metrics,
    )
    _draw_bottom_bar(
        chrome_draw,
        active_fonts,
        frame_idx,
        total_frames,
        fps,
        act1_end,
        transition_end,
        act2_end,
        metrics,
    )
    final_rgba = Image.alpha_composite(composed, chrome)
    return final_rgba.convert("RGB")


# ---------------------------------------------------------------------------
# 2x2 Dark editorial benchmark chart (2400x1350)
# ---------------------------------------------------------------------------


def _style_dark_ax(ax: Axes) -> None:
    ax.set_facecolor(HEX_CARD)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(HEX_BORDER)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=HEX_SLATE, labelsize=8.5, length=3, color=HEX_BORDER)
    ax.yaxis.grid(True, color=HEX_BORDER, linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)


def _collect_query_latencies(benchmark: dict[str, Any]) -> np.ndarray:
    """Gather all real measured per-query latencies in ms from benchmark_results.json."""
    samples: list[float] = []
    agg = _as_dict(benchmark.get("aggregate"))
    for key in ("query_latencies_ms", "all_query_latencies_ms", "loci_latencies_ms"):
        vals = _as_list(agg.get(key)) or _as_list(benchmark.get(key))
        for v in vals:
            fv = _as_float(v, -1.0)
            if fv > 0.0:
                samples.append(fv)
    if not samples:
        for trial in _as_list(benchmark.get("trials")):
            tdict = _as_dict(trial)
            for key in ("query_latencies_ms", "loci_latencies_ms"):
                for v in _as_list(tdict.get(key)):
                    fv = _as_float(v, -1.0)
                    if fv > 0.0:
                        samples.append(fv)
            trace = _as_list(tdict.get("act2_trace"))
            for step in trace:
                fv = _as_float(_as_dict(step).get("loci_latency_ms"), -1.0)
                if fv > 0.0:
                    samples.append(fv)
    if not samples:
        feat = _as_dict(benchmark.get("featured"))
        for step in _as_list(feat.get("act2_trace")):
            fv = _as_float(_as_dict(step).get("loci_latency_ms"), -1.0)
            if fv > 0.0:
                samples.append(fv)
    if not samples:
        for trial in _as_list(benchmark.get("trials")):
            tdict = _as_dict(trial)
            for key in ("loci_latency_mean_ms", "loci_latency_p50_ms"):
                fv = _as_float(tdict.get(key), -1.0)
                if fv > 0.0:
                    samples.append(fv)
                    break
    return np.array(samples, dtype=np.float64)


def generate_benchmark_chart(
    benchmark: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render a 2400x1350 (2x HiDPI) dark editorial 2x2 benchmark figure."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics = _extract_benchmark_metrics(benchmark)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Avenir Next", "Helvetica Neue", "DejaVu Sans"],
            "axes.edgecolor": HEX_BORDER,
            "axes.labelcolor": HEX_SLATE,
            "text.color": HEX_WHITE,
            "xtick.color": HEX_SLATE,
            "ytick.color": HEX_SLATE,
        }
    )

    fig = plt.figure(figsize=(16, 9), dpi=150, facecolor=HEX_OBSIDIAN)
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.06,
        right=0.955,
        top=0.845,
        bottom=0.095,
        wspace=0.22,
        hspace=0.36,
    )

    # Editorial header (tightened .io kerning + crisp separator)
    fig.text(0.06, 0.942, "wherebase", fontsize=17, fontweight="bold", color=HEX_WHITE, va="center")
    fig.text(0.1368, 0.942, ".io", fontsize=17, fontweight="bold", color=HEX_CYAN, va="center")
    fig.text(0.167, 0.942, "|", fontsize=16, color=HEX_BORDER, va="center")
    fig.text(
        0.180,
        0.942,
        f"LOCI {metrics['loci_version']} vs. VLM-Only  —  Unitree G1 “Where is the mug?” Benchmark",
        fontsize=15.5,
        fontweight="bold",
        color=HEX_WHITE,
        va="center",
    )
    rust_tag = "Rust Hilbert Active" if metrics["rust_active"] else "Python Backend"
    fig.text(
        0.06,
        0.903,
        f"{metrics['num_trials']} ordered relocation pairs (4 rooms)  ·  "
        f"{metrics['vector_dim']}-d descriptors  ·  "
        f"Novelty threshold {metrics['novelty_threshold']:.2f}  ·  {rust_tag}",
        fontsize=10.5,
        color=HEX_SLATE,
        va="center",
    )

    # Header summary pill on right
    pill_box = FancyBboxPatch(
        (0.79, 0.892),
        0.165,
        0.068,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor="#08242C",
        edgecolor=HEX_CYAN,
        linewidth=1.1,
    )
    fig.patches.append(pill_box)
    fig.text(
        0.8725,
        0.935,
        f"{metrics['vlm_calls_saved_pct']:.1f}% VLM CALLS SAVED",
        fontsize=9.5,
        fontweight="bold",
        color=HEX_CYAN,
        ha="center",
        va="center",
    )
    fig.text(
        0.8725,
        0.909,
        f"{metrics['recall_hits']}/{metrics['num_trials']} Recall"
        f"  ·  p50 {metrics['lat_p50_ms']:.3f} ms",
        fontsize=8.6,
        color=HEX_WHITE,
        ha="center",
        va="center",
        family="Menlo",
    )

    # --- Panel 1: VLM Calls per Trial ---
    ax1 = fig.add_subplot(outer[0, 0])
    _style_dark_ax(ax1)
    trials = metrics["trials"]
    if trials:
        labels = [
            f"{_room_short(str(t.get('source_room', '')))}"
            f"\u2192{_room_short(str(t.get('dest_room', '')))}"
            for t in trials
        ]
        vlm_vals = [
            _as_int(t.get("vlm_only_calls", t.get("vlm_calls_baseline", 0))) for t in trials
        ]
        loci_vals = [_as_int(t.get("loci_vlm_calls", t.get("loci_calls", 0))) for t in trials]
        x = np.arange(len(trials), dtype=np.float64)
        bw = 0.37
        bars_vlm = ax1.bar(
            x - bw / 2, vlm_vals, width=bw, color=HEX_AMBER, alpha=0.92, label="VLM-Only", zorder=3
        )
        bars_loci = ax1.bar(
            x + bw / 2,
            loci_vals,
            width=bw,
            color=HEX_CYAN,
            alpha=0.95,
            label="LOCI + VLM",
            zorder=3,
        )
        max_bar = max(max(vlm_vals, default=1), max(loci_vals, default=1), 1)
        ax1.set_ylim(0, max_bar * 1.28)
        for rect in bars_vlm:
            hval = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                hval + max_bar * 0.025,
                f"{int(hval)}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=HEX_AMBER,
                family="Menlo",
            )
        for rect in bars_loci:
            hval = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2,
                hval + max_bar * 0.025,
                f"{int(hval)}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=HEX_CYAN,
                fontweight="bold",
                family="Menlo",
            )
        # Highlight featured scenario tick label (Menlo supports crisp U+2192 arrow)
        ax1.set_xticks(x)
        xtick_objs = ax1.set_xticklabels(
            labels, fontsize=7.6, rotation=24, ha="right", family="Menlo"
        )
        feat_lbl = f"{_room_short(metrics['feat_source'])}\u2192{_room_short(metrics['feat_dest'])}"
        for lbl_obj in xtick_objs:
            if lbl_obj.get_text() == feat_lbl:
                lbl_obj.set_color(HEX_CYAN)
                lbl_obj.set_fontweight("bold")
    else:
        ax1.text(
            0.5,
            0.5,
            "No trial data",
            ha="center",
            va="center",
            color=HEX_SLATE,
            transform=ax1.transAxes,
        )
    ax1.set_title(
        "1 · VLM Calls per Trial (12 Relocation Pairs)",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
        color=HEX_WHITE,
    )
    ax1.set_ylabel("VLM Verification Calls", fontsize=9)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)

    # --- Panel 2: Real Measured LOCI Query Latency Distribution ---
    ax2 = fig.add_subplot(outer[0, 1])
    _style_dark_ax(ax2)
    lats = _collect_query_latencies(benchmark)
    p50 = (
        metrics["lat_p50_ms"]
        if metrics["lat_p50_ms"] > 0
        else (float(np.percentile(lats, 50)) if lats.size else 0.0)
    )
    p95 = (
        metrics["lat_p95_ms"]
        if metrics["lat_p95_ms"] > 0
        else (float(np.percentile(lats, 95)) if lats.size else 0.0)
    )
    if lats.size > 0:
        cap = float(np.percentile(lats, 99.5)) if lats.size > 20 else float(np.max(lats))
        upper = max(cap * 1.15, p95 * 1.45, 0.15)
        clipped = np.clip(lats, 0.0, upper)
        bins = min(28, max(10, int(math.sqrt(lats.size) * 1.4)))
        ax2.hist(
            clipped,
            bins=bins,
            color=HEX_CYAN,
            alpha=0.58,
            edgecolor=HEX_CYAN,
            linewidth=0.7,
            zorder=3,
        )
        ax2.set_xlim(0.0, upper)
        ymin, ymax = ax2.get_ylim()
        ax2.set_ylim(0, ymax * 1.24)
        ax2.axvline(p50, color=HEX_CYAN, linestyle="--", linewidth=1.6, zorder=4)
        ax2.axvline(p95, color=HEX_GOLD, linestyle="--", linewidth=1.6, zorder=4)
        top_y = ax2.get_ylim()[1]
        offset = upper * 0.02
        ax2.text(
            p50 + offset if p95 - p50 > upper * 0.18 else max(0.0, p50 - offset),
            top_y * 0.90,
            f"p50\n{p50:.3f} ms",
            color=HEX_CYAN,
            fontsize=8.2,
            fontweight="bold",
            family="Menlo",
            ha="left" if p95 - p50 > upper * 0.18 else "right",
            va="top",
        )
        ax2.text(
            min(upper * 0.98, p95 + offset),
            top_y * 0.90,
            f"p95\n{p95:.3f} ms",
            color=HEX_GOLD,
            fontsize=8.2,
            fontweight="bold",
            family="Menlo",
            ha="left" if p95 + upper * 0.16 < upper else "right",
            va="top",
        )
        n_label = metrics["total_queries"] or int(lats.size)
        ax2.set_xlabel(
            f"Query Latency (ms)  ·  n = {n_label} measured queries"
            f"  ·  mean = {metrics['lat_mean_ms']:.3f} ms",
            fontsize=8.8,
        )
    else:
        ax2.text(
            0.5,
            0.5,
            "No latency samples",
            ha="center",
            va="center",
            color=HEX_SLATE,
            transform=ax2.transAxes,
        )
        ax2.set_xlabel("Query Latency (ms)", fontsize=9)
    ax2.set_title(
        "2 · Measured LOCI Query Latency Distribution",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
        color=HEX_WHITE,
    )
    ax2.set_ylabel("Query Count", fontsize=9)

    # --- Panel 3: Modeled Cumulative Latency & Cost Saved (split sub-panels) ---
    sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], wspace=0.34)
    ax3_lat = fig.add_subplot(sub_gs[0, 0])
    ax3_cost = fig.add_subplot(sub_gs[0, 1])
    _style_dark_ax(ax3_lat)
    _style_dark_ax(ax3_cost)

    def _draw_savings_pair(
        ax: Axes,
        vlm_total: float,
        loci_total: float,
        unit_fmt: str,
        subtitle: str,
    ) -> None:
        bars = ax.bar(
            [0, 1],
            [vlm_total, loci_total],
            width=0.58,
            color=[HEX_AMBER, HEX_CYAN],
            alpha=0.92,
            zorder=3,
        )
        top_v = max(vlm_total, loci_total, 1e-6)
        ax.set_ylim(0, top_v * 1.34)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["VLM-Only", "LOCI+VLM"], fontsize=8.3, color=HEX_WHITE)
        for rect, color in zip(bars, (HEX_AMBER, HEX_CYAN), strict=True):
            hv = rect.get_height()
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                hv + top_v * 0.03,
                unit_fmt.format(hv),
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=color,
                family="Menlo",
            )
        pct = ((vlm_total - loci_total) / vlm_total * 100.0) if vlm_total > 0 else 0.0
        ax.text(
            0.5,
            0.90,
            f"-{pct:.1f}% saved",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=HEX_EMERALD,
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#07251C",
                "edgecolor": HEX_EMERALD,
                "linewidth": 0.9,
            },
        )
        ax.set_title(subtitle, fontsize=9.8, fontweight="bold", loc="left", pad=8, color=HEX_WHITE)

    _draw_savings_pair(
        ax3_lat,
        metrics["total_vlm_lat_s"],
        metrics["total_loci_lat_s"],
        "{:.1f}s",
        "3a · Cumulative Latency (s)*",
    )
    ax3_lat.set_ylabel("12-Trial Total (modeled)", fontsize=8.6)
    _draw_savings_pair(
        ax3_cost,
        metrics["total_vlm_cost"],
        metrics["total_loci_cost"],
        "${:.2f}",
        "3b · Cumulative Cost ($)*",
    )

    # --- Panel 4: Act 2 Featured Trace ---
    ax4 = fig.add_subplot(outer[1, 1])
    _style_dark_ax(ax4)
    feat = metrics["feat"]
    trace = [_as_dict(s) for s in _as_list(feat.get("act2_trace"))]
    threshold = metrics["novelty_threshold"]
    route_lbl = f"{_room_title(metrics['feat_source'])} -> {_room_title(metrics['feat_dest'])}"
    if trace:
        steps = np.array(
            [_as_int(s.get("step", i), i) for i, s in enumerate(trace)], dtype=np.float64
        )
        nov = np.array(
            [_as_float(s.get("novelty", s.get("prediction_novelty", 0.0))) for s in trace],
            dtype=np.float64,
        )
        ax4.plot(steps, nov, color=HEX_CYAN, linewidth=2.0, zorder=4, label="LOCI novelty")
        ax4.fill_between(steps, 0, nov, color=HEX_CYAN, alpha=0.14, zorder=2)
        ax4.axhline(
            threshold,
            color=HEX_SLATE,
            linestyle="--",
            linewidth=1.1,
            zorder=3,
            label=f"Threshold ({threshold:.2f})",
        )

        ymax_nov = max(float(np.max(nov)) * 1.42, threshold * 2.4, 0.36)
        ax4.set_ylim(0, ymax_nov)
        ax4.set_xlim(float(steps[0]), max(float(steps[-1]), float(steps[0]) + 1.0))

        spikes = [
            (
                i,
                _as_float(s.get("step", i)),
                _as_float(s.get("novelty", s.get("prediction_novelty", 0.0))),
                str(s.get("room", "")),
            )
            for i, s in enumerate(trace)
            if bool(s.get("is_spike", s.get("is_novelty_spike", s.get("triggered_vlm", False))))
        ]
        for k, (_idx, sx, sy, sroom) in enumerate(spikes, start=1):
            ax4.axvline(sx, color=HEX_GOLD, linestyle=":", linewidth=1.1, alpha=0.85, zorder=3)
            ax4.scatter(
                [sx], [sy], color=HEX_GOLD, s=46, zorder=5, edgecolors=HEX_OBSIDIAN, linewidths=0.8
            )
            x_frac = (sx - steps[0]) / max(steps[-1] - steps[0], 1.0)
            x_off = 10 if x_frac < 0.72 else -10
            ha = "left" if x_off > 0 else "right"
            y_off = 12 if k % 2 == 1 else 22
            ax4.annotate(
                f"VLM #{k}\n{_room_short(sroom)} ({sy:.2f})",
                xy=(sx, sy),
                xytext=(x_off, y_off),
                textcoords="offset points",
                fontsize=7.3,
                fontweight="bold",
                color=HEX_GOLD,
                family="Menlo",
                ha=ha,
                va="bottom",
                bbox={
                    "boxstyle": "round,pad=0.22",
                    "facecolor": "#2A2107",
                    "edgecolor": HEX_GOLD,
                    "linewidth": 0.75,
                },
                arrowprops={"arrowstyle": "-", "color": HEX_GOLD, "linewidth": 0.8},
                zorder=6,
            )

        # Overlaid VLM-Only cumulative calls on twin y-axis
        ax4_r = ax4.twinx()
        ax4_r.spines["top"].set_visible(False)
        ax4_r.spines["left"].set_visible(False)
        ax4_r.spines["bottom"].set_visible(False)
        ax4_r.spines["right"].set_color(HEX_AMBER)
        ax4_r.tick_params(colors=HEX_AMBER, labelsize=8, length=3)
        vlm_curve = _as_list(feat.get("vlm_only_cumulative_calls"))
        if vlm_curve and len(vlm_curve) >= 2:
            vx = np.linspace(steps[0], steps[-1], len(vlm_curve))
            vy = np.array([_as_float(v) for v in vlm_curve], dtype=np.float64)
        else:
            max_calls = max(metrics["feat_vlm_calls"], 1)
            vx = steps
            vy = np.linspace(1.0, float(max_calls), len(steps))
        ax4_r.plot(
            vx,
            vy,
            color=HEX_AMBER,
            linestyle="--",
            linewidth=1.6,
            alpha=0.9,
            label="VLM-Only cum. calls",
        )
        ax4_r.set_ylim(0, max(float(np.max(vy)) * 1.25, 5.0))
        ax4_r.set_ylabel("VLM-Only Cum. Calls", fontsize=8.6, color=HEX_AMBER)

        handles = [
            Line2D([0], [0], color=HEX_CYAN, lw=2.0, label="LOCI novelty"),
            Line2D([0], [0], color=HEX_SLATE, lw=1.1, ls="--", label=f"Threshold {threshold:.2f}"),
            Line2D([0], [0], color=HEX_AMBER, lw=1.6, ls="--", label="VLM-Only calls"),
        ]
        ax4.legend(handles=handles, frameon=False, fontsize=7.6, loc="upper left", ncol=2)
    else:
        ax4.text(
            0.5,
            0.5,
            "No Act 2 trace data",
            ha="center",
            va="center",
            color=HEX_SLATE,
            transform=ax4.transAxes,
        )
    ax4.set_title(
        f"4 · Act 2 Featured Trace ({route_lbl})",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=10,
        color=HEX_WHITE,
    )
    ax4.set_xlabel("Act 2 Waypoint Step", fontsize=9)
    ax4.set_ylabel("Cosine Novelty Score", fontsize=9, color=HEX_CYAN)

    # Honesty footnote across bottom
    fig.text(
        0.06,
        0.032,
        f"*Modeled frontier VLM constants: {metrics['vlm_lat_unit']:.1f}s/call & "
        f"${metrics['vlm_cost_unit']:.3f}/call.  "
        f"Embeddings: deterministic {metrics['vector_dim']}-d scene descriptors.  "
        "LOCI 4D indexing, cosine novelty, and query latency measured live (zero mocks).",
        fontsize=8.6,
        color=HEX_SLATE,
        va="center",
    )

    fig.savefig(out, dpi=150, facecolor=HEX_OBSIDIAN)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Video rendering pipeline (raw rgb24 -> ffmpeg stdin)
# ---------------------------------------------------------------------------


def _ffmpeg_binary() -> str:
    candidate = Path(DEFAULT_FFMPEG)
    return str(candidate) if candidate.exists() else "ffmpeg"


def compose_video(
    *,
    trajectory: dict[str, Any],
    benchmark: dict[str, Any],
    left_dir: Path,
    right_dir: Path,
    output_video: Path,
) -> Path:
    """Stream composited 1280x720 RGB frames straight into FFmpeg H.264."""
    total_frames = _as_int(trajectory.get("total_frames"), DEFAULT_TOTAL_FRAMES)
    fps = _as_int(trajectory.get("fps"), DEFAULT_FPS)
    act2_end = _as_int(trajectory.get("act2_end"), DEFAULT_ACT2_END)

    output_video.parent.mkdir(parents=True, exist_ok=True)
    hold_left_path = left_dir / f"{act2_end:04d}.png"
    hold_right_path = right_dir / f"{act2_end:04d}.png"
    if not hold_left_path.exists() or not hold_right_path.exists():
        msg = f"Missing expected final render frame pair: {hold_left_path}, {hold_right_path}"
        raise FileNotFoundError(msg)

    cmd = [
        _ffmpeg_binary(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{FRAME_W}x{FRAME_H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_video),
    ]

    fonts = load_fonts()
    with Image.open(hold_left_path) as hl, Image.open(hold_right_path) as hr:
        hold_pair = (hl.convert("RGB"), hr.convert("RGB"))

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx in range(total_frames):
            if idx <= act2_end:
                lpath = left_dir / f"{idx:04d}.png"
                rpath = right_dir / f"{idx:04d}.png"
                if not lpath.exists() or not rpath.exists():
                    msg = f"Missing frame pair at idx={idx}: {lpath}, {rpath}"
                    raise FileNotFoundError(msg)
                with Image.open(lpath) as li, Image.open(rpath) as ri:
                    frame = composite_frame(
                        li,
                        ri,
                        idx,
                        trajectory,
                        benchmark,
                        fonts=fonts,
                    )
            else:
                frame = composite_frame(
                    hold_pair[0],
                    hold_pair[1],
                    idx,
                    trajectory,
                    benchmark,
                    fonts=fonts,
                    hold_source=hold_pair,
                )
            proc.stdin.write(frame.tobytes())
            if (idx + 1) % 150 == 0 or idx + 1 == total_frames:
                elapsed = time.perf_counter() - t0
                print(f"[compose] frame {idx + 1:3d}/{total_frames} ({elapsed:.1f}s)")
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait()
        if rc != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            msg = f"ffmpeg exited with code {rc}: {err_msg}"
            raise RuntimeError(msg)
    except Exception:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        raise

    return output_video


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose Unitree G1 LOCI vs VLM-Only video and 2x2 benchmark chart.",
    )
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--left-dir", type=Path, default=DEFAULT_LEFT_DIR)
    parser.add_argument("--right-dir", type=Path, default=DEFAULT_RIGHT_DIR)
    parser.add_argument("--output-video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-chart", type=Path, default=DEFAULT_CHART)
    parser.add_argument(
        "--chart-only",
        action="store_true",
        help="Generate only the 2x2 editorial benchmark chart (no video encoding).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    benchmark: dict[str, Any] = json.loads(args.benchmark.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    chart_path = generate_benchmark_chart(benchmark, args.output_chart)
    chart_s = time.perf_counter() - t0
    chart_kb = chart_path.stat().st_size / 1024
    print(f"[compose] chart written: {chart_path} ({chart_kb:.1f} KiB, {chart_s:.2f}s)")

    if args.chart_only:
        return 0

    trajectory: dict[str, Any] = json.loads(args.trajectory.read_text(encoding="utf-8"))
    t1 = time.perf_counter()
    video_path = compose_video(
        trajectory=trajectory,
        benchmark=benchmark,
        left_dir=args.left_dir,
        right_dir=args.right_dir,
        output_video=args.output_video,
    )
    video_s = time.perf_counter() - t1
    print(
        f"[compose] video written: {video_path} "
        f"({video_path.stat().st_size / (1024 * 1024):.2f} MiB, {video_s:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
