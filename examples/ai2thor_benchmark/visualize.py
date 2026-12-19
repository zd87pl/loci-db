"""Publication-grade dark editorial visualizations for the AI2-THOR × LOCI benchmark."""

from __future__ import annotations

import functools
import io
import math
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from examples.ai2thor_benchmark.contracts import (
    DEFAULT_SCENE,
    CapturedFrame,
    PatrolBenchmarkResult,
    PatrolStepResult,
    RecallBenchmarkResult,
    RecallTrialResult,
    SceneCapture,
    TopDownTransform,
)

CANVAS_W = 1280
CANVAS_H = 720

# Dark editorial palette
BG_OBSIDIAN = "#0B0F17"
BG_HEADER = "#0D131F"
CARD_BG = "#121826"
CARD_ELEVATED = "#172033"
BORDER = "#243047"
BORDER_SUBTLE = "#1C273B"
GRID_COLOR = "#1E293B"

TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

CYAN = "#22D3EE"
EMERALD = "#34D399"
AMBER = "#F59E0B"
CORAL = "#F43F5E"


def _hex_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def _hex_rgba(color: str, alpha: int) -> tuple[int, int, int, int]:
    r, g, b = _hex_rgb(color)
    return (r, g, b, max(0, min(255, int(alpha))))


def _blend_rgb(c1: str, c2: str, t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _hex_rgb(c1)
    r2, g2, b2 = _hex_rgb(c2)
    return (
        int(round(r1 + (r2 - r1) * t)),
        int(round(g1 + (g2 - g1) * t)),
        int(round(b1 + (b2 - b1) * t)),
    )


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out_quad(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 2.0 * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 2) / 2.0


@functools.lru_cache(maxsize=64)
def _load_font(
    size: int,
    weight: str = "regular",
    mono: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load crisp macOS/system sans or mono font with safe PIL fallback."""
    if mono:
        candidates: list[tuple[str, int]] = (
            [
                ("/System/Library/Fonts/Menlo.ttc", 1),
                ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
            ]
            if weight in {"bold", "semibold", "heavy"}
            else [
                ("/System/Library/Fonts/Menlo.ttc", 0),
                ("/System/Library/Fonts/Supplemental/Courier New.ttf", 0),
                ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
                ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
            ]
        )
    elif weight == "heavy":
        candidates = [
            ("/System/Library/Fonts/Avenir Next.ttc", 8),
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ]
    elif weight == "bold":
        candidates = [
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ]
    elif weight == "semibold":
        candidates = [
            ("/System/Library/Fonts/Avenir Next.ttc", 2),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
            ("/System/Library/Fonts/Avenir Next.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
        ]
    elif weight == "medium":
        candidates = [
            ("/System/Library/Fonts/Avenir Next.ttc", 5),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 10),
            ("/System/Library/Fonts/Avenir Next.ttc", 7),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ]
    else:
        candidates = [
            ("/System/Library/Fonts/Avenir Next.ttc", 7),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Arial.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
        ]

    for path, index in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=index)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_size(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_text_vcenter(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: str | tuple[int, ...],
    anchor_x: str = "l",
) -> int:
    """Draw text vertically centered on xy[1]; return rendered width."""
    bbox = draw.textbbox((0, 0), text, font=font)
    w = int(bbox[2] - bbox[0])
    h = int(bbox[3] - bbox[1])
    x = xy[0]
    if anchor_x == "c":
        x = xy[0] - w / 2.0
    elif anchor_x == "r":
        x = xy[0] - w
    y = xy[1] - h / 2.0 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)
    return w


def _truncate_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    w, _ = _text_size(draw, text, font)
    if w <= max_width:
        return text
    ellipsis = "..."
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ellipsis
        cw, _ = _text_size(draw, cand, font)
        if cw <= max_width:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _ensure_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def _rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    scale = 2
    hi = Image.new("L", (size[0] * scale, size[1] * scale), 0)
    d = ImageDraw.Draw(hi)
    d.rounded_rectangle(
        (0, 0, size[0] * scale - 1, size[1] * scale - 1),
        radius=radius * scale,
        fill=255,
    )
    return hi.resize(size, Image.Resampling.LANCZOS)


def _fit_image_with_ambient_backdrop(
    rgb: np.ndarray,
    target_size: tuple[int, int],
    darken: float = 0.34,
    blur_radius: float = 16.0,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Preserve 100% of frame inside target_size with blurred ambient side fill."""
    tw, th = target_size
    src = Image.fromarray(_ensure_rgb_uint8(rgb), mode="RGB")
    sw, sh = src.size
    if sw == 0 or sh == 0:
        blank = Image.new("RGB", target_size, _hex_rgb(BG_OBSIDIAN))
        return blank, (0, 0, tw, th)

    src_ratio = sw / sh
    dst_ratio = tw / th
    if abs(src_ratio - dst_ratio) < 0.04:
        resized = src.resize((tw, th), Image.Resampling.LANCZOS)
        return resized, (0, 0, tw, th)

    cover_scale = max(tw / sw, th / sh)
    cw, ch = max(1, int(round(sw * cover_scale))), max(1, int(round(sh * cover_scale)))
    bg = src.resize((cw, ch), Image.Resampling.BILINEAR)
    bx = (cw - tw) // 2
    by = (ch - th) // 2
    bg = bg.crop((bx, by, bx + tw, by + th)).filter(ImageFilter.GaussianBlur(blur_radius))
    bg_arr = (np.asarray(bg, dtype=np.float32) * darken).clip(0, 255).astype(np.uint8)
    canvas = Image.fromarray(bg_arr, mode="RGB")

    contain_scale = min(tw / sw, th / sh)
    fw, fh = max(1, int(round(sw * contain_scale))), max(1, int(round(sh * contain_scale)))
    fg = src.resize((fw, fh), Image.Resampling.LANCZOS)
    ox = (tw - fw) // 2
    oy = (th - fh) // 2
    canvas.paste(fg, (ox, oy))
    return canvas, (ox, oy, ox + fw, oy + fh)


def _cover_resize(rgb: np.ndarray, target_size: tuple[int, int]) -> Image.Image:
    tw, th = target_size
    src = Image.fromarray(_ensure_rgb_uint8(rgb), mode="RGB")
    sw, sh = src.size
    if sw == 0 or sh == 0:
        return Image.new("RGB", target_size, _hex_rgb(BG_OBSIDIAN))
    scale = max(tw / sw, th / sh)
    cw, ch = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    img = src.resize((cw, ch), Image.Resampling.LANCZOS)
    left = (cw - tw) // 2
    top = (ch - th) // 2
    return img.crop((left, top, left + tw, top + th))


def _draw_pill(
    canvas: Image.Image,
    x: int,
    cy: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fg: str,
    bg: str | tuple[int, ...],
    border: str | tuple[int, ...] | None = None,
    dot_color: str | None = None,
    pad_x: int = 12,
    height: int = 28,
    radius: int = 14,
) -> int:
    """Draw a rounded pill badge with true RGBA alpha compositing; return width."""
    tmp_draw = ImageDraw.Draw(canvas)
    tw, _ = _text_size(tmp_draw, text, font)
    dot_space = 13 if dot_color else 0
    pw = pad_x * 2 + dot_space + tw
    y0 = cy - height // 2

    # Composite pill onto its own tiny RGBA patch so translucent colors blend cleanly
    patch = Image.new("RGBA", (pw + 2, height + 2), (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch)
    pd.rounded_rectangle(
        (0, 0, pw, height),
        radius=radius,
        fill=bg,
        outline=border,
        width=1,
    )
    tx = pad_x
    pcy = height / 2.0
    if dot_color:
        r = 4
        pd.ellipse((tx, pcy - r, tx + r * 2, pcy + r), fill=dot_color)
        tx += dot_space
    _draw_text_vcenter(pd, (tx, pcy), text, font, fg)
    canvas.alpha_composite(patch, (int(x), int(y0)))
    return pw


def _draw_glow_rect(
    base: Image.Image,
    box: tuple[int, int, int, int],
    radius: int,
    color: str,
    alpha: int = 110,
    width: int = 3,
    blur: int = 8,
) -> None:
    glow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rounded_rectangle(box, radius=radius, outline=_hex_rgba(color, alpha), width=width)
    glow = glow.filter(ImageFilter.GaussianBlur(blur))
    base.alpha_composite(glow)


def _draw_robot_chevron(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    yaw_deg: float,
    size: float = 10.0,
    fill: str = TEXT_PRIMARY,
    outline: str = CYAN,
) -> None:
    """Draw a crisp directional pose arrow. AI2-THOR yaw 0=+Z (up on topdown image)."""
    rad = math.radians(yaw_deg)
    fx, fy = math.sin(rad), -math.cos(rad)
    rx, ry = -fy, fx
    tip = (cx + fx * size * 1.3, cy + fy * size * 1.3)
    left = (cx - fx * size * 0.75 + rx * size * 0.8, cy - fy * size * 0.75 + ry * size * 0.8)
    tail = (cx - fx * size * 0.35, cy - fy * size * 0.35)
    right = (cx - fx * size * 0.75 - rx * size * 0.8, cy - fy * size * 0.75 - ry * size * 0.8)
    draw.polygon([tip, left, tail, right], fill=fill, outline=outline)


def _world_to_canvas(
    x: float,
    z: float,
    transform: TopDownTransform,
    map_rect: tuple[int, int, int, int],
    src_w: int,
    src_h: int,
) -> tuple[float, float]:
    px, py = transform.world_to_pixel(x, z)
    x0, y0, x1, y1 = map_rect
    denom_x = float(transform.image_size or src_w or 1)
    denom_y = float(transform.image_size or src_h or 1)
    sx = (x1 - x0) / denom_x
    sy = (y1 - y0) / denom_y
    return (x0 + px * sx, y0 + py * sy)


def _paste_topdown_panel(
    canvas: Image.Image,
    topdown_rgb: np.ndarray,
    box: tuple[int, int, int, int],
    border_radius: int = 8,
) -> tuple[tuple[int, int, int, int], int, int]:
    """Fit square topdown map inside box without distortion; return (map_rect, src_w, src_h)."""
    arr = _ensure_rgb_uint8(topdown_rgb)
    sh, sw = arr.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    side = min(bw, bh)
    if sw != sh and sw > 0 and sh > 0:
        scale = min(bw / sw, bh / sh)
        mw, mh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    else:
        mw, mh = side, side
    ox = x0 + (bw - mw) // 2
    oy = y0 + (bh - mh) // 2
    img = Image.fromarray(arr, mode="RGB").resize((mw, mh), Image.Resampling.LANCZOS)
    mask = _rounded_mask((mw, mh), border_radius)
    canvas.paste(img, (ox, oy), mask)
    return (ox, oy, ox + mw, oy + mh), sw, sh


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    points: Sequence[tuple[float, float]],
    color: str | tuple[int, ...],
    width: int = 3,
    dash_px: float = 10.0,
    gap_px: float = 7.0,
) -> None:
    if len(points) < 2:
        return
    pattern = dash_px + gap_px
    dist_acc = 0.0
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        pos = 0.0
        while pos < seg_len:
            phase = (dist_acc + pos) % pattern
            if phase < dash_px:
                run = min(dash_px - phase, seg_len - pos)
                sx0 = x0 + dx * (pos / seg_len)
                sy0 = y0 + dy * (pos / seg_len)
                sx1 = x0 + dx * ((pos + run) / seg_len)
                sy1 = y0 + dy * ((pos + run) / seg_len)
                draw.line([(sx0, sy0), (sx1, sy1)], fill=color, width=width)
                pos += run
            else:
                pos += min(pattern - phase, seg_len - pos)
        dist_acc += seg_len


def _extract_summary_metric(
    summary: Mapping[str, Any] | None,
    keys: Sequence[str],
    default: Any = None,
) -> Any:
    if not summary:
        return default
    for key in keys:
        if "." in key:
            cur: Any = summary
            ok = True
            for part in key.split("."):
                if isinstance(cur, Mapping) and part in cur:
                    cur = cur[part]
                else:
                    ok = False
                    break
            if ok and cur is not None:
                return cur
        elif key in summary and summary[key] is not None:
            return summary[key]
    return default


def _fmt_score(val: float) -> str:
    """Format novelty/threshold scores accurately across small and large scales."""
    av = abs(val)
    if av == 0.0:
        return "0.000"
    if av < 0.01:
        return f"{val:.4f}"
    if av < 1.0:
        return f"{val:.3f}"
    return f"{val:.2f}"


def _nice_axis_max(raw_max: float) -> float:
    ceilings = (
        0.01,
        0.015,
        0.02,
        0.03,
        0.04,
        0.05,
        0.06,
        0.08,
        0.10,
        0.12,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
        0.60,
        0.80,
        1.0,
    )
    for c in ceilings:
        if raw_max <= c:
            return c
    return min(2.0, math.ceil(raw_max * 10.0) / 10.0)


def _compute_live_kpis(
    all_steps: Sequence[PatrolStepResult],
    current_step: PatrolStepResult,
    summary: Mapping[str, Any] | None,
) -> dict[str, Any]:
    cur_key = _build_step_key(current_step.pass_index, current_step.step_index)
    cur_idx = len(all_steps) - 1
    for i, s in enumerate(all_steps):
        if _build_step_key(s.pass_index, s.step_index) == cur_key:
            cur_idx = i
            break
    seen = all_steps[: cur_idx + 1] if all_steps else [current_step]
    patrol_steps = [s for s in seen if s.pass_index >= 2]
    if patrol_steps:
        baseline = len(patrol_steps)
        loci_calls = sum(1 for s in patrol_steps if s.vlm_called)
        saved_pct = 100.0 * (baseline - loci_calls) / baseline
        tp = sum(1 for s in patrol_steps if s.predicted_change and s.ground_truth_change)
        fp = sum(1 for s in patrol_steps if s.predicted_change and not s.ground_truth_change)
        fn = sum(1 for s in patrol_steps if not s.predicted_change and s.ground_truth_change)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else (None if tp + fn == 0 else 0.0)
        )
        mean_lat = sum(s.retrieval_latency_ms for s in patrol_steps) / len(patrol_steps)
    else:
        saved_pct = None
        f1 = None
        mean_lat = None

    recall_saved = _extract_summary_metric(
        summary,
        ("recall_steps_saved_pct", "recall.steps_saved_pct", "steps_saved_pct"),
        None,
    )
    return {
        "vlm_saved_pct": saved_pct,
        "change_f1": f1,
        "recall_saved_pct": recall_saved,
        "latency_ms": mean_lat,
    }


def _pass_badge_meta(pass_index: int) -> tuple[str, str]:
    if pass_index == 1:
        return "PASS 1 • MAPPING", EMERALD
    return f"PASS {pass_index} • MUTATION PATROL", CYAN


def _fit_alert_banner(
    draw: ImageDraw.ImageDraw,
    step: PatrolStepResult,
    max_pill_width: int,
) -> tuple[str, ImageFont.FreeTypeFont | ImageFont.ImageFont]:
    """Return (text, font) fitting complete event labels with zero mid-word truncation."""
    dot_space = 13
    pad_x = 13
    avail_text_w = max(80, max_pill_width - pad_x * 2 - dot_space)

    labels = [lbl.strip().upper() for lbl in step.event_labels if lbl.strip()]
    if not labels:
        fallback = _step_label_text(step)
        for sz in (13, 12, 11):
            f = _load_font(sz, weight="bold", mono=True)
            if _text_size(draw, fallback, f)[0] <= avail_text_w:
                return fallback, f
        return "CHANGE DETECTED", _load_font(11, weight="bold", mono=True)

    prefix = "CHANGE DETECTED: "
    full_text = prefix + " • ".join(labels)
    for sz in (13, 12, 11):
        f = _load_font(sz, weight="bold", mono=True)
        if _text_size(draw, full_text, f)[0] <= avail_text_w:
            return full_text, f

    # Collapse excess trailing labels into a complete "+N MORE" suffix (never slice mid-word).
    for sz in (12, 11):
        f = _load_font(sz, weight="bold", mono=True)
        for keep in range(len(labels) - 1, 0, -1):
            rem = len(labels) - keep
            cand = f"{prefix}{' • '.join(labels[:keep])} • +{rem} MORE"
            if _text_size(draw, cand, f)[0] <= avail_text_w:
                return cand, f
        # Also try without "CHANGE DETECTED:" verbosity if individual names are long
        short_prefix = "CHANGES: "
        for keep in range(len(labels) - 1, 0, -1):
            rem = len(labels) - keep
            cand = f"{short_prefix}{' • '.join(labels[:keep])} • +{rem} MORE"
            if _text_size(draw, cand, f)[0] <= avail_text_w:
                return cand, f

    return f"{len(labels)} CHANGES DETECTED", _load_font(12, weight="bold", mono=True)


def _resolve_reference_frame(
    step: PatrolStepResult,
    frame_map: Mapping[tuple[int, int], CapturedFrame],
    baseline_map: Mapping[int, CapturedFrame],
) -> CapturedFrame | None:
    """Return the exact frame LOCI matched against (fallback: Pass 1 baseline for waypoint)."""
    if step.matched_pass_index is not None and step.matched_step_index is not None:
        matched = frame_map.get((step.matched_pass_index, step.matched_step_index))
        if matched is not None:
            return matched
    return baseline_map.get(step.waypoint.index)


def _step_label_text(step: PatrolStepResult) -> str:
    if step.event_labels:
        return "CHANGE DETECTED: " + " • ".join(step.event_labels).upper()
    if step.predicted_change and step.ground_truth_change:
        return "CHANGE DETECTED"
    if step.predicted_change:
        return "NOVELTY ALERT • VLM TRIGGERED"
    return "FAMILIAR • VLM SKIPPED"


def _build_step_key(pass_index: int, step_index: int) -> tuple[int, int]:
    return (pass_index, step_index)


def _draw_novelty_trace(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    all_steps: Sequence[PatrolStepResult],
    current_step: PatrolStepResult,
    panel_box: tuple[int, int, int, int],
    num_passes: int = 3,
    pulse_phase: float = 0.0,
) -> None:
    """Render the bottom scrolling LOCI novelty trace panel."""
    x0, y0, x1, y1 = panel_box
    draw.rounded_rectangle(panel_box, radius=12, fill=CARD_BG, outline=BORDER, width=1)

    font_title = _load_font(12, weight="bold")
    font_mono = _load_font(10, mono=True)
    font_mono_b = _load_font(10, weight="bold", mono=True)

    header_cy = y0 + 19
    tw = _draw_text_vcenter(draw, (x0 + 18, header_cy), "LOCI NOVELTY TRACE", font_title, CYAN)

    lx = x0 + 18 + tw + 24
    legend_items = [
        ("Mapped (P1)", EMERALD),
        ("Familiar", CYAN),
        ("Change", CORAL),
        ("Threshold", AMBER),
    ]
    for label, col in legend_items:
        draw.ellipse((lx, header_cy - 3, lx + 6, header_cy + 3), fill=col)
        lw = _draw_text_vcenter(draw, (lx + 11, header_cy), label, font_mono, TEXT_SECONDARY)
        lx += lw + 26

    cur_key = _build_step_key(current_step.pass_index, current_step.step_index)
    cur_idx = len(all_steps) - 1
    for i, s in enumerate(all_steps):
        if _build_step_key(s.pass_index, s.step_index) == cur_key:
            cur_idx = i
            break

    total_n = max(1, len(all_steps))
    _draw_text_vcenter(
        draw,
        (x1 - 18, header_cy),
        f"STEP {cur_idx + 1:02d} / {total_n:02d}",
        font_mono_b,
        TEXT_SECONDARY,
        anchor_x="r",
    )

    px0, py0, px1, py1 = x0 + 60, y0 + 38, x1 - 22, y1 - 30
    pw, ph = px1 - px0, py1 - py0

    threshold = float(current_step.threshold)
    max_nov = max((float(s.novelty) for s in all_steps), default=0.0)
    raw_max = max(0.015, threshold * 2.4, max_nov * 1.2)
    y_max = max(_nice_axis_max(raw_max), max_nov * 1.08, threshold * 1.15)
    tick_fmt = "{:.3f}" if y_max < 0.15 else "{:.2f}"

    def val_to_y(val: float) -> float:
        clamped = max(0.0, min(y_max, val))
        return py1 - (clamped / y_max) * ph

    def idx_to_x(idx: int) -> float:
        if total_n <= 1:
            return (px0 + px1) / 2.0
        return px0 + (idx / (total_n - 1)) * pw

    for frac in (0.0, 0.5, 1.0):
        gv = y_max * frac
        gy = val_to_y(gv)
        draw.line([(px0, gy), (px1, gy)], fill=GRID_COLOR, width=1)
        _draw_text_vcenter(
            draw,
            (px0 - 8, gy),
            tick_fmt.format(gv),
            font_mono,
            TEXT_MUTED,
            anchor_x="r",
        )

    pass_spans: dict[int, list[int]] = {}
    for i, s in enumerate(all_steps):
        pass_spans.setdefault(s.pass_index, []).append(i)
    for p_idx in sorted(pass_spans):
        indices = pass_spans[p_idx]
        start_x = idx_to_x(indices[0])
        end_x = idx_to_x(indices[-1])
        if indices[0] > 0:
            div_x = (idx_to_x(indices[0] - 1) + start_x) / 2.0
            _draw_dashed_polyline(
                draw,
                [(div_x, py0 - 2), (div_x, py1)],
                color=BORDER,
                width=1,
                dash_px=4,
                gap_px=4,
            )
        p_label = f"PASS {p_idx} • {'MAP' if p_idx == 1 else 'PATROL'}"
        if end_x - start_x > 80 or len(pass_spans) == 1:
            _draw_text_vcenter(
                draw,
                ((start_x + end_x) / 2.0, py1 + 13),
                p_label,
                font_mono,
                TEXT_MUTED,
                anchor_x="c",
            )

    if all_steps:
        visible = list(enumerate(all_steps[: cur_idx + 1]))
        pts = [(idx_to_x(i), val_to_y(float(s.novelty))) for i, s in visible]
        if len(pts) >= 2:
            overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            p1_pts = [
                (idx_to_x(i), val_to_y(float(s.novelty))) for i, s in visible if s.pass_index == 1
            ]
            if len(p1_pts) >= 2:
                poly = [(p1_pts[0][0], py1), *p1_pts, (p1_pts[-1][0], py1)]
                od.polygon(poly, fill=_hex_rgba(EMERALD, 36))
            pat_pts = [
                (idx_to_x(i), val_to_y(float(s.novelty))) for i, s in visible if s.pass_index >= 2
            ]
            if len(pat_pts) >= 2:
                poly = [(pat_pts[0][0], py1), *pat_pts, (pat_pts[-1][0], py1)]
                od.polygon(poly, fill=_hex_rgba(CYAN, 40))
            canvas.alpha_composite(overlay)
            draw = ImageDraw.Draw(canvas)

        if cur_idx < total_n - 1:
            fut_pts = [
                (idx_to_x(i), val_to_y(float(s.novelty)))
                for i, s in enumerate(all_steps[cur_idx:], start=cur_idx)
            ]
            draw.line(fut_pts, fill=_hex_rgba(BORDER, 150), width=1)

        for i in range(len(visible) - 1):
            idx0, s0 = visible[i]
            idx1, s1 = visible[i + 1]
            p0 = (idx_to_x(idx0), val_to_y(float(s0.novelty)))
            p1 = (idx_to_x(idx1), val_to_y(float(s1.novelty)))
            if s1.pass_index == 1:
                col = EMERALD
            elif s1.predicted_change:
                col = CORAL if s1.ground_truth_change else AMBER
            else:
                col = CYAN
            draw.line([p0, p1], fill=col, width=2)

    ty = val_to_y(threshold)
    _draw_dashed_polyline(draw, [(px0, ty), (px1, ty)], color=AMBER, width=2, dash_px=8, gap_px=6)
    tau_txt = f"τ = {_fmt_score(threshold)}"
    tw_tau, _ = _text_size(draw, tau_txt, font_mono_b)
    badge_x = px1 - tw_tau - 14
    badge_y = max(py0 + 2, ty - 19)
    draw.rounded_rectangle(
        (badge_x, badge_y, badge_x + tw_tau + 10, badge_y + 16),
        radius=4,
        fill=_hex_rgba(BG_OBSIDIAN, 230),
        outline=AMBER,
        width=1,
    )
    _draw_text_vcenter(draw, (badge_x + 5, badge_y + 8), tau_txt, font_mono_b, AMBER)

    if all_steps:
        for i, s in enumerate(all_steps[: cur_idx + 1]):
            dx = idx_to_x(i)
            dy = val_to_y(float(s.novelty))
            if s.pass_index == 1:
                draw.ellipse((dx - 2.5, dy - 2.5, dx + 2.5, dy + 2.5), fill=EMERALD)
            elif s.predicted_change:
                dc = CORAL if s.ground_truth_change else AMBER
                draw.ellipse(
                    (dx - 5, dy - 5, dx + 5, dy + 5),
                    fill=dc,
                    outline=TEXT_PRIMARY,
                    width=1,
                )
            elif s.ground_truth_change:
                draw.ellipse(
                    (dx - 4.5, dy - 4.5, dx + 4.5, dy + 4.5),
                    fill=BG_OBSIDIAN,
                    outline=AMBER,
                    width=2,
                )
            else:
                draw.ellipse((dx - 3, dy - 3, dx + 3, dy + 3), fill=CYAN)

        cx = idx_to_x(cur_idx)
        cy = val_to_y(float(current_step.novelty))
        if current_step.pass_index == 1:
            act_col = EMERALD
        elif current_step.predicted_change:
            act_col = CORAL if current_step.ground_truth_change else AMBER
        else:
            act_col = CYAN
        pulse = 0.5 + 0.5 * math.sin(pulse_phase * 2.0 * math.pi)
        ring_r = 8.0 + 4.0 * pulse
        glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse(
            (cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r),
            outline=_hex_rgba(act_col, int(190 - 70 * pulse)),
            width=2,
        )
        canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(1.5)))
        draw = ImageDraw.Draw(canvas)
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=TEXT_PRIMARY, outline=act_col, width=2)
    else:
        _draw_text_vcenter(
            draw,
            ((px0 + px1) / 2.0, py1 + 13),
            f"PASS 1 → PASS {num_passes}",
            font_mono,
            TEXT_MUTED,
            anchor_x="c",
        )


def _draw_memory_diff_pip(
    canvas: Image.Image,
    baseline_rgb: np.ndarray,
    current_rgb: np.ndarray,
    baseline_pass: int,
    current_pass: int,
    novelty: float,
    anchor_br: tuple[int, int],
    accent_color: str = CORAL,
) -> None:
    """Render compact BEFORE / NOW Memory Diff PiP in bottom-right of hero panel."""
    thumb_w, thumb_h = 122, 92
    pad = 10
    gap = 12
    header_h = 22
    pip_w = pad * 2 + thumb_w * 2 + gap
    pip_h = header_h + thumb_h + pad + 4
    rx, ry = anchor_br
    x0, y0 = rx - pip_w, ry - pip_h
    x1, y1 = rx, ry

    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle((x0 + 2, y0 + 4, x1 + 2, y1 + 4), radius=10, fill=(0, 0, 0, 170))
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(6)))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=10,
        fill=_hex_rgba(BG_OBSIDIAN, 236),
        outline=accent_color,
        width=2,
    )

    f_hdr = _load_font(10, weight="bold", mono=True)
    f_lbl = _load_font(9, weight="bold", mono=True)
    _draw_text_vcenter(draw, (x0 + pad, y0 + 12), "MEMORY DIFF", f_hdr, TEXT_PRIMARY)
    _draw_text_vcenter(
        draw,
        (x1 - pad, y0 + 12),
        f"Δ {_fmt_score(novelty)}",
        f_hdr,
        accent_color,
        anchor_x="r",
    )

    ty = y0 + header_h + 2
    before_img = _cover_resize(baseline_rgb, (thumb_w, thumb_h))
    now_img = _cover_resize(current_rgb, (thumb_w, thumb_h))
    tmask = _rounded_mask((thumb_w, thumb_h), 6)
    canvas.paste(before_img, (x0 + pad, ty), tmask)
    canvas.paste(now_img, (x0 + pad + thumb_w + gap, ty), tmask)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (x0 + pad, ty, x0 + pad + thumb_w, ty + thumb_h),
        radius=6,
        outline=CYAN,
        width=1,
    )
    nx0 = x0 + pad + thumb_w + gap
    draw.rounded_rectangle(
        (nx0, ty, nx0 + thumb_w, ty + thumb_h),
        radius=6,
        outline=accent_color,
        width=1,
    )

    _draw_pill(
        canvas,
        x0 + pad + 5,
        ty + thumb_h - 12,
        f"BEFORE • P{baseline_pass}",
        f_lbl,
        CYAN,
        _hex_rgba(BG_OBSIDIAN, 220),
        border=CYAN,
        pad_x=6,
        height=16,
        radius=5,
    )
    _draw_pill(
        canvas,
        nx0 + 5,
        ty + thumb_h - 12,
        f"NOW • P{current_pass}",
        f_lbl,
        accent_color,
        _hex_rgba(BG_OBSIDIAN, 220),
        border=accent_color,
        pad_x=6,
        height=16,
        radius=5,
    )
    draw = ImageDraw.Draw(canvas)
    ax = x0 + pad + thumb_w + gap // 2
    ay = ty + thumb_h // 2
    draw.ellipse((ax - 7, ay - 7, ax + 7, ay + 7), fill=BG_OBSIDIAN, outline=BORDER, width=1)
    draw.line([(ax - 3, ay), (ax + 3, ay)], fill=TEXT_PRIMARY, width=1)
    draw.line([(ax + 1, ay - 2), (ax + 3, ay), (ax + 1, ay + 2)], fill=TEXT_PRIMARY, width=1)


def render_hud_frame(
    frame: CapturedFrame,
    step: PatrolStepResult,
    all_steps: Sequence[PatrolStepResult],
    baseline_frame: CapturedFrame | None = None,
    trail_xz: Sequence[tuple[float, float]] = (),
    memory_pins: Sequence[tuple[float, float, str]] = (),
    topdown_transform: TopDownTransform | None = None,
    summary: Mapping[str, Any] | None = None,
    scene_name: str = DEFAULT_SCENE,
    pass_progress: tuple[int, int] | None = None,
    pulse_phase: float = 0.0,
    num_passes: int = 3,
) -> np.ndarray:
    """Render a 1280x720 dark editorial live HUD frame (uint8 RGB)."""
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), _hex_rgba(BG_OBSIDIAN, 255))
    draw = ImageDraw.Draw(canvas)

    # Top header strip (y = 0..56)
    draw.rectangle((0, 0, CANVAS_W, 56), fill=BG_HEADER)
    draw.line([(0, 56), (CANVAS_W, 56)], fill=BORDER, width=1)

    f_brand = _load_font(14, weight="bold")
    f_badge = _load_font(12, weight="semibold", mono=True)
    f_kpi_lbl = _load_font(9, weight="bold", mono=True)
    f_kpi_val = _load_font(17, weight="bold", mono=True)

    hx = 24
    bw = _draw_pill(
        canvas,
        hx,
        28,
        "LOCI × AI2-THOR",
        f_brand,
        TEXT_PRIMARY,
        CARD_ELEVATED,
        border=BORDER,
        dot_color=CYAN,
        pad_x=13,
        height=32,
        radius=16,
    )
    hx += bw + 12

    pass_text, pass_col = _pass_badge_meta(step.pass_index)
    pw = _draw_pill(
        canvas,
        hx,
        28,
        pass_text,
        f_badge,
        pass_col,
        _hex_rgba(pass_col, 32),
        border=_hex_rgba(pass_col, 160),
        dot_color=pass_col,
        pad_x=11,
        height=30,
        radius=15,
    )
    hx += pw + 10
    if pass_progress is not None:
        wp_str = f"WP {pass_progress[0]:02d}/{pass_progress[1]:02d}"
        _draw_pill(
            canvas,
            hx,
            28,
            wp_str,
            _load_font(11, weight="medium", mono=True),
            TEXT_SECONDARY,
            CARD_BG,
            border=BORDER_SUBTLE,
            pad_x=9,
            height=26,
            radius=13,
        )
    draw = ImageDraw.Draw(canvas)

    kpis = _compute_live_kpis(all_steps, step, summary)
    kpi_defs = [
        (
            "VLM SAVED",
            f"{kpis['vlm_saved_pct']:.1f}%" if kpis["vlm_saved_pct"] is not None else "—",
            EMERALD,
        ),
        (
            "CHANGE F1",
            f"{kpis['change_f1']:.2f}" if kpis["change_f1"] is not None else "—",
            CYAN,
        ),
        (
            "RECALL SAVED",
            f"{kpis['recall_saved_pct']:.1f}%" if kpis["recall_saved_pct"] is not None else "—",
            EMERALD,
        ),
        (
            "LATENCY",
            f"{kpis['latency_ms']:.1f} ms" if kpis["latency_ms"] is not None else "—",
            TEXT_PRIMARY,
        ),
    ]
    cell_w = 118
    start_kx = CANVAS_W - 24 - cell_w * len(kpi_defs)
    for idx, (label, value, col) in enumerate(kpi_defs):
        cx = start_kx + idx * cell_w
        if idx > 0:
            draw.line([(cx, 12), (cx, 44)], fill=BORDER_SUBTLE, width=1)
        _draw_text_vcenter(draw, (cx + cell_w - 8, 17), label, f_kpi_lbl, TEXT_MUTED, anchor_x="r")
        _draw_text_vcenter(draw, (cx + cell_w - 8, 36), value, f_kpi_val, col, anchor_x="r")

    # Left Hero Panel (782 x 440)
    hero_box = (24, 70, 806, 510)
    hw, hh = hero_box[2] - hero_box[0], hero_box[3] - hero_box[1]
    is_change = bool(step.predicted_change)
    is_tp = is_change and step.ground_truth_change
    is_fp = is_change and not step.ground_truth_change
    is_fn = (not is_change) and step.ground_truth_change

    if step.pass_index == 1:
        hero_accent = EMERALD
    elif is_tp:
        hero_accent = CORAL
    elif is_fp or is_fn:
        hero_accent = AMBER
    else:
        hero_accent = CYAN

    if is_change:
        pulse = 0.5 + 0.5 * math.sin(pulse_phase * 2.0 * math.pi)
        _draw_glow_rect(
            canvas,
            (hero_box[0] - 2, hero_box[1] - 2, hero_box[2] + 2, hero_box[3] + 2),
            radius=15,
            color=hero_accent,
            alpha=int(120 + 80 * pulse),
            width=4,
            blur=10,
        )

    hero_img, _ = _fit_image_with_ambient_backdrop(frame.rgb, (hw, hh))
    hero_mask = _rounded_mask((hw, hh), 12)
    canvas.paste(hero_img, (hero_box[0], hero_box[1]), hero_mask)

    draw = ImageDraw.Draw(canvas)
    border_w = 3 if is_change else 2
    draw.rounded_rectangle(hero_box, radius=12, outline=hero_accent, width=border_w)

    # Top gradient scrim for crisp badge legibility
    scrim = Image.new("RGBA", (hw, 72), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scrim)
    for row in range(72):
        alpha = int(170 * (1.0 - row / 72.0) ** 1.4)
        sd.line([(0, row), (hw, row)], fill=(7, 11, 18, alpha))
    scrim_mask = _rounded_mask((hw, 72), 12)
    top_crop = canvas.crop((hero_box[0], hero_box[1], hero_box[2], hero_box[1] + 72))
    canvas.paste(Image.alpha_composite(top_crop, scrim), (hero_box[0], hero_box[1]), scrim_mask)
    draw = ImageDraw.Draw(canvas)

    f_hero_sm = _load_font(11, weight="semibold", mono=True)
    nov_pill_w = 0
    nov_txt = ""
    if step.pass_index >= 2:
        nov_txt = f"NOVELTY {_fmt_score(step.novelty)}"
        nw, _ = _text_size(draw, nov_txt, f_hero_sm)
        nov_pill_w = nw + 22

    if step.pass_index == 1:
        _draw_pill(
            canvas,
            hero_box[0] + 14,
            hero_box[1] + 26,
            f"MAPPING TO 4D MEMORY • {frame.waypoint.name.upper()}",
            f_hero_sm,
            EMERALD,
            _hex_rgba(BG_OBSIDIAN, 222),
            border=EMERALD,
            dot_color=EMERALD,
            pad_x=11,
            height=28,
            radius=14,
        )
    elif is_change:
        max_alert_w = hw - 28 - (nov_pill_w + 18 if nov_pill_w else 0)
        alert_txt, f_alert = _fit_alert_banner(draw, step, max_alert_w)
        _draw_pill(
            canvas,
            hero_box[0] + 14,
            hero_box[1] + 28,
            alert_txt,
            f_alert,
            TEXT_PRIMARY,
            _hex_rgba(hero_accent, 232),
            border=TEXT_PRIMARY,
            dot_color=TEXT_PRIMARY,
            pad_x=13,
            height=34,
            radius=10,
        )
    elif is_fn:
        _draw_pill(
            canvas,
            hero_box[0] + 14,
            hero_box[1] + 26,
            "MISSED CHANGE • BELOW THRESHOLD",
            f_hero_sm,
            AMBER,
            _hex_rgba(BG_OBSIDIAN, 225),
            border=AMBER,
            dot_color=AMBER,
            pad_x=11,
            height=28,
            radius=14,
        )
    else:
        _draw_pill(
            canvas,
            hero_box[0] + 14,
            hero_box[1] + 26,
            "FAMILIAR • VLM SKIPPED",
            f_hero_sm,
            CYAN,
            _hex_rgba(BG_OBSIDIAN, 220),
            border=CYAN,
            dot_color=CYAN,
            pad_x=11,
            height=28,
            radius=14,
        )

    if nov_pill_w:
        _draw_pill(
            canvas,
            hero_box[2] - 14 - nov_pill_w,
            hero_box[1] + 26,
            nov_txt,
            f_hero_sm,
            hero_accent,
            _hex_rgba(BG_OBSIDIAN, 220),
            border=_hex_rgba(hero_accent, 180),
            pad_x=11,
            height=28,
            radius=14,
        )
    draw = ImageDraw.Draw(canvas)

    if baseline_frame is not None and (is_change or is_fn) and step.pass_index >= 2:
        _draw_memory_diff_pip(
            canvas,
            baseline_frame.rgb,
            frame.rgb,
            baseline_pass=baseline_frame.pass_index,
            current_pass=frame.pass_index,
            novelty=step.novelty,
            anchor_br=(hero_box[2] - 14, hero_box[3] - 14),
            accent_color=hero_accent,
        )
        draw = ImageDraw.Draw(canvas)

    # Right Top Panel: Top-Down FloorPlan1 Map (434 x 318)
    map_card = (822, 70, 1256, 388)
    draw.rounded_rectangle(map_card, radius=12, fill=CARD_BG, outline=BORDER, width=1)
    _draw_text_vcenter(
        draw,
        (map_card[0] + 16, map_card[1] + 17),
        f"TOP-DOWN • {scene_name.upper()}",
        _load_font(11, weight="bold", mono=True),
        TEXT_SECONDARY,
    )

    inner_map = (map_card[0] + 12, map_card[1] + 32, map_card[2] - 12, map_card[3] - 32)
    draw.rounded_rectangle(inner_map, radius=8, fill=BG_OBSIDIAN, outline=BORDER_SUBTLE, width=1)
    map_rect, src_w, src_h = _paste_topdown_panel(
        canvas,
        frame.topdown_rgb,
        inner_map,
        border_radius=7,
    )
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(map_rect, radius=7, outline=BORDER, width=1)

    if topdown_transform is not None:
        if len(trail_xz) >= 2:
            t_pts = [
                _world_to_canvas(x, z, topdown_transform, map_rect, src_w, src_h)
                for x, z in trail_xz
            ]
            trail_col = EMERALD if step.pass_index == 1 else CYAN
            trail_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            td = ImageDraw.Draw(trail_overlay)
            td.line(t_pts, fill=_hex_rgba(trail_col, 165), width=3)
            canvas.alpha_composite(trail_overlay)
            draw = ImageDraw.Draw(canvas)

        pin_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        pd = ImageDraw.Draw(pin_overlay)
        pulse = 0.5 + 0.5 * math.sin(pulse_phase * 2.0 * math.pi)
        for px_w, pz_w, state in memory_pins:
            sx, sy = _world_to_canvas(px_w, pz_w, topdown_transform, map_rect, src_w, src_h)
            if state == "change":
                col = CORAL
                rr = 9.0 + 4.0 * pulse
                pd.ellipse(
                    (sx - rr, sy - rr, sx + rr, sy + rr),
                    outline=_hex_rgba(col, 210),
                    width=2,
                )
                pd.ellipse((sx - 4.5, sy - 4.5, sx + 4.5, sy + 4.5), fill=_hex_rgba(col, 245))
            elif state == "mapped":
                pd.ellipse((sx - 5.5, sy - 5.5, sx + 5.5, sy + 5.5), fill=_hex_rgba(EMERALD, 65))
                pd.ellipse((sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5), fill=_hex_rgba(EMERALD, 235))
            else:
                pd.ellipse((sx - 5.5, sy - 5.5, sx + 5.5, sy + 5.5), fill=_hex_rgba(CYAN, 60))
                pd.ellipse((sx - 3.5, sy - 3.5, sx + 3.5, sy + 3.5), fill=_hex_rgba(CYAN, 235))
        canvas.alpha_composite(pin_overlay)
        draw = ImageDraw.Draw(canvas)

        rx, ry = _world_to_canvas(
            frame.agent_pos[0],
            frame.agent_pos[2],
            topdown_transform,
            map_rect,
            src_w,
            src_h,
        )
        _draw_robot_chevron(
            draw,
            rx,
            ry,
            frame.agent_yaw,
            size=9.5,
            fill=TEXT_PRIMARY,
            outline=hero_accent,
        )

    f_leg = _load_font(10, mono=True)
    leg_y = map_card[3] - 16
    lgx = map_card[0] + 18
    for lbl, col in (
        ("Mapped", EMERALD),
        ("Familiar", CYAN),
        ("Change", CORAL),
        ("Pose", TEXT_PRIMARY),
    ):
        draw.ellipse((lgx, leg_y - 3, lgx + 6, leg_y + 3), fill=col)
        lw = _draw_text_vcenter(draw, (lgx + 11, leg_y), lbl, f_leg, TEXT_SECONDARY)
        lgx += lw + 26

    # Right Bottom Panel: Waypoint / Address / Gate Telemetry (434 x 108)
    info_card = (822, 402, 1256, 510)
    draw.rounded_rectangle(info_card, radius=12, fill=CARD_BG, outline=BORDER, width=1)
    ix0, iy0, ix1, _iy1 = info_card

    if step.pass_index == 1:
        gate_txt, gate_col = "MAPPED", EMERALD
    elif step.vlm_called:
        gate_txt, gate_col = "VLM TRIGGER", CORAL if step.ground_truth_change else AMBER
    else:
        gate_txt, gate_col = "VLM SKIP", CYAN

    f_wp = _load_font(14, weight="bold")
    f_gate = _load_font(10, weight="bold", mono=True)
    f_meta = _load_font(11, mono=True)
    f_meta_b = _load_font(11, weight="bold", mono=True)

    gw, _ = _text_size(draw, gate_txt, f_gate)
    gate_pw = gw + 28
    _draw_pill(
        canvas,
        ix1 - 14 - gate_pw,
        iy0 + 23,
        gate_txt,
        f_gate,
        gate_col,
        _hex_rgba(gate_col, 32),
        border=gate_col,
        dot_color=gate_col,
        pad_x=8,
        height=22,
        radius=11,
    )
    draw = ImageDraw.Draw(canvas)
    wp_title = _truncate_text(draw, frame.waypoint.name, f_wp, (ix1 - ix0) - gate_pw - 38)
    _draw_text_vcenter(draw, (ix0 + 16, iy0 + 23), wp_title, f_wp, TEXT_PRIMARY)

    base_ts = all_steps[0].timestamp_ms if all_steps else frame.timestamp_ms
    rel_s = (frame.timestamp_ms - base_ts) / 1000.0
    addr_txt = (
        f"4D ({frame.waypoint.norm_x:.2f}, {frame.waypoint.norm_y:.2f}, "
        f"{frame.waypoint.norm_z:.2f}, +{rel_s:.0f}s)"
    )
    _draw_text_vcenter(draw, (ix0 + 16, iy0 + 52), addr_txt, f_meta, TEXT_SECONDARY)
    if step.matched_pass_index is not None and step.matched_step_index is not None:
        m_txt = f"MATCH P{step.matched_pass_index}·S{step.matched_step_index:02d}"
        _draw_text_vcenter(draw, (ix1 - 14, iy0 + 52), m_txt, f_meta_b, CYAN, anchor_x="r")
    else:
        _draw_text_vcenter(
            draw,
            (ix1 - 14, iy0 + 52),
            "NEW ANCHOR",
            f_meta_b,
            EMERALD,
            anchor_x="r",
        )

    bar_x0, bar_y0, bar_x1, bar_y1 = ix0 + 16, iy0 + 73, ix0 + 258, iy0 + 82
    draw.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=4, fill=CARD_ELEVATED)
    bar_max = max(0.015, step.threshold * 3.0, step.novelty * 1.15)
    fill_frac = max(0.0, min(1.0, step.novelty / bar_max))
    if fill_frac > 0:
        draw.rounded_rectangle(
            (bar_x0, bar_y0, bar_x0 + max(6, int((bar_x1 - bar_x0) * fill_frac)), bar_y1),
            radius=4,
            fill=hero_accent,
        )
    tx = bar_x0 + int((bar_x1 - bar_x0) * min(1.0, step.threshold / bar_max))
    draw.line([(tx, bar_y0 - 3), (tx, bar_y1 + 3)], fill=AMBER, width=2)
    _draw_text_vcenter(
        draw,
        (bar_x0, iy0 + 94),
        f"NOV {_fmt_score(step.novelty)} / τ {_fmt_score(step.threshold)}",
        _load_font(10, mono=True),
        TEXT_MUTED,
    )
    _draw_text_vcenter(
        draw,
        (ix1 - 14, iy0 + 84),
        f"{step.retrieval_latency_ms:.2f} ms",
        _load_font(14, weight="bold", mono=True),
        TEXT_PRIMARY,
        anchor_x="r",
    )

    # Bottom Novelty Trace Panel (1232 x 168)
    _draw_novelty_trace(
        canvas,
        draw,
        all_steps,
        step,
        panel_box=(24, 526, 1256, 694),
        num_passes=num_passes,
        pulse_phase=pulse_phase,
    )

    f_foot = _load_font(10, mono=True)
    _draw_text_vcenter(
        draw,
        (26, 708),
        f"{scene_name}  •  Real LocalLociClient  •  Zero Mocks",
        f_foot,
        TEXT_MUTED,
    )
    _draw_text_vcenter(
        draw,
        (CANVAS_W - 26, 708),
        "4D Hilbert Spatial Memory + Novelty Gating",
        f_foot,
        TEXT_MUTED,
        anchor_x="r",
    )

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def render_title_frame(
    hero_rgb: np.ndarray,
    topdown_rgb: np.ndarray,
    scene_name: str,
    progress: float = 1.0,
) -> np.ndarray:
    """Render dark cinematic 1280x720 opening title frame (uint8 RGB)."""
    p = _ease_out_cubic(progress)
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), _hex_rgba(BG_OBSIDIAN, 255))

    bg_hero = _cover_resize(hero_rgb, (CANVAS_W, CANVAS_H)).filter(ImageFilter.GaussianBlur(4.0))
    bg_arr = np.asarray(bg_hero, dtype=np.float32) * 0.42
    xs = np.linspace(0.0, 1.0, CANVAS_W, dtype=np.float32)[None, :, None]
    left_mask = 0.28 + 0.72 * (xs**1.35)
    bg_rgb = (bg_arr * left_mask).clip(0, 255).astype(np.uint8)
    canvas.paste(Image.fromarray(bg_rgb, mode="RGB"), (0, 0))

    # Smooth horizontal gradient veil (zero hard seam!) + subtle top/bottom cinema vignette
    xs_grad = np.linspace(0.0, 1.0, CANVAS_W, dtype=np.float32)
    alpha_x = (0.72 * np.clip(1.0 - xs_grad / 0.88, 0.0, 1.0) ** 1.25 + 0.14) * 255.0
    grad_rgba = np.zeros((CANVAS_H, CANVAS_W, 4), dtype=np.uint8)
    grad_rgba[:, :, 0], grad_rgba[:, :, 1], grad_rgba[:, :, 2] = _hex_rgb(BG_OBSIDIAN)
    grad_rgba[:, :, 3] = np.clip(alpha_x, 0, 255).astype(np.uint8)[None, :]
    canvas.alpha_composite(Image.fromarray(grad_rgba, mode="RGBA"))

    card_w, card_h = 382, 412
    lift = int((1.0 - p) * 24)
    cx0, cy0 = 834, 154 + lift
    shadow = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle(
        (cx0 + 4, cy0 + 8, cx0 + card_w + 4, cy0 + card_h + 8),
        radius=18,
        fill=(0, 0, 0, 175),
    )
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(12)))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (cx0, cy0, cx0 + card_w, cy0 + card_h),
        radius=16,
        fill=_hex_rgba(CARD_BG, 228),
        outline=_hex_rgba(CYAN, int(185 * p + 40)),
        width=2,
    )
    _draw_text_vcenter(
        draw,
        (cx0 + 18, cy0 + 20),
        f"SPATIAL MAP • {scene_name.upper()}",
        _load_font(11, weight="bold", mono=True),
        CYAN,
    )
    map_rect, _, _ = _paste_topdown_panel(
        canvas,
        topdown_rgb,
        (cx0 + 16, cy0 + 38, cx0 + card_w - 16, cy0 + card_h - 18),
        border_radius=10,
    )
    rcx = (map_rect[0] + map_rect[2]) // 2
    rcy = (map_rect[1] + map_rect[3]) // 2
    rad_overlay = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rad_overlay)
    for r in (42, 86, 130):
        rr = r * (0.85 + 0.15 * p)
        rd.ellipse((rcx - rr, rcy - rr, rcx + rr, rcy + rr), outline=_hex_rgba(CYAN, 70), width=1)
    rd.ellipse((rcx - 5, rcy - 5, rcx + 5, rcy + 5), fill=_hex_rgba(CYAN, 220))
    canvas.alpha_composite(rad_overlay)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(map_rect, radius=10, outline=BORDER, width=1)

    tx = 76
    title_lift = int((1.0 - p) * 20)
    f_eyebrow = _load_font(12, weight="bold", mono=True)
    _draw_pill(
        canvas,
        tx,
        222 + title_lift,
        "EMBODIED SPATIAL MEMORY BENCHMARK",
        f_eyebrow,
        CYAN,
        _hex_rgba(CYAN, 30),
        border=_hex_rgba(CYAN, 170),
        dot_color=CYAN,
        pad_x=13,
        height=30,
        radius=15,
    )
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(78, weight="heavy")
    y_title = 296 + title_lift
    w1 = _draw_text_vcenter(draw, (tx, y_title), "LOCI ", f_title, TEXT_PRIMARY)
    w2 = _draw_text_vcenter(draw, (tx + w1, y_title), "×", f_title, CYAN)
    _draw_text_vcenter(draw, (tx + w1 + w2, y_title), " AI2-THOR", f_title, TEXT_PRIMARY)

    f_sub = _load_font(28, weight="medium")
    _draw_text_vcenter(
        draw,
        (tx, 372 + title_lift),
        "4D Spatial Memory for Embodied Robots",
        f_sub,
        "#CBD5E1",
    )

    rule_w = int(340 * p)
    for i in range(max(1, rule_w)):
        col = _blend_rgb(CYAN, EMERALD, i / 340.0)
        draw.line([(tx + i, 412 + title_lift), (tx + i, 415 + title_lift)], fill=col, width=1)

    f_tag = _load_font(13, weight="semibold", mono=True)
    px = tx
    for label, col in (
        (scene_name, EMERALD),
        ("Real LocalLociClient", CYAN),
        ("Zero Mocks", TEXT_PRIMARY),
    ):
        pw = _draw_pill(
            canvas,
            px,
            458 + title_lift,
            label,
            f_tag,
            col,
            _hex_rgba(CARD_ELEVATED, 232),
            border=BORDER,
            pad_x=14,
            height=34,
            radius=17,
        )
        px += pw + 12

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def _polyline_lengths(points: Sequence[tuple[float, float]]) -> tuple[list[float], float]:
    cum = [0.0]
    total = 0.0
    for i in range(len(points) - 1):
        d = math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        total += d
        cum.append(total)
    return cum, total


def _slice_polyline_by_dist(
    points: Sequence[tuple[float, float]],
    cum: Sequence[float],
    dist: float,
) -> list[tuple[float, float]]:
    if not points:
        return []
    if dist <= 0.0 or len(points) == 1:
        return [points[0]]
    if dist >= cum[-1]:
        return list(points)
    out: list[tuple[float, float]] = [points[0]]
    for i in range(len(points) - 1):
        if cum[i + 1] <= dist:
            out.append(points[i + 1])
        else:
            seg = cum[i + 1] - cum[i]
            t = (dist - cum[i]) / seg if seg > 1e-9 else 0.0
            nx = points[i][0] + (points[i + 1][0] - points[i][0]) * t
            ny = points[i][1] + (points[i + 1][1] - points[i][1]) * t
            out.append((nx, ny))
            break
    return out


def render_recall_frame(
    topdown_rgb: np.ndarray,
    topdown_transform: TopDownTransform,
    trial: RecallTrialResult,
    progress: float,
) -> np.ndarray:
    """Render animated 1280x720 split comparison: Blind Sweep vs LOCI 4D Recall."""
    p = max(0.0, min(1.0, progress))
    # Both robots travel at the same physical speed so LOCI visibly arrives first.
    move_t = _ease_in_out_quad(min(1.0, p / 0.80))

    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), _hex_rgba(BG_OBSIDIAN, 255))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, CANVAS_W, 64), fill=BG_HEADER)
    draw.line([(0, 64), (CANVAS_W, 64)], fill=BORDER, width=1)
    _draw_pill(
        canvas,
        30,
        32,
        "4D SPATIAL RECALL",
        _load_font(12, weight="bold", mono=True),
        CYAN,
        _hex_rgba(CYAN, 30),
        border=CYAN,
        dot_color=CYAN,
        pad_x=12,
        height=30,
        radius=15,
    )
    draw = ImageDraw.Draw(canvas)
    _draw_text_vcenter(
        draw,
        (232, 32),
        f"TARGET: {trial.label.upper()}",
        _load_font(22, weight="heavy"),
        TEXT_PRIMARY,
    )
    badge_col = EMERALD if trial.loci_hit else AMBER
    badge_txt = (
        f"HIT • {trial.steps_saved_pct:.1f}% STEPS SAVED" if trial.loci_hit else "MISS • FALLBACK"
    )
    bw_r, _ = _text_size(draw, badge_txt, _load_font(13, weight="bold", mono=True))
    _draw_pill(
        canvas,
        CANVAS_W - 30 - (bw_r + 38),
        32,
        badge_txt,
        _load_font(13, weight="bold", mono=True),
        badge_col,
        _hex_rgba(badge_col, 32),
        border=badge_col,
        dot_color=badge_col,
        pad_x=13,
        height=32,
        radius=16,
    )

    blind_cum, blind_total = _polyline_lengths(trial.blind_path_xz)
    loci_cum, loci_total = _polyline_lengths(trial.loci_path_xz)
    max_dist = max(blind_total, loci_total, 1e-6)
    travel_dist = move_t * max_dist

    blind_frac = min(1.0, travel_dist / blind_total) if blind_total > 1e-6 else 1.0
    loci_frac = min(1.0, travel_dist / loci_total) if loci_total > 1e-6 else 1.0
    loci_arrived = loci_frac >= 0.999
    blind_arrived = blind_frac >= 0.999

    cards = [
        {
            "box": (32, 82, 626, 636),
            "title": "BLIND ROOM SWEEP",
            "tag": "NO MEMORY",
            "color": AMBER,
            "path": trial.blind_path_xz,
            "cum": blind_cum,
            "dist": travel_dist,
            "dashed": True,
            "steps": int(round(trial.blind_steps * blind_frac)),
            "dist_m": trial.blind_distance_m * blind_frac,
            "arrived": blind_arrived,
            "arrived_txt": "FOUND" if trial.blind_hit else "END",
            "extra": "SEQ SCAN",
        },
        {
            "box": (654, 82, 1248, 636),
            "title": "LOCI 4D RECALL",
            "tag": "SPATIAL MEMORY",
            "color": CYAN,
            "path": trial.loci_path_xz,
            "cum": loci_cum,
            "dist": travel_dist,
            "dashed": False,
            "steps": int(round(trial.loci_steps * loci_frac)),
            "dist_m": trial.loci_distance_m * loci_frac,
            "arrived": loci_arrived,
            "arrived_txt": "ARRIVED • HIT" if trial.loci_hit else "ARRIVED",
            "extra": f"{trial.loci_latency_ms:.2f} ms",
        },
    ]

    for c in cards:
        x0, y0, x1, y1 = c["box"]
        col = c["color"]
        if c["arrived"] and col == CYAN and trial.loci_hit:
            _draw_glow_rect(
                canvas,
                (x0 - 2, y0 - 2, x1 + 2, y1 + 2),
                radius=16,
                color=EMERALD,
                alpha=115,
                width=4,
                blur=9,
            )
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(
            c["box"],
            radius=14,
            fill=CARD_BG,
            outline=col if c["arrived"] else BORDER,
            width=2,
        )
        _draw_text_vcenter(
            draw,
            (x0 + 20, y0 + 26),
            c["title"],
            _load_font(17, weight="bold"),
            TEXT_PRIMARY,
        )
        tw_t, _ = _text_size(draw, c["tag"], _load_font(10, weight="bold", mono=True))
        _draw_pill(
            canvas,
            x1 - 18 - (tw_t + 22),
            y0 + 26,
            c["tag"],
            _load_font(10, weight="bold", mono=True),
            col,
            _hex_rgba(col, 30),
            border=col,
            pad_x=11,
            height=24,
            radius=12,
        )

        map_box = (x0 + 18, y0 + 50, x1 - 18, y1 - 68)
        map_rect, src_w, src_h = _paste_topdown_panel(
            canvas,
            topdown_rgb,
            map_box,
            border_radius=10,
        )
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle(map_rect, radius=10, outline=BORDER, width=1)

        full_pts = [
            _world_to_canvas(x, z, topdown_transform, map_rect, src_w, src_h) for x, z in c["path"]
        ]
        if len(full_pts) >= 2:
            preview_overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            pd = ImageDraw.Draw(preview_overlay)
            pd.line(full_pts, fill=_hex_rgba(col, 50), width=2)
            canvas.alpha_composite(preview_overlay)
            draw = ImageDraw.Draw(canvas)

        partial_xz = _slice_polyline_by_dist(c["path"], c["cum"], c["dist"])
        part_pts = [
            _world_to_canvas(x, z, topdown_transform, map_rect, src_w, src_h) for x, z in partial_xz
        ]
        if len(part_pts) >= 2:
            if c["dashed"]:
                _draw_dashed_polyline(draw, part_pts, color=col, width=4, dash_px=10, gap_px=6)
            else:
                glow_ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                gd = ImageDraw.Draw(glow_ov)
                gd.line(part_pts, fill=_hex_rgba(col, 130), width=8)
                canvas.alpha_composite(glow_ov.filter(ImageFilter.GaussianBlur(3)))
                draw = ImageDraw.Draw(canvas)
                draw.line(part_pts, fill=col, width=4)

        if full_pts:
            sx, sy = full_pts[0]
            draw.ellipse(
                (sx - 7, sy - 7, sx + 7, sy + 7),
                fill=BG_OBSIDIAN,
                outline=TEXT_PRIMARY,
                width=2,
            )
            _draw_text_vcenter(
                draw,
                (sx, sy),
                "S",
                _load_font(8, weight="bold", mono=True),
                TEXT_PRIMARY,
                anchor_x="c",
            )

            gx, gy = full_pts[-1]
            goal_col = EMERALD if (c["arrived"] and (col != CYAN or trial.loci_hit)) else col
            if c["arrived"]:
                pulse = 0.5 + 0.5 * math.sin(p * 6.0 * math.pi)
                rr = 14 + 5 * pulse
                ring_ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
                rd = ImageDraw.Draw(ring_ov)
                rd.ellipse(
                    (gx - rr, gy - rr, gx + rr, gy + rr),
                    outline=_hex_rgba(goal_col, 210),
                    width=2,
                )
                canvas.alpha_composite(ring_ov)
                draw = ImageDraw.Draw(canvas)
            draw.ellipse(
                (gx - 8, gy - 8, gx + 8, gy + 8),
                fill=goal_col,
                outline=TEXT_PRIMARY,
                width=2,
            )

        if part_pts:
            hx, hy = part_pts[-1]
            draw.ellipse((hx - 7, hy - 7, hx + 7, hy + 7), fill=TEXT_PRIMARY, outline=col, width=3)

        if c["arrived"]:
            at = c["arrived_txt"]
            aw, _ = _text_size(draw, at, _load_font(11, weight="bold", mono=True))
            ac = EMERALD if (col == CYAN and trial.loci_hit) else col
            _draw_pill(
                canvas,
                map_rect[2] - 12 - (aw + 26),
                map_rect[1] + 22,
                at,
                _load_font(11, weight="bold", mono=True),
                ac,
                _hex_rgba(BG_OBSIDIAN, 228),
                border=ac,
                dot_color=ac,
                pad_x=9,
                height=24,
                radius=12,
            )
            draw = ImageDraw.Draw(canvas)

        my = y1 - 34
        f_stat_l = _load_font(9, weight="bold", mono=True)
        f_stat_v = _load_font(19, weight="bold", mono=True)
        _draw_text_vcenter(draw, (x0 + 22, my - 11), "STEPS", f_stat_l, TEXT_MUTED)
        _draw_text_vcenter(draw, (x0 + 22, my + 10), f"{c['steps']:02d}", f_stat_v, col)

        _draw_text_vcenter(draw, (x0 + 165, my - 11), "DISTANCE", f_stat_l, TEXT_MUTED)
        _draw_text_vcenter(
            draw,
            (x0 + 165, my + 10),
            f"{c['dist_m']:.2f} m",
            f_stat_v,
            TEXT_PRIMARY,
        )

        _draw_text_vcenter(draw, (x1 - 22, my - 11), "QUERY", f_stat_l, TEXT_MUTED, anchor_x="r")
        _draw_text_vcenter(
            draw,
            (x1 - 22, my + 10),
            c["extra"],
            f_stat_v,
            TEXT_SECONDARY,
            anchor_x="r",
        )

    summary_bar = (32, 650, 1248, 702)
    draw.rounded_rectangle(
        summary_bar,
        radius=12,
        fill=CARD_ELEVATED,
        outline=_hex_rgba(EMERALD if trial.loci_hit else AMBER, 160),
        width=1,
    )
    banner_txt = (
        f"STEPS SAVED: {trial.steps_saved_pct:.1f}%  ({trial.blind_steps} → {trial.loci_steps})"
        f"    •    DISTANCE SAVED: {trial.distance_saved_pct:.1f}%  "
        f"({trial.blind_distance_m:.2f}m → {trial.loci_distance_m:.2f}m)    •    "
        f"LOCI LATENCY: {trial.loci_latency_ms:.2f} ms"
    )
    _draw_text_vcenter(
        draw,
        (CANVAS_W // 2, 676),
        banner_txt,
        _load_font(14, weight="bold", mono=True),
        EMERALD if trial.loci_hit else AMBER,
        anchor_x="c",
    )

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def render_closing_frame(
    summary: Mapping[str, Any],
    progress: float = 1.0,
) -> np.ndarray:
    """Render punchy 1280x720 closing results card from real measured summary metrics."""
    p = _ease_out_cubic(progress)
    canvas = Image.new("RGBA", (CANVAS_W, CANVAS_H), _hex_rgba(BG_OBSIDIAN, 255))

    glow = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((140, -140, 1140, 420), fill=_hex_rgba(CYAN, 24))
    gd.ellipse((620, 260, 1340, 820), fill=_hex_rgba(EMERALD, 18))
    canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(70)))

    draw = ImageDraw.Draw(canvas)
    for gx in range(32, CANVAS_W, 32):
        for gy in range(32, CANVAS_H, 32):
            draw.point((gx, gy), fill=_hex_rgba(BORDER, 130))

    scene_name = str(_extract_summary_metric(summary, ("scene", "metadata.scene"), DEFAULT_SCENE))
    vlm_saved = float(
        _extract_summary_metric(
            summary,
            ("vlm_calls_saved_pct", "patrol.vlm_calls_saved_pct"),
            0.0,
        )
    )
    base_calls = _extract_summary_metric(
        summary,
        ("baseline_vlm_calls", "patrol.baseline_vlm_calls"),
        None,
    )
    loci_calls = _extract_summary_metric(
        summary,
        ("loci_vlm_calls", "patrol.loci_vlm_calls"),
        None,
    )
    step_f1 = float(_extract_summary_metric(summary, ("step_f1", "patrol.step_f1"), 0.0))
    event_f1 = float(_extract_summary_metric(summary, ("event_f1", "patrol.event_f1"), 0.0))
    step_p = float(
        _extract_summary_metric(summary, ("step_precision", "patrol.step_precision"), 0.0)
    )
    step_r = float(_extract_summary_metric(summary, ("step_recall", "patrol.step_recall"), 0.0))
    recall_saved = float(
        _extract_summary_metric(
            summary,
            ("recall_steps_saved_pct", "recall.steps_saved_pct", "steps_saved_pct"),
            0.0,
        )
    )
    recall_dist_saved = float(
        _extract_summary_metric(
            summary,
            ("recall_distance_saved_pct", "recall.distance_saved_pct"),
            0.0,
        )
    )
    recall_hit = float(
        _extract_summary_metric(
            summary,
            ("recall_hit_rate_pct", "recall.loci_hit_rate_pct"),
            0.0,
        )
    )
    mean_lat = float(
        _extract_summary_metric(summary, ("mean_latency_ms", "patrol.mean_latency_ms"), 0.0)
    )
    p95_lat = float(
        _extract_summary_metric(summary, ("p95_latency_ms", "patrol.p95_latency_ms"), 0.0)
    )
    world_states = _extract_summary_metric(
        summary,
        ("stored_world_states", "patrol.stored_world_states"),
        None,
    )

    eyebrow = f"MEASURED BENCHMARK RESULTS  •  {scene_name.upper()}  •  ZERO MOCKS"
    ew, _ = _text_size(draw, eyebrow, _load_font(12, weight="bold", mono=True))
    _draw_pill(
        canvas,
        (CANVAS_W - (ew + 38)) // 2,
        74,
        eyebrow,
        _load_font(12, weight="bold", mono=True),
        CYAN,
        _hex_rgba(CYAN, 28),
        border=_hex_rgba(CYAN, 160),
        dot_color=CYAN,
        pad_x=13,
        height=30,
        radius=15,
    )
    draw = ImageDraw.Draw(canvas)

    f_h = _load_font(50, weight="heavy")
    title_a, title_b, title_c = "LOCI ", "×", " AI2-THOR"
    tw_all = (
        _text_size(draw, title_a, f_h)[0]
        + _text_size(draw, title_b, f_h)[0]
        + _text_size(draw, title_c, f_h)[0]
    )
    hx = (CANVAS_W - tw_all) // 2
    wa = _draw_text_vcenter(draw, (hx, 134), title_a, f_h, TEXT_PRIMARY)
    wb = _draw_text_vcenter(draw, (hx + wa, 134), title_b, f_h, CYAN)
    _draw_text_vcenter(draw, (hx + wa + wb, 134), title_c, f_h, TEXT_PRIMARY)

    vlm_sub = (
        f"LOCI {loci_calls} calls vs Baseline {base_calls} calls"
        if base_calls is not None and loci_calls is not None
        else "Novelty-gated patrol skips familiar views"
    )
    lat_sub = (
        f"p95: {p95_lat:.2f} ms  •  {world_states} WorldStates"
        if world_states is not None
        else f"p95: {p95_lat:.2f} ms"
    )

    cards = [
        (
            "VLM CALLS SAVED",
            f"{vlm_saved * p:.1f}%",
            vlm_sub,
            EMERALD,
            "PATROL EFFICIENCY",
        ),
        (
            "CHANGE DETECTION F1",
            f"{step_f1 * p:.2f}",
            f"Event F1: {event_f1:.2f}  •  P: {step_p:.2f}  •  R: {step_r:.2f}",
            CYAN,
            "STEP-LEVEL ACCURACY",
        ),
        (
            "4D RECALL STEPS SAVED",
            f"{recall_saved * p:.1f}%",
            f"Hit rate: {recall_hit:.0f}%  •  Distance saved: {recall_dist_saved:.1f}%",
            EMERALD,
            "VS BLIND ROOM SWEEP",
        ),
        (
            "MEAN LOCI LATENCY",
            f"{mean_lat:.2f} ms",
            lat_sub,
            AMBER,
            "LOCAL 4D RETRIEVAL",
        ),
    ]

    cw, ch = 548, 196
    gx_gap, gy_gap = 28, 24
    start_x = (CANVAS_W - (cw * 2 + gx_gap)) // 2
    start_y = 196
    lift = int((1.0 - p) * 24)

    for idx, (label, big_val, sub_txt, col, tag) in enumerate(cards):
        col_i = idx % 2
        row_i = idx // 2
        x0 = start_x + col_i * (cw + gx_gap)
        y0 = start_y + row_i * (ch + gy_gap) + lift
        x1, y1 = x0 + cw, y0 + ch
        draw.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=CARD_BG, outline=BORDER, width=1)
        draw.rounded_rectangle((x0 + 22, y0, x1 - 22, y0 + 4), radius=2, fill=col)

        _draw_text_vcenter(
            draw,
            (x0 + 30, y0 + 38),
            label,
            _load_font(12, weight="bold", mono=True),
            TEXT_SECONDARY,
        )
        tw_tag, _ = _text_size(draw, tag, _load_font(10, weight="bold", mono=True))
        _draw_pill(
            canvas,
            x1 - 26 - (tw_tag + 18),
            y0 + 38,
            tag,
            _load_font(10, weight="bold", mono=True),
            col,
            _hex_rgba(col, 26),
            border=_hex_rgba(col, 130),
            pad_x=9,
            height=22,
            radius=11,
        )
        draw = ImageDraw.Draw(canvas)
        _draw_text_vcenter(
            draw,
            (x0 + 30, y0 + 106),
            big_val,
            _load_font(62, weight="heavy", mono=True),
            col,
        )
        _draw_text_vcenter(
            draw,
            (x0 + 30, y0 + 162),
            sub_txt,
            _load_font(14, weight="medium"),
            TEXT_SECONDARY,
        )

    draw.line([(76, 650), (CANVAS_W - 76, 650)], fill=BORDER, width=1)
    _draw_text_vcenter(
        draw,
        (CANVAS_W // 2, 682),
        "github.com/zd87pl/loci-db   •   python -m examples.ai2thor_benchmark.run_benchmark",
        _load_font(14, weight="medium", mono=True),
        TEXT_SECONDARY,
        anchor_x="c",
    )

    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def _find_ffmpeg() -> str:
    which = shutil.which("ffmpeg")
    if which:
        return which
    homebrew = Path("/opt/homebrew/bin/ffmpeg")
    if homebrew.exists():
        return str(homebrew)
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:  # noqa: S110 - optional fallback
        pass
    raise RuntimeError(
        "ffmpeg not found. Install ffmpeg (e.g. `brew install ffmpeg`) or `imageio-ffmpeg`."
    )


def _index_frames(capture: SceneCapture) -> dict[tuple[int, int], CapturedFrame]:
    return {
        (frame.pass_index, frame.step_index): frame
        for frames in capture.frames_by_pass.values()
        for frame in frames
    }


def _baseline_frames_by_waypoint(capture: SceneCapture) -> dict[int, CapturedFrame]:
    out: dict[int, CapturedFrame] = {}
    for frame in capture.frames_by_pass.get(1, ()):
        out[frame.waypoint.index] = frame
    return out


def _build_display_timeline(
    capture: SceneCapture,
    patrol: PatrolBenchmarkResult,
) -> list[PatrolStepResult]:
    """Ensure Pass 1 mapping frames are included in the HUD/video timeline."""
    has_p1 = any(s.pass_index == 1 for s in patrol.steps)
    if has_p1:
        return list(patrol.steps)
    p1_display = [
        PatrolStepResult(
            pass_index=1,
            step_index=frame.step_index,
            waypoint=frame.waypoint,
            timestamp_ms=frame.timestamp_ms,
            novelty=0.0,
            threshold=patrol.threshold,
            predicted_change=False,
            ground_truth_change=False,
            vlm_called=False,
            retrieval_latency_ms=0.0,
            query_stats={},
            matched_state_id=None,
            matched_pass_index=None,
            matched_step_index=None,
            event_labels=(),
        )
        for frame in capture.frames_by_pass.get(1, ())
    ]
    return [*p1_display, *patrol.steps]


def _pick_keyframe_step(patrol: PatrolBenchmarkResult) -> PatrolStepResult:
    tps = [
        s
        for s in patrol.steps
        if s.pass_index >= 2 and s.predicted_change and s.ground_truth_change
    ]
    if tps:
        return max(tps, key=lambda s: s.novelty)
    preds = [s for s in patrol.steps if s.pass_index >= 2 and s.predicted_change]
    if preds:
        return max(preds, key=lambda s: s.novelty)
    patrol_steps = [s for s in patrol.steps if s.pass_index >= 2]
    if patrol_steps:
        return max(patrol_steps, key=lambda s: s.novelty)
    return patrol.steps[-1]


def _pick_best_recall_trial(recall: RecallBenchmarkResult) -> RecallTrialResult | None:
    if not recall.trials:
        return None
    preferred = ("mug", "apple", "book", "bowl", "kettle", "pot", "bread")
    hits = [t for t in recall.trials if t.loci_hit]
    pool = hits if hits else recall.trials

    def score(t: RecallTrialResult) -> tuple[float, int]:
        label_l = t.label.lower()
        bonus = 1 if any(k in label_l for k in preferred) else 0
        return (t.steps_saved_pct + bonus * 8.0, t.blind_steps - t.loci_steps)

    return max(pool, key=score)


def _compute_hud_state_at_index(
    target_idx: int,
    steps: Sequence[PatrolStepResult],
    frame_map: Mapping[tuple[int, int], CapturedFrame],
) -> tuple[list[tuple[float, float]], list[tuple[float, float, str]]]:
    """Compute within-pass robot trail and cumulative memory pin states up to target_idx."""
    cur_step = steps[target_idx]
    trail_xz: list[tuple[float, float]] = []
    pins_by_wp: dict[int, tuple[float, float, str]] = {}
    for i in range(target_idx + 1):
        s = steps[i]
        fr = frame_map.get((s.pass_index, s.step_index))
        pos_xz = (
            (fr.agent_pos[0], fr.agent_pos[2]) if fr is not None else (s.waypoint.x, s.waypoint.z)
        )
        if s.pass_index == cur_step.pass_index:
            trail_xz.append(pos_xz)
        wp_i = s.waypoint.index
        if s.pass_index == 1:
            pins_by_wp[wp_i] = (pos_xz[0], pos_xz[1], "mapped")
        elif s.predicted_change:
            pins_by_wp[wp_i] = (pos_xz[0], pos_xz[1], "change")
        else:
            pins_by_wp[wp_i] = (pos_xz[0], pos_xz[1], "familiar")
    return trail_xz, list(pins_by_wp.values())


def save_keyframe_png(
    capture: SceneCapture,
    patrol: PatrolBenchmarkResult,
    recall: RecallBenchmarkResult,
    output_path: Path,
) -> Path:
    """Save crisp 1280x720 keyframe PNG highlighting the strongest mutation detection."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not patrol.steps:
        raise ValueError("Cannot render keyframe PNG with zero patrol steps.")

    timeline = _build_display_timeline(capture, patrol)
    frame_map = _index_frames(capture)
    baseline_map = _baseline_frames_by_waypoint(capture)
    step = _pick_keyframe_step(patrol)
    idx = next(
        i
        for i, s in enumerate(timeline)
        if s.pass_index == step.pass_index and s.step_index == step.step_index
    )
    frame = frame_map[(step.pass_index, step.step_index)]
    baseline_frame = _resolve_reference_frame(step, frame_map, baseline_map)
    trail_xz, memory_pins = _compute_hud_state_at_index(idx, timeline, frame_map)
    total_wp = len(capture.frames_by_pass.get(step.pass_index, ())) or len(capture.waypoints)
    num_passes = max(capture.frames_by_pass.keys(), default=3)

    summary = {
        "scene": capture.scene_name,
        "vlm_calls_saved_pct": patrol.vlm_calls_saved_pct,
        "step_f1": patrol.step_f1,
        "recall_steps_saved_pct": recall.steps_saved_pct,
        "mean_latency_ms": patrol.mean_latency_ms,
    }
    rgb = render_hud_frame(
        frame=frame,
        step=step,
        all_steps=timeline,
        baseline_frame=baseline_frame,
        trail_xz=trail_xz,
        memory_pins=memory_pins,
        topdown_transform=capture.topdown_transform,
        summary=summary,
        scene_name=capture.scene_name,
        pass_progress=(step.step_index + 1, total_wp),
        pulse_phase=0.25,
        num_passes=num_passes,
    )
    Image.fromarray(rgb, mode="RGB").save(output_path, format="PNG")
    return output_path


def _allocate_step_frames(
    steps: Sequence[PatrolStepResult],
    budget_frames: int,
    fps: int,
) -> list[int]:
    """Allocate frames per step so familiar steps stay brisk and change hits hold ~0.85-1.0s."""
    n = len(steps)
    if n == 0:
        return []
    budget_frames = max(n, budget_frames)
    desired_hit_hold = max(2, int(round(fps * 0.90)))
    weights: list[float] = []
    hit_indices: set[int] = set()
    for i, s in enumerate(steps):
        if s.pass_index >= 2 and s.predicted_change and s.ground_truth_change:
            weights.append(float(desired_hit_hold))
            hit_indices.add(i)
        elif s.pass_index >= 2 and s.predicted_change:
            weights.append(float(max(2, int(round(fps * 0.55)))))
        else:
            weights.append(1.0)

    max_hit_share = 0.62
    hit_total = sum(weights[i] for i in hit_indices)
    non_hit_total = sum(weights[i] for i in range(n) if i not in hit_indices)
    if hit_total > 0 and non_hit_total > 0:
        cap = (max_hit_share / (1.0 - max_hit_share)) * non_hit_total
        if hit_total > cap:
            scale = cap / hit_total
            for i in hit_indices:
                weights[i] = max(2.0, weights[i] * scale)

    total_w = sum(weights)
    raw = [budget_frames * (w / total_w) for w in weights]
    alloc = [max(1, int(math.floor(x))) for x in raw]
    diff = budget_frames - sum(alloc)
    remainders = sorted(range(n), key=lambda i: raw[i] - math.floor(raw[i]), reverse=True)
    for i in remainders[: max(0, diff)]:
        alloc[i] += 1
    while sum(alloc) > budget_frames:
        idx = max((i for i in range(n) if alloc[i] > 1), key=lambda i: alloc[i], default=-1)
        if idx < 0:
            break
        alloc[idx] -= 1
    return alloc


def save_demo_video(
    capture: SceneCapture,
    patrol: PatrolBenchmarkResult,
    recall: RecallBenchmarkResult,
    summary: Mapping[str, Any],
    output_path: Path,
    fps: int = 30,
    target_duration_s: float = 22.0,
) -> Path:
    """Stream 1280x720 RGB frames straight into ffmpeg H.264/yuv420p/+faststart MP4."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _find_ffmpeg()

    scale = max(0.2, target_duration_s / 22.0)
    title_frames = max(1, int(round(1.8 * scale * fps)))
    p1_frames = max(1, int(round(4.2 * scale * fps)))
    patrol_frames = max(1, int(round(11.0 * scale * fps)))
    recall_trial = _pick_best_recall_trial(recall)
    recall_frames = max(1, int(round(2.4 * scale * fps))) if recall_trial is not None else 0
    closing_frames = max(1, int(round(2.6 * scale * fps)))
    if recall_trial is None:
        patrol_frames += int(round(2.4 * scale * fps))

    frame_map = _index_frames(capture)
    baseline_map = _baseline_frames_by_waypoint(capture)
    first_frame = next(iter(frame_map.values()))
    num_passes = max(capture.frames_by_pass.keys(), default=3)

    timeline = _build_display_timeline(capture, patrol)
    p1_steps = [s for s in timeline if s.pass_index == 1]
    p23_steps = [s for s in timeline if s.pass_index >= 2]
    p1_alloc = _allocate_step_frames(p1_steps, p1_frames, fps) if p1_steps else []
    p23_alloc = _allocate_step_frames(p23_steps, patrol_frames, fps) if p23_steps else []

    step_pos = {(s.pass_index, s.step_index): i for i, s in enumerate(timeline)}

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{CANVAS_W}x{CANVAS_H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        "-preset",
        "medium",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    stderr_chunks: list[bytes] = []
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        # 1. Opening title card
        hero_sample = baseline_map.get(0, first_frame)
        for fr in capture.frames_by_pass.get(1, ()):
            if len(fr.visible_object_ids) >= 2:
                hero_sample = fr
                break
        for i in range(title_frames):
            prog = min(1.0, i / max(1, int(title_frames * 0.45)))
            rgb = render_title_frame(
                hero_sample.rgb,
                hero_sample.topdown_rgb,
                capture.scene_name,
                progress=prog,
            )
            proc.stdin.write(rgb.tobytes())

        # 2. Pass 1 mapping montage + 3. Pass 2 & 3 mutation patrols
        def write_step_group(group_steps: Sequence[PatrolStepResult], alloc: Sequence[int]) -> None:
            for step, n_rep in zip(group_steps, alloc, strict=True):
                g_idx = step_pos[(step.pass_index, step.step_index)]
                fr = frame_map[(step.pass_index, step.step_index)]
                base_fr = _resolve_reference_frame(step, frame_map, baseline_map)
                trail_xz, memory_pins = _compute_hud_state_at_index(g_idx, timeline, frame_map)
                total_wp = len(capture.frames_by_pass.get(step.pass_index, ())) or len(
                    capture.waypoints
                )
                is_static_hold = n_rep > 2 and not step.predicted_change
                cached_bytes: bytes | None = None
                for k in range(n_rep):
                    if is_static_hold and cached_bytes is not None:
                        proc.stdin.write(cached_bytes)
                        continue
                    pulse_phase = (k / max(1, fps)) * 1.6
                    rgb = render_hud_frame(
                        frame=fr,
                        step=step,
                        all_steps=timeline,
                        baseline_frame=base_fr,
                        trail_xz=trail_xz,
                        memory_pins=memory_pins,
                        topdown_transform=capture.topdown_transform,
                        summary=summary,
                        scene_name=capture.scene_name,
                        pass_progress=(step.step_index + 1, total_wp),
                        pulse_phase=pulse_phase,
                        num_passes=num_passes,
                    )
                    raw = rgb.tobytes()
                    if is_static_hold:
                        cached_bytes = raw
                    proc.stdin.write(raw)

        write_step_group(p1_steps, p1_alloc)
        write_step_group(p23_steps, p23_alloc)

        # 4. Animated 4D Recall split comparison beat
        if recall_trial is not None and recall_frames > 0:
            for i in range(recall_frames):
                prog = i / max(1, recall_frames - 1)
                rgb = render_recall_frame(
                    first_frame.topdown_rgb,
                    capture.topdown_transform,
                    recall_trial,
                    progress=prog,
                )
                proc.stdin.write(rgb.tobytes())

        # 5. Closing results card
        for i in range(closing_frames):
            prog = min(1.0, i / max(1, int(closing_frames * 0.35)))
            rgb = render_closing_frame(summary, progress=prog)
            proc.stdin.write(rgb.tobytes())

        proc.stdin.close()
    except BrokenPipeError:
        pass
    finally:
        if proc.stderr is not None:
            stderr_chunks.append(proc.stderr.read())
            proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed with exit code {rc}: {err_msg[-1200:]}")
    return output_path


def _style_dark_axis(ax: Any, title: str) -> None:
    ax.set_facecolor(CARD_BG)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.grid(color=GRID_COLOR, linestyle="-", linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12.5, fontweight="bold", loc="left", pad=12)


def save_benchmark_chart(
    patrol: PatrolBenchmarkResult,
    recall: RecallBenchmarkResult,
    output_path: Path,
) -> Path:
    """Save publication-grade 2x2 dark editorial matplotlib summary chart (dpi=180)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(16, 10), dpi=180, facecolor=BG_OBSIDIAN)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.855, bottom=0.09, wspace=0.22, hspace=0.34)

    sans_stack = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]
    mono_stack = ["Menlo", "Courier New", "DejaVu Sans Mono"]

    fig.text(
        0.06,
        0.935,
        "LOCI × AI2-THOR  —  4D Spatial Memory Benchmark",
        color=TEXT_PRIMARY,
        fontsize=21,
        fontweight="bold",
        fontfamily=sans_stack,
    )
    subtitle = (
        f"Real LocalLociClient  •  {patrol.stored_world_states} WorldStates "
        f"({patrol.frame_states} frame / {patrol.patch_states} patch)  •  "
        f"τ = {_fmt_score(patrol.threshold)}  •  Mean latency {patrol.mean_latency_ms:.2f} ms "
        f"(p95 {patrol.p95_latency_ms:.2f} ms)"
    )
    fig.text(
        0.06,
        0.902,
        subtitle,
        color=TEXT_SECONDARY,
        fontsize=10.5,
        fontfamily=mono_stack,
    )

    # 1. Top-Left: Novelty trace across Pass 1/2/3
    ax1 = fig.add_subplot(2, 2, 1)
    _style_dark_axis(ax1, "1. Novelty Trace Across Patrol Passes")
    steps = patrol.steps
    xs = np.arange(len(steps))
    novs = np.array([s.novelty for s in steps], dtype=np.float64)
    if len(steps) > 0:
        ax1.fill_between(xs, 0, novs, color=CYAN, alpha=0.14)
        p1_idx = [i for i, s in enumerate(steps) if s.pass_index == 1]
        p23_idx = [i for i, s in enumerate(steps) if s.pass_index >= 2]
        if p1_idx:
            ax1.plot(p1_idx, novs[p1_idx], color=EMERALD, linewidth=2.0, label="Pass 1 (Mapping)")
        if p23_idx:
            ax1.plot(p23_idx, novs[p23_idx], color=CYAN, linewidth=2.0, label="Pass 2–3 (Patrol)")
        mut_x = [i for i, s in enumerate(steps) if s.pass_index >= 2 and s.ground_truth_change]
        mut_y = [steps[i].novelty for i in mut_x]
        if mut_x:
            ax1.scatter(
                mut_x,
                mut_y,
                s=52,
                color=CORAL,
                edgecolor=TEXT_PRIMARY,
                linewidth=0.8,
                zorder=5,
                label="Mutated view (GT)",
            )
        fp_x = [
            i
            for i, s in enumerate(steps)
            if s.pass_index >= 2 and s.predicted_change and not s.ground_truth_change
        ]
        if fp_x:
            ax1.scatter(
                fp_x,
                [steps[i].novelty for i in fp_x],
                s=46,
                marker="^",
                color=AMBER,
                edgecolor=TEXT_PRIMARY,
                linewidth=0.7,
                zorder=5,
                label="False positive",
            )
        ax1.axhline(
            patrol.threshold,
            color=AMBER,
            linestyle="--",
            linewidth=1.6,
            label=f"Threshold τ = {_fmt_score(patrol.threshold)}",
        )
        y_top = max(
            _nice_axis_max(max(float(novs.max()) * 1.34, patrol.threshold * 2.2, 0.015)),
            0.015,
        )
        ax1.set_ylim(0, y_top)
        pass_groups: dict[int, list[int]] = {}
        for i, s in enumerate(steps):
            pass_groups.setdefault(s.pass_index, []).append(i)
        for p_idx, idxs in sorted(pass_groups.items()):
            if idxs[0] > 0:
                ax1.axvline(idxs[0] - 0.5, color=BORDER, linestyle="--", linewidth=1.1)
            mid = (idxs[0] + idxs[-1]) / 2.0
            ax1.text(
                mid,
                y_top * 0.93,
                f"PASS {p_idx}",
                ha="center",
                va="center",
                color=TEXT_MUTED,
                fontsize=8.5,
                fontweight="bold",
                fontfamily=mono_stack,
            )
    if steps:
        p_min = min(s.pass_index for s in steps)
        p_max = max(s.pass_index for s in steps)
        pass_range = f"Pass {p_min}–{p_max}" if p_min != p_max else f"Pass {p_min}"
        ax1.set_xlabel(f"Patrol Step Index ({pass_range})", color=TEXT_SECONDARY, fontsize=10)
    else:
        ax1.set_xlabel("Patrol Step Index (Pass 2–3)", color=TEXT_SECONDARY, fontsize=10)
    ax1.set_ylabel("Novelty Score (1 − cos)", color=TEXT_SECONDARY, fontsize=10)
    leg1 = ax1.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 0.88),
        frameon=True,
        facecolor=BG_OBSIDIAN,
        edgecolor=BORDER,
        fontsize=8.2,
    )
    for t in leg1.get_texts():
        t.set_color(TEXT_SECONDARY)

    # 2. Top-Right: VLM / Oracle Calls — Baseline vs LOCI
    ax2 = fig.add_subplot(2, 2, 2)
    _style_dark_axis(ax2, "2. VLM / Oracle Calls: Baseline vs LOCI")
    cats = ["Total (P2+P3)"]
    base_vals = [patrol.baseline_vlm_calls]
    loci_vals = [patrol.loci_vlm_calls]
    for p_key in sorted(patrol.per_pass, key=lambda k: int(k)):
        if int(p_key) < 2:
            continue
        info = patrol.per_pass[p_key]
        b_c = info.get("baseline_vlm_calls", info.get("steps", 0))
        l_c = info.get("loci_vlm_calls", info.get("vlm_calls", 0))
        cats.append(f"Pass {p_key}")
        base_vals.append(int(b_c))
        loci_vals.append(int(l_c))

    bx = np.arange(len(cats))
    bar_w = 0.34
    bars_b = ax2.bar(
        bx - bar_w / 2,
        base_vals,
        width=bar_w,
        color=AMBER,
        alpha=0.88,
        label="Baseline (Always VLM)",
    )
    bars_l = ax2.bar(
        bx + bar_w / 2,
        loci_vals,
        width=bar_w,
        color=CYAN,
        alpha=0.92,
        label="LOCI (Novelty Gated)",
    )
    max_b = max(base_vals + loci_vals + [1])
    ax2.set_ylim(0, max_b * 1.28)
    for bar in bars_b:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_b * 0.025,
            f"{int(h)}",
            ha="center",
            va="bottom",
            color=AMBER,
            fontsize=9.5,
            fontweight="bold",
            fontfamily=mono_stack,
        )
    for bar in bars_l:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_b * 0.025,
            f"{int(h)}",
            ha="center",
            va="bottom",
            color=CYAN,
            fontsize=9.5,
            fontweight="bold",
            fontfamily=mono_stack,
        )
    ax2.set_xticks(bx)
    ax2.set_xticklabels(cats, color=TEXT_PRIMARY, fontsize=9.5)
    ax2.set_ylabel("VLM / Oracle Invocations", color=TEXT_SECONDARY, fontsize=10)
    ax2.text(
        0.97,
        0.93,
        f"{patrol.vlm_calls_saved_pct:.1f}% SAVED",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        color=EMERALD,
        fontsize=11,
        fontweight="bold",
        fontfamily=mono_stack,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": BG_OBSIDIAN,
            "edgecolor": EMERALD,
            "linewidth": 1.3,
        },
    )
    leg2 = ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_OBSIDIAN,
        edgecolor=BORDER,
        fontsize=8.5,
    )
    for t in leg2.get_texts():
        t.set_color(TEXT_SECONDARY)

    # 3. Bottom-Left: Change Detection Precision / Recall / F1
    ax3 = fig.add_subplot(2, 2, 3)
    _style_dark_axis(ax3, "3. Change Detection Accuracy (Step vs Event)")
    metrics = ["Precision", "Recall", "F1 Score"]
    step_scores = [patrol.step_precision, patrol.step_recall, patrol.step_f1]
    event_scores = [patrol.event_precision, patrol.event_recall, patrol.event_f1]
    mx = np.arange(len(metrics))
    b_step = ax3.bar(
        mx - bar_w / 2,
        step_scores,
        width=bar_w,
        color=CYAN,
        alpha=0.92,
        label=f"Step-level (TP={patrol.step_tp}, FP={patrol.step_fp}, FN={patrol.step_fn})",
    )
    b_evt = ax3.bar(
        mx + bar_w / 2,
        event_scores,
        width=bar_w,
        color=EMERALD,
        alpha=0.90,
        label=f"Event-level (TP={patrol.event_tp}, FP={patrol.event_fp}, FN={patrol.event_fn})",
    )
    ax3.set_ylim(0, 1.38)
    for bar in list(b_step) + list(b_evt):
        h = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.028,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            color=TEXT_PRIMARY,
            fontsize=9.2,
            fontweight="bold",
            fontfamily=mono_stack,
        )
    ax3.set_xticks(mx)
    ax3.set_xticklabels(metrics, color=TEXT_PRIMARY, fontsize=10)
    ax3.set_ylabel("Score (0–1)", color=TEXT_SECONDARY, fontsize=10)
    leg3 = ax3.legend(
        loc="upper center",
        frameon=True,
        facecolor=BG_OBSIDIAN,
        edgecolor=BORDER,
        fontsize=8.2,
    )
    for t in leg3.get_texts():
        t.set_color(TEXT_SECONDARY)

    # 4. Bottom-Right: 4D Spatial Recall per object
    ax4 = fig.add_subplot(2, 2, 4)
    _style_dark_axis(ax4, "4. 4D Spatial Recall: Blind Sweep vs LOCI")
    trials = recall.trials
    if trials:
        labels = [f"{t.label} {'✓' if t.loci_hit else '✗'}" for t in trials]
        b_steps = [t.blind_steps for t in trials]
        l_steps = [t.loci_steps for t in trials]
        rx = np.arange(len(labels))
        rb_b = ax4.bar(
            rx - bar_w / 2,
            b_steps,
            width=bar_w,
            color=AMBER,
            alpha=0.88,
            label="Blind Sweep",
        )
        rb_l = ax4.bar(
            rx + bar_w / 2,
            l_steps,
            width=bar_w,
            color=CYAN,
            alpha=0.92,
            label="LOCI 4D Recall",
        )
        max_s = max(b_steps + l_steps + [1])
        ax4.set_ylim(0, max_s * 1.40)
        for bar in rb_b:
            h = bar.get_height()
            ax4.text(
                bar.get_x() + bar.get_width() / 2,
                h + max_s * 0.025,
                f"{int(h)}",
                ha="center",
                va="bottom",
                color=AMBER,
                fontsize=8.8,
                fontweight="bold",
                fontfamily=mono_stack,
            )
        for bar in rb_l:
            h = bar.get_height()
            ax4.text(
                bar.get_x() + bar.get_width() / 2,
                h + max_s * 0.025,
                f"{int(h)}",
                ha="center",
                va="bottom",
                color=CYAN,
                fontsize=8.8,
                fontweight="bold",
                fontfamily=mono_stack,
            )
        ax4.set_xticks(rx)
        ax4.set_xticklabels(
            labels,
            color=TEXT_PRIMARY,
            fontsize=9.2,
            rotation=15 if len(labels) > 5 else 0,
        )
    else:
        ax4.text(
            0.5,
            0.5,
            "No recall trials recorded",
            transform=ax4.transAxes,
            ha="center",
            va="center",
            color=TEXT_MUTED,
        )
    ax4.set_ylabel("Grid Steps to Target", color=TEXT_SECONDARY, fontsize=10)
    badge = (
        f"STEPS SAVED: {recall.steps_saved_pct:.1f}%  •  DIST: {recall.distance_saved_pct:.1f}%\n"
        f"HIT RATE: {recall.loci_hit_rate_pct:.0f}%  •  LAT: {recall.mean_latency_ms:.2f} ms"
    )
    ax4.text(
        0.97,
        0.94,
        badge,
        transform=ax4.transAxes,
        ha="right",
        va="top",
        color=EMERALD,
        fontsize=8.6,
        fontweight="bold",
        fontfamily=mono_stack,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": BG_OBSIDIAN,
            "edgecolor": EMERALD,
            "linewidth": 1.2,
        },
    )
    leg4 = ax4.legend(
        loc="upper left",
        frameon=True,
        facecolor=BG_OBSIDIAN,
        edgecolor=BORDER,
        fontsize=8.5,
    )
    for t in leg4.get_texts():
        t.set_color(TEXT_SECONDARY)

    fig.patches.append(
        FancyBboxPatch(
            (0.012, 0.012),
            0.976,
            0.976,
            boxstyle="round,pad=0.004,rounding_size=0.01",
            transform=fig.transFigure,
            fill=False,
            edgecolor=BORDER_SUBTLE,
            linewidth=1.0,
        )
    )
    fig.text(
        0.5,
        0.022,
        "github.com/zd87pl/loci-db   •   python -m examples.ai2thor_benchmark.run_benchmark",
        ha="center",
        va="center",
        color=TEXT_MUTED,
        fontsize=9.5,
        fontfamily=mono_stack,
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, facecolor=BG_OBSIDIAN)
    output_path.write_bytes(buf.getvalue())
    return output_path
