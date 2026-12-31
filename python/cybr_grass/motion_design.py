"""Codex-architecture motion design, Breath-Relay parallax compositor & optical finishing.

Implements both the V2 Breath-Focus side-pane layout and the full V3 Breath-Relay
multi-plane parallax array from first-light/kino/underfoot/upland/relay.py:
9 uncased synchronized live apertures (6 camera feeds + 3 peripheral detail crops)
drifting across dark negative space connected by 45-degree chamfered network links,
animated amber/cyan signal tracers, Cascadia Mono telemetry, and live 24 fps timecode.
"""

from __future__ import annotations

import math
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

from .camera import CameraPose, pose_to_basis

CREAM = (224, 232, 236)  # BGR
AMBER = (72, 174, 238)   # BGR
CYAN = (245, 212, 92)    # BGR
BG_DARK = (9, 11, 15)    # BGR
GAP_PX = 24

# Codex Breath-Relay palette (BGR for OpenCV)
RELAY_DARK = (14, 11, 6)     # RGB (6, 11, 14)
RELAY_SLATE = (118, 105, 67) # RGB (67, 105, 118)
RELAY_ICE = (211, 201, 161)  # RGB (161, 201, 211)
RELAY_HOT = (48, 128, 255)   # molten amber-orange tracer accent
RELAY_CYAN = (245, 212, 92)  # cryo-cyan accent

# Choreographed Breath-Focus pane windows: (t_open, t_settle, t_release, t_close, side, top_key, bot_key)
DEFAULT_FOCUS_PAIRS: tuple[tuple[float, float, float, float, int, str, str], ...] = (
    (2.40, 3.25, 5.15, 5.90, 1, "twist", "clay"),
    (6.10, 6.95, 8.65, 9.40, -1, "macro", "floor"),
    (9.60, 10.45, 11.75, 12.50, 1, "twist", "macro"),
)

# 9 uncased synchronized apertures (6 live feeds + 3 peripheral detail crops) in 1920x1080 space.
# Each tuple: (feed_key, channel_id, beat_p, beat_q, beat_r, exit_vec, crop_anchor_x)
DEFAULT_RELAY_CHANNELS: tuple[
    tuple[str, str, tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float], float],
    ...,
] = (
    ("eclipse", "06",  (1215, 72, 680, 216),   (565, 96, 670, 194),   (550, 74, 760, 184),   (-110, -560), 0.48),
    ("floor",   "05",  (175, 340, 460, 260),   (-125, 295, 420, 238), (92, 392, 415, 340),   (-740, -120), 0.52),
    ("hero",    "01",  (955, 520, 1080, 608),  (520, 515, 890, 500),  (755, 468, 980, 552),  (0, 0),       0.50),
    ("portal",  "04",  (1220, 1320, 620, 348), (1005, 905, 665, 374), (1515, 785, 760, 426), (1220, 460),  0.50),
    ("rider",   "03",  (245, 795, 520, 440),   (195, 845, 550, 360),  (360, 868, 790, 390),  (-800, 580),  0.42),
    ("macro",   "02",  (2440, 505, 760, 690),  (1495, 428, 1000, 660),(1595, 275, 730, 470), (1120, -340), 0.50),
    # Narrow peripheral detail crops separated from their source apertures.
    ("macro",   "02B", (1690, 900, 430, 218),  (1735, 990, 595, 224), (915, 1045, 465, 226), (130, 470),   0.85),
    ("rider",   "03B", (790, 1030, 445, 178),  (390, 1068, 355, 162), (-175, 1035, 335, 160),(-760, 220),  0.14),
    ("hero",    "01B", (1825, 385, 570, 350),  (2560, 470, 490, 310), (2330, 595, 515, 335), (1120, -20),  0.86),
)

_RELAY_LINKS: tuple[tuple[int, int], ...] = (
    (3, 0),
    (6, 2),
    (0, 1),
    (3, 5),
    (7, 6),
    (4, 6),
    (0, 5),
    (4, 3),
    (1, 2),
    (8, 0),
    (2, 3),
    (6, 5),
    (7, 4),
    (2, 5),
    (4, 1),
)

CHANNEL_LABELS = {
    "orbit": "01  ORBIT",
    "hero": "01  HERO",
    "twist": "02  TWIST NECK",
    "macro": "02  OPTIC MACRO",
    "rider": "03  SURFACE RIDER",
    "portal": "04  PORTAL DIVE",
    "floor": "05  FLOOR SKIM",
    "eclipse": "06  ECLIPSE AXIAL",
    "clay": "05  CLAY TOPOLOGY",
}


def ease_smooth(x: float) -> float:
    c = max(0.0, min(1.0, float(x)))
    return c * c * (3.0 - 2.0 * c)


def window_envelope(t: float, a: float, b: float, c: float, d: float) -> float:
    return ease_smooth((t - a) / max(1.0e-6, b - a)) * (1.0 - ease_smooth((t - c) / max(1.0e-6, d - c)))


def pchip_speed_ramp(
    n_frames: int,
    fps: float,
    anchors: Sequence[tuple[float, float]],
) -> np.ndarray:
    """Strictly monotonic PCHIP simulation-time curve evaluated at each delivered video frame."""
    pts = np.asarray(anchors, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError("anchors must be an (M>=2, 2) sequence of (video_t, sim_t) pairs")
    vt = pts[:, 0]
    st = pts[:, 1]
    if not np.all(np.diff(vt) > 0.0) or not np.all(np.diff(st) > 0.0):
        raise ValueError("PCHIP anchors must be strictly increasing in both video_t and sim_t")
    interp = PchipInterpolator(vt, st)
    t_vid = np.arange(n_frames, dtype=np.float64) / float(fps)
    out = interp(t_vid)
    if not np.all(np.diff(out) > 0.0):
        raise RuntimeError("PCHIP speed ramp violated monotonicity")
    return out


def project_world_to_screen(
    pt_world: Sequence[float] | np.ndarray,
    cam_pos: Sequence[float] | np.ndarray,
    cam_tgt: Sequence[float] | np.ndarray,
    focal_mm: float,
    width: int,
    height: int,
    sensor_w_mm: float = 36.0,
) -> tuple[float, float, float, float]:
    """Project a 3D world point through the exact PhysicalCamera pinhole basis."""
    sensor_h_mm = sensor_w_mm * (float(height) / float(width))
    pose = CameraPose(
        time=0.0,
        pos=tuple(float(x) for x in cam_pos),
        aim=tuple(float(x) for x in cam_tgt),
        focal_length_mm=float(focal_mm),
        sensor_height_mm=sensor_h_mm,
    )
    _, _pos, fwd, right, up, _, _ = pose_to_basis(pose)
    rel = np.asarray(pt_world, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    depth = float(np.dot(rel, fwd))
    if depth <= 1.0e-4:
        return (width * 0.5, height * 0.5, depth, 0.0)
    cx = float(np.dot(rel, right)) / depth
    cy = float(np.dot(rel, up)) / depth
    ndc_x = (2.0 * focal_mm / sensor_w_mm) * cx
    ndc_y = (2.0 * focal_mm / sensor_h_mm) * cy
    px = (0.5 + 0.5 * ndc_x) * width
    py = (0.5 - 0.5 * ndc_y) * height
    pan = max(-1.0, min(1.0, ndc_x))
    return (px, py, depth, pan)


_U8_NORM = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
_SRGB_TO_LIN_LUT = np.where(
    _U8_NORM <= 0.04045, _U8_NORM / 12.92, np.power((_U8_NORM + 0.055) / 1.055, 2.4)
).astype(np.float32)
_LIN_GRID = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
_LIN_TO_SRGB_U8_LUT = np.clip(
    np.rint(
        np.where(
            _LIN_GRID <= 0.0031308,
            _LIN_GRID * 12.92,
            1.055 * np.power(np.maximum(_LIN_GRID, 1.0e-7), 1.0 / 2.4) - 0.055,
        )
        * 255.0
    ),
    0,
    255,
).astype(np.uint8)


def apply_cinema_halation(
    bgr_u8: np.ndarray,
    threshold: float = 0.80,
    strength: float = 0.24,
    streak_strength: float = 0.08,
) -> np.ndarray:
    """Fast LUT + half/quarter-res pyramid linear-light halation & anamorphic star glare."""
    h, w = bgr_u8.shape[:2]
    lin = _SRGB_TO_LIN_LUT[bgr_u8]
    lum = 0.0722 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.2126 * lin[:, :, 2]
    excess = np.maximum(0.0, lum - threshold) * (1.0 / max(1.0e-4, 1.0 - threshold))
    hi = lin * np.minimum(excess, 4.0)[..., None]

    w2, h2 = max(1, w // 2), max(1, h // 2)
    w4, h4 = max(1, w // 4), max(1, h // 4)
    hi_half = cv2.resize(hi, (w2, h2), interpolation=cv2.INTER_AREA)
    tight = cv2.resize(cv2.GaussianBlur(hi_half, (0, 0), sigmaX=2.5, sigmaY=2.5), (w, h), interpolation=cv2.INTER_LINEAR)

    hi_q = cv2.resize(hi_half, (w4, h4), interpolation=cv2.INTER_AREA)
    wide_q = cv2.GaussianBlur(hi_q, (0, 0), sigmaX=5.0, sigmaY=5.0)
    wide_q[:, :, 2] *= 1.18  # faint red-amber film-base halation tint (BGR)
    wide_q[:, :, 0] *= 0.88
    wide = cv2.resize(wide_q, (w, h), interpolation=cv2.INTER_LINEAR)
    streak = cv2.resize(cv2.GaussianBlur(hi_q, (0, 0), sigmaX=9.5, sigmaY=0.5), (w, h), interpolation=cv2.INTER_LINEAR)

    out_lin = lin + strength * (0.55 * tight + 0.45 * wide) + streak_strength * streak
    idx = np.clip(np.rint(out_lin * 4095.0), 0, 4095).astype(np.int32)
    return _LIN_TO_SRGB_U8_LUT[idx]


@lru_cache(maxsize=24)
def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
    )
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


@lru_cache(maxsize=512)
def _glyph_mask(size: int, text: str) -> np.ndarray:
    font = _load_mono_font(size)
    mask = font.getmask(text, mode="L")
    w_m, h_m = mask.size
    if w_m <= 0 or h_m <= 0:
        return np.zeros((1, 1), dtype=np.uint8)
    return np.asarray(mask, dtype=np.uint8).reshape((h_m, w_m))


def _blit_label(img: np.ndarray, x: int, y: int, text: str, bgr: tuple[int, int, int], size: int = 18) -> None:
    mask = _glyph_mask(size, text)
    mh, mw = mask.shape
    ih, iw = img.shape[:2]
    l, r = max(0, x), min(iw, x + mw)
    u, v = max(0, y), min(ih, y + mh)
    if r <= l or v <= u:
        return
    alpha = (mask[u - y : v - y, l - x : r - x, None].astype(np.float32)) * (1.0 / 255.0)
    roi = img[u:v, l:r]
    col = np.array(bgr, dtype=np.float32)
    roi[:] = np.clip(roi.astype(np.float32) * (1.0 - alpha) + alpha * col, 0, 255).astype(np.uint8)


def _crop_cover(img: np.ndarray, target_w: int, target_h: int, pan_offset: float = 0.0) -> np.ndarray:
    """Resize-and-crop without stretching, shifting source window cleanly for sliding aperture reveals."""
    sh, sw = img.shape[:2]
    if target_w <= 0 or target_h <= 0:
        return np.zeros((max(1, target_h), max(1, target_w), 3), dtype=np.uint8)
    scale = max(target_w / max(1.0, sw), target_h / max(1.0, sh))
    rw = max(target_w, int(round(sw * scale)))
    rh = max(target_h, int(round(sh * scale)))
    resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    slack_x = rw - target_w
    cx = int(round(slack_x * np.clip(0.5 + pan_offset, 0.0, 1.0)))
    cy = max(0, (rh - target_h) // 2)
    return resized[cy : cy + target_h, cx : cx + target_w]


def focus_pane_cues(
    pairs: Sequence[tuple[float, float, float, float, int, str, str]] = DEFAULT_FOCUS_PAIRS,
) -> list[tuple[float, float]]:
    """Return sorted ``(time_s, stereo_pan)`` events matching every pane open/close transition."""
    cues: list[tuple[float, float]] = []
    for a, _b, c, _d, side, _top, _bot in pairs:
        cues.append((float(a), 0.72 * float(side)))
        cues.append((float(c), 0.55 * float(side)))
    cues.sort(key=lambda item: item[0])
    return cues


def compose_focus_frame(
    main_bgr: np.ndarray,
    insets: Mapping[str, np.ndarray],
    frame_idx: int,
    n_frames: int,
    fps: float,
    *,
    amber_pan: float = 0.0,
    cyan_pan: float = 0.0,
    sim_t: float = 0.0,
    speed_mult: float = 1.0,
    pairs: Sequence[tuple[float, float, float, float, int, str, str]] = DEFAULT_FOCUS_PAIRS,
    spec_label: str = "36,000 FIBERS  ·  4-BOUNCE RT  ·  DLSS 4.5 RR",
    font_sm: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
    font_xs: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> np.ndarray:
    """Compose one 1920x1080 Codex Breath-Focus frame with sliding panes & margin telemetry."""
    h, w = main_bgr.shape[:2]
    t = frame_idx / float(fps)
    dur = n_frames / float(fps)
    if t <= 2.05 or t >= dur - 1.95:
        return main_bgr.copy()

    crop = window_envelope(t, 2.05, 3.05, dur - 3.05, dur - 1.95)
    marks = window_envelope(t, 2.45, 3.25, dur - 2.95, dur - 2.15)
    x0 = int(round(96 * crop))
    x1 = w - x0
    y0 = int(round(108 * crop))
    y1 = h - y0
    inner_h = y1 - y0
    left, right = x0, x1

    pair_info = None
    for a, b, c, d, side, top_k, bot_k in pairs:
        if a < t < d:
            pair_info = (a, d, side, top_k, bot_k, window_envelope(t, a, b, c, d))
            break

    canvas = np.full((h, w, 3), BG_DARK, dtype=np.uint8)
    side_w = int(round(500 * w / 1920.0))
    gap = int(round(GAP_PX * w / 1920.0))
    extent = 0
    if pair_info is not None:
        _a, _d, side, _top_k, _bot_k, open_amt = pair_info
        extent = int(round((side_w + gap) * open_amt))
        if side > 0:
            right -= extent
        else:
            left += extent

    main_w = max(2, right - left)
    canvas[y0:y1, left:right] = _crop_cover(main_bgr, main_w, inner_h)

    pane_meta = None
    if pair_info is not None and extent > gap:
        a, d, side, top_k, bot_k, open_amt = pair_info
        vis_w = max(1, extent - gap)
        ph = (inner_h - gap) // 2
        sx = (x1 - vis_w) if side > 0 else x0
        pan_shift = -side * 0.14 * (1.0 - min(1.0, vis_w / max(1.0, side_w)))
        if top_k in insets:
            canvas[y0 : y0 + ph, sx : sx + vis_w] = _crop_cover(insets[top_k], vis_w, ph, pan_shift)
        if bot_k in insets:
            by0 = y0 + ph + gap
            canvas[by0 : by0 + ph, sx : sx + vis_w] = _crop_cover(insets[bot_k], vis_w, ph, pan_shift)
        pane_meta = (a, d, side, top_k, bot_k, sx, vis_w, ph, ease_smooth((vis_w / max(1.0, side_w) - 0.35) / 0.65))

    if marks < 0.02:
        return canvas

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_sm = font_sm if font_sm is not None else _load_mono_font(max(12, int(round(19 * h / 1080.0))))
    f_xs = font_xs if font_xs is not None else _load_mono_font(max(10, int(round(14 * h / 1080.0))))

    def col(bgr_t: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
        return (bgr_t[2], bgr_t[1], bgr_t[0], int(round(max(0.0, min(1.0, alpha)) * 255.0)))

    for cx, sgn_x in ((left, 1), (right, -1)):
        for cy, sgn_y in ((y0, 1), (y1, -1)):
            bx, by = cx - 6 * sgn_x, cy - 6 * sgn_y
            draw.line([(bx, by), (bx + 24 * sgn_x, by)], fill=col(AMBER, 0.96 * marks), width=2)
            draw.line([(bx, by), (bx, by + 12 * sgn_y)], fill=col(AMBER, 0.96 * marks), width=2)

    draw.text((left + 20, y0 - 38), CHANNEL_LABELS["orbit"], font=f_sm, fill=col(CREAM, 0.95 * marks))
    tc = f"00:{int(t):02d}:{int(round((t - int(t)) * fps)) % int(fps):02d}"
    draw.text((right - 134, y0 - 38), tc, font=f_sm, fill=col(CREAM, 0.95 * marks))
    bar_x0, bar_x1, bar_y = left + 165, right - 160, y0 - 26
    if bar_x1 > bar_x0 + 40:
        draw.line([(bar_x0, bar_y), (bar_x1, bar_y)], fill=col(CREAM, 0.28 * marks), width=1)
        px_play = bar_x0 + (bar_x1 - bar_x0) * (t / max(1.0e-3, dur))
        draw.line([(px_play - 16, bar_y), (px_play + 16, bar_y)], fill=col(AMBER, marks), width=3)

    draw.text((left + 20, y1 + 18), f"{spec_label}  ·  {speed_mult:.2f}x", font=f_xs, fill=col(CREAM, 0.72 * marks))
    center_x = 0.5 * (left + right)
    ruler_half = min(145.0, max(60.0, 0.22 * main_w))
    ry = y1 + 28
    draw.line([(center_x - ruler_half, ry), (center_x + ruler_half, ry)], fill=col(CREAM, 0.45 * marks), width=1)
    for k in range(-10, 11):
        tx = center_x + ruler_half * (k / 10.0)
        tick_h = 10 if k % 5 == 0 else 5
        draw.line([(tx, ry), (tx, ry - tick_h)], fill=col(CREAM, 0.72 * marks), width=1)
    ax = center_x + ruler_half * max(-1.0, min(1.0, amber_pan))
    cx_n = center_x + ruler_half * max(-1.0, min(1.0, cyan_pan))
    draw.line([(ax, ry + 7), (ax, ry - 12)], fill=col(AMBER, marks), width=3)
    draw.line([(cx_n, ry + 7), (cx_n, ry - 12)], fill=col(CYAN, marks), width=3)
    phase_deg = int(round((sim_t * (360.0 / 7.5)) % 720.0))
    draw.text((center_x + ruler_half + 16, y1 + 18), f"4PI {phase_deg:03d} DEG", font=f_xs, fill=col(AMBER, 0.90 * marks))

    if pane_meta is not None:
        a, d, side, top_k, bot_k, sx, vis_w, ph, ink = pane_meta
        ink_a = marks * ink
        if ink_a > 0.03:
            tx = sx if side > 0 else sx + vis_w - 198
            draw.text((tx, y0 - 38), CHANNEL_LABELS.get(top_k, top_k.upper()), font=f_sm, fill=col(CREAM, 0.94 * ink_a))
            draw.text((tx, y1 + 18), CHANNEL_LABELS.get(bot_k, bot_k.upper()), font=f_sm, fill=col(CREAM, 0.94 * ink_a))
            gutter_x = right + gap // 2 if side > 0 else left - gap // 2
            end_x = x1 if side > 0 else x0
            draw.line([(gutter_x, y0), (gutter_x, y1)], fill=col(CREAM, 0.30 * ink_a), width=1)
            prog = ease_smooth((t - a) / max(1.0e-6, d - a))
            px_r = gutter_x + (end_x - gutter_x) * prog
            draw.line([(gutter_x, h // 2), (end_x, h // 2)], fill=col(CREAM, 0.35 * ink_a), width=1)
            draw.line([(px_r - side * 34, h // 2), (px_r, h // 2)], fill=col(AMBER, ink_a), width=2)
            draw.ellipse([gutter_x - 3, h // 2 - 3, gutter_x + 3, h // 2 + 3], fill=col(AMBER, ink_a))

    comp = Image.alpha_composite(Image.fromarray(rgb, mode="RGB").convert("RGBA"), overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(comp, dtype=np.uint8), cv2.COLOR_RGB2BGR)


# ==============================================================================
# Codex Breath-Relay Multi-Plane Parallax Array (adapted from upland/relay.py)
# ==============================================================================

def relay_channel_rect(
    k: int,
    t: float,
    width: int = 1920,
    height: int = 1080,
    duration_s: float = 15.0,
) -> np.ndarray:
    """Return ``[cx, cy, w, h]`` in display pixels for Relay aperture ``k`` at time ``t``."""
    name, _no, p, q, r, exit_vec, _anchor = DEFAULT_RELAY_CHANNELS[k]
    enter = ease_smooth((t - 1.50) / 2.60)
    leave = ease_smooth((t - (duration_s - 2.40)) / 1.90)
    a = ease_smooth((t - 4.30) / 4.20)
    b = ease_smooth((t - 8.50) / 3.90)

    x, y, rw, rh = np.array(p, dtype=np.float64) * (1.0 - a) + np.array(q, dtype=np.float64) * (a - b) + np.array(r, dtype=np.float64) * b
    if k == 2:
        z = enter * (1.0 - leave)
        rect = np.array([
            960.0 + (x - 960.0) * z,
            540.0 + (y - 540.0) * z,
            1920.0 + (0.93 * rw - 1920.0) * z,
            1080.0 + (0.93 * rh - 1080.0) * z,
        ], dtype=np.float64)
    else:
        depth = 1.0 + (1.0 - enter) * (0.94 + rw * 0.00042)
        x = 960.0 + (x - 960.0) * depth
        y = 540.0 + (y - 540.0) * depth
        dx, dy = exit_vec
        if name == "portal":
            y += 610.0 * (1.0 - ease_smooth((t - 5.10) / 2.25))
        if k == 7:
            y += 390.0 * (1.0 - ease_smooth((t - 3.30) / 2.15))
        s = depth * (0.90 if k in (3, 4, 5) else 0.78)
        rect = np.array([x + dx * leave, y + dy * leave, rw * s, rh * s], dtype=np.float64)

    sx = width / 1920.0
    sy = height / 1080.0
    return np.array([rect[0] * sx, rect[1] * sy, rect[2] * sx, rect[3] * sy], dtype=np.float64)


@lru_cache(maxsize=4)
def _relay_room_bg(width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    cx = width * 0.5625
    cy = height * 0.458
    rx = max(1.0, width * 0.455)
    ry = max(1.0, height * 0.475)
    glow = np.exp(-(((xx - cx) / rx) ** 2) - (((yy - cy) / ry) ** 2))
    # BGR glow mirroring relay.py RGB [3, 14, 19] -> BGR [19, 14, 3]
    base = np.array(RELAY_DARK, dtype=np.float32)
    tint = np.array([19.0, 14.0, 3.0], dtype=np.float32)
    return np.clip(np.rint(base + glow[:, :, None] * tint), 0, 255).astype(np.uint8)


def _blend_bgr(a: tuple[int, int, int], b: tuple[int, int, int], u: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, u))
    return (
        int(round(a[0] * (1.0 - t) + b[0] * t)),
        int(round(a[1] * (1.0 - t) + b[1] * t)),
        int(round(a[2] * (1.0 - t) + b[2] * t)),
    )


def _draw_relay_network(
    img: np.ndarray,
    t: float,
    rects: Mapping[int, tuple[int, int, int, int]],
    frame_idx: int,
    fps: float,
    collision_pulse: float = 0.0,
) -> None:
    h, w = img.shape[:2]
    sx = w / 1920.0
    sy = h / 1080.0
    ox = int(round((47.0 - 105.0 * ease_smooth((t - 3.2) / 7.5)) * sx))
    oy = int(round((12.0 + 92.0 * ease_smooth((t - 6.8) / 6.5)) * sy))
    step_x = max(24, int(round(128.0 * sx)))
    step_y = max(24, int(round(96.0 * sy)))
    grid_col = (33, 27, 13)   # BGR
    cross_col = (86, 77, 49)  # BGR
    link_col = _blend_bgr((125, 111, 62), RELAY_HOT, 0.35 * collision_pulse)

    for x in range(ox, w, step_x):
        cv2.line(img, (x, 0), (x, h), grid_col, 1)
        for y in range(oy, h, step_y):
            cv2.drawMarker(img, (x, y), cross_col, cv2.MARKER_CROSS, max(3, int(round(5 * sx))), 1)

    for k, j in _RELAY_LINKS:
        if k not in rects or j not in rects:
            continue
        x, y, _rw, _rh = rects[k]
        X, Y, _jw, _jh = rects[j]
        mid = int(x + 0.57 * (X - x))
        turn = int(np.sign(X - x) * min(int(round(52 * sx)), abs(Y - y), abs(X - mid)))
        path = np.int32([
            (x, y),
            (mid, y),
            (mid + turn, y + int(abs(turn) * np.sign(Y - y))),
            (mid + turn, Y),
            (X, Y),
        ])
        cv2.polylines(img, [path], False, link_col, 1, cv2.LINE_AA)
        cv2.rectangle(img, (mid - 2, y - 2), (mid + 2, y + 2), RELAY_SLATE, -1)
        if k in (3, 6, 0, 7, 1, 4):
            delta = np.diff(path, axis=0)
            lengths = np.linalg.norm(delta, axis=1)
            total_len = float(lengths.sum())
            if total_len < 1.0:
                continue
            dist = ((t * 0.28 + 0.17 * k + 0.30 * j) % 1.0) * total_len
            is_cyan = (k % 2 == 1)
            tracer_col = _blend_bgr(RELAY_CYAN if is_cyan else RELAY_HOT, (240, 248, 255), 0.45 * collision_pulse)
            head_col = (240, 250, 255) if is_cyan else (120, 188, 255)
            for idx_seg, seg_len in enumerate(lengths):
                if seg_len < 1.0e-3:
                    continue
                if dist >= seg_len:
                    dist -= float(seg_len)
                    continue
                direction = delta[idx_seg] / seg_len
                p_head = path[idx_seg] + dist * direction
                p_tail = p_head - min(34.0 * sx, dist) * direction
                cv2.line(img, tuple(np.int32(p_tail)), tuple(np.int32(p_head)), tracer_col, 2, cv2.LINE_AA)
                cv2.circle(img, tuple(np.int32(p_head)), max(2, int(round(3 * sx))), head_col, -1, cv2.LINE_AA)
                break

    for k, (x, y, rw, rh) in rects.items():
        _name, no = DEFAULT_RELAY_CHANNELS[k][:2]
        left = x - rw // 2
        right = left + rw
        top = y - rh // 2
        bot = top + rh
        main = (k == 2)
        key = _blend_bgr(RELAY_HOT if main else RELAY_SLATE, RELAY_HOT, 0.55 * collision_pulse)
        sz = max(12, int(round((21 if main else 18) * sy)))
        tick_out = max(3, int(round(5 * sx)))
        tick_len = max(8, int(round(13 * sx)))
        for a, sgn_x in ((left, -1), (right, 1)):
            for b, sgn_y in ((top, -1), (bot, 1)):
                px_e = a + sgn_x * tick_out
                py_e = b + sgn_y * tick_out
                cv2.line(img, (px_e, py_e), (px_e - sgn_x * tick_len, py_e), key, 1)
                cv2.line(img, (px_e, py_e), (px_e, py_e - sgn_y * tick_len), key, 1)
        cv2.rectangle(img, (left + 2, top - int(round(25 * sy))), (left + 7, top - int(round(15 * sy))), key, -1)
        _blit_label(img, left + int(round(17 * sx)), top - int(round(27 * sy)), "CAM " + no, RELAY_ICE, sz)
        if not no.endswith("B"):
            fps_i = max(1, int(round(fps)))
            tc = f"00:{frame_idx // fps_i:02d}.{frame_idx % fps_i:02d}"
            tc_col = RELAY_ICE if main else (186, 176, 132)
            _blit_label(img, right - int(round(108 * sx)), top - int(round(26 * sy)), tc, tc_col, sz)
        if main:
            for xx in range(left + int(round(26 * sx)), right - int(round(20 * sx)), max(6, int(round(10 * sx)))):
                long_t = ((xx - left - int(round(26 * sx))) % max(24, int(round(80 * sx))) == 0)
                cv2.line(img, (xx, bot + 7), (xx, bot + (15 if long_t else 10)), RELAY_SLATE, 1)
            bar_half = int(round(41 * sx))
            cv2.line(img, (x - bar_half, bot + 9), (x + bar_half, bot + 9), RELAY_HOT, 2)
            cv2.line(img, (left - int(round(14 * sx)), y - int(round(13 * sy))), (left - int(round(14 * sx)), y + int(round(13 * sy))), RELAY_HOT, 2)


def _place_relay_tile(
    out: np.ndarray,
    src: np.ndarray,
    rect: tuple[float, float, float, float],
    anchor: float,
    is_detail: bool,
) -> None:
    x, y, rw, rh = rect
    if rw < 2.0 or rh < 2.0:
        return
    oh, ow = out.shape[:2]
    left, top = x - 0.5 * rw, y - 0.5 * rh
    right, bot = left + rw, top + rh
    l, r = max(0, int(math.floor(left))), min(ow, int(math.ceil(right)))
    u, v = max(0, int(math.floor(top))), min(oh, int(math.ceil(bot)))
    if r <= l or v <= u:
        return

    cur = src
    sh, sw = cur.shape[:2]
    z = min(sw / rw, sh / rh) * (0.63 if is_detail else 1.0)
    while z > 1.65 and sw > 16 and sh > 16:
        cur = cv2.resize(cur, (sw // 2, sh // 2), interpolation=cv2.INTER_AREA)
        sh, sw = cur.shape[:2]
        z *= 0.5

    px = (l - left + 0.5) * z - 0.5 + (sw - rw * z) * anchor
    py = (u - top + 0.5) * z - 0.5 + (sh - rh * z) * 0.5
    mat = np.float32([[z, 0.0, px], [0.0, z, py]])
    tile = cv2.warpAffine(
        cur, mat, (r - l, v - u),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Clean 5 px dark seam separating overlapping apertures
    seam = 5
    sl0, sr0 = max(0, l - seam), min(ow, r + seam)
    if u > 0:
        out[max(0, u - seam) : u, sl0:sr0] = RELAY_DARK
    if v < oh:
        out[v : min(oh, v + seam), sl0:sr0] = RELAY_DARK
    if l > 0:
        out[u:v, max(0, l - seam) : l] = RELAY_DARK
    if r < ow:
        out[u:v, r : min(ow, r + seam)] = RELAY_DARK

    under = out[u:v, l:r]
    th, tw = tile.shape[:2]
    for sl, amt in (
        ((slice(None), 0), left - l),
        ((slice(None), tw - 1), r - right),
        ((0, slice(None)), top - u),
        ((th - 1, slice(None)), v - bot),
    ):
        if amt > 0.0:
            a_c = min(1.0, float(amt))
            tile[sl] = np.clip(
                np.rint(tile[sl].astype(np.float32) * (1.0 - a_c) + under[sl].astype(np.float32) * a_c),
                0,
                255,
            ).astype(np.uint8)
    under[:] = tile


def relay_cue_events(duration_s: float = 15.0) -> list[tuple[float, float]]:
    """Return choreographed ``(time_s, stereo_pan)`` mechanical shutter & air-sweep cues."""
    base = [
        (1.52, 0.00),
        (2.40, 0.62),
        (3.32, -0.58),
        (4.32, 0.28),
        (5.12, -0.18),
        (6.40, 0.72),
        (8.52, -0.44),
        (10.60, 0.48),
        (12.60, 0.00),
    ]
    return [(t, p) for t, p in base if 0.0 <= t < duration_s]


def compose_relay_frame(
    feeds: Mapping[str, np.ndarray],
    frame_idx: int,
    n_frames: int,
    fps: float,
    *,
    collision_times: Sequence[float] = (),
    width: int = 1920,
    height: int = 1080,
) -> np.ndarray:
    """Compose one Codex Breath-Relay frame with 9 uncased parallax apertures in negative space."""
    t = frame_idx / float(fps)
    dur = n_frames / float(fps)
    if t <= 1.50 or t >= dur - 0.50:
        hero = feeds.get("hero")
        if hero is None:
            return _relay_room_bg(width, height).copy()
        if hero.shape[1] == width and hero.shape[0] == height:
            return hero.copy()
        return _crop_cover(hero, width, height)

    collision_pulse = 0.0
    for tc in collision_times:
        d = (t - float(tc)) / 0.14
        collision_pulse = max(collision_pulse, math.exp(-0.5 * d * d))

    rects_float: dict[int, tuple[float, float, float, float]] = {}
    rects_int: dict[int, tuple[int, int, int, int]] = {}
    margin = 35.0 * (width / 1920.0)
    for k, (name, *_rest) in enumerate(DEFAULT_RELAY_CHANNELS):
        rect = relay_channel_rect(k, t, width=width, height=height, duration_s=dur)
        rx, ry, rw, rh = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        rects_int[k] = (int(round(rx)), int(round(ry)), int(round(rw)), int(round(rh)))
        if (
            name not in feeds
            or rx + 0.5 * rw < -margin
            or rx - 0.5 * rw > width + margin
            or ry + 0.5 * rh < -margin
            or ry - 0.5 * rh > height + margin
        ):
            continue
        rects_float[k] = (rx, ry, rw, rh)

    img = _relay_room_bg(width, height).copy()
    _draw_relay_network(img, t, rects_int, frame_idx, fps, collision_pulse=collision_pulse)
    for k, rect_f in rects_float.items():
        name, no, *_mid, anchor = DEFAULT_RELAY_CHANNELS[k]
        _place_relay_tile(img, feeds[name], rect_f, anchor, no.endswith("B"))
    return img


# ==============================================================================
# Codex Breath-Intercept Darkroom Optical Contact-Print Collage (optic.cu / collage.py)
# ==============================================================================

# (feed_key, (t0, t1), (cx, cy, w, h) in 1920x1080, angle_deg, process, mechanical, rough, slide_px, seed)
_INTERCEPT_FRAGMENTS: tuple[
    tuple[str, tuple[float, float], tuple[float, float, float, float], float, int, bool, float, float, int],
    ...,
] = (
    # Beat 1 (1.55..4.40s): Acquisition — macro contact print + narrow silver-cyan emulsion strip
    ("macro",       (1.90, 4.45), (1380, 455, 650, 340), -5.0, 0, False, 0.92,  210.0,  7),
    ("macro",       (2.25, 4.25), (1440, 668, 520, 74),  -3.5, 1, True,  0.48, -240.0, 14),
    # Beat 2 (4.40..7.62s): Tension build — rider & macro strips + brief solarized negative flash
    ("rider",       (4.42, 7.60), (620, 645, 760, 370),   6.5, 0, False, 1.05, -220.0, 23),
    ("macro",       (5.15, 7.55), (1340, 365, 590, 270), -6.0, 1, True,  0.52,  185.0, 28),
    ("rider",       (6.05, 6.72), (1040, 560, 820, 160), -2.0, 2, True,  0.42,  290.0, 31),
    # Beat 3 (7.62..11.80s): Drop & climax — twist_sweep + floor + rider + hot amber exposure burn
    ("twist_sweep", (7.62, 11.75),(1275, 470, 740, 410), -4.5, 0, False, 0.95,  220.0, 41),
    ("floor",       (8.15, 11.40),(510, 720, 640, 290),   5.0, 1, True,  0.55, -200.0, 47),
    ("rider",       (8.85, 11.20),(980, 250, 540, 145),  -2.5, 4, False, 0.85,  195.0, 53),
    # Beat 4 (11.80..13.55s): Retreat back into full-bleed hero
    ("twist_sweep", (11.45, 13.45),(1360, 595, 560, 210), 3.0, 0, True,  0.45,  240.0, 64),
)

_INTERCEPT_SWEEPS: dict[int, tuple[float, float]] = {
    7:  (2.15, 4.10),
    23: (4.65, 6.95),
    28: (5.35, 7.45),
    41: (7.75, 10.60),
    64: (11.55, 13.20),
}


def intercept_burn_cues(duration_s: float = 15.0) -> list[tuple[float, float]]:
    """Return sorted ``(time_s, stereo_pan)`` darkroom exposure-burn shutter cues."""
    base = [
        (1.90,  0.52),
        (2.25,  0.60),
        (4.42, -0.45),
        (5.15,  0.42),
        (6.05,  0.08),
        (7.62,  0.00),
        (8.15, -0.58),
        (8.85,  0.05),
        (11.45, 0.50),
    ]
    return [(t, p) for t, p in base if 0.0 <= t < duration_s]


def _hash_stripe_1d(coords: np.ndarray, seed: float, freq: float) -> np.ndarray:
    idx = np.floor(coords / max(1.0, freq)).astype(np.int64) + int(round(seed * 131.0))
    h = (idx * np.int64(747796405) + np.int64(2891336453)) & np.int64(0xFFFFFFFF)
    h = (((h >> ((h >> 28) + 4)) ^ h) * np.int64(277803737)) & np.int64(0xFFFFFFFF)
    h = (h ^ (h >> 22)) & np.int64(0xFFFF)
    return (h.astype(np.float32) * (1.0 / 65535.0)) - 0.5


def _develop_darkroom(bgr_u8: np.ndarray, process: int) -> np.ndarray:
    """Apply darkroom contact-print processes matching optic.cu (BGR float32 -> uint8)."""
    f = bgr_u8.astype(np.float32) * (1.0 / 255.0)
    lum = 0.075 * f[:, :, 0] + 0.68 * f[:, :, 1] + 0.245 * f[:, :, 2]
    if process == 0:
        # Rich archival cinema color print: deep petrol shadows + warm highlights
        h_s = np.clip(lum * 1.32 - 0.13, 0.0, 1.0)
        sh = np.array([0.032, 0.029, 0.009], dtype=np.float32)
        mid = np.array([0.415, 0.464, 0.370], dtype=np.float32)
        hi = np.array([0.730, 1.027, 1.140], dtype=np.float32)
        base = sh + (mid - sh) * np.clip(h_s * 1.52, 0.0, 1.0)[..., None]
        w_hi = np.clip((lum - 0.36) / 0.59, 0.0, 1.0)
        w_hi = (w_hi * w_hi * (3.0 - 2.0 * w_hi))[..., None]
        base = base + (hi - base) * w_hi
        out = (base + (f - lum[..., None]) * 0.58) * 1.02
    elif process == 1:
        # High-contrast darkroom silver-cyan emulsion
        u = np.clip(1.73 * lum - 0.19, 0.0, 1.0)[..., None]
        lo = np.array([10.0 / 255.0, 9.0 / 255.0, 3.0 / 255.0], dtype=np.float32)
        hi = np.array([232.0 / 255.0, 252.0 / 255.0, 202.0 / 255.0], dtype=np.float32)
        out = lo + (hi - lo) * u
    elif process == 2:
        # Solarized inverted film negative
        u = np.clip((lum - 0.08) / 0.54, 0.0, 1.0)
        u = (u * u * (3.0 - 2.0 * u))[..., None]
        lo = np.array([185.0 / 255.0, 230.0 / 255.0, 241.0 / 255.0], dtype=np.float32)
        hi = np.array([12.0 / 255.0, 13.0 / 255.0, 10.0 / 255.0], dtype=np.float32)
        out = lo + (hi - lo) * u
    else:
        # Process 4: hot molten-amber exposure burn
        u = np.clip(lum * 2.15 - 0.24, 0.0, 1.0)[..., None]
        out = np.array([26.0 / 255.0, 121.0 / 255.0, 255.0 / 255.0], dtype=np.float32) * u
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def _composite_intercept_fragment(
    canvas: np.ndarray,
    src_bgr: np.ndarray,
    rect: tuple[float, float, float, float],
    angle_deg: float,
    process: int,
    mechanical: bool,
    rough: float,
    enter_u: float,
    depart_u: float,
    slide_px: float,
    seed: int,
    t: float,
    burn_pulse: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    oh, ow = canvas.shape[:2]
    cx, cy, fw, fh = rect
    cx += slide_px * (enter_u - 1.0 + depart_u)
    alpha_env = min(1.0, enter_u * 3.8, (1.0 - depart_u) * 3.8)
    if alpha_env < 0.02:
        return None

    # Local padded patch rotated onto canvas (fast & exact per-fragment darkroom mask).
    pad = 84
    pw = int(round(fw + 2 * pad))
    ph = int(round(fh + 2 * pad))
    if pw < 16 or ph < 16:
        return None
    rad = math.radians(angle_deg)
    cs, sn = math.cos(rad), math.sin(rad)
    # Bounding box in output coordinates
    corners = np.array([
        (-0.5 * pw, -0.5 * ph),
        ( 0.5 * pw, -0.5 * ph),
        ( 0.5 * pw,  0.5 * ph),
        (-0.5 * pw,  0.5 * ph),
    ], dtype=np.float32)
    rot_x = corners[:, 0] * cs - corners[:, 1] * sn + cx
    rot_y = corners[:, 0] * sn + corners[:, 1] * cs + cy
    x0 = max(0, int(math.floor(float(rot_x.min()))))
    x1 = min(ow, int(math.ceil(float(rot_x.max()))))
    y0 = max(0, int(math.floor(float(rot_y.min()))))
    y1 = min(oh, int(math.ceil(float(rot_y.max()))))
    rw, rh = x1 - x0, y1 - y0
    if rw < 4 or rh < 4:
        return None

    # Compute tear mask, distance field, shadow & border highlights at half-res (sharp 1080p fibers via warpAffine).
    hrw = max(2, rw // 2)
    hrh = max(2, rh // 2)
    xs = np.linspace(float(x0), float(x1 - 1), hrw, dtype=np.float32)
    ys = np.linspace(float(y0), float(y1 - 1), hrh, dtype=np.float32)
    yy_g, xx_g = np.meshgrid(ys, xs, indexing="ij")
    dx = xx_g - np.float32(cx)
    dy = yy_g - np.float32(cy)
    lx = cs * dx + sn * dy
    ly = -sn * dx + cs * dy

    # Torn / mechanically stepped strip edge displacement matching optic.cu
    if mechanical:
        torn = (
            96.0 * _hash_stripe_1d(ly, seed + 0.1, 129.0)
            + 34.0 * _hash_stripe_1d(ly, seed + 0.3, 32.0)
            + 7.0 * _hash_stripe_1d(ly, seed + 0.7, 5.0)
        )
        tooth = 42.0 * _hash_stripe_1d(lx, seed + 0.2, 184.0) + 15.0 * _hash_stripe_1d(lx, seed + 0.5, 45.0)
        tear_w = 0.025
    else:
        torn = (
            88.0 * _hash_stripe_1d(ly, seed + 0.1, 49.0)
            + 34.0 * _hash_stripe_1d(ly, seed + 0.4, 12.0)
            + 18.0 * _hash_stripe_1d(ly, seed + 0.8, 3.0)
        )
        tooth = 24.0 * _hash_stripe_1d(lx, seed + 0.2, 35.0) + 7.0 * _hash_stripe_1d(lx, seed + 0.6, 9.0)
        tear_w = 0.30

    rng_l = np.random.default_rng(seed * 997 + 13)
    coarse = rng_l.standard_normal((max(2, hrh // 6), max(2, hrw // 6))).astype(np.float32)
    broad = cv2.resize(cv2.GaussianBlur(coarse, (0, 0), 1.4), (hrw, hrh), interpolation=cv2.INTER_LINEAR)

    u_m = lx + rough * (torn + broad * (18.0 if mechanical else 44.0))
    v_m = ly + rough * (tooth + broad * (10.0 if mechanical else 24.0))
    clip_x = 0.5 * fw - np.abs(u_m)
    clip_y = 0.5 * fh - np.abs(v_m)
    corner = 0.76 * fw + 0.41 * fh - np.abs(1.26 * u_m + 0.86 * v_m)
    d = np.minimum(np.minimum(clip_x, clip_y), corner)

    a_norm = (lx / max(1.0, fw)) + 0.5 + rough * (torn * 0.0014 + broad * 0.12)
    gate = np.minimum(enter_u * 1.55 - 0.24 - a_norm, a_norm + 0.24 - depart_u * 1.55)
    d = np.minimum(d, gate * fw)

    # Soft offset contact shadow behind fragment (upsampled cleanly to full ROI)
    sh_h = np.clip((d - 10.0 + 58.0) / 70.0, 0.0, 1.0)
    sh_h = (sh_h * sh_h * (3.0 - 2.0 * sh_h)) * (0.56 * alpha_env)
    sh_full = cv2.resize(sh_h, (rw, rh), interpolation=cv2.INTER_LINEAR)
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    roi *= (1.0 - sh_full[..., None])

    if not np.any(d > -20.0):
        canvas[y0:y1, x0:x1] = np.clip(np.rint(roi), 0, 255).astype(np.uint8)
        return None

    # Full-resolution warpAffine preserves razor-sharp fiber detail
    dev_src = _develop_darkroom(_crop_cover(src_bgr, int(round(fw)), int(round(fh))), process)
    dh, dw = dev_src.shape[:2]
    tx_inv = cs * (x0 - cx) + sn * (y0 - cy) + 0.5 * dw
    ty_inv = -sn * (x0 - cx) + cs * (y0 - cy) + 0.5 * dh
    inv_mat = np.float32([[cs, sn, tx_inv], [-sn, cs, ty_inv]])
    ink = cv2.warpAffine(
        dev_src, inv_mat, (rw, rh),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)

    # Torn-border optical amber scratch / exposure fringe + optional flying-spot scanline sweep at half-res
    edge_soft = np.clip((2.4 - np.abs(d)) / 2.2, 0.0, 1.0)
    fringe = np.clip((0.055 - np.abs(gate)) / 0.055, 0.0, 1.0) * (0.40 + 0.60 * burn_pulse)
    scratch = edge_soft * np.clip(broad + 0.22, 0.0, 1.0)
    hi_h = np.array([36.0, 90.0, 175.0], dtype=np.float32) * (0.68 * scratch + 0.75 * fringe)[..., None]
    if mechanical and process != 3:
        hi_h += np.array([156.0, 176.0, 142.0], dtype=np.float32) * (0.55 * edge_soft)[..., None]

    if seed in _INTERCEPT_SWEEPS:
        sa, sb = _INTERCEPT_SWEEPS[seed]
        if sa < t < sb:
            sw_u = ease_smooth((t - sa) / max(1.0e-4, sb - sa))
            dscan = (lx / max(1.0, fw) + 0.05 * (ly / max(1.0, fh)) + 0.58 - sw_u * 1.16) * fw
            band = np.exp(-np.abs(dscan) * 0.032)
            ink_h = cv2.resize(ink.astype(np.uint8), (hrw, hrh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(ink_h, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_hi = np.clip(np.hypot(gx, gy) * 1.85, 0.0, 1.0) * band
            grid = 0.78 + 0.22 * np.cos(yy_g * 1.57)
            hi_h += np.array([18.0, 92.0, 255.0], dtype=np.float32) * (edge_hi * grid * 0.85 + 0.10 * band)[..., None]
            line_core = np.clip((2.4 - np.abs(dscan)) / 2.2, 0.0, 1.0)
            hi_h += np.array([74.0, 168.0, 255.0], dtype=np.float32) * (line_core * 0.58)[..., None]

    ink += cv2.resize(hi_h, (rw, rh), interpolation=cv2.INTER_LINEAR)

    cov_h = np.clip((d + 2.0 + 18.0 * tear_w) / max(1.0, 3.2 + 34.0 * tear_w), 0.0, 1.0)
    alpha_h = (cov_h * cov_h * (3.0 - 2.0 * cov_h)) * alpha_env
    alpha = cv2.resize(alpha_h, (rw, rh), interpolation=cv2.INTER_LINEAR)
    out = roi * (1.0 - alpha[..., None]) + np.clip(ink, 0.0, 255.0) * alpha[..., None]
    canvas[y0:y1, x0:x1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)

    p_a = (int(round(cx - cs * 0.36 * fw + sn * 0.36 * fh)), int(round(cy - sn * 0.36 * fw - cs * 0.36 * fh)))
    p_b = (int(round(cx + cs * 0.36 * fw - sn * 0.36 * fh)), int(round(cy + sn * 0.36 * fw + cs * 0.36 * fh)))
    return (p_a, p_b)


def compose_intercept_frame(
    feeds: Mapping[str, np.ndarray],
    frame_idx: int,
    n_frames: int,
    fps: float,
    *,
    amber_xy: tuple[float, float] | None = None,
    burn_times: Sequence[float] = (),
    width: int = 1920,
    height: int = 1080,
) -> np.ndarray:
    """Compose one full-bleed Codex Breath-Intercept frame with torn darkroom contact prints."""
    t = frame_idx / float(fps)
    dur = n_frames / float(fps)
    hero = feeds.get("hero")
    if hero is None:
        return np.full((height, width, 3), BG_DARK, dtype=np.uint8)
    base = hero if (hero.shape[1] == width and hero.shape[0] == height) else _crop_cover(hero, width, height)
    if t <= 1.55 or t >= dur - 1.35:
        return base.copy()

    sx = width / 1920.0
    sy = height / 1080.0
    burn_pulse = 0.0
    for tb in burn_times:
        dist = (t - float(tb)) / 0.14
        burn_pulse = max(burn_pulse, math.exp(-0.5 * dist * dist))

    # Subtle dynamic optical zoom pivoted near sculpture center
    zoom = 1.0 + 0.05 * window_envelope(t, 1.55, 3.0, dur - 3.2, dur - 1.35) + 0.045 * burn_pulse
    if zoom > 1.002:
        piv_x, piv_y = 0.48 * width, 0.50 * height
        mat = np.float32([
            [zoom, 0.0, piv_x * (1.0 - zoom)],
            [0.0, zoom, piv_y * (1.0 - zoom)],
        ])
        canvas = cv2.warpAffine(base, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        canvas = base.copy()

    # Fast darkroom darken base (preserves amber/cyan richness without a full-1080p float32 pass)
    obs = 0.34 * window_envelope(t, 1.55, 2.8, dur - 3.0, dur - 1.35)
    if obs > 0.01:
        canvas = cv2.convertScaleAbs(canvas, alpha=1.0 - 0.24 * obs, beta=0)

    # Composite active torn/stepped darkroom contact-print fragments
    anchors: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for feed_key, (t0, t1), box, ang, proc, mech, rough, slide_px, seed in _INTERCEPT_FRAGMENTS:
        if not (t0 < t < t1) or feed_key not in feeds:
            continue
        fade_in = ease_smooth((t - t0) / 0.36)
        fade_out = ease_smooth((t - (t1 - 0.34)) / 0.34)
        scaled_box = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
        res = _composite_intercept_fragment(
            canvas, feeds[feed_key], scaled_box, ang, proc, mech, rough,
            fade_in, fade_out, slide_px * sx, seed, t, burn_pulse,
        )
        if res is not None:
            anchors.append(res)

    # Hairline registration links between active fragments + live amber-crest reticle
    ink_alpha = window_envelope(t, 1.60, 2.25, dur - 2.20, dur - 1.40)
    if ink_alpha > 0.04:
        ov = canvas.copy()
        for idx_a in range(1, len(anchors)):
            p0 = anchors[idx_a - 1][0]
            p1 = anchors[idx_a][1]
            cv2.line(ov, p0, p1, CREAM, 1, cv2.LINE_AA)
            prog = (t * 0.65 + 0.27 * idx_a) % 1.0
            hx = int(round(p0[0] + (p1[0] - p0[0]) * prog))
            hy = int(round(p0[1] + (p1[1] - p0[1]) * prog))
            tx = int(round(p0[0] + (p1[0] - p0[0]) * max(0.0, prog - 0.08)))
            ty = int(round(p0[1] + (p1[1] - p0[1]) * max(0.0, prog - 0.08)))
            cv2.line(ov, (tx, ty), (hx, hy), AMBER, 2, cv2.LINE_AA)

        for pa, pb in anchors:
            cv2.drawMarker(ov, pa, CYAN, cv2.MARKER_CROSS, max(8, int(round(12 * sx))), 1, cv2.LINE_AA)
            cv2.drawMarker(ov, pb, AMBER, cv2.MARKER_CROSS, max(7, int(round(10 * sx))), 1, cv2.LINE_AA)

        # Live projected 3D-to-2D reticle tracking the molten-amber wave crest during acquisition/build
        if amber_xy is not None and 1.60 < t < 11.80:
            ax_i = int(round(max(80 * sx, min(width - 180 * sx, amber_xy[0]))))
            ay_i = int(round(max(80 * sy, min(height - 80 * sy, amber_xy[1]))))
            rad = int(round((34 + 14 * burn_pulse) * sx))
            arm = max(8, int(round(rad * 0.36)))
            for sgn_x in (-1, 1):
                for sgn_y in (-1, 1):
                    vx, vy = ax_i + sgn_x * rad, ay_i + sgn_y * rad
                    cv2.line(ov, (vx, vy), (vx - sgn_x * arm, vy), AMBER, 2, cv2.LINE_AA)
                    cv2.line(ov, (vx, vy), (vx, vy - sgn_y * arm), AMBER, 2, cv2.LINE_AA)
            cv2.drawMarker(ov, (ax_i, ay_i), AMBER, cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
            lx1, ly1 = ax_i + int(round(rad + 36 * sx)), ay_i - int(round(rad + 28 * sy))
            cv2.line(ov, (ax_i + rad, ay_i - rad), (lx1, ly1), AMBER, 1, cv2.LINE_AA)
            cv2.line(ov, (lx1, ly1), (lx1 + int(round(94 * sx)), ly1), AMBER, 1, cv2.LINE_AA)
            _blit_label(ov, lx1 + 4, ly1 - 22, f"02  {frame_idx:04d}", CREAM, max(12, int(round(16 * sy))))

        # Tiny frame-address tick strip bottom-right (strictly minimal darkroom mark)
        tx_b, ty_b = int(round(width - 210 * sx)), int(round(height - 54 * sy))
        cv2.line(ov, (tx_b, ty_b), (tx_b + int(round(96 * sx)), ty_b), CREAM, 1, cv2.LINE_AA)
        for k_t in range(9):
            ux = tx_b + int(round(k_t * 12 * sx))
            cv2.line(ov, (ux, ty_b), (ux, ty_b - (9 if k_t % 4 == 0 else 4)), CREAM, 1, cv2.LINE_AA)
        _blit_label(ov, tx_b + int(round(108 * sx)), ty_b - 12, f"4PI {frame_idx:04d}", CREAM, max(11, int(round(15 * sy))))

        blend_a = min(0.88, ink_alpha * 0.85)
        canvas = cv2.addWeighted(ov, blend_a, canvas, 1.0 - blend_a, 0.0)

    return canvas


def encode_muxed_video(
    frames_iter,
    audio_wav: Path,
    out_mp4: Path,
    width: int,
    height: int,
    fps: int,
    crf: int = 16,
) -> None:
    """Stream BGR uint8 frames into ffmpeg H.264 bt709 + 256k AAC stereo MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-i", str(audio_wav),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-crf", str(crf), "-preset", "fast",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "256k",
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for bgr in frames_iter:
        proc.stdin.write(np.ascontiguousarray(bgr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg encode/mux failed for {out_mp4}")
