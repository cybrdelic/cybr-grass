"""Codex-architecture motion design, PCHIP speed ramping, cinema halation & editorial compositor.

Adapts the Breath-Focus multi-aperture layout and optical finishing passes from
first-light/kino: 24 px dark architectural gutters, Cascadia Mono margin telemetry,
live projected 4*pi wave-phase vernier ruler, monotonic PCHIP time ramping, and
linear-light optical halation with subtle horizontal anamorphic star glare.
"""

from __future__ import annotations

import subprocess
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

# Choreographed Breath-Focus pane windows: (t_open, t_settle, t_release, t_close, side, top_key, bot_key)
DEFAULT_FOCUS_PAIRS: tuple[tuple[float, float, float, float, int, str, str], ...] = (
    (2.40, 3.25, 5.15, 5.90, 1, "twist", "clay"),
    (6.10, 6.95, 8.65, 9.40, -1, "macro", "floor"),
    (9.60, 10.45, 11.75, 12.50, 1, "twist", "macro"),
)

CHANNEL_LABELS = {
    "orbit": "01  ORBIT",
    "twist": "02  TWIST NECK",
    "macro": "03  OPTIC MACRO",
    "floor": "04  FLOOR REFLECT",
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

    # Tight optical bloom at 1/2 res; wide warm halation & anamorphic streak at 1/4 res.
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

    # Draw crisp anti-aliased Swiss/scientific margin telemetry strictly OUTSIDE image apertures.
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f_sm = font_sm if font_sm is not None else _load_mono_font(max(12, int(round(19 * h / 1080.0))))
    f_xs = font_xs if font_xs is not None else _load_mono_font(max(10, int(round(14 * h / 1080.0))))

    def col(bgr_t: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
        return (bgr_t[2], bgr_t[1], bgr_t[0], int(round(max(0.0, min(1.0, alpha)) * 255.0)))

    # Corner amber L-brackets on primary aperture
    for cx, sgn_x in ((left, 1), (right, -1)):
        for cy, sgn_y in ((y0, 1), (y1, -1)):
            bx, by = cx - 6 * sgn_x, cy - 6 * sgn_y
            draw.line([(bx, by), (bx + 24 * sgn_x, by)], fill=col(AMBER, 0.96 * marks), width=2)
            draw.line([(bx, by), (bx, by + 12 * sgn_y)], fill=col(AMBER, 0.96 * marks), width=2)

    # Top header margin: channel label, playhead scrub bar, 24 fps timecode
    draw.text((left + 20, y0 - 38), CHANNEL_LABELS["orbit"], font=f_sm, fill=col(CREAM, 0.95 * marks))
    tc = f"00:{int(t):02d}:{int(round((t - int(t)) * fps)) % int(fps):02d}"
    draw.text((right - 134, y0 - 38), tc, font=f_sm, fill=col(CREAM, 0.95 * marks))
    bar_x0, bar_x1, bar_y = left + 165, right - 160, y0 - 26
    if bar_x1 > bar_x0 + 40:
        draw.line([(bar_x0, bar_y), (bar_x1, bar_y)], fill=col(CREAM, 0.28 * marks), width=1)
        px_play = bar_x0 + (bar_x1 - bar_x0) * (t / max(1.0e-3, dur))
        draw.line([(px_play - 16, bar_y), (px_play + 16, bar_y)], fill=col(AMBER, marks), width=3)

    # Bottom margin: spec readout + live projected 4*pi wave-phase vernier ruler
    draw.text((left + 20, y1 + 18), f"{spec_label}  ·  {speed_mult:.2f}x", font=f_xs, fill=col(CREAM, 0.72 * marks))
    center_x = 0.5 * (left + right)
    ruler_half = min(145.0, max(60.0, 0.22 * main_w))
    ry = y1 + 28
    draw.line([(center_x - ruler_half, ry), (center_x + ruler_half, ry)], fill=col(CREAM, 0.45 * marks), width=1)
    for k in range(-10, 11):
        tx = center_x + ruler_half * (k / 10.0)
        tick_h = 10 if k % 5 == 0 else 5
        draw.line([(tx, ry), (tx, ry - tick_h)], fill=col(CREAM, 0.72 * marks), width=1)
    # Amber and cryo-cyan projected crest needles
    ax = center_x + ruler_half * max(-1.0, min(1.0, amber_pan))
    cx_n = center_x + ruler_half * max(-1.0, min(1.0, cyan_pan))
    draw.line([(ax, ry + 7), (ax, ry - 12)], fill=col(AMBER, marks), width=3)
    draw.line([(cx_n, ry + 7), (cx_n, ry - 12)], fill=col(CYAN, marks), width=3)
    phase_deg = int(round((sim_t * (360.0 / 7.5)) % 720.0))
    draw.text((center_x + ruler_half + 16, y1 + 18), f"4PI {phase_deg:03d} DEG", font=f_xs, fill=col(AMBER, 0.90 * marks))

    # Secondary aperture column labels & gutter registration hairline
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
