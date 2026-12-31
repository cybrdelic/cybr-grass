"""Codex-architecture tactile acoustic & physics-locked stereo sound engine.

Mirrors the signal-processing, foley, and spatial mixing conventions from
first-light/kino (equal-power continuous stereo panning, millisecond-locked
resample_poly transient placement, broadband air gusts, brittle optical-fiber
micro-crackles, damped sub-pressure impacts, dual-contact mechanical shutters,
and cross-channel studio early reflections). Zero additive sine chords, FM
choirs, or arpeggio pings.

Works 100% standalone using NumPy/SciPy, and auto-detects drop-in 48 kHz stereo
stems via ``stems_dir`` — supporting both the Codex ferro stem pack
(``eclipse.wav``, ``orbital.wav``, ``strain.wav``, ``interference.wav``,
``hunt.wav``, ``oil.wav``, ``serum.wav``, ``peel.wav``) and legacy
``bed.wav`` / ``shimmer.wav`` stems.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

RATE = 48000


def db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def filter_band(
    x: np.ndarray,
    cutoff: float | Sequence[float],
    kind: str = "highpass",
    order: int = 2,
    rate: int = RATE,
) -> np.ndarray:
    nyq = 0.49 * float(rate)
    if isinstance(cutoff, Sequence) and not isinstance(cutoff, (str, bytes)):
        lo = max(12.0, min(float(cutoff[0]), nyq * 0.90))
        hi = max(lo + 8.0, min(float(cutoff[1]), nyq))
        wn: float | list[float] = [lo, hi]
    else:
        wn = max(12.0, min(float(cutoff), nyq))
    sos = butter(order, wn, btype=kind, fs=rate, output="sos")
    return sosfilt(sos, x, axis=0)


def _normalized(x: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(x)))
    return x / max(1.0e-6, peak)


def _unit_std(x: np.ndarray) -> np.ndarray:
    std = float(np.std(x))
    return x / max(1.0e-8, std)


def _smooth_edge(n: int, fade_s: float, rate: int = RATE) -> np.ndarray:
    idx = np.arange(n, dtype=np.float64)
    ramp = max(1.0, fade_s * rate)
    u = np.clip(np.minimum(idx, n - 1 - idx) / ramp, 0.0, 1.0)
    return (np.sin(u * (0.5 * np.pi)) ** 2).astype(np.float64)


def equal_power_pan(x: np.ndarray, pan: float | np.ndarray) -> np.ndarray:
    """Equal-power stereo panner supporting mono (N,) or stereo (N, 2) inputs."""
    arr = np.asarray(x, dtype=np.float64)
    p = np.clip(np.broadcast_to(np.asarray(pan, dtype=np.float64), (len(arr),)), -1.0, 1.0)
    if arr.ndim == 1:
        theta = (p + 1.0) * (0.25 * np.pi)
        return np.stack([arr * np.cos(theta), arr * np.sin(theta)], axis=1)
    if arr.ndim == 2 and arr.shape[1] == 2:
        gains = np.sqrt(np.stack([1.0 - p, 1.0 + p], axis=1))
        return arr * gains
    raise ValueError(f"Unsupported audio shape for panning: {arr.shape}")


def _bp_noise(rng: np.random.Generator, n: int, lo: float, hi: float, rate: int = RATE) -> np.ndarray:
    if n <= 8:
        return np.zeros(max(0, n), dtype=np.float64)
    raw = rng.standard_normal(n)
    filtered = filter_band(raw, [lo, hi], kind="bandpass", order=3, rate=rate)
    return _unit_std(filtered)


def _add_gust(
    bus: np.ndarray,
    rng: np.random.Generator,
    t_center: float,
    rise_s: float,
    fall_s: float,
    lo_hz: float,
    hi_hz: float,
    gain: float,
    pan: float = 0.0,
    dpan: float = 0.0,
    rate: int = RATE,
) -> None:
    """Asymmetric Gaussian-enveloped bandpass air-rush with dynamic stereo sweep."""
    n_seg = max(16, int(round((rise_s + fall_s) * rate)))
    a = np.arange(n_seg, dtype=np.float64) / rate - rise_s
    width = np.where(a < 0.0, max(1.0e-3, rise_s), max(1.0e-3, fall_s))
    env = np.exp(-4.6 * (a / width) ** 2)
    sig = gain * env * _bp_noise(rng, n_seg, lo_hz, hi_hz, rate=rate)
    p_curve = np.clip(pan + dpan * np.tanh(4.0 * a / max(1.0e-3, rise_s + fall_s)), -0.95, 0.95)
    start = int(round((t_center - rise_s) * rate))
    lo = max(0, -start)
    hi = min(n_seg, len(bus) - start)
    if hi > lo:
        bus[start + lo : start + hi] += equal_power_pan(sig[lo:hi], p_curve[lo:hi])


def _add_fiber_rustle(
    bus: np.ndarray,
    rng: np.random.Generator,
    start_s: float,
    dur_s: float,
    gain: float,
    pan: float,
    sharp: bool,
    rate: int = RATE,
) -> None:
    """Brittle glass-fiber micro-crackle (sharp=True) or soft filament brush."""
    n_seg = max(12, int(round(dur_s * rate)))
    s = np.arange(n_seg, dtype=np.float64) / float(n_seg)
    raw = rng.standard_normal(n_seg)
    if sharp:
        tex = np.diff(raw, prepend=0.0) * 0.56
        tex = filter_band(tex, [2200.0, min(11500.0, 0.44 * rate)], kind="bandpass", order=2, rate=rate)
        env = (1.0 - np.exp(-s * 830.0)) * np.exp(-6.7 * s)
    else:
        tex = (raw + np.roll(raw, 1) + np.roll(raw, 2)) * (0.53 / 1.7)
        tex = filter_band(tex, [620.0, 4200.0], kind="bandpass", order=2, rate=rate)
        env = (1.0 - np.exp(-s * 84.0)) * np.exp(-6.2 * s)
    sig = _unit_std(tex) * env * gain
    idx0 = int(round(start_s * rate))
    lo = max(0, -idx0)
    hi = min(n_seg, len(bus) - idx0)
    if hi > lo:
        bus[idx0 + lo : idx0 + hi] += equal_power_pan(sig[lo:hi], float(np.clip(pan, -0.95, 0.95)))


def _add_pressure_hit(
    bus: np.ndarray,
    rng: np.random.Generator,
    at_s: float,
    gain: float,
    pan: float = 0.0,
    f0: float = 39.0,
    rate: int = RATE,
) -> None:
    """Punchy 0.45 s physical sub-pressure impact (damped thud + low broadband air)."""
    n_seg = max(16, int(round(0.45 * rate)))
    q = np.arange(n_seg, dtype=np.float64) / rate
    body = np.sin(2.0 * np.pi * (f0 * q + 2.8 * (1.0 - np.exp(-36.0 * q))))
    air = _bp_noise(rng, n_seg, 36.0, 118.0, rate=rate)
    env = np.exp(-8.4 * q) * (1.0 - np.exp(-210.0 * q))
    sig = _normalized(0.85 * body + 0.35 * air) * env * gain
    idx0 = int(round(at_s * rate))
    lo = max(0, -idx0)
    hi = min(n_seg, len(bus) - idx0)
    if hi > lo:
        bus[idx0 + lo : idx0 + hi] += equal_power_pan(sig[lo:hi], float(np.clip(pan, -0.95, 0.95)))


def place_transient_cue(
    bus: np.ndarray,
    src: np.ndarray,
    start_s: float,
    end_s: float,
    mark_s: float,
    hit_s: float,
    speed: float,
    gain_db: float,
    pan: float = 0.0,
    lowpass_hz: float = 8500.0,
    fade_s: float = 0.017,
    rate: int = RATE,
) -> int:
    """Place a clip onto ``bus`` so its marked transient ``mark_s`` lands precisely at ``hit_s``."""
    a = max(0, int(round(start_s * rate)))
    b = min(len(src), int(round(end_s * rate)))
    if b <= a + 4:
        return int(round(hit_s * rate))
    seg = np.asarray(src[a:b], dtype=np.float64)
    offset_s = mark_s - (a / rate)
    if speed < 0.0:
        seg = seg[::-1]
        offset_s = (b / rate) - mark_s
    spd = max(0.25, abs(speed))
    part = resample_poly(seg, 100, max(1, int(round(spd * 100.0))), axis=0)
    shift = int(round((hit_s - offset_s / spd) * rate))
    trim = max(0, -shift)
    first = max(0, shift)
    avail = len(bus) - first
    if avail <= 0 or trim >= len(part):
        return int(round(hit_s * rate))
    part = part[trim : trim + avail]
    if lowpass_hz < 0.45 * rate:
        part = filter_band(part, lowpass_hz, kind="lowpass", rate=rate)
    env = _smooth_edge(len(part), fade_s, rate=rate)
    if part.ndim == 2:
        part = part * env[:, None]
    else:
        part = part * env
    part = _normalized(part) * db_to_gain(gain_db)
    bus[first : first + len(part)] += equal_power_pan(part, pan)
    return int(round(hit_s * rate))


def synthesize_shutter_tick(rate: int = RATE, rng: np.random.Generator | None = None) -> np.ndarray:
    """Dual-contact mechanical camera aperture shutter tick with subtle spring ring."""
    gen = rng if rng is not None else np.random.default_rng(742)
    out = np.zeros(int(round(0.145 * rate)), dtype=np.float64)
    for j in range(2):
        n_seg = int(round(0.102 * rate))
        s = np.arange(n_seg, dtype=np.float64) / rate
        env = np.exp(-s * (147.0 if j else 236.0)) * (1.0 - np.exp(-s * 4800.0))
        hi = filter_band(gen.standard_normal(n_seg), [1900.0 if j else 830.0, 7810.0], kind="bandpass", order=3, rate=rate)
        spring = filter_band(gen.standard_normal(n_seg), [390.0, 520.0], kind="bandpass", order=3, rate=rate)
        snap = (0.56 * _normalized(hi) + 0.41 * _normalized(spring)) * env * (0.62 if j else 1.0)
        off = int(round(0.041 * j * rate))
        out[off : off + n_seg] += snap
    return _normalized(out)


def synthesize_sub_thud(
    rate: int = RATE,
    f0: float = 36.0,
    dur: float = 0.92,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Damped electromagnetic sub-pressure transient with downward frequency sweep."""
    gen = rng if rng is not None else np.random.default_rng(911)
    n = max(16, int(round(dur * rate)))
    t = np.arange(n, dtype=np.float64) / rate
    body = np.sin(2.0 * np.pi * (f0 * t + 3.4 * (1.0 - np.exp(-29.0 * t))))
    air = filter_band(gen.standard_normal(n), [38.0, 128.0], kind="bandpass", order=3, rate=rate)
    sig = np.exp(-5.8 * t) * (1.0 - np.exp(-240.0 * t)) * (body + 0.24 * _normalized(air))
    return _normalized(sig)


def apply_gallery_reverb(dry: np.ndarray, rate: int = RATE) -> np.ndarray:
    """8-tap cross-channel early reflections + subtle dark rotunda hall tail."""
    wet = np.zeros_like(dry, dtype=np.float64)
    taps = (
        (17, -23.0, True),
        (31, -26.0, False),
        (47, -27.5, True),
        (69, -31.0, False),
        (98, -33.5, True),
        (131, -35.5, False),
        (163, -38.0, True),
        (191, -40.5, False),
    )
    filtered = filter_band(dry, 3100.0, kind="lowpass", rate=rate)
    for ms, gain_db, swap in taps:
        k = int(round(rate * ms / 1000.0))
        if k <= 0 or k >= len(dry):
            continue
        src = filtered[:-k, ::-1] if swap else filtered[:-k]
        wet[k:] += db_to_gain(gain_db) * src
    tail = filter_band(wet, 2400.0, kind="lowpass", rate=rate)
    for ms, gain_db in ((257, -12.5), (373, -16.0)):
        k = int(round(rate * ms / 1000.0))
        if 0 < k < len(dry):
            wet[k:] += db_to_gain(gain_db) * tail[:-k, ::-1]
    return dry + wet


def master_audio(
    mix: np.ndarray,
    target_rms_db: float = -17.5,
    peak_ceiling_db: float = -2.5,
    fade_in_s: float = 0.20,
    fade_out_s: float = 0.42,
    rate: int = RATE,
) -> np.ndarray:
    """Apply DC removal, subtle analog glue, fades, RMS targeting, and peak protection."""
    arr = np.asarray(mix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo audio (N, 2), got {arr.shape}")
    out = filter_band(arr, 32.0, kind="highpass", order=2, rate=rate)
    # Normalize before gentle tanh saturation so glue stays consistent while preserving transient punch.
    pre_rms = float(np.sqrt(np.mean(out * out)))
    if pre_rms > 1.0e-7:
        out = out * (0.14 / pre_rms)
    out = np.tanh(1.15 * out)
    n = len(out)
    t = np.arange(n, dtype=np.float64) / rate
    f_in = np.clip(t / max(1.0e-3, fade_in_s), 0.0, 1.0)
    f_out = np.clip((n / rate - t) / max(1.0e-3, fade_out_s), 0.0, 1.0)
    win = np.sin(np.minimum(f_in, f_out) * (0.5 * np.pi)) ** 2
    out *= win[:, None]
    rms = float(np.sqrt(np.mean(out * out)))
    peak = float(np.max(np.abs(out)))
    if rms > 1.0e-7 and peak > 1.0e-7:
        gain = min(db_to_gain(target_rms_db) / rms, db_to_gain(peak_ceiling_db) / peak)
        out *= gain
    if not np.isfinite(out).all():
        raise RuntimeError("Audio master contains non-finite values")
    return out


def _loop_crossfade_stem(stem: np.ndarray, n_samples: int, xfade_s: float = 0.45, rate: int = RATE) -> np.ndarray:
    """Seamlessly tile a stereo stem to ``n_samples`` using equal-power crossfades."""
    src = np.asarray(stem, dtype=np.float64)
    if len(src) >= n_samples:
        return src[:n_samples].copy()
    xf = max(16, min(int(round(xfade_s * rate)), len(src) // 3))
    out = src.copy()
    u = np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float64)
    fade_out = np.cos(u)[:, None]
    fade_in = np.sin(u)[:, None]
    while len(out) < n_samples:
        head = out[-xf:] * fade_out + src[:xf] * fade_in
        out = np.concatenate([out[:-xf], head, src[xf:]], axis=0)
    return out[:n_samples]


def _load_raw_stem(path: Path, rate: int = RATE) -> np.ndarray | None:
    if not path.is_file():
        return None
    sr, data = wavfile.read(path)
    arr = data.astype(np.float64)
    if data.dtype == np.int16:
        arr /= 32768.0
    elif data.dtype == np.int32:
        arr /= 2147483648.0
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    if sr != rate:
        arr = resample_poly(arr, rate, sr, axis=0)
    return _normalized(filter_band(arr, 32.0, kind="highpass", order=2, rate=rate))


def _load_optional_stem(path: Path, n_samples: int, rate: int = RATE) -> np.ndarray | None:
    raw = _load_raw_stem(path, rate=rate)
    if raw is None:
        return None
    return _loop_crossfade_stem(raw, n_samples, xfade_s=0.45, rate=rate)


def _resample_curve(values: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray, default: float = 0.0) -> np.ndarray:
    if len(values) == 0 or len(t_src) == 0:
        return np.full_like(t_dst, default, dtype=np.float64)
    return np.interp(t_dst, t_src, np.asarray(values, dtype=np.float64))


def _find_peak_time_s(stem: np.ndarray, start_s: float, end_s: float, rate: int = RATE) -> float:
    a = max(0, int(round(start_s * rate)))
    b = min(len(stem), int(round(end_s * rate)))
    if b <= a + 4:
        return start_s
    env = np.sqrt(np.mean(stem[a:b] ** 2, axis=1))
    return (a + int(np.argmax(env))) / float(rate)


def synthesize_mobius_soundtrack(
    telemetry: Mapping[str, np.ndarray | Sequence[float]],
    duration_s: float,
    out_wav: Path | str,
    *,
    pane_cues: Sequence[tuple[float, float]] = (),
    cut_times: Sequence[float] = (),
    whoosh_cues: Sequence[tuple[float, float, float]] = (),
    stems_dir: Path | None = None,
    seed: int = 8401,
    rate: int = RATE,
) -> dict[str, float | int | str]:
    """Compose and master a 48 kHz tactile stereo soundtrack locked to Mobius telemetry."""
    rng = np.random.default_rng(seed)
    n = max(rate // 4, int(round(duration_s * rate)))
    t = np.arange(n, dtype=np.float64) / rate

    n_tel = len(telemetry["bend_energy"]) if "bend_energy" in telemetry else 0
    t_tel = np.linspace(0.0, duration_s, max(1, n_tel), endpoint=False, dtype=np.float64)
    bend = _resample_curve(np.asarray(telemetry.get("bend_energy", [0.5])), t_tel, t, 0.5)
    bend_norm = np.clip(bend / max(1.0e-6, float(np.percentile(bend, 95))), 0.0, 1.4)
    speed = _resample_curve(np.asarray(telemetry.get("tip_speed", [0.4])), t_tel, t, 0.4)
    speed_norm = np.clip(speed / max(1.0e-6, float(np.percentile(speed, 95))), 0.0, 1.5)
    amber_pan = np.clip(_resample_curve(np.asarray(telemetry.get("amber_pan", [0.0])), t_tel, t, 0.0), -0.88, 0.88)
    cyan_pan = np.clip(_resample_curve(np.asarray(telemetry.get("cyan_pan", [0.0])), t_tel, t, 0.0), -0.88, 0.88)
    amber_dist = _resample_curve(np.asarray(telemetry.get("amber_dist", [6.0])), t_tel, t, 6.0)
    cyan_dist = _resample_curve(np.asarray(telemetry.get("cyan_dist", [6.0])), t_tel, t, 6.0)
    collisions = [float(x) for x in telemetry.get("collision_times", []) if 0.0 <= float(x) < duration_s]
    cuts = [float(x) for x in cut_times if 0.0 <= float(x) < duration_s]

    mix = np.zeros((n, 2), dtype=np.float64)

    # Detect Codex ferro stem pack vs legacy bed/shimmer vs standalone procedural tactile synthesis.
    stem_root = Path(stems_dir) if stems_dir else None
    ferro_names = ("eclipse", "orbital", "strain", "interference", "hunt", "oil", "serum", "peel")
    ferro_raw: dict[str, np.ndarray] = {}
    if stem_root is not None and stem_root.is_dir():
        for name in ferro_names:
            loaded = _load_raw_stem(stem_root / f"{name}.wav", rate=rate)
            if loaded is not None:
                ferro_raw[name] = loaded

    use_ferro = len(ferro_raw) >= 4 and "eclipse" in ferro_raw
    mode = "ferro_stems" if use_ferro else "procedural_tactile"

    if use_ferro:
        # Layer 1: Magnetic Room Bed (eclipse + small-speaker harmonic presence + orbital drift)
        eclipse_loop = _loop_crossfade_stem(ferro_raw["eclipse"], n, xfade_s=0.55, rate=rate)
        bed = filter_band(eclipse_loop, 900.0, kind="lowpass", rate=rate) * 0.56
        bed += 0.28 * _normalized(filter_band(np.tanh(2.8 * eclipse_loop), 110.0, kind="highpass", rate=rate))
        if "orbital" in ferro_raw:
            orbital_loop = _loop_crossfade_stem(ferro_raw["orbital"], n, xfade_s=0.55, rate=rate)
            orb_pan = 0.58 * np.sin(2.0 * np.pi * (t / max(4.0, duration_s * 0.42)))
            bed += equal_power_pan(orbital_loop, orb_pan) * 0.34
        mix += bed * (0.24 + 0.16 * bend_norm)[:, None]

        # Layer 2: Wave Motion & Kinetic Sweeps (interference + strain/oil transient swells)
        amber_prox = np.clip(5.2 / np.maximum(2.0, amber_dist), 0.35, 1.35)
        cyan_prox = np.clip(5.2 / np.maximum(2.0, cyan_dist), 0.35, 1.35)
        if "interference" in ferro_raw:
            intf_loop = _loop_crossfade_stem(ferro_raw["interference"], n, xfade_s=0.45, rate=rate)
            mix += equal_power_pan(intf_loop, amber_pan) * (0.14 * amber_prox * (0.65 + 0.35 * bend_norm))[:, None]

        sweep_bus = np.zeros((n, 2), dtype=np.float64)
        strain = ferro_raw.get("strain")
        oil = ferro_raw.get("oil")
        strain_dur = len(strain) / float(rate) if strain is not None else 0.0
        oil_dur = len(oil) / float(rate) if oil is not None else 0.0
        for wi, (wc_t, p_a, p_b) in enumerate(whoosh_cues):
            if not (0.0 <= wc_t < duration_s):
                continue
            mid_pan = float(np.clip(0.5 * (p_a + p_b), -0.82, 0.82))
            if strain is not None and strain_dur > 1.2:
                s_end = min(strain_dur, 3.90)
                mark = _find_peak_time_s(strain, 0.20, s_end, rate=rate)
                spd = 0.82 + 0.26 * (wi % 2)
                if wi % 2 == 1:
                    spd = -0.74
                place_transient_cue(
                    sweep_bus, strain, 0.05, s_end, mark, wc_t,
                    speed=spd, gain_db=-12.5, pan=mid_pan, lowpass_hz=4200.0, fade_s=0.38, rate=rate,
                )
            if oil is not None and oil_dur > 1.2:
                o_start = min(oil_dur * 0.40, 2.00)
                o_end = min(oil_dur, 3.95)
                o_mark = _find_peak_time_s(oil, o_start, o_end, rate=rate)
                place_transient_cue(
                    sweep_bus, oil, o_start, o_end, o_mark, min(duration_s - 0.15, wc_t + 0.28),
                    speed=0.78 + 0.18 * (wi % 3), gain_db=-16.0, pan=-mid_pan * 0.65,
                    lowpass_hz=5800.0, fade_s=0.18, rate=rate,
                )
        mix += sweep_bus

        # Layer 3: Tactile Optical-Fiber Grit (velocity-gated peel + serum friction)
        vel_gate = np.sqrt(np.maximum(0.0, speed_norm))
        if "peel" in ferro_raw:
            peel_loop = _loop_crossfade_stem(ferro_raw["peel"], n, xfade_s=0.35, rate=rate)
            peel_bp = filter_band(peel_loop, [2400.0, 10000.0], kind="bandpass", order=2, rate=rate)
            mix += peel_bp * (0.14 * vel_gate * (0.72 + 0.28 * cyan_prox))[:, None]
        if "serum" in ferro_raw:
            serum_loop = _loop_crossfade_stem(ferro_raw["serum"], n, xfade_s=0.35, rate=rate)
            serum_bp = filter_band(serum_loop, [1600.0, 7000.0], kind="bandpass", order=2, rate=rate)
            mix += equal_power_pan(serum_bp, cyan_pan) * (0.11 * vel_gate)[:, None]

        # Layer 4: Collision & Cut Transients (hunt/interference hits + tight physical thuds & glass snaps)
        hit_bus = np.zeros((n, 2), dtype=np.float64)
        hunt = ferro_raw.get("hunt")
        intf = ferro_raw.get("interference")
        for ci, t_hit in enumerate(collisions):
            idx_t = min(n - 1, int(round(t_hit * rate)))
            c_pan = float(np.clip(amber_pan[idx_t] * 0.55, -0.78, 0.78))
            if hunt is not None and len(hunt) > rate:
                h_end = min(len(hunt) / float(rate), 2.85)
                h_mark = _find_peak_time_s(hunt, 0.20, h_end, rate=rate)
                place_transient_cue(
                    hit_bus, hunt, 0.12, h_end, h_mark, t_hit,
                    speed=0.84 + 0.14 * (ci % 3), gain_db=-10.5, pan=c_pan,
                    lowpass_hz=6400.0, fade_s=0.06, rate=rate,
                )
            elif intf is not None and len(intf) > rate:
                i_end = min(len(intf) / float(rate), 4.20)
                i_mark = _find_peak_time_s(intf, 0.30, i_end, rate=rate)
                place_transient_cue(
                    hit_bus, intf, 0.20, i_end, i_mark, t_hit,
                    speed=1.10, gain_db=-11.5, pan=c_pan, lowpass_hz=6400.0, fade_s=0.06, rate=rate,
                )
            _add_pressure_hit(hit_bus, rng, t_hit, gain=0.22, pan=c_pan * 0.5, f0=39.0 + (ci % 3) * 2.5, rate=rate)
            for _ in range(5):
                _add_fiber_rustle(
                    hit_bus, rng, t_hit + float(rng.uniform(-0.04, 0.16)),
                    float(rng.uniform(0.012, 0.055)), float(rng.uniform(0.018, 0.052)),
                    float(np.clip(c_pan + rng.uniform(-0.45, 0.45), -0.9, 0.9)), True, rate=rate,
                )
        for ki, t_cut in enumerate(cuts):
            c_pan = (-0.36 if ki % 2 == 0 else 0.36)
            if intf is not None and len(intf) > int(1.6 * rate):
                i_end = min(len(intf) / float(rate), 4.5)
                i_mark = _find_peak_time_s(intf, 0.4, i_end, rate=rate)
                place_transient_cue(
                    hit_bus, intf, 0.25, i_end, i_mark, t_cut,
                    speed=0.95 + 0.15 * (ki % 3), gain_db=-13.5, pan=c_pan,
                    lowpass_hz=5400.0, fade_s=0.08, rate=rate,
                )
            _add_pressure_hit(hit_bus, rng, t_cut, gain=0.16, pan=0.0, f0=36.0 + (ki % 2) * 4.0, rate=rate)
            for _ in range(3):
                _add_fiber_rustle(
                    hit_bus, rng, t_cut + float(rng.uniform(-0.02, 0.09)),
                    float(rng.uniform(0.010, 0.036)), float(rng.uniform(0.016, 0.040)),
                    float(np.clip(c_pan + rng.uniform(-0.35, 0.35), -0.9, 0.9)), True, rate=rate,
                )
        mix += hit_bus

    else:
        # Legacy optional bed.wav / shimmer.wav support inside standalone tactile mode
        custom_bed = _load_optional_stem(stem_root / "bed.wav", n, rate) if stem_root else None
        if custom_bed is not None:
            mode = "custom_stems"
            mix += custom_bed * (0.20 + 0.16 * bend_norm[:, None])
        else:
            # Layer 1: Dark obsidian acoustic room floor — uncorrelated multi-band filtered noise
            drift_l = 0.78 + 0.22 * _bp_noise(rng, n, 0.3, 3.0, rate=rate) if n > rate else np.ones(n)
            drift_r = 0.78 + 0.22 * _bp_noise(rng, n, 0.3, 3.0, rate=rate) if n > rate else np.ones(n)
            floor_l = (
                0.088 * _bp_noise(rng, n, 42.0, 110.0, rate=rate)
                + 0.048 * _bp_noise(rng, n, 120.0, 290.0, rate=rate)
                + 0.011 * _bp_noise(rng, n, 1800.0, 4800.0, rate=rate)
            ) * drift_l
            floor_r = (
                0.088 * _bp_noise(rng, n, 42.0, 110.0, rate=rate)
                + 0.048 * _bp_noise(rng, n, 120.0, 290.0, rate=rate)
                + 0.011 * _bp_noise(rng, n, 1800.0, 4800.0, rate=rate)
            ) * drift_r
            room = np.tanh(1.55 * np.stack([floor_l, floor_r], axis=1))
            mix += room * (0.85 + 0.45 * bend_norm)[:, None]

        # Layer 2: Narrowband noise-excited titanium & fused-silica resonators (ZERO pure sine tones!)
        amber_prox = np.clip(5.8 / np.maximum(2.2, amber_dist), 0.35, 1.35)
        ti_res = (
            0.052 * _bp_noise(rng, n, 135.0, 195.0, rate=rate)
            + 0.036 * _bp_noise(rng, n, 265.0, 340.0, rate=rate)
            + 0.022 * _bp_noise(rng, n, 510.0, 690.0, rate=rate)
        )
        ti_env = (0.55 + 0.55 * bend_norm) * amber_prox
        mix += equal_power_pan(ti_res * ti_env, amber_pan)

        cyan_prox = np.clip(5.8 / np.maximum(2.2, cyan_dist), 0.35, 1.35)
        glass_res = (
            0.022 * _bp_noise(rng, n, 1550.0, 2350.0, rate=rate)
            + 0.014 * _bp_noise(rng, n, 3600.0, 5400.0, rate=rate)
        )
        glass_env = (0.40 + 0.65 * speed_norm) * cyan_prox
        mix += equal_power_pan(glass_res * glass_env, cyan_pan)

        # Layer 3: 400+ velocity-gated brittle glass-fiber micro-crackles & brushing sweeps
        custom_shim = _load_optional_stem(stem_root / "shimmer.wav", n, rate) if stem_root else None
        if custom_shim is not None:
            grit = filter_band(custom_shim, [1800.0, 9600.0], kind="bandpass", order=2, rate=rate)
            mix += grit * (0.095 * np.sqrt(np.maximum(0.0, speed_norm)))[:, None]
        else:
            n_rustles = max(140, int(round(duration_s * 30.0)))
            spawn_t = np.sort(rng.uniform(0.05, max(0.08, duration_s - 0.14), n_rustles))
            for ri, at in enumerate(spawn_t):
                idx_t = min(n - 1, int(at * rate))
                vel = float(speed_norm[idx_t])
                sharp = (ri % 3 != 0)
                dur_r = float(rng.uniform(0.010, 0.068) if sharp else rng.uniform(0.055, 0.185))
                amp_r = (0.010 + 0.036 * min(1.3, vel)) * float(rng.uniform(0.45, 1.0))
                p_base = float(cyan_pan[idx_t] if sharp else amber_pan[idx_t])
                p_r = float(np.clip(p_base + rng.uniform(-0.55, 0.55), -0.92, 0.92))
                _add_fiber_rustle(mix, rng, float(at), dur_r, amp_r, p_r, sharp, rate=rate)

        # Layer 4: Physical collision & cut transients (sub-pressure thud + gusts + crackle flurries)
        for ci, t_hit in enumerate(collisions):
            idx_t = min(n - 1, int(round(t_hit * rate)))
            c_pan = float(np.clip(amber_pan[idx_t] * 0.55, -0.78, 0.78))
            _add_pressure_hit(mix, rng, t_hit, gain=0.28, pan=c_pan * 0.4, f0=39.0 + (ci % 3) * 2.5, rate=rate)
            _add_gust(mix, rng, t_hit, 0.16, 0.48, 220.0, 1900.0, 0.068, pan=c_pan, dpan=0.55, rate=rate)
            _add_gust(mix, rng, t_hit + 0.04, 0.08, 0.34, 1800.0, 7400.0, 0.032, pan=-c_pan * 0.5, dpan=-0.45, rate=rate)
            for _ in range(7):
                _add_fiber_rustle(
                    mix, rng, t_hit + float(rng.uniform(-0.04, 0.18)),
                    float(rng.uniform(0.010, 0.052)), float(rng.uniform(0.022, 0.062)),
                    float(np.clip(c_pan + rng.uniform(-0.5, 0.5), -0.9, 0.9)), True, rate=rate,
                )
        for ki, t_cut in enumerate(cuts):
            c_pan = -0.35 if ki % 2 == 0 else 0.35
            _add_pressure_hit(mix, rng, t_cut, gain=0.21, pan=0.0, f0=36.0 + (ki % 2) * 3.5, rate=rate)
            _add_gust(mix, rng, t_cut, 0.06, 0.24, 380.0, 2600.0, 0.048, pan=c_pan, dpan=0.35, rate=rate)
            for _ in range(4):
                _add_fiber_rustle(
                    mix, rng, t_cut + float(rng.uniform(-0.02, 0.08)),
                    float(rng.uniform(0.009, 0.034)), float(rng.uniform(0.018, 0.046)),
                    float(np.clip(c_pan + rng.uniform(-0.4, 0.4), -0.9, 0.9)), True, rate=rate,
                )

    # Shared kinetic air-rush whooshes & subtle cut-point pressure tuck
    for wc_t, p_a, p_b in whoosh_cues:
        if not (0.0 <= wc_t < duration_s):
            continue
        p_mid = 0.5 * (p_a + p_b)
        p_d = 0.5 * (p_b - p_a)
        _add_gust(mix, rng, wc_t, 0.42, 0.68, 120.0, 1250.0, 0.072, pan=p_mid, dpan=p_d, rate=rate)
        _add_gust(mix, rng, wc_t + 0.05, 0.28, 0.52, 1450.0, 6200.0, 0.030, pan=p_mid, dpan=p_d * 0.85, rate=rate)

    if cuts:
        duck = np.ones(n, dtype=np.float64)
        for t_cut in cuts:
            duck *= 1.0 - 0.16 * np.exp(-(((t - t_cut) / 0.045) ** 2))
        mix *= duck[:, None]

    # Shared motion-design mechanical foley (shutters + sweeping read-head air + asymmetric taps)
    if pane_cues:
        shutter = synthesize_shutter_tick(rate=rate, rng=rng)
        foley_bus = np.zeros((n, 2), dtype=np.float64)
        for idx_c, (cue_t, cue_pan) in enumerate(pane_cues):
            if not (0.0 <= cue_t < duration_s):
                continue
            p_c = float(np.clip(cue_pan, -0.85, 0.85))
            place_transient_cue(
                foley_bus, shutter, 0.0, len(shutter) / rate, 0.008, cue_t, 1.0, -13.5,
                pan=p_c, lowpass_hz=7400.0, fade_s=0.006, rate=rate,
            )
            # Sweeping narrow filtered air matching Codex intercept_sound.py read-head pass
            ns = int(round(0.46 * rate))
            us = np.arange(ns, dtype=np.float64) / float(ns)
            air_sweep = (
                0.024 * _bp_noise(rng, ns, 440.0, 2350.0, rate=rate)
                + 0.011 * _bp_noise(rng, ns, 2600.0, 3400.0, rate=rate)
            ) * (np.sin(np.pi * us) ** 2) * (1.0 + 0.22 * np.cos(2.0 * np.pi * (8.0 * us + 11.0 * us * us)))
            p_start = 0.0 if abs(p_c) < 0.08 else p_c * 0.15
            p_sweep = np.linspace(p_start, p_c if abs(p_c) >= 0.08 else (-0.45 if idx_c % 2 else 0.45), ns)
            s0 = max(0, int(round((cue_t - 0.12) * rate)))
            s1 = min(n, s0 + ns)
            if s1 > s0:
                foley_bus[s0:s1] += equal_power_pan(air_sweep[: s1 - s0], p_sweep[: s1 - s0])
        # Asymmetric cross-channel reflection strictly on crisp mechanical foley
        foley_wet = foley_bus.copy()
        for r_i, lag_s in enumerate((0.081, 0.148, 0.211, 0.349)):
            delay = int(round(rate * lag_s))
            if 0 < delay < n:
                foley_wet[delay:] += filter_band(foley_bus[:-delay, ::-1], 3300.0, kind="lowpass", rate=rate) * (0.22 * (0.62**r_i))
        mix += foley_wet

    reverbed = apply_gallery_reverb(mix, rate=rate)
    master = master_audio(reverbed, target_rms_db=-17.5, peak_ceiling_db=-2.5, rate=rate)
    pcm16 = np.rint(np.clip(master, -1.0, 1.0) * 32767.0).astype("<i2")
    dst = Path(out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(dst, rate, pcm16)

    peak_db = 20.0 * float(np.log10(max(1.0e-7, float(np.max(np.abs(master))))))
    rms_db = 20.0 * float(np.log10(max(1.0e-7, float(np.sqrt(np.mean(master * master))))))
    return {
        "mode": mode,
        "duration_s": round(n / rate, 4),
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db, 2),
        "collision_count": len(collisions),
        "cut_count": len(cuts),
        "whoosh_count": len(whoosh_cues),
        "pane_cue_count": len(pane_cues),
    }
