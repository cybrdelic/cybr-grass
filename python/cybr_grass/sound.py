"""Score-first cinematic audio engine with restrained tactile foley accents.

Supports two clean modes:
  1. ``score_wav`` (or ``score.wav`` inside ``stems_dir``): preserves the full
     dynamic & spectral clarity of an external 48 kHz stereo score (e.g. a
     Codex Sound track) while adding only feather-light synced sub-weight
     kisses, delicate high-passed optical shimmer during tension build, and
     crisp low-level darkroom shutter ticks on ``pane_cues``.
  2. Standalone ``procedural_score`` (no external audio required): synthesizes
     a dark-cinematic D-minor harmonic string/cello progression with time-varying
     warmth, damped crystalline glass-bell harmonic strikes, subtle rhythmic
     optical ticks, tight drop sub-pulse hits, and dark hall reflections.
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


def _add_pressure_hit(
    bus: np.ndarray,
    rng: np.random.Generator,
    at_s: float,
    gain: float,
    pan: float = 0.0,
    f0: float = 40.0,
    rate: int = RATE,
    lowpass_hz: float | None = None,
) -> None:
    """Tight physical sub-weight transient with clean downward sweep."""
    n_seg = max(16, int(round(0.42 * rate)))
    q = np.arange(n_seg, dtype=np.float64) / rate
    body = np.sin(2.0 * np.pi * (f0 * q + 2.4 * (1.0 - np.exp(-38.0 * q))))
    air = _bp_noise(rng, n_seg, 38.0, 118.0, rate=rate)
    env = np.exp(-8.8 * q) * (1.0 - np.exp(-220.0 * q))
    sig = _normalized(0.88 * body + 0.24 * air) * env * gain
    if lowpass_hz is not None and lowpass_hz < 0.45 * rate:
        sig = filter_band(sig, lowpass_hz, kind="lowpass", order=2, rate=rate)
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
        env = np.exp(-s * (155.0 if j else 245.0)) * (1.0 - np.exp(-s * 4800.0))
        hi = filter_band(gen.standard_normal(n_seg), [1900.0 if j else 830.0, 7810.0], kind="bandpass", order=3, rate=rate)
        spring = filter_band(gen.standard_normal(n_seg), [390.0, 520.0], kind="bandpass", order=3, rate=rate)
        snap = (0.56 * _normalized(hi) + 0.41 * _normalized(spring)) * env * (0.60 if j else 1.0)
        off = int(round(0.041 * j * rate))
        out[off : off + n_seg] += snap
    return _normalized(out)


def synthesize_sub_thud(
    rate: int = RATE,
    f0: float = 38.0,
    dur: float = 0.85,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Damped electromagnetic sub-pressure transient with downward frequency sweep."""
    gen = rng if rng is not None else np.random.default_rng(911)
    n = max(16, int(round(dur * rate)))
    t = np.arange(n, dtype=np.float64) / rate
    body = np.sin(2.0 * np.pi * (f0 * t + 3.0 * (1.0 - np.exp(-30.0 * t))))
    air = filter_band(gen.standard_normal(n), [38.0, 128.0], kind="bandpass", order=3, rate=rate)
    sig = np.exp(-6.2 * t) * (1.0 - np.exp(-240.0 * t)) * (body + 0.20 * _normalized(air))
    return _normalized(sig)


def apply_gallery_reverb(dry: np.ndarray, rate: int = RATE) -> np.ndarray:
    """8-tap cross-channel early reflections + subtle dark hall tail."""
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
    filtered = filter_band(dry, 3600.0, kind="lowpass", rate=rate)
    for ms, gain_db, swap in taps:
        k = int(round(rate * ms / 1000.0))
        if k <= 0 or k >= len(dry):
            continue
        src = filtered[:-k, ::-1] if swap else filtered[:-k]
        wet[k:] += db_to_gain(gain_db) * src
    tail = filter_band(wet, 2800.0, kind="lowpass", rate=rate)
    for ms, gain_db in ((257, -12.5), (373, -16.0)):
        k = int(round(rate * ms / 1000.0))
        if 0 < k < len(dry):
            wet[k:] += db_to_gain(gain_db) * tail[:-k, ::-1]
    return dry + wet


def master_audio(
    mix: np.ndarray,
    target_rms_db: float = -17.5,
    peak_ceiling_db: float = -2.2,
    fade_in_s: float = 0.18,
    fade_out_s: float = 0.45,
    rate: int = RATE,
) -> np.ndarray:
    """Transparent 28 Hz highpass, fades, RMS targeting, and soft-knee peak guard."""
    arr = np.asarray(mix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo audio (N, 2), got {arr.shape}")
    out = filter_band(arr, 28.0, kind="highpass", order=2, rate=rate)
    n = len(out)
    t = np.arange(n, dtype=np.float64) / rate
    f_in = np.clip(t / max(1.0e-3, fade_in_s), 0.0, 1.0)
    f_out = np.clip((n / rate - t) / max(1.0e-3, fade_out_s), 0.0, 1.0)
    win = np.sin(np.minimum(f_in, f_out) * (0.5 * np.pi)) ** 2
    out *= win[:, None]

    rms = float(np.sqrt(np.mean(out * out)))
    ceil = db_to_gain(peak_ceiling_db)
    if rms > 1.0e-7:
        out *= db_to_gain(target_rms_db) / rms

    # Transparent soft-knee guard strictly above 0.88 * ceiling (zero crushing of quiet/mid dynamics).
    knee = 0.88 * ceil
    mag = np.abs(out)
    over = mag > knee
    if np.any(over):
        head = max(1.0e-6, ceil - knee)
        bent = knee + head * np.tanh((mag[over] - knee) / head)
        out[over] = np.sign(out[over]) * bent

    peak = float(np.max(np.abs(out)))
    if peak > ceil:
        out *= ceil / peak
    if not np.isfinite(out).all():
        raise RuntimeError("Audio master contains non-finite values")
    return out


def _read_wav_stereo_float(path: Path, rate: int = RATE) -> np.ndarray:
    sr, data = wavfile.read(path)
    arr = data.astype(np.float64)
    if data.dtype == np.int16:
        arr /= 32768.0
    elif data.dtype == np.int32:
        arr /= 2147483648.0
    elif data.dtype == np.uint8:
        arr = (arr - 128.0) / 128.0
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    if sr != rate:
        arr = resample_poly(arr, rate, sr, axis=0)
    return arr


def _slice_score_wav(path: Path, offset_s: float, n_samples: int, rate: int = RATE) -> np.ndarray:
    raw = _read_wav_stereo_float(path, rate=rate)
    start = max(0, int(round(offset_s * rate)))
    if start >= len(raw):
        start = 0
    seg = raw[start : start + n_samples]
    if len(seg) < n_samples:
        # Graceful crossfade pad from start if score tail is shorter than requested duration
        out = np.zeros((n_samples, 2), dtype=np.float64)
        out[: len(seg)] = seg
        rem = n_samples - len(seg)
        pad = raw[:rem]
        if len(pad) > 0:
            xf = min(len(seg), len(pad), int(0.45 * rate))
            out[len(seg) : len(seg) + len(pad)] = pad
            if xf > 8:
                u = np.linspace(0.0, 0.5 * np.pi, xf, dtype=np.float64)
                out[len(seg) - xf : len(seg)] = seg[-xf:] * np.cos(u)[:, None] + pad[:xf] * np.sin(u)[:, None]
        seg = out
    return filter_band(seg, 28.0, kind="highpass", order=2, rate=rate)


def _resample_curve(values: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray, default: float = 0.0) -> np.ndarray:
    if len(values) == 0 or len(t_src) == 0:
        return np.full_like(t_dst, default, dtype=np.float64)
    return np.interp(t_dst, t_src, np.asarray(values, dtype=np.float64))


def _add_optical_foley_cues(
    bus: np.ndarray,
    rng: np.random.Generator,
    pane_cues: Sequence[tuple[float, float]],
    duration_s: float,
    rate: int = RATE,
    shutter_db: float = -21.0,
    air_amp: float = 0.008,
) -> None:
    if not pane_cues:
        return
    n = len(bus)
    shutter = synthesize_shutter_tick(rate=rate, rng=rng)
    foley = np.zeros((n, 2), dtype=np.float64)
    for idx_c, (cue_t, cue_pan) in enumerate(pane_cues):
        if not (0.0 <= cue_t < duration_s):
            continue
        p_c = float(np.clip(cue_pan, -0.82, 0.82))
        place_transient_cue(
            foley, shutter, 0.0, len(shutter) / rate, 0.008, cue_t, 1.0, shutter_db,
            pan=p_c, lowpass_hz=7200.0, fade_s=0.006, rate=rate,
        )
        ns = int(round(0.36 * rate))
        us = np.arange(ns, dtype=np.float64) / float(ns)
        air = _bp_noise(rng, ns, 600.0, 2400.0, rate=rate) * (np.sin(np.pi * us) ** 2) * air_amp
        p_start = 0.0 if abs(p_c) < 0.08 else p_c * 0.2
        p_end = p_c if abs(p_c) >= 0.08 else (-0.42 if idx_c % 2 else 0.42)
        s0 = max(0, int(round((cue_t - 0.10) * rate)))
        s1 = min(n, s0 + ns)
        if s1 > s0:
            foley[s0:s1] += equal_power_pan(air[: s1 - s0], np.linspace(p_start, p_end, s1 - s0))
    # Short dark studio reflections strictly on crisp mechanical ticks
    foley_wet = foley.copy()
    for r_i, lag_ms in enumerate((81.0, 148.0, 211.0)):
        d_samp = int(round(rate * lag_ms / 1000.0))
        if 0 < d_samp < n:
            foley_wet[d_samp:] += filter_band(foley[:-d_samp, ::-1], 3200.0, kind="lowpass", rate=rate) * (0.18 * (0.60**r_i))
    bus += foley_wet


def _synth_analog_string_voice(t: np.ndarray, freqs_hz: Sequence[float], detune: float, seed_ph: float) -> np.ndarray:
    """Rich harmonic cello/string pad oscillator (warm saw/tri roll-off, L/R chorus)."""
    sig = np.zeros_like(t, dtype=np.float64)
    n_v = max(1, len(freqs_hz))
    for vi, f0 in enumerate(freqs_hz):
        f_d = float(f0) * (1.0 + detune * (1.0 + 0.15 * vi))
        lfo = 0.0022 * np.sin(2.0 * np.pi * (0.17 + 0.05 * vi) * t + seed_ph + vi * 1.1)
        ph = 2.0 * np.pi * np.cumsum(f_d * (1.0 + lfo)) / max(1.0, len(t) / max(1.0e-3, float(t[-1] + (t[1] - t[0]))))
        for k in range(1, 8):
            if k * f_d > 14000.0:
                break
            sig += (1.0 / (k ** 1.25)) * np.sin(k * ph + seed_ph * k + 0.7 * vi)
    return sig / float(n_v)


def _synth_glass_bell(rate: int, freq_hz: float, dur_s: float) -> np.ndarray:
    """Damped crystalline glass-bell harmonic strike ([1.0, 2.756, 5.404])."""
    n_b = max(32, int(round(dur_s * rate)))
    tb = np.arange(n_b, dtype=np.float64) / rate
    attack = 1.0 - np.exp(-tb / 0.012)
    sig = (
        0.58 * np.sin(2.0 * np.pi * freq_hz * tb) * np.exp(-tb * 0.95)
        + 0.28 * np.sin(2.0 * np.pi * (freq_hz * 2.756) * tb + 0.4) * np.exp(-tb * 1.90)
        + 0.14 * np.sin(2.0 * np.pi * (freq_hz * 5.404) * tb + 0.9) * np.exp(-tb * 3.15)
    )
    return sig * attack


def _compose_procedural_d_minor_score(
    t: np.ndarray,
    duration_s: float,
    speed_norm: np.ndarray,
    collisions: Sequence[float],
    cuts: Sequence[float],
    drop_time_s: float,
    rng: np.random.Generator,
    rate: int = RATE,
) -> np.ndarray:
    """Standalone musical dark-cinematic D-minor string + glass-bell score."""
    n = len(t)
    u_t = t / max(1.0e-3, duration_s)

    # Chord progression in D minor with smooth cosine crossfades
    chords = [
        (0.000, 0.293, (73.42, 110.00, 146.83), 0.72),                  # D2 A2 D3
        (0.293, 0.508, (58.27, 87.31, 110.00, 174.61), 0.86),           # Bb1 F2 A2 F3
        (0.508, 0.840, (36.71, 73.42, 110.00, 174.61, 220.00), 1.38),   # D1 D2 A2 F3 A3 (DROP)
        (0.840, 0.935, (65.41, 98.00, 146.83, 196.00), 1.05),           # C2 G2 D3 G3
        (0.935, 1.020, (73.42, 110.00, 146.83, 220.00), 0.82),          # D2 A2 D3 A3
    ]
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    xf = 0.045
    for a, b, freqs, lvl in chords:
        env_in = np.clip((u_t - (a - xf)) / (2.0 * xf), 0.0, 1.0) if a > 0.0 else np.ones(n)
        env_out = np.clip(((b + xf) - u_t) / (2.0 * xf), 0.0, 1.0) if b < 1.0 else np.ones(n)
        w = (np.sin(env_in * (0.5 * np.pi)) ** 2) * (np.sin(env_out * (0.5 * np.pi)) ** 2) * lvl
        if not np.any(w > 1.0e-4):
            continue
        pad_l += _synth_analog_string_voice(t, freqs, -0.0016, 0.25) * w
        pad_r += _synth_analog_string_voice(t, freqs, +0.0018, 1.35) * w

    stereo_pad = np.stack([pad_l, pad_r], axis=1)
    # Time-varying warm lowpass crossfade: dark intimate opening (420 Hz) -> wide drop bloom (1150 Hz)
    dark_pad = filter_band(stereo_pad, 420.0, kind="lowpass", order=3, rate=rate)
    bright_pad = filter_band(stereo_pad, 1150.0, kind="lowpass", order=3, rate=rate)
    drop_u = min(0.85, max(0.25, drop_time_s / max(1.0e-3, duration_s)))
    bloom = np.clip((u_t - (drop_u - 0.08)) / 0.14, 0.0, 1.0) * (1.0 - 0.35 * np.clip((u_t - 0.88) / 0.12, 0.0, 1.0))
    bloom_s = np.sin(bloom * (0.5 * np.pi)) ** 2
    score = (dark_pad * (1.0 - bloom_s)[:, None] + bright_pad * bloom_s[:, None]) * 0.26

    # Damped crystalline glass-bell strikes leading into the drop
    bell_events = (
        (0.010 * duration_s, 587.33, 3.8, -0.35, 0.18),   # D5
        (0.150 * duration_s, 880.00, 3.5, +0.42, 0.16),   # A5
        (0.297 * duration_s, 698.46, 3.2, -0.25, 0.17),   # F5
        (0.407 * duration_s, 659.25, 2.8, +0.30, 0.15),   # E5
        (0.508 * duration_s, 293.66, 4.0,  0.00, 0.14),   # D4 drop chime
        (0.720 * duration_s, 880.00, 3.2, +0.35, 0.13),   # A5 shimmer
    )
    for bt, bfreq, bdur, bpan, bamp in bell_events:
        if bt >= duration_s - 0.05:
            continue
        bell = _synth_glass_bell(rate, bfreq, min(bdur, duration_s - bt))
        i0 = max(0, int(round(bt * rate)))
        i1 = min(n, i0 + len(bell))
        if i1 > i0:
            score[i0:i1] += equal_power_pan(bell[: i1 - i0] * bamp, bpan)

    # Subtle rhythmic optical micro-ticks during tension build (0.30..0.50 of duration)
    t_tick = 0.295 * duration_s
    tick_step = max(0.11, duration_s / 62.0)
    idx_k = 0
    while t_tick < 0.505 * duration_s:
        nt = int(round(0.022 * rate))
        tt = np.arange(nt, dtype=np.float64) / rate
        click = _bp_noise(rng, nt, 2800.0, 8200.0, rate=rate) * np.exp(-tt * 210.0) * (1.0 - np.exp(-tt * 5200.0))
        prog = (t_tick - 0.295 * duration_s) / max(1.0e-3, 0.21 * duration_s)
        amp_t = (0.018 + 0.028 * prog) * (0.75 + 0.25 * float(speed_norm[min(n - 1, int(t_tick * rate))]))
        p_t = -0.45 if (idx_k % 2 == 0) else 0.45
        i0 = int(round(t_tick * rate))
        i1 = min(n, i0 + nt)
        if i1 > i0:
            score[i0:i1] += equal_power_pan(click[: i1 - i0] * amp_t, p_t)
        t_tick += tick_step * (1.0 - 0.25 * prog)
        idx_k += 1

    # Tight drop sub-pulse & restrained cut/collision anchors
    if 0.0 < drop_time_s < duration_s:
        _add_pressure_hit(score, rng, drop_time_s, gain=0.22, pan=0.0, f0=36.7, rate=rate, lowpass_hz=180.0)
    for ci, t_hit in enumerate(collisions[:4]):
        _add_pressure_hit(score, rng, t_hit, gain=0.08, pan=(-0.25 if ci % 2 else 0.25), f0=42.0, rate=rate, lowpass_hz=150.0)
    for ki, t_cut in enumerate(cuts[:4]):
        _add_pressure_hit(score, rng, t_cut, gain=0.07, pan=0.0, f0=44.0 + 3.0 * (ki % 2), rate=rate, lowpass_hz=140.0)

    return apply_gallery_reverb(score, rate=rate)


def synthesize_mobius_soundtrack(
    telemetry: Mapping[str, np.ndarray | Sequence[float]],
    duration_s: float,
    out_wav: Path | str,
    *,
    pane_cues: Sequence[tuple[float, float]] = (),
    cut_times: Sequence[float] = (),
    whoosh_cues: Sequence[tuple[float, float, float]] = (),
    stems_dir: Path | None = None,
    score_wav: Path | str | None = None,
    score_offset_s: float = 0.0,
    drop_time_s: float = 7.62,
    seed: int = 8401,
    rate: int = RATE,
) -> dict[str, float | int | str]:
    """Compose and master a clean, musical 48 kHz stereo soundtrack for Mobius."""
    del whoosh_cues  # Kept in signature for backwards compatibility; no noisy wind gusts.
    rng = np.random.default_rng(seed)
    n = max(rate // 4, int(round(duration_s * rate)))
    t = np.arange(n, dtype=np.float64) / rate

    n_tel = len(telemetry["bend_energy"]) if "bend_energy" in telemetry else 0
    t_tel = np.linspace(0.0, duration_s, max(1, n_tel), endpoint=False, dtype=np.float64)
    speed = _resample_curve(np.asarray(telemetry.get("tip_speed", [0.4])), t_tel, t, 0.4)
    speed_norm = np.clip(speed / max(1.0e-6, float(np.percentile(speed, 95))), 0.0, 1.5)
    collisions = [float(x) for x in telemetry.get("collision_times", []) if 0.0 <= float(x) < duration_s]
    cuts = [float(x) for x in cut_times if 0.0 <= float(x) < duration_s]

    resolved_score: Path | None = None
    if score_wav is not None:
        cand = Path(score_wav)
        if cand.is_file():
            resolved_score = cand
    elif stems_dir is not None:
        cand = Path(stems_dir) / "score.wav"
        if cand.is_file():
            resolved_score = cand

    if resolved_score is not None:
        mode = "score_wav"
        score = _slice_score_wav(resolved_score, score_offset_s, n, rate=rate)
        score_rms = float(np.sqrt(np.mean(score * score)))
        if score_rms > 1.0e-7:
            score = score * (0.14 / score_rms)

        # Ultra-restrained foley accents kept separate so the score stays ~92% pure and clear.
        accent = np.zeros((n, 2), dtype=np.float64)
        eff_drop = drop_time_s if (0.0 < drop_time_s < duration_s) else (0.508 * duration_s)
        _add_pressure_hit(accent, rng, eff_drop, gain=0.10, pan=0.0, f0=40.0, rate=rate, lowpass_hz=120.0)

        # Pick at most 3 strongest climax cut/collision points (never clutter quiet crystalline opening).
        climax_pts = sorted(pt for pt in (*cuts, *collisions) if pt >= eff_drop - 0.50 and abs(pt - eff_drop) > 0.35)
        kept_pts: list[float] = []
        for pt in climax_pts:
            if not kept_pts or (pt - kept_pts[-1]) >= 1.25:
                kept_pts.append(pt)
            if len(kept_pts) >= 3:
                break
        for idx_p, pt in enumerate(kept_pts):
            _add_pressure_hit(
                accent, rng, pt, gain=0.08, pan=(-0.18 if idx_p % 2 else 0.18),
                f0=40.0, rate=rate, lowpass_hz=120.0,
            )

        # Delicate highpassed optical micro-shimmer during the tension build (4.4..7.6s scaled to duration)
        t_a = (4.4 / 15.0) * duration_s
        t_b = eff_drop
        if t_b > t_a + 0.4:
            i0, i1 = max(0, int(round(t_a * rate))), min(n, int(round(t_b * rate)))
            ns = i1 - i0
            if ns > 32:
                env_s = np.sin(np.linspace(0.0, np.pi, ns, dtype=np.float64)) ** 1.5
                shim = _bp_noise(rng, ns, 3500.0, 9000.0, rate=rate) * 0.015 * env_s * (0.65 + 0.35 * speed_norm[i0:i1])
                accent[i0:i1] += equal_power_pan(shim, np.linspace(-0.35, 0.35, ns))

        _add_optical_foley_cues(accent, rng, pane_cues, duration_s, rate=rate, shutter_db=-21.0, air_amp=0.008)
        accent_wet = apply_gallery_reverb(accent, rate=rate)
        mix = score + (0.65 * accent + 0.35 * accent_wet)
    else:
        mode = "procedural_score"
        eff_drop = drop_time_s if (0.0 < drop_time_s < duration_s) else (0.508 * duration_s)
        mix = _compose_procedural_d_minor_score(t, duration_s, speed_norm, collisions, cuts, eff_drop, rng, rate=rate)
        if pane_cues:
            foley = np.zeros((n, 2), dtype=np.float64)
            _add_optical_foley_cues(foley, rng, pane_cues, duration_s, rate=rate, shutter_db=-20.0, air_amp=0.009)
            mix += foley

    master = master_audio(mix, target_rms_db=-17.5, peak_ceiling_db=-2.2, fade_in_s=0.18, fade_out_s=0.45, rate=rate)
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
        "pane_cue_count": len(pane_cues),
    }
