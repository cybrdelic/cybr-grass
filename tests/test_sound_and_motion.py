"""Verify score-first sound synthesis and Codex-style motion design primitives."""

from pathlib import Path

import numpy as np
from scipy.io import wavfile

from cybr_grass.motion_design import (
    RELAY_DARK,
    apply_cinema_halation,
    compose_focus_frame,
    compose_intercept_frame,
    compose_relay_frame,
    focus_pane_cues,
    intercept_burn_cues,
    pchip_speed_ramp,
    project_world_to_screen,
    relay_cue_events,
)
from cybr_grass.sound import (
    RATE,
    apply_gallery_reverb,
    equal_power_pan,
    master_audio,
    place_transient_cue,
    synthesize_mobius_soundtrack,
)


def test_equal_power_pan_and_transient_alignment():
    mono = np.ones(1000, dtype=np.float64)
    panned = equal_power_pan(mono, np.linspace(-1.0, 1.0, 1000))
    assert panned.shape == (1000, 2)
    energy = panned[:, 0] ** 2 + panned[:, 1] ** 2
    assert np.allclose(energy, 1.0, atol=1.0e-12)

    src = np.zeros(RATE, dtype=np.float64)
    mark_s = 0.20
    src[int(round(mark_s * RATE))] = 1.0
    bus = np.zeros((RATE * 2, 2), dtype=np.float64)
    hit_s = 1.15
    place_transient_cue(bus, src, 0.0, 0.5, mark_s, hit_s, speed=1.25, gain_db=-3.0, pan=0.0, fade_s=0.001)
    peak_idx = int(np.argmax(np.abs(bus[:, 0])))
    err_ms = abs(peak_idx / RATE - hit_s) * 1000.0
    assert err_ms < 2.0, f"Transient alignment drift {err_ms:.2f} ms"


def test_reverb_and_soundtrack_generation(tmp_path: Path):
    dry = np.zeros((RATE // 2, 2), dtype=np.float64)
    dry[1000] = 0.5
    wet = apply_gallery_reverb(dry)
    assert wet.shape == dry.shape and np.isfinite(wet).all()
    assert np.max(np.abs(wet[1500:])) > 0.005

    mastered = master_audio(wet)
    assert np.isfinite(mastered).all()
    assert np.max(np.abs(mastered)) <= 0.78

    telemetry = {
        "bend_energy": np.linspace(0.2, 1.0, 96),
        "tip_speed": 0.5 + 0.4 * np.sin(np.linspace(0.0, 6.0, 96)),
        "amber_pan": np.sin(np.linspace(0.0, 3.14, 96)) * 0.7,
        "cyan_pan": -np.sin(np.linspace(0.0, 3.14, 96)) * 0.7,
        "amber_dist": np.full(96, 5.5),
        "cyan_dist": np.full(96, 6.2),
        "collision_times": [1.0, 2.5],
    }
    wav_path = tmp_path / "mobius_test.wav"
    cues = focus_pane_cues()
    stats = synthesize_mobius_soundtrack(
        telemetry,
        4.0,
        wav_path,
        pane_cues=cues[:2],
        cut_times=[1.6, 3.1],
        whoosh_cues=[(2.0, -0.5, 0.5)],
    )
    assert wav_path.is_file()
    sr, pcm = wavfile.read(wav_path)
    assert sr == RATE and pcm.shape == (4 * RATE, 2) and pcm.dtype == np.int16
    assert stats["mode"] == "procedural_score"
    assert -6.0 <= stats["peak_dbfs"] <= -2.0
    assert -24.0 <= stats["rms_dbfs"] <= -13.0
    assert stats["collision_count"] == 2
    assert stats["cut_count"] == 2
    assert stats["pane_cue_count"] == 2

    # Verify balanced musical spectrum (sub-120 Hz energy stays < 65% — zero muddy rumble soup).
    mono = pcm.astype(np.float64).mean(axis=1)
    power = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / RATE)
    sub_ratio = float(power[freqs < 120.0].sum() / max(1.0e-12, float(power.sum())))
    assert sub_ratio < 0.65, f"Soundtrack too sub-heavy/muddy: {sub_ratio:.2%}"


def test_pchip_projection_halation_and_focus_compositor():
    sim_t = pchip_speed_ramp(360, 24.0, [(0.0, 0.0), (3.0, 3.0), (5.5, 4.0), (15.0, 14.5)])
    assert sim_t.shape == (360,)
    assert np.all(np.diff(sim_t) > 0.0)

    px, py, depth, pan = project_world_to_screen((48.0, 2.3, 0.0), (48.0, 2.3, 6.0), (48.0, 2.3, 0.0), 30.0, 1920, 1080)
    assert depth > 5.9 and abs(px - 960.0) < 1.0 and abs(py - 540.0) < 1.0 and abs(pan) < 0.01

    img = np.zeros((108, 192, 3), dtype=np.uint8)
    img[50:58, 92:100] = 255
    glow = apply_cinema_halation(img)
    assert glow.shape == img.shape and glow.dtype == np.uint8
    assert int(glow[54, 80, 2]) > 0  # warm halation leaked horizontally outside bright box

    main = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    insets = {
        "twist": np.full((540, 960, 3), 90, dtype=np.uint8),
        "clay": np.full((540, 960, 3), 130, dtype=np.uint8),
    }
    comp = compose_focus_frame(main, insets, frame_idx=96, n_frames=360, fps=24.0, amber_pan=-0.35, cyan_pan=0.45, sim_t=3.5, speed_mult=0.42)
    assert comp.shape == (1080, 1920, 3) and comp.dtype == np.uint8
    assert int(np.max(comp)) > 150 and int(np.min(comp)) < 30


def test_breath_relay_compositor_and_cues():
    cues = relay_cue_events(15.0)
    assert len(cues) >= 6
    assert all(0.0 <= t < 15.0 and -1.0 <= p <= 1.0 for t, p in cues)

    feeds = {
        "hero": np.full((1080, 1920, 3), (38, 44, 52), dtype=np.uint8),
        "macro": np.full((540, 960, 3), (40, 120, 220), dtype=np.uint8),
        "rider": np.full((540, 960, 3), (200, 160, 60), dtype=np.uint8),
        "portal": np.full((540, 960, 3), (120, 80, 180), dtype=np.uint8),
        "floor": np.full((540, 960, 3), (60, 90, 95), dtype=np.uint8),
        "eclipse": np.full((540, 960, 3), (110, 110, 140), dtype=np.uint8),
    }

    opening = compose_relay_frame(feeds, frame_idx=10, n_frames=360, fps=24.0, collision_times=[5.4])
    assert opening.shape == (1080, 1920, 3) and opening.dtype == np.uint8
    assert np.array_equal(opening, feeds["hero"])

    mid = compose_relay_frame(feeds, frame_idx=180, n_frames=360, fps=24.0, collision_times=[7.52])
    assert mid.shape == (1080, 1920, 3) and mid.dtype == np.uint8
    assert int(np.min(mid)) <= RELAY_DARK[2] + 10
    assert int(np.max(mid)) >= 200
    assert not np.array_equal(mid, feeds["hero"])


def test_breath_intercept_compositor_and_cues():
    cues = intercept_burn_cues(15.0)
    assert len(cues) >= 6
    assert all(0.0 <= t < 15.0 and -1.0 <= p <= 1.0 for t, p in cues)

    feeds = {
        "hero": np.full((1080, 1920, 3), (26, 30, 36), dtype=np.uint8),
        "macro": np.full((540, 960, 3), (45, 130, 225), dtype=np.uint8),
        "rider": np.full((540, 960, 3), (190, 155, 70), dtype=np.uint8),
        "twist_sweep": np.full((540, 960, 3), (95, 115, 140), dtype=np.uint8),
        "floor": np.full((540, 960, 3), (65, 85, 92), dtype=np.uint8),
    }

    # Full-bleed hero opening (t = 12/24 = 0.50s <= 1.55s)
    opening = compose_intercept_frame(feeds, frame_idx=12, n_frames=360, fps=24.0, amber_xy=(760, 480))
    assert opening.shape == (1080, 1920, 3) and opening.dtype == np.uint8
    assert np.array_equal(opening, feeds["hero"])

    # Mid-sequence darkroom contact-print collage (t = 150/24 = 6.25s, incl. solarized flash + reticle)
    mid = compose_intercept_frame(
        feeds, frame_idx=150, n_frames=360, fps=24.0,
        amber_xy=(760, 480), burn_times=[6.05, 7.62],
    )
    assert mid.shape == (1080, 1920, 3) and mid.dtype == np.uint8
    assert not np.array_equal(mid, feeds["hero"])
    assert int(np.max(mid)) >= 200
    assert float(np.std(mid)) > 15.0
