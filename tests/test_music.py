import numpy as np
import pytest

from audiosuite.music import MUSIC_SAMPLE_RATE, _parse_prompt, generate_music


def test_loop_length_is_exact_bars():
    res = generate_music("upbeat synth 120 bpm", duration_s=20.0, seed=0)
    # 120 bpm -> 2 s per 4/4 bar -> 10 bars -> exactly 20 s.
    assert res.meta["bars"] == 10
    assert len(res.audio) == int(20.0 * MUSIC_SAMPLE_RATE)
    assert res.sample_rate == MUSIC_SAMPLE_RATE


def test_deterministic_with_seed():
    a = generate_music("calm ambient piano", duration_s=8.0, seed=5).audio
    b = generate_music("calm ambient piano", duration_s=8.0, seed=5).audio
    c = generate_music("calm ambient piano", duration_s=8.0, seed=6).audio
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_prompt_changes_output():
    a = generate_music("dark tense 90 bpm", duration_s=8.0, seed=1).audio
    b = generate_music("happy upbeat 140 bpm", duration_s=8.0, seed=1).audio
    assert not np.array_equal(a, b)


def test_loop_boundary_has_content_not_fade():
    res = generate_music("upbeat electronic 124 bpm", duration_s=12.0, seed=2)
    x = res.audio
    fs = res.sample_rate
    head = float(np.sqrt(np.mean(x[: int(0.2 * fs)] ** 2)))
    tail = float(np.sqrt(np.mean(x[-int(0.2 * fs):] ** 2)))
    assert head > 0.03 and tail > 0.03


def test_prompt_parsing():
    assert _parse_prompt("upbeat dance 128 bpm")["bpm"] == 128
    assert _parse_prompt("calm ambient")["bpm"] == 78
    assert _parse_prompt("calm ambient")["drums"] is False
    assert _parse_prompt("upbeat dance")["drums"] is True
    assert _parse_prompt("dark tense in c major")["mode"] == "major"
    assert _parse_prompt("dark tense in c major")["root_pc"] == 0
    assert _parse_prompt("something in f# minor")["root_pc"] == 6


def test_bpm_is_clamped():
    assert _parse_prompt("999 bpm")["bpm"] == 160
    assert _parse_prompt("10 bpm")["bpm"] == 60


def test_empty_prompt_raises():
    with pytest.raises(ValueError, match="non-empty"):
        generate_music("  ")


def test_non_positive_duration_raises():
    with pytest.raises(ValueError, match="positive"):
        generate_music("calm", duration_s=0)
