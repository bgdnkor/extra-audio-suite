import numpy as np
import pytest

from audiosuite.sfx import SFX_SAMPLE_RATE, classify_prompt, generate_sfx


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("big explosion boom", "explosion"),
        ("fast whoosh passing by", "whoosh"),
        ("coin pickup chime", "coin"),
        ("ui button click", "click"),
        ("laser zap beam", "laser"),
        ("jump hop", "jump"),
        ("level up powerup fanfare", "powerup"),
        ("room tone ambient hum", "ambient"),
        ("heavy punch impact", "impact"),
        ("something totally unknown", "default"),
    ],
)
def test_classify_prompt(prompt, expected):
    assert classify_prompt(prompt) == expected


def test_default_durations_by_type():
    assert generate_sfx("coin pickup", seed=0).meta["sfx_type"] == "coin"
    coin = generate_sfx("coin pickup", seed=0)
    boom = generate_sfx("explosion", seed=0)
    assert len(coin.audio) == int(0.5 * SFX_SAMPLE_RATE)
    assert len(boom.audio) == int(1.2 * SFX_SAMPLE_RATE)


def test_explicit_duration_is_respected_and_clamped():
    res = generate_sfx("laser", duration_s=0.3, seed=0)
    assert len(res.audio) == int(0.3 * SFX_SAMPLE_RATE)
    long = generate_sfx("ambient", duration_s=99, seed=0)
    assert len(long.audio) == int(10.0 * SFX_SAMPLE_RATE)


def test_deterministic_with_seed():
    a = generate_sfx("explosion", seed=3).audio
    b = generate_sfx("explosion", seed=3).audio
    c = generate_sfx("explosion", seed=4).audio
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_audio_is_bounded():
    for prompt in ("explosion", "whoosh", "coin", "click", "laser", "jump", "powerup", "ambient", "impact"):
        x = generate_sfx(prompt, seed=1).audio
        assert np.max(np.abs(x)) <= 1.0
        assert np.all(np.isfinite(x))


def test_empty_prompt_raises():
    with pytest.raises(ValueError, match="non-empty"):
        generate_sfx("  ")


def test_non_positive_duration_raises():
    with pytest.raises(ValueError, match="positive"):
        generate_sfx("coin", duration_s=-0.5)
