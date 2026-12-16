import math

import numpy as np
import pytest

from audiosuite.loudness import integrated_loudness, normalize_loudness


def _sine(freq, amp, dur, fs):
    t = np.arange(int(dur * fs)) / fs
    return amp * np.sin(2 * np.pi * freq * t)


def test_1khz_sine_matches_bs1770_reference():
    fs = 48000
    sig = _sine(1000.0, 0.1, 2.0, fs)
    # ffmpeg ebur128 reports -23.0 LUFS for this exact signal (K-weighting
    # adds ~+0.65 dB at 1 kHz), so we validate against that reference.
    measured = integrated_loudness(sig, fs)
    assert abs(measured - (-23.0)) < 0.3


def test_normalize_hits_target_within_tolerance():
    fs = 44100
    sig = _sine(440.0, 0.02, 3.0, fs)
    out, before, after = normalize_loudness(sig, fs, target_lufs=-14.0)
    assert before < -20
    assert abs(after - (-14.0)) < 0.3
    assert np.max(np.abs(out)) <= 1.0


def test_normalize_respects_custom_target():
    fs = 32000
    sig = _sine(330.0, 0.05, 2.0, fs)
    _, _, after = normalize_loudness(sig, fs, target_lufs=-18.0)
    assert abs(after - (-18.0)) < 0.3


def test_silence_is_minus_infinity_and_unchanged():
    fs = 32000
    sig = np.zeros(fs)
    assert integrated_loudness(sig, fs) == float("-inf")
    out, before, after = normalize_loudness(sig, fs)
    assert before == float("-inf") and after == float("-inf")
    assert np.array_equal(out, sig)


def test_short_signal_is_measured():
    fs = 32000
    sig = _sine(500.0, 0.2, 0.05, fs)  # shorter than one 400 ms block
    val = integrated_loudness(sig, fs)
    assert math.isfinite(val)


def test_stereo_identical_channels_is_3db_louder_than_mono():
    fs = 48000
    mono = _sine(1000.0, 0.1, 1.0, fs)
    stereo = np.column_stack([mono, mono])
    l_mono = integrated_loudness(mono, fs)
    l_stereo = integrated_loudness(stereo, fs)
    assert abs((l_stereo - l_mono) - 3.01) < 0.2


def test_invalid_sample_rate_raises():
    with pytest.raises(ValueError):
        integrated_loudness(np.zeros(10), 0)
