"""ITU-R BS.1770-4 integrated loudness and normalization (pure NumPy).

Implements K-weighting (high-shelf + high-pass biquads), 400 ms blocks with
75 % overlap, absolute (-70 LUFS) and relative (-10 LU) gating.  No external
audio library is required, so loudness tests run fully offline.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
BLOCK_SECONDS = 0.4
HOP_SECONDS = 0.1


def _k_weight_coeffs(fs: float) -> Tuple[Tuple[float, float, float], Tuple[float, float], Tuple[float, float, float], Tuple[float, float]]:
    """Return (b, a) coefficients for the two BS.1770 K-weighting stages."""
    # Stage 1: high-shelf (+4 dB above ~1.7 kHz)
    f0 = 1681.974450955533
    g = 3.999843853973347
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10.0 ** (g / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = (
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
    )
    a1 = (2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0)

    # Stage 2: high-pass (~38 Hz)
    f0 = 38.13547087602444
    q = 0.5003270373238773
    k = math.tan(math.pi * f0 / fs)
    a0 = 1.0 + k / q + k * k
    b2 = (1.0 / a0, -2.0 / a0, 1.0 / a0)
    a2 = (2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0)
    return b1, a1, b2, a2


def _biquad(x: np.ndarray, b: Tuple[float, float, float], a: Tuple[float, float]) -> np.ndarray:
    """Direct-form II transposed biquad (a[0] is implicitly 1)."""
    b0, b1, b2 = b
    a1, a2 = a
    y = np.empty(x.shape[0], dtype=np.float64)
    z1 = 0.0
    z2 = 0.0
    for i in range(x.shape[0]):
        xi = float(x[i])
        yi = b0 * xi + z1
        z1 = b1 * xi - a1 * yi + z2
        z2 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def _as_channels(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim == 2:
        return arr
    raise ValueError("samples must be a 1-D or 2-D array")


def k_weight(samples: np.ndarray, fs: int) -> np.ndarray:
    """Apply BS.1770 K-weighting to mono or multi-channel audio."""
    ch = _as_channels(samples)
    b1, a1, b2, a2 = _k_weight_coeffs(float(fs))
    out = np.empty_like(ch)
    for c in range(ch.shape[1]):
        out[:, c] = _biquad(_biquad(ch[:, c], b1, a1), b2, a2)
    return out if samples.ndim == 2 else out[:, 0]


def integrated_loudness(samples: np.ndarray, fs: int) -> float:
    """Return gated integrated loudness in LUFS (BS.1770-4).

    Signals shorter than one 400 ms block are zero-padded to one block so the
    measurement is still well defined (documented in README).
    """
    if fs <= 0:
        raise ValueError("sample rate must be positive")
    ch = _as_channels(samples)
    if ch.shape[0] == 0:
        return float("-inf")
    weighted = k_weight(ch, fs)

    block = max(1, int(round(BLOCK_SECONDS * fs)))
    hop = max(1, int(round(HOP_SECONDS * fs)))
    n = weighted.shape[0]
    if n < block:
        pad = np.zeros((block - n, weighted.shape[1]), dtype=np.float64)
        weighted = np.vstack([weighted, pad])
        n = block

    starts = list(range(0, n - block + 1, hop))
    if not starts:
        starts = [0]
    energies = np.empty(len(starts), dtype=np.float64)
    for idx, s in enumerate(starts):
        seg = weighted[s : s + block]
        # Channel weights are 1.0 for mono/stereo in BS.1770.
        energies[idx] = float(np.sum(np.mean(seg * seg, axis=0)))

    with np.errstate(divide="ignore"):
        block_loudness = -0.691 + 10.0 * np.log10(np.maximum(energies, 1e-20))

    abs_mask = block_loudness > ABSOLUTE_GATE_LUFS
    if not np.any(abs_mask):
        return float("-inf")
    abs_energy = float(np.mean(energies[abs_mask]))
    rel_threshold = -0.691 + 10.0 * math.log10(max(abs_energy, 1e-20)) + RELATIVE_GATE_LU
    mask = abs_mask & (block_loudness > rel_threshold)
    if not np.any(mask):
        return float("-inf")
    gated_energy = float(np.mean(energies[mask]))
    return -0.691 + 10.0 * math.log10(max(gated_energy, 1e-20))


def normalize_loudness(
    samples: np.ndarray, fs: int, target_lufs: float = -14.0
) -> Tuple[np.ndarray, float, float]:
    """Normalize audio to ``target_lufs``.

    Returns ``(normalized_samples, before_lufs, after_lufs)``.  A gentle tanh
    limiter is applied only when the linear gain would push peaks above 0.999;
    the result is re-measured so the manifest always reports the real value.
    """
    arr = np.asarray(samples, dtype=np.float64)
    before = integrated_loudness(arr, fs)
    if not math.isfinite(before):
        return arr.copy(), before, before
    out = arr.copy()
    after = before
    for _ in range(8):
        gain = 10.0 ** ((target_lufs - after) / 20.0)
        out = out * gain
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.999:
            out = np.tanh(out)
        after = integrated_loudness(out, fs)
        if not math.isfinite(after) or abs(after - target_lufs) < 0.05:
            break
    return out, before, after
