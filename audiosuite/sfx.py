"""Prompt -> short sound effect (weight-free deterministic synth)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

SFX_SAMPLE_RATE = 32000
MODEL_NAME = "audiosuite-procedural-sfx-v1 (weight-free DSP synth)"
MODEL_SOURCE = "local: audiosuite/sfx.py"
MODEL_LICENSE = "MIT (our own code, no pretrained weights)"

_DEFAULT_DURATION = {
    "impact": 0.6,
    "explosion": 1.2,
    "whoosh": 0.8,
    "coin": 0.5,
    "click": 0.15,
    "laser": 0.5,
    "jump": 0.35,
    "powerup": 0.8,
    "ambient": 2.0,
    "default": 0.6,
}

_KEYWORDS = [
    ("explosion", ("explosion", "explode", "boom", "blast", "bomb")),
    ("whoosh", ("whoosh", "swoosh", "swish", "wind", "pass by", "flyby")),
    ("coin", ("coin", "pickup", "collect", "reward", "gem", "chime")),
    ("click", ("click", "tap", "button", "ui", "toggle", "switch")),
    ("laser", ("laser", "zap", "beam", "shoot", "blaster", "ray")),
    ("jump", ("jump", "hop", "bounce", "spring")),
    ("powerup", ("powerup", "power-up", "level up", "upgrade", "win", "fanfare", "success")),
    ("ambient", ("ambient", "drone", "hum", "room tone", "atmosphere")),
    ("impact", ("impact", "hit", "punch", "thud", "slam", "kick", "crash", "stomp")),
]


@dataclass
class SFXResult:
    audio: np.ndarray
    sample_rate: int
    model: str
    model_source: str
    model_license: str
    meta: Dict[str, object]


def classify_prompt(prompt: str) -> str:
    p = prompt.lower()
    for name, words in _KEYWORDS:
        if any(w in p for w in words):
            return name
    return "default"


def _noise(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.standard_normal(n)


def _sweep(fs: int, dur: float, f_start: float, f_end: float, amp: float, decay: float) -> np.ndarray:
    n = max(1, int(dur * fs))
    t = np.arange(n) / fs
    freq = f_start * (f_end / f_start) ** (t / max(dur, 1e-6))
    phase = 2 * np.pi * np.cumsum(freq) / fs
    return amp * np.sin(phase) * np.exp(-t / decay)


def generate_sfx(
    prompt: str,
    *,
    duration_s: float | None = None,
    seed: int = 0,
    sample_rate: int = SFX_SAMPLE_RATE,
) -> SFXResult:
    """Generate a short sound effect from a text prompt."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    kind = classify_prompt(prompt)
    dur = _DEFAULT_DURATION[kind] if duration_s is None else float(duration_s)
    if dur <= 0:
        raise ValueError("duration_s must be positive")
    dur = min(max(dur, 0.05), 10.0)

    fs = int(sample_rate)
    n = max(1, int(round(dur * fs)))
    t = np.arange(n) / fs
    rng = np.random.default_rng(seed)
    sig = np.zeros(n)

    if kind == "explosion":
        noise = _noise(rng, n)
        # Simple one-pole low-pass for rumble.
        lp = np.cumsum(noise) / np.sqrt(np.arange(1, n + 1))
        sig += 0.9 * lp * np.exp(-t / (dur * 0.35))
        sig += 0.6 * np.sin(2 * np.pi * 55.0 * t) * np.exp(-t / (dur * 0.4))
        sig += 0.25 * _noise(rng, n) * np.exp(-t / 0.03)
    elif kind == "whoosh":
        noise = _noise(rng, n)
        noise = np.diff(noise, prepend=0.0)
        env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
        sig += 0.8 * noise * env
        sig += 0.25 * _sweep(fs, dur, 300.0, 1800.0, 1.0, dur * 0.6)
    elif kind == "coin":
        for i, (f, start) in enumerate(((988.0, 0.0), (1319.0, 0.09))):
            s = int(start * fs)
            m = max(1, n - s)
            tt = np.arange(m) / fs
            sig[s:] += 0.5 * np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.09)
            sig[s:] += 0.15 * np.sin(2 * np.pi * f * 2 * tt) * np.exp(-tt / 0.05)
    elif kind == "click":
        sig += 0.8 * _noise(rng, n) * np.exp(-t / 0.004)
        sig += 0.4 * np.sin(2 * np.pi * 1800.0 * t) * np.exp(-t / 0.006)
    elif kind == "laser":
        sig += _sweep(fs, dur, 2200.0, 320.0, 0.8, dur * 0.5)
        sig += 0.2 * _sweep(fs, dur, 1100.0, 160.0, 0.8, dur * 0.4)
    elif kind == "jump":
        sig += _sweep(fs, dur, 260.0, 880.0, 0.7, dur * 0.6)
    elif kind == "powerup":
        notes = (523.25, 659.25, 783.99, 1046.5)
        step = dur / len(notes)
        for i, f in enumerate(notes):
            s = int(i * step * fs)
            m = max(1, n - s)
            tt = np.arange(m) / fs
            sig[s:] += 0.4 * np.sin(2 * np.pi * f * tt) * np.exp(-tt / (step * 1.6))
            sig[s:] += 0.12 * np.sin(2 * np.pi * f * 2 * tt) * np.exp(-tt / (step * 1.2))
    elif kind == "ambient":
        noise = _noise(rng, n)
        lp = np.cumsum(noise) / np.sqrt(np.arange(1, n + 1))
        env = np.minimum(1.0, t / (dur * 0.25)) * np.minimum(1.0, (dur - t) / (dur * 0.25))
        sig += 0.5 * lp * env + 0.2 * np.sin(2 * np.pi * 110.0 * t) * env
    else:  # impact / default
        sig += _sweep(fs, dur, 160.0, 55.0, 0.9, dur * 0.35)
        sig += 0.35 * _noise(rng, n) * np.exp(-t / 0.02)

    peak = float(np.max(np.abs(sig))) or 1.0
    sig = sig / peak * 0.85
    meta = {"sfx_type": kind, "requested_duration_s": round(dur, 3)}
    return SFXResult(sig, fs, MODEL_NAME, MODEL_SOURCE, MODEL_LICENSE, meta)
