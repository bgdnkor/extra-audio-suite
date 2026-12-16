"""Prompt -> loopable background music (weight-free deterministic synth).

Why no pretrained music model?  The most popular open music generators ship
non-commercial weights (MusicGen is CC-BY-NC 4.0) or custom community licences.
This module is a small, fully original DSP synthesizer with no weights at all,
so the output is unambiguously commercial-safe (MIT).  Every event is mixed
with wrap-around indexing, which makes the loop mathematically seamless.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

MUSIC_SAMPLE_RATE = 32000
MODEL_NAME = "audiosuite-procedural-music-v1 (weight-free DSP synth)"
MODEL_SOURCE = "local: audiosuite/music.py"
MODEL_LICENSE = "MIT (our own code, no pretrained weights)"

_NOTE_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_MINOR = [0, 2, 3, 5, 7, 8, 10]
_MAJOR = [0, 2, 4, 5, 7, 9, 11]


@dataclass
class MusicResult:
    audio: np.ndarray
    sample_rate: int
    model: str
    model_source: str
    model_license: str
    meta: Dict[str, object]


def _parse_prompt(prompt: str) -> Dict[str, object]:
    p = prompt.lower()
    bpm_match = re.search(r"(\d{2,3})\s*bpm", p)
    mood_bpm = [
        (("ambient", "calm", "chill", "relax", "soft", "sleep", "meditat"), 78),
        (("lofi", "lo-fi", "study"), 84),
        (("dark", "tense", "moody", "sad"), 92),
        (("epic", "cinematic", "orchestral", "trailer"), 108),
        (("upbeat", "happy", "energetic", "dance", "party", "pop"), 124),
        (("rock", "punk", "metal"), 132),
    ]
    bpm = 100
    if bpm_match:
        bpm = int(bpm_match.group(1))
    else:
        for words, val in mood_bpm:
            if any(w in p for w in words):
                bpm = val
                break
    bpm = max(60, min(160, bpm))

    key_match = re.search(r"\b([a-g])([#b]?)\s*(minor|major|min|maj)\b", p)
    if key_match:
        root_pc = _NOTE_PC[key_match.group(1)]
        if key_match.group(2) == "#":
            root_pc = (root_pc + 1) % 12
        elif key_match.group(2) == "b":
            root_pc = (root_pc - 1) % 12
        mode = "major" if key_match.group(3).startswith("maj") else "minor"
    else:
        root_pc, mode = 9, "minor"  # A minor default

    calm = any(w in p for w in ("ambient", "calm", "chill", "relax", "soft", "sleep", "meditat"))
    drums = any(
        w in p
        for w in (
            "drum",
            "beat",
            "percussion",
            "upbeat",
            "dance",
            "rock",
            "electronic",
            "edm",
            "hip",
            "lofi",
            "lo-fi",
            "pop",
            "party",
        )
    ) or (not calm)
    lead = any(
        w in p
        for w in ("arp", "synth", "lead", "melody", "pluck", "bell", "piano", "guitar", "bright")
    ) or (not calm)
    return {
        "bpm": bpm,
        "root_pc": root_pc,
        "mode": mode,
        "drums": bool(drums),
        "lead": bool(lead),
        "calm": calm,
    }


def _midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def _env(n: int, fs: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    t = np.arange(n) / fs
    dur = n / fs
    env = np.ones(n)
    a = max(1, int(attack * fs))
    env[: min(a, n)] = np.linspace(0.0, 1.0, min(a, n), endpoint=False)
    d_end = min(n, a + int(decay * fs))
    if d_end > a:
        env[a:d_end] = np.linspace(1.0, sustain, d_end - a, endpoint=False)
    env[d_end:] = sustain
    r = max(1, int(release * fs))
    if r < n:
        env[-r:] *= np.linspace(1.0, 0.0, r)
    return env


def _tone(freq: float, dur: float, fs: int, harmonics: Tuple[float, ...], amp: float,
          attack: float = 0.01, decay: float = 0.2, sustain: float = 0.7,
          release: float = 0.08, detune: float = 0.0) -> np.ndarray:
    n = max(1, int(dur * fs))
    t = np.arange(n) / fs
    sig = np.zeros(n)
    for i, h in enumerate(harmonics, start=1):
        f = freq * i
        if f >= fs / 2:
            continue
        sig += h * np.sin(2 * np.pi * f * t + (0.0 if detune == 0.0 else 0.7 * i))
    if detune:
        sig += 0.5 * np.sin(2 * np.pi * freq * (1.0 + detune) * t)
    return amp * sig * _env(n, fs, attack, decay, sustain, release)


def _add_wrap(buf: np.ndarray, start: int, sig: np.ndarray) -> None:
    n = buf.shape[0]
    if sig.shape[0] == 0:
        return
    if sig.shape[0] <= n:
        idx = (start + np.arange(sig.shape[0])) % n
        buf[idx] += sig
    else:
        idx = (start + np.arange(sig.shape[0])) % n
        np.add.at(buf, idx, sig)


def _kick(fs: int, amp: float = 0.7) -> np.ndarray:
    n = int(0.22 * fs)
    t = np.arange(n) / fs
    freq = 130.0 * np.exp(-t / 0.045) + 45.0
    phase = 2 * np.pi * np.cumsum(freq) / fs
    return amp * np.sin(phase) * np.exp(-t / 0.09)


def _snare(fs: int, rng: np.random.Generator, amp: float = 0.3) -> np.ndarray:
    n = int(0.16 * fs)
    t = np.arange(n) / fs
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0)  # crude high-pass
    body = np.sin(2 * np.pi * 185.0 * t)
    return amp * (0.75 * noise * np.exp(-t / 0.045) + 0.35 * body * np.exp(-t / 0.06))


def _hihat(fs: int, rng: np.random.Generator, amp: float = 0.12) -> np.ndarray:
    n = int(0.06 * fs)
    t = np.arange(n) / fs
    noise = rng.standard_normal(n)
    noise = np.diff(noise, n=2, prepend=[0.0, 0.0])
    return amp * noise * np.exp(-t / 0.018)


def _chord_pitches(root_pc: int, mode: str, degree: int) -> List[int]:
    scale = _MINOR if mode == "minor" else _MAJOR
    base = 48 + root_pc  # C3..B3
    pitches = []
    for step in (0, 2, 4):
        idx = degree + step
        pitches.append(base + scale[idx % 7] + 12 * (idx // 7))
    return pitches


def generate_music(
    prompt: str,
    *,
    duration_s: float = 20.0,
    seed: int = 0,
    sample_rate: int = MUSIC_SAMPLE_RATE,
) -> MusicResult:
    """Generate a seamless loopable music bed from a text prompt."""
    if not prompt or not prompt.strip():
        raise ValueError("prompt must be non-empty")
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")

    info = _parse_prompt(prompt)
    bpm = int(info["bpm"])
    root_pc = int(info["root_pc"])
    mode = str(info["mode"])
    drums = bool(info["drums"])
    lead = bool(info["lead"])
    calm = bool(info["calm"])

    fs = int(sample_rate)
    bar_s = 4.0 * 60.0 / bpm
    bars = max(1, int(round(duration_s / bar_s)))
    total_s = bars * bar_s
    n = int(round(total_s * fs))
    buf = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(seed)

    progression = [0, 5, 2, 6] if mode == "minor" else [0, 4, 5, 3]
    chord_bars = 2 if calm else 1
    sixteenth = bar_s / 16.0
    eighth = bar_s / 8.0

    for bar in range(bars):
        bar_start = int(round(bar * bar_s * fs))
        degree = progression[(bar // chord_bars) % len(progression)]
        chord = _chord_pitches(root_pc, mode, degree)

        # Pad: sustained chord across the bar.
        for note in chord:
            vel = 0.94 + 0.12 * float(rng.random())
            sig = _tone(
                _midi_to_hz(note + 12),
                bar_s * 1.05,
                fs,
                (1.0, 0.28, 0.12),
                amp=(0.075 if calm else 0.055) * vel,
                attack=0.35 if calm else 0.12,
                decay=0.4,
                sustain=0.75,
                release=0.35,
                detune=0.003,
            )
            _add_wrap(buf, bar_start, sig)

        # Bass: root note on beats 1 and 3 (or sustained in calm mode).
        bass_note = chord[0] - 12
        if calm:
            sig = _tone(
                _midi_to_hz(bass_note),
                bar_s,
                fs,
                (1.0, 0.22),
                amp=0.28 * (0.94 + 0.12 * float(rng.random())),
                attack=0.08,
                decay=0.4,
                sustain=0.7,
                release=0.25,
            )
            _add_wrap(buf, bar_start, sig)
        else:
            for beat in (0, 8):
                sig = _tone(
                    _midi_to_hz(bass_note),
                    bar_s / 2.0 * 0.92,
                    fs,
                    (1.0, 0.25),
                    amp=0.30,
                    attack=0.005,
                    decay=0.12,
                    sustain=0.55,
                    release=0.08,
                )
                _add_wrap(buf, bar_start + int(round(beat * sixteenth * fs)), sig)

        # Lead / arpeggio: eighth-note pattern over chord tones.
        if lead:
            pattern = [0, 1, 2, 1, 0, 2, 1, 2]
            for step, pidx in enumerate(pattern):
                note = chord[pidx] + 24
                sig = _tone(
                    _midi_to_hz(note),
                    eighth * 0.9,
                    fs,
                    (1.0, 0.45, 0.2),
                    amp=0.10 if calm else 0.13,
                    attack=0.004,
                    decay=0.09,
                    sustain=0.25,
                    release=0.06,
                )
                _add_wrap(buf, bar_start + int(round(step * eighth * fs)), sig)

        # Drums.
        if drums:
            kicks = (0, 8) if not calm else (0,)
            for k in kicks:
                _add_wrap(buf, bar_start + int(round(k * sixteenth * fs)), _kick(fs, 0.65))
            for s in (4, 12):
                _add_wrap(buf, bar_start + int(round(s * sixteenth * fs)), _snare(fs, rng, 0.26))
            for h in range(0, 16, 2):
                _add_wrap(buf, bar_start + int(round(h * sixteenth * fs)), _hihat(fs, rng, 0.10))
        elif not calm:
            # Soft shaker for non-calm prompts without explicit drum words.
            for h in range(0, 16, 4):
                _add_wrap(buf, bar_start + int(round(h * sixteenth * fs)), _hihat(fs, rng, 0.06))

    peak = float(np.max(np.abs(buf))) or 1.0
    buf = buf / peak * 0.85
    meta = {
        "bpm": bpm,
        "bars": bars,
        "key": f"{['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'][root_pc]} {mode}",
        "progression": progression,
        "loop_duration_s": round(total_s, 3),
        "seamless_loop": True,
        "drums": drums,
        "lead": lead,
    }
    return MusicResult(buf, fs, MODEL_NAME, MODEL_SOURCE, MODEL_LICENSE, meta)
