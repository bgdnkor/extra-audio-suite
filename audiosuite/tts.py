"""Text-to-speech pipeline.

Real path: Piper neural TTS (MIT code, MIT voice repository) running locally on
CPU.  Mock path: deterministic formant-like synthesizer used by offline CI and
when no voice model is installed.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .errors import MissingModelError

MOCK_SAMPLE_RATE = 22050
PIPER_MODEL_SOURCE = "https://huggingface.co/rhasspy/piper-voices"
PIPER_MODEL_LICENSE = "MIT (piper-tts code and rhasspy/piper-voices repository)"
MOCK_MODEL_NAME = "audiosuite-mock-tts-v1 (weight-free formant synth)"
MOCK_MODEL_SOURCE = "local: audiosuite/tts.py"
MOCK_MODEL_LICENSE = "MIT (our own code, no pretrained weights)"


@dataclass
class TTSResult:
    audio: np.ndarray
    sample_rate: int
    model: str
    model_source: str
    model_license: str


def _mock_tts(text: str, seed: int) -> TTSResult:
    """Deterministic speech-like audio: one short formant burst per word."""
    rng = np.random.default_rng(seed)
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if not words:
        raise ValueError("text must be non-empty")
    fs = MOCK_SAMPLE_RATE
    pieces = []
    for word in words:
        syllables = max(1, min(4, len(re.sub(r"[^A-Za-z]", "", word)) // 3 or 1))
        for s in range(syllables):
            dur = 0.11 + 0.05 * float(rng.random())
            n = int(dur * fs)
            t = np.arange(n) / fs
            f0 = 110.0 + 35.0 * float(rng.random()) + 12.0 * s
            formant = 520.0 + 380.0 * float(rng.random())
            env = np.minimum(1.0, t / 0.015) * np.exp(-t / (dur * 0.55))
            sig = (
                0.55 * np.sin(2 * np.pi * f0 * t)
                + 0.30 * np.sin(2 * np.pi * formant * t)
                + 0.15 * np.sin(2 * np.pi * (formant * 2.1) * t)
            )
            pieces.append(sig * env)
            pieces.append(np.zeros(int(0.012 * fs)))
        pieces.append(np.zeros(int((0.05 + 0.04 * float(rng.random())) * fs)))
    audio = np.concatenate(pieces) if pieces else np.zeros(1)
    peak = float(np.max(np.abs(audio))) or 1.0
    audio = audio / peak * 0.5
    return TTSResult(audio, fs, MOCK_MODEL_NAME, MOCK_MODEL_SOURCE, MOCK_MODEL_LICENSE)


def _load_piper_voice(model_path: str):
    try:
        from piper_tts import PiperVoice  # type: ignore
    except ImportError:
        try:
            from piper import PiperVoice  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise MissingModelError(
                "piper-tts is not installed. Run `pip install piper-tts` or pass --mock."
            ) from exc
    return PiperVoice.load(model_path)


def synthesize_tts(
    text: str,
    *,
    model_path: Optional[str] = None,
    mock: bool = False,
    seed: int = 0,
) -> TTSResult:
    """Synthesize ``text`` into mono float audio.

    If ``mock`` is true, or no model path is configured/available, the
    deterministic mock synthesizer is used.  An explicitly requested model path
    that does not exist raises :class:`MissingModelError`.
    """
    if not text or not text.strip():
        raise ValueError("text must be non-empty")

    if mock:
        return _mock_tts(text, seed)

    path = model_path or os.environ.get("AUDIOSUITE_PIPER_MODEL")
    if not path:
        return _mock_tts(text, seed)
    if not Path(path).is_file():
        raise MissingModelError(f"Piper voice model not found: {path}")

    voice = _load_piper_voice(path)
    chunks = list(voice.synthesize(text))
    if not chunks:
        raise MissingModelError(f"Piper voice produced no audio for model: {path}")
    audio = np.concatenate([np.asarray(c.audio_float_array, dtype=np.float64) for c in chunks])
    fs = int(chunks[0].sample_rate)
    name = Path(path).stem
    return TTSResult(
        audio=audio,
        sample_rate=fs,
        model=f"piper:{name}",
        model_source=PIPER_MODEL_SOURCE,
        model_license=PIPER_MODEL_LICENSE,
    )
