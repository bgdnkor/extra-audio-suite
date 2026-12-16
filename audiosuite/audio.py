"""Small WAV I/O helpers (stdlib ``wave`` + NumPy)."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Tuple

import numpy as np


def write_wav(path: str | Path, samples: np.ndarray, fs: int) -> None:
    """Write mono float samples in [-1, 1] as 16-bit PCM WAV."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("write_wav expects mono samples")
    clipped = np.clip(arr, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(fs))
        wf.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> Tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into mono float64 samples."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        fs = wf.getframerate()
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, fs
