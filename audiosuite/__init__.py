"""Local Audio Suite: offline TTS, loopable background music and SFX.

Pure-Python/NumPy core (MIT). Optional Piper neural TTS adapter (MIT).
"""

__version__ = "1.0.0"

from .errors import AudioSuiteError, BatchError, MissingModelError

__all__ = ["AudioSuiteError", "BatchError", "MissingModelError", "__version__"]
