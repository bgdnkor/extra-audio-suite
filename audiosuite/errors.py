"""Clear, typed errors for the audio suite."""


class AudioSuiteError(Exception):
    """Base class for all audio-suite errors."""


class BatchError(AudioSuiteError):
    """Raised when a batch file is malformed or a job is invalid."""


class MissingModelError(AudioSuiteError):
    """Raised when a requested model/voice file or runtime is unavailable."""
