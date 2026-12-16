import os

import numpy as np
import pytest

from audiosuite.errors import MissingModelError
from audiosuite.tts import synthesize_tts


def test_mock_tts_produces_audio():
    res = synthesize_tts("Hello from the offline test suite.", mock=True, seed=1)
    assert res.sample_rate == 22050
    assert res.audio.ndim == 1 and len(res.audio) > 1000
    assert np.max(np.abs(res.audio)) <= 1.0
    assert "mock" in res.model.lower()
    assert "MIT" in res.model_license


def test_mock_tts_is_deterministic():
    a = synthesize_tts("Same words here", mock=True, seed=42).audio
    b = synthesize_tts("Same words here", mock=True, seed=42).audio
    c = synthesize_tts("Same words here", mock=True, seed=43).audio
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_empty_text_raises():
    with pytest.raises(ValueError, match="non-empty"):
        synthesize_tts("   ", mock=True)


def test_missing_model_raises_clear_error(tmp_path):
    missing = tmp_path / "does-not-exist.onnx"
    with pytest.raises(MissingModelError, match="not found"):
        synthesize_tts("Hello", model_path=str(missing), mock=False)


def test_no_model_configured_falls_back_to_mock(monkeypatch):
    monkeypatch.delenv("AUDIOSUITE_PIPER_MODEL", raising=False)
    res = synthesize_tts("Fallback works", mock=False)
    assert "mock" in res.model.lower()


@pytest.mark.skipif(
    not os.environ.get("AUDIOSUITE_TEST_PIPER_MODEL"),
    reason="set AUDIOSUITE_TEST_PIPER_MODEL to run the real Piper voice test",
)
def test_real_piper_voice_if_available():
    res = synthesize_tts(
        "Real local voice test.",
        model_path=os.environ["AUDIOSUITE_TEST_PIPER_MODEL"],
        mock=False,
    )
    assert res.model.startswith("piper:")
    assert len(res.audio) > 5000
    assert "MIT" in res.model_license
