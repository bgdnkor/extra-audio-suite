import json

import pytest

from audiosuite.batch import load_batch
from audiosuite.errors import BatchError


def test_json_list_batch(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps([
        {"id": "a", "kind": "tts", "text": "Hello world"},
        {"kind": "music", "prompt": "calm piano", "duration_s": 8, "seed": 3},
    ]))
    jobs = load_batch(p)
    assert len(jobs) == 2
    assert jobs[0]["kind"] == "tts" and jobs[0]["input"] == "Hello world"
    assert jobs[1]["kind"] == "music" and jobs[1]["seed"] == 3
    assert jobs[1]["id"] == "music-002"


def test_json_object_with_jobs(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"jobs": [{"kind": "sfx", "prompt": "coin pickup"}]}))
    jobs = load_batch(p)
    assert jobs[0]["kind"] == "sfx"


def test_csv_batch(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("id,kind,text,prompt,duration_s,seed\nx1,tts,Hi there,,,\ny1,sfx,,laser zap,0.4,7\n")
    jobs = load_batch(p)
    assert jobs[0]["input"] == "Hi there"
    assert jobs[1]["input"] == "laser zap"
    assert jobs[1]["duration_s"] == 0.4 and jobs[1]["seed"] == 7


def test_default_kind_applies(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps([{"text": "Only text"}]))
    jobs = load_batch(p, default_kind="tts")
    assert jobs[0]["kind"] == "tts"


def test_missing_file(tmp_path):
    with pytest.raises(BatchError, match="not found"):
        load_batch(tmp_path / "nope.json")


def test_bad_kind(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps([{"kind": "video", "prompt": "x"}]))
    with pytest.raises(BatchError, match="invalid or missing kind"):
        load_batch(p)


def test_empty_prompt(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps([{"kind": "music", "prompt": "   "}]))
    with pytest.raises(BatchError, match="non-empty"):
        load_batch(p)


def test_negative_duration(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps([{"kind": "sfx", "prompt": "boom", "duration_s": -1}]))
    with pytest.raises(BatchError, match="positive"):
        load_batch(p)


def test_invalid_json(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{not json")
    with pytest.raises(BatchError, match="invalid JSON"):
        load_batch(p)


def test_empty_batch(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("[]")
    with pytest.raises(BatchError, match="no jobs"):
        load_batch(p)


def test_unsupported_extension(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("x")
    with pytest.raises(BatchError, match="unsupported"):
        load_batch(p)
