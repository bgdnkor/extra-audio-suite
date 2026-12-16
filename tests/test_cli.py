import json

import numpy as np

from audiosuite.audio import read_wav
from audiosuite.cli import main
from audiosuite.loudness import integrated_loudness


def _write_batch(path):
    path.write_text(json.dumps({
        "jobs": [
            {"id": "vo", "kind": "tts", "text": "Local audio suite test line."},
            {"id": "bed", "kind": "music", "prompt": "calm ambient pad", "duration_s": 6.0, "seed": 2},
            {"id": "fx", "kind": "sfx", "prompt": "coin pickup", "seed": 4},
        ]
    }))


def test_all_command_end_to_end_offline(tmp_path):
    batch = tmp_path / "batch.json"
    _write_batch(batch)
    out = tmp_path / "out"
    code = main(["all", "--batch", str(batch), "--out", str(out), "--mock"])
    assert code == 0

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["tool"] == "audiosuite"
    assert len(manifest["entries"]) == 3
    required = {
        "id", "kind", "input", "model", "model_source", "model_license", "seed",
        "duration_s", "loudness_before_lufs", "loudness_after_lufs", "target_lufs",
        "runtime_s", "output_file", "output_license",
    }
    for entry in manifest["entries"]:
        assert required.issubset(entry.keys())
        assert entry["model_license"]
        assert entry["output_license"].startswith("MIT")
        assert entry["target_lufs"] == -14.0
        assert abs(entry["loudness_after_lufs"] - (-14.0)) < 0.5
        wav = out / f"{entry['id']}.wav"
        assert wav.is_file()
        samples, fs = read_wav(wav)
        assert fs == entry["sample_rate"]
        assert abs(len(samples) / fs - entry["duration_s"]) < 0.01
        assert abs(integrated_loudness(samples, fs) - (-14.0)) < 0.6


def test_tts_subcommand_default_kind(tmp_path):
    batch = tmp_path / "tts.json"
    batch.write_text(json.dumps([{"id": "line", "text": "Only text, no kind."}]))
    out = tmp_path / "out"
    assert main(["tts", "--batch", str(batch), "--out", str(out), "--mock"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["entries"][0]["kind"] == "tts"


def test_custom_lufs_target(tmp_path):
    batch = tmp_path / "sfx.json"
    batch.write_text(json.dumps([{"id": "fx", "prompt": "laser", "duration_s": 0.5}]))
    out = tmp_path / "out"
    assert main(["sfx", "--batch", str(batch), "--out", str(out), "--lufs", "-18"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert abs(manifest["entries"][0]["loudness_after_lufs"] - (-18.0)) < 0.5


def test_bad_batch_returns_exit_code_2(tmp_path, capsys):
    batch = tmp_path / "bad.json"
    batch.write_text(json.dumps([{"kind": "music", "prompt": ""}]))
    code = main(["all", "--batch", str(batch), "--out", str(tmp_path / "out")])
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_missing_model_returns_exit_code_2(tmp_path, capsys):
    batch = tmp_path / "tts.json"
    batch.write_text(json.dumps([{"id": "a", "text": "Hello"}]))
    code = main([
        "tts", "--batch", str(batch), "--out", str(tmp_path / "out"),
        "--model", str(tmp_path / "missing.onnx"),
    ])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_csv_batch_cli(tmp_path):
    batch = tmp_path / "b.csv"
    batch.write_text("id,kind,prompt,duration_s,seed\ns1,sfx,whoosh,0.4,1\n")
    out = tmp_path / "out"
    assert main(["all", "--batch", str(batch), "--out", str(out)]) == 0
    assert (out / "s1.wav").is_file()
