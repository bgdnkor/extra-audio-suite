"""Command-line interface: ``python -m audiosuite <tts|music|sfx|all>``."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from . import __version__
from .audio import write_wav
from .batch import VALID_KINDS, load_batch
from .errors import AudioSuiteError
from .loudness import normalize_loudness
from .manifest import build_entry, write_manifest
from .music import generate_music
from .sfx import generate_sfx
from .tts import synthesize_tts


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return name or "output"


def _maybe_mp3(wav_path: Path, ffmpeg: str) -> Path:
    mp3_path = wav_path.with_suffix(".mp3")
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-q:a", "2", str(mp3_path)],
        check=True,
    )
    return mp3_path


def run_jobs(
    jobs: List[Dict[str, Any]],
    *,
    out_dir: Path,
    target_lufs: float,
    model_path: str | None,
    mock: bool,
    default_seed: int,
    make_mp3: bool,
    manifest_path: Path | None,
) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") if make_mp3 else None
    if make_mp3 and not ffmpeg:
        raise AudioSuiteError("--mp3 requested but ffmpeg was not found on PATH")

    entries: List[Dict[str, Any]] = []
    used_names: set[str] = set()
    for job in jobs:
        job_id = job["id"]
        base = _safe_name(job_id)
        candidate = base
        n = 2
        while candidate in used_names:
            candidate = f"{base}-{n}"
            n += 1
        used_names.add(candidate)

        seed = int(job.get("seed", default_seed))
        kind = job["kind"]
        t0 = time.perf_counter()

        if kind == "tts":
            res = synthesize_tts(job["input"], model_path=model_path, mock=mock, seed=seed)
            audio, fs = res.audio, res.sample_rate
            model, source, lic = res.model, res.model_source, res.model_license
            extra = {}
        elif kind == "music":
            res = generate_music(job["input"], duration_s=float(job.get("duration_s", 20.0)), seed=seed)
            audio, fs = res.audio, res.sample_rate
            model, source, lic = res.model, res.model_source, res.model_license
            extra = dict(res.meta)
        elif kind == "sfx":
            res = generate_sfx(job["input"], duration_s=job.get("duration_s"), seed=seed)
            audio, fs = res.audio, res.sample_rate
            model, source, lic = res.model, res.model_source, res.model_license
            extra = dict(res.meta)
        else:  # pragma: no cover - validated in batch loader
            raise AudioSuiteError(f"unsupported kind: {kind}")

        normalized, before, after = normalize_loudness(audio, fs, target_lufs=target_lufs)
        wav_path = out_dir / f"{candidate}.wav"
        write_wav(wav_path, normalized, fs)
        runtime = time.perf_counter() - t0

        entry_extra: Dict[str, Any] = dict(extra)
        if make_mp3 and ffmpeg:
            mp3_path = _maybe_mp3(wav_path, ffmpeg)
            entry_extra["mp3_file"] = str(mp3_path)

        entry = build_entry(
            job_id=job_id,
            kind=kind,
            input_value=job["input"],
            output_file=str(wav_path),
            model=model,
            model_source=source,
            model_license=lic,
            seed=seed,
            sample_rate=fs,
            duration_s=len(normalized) / fs,
            loudness_before_lufs=before,
            loudness_after_lufs=after,
            target_lufs=target_lufs,
            runtime_s=runtime,
            extra=entry_extra,
        )
        entries.append(entry)
        print(
            f"[{kind}] {job_id} -> {wav_path.name} "
            f"({entry['duration_s']}s, {before:.1f} -> {after:.1f} LUFS, {runtime:.2f}s)"
        )

    mpath = manifest_path or (out_dir / "manifest.json")
    write_manifest(
        mpath,
        entries,
        meta={
            "target_lufs": target_lufs,
            "mock_tts": bool(mock),
            "model_path": model_path,
            "job_count": len(entries),
        },
    )
    print(f"manifest: {mpath} ({len(entries)} entries)")
    return entries


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="audiosuite",
        description="Offline local audio suite: TTS, loopable background music and SFX.",
    )
    p.add_argument("--version", action="version", version=f"audiosuite {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("tts", "text -> speech WAV"),
        ("music", "prompt -> loopable background music WAV"),
        ("sfx", "prompt -> short sound effect WAV"),
        ("all", "run a mixed batch containing tts/music/sfx jobs"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--batch", required=True, help="JSON or CSV batch file")
        sp.add_argument("--out", required=True, help="output directory")
        sp.add_argument("--manifest", default=None, help="manifest path (default: <out>/manifest.json)")
        sp.add_argument("--lufs", type=float, default=-14.0, help="target integrated loudness (default -14)")
        sp.add_argument("--seed", type=int, default=0, help="default seed (default 0)")
        sp.add_argument("--model", default=None, help="Piper .onnx voice path (TTS)")
        sp.add_argument("--mock", action="store_true", help="force the offline mock TTS path")
        sp.add_argument("--mp3", action="store_true", help="also write MP3 via ffmpeg (if installed)")
    return p


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    default_kind = None if args.command == "all" else args.command
    try:
        jobs = load_batch(args.batch, default_kind=default_kind)
        if args.command != "all":
            for job in jobs:
                job["kind"] = args.command
        run_jobs(
            jobs,
            out_dir=Path(args.out),
            target_lufs=float(args.lufs),
            model_path=args.model,
            mock=bool(args.mock),
            default_seed=int(args.seed),
            make_mp3=bool(args.mp3),
            manifest_path=Path(args.manifest) if args.manifest else None,
        )
    except (AudioSuiteError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
