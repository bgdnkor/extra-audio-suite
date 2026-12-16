"""Manifest entry construction and serialization."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from . import __version__

OUTPUT_LICENSE = "MIT (generated audio is original work of this pipeline)"


def build_entry(
    *,
    job_id: str,
    kind: str,
    input_value: str,
    output_file: str,
    model: str,
    model_source: str,
    model_license: str,
    seed: int,
    sample_rate: int,
    duration_s: float,
    loudness_before_lufs: float,
    loudness_after_lufs: float,
    target_lufs: float,
    runtime_s: float,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {
        "id": job_id,
        "kind": kind,
        "input": input_value,
        "output_file": output_file,
        "model": model,
        "model_source": model_source,
        "model_license": model_license,
        "seed": seed,
        "sample_rate": sample_rate,
        "duration_s": round(duration_s, 3),
        "loudness_before_lufs": round(loudness_before_lufs, 2)
        if loudness_before_lufs != float("-inf")
        else None,
        "loudness_after_lufs": round(loudness_after_lufs, 2)
        if loudness_after_lufs != float("-inf")
        else None,
        "target_lufs": target_lufs,
        "runtime_s": round(runtime_s, 3),
        "output_license": OUTPUT_LICENSE,
    }
    if extra:
        entry.update(extra)
    return entry


def write_manifest(path: str | Path, entries: List[Dict[str, Any]], meta: Dict[str, Any] | None = None) -> None:
    payload: Dict[str, Any] = {
        "tool": "audiosuite",
        "version": __version__,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "entries": entries,
    }
    if meta:
        payload["run"] = meta
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
