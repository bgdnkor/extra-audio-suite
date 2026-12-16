"""Batch file parsing (JSON or CSV) and job validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from .errors import BatchError

VALID_KINDS = ("tts", "music", "sfx")


def _clean_job(raw: Dict[str, Any], index: int, default_kind: str | None) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise BatchError(f"job #{index}: expected an object, got {type(raw).__name__}")
    kind = str(raw.get("kind") or default_kind or "").strip().lower()
    if kind not in VALID_KINDS:
        raise BatchError(
            f"job #{index}: invalid or missing kind {kind!r}; expected one of {', '.join(VALID_KINDS)}"
        )
    text = raw.get("text")
    prompt = raw.get("prompt")
    input_value = raw.get("input")
    if kind == "tts":
        value = text if text not in (None, "") else (input_value if input_value not in (None, "") else prompt)
    else:
        value = prompt if prompt not in (None, "") else (input_value if input_value not in (None, "") else text)
    if value is None or not str(value).strip():
        field = "text" if kind == "tts" else "prompt"
        raise BatchError(f"job #{index}: {field} must be a non-empty string")
    job: Dict[str, Any] = {
        "id": str(raw.get("id") or f"{kind}-{index + 1:03d}"),
        "kind": kind,
        "input": str(value).strip(),
    }
    if raw.get("seed") not in (None, ""):
        try:
            job["seed"] = int(raw["seed"])
        except (TypeError, ValueError) as exc:
            raise BatchError(f"job #{index}: seed must be an integer") from exc
    if raw.get("duration_s") not in (None, ""):
        try:
            job["duration_s"] = float(raw["duration_s"])
        except (TypeError, ValueError) as exc:
            raise BatchError(f"job #{index}: duration_s must be a number") from exc
        if job["duration_s"] <= 0:
            raise BatchError(f"job #{index}: duration_s must be positive")
    return job


def load_batch(path: str | Path, default_kind: str | None = None) -> List[Dict[str, Any]]:
    """Load and validate a JSON or CSV batch file.

    JSON: either a list of job objects or ``{"jobs": [...]}``.
    CSV: header row with ``id,kind,text,prompt,duration_s,seed`` (any subset).
    """
    p = Path(path)
    if not p.is_file():
        raise BatchError(f"batch file not found: {p}")
    suffix = p.suffix.lower()
    try:
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "jobs" not in data:
                    raise BatchError("JSON batch object must contain a 'jobs' list")
                data = data["jobs"]
            if not isinstance(data, list):
                raise BatchError("JSON batch must be a list of jobs or {'jobs': [...]}")
            raw_jobs = data
        elif suffix == ".csv":
            with p.open("r", encoding="utf-8", newline="") as fh:
                raw_jobs = [dict(row) for row in csv.DictReader(fh)]
        else:
            raise BatchError(f"unsupported batch format {suffix!r}; use .json or .csv")
    except json.JSONDecodeError as exc:
        raise BatchError(f"invalid JSON in {p}: {exc}") from exc

    if not raw_jobs:
        raise BatchError(f"batch file {p} contains no jobs")
    return [_clean_job(raw, i, default_kind) for i, raw in enumerate(raw_jobs)]
