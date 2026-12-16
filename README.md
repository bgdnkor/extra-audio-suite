# Local Audio Suite — offline TTS + loopable music + SFX

An offline-first audio pipeline for small video production. One CLI produces
text-to-speech voiceover, loopable background music from a text prompt, and
short sound effects — all locally on a modest CPU, with commercial-safe
licenses and a manifest for every output.

**License:** MIT (see `LICENSE`). **Python:** 3.11+ (tested on 3.12.16).

## Quick start

```bash
pip install -r requirements.txt          # numpy only
python -m pytest                         # 53 tests, fully offline (mock TTS)
```

Real neural TTS (optional, ~63 MB voice download, MIT):

```bash
pip install piper-tts
curl -L -o en_US-lessac-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
curl -L -o en_US-lessac-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

python -m audiosuite all --batch samples/batch_all.json --out out \
  --model en_US-lessac-medium.onnx --mp3
```

Without `--model` (or with `--mock`) the TTS pipeline uses a deterministic
offline mock voice, so CI and tests never download weights.

## CLI

```text
python -m audiosuite <tts|music|sfx|all> --batch FILE --out DIR [options]

  --lufs FLOAT     target integrated loudness (default -14.0 LUFS)
  --seed INT       default seed for deterministic jobs (default 0)
  --model PATH     Piper .onnx voice (TTS); omit for mock
  --mock           force the offline mock TTS path
  --mp3            also write MP3 via ffmpeg (if installed)
  --manifest PATH  manifest path (default <out>/manifest.json)
```

Batch input is JSON (`[{"id","kind","text"|"prompt","duration_s","seed"}, ...]`
or `{"jobs": [...]}`) or CSV (`id,kind,text,prompt,duration_s,seed`). Each
output gets a manifest entry with: `input`, `model`, `model_source`,
`model_license`, `seed`, `sample_rate`, `duration_s`, `loudness_before_lufs`,
`loudness_after_lufs`, `target_lufs`, `runtime_s`, `output_file`,
`output_license`. Bad input, unknown kinds and missing models exit with code 2
and a clear message.

## Model choices and license reasoning

| Pipeline | Model / engine | Source | License | Why |
|---|---|---|---|---|
| TTS | Piper `en_US-lessac-medium` (ONNX, CPU) | `rhasspy/piper-voices` on Hugging Face; `piper-tts` on PyPI | **MIT** (code and voice repo) | Fast on CPU, small (~63 MB), clean MIT terms for both code and weights. |
| Music | `audiosuite-procedural-music-v1` — original DSP synth, **no weights** | `audiosuite/music.py` | **MIT** (our code) | Most open music generators ship non-commercial weights: MusicGen is CC-BY-NC 4.0, Stable Audio Open uses a custom community licence. A weight-free synth is unambiguously commercial-safe. |
| SFX | `audiosuite-procedural-sfx-v1` — original DSP synth, **no weights** | `audiosuite/sfx.py` | **MIT** (our code) | Same reason; short effects do not need a large model. |

**Voice cloning:** not offered by this pipeline. If you extend it with a
cloning model, restrict it to your own voice or voices with documented consent
and keep the warning in your README.

No paid APIs, cloud generation services, credentials or network calls are used
at generation time.

## Loudness normalization

Every output is normalized to **-14 LUFS** (configurable with `--lufs`).
`audiosuite/loudness.py` implements ITU-R BS.1770-4 from scratch in NumPy:
K-weighting (high-shelf + high-pass biquads), 400 ms blocks with 75 % overlap,
absolute -70 LUFS gate and relative -10 LU gate. The manifest records measured
before/after values.

Validation: a 1 kHz, -20 dBFS sine measures **-23.05 LUFS** with our code and
**-23.0 LUFS** with `ffmpeg ebur128`. All five sample outputs measure
**-13.9 LUFS** in `ffmpeg ebur128` (target -14.0, tolerance ±0.5 LU in tests).
Signals shorter than one 400 ms block are zero-padded to one block for
measurement; this is documented behaviour.

## Measured runtime and hardware

Test machine: AMD EPYC 9J14, 4 vCPU (shared container), Python 3.12.16,
NumPy 2.5.5, CPU only, no GPU.

| Job | Audio length | Runtime | Speed vs realtime | Peak RSS |
|---|---|---|---|---|
| TTS (Piper medium) | 9.58 s | 1.29 s | 0.13× (≈7.4× faster) | 339 MB |
| Music (20 s prompt) | 19.29 s | 1.31 s | 0.07× (≈14.8× faster) | 61 MB |
| SFX (0.5–1.2 s) | 0.5–1.2 s | 0.02–0.09 s | — | < 60 MB |

Well within the "ordinary CPU / ≤ 4 GB VRAM" requirement (no GPU used).

## Sample outputs

Generated with the exact commands below (see `samples/manifest.json`):

```bash
python -m audiosuite all --batch samples/batch_all.json --out samples \
  --model en_US-lessac-medium.onnx --mp3
```

- `samples/vo_intro.wav` — TTS line, 9.58 s, Piper `en_US-lessac-medium`
- `samples/music_loop.wav` — 19.29 s seamless loop, 112 bpm A minor synthwave
- `samples/sfx_coin.wav`, `samples/sfx_whoosh.wav`, `samples/sfx_explosion.wav`
- MP3 versions of each (via ffmpeg) and `samples/manifest.json`

Music loops are built with wrap-around mixing: every note/drum tail that runs
past the end is added back at the start, so the loop point is mathematically
seamless (no fade-out/fade-in). Loop length is quantized to whole 4/4 bars.

## Tests

`python -m pytest` → **53 passed, 1 skipped** in ~1.5 s, fully offline.
Covered: batch parsing (JSON/CSV/errors), manifest fields, loudness target
tolerance on synthetic audio, short-signal and stereo gating behaviour,
missing-model and bad-input errors, deterministic mock TTS, music loop length
and boundary content, SFX classification/durations, CLI end-to-end and exit
codes. The skipped test is the opt-in real Piper voice test
(`AUDIOSUITE_TEST_PIPER_MODEL=/path/to/voice.onnx`).

## Known limitations (honest notes)

- Music and SFX are **procedural DSP synthesis**, not neural generation. They
  are clean, loopable and license-safe, but timbres are synth-style rather than
  realistic instruments/vocals.
- TTS ships one English voice (`en_US-lessac-medium`); other Piper voices work
  by passing `--model` but are not bundled.
- Output is mono 16-bit PCM WAV. MP3 requires `ffmpeg` on `PATH`.
- Loudness normalization uses a gentle `tanh` limiter only when linear gain
  would exceed full scale; very dense material may land slightly under target.
- No voice cloning feature (see above).

## Layout

```text
audiosuite/   cli, batch, loudness, tts, music, sfx, manifest, audio, errors
tests/        offline pytest suite
samples/      sample batch files, generated audio and manifest
LICENSES.md   third-party model/asset license details
```
