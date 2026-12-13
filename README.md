# slower-whisper

Turn recordings into timestamped transcripts, subtitles and schema-v2 JSON. Run speech recognition locally from Python, the command line or the API. For a live microphone, send mono PCM over a WebSocket and replace partial results until each segment is final.

This branch contains the **v2 release candidate**. The [installed product checks](docs/INSTALLED_PRODUCT.md) cover Linux on Python 3.12 and 3.13. A published package may lag behind this branch. See [release qualification](docs/releases/RECOVERY.md) for the checks and remaining publication steps.

> **Using earlier redacted exports or the example script?** They can retain original text, including part of an address where matches overlap. Older reports can contain the values removed from view. Keep these files private. [Regenerate from the originals](docs/REDACTION.md) with the current candidate in a new folder and [review the files](docs/PRIVACY.md) before sharing.

[![CI](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/ci.yml/badge.svg)](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/ci.yml)
[![Verify](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/verify.yml/badge.svg)](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/verify.yml)
[![PyPI](https://img.shields.io/pypi/v/slower-whisper)](https://pypi.org/project/slower-whisper/)
[![Python](https://img.shields.io/badge/python-3.12--3.13-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue)](#license)

## Install

Install FFmpeg and libsndfile using your system package manager. The first transcription downloads the selected model unless you have already cached it.

```bash
python -m pip install slower-whisper
```

## Transcribe a file

```python
from transcription import TranscriptionConfig, transcribe_file

config = TranscriptionConfig(model="base", device="cpu", word_timestamps=True)
transcript = transcribe_file("meeting.wav", root="python-output", config=config)
print(transcript.full_text)
for segment in transcript.segments:
    print(segment.start, segment.end, segment.text)
```

Use a fresh output directory to preserve earlier work. The file API replaces outputs with the same name. Base transcription runs locally without an API key. Optional speaker diarization uses gated model weights. The cloud semantic adapters send text to the selected provider, require credentials and may incur charges.

## Optional packages

Install the profiles you need, for example `python -m pip install 'slower-whisper[api,enrich-prosody]'`.

| Extra | What it adds |
|-------|-------------|
| `enrich-basic` | Audio access, energy, pauses and speech rate (`numpy`, `soundfile`) |
| `enrich-prosody` | Basic features plus Praat pitch measurements (`praat-parselmouth`) |
| `emotion` | Emotion models and resampling (`torch`, `torchaudio`, `transformers`, `librosa`) |
| `diarization` | Speaker diarization (`pyannote.audio`) |
| `full` or `enrich` | The four audio extras above |
| `api` | FastAPI service runtime |
| `semantic-local` | Local semantic LLM runtime (PyTorch, Transformers and Accelerate) |
| `semantic-openai` | OpenAI semantic provider SDK |
| `semantic-anthropic` | Anthropic semantic provider SDK |
| `integrations` | LangChain + LlamaIndex adapters |

For a contributor checkout, use uv 0.9.17 or later and run `uv sync --locked --extra dev`. See the [installation matrix](docs/INSTALLED_PRODUCT.md) for isolated package tests and the canonical LangChain and LlamaIndex imports.

## Package Map

| Package | What it is |
|---------|-----------|
| `transcription` | Core Python API — batch, file, streaming, enrichment, post-processing |
| `slower_whisper` | Migration wrapper for the common `faster-whisper` subset (`WhisperModel`, `Segment`, `Word`) |
| `slower-whisper` | CLI — `transcribe`, `enrich`, `benchmark`, `export`, `validate` |

## `faster-whisper` Migration

The wrapper returns an eager segment list. Use keyword arguments and check for missing measurements, including language confidence.

```python
from slower_whisper import WhisperModel

model = WhisperModel("base", device="cpu")
segments, info = model.transcribe("meeting.wav", word_timestamps=True)
print(info.language, info.language_probability)
for segment in segments:
    print(segment.text)
```

See the [parameter and result contract](docs/FASTER_WHISPER_MIGRATION.md) for VAD defaults, supported model names, input formats and errors.

## CLI Quickstart

```bash
mkdir -p raw_audio
cp meeting.wav raw_audio/
slower-whisper transcribe --root . --model base --device cpu --word-timestamps
slower-whisper validate whisper_json/meeting.json
```

## Output and streaming

- **Batch output** includes timestamped segments and a run receipt. JSON schema v2 defines the data format. Text and timing can vary with the model, hardware and decoding settings.
- **Optional audio analysis** adds within-recording speaker labels, prosody or model-estimated emotion. Enable each explicitly.
- **[Live transcription](docs/STREAMING_API.md)** accepts 16 kHz mono PCM S16LE with bounded delivery and authenticated, process-local resume. Use one service worker per instance or strict process affinity. File-based diarization is separate. Live speaker attribution and enrichment are deferred. The experimental [SSE endpoint](docs/STREAMING_API.md#rest-sse-api) is deprecated and returns completed batch segments.
- **[Benchmarks](docs/BENCHMARKS.md)** include smoke fixtures for checking that the runners work. Compare quality and latency only with an identified model, dataset and runtime.

## Documentation

| Start here | Then |
|-----------|------|
| [Quickstart](docs/QUICKSTART.md) | [CLI Reference](docs/CLI_REFERENCE.md) |
| [Python API](docs/API_QUICK_REFERENCE.md) | [Configuration](docs/CONFIGURATION.md) |
| [faster-whisper Migration](docs/FASTER_WHISPER_MIGRATION.md) | [Streaming Architecture](docs/STREAMING_ARCHITECTURE.md) |
| [Post-Processing](docs/POST_PROCESSING.md) | [Benchmarks](docs/BENCHMARKS.md) |

Full docs index: [docs/INDEX.md](docs/INDEX.md) | Vision and strategy: [VISION.md](VISION.md) | Changelog: [CHANGELOG.md](CHANGELOG.md) | Roadmap: [ROADMAP.md](ROADMAP.md)

## Community & Support

- **Issues** — [Bug reports and feature requests](https://github.com/EffortlessMetrics/slower-whisper/issues)
- **Security** — [Report a vulnerability](https://github.com/EffortlessMetrics/slower-whisper/security/advisories/new) (see [SECURITY.md](SECURITY.md))
- **Contributing** — See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, PR process, and coding standards
- **Support** — [Getting help](.github/SUPPORT.md)

## License

Dual-licensed under Apache 2.0 or MIT, at your option. See [LICENSE-APACHE](LICENSE-APACHE) and [LICENSE-MIT](LICENSE-MIT).
