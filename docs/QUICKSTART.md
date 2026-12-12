# Transcribe a recording on the CPU

This guide covers the unreleased v2 candidate on Linux, using Python 3.12 or 3.13. You need FFmpeg and libsndfile. The first run downloads the selected model unless its weights are already cached. Base transcription runs locally without a provider key.

## Install

From a checkout of the candidate, install the project into a fresh environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
ffmpeg -version
slower-whisper --version
```

For a published version use `python -m pip install slower-whisper`. Features and commands can differ by version. The [installation matrix](INSTALLED_PRODUCT.md) describes what each extra adds and which checks use real models.

## Transcribe a file

Start in an empty working directory with `meeting.wav`. In a checkout you can use the short synthetic speech fixture `benchmarks/data/asr/audio/status_update_clean.wav` as `meeting.wav`.

```bash
mkdir -p raw_audio
cp meeting.wav raw_audio/
slower-whisper transcribe --root . --model base --device cpu --word-timestamps
slower-whisper validate whisper_json/meeting.json
slower-whisper export whisper_json/meeting.json --format vtt --output meeting.vtt
```

The CLI normalizes audio in `input_audio/` and writes structured output to `whisper_json/`. Check `transcripts/` for the readable text and subtitles. The final command creates a separate WebVTT file. A silent recording can produce a valid empty transcript.

To inspect the next batch without writing files, add `--dry-run` to `slower-whisper transcribe` or `slower-whisper enrich`. The next transcription run skips loadable JSON files by default. If a previous file cannot be read, the CLI reports the failure and preserves the file. Keep a copy of any edits before rerunning with `--no-skip-existing-json`. See the [CLI reference](CLI_REFERENCE.md) for export formats, retry behavior and optional processing.

## Read the saved transcript

```python
from transcription import load_transcript

meeting = load_transcript("whisper_json/meeting.json")
print(meeting.language, len(meeting.segments))
for segment in meeting.segments:
    print(f"{segment.start:.2f}–{segment.end:.2f}  {segment.text}")
    for word in segment.words or []:
        print(word.start, word.end, word.word)
```

To transcribe the same recording in Python, use a separate project directory. The file API replaces outputs for an existing name each time it runs. Choose a new root to preserve earlier results.

```python
from transcription import TranscriptionConfig, transcribe_file

config = TranscriptionConfig(model="base", device="cpu", word_timestamps=True)
meeting = transcribe_file("meeting.wav", root="python-output", config=config)
print(meeting.full_text)
```

## Choose the next step

- [Python reference](API_QUICK_REFERENCE.md) covers file, bytes and directory input, batch results and saved transcripts.
- [REST service](API_SERVICE.md) accepts complete uploads. One model profile is loaded per worker.
- [Live WebSocket API](STREAMING_API.md) accepts 16 kHz mono PCM and emits revisions that become final. File-based speaker diarization is separate.
- [Model migration](FASTER_WHISPER_MIGRATION.md) lists the supported `WhisperModel` arguments and return values.

Optional cloud semantics send text to a provider. Review [privacy guidance](PRIVACY.md) before using external services or retaining recordings.
