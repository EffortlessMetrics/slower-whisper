# Enrich one transcript

Use this guide with the [current candidate](CURRENT_STATUS.md). The project
root in these examples contains `whisper_json/meeting1.json` and the matching
normalized mono WAV at `input_audio/meeting1.wav`. Substitute your own stem.
Start with [transcription](QUICKSTART.md) if you only have a recording.

## Check the project

From a checkout, use `uv sync --locked --extra enrich-prosody` and activate
the environment. For an installed wheel, use the
[`enrich-prosody` profile](INSTALLED_PRODUCT.md). The
[synthetic pitch check](AUDIO_ENRICHMENT.md#step-2-check-prosody) works before
you supply a recording.

The following preview selects one project file. Check the selected file
and whether the command would skip it.

```bash
slower-whisper enrich --root . --file meeting1.json --no-enable-emotion --dry-run
```

## Add prosody

The CLI updates the selected JSON **in place**. Keep an original copy outside
`whisper_json/` before you change it. Existing complete measurements are skipped
by default. For this first pass use the original transcript.

```bash
slower-whisper enrich --root . --file meeting1.json --no-enable-emotion
slower-whisper validate whisper_json/meeting1.json
```

Validation checks the document structure. Read each segment’s measurement
status to check the audio pass. This prints segment IDs and pitch without
printing the words.

```python
from transcription import load_transcript

transcript = load_transcript("whisper_json/meeting1.json", strict=True)
for segment in transcript.segments:
    state = segment.audio_state or {}
    status = state.get("extraction_status") or {}
    prosody = state.get("prosody") or {}
    pitch = prosody.get("pitch") or {}
    print(segment.id, status.get("prosody"), pitch.get("mean_hz"))
```

Pitch may be unavailable during silence or unvoiced speech. A missing
measurement is different from a measured zero.

## Add optional emotion estimates

The `emotion` extra adds two model dependencies. First use can download
several gigabytes. Review the [model details and limitations](AUDIO_ENRICHMENT.md)
before using the scores. You can stay with prosody alone.

For an installed CLI, enable both classifiers and refresh the selected JSON.
This also recomputes prosody. Use a copy of your project if you want to
keep the previous results.

```bash
slower-whisper enrich --root . --file meeting1.json --enable-emotion --enable-categorical-emotion --no-skip-existing --device cpu
slower-whisper validate whisper_json/meeting1.json
```

Check `extraction_status.emotion_dimensional` and
`extraction_status.emotion_categorical` inside each segment’s `audio_state`.
One measurement can succeed while the other fails. See
[partial results](CLI_REFERENCE.md) for retry behavior.

## Write a separate copy from a checkout

The [example script](../examples/emotion_integration.py) runs the two
emotion classifiers on CPU. It leaves the source alone and writes a new
set of audio measurements without prosody. It requires all segments to
succeed before it replaces its output file. Run from the repository root.

```bash
uv sync --locked --extra enrich-prosody --extra emotion
uv run --locked --extra emotion python examples/emotion_integration.py enrich whisper_json/meeting1.json input_audio/meeting1.wav --output review/meeting1.json
uv run --locked slower-whisper validate review/meeting1.json
uv run --locked python examples/emotion_integration.py analyze review/meeting1.json
```

The summary counts classified segments and reports the mean of each available
dimension. It cannot establish how someone felt. Keep the transcript and
derived files private. Older example files can lack measurement status.
Verify the original run before relying on those scores.

## If a step fails

- Check that both files use the same stem and time base. The CLI expects the
  WAV generated during transcription.
- Check [model locations](MODEL_CACHE.md) and available disk space. To try
  again after a partial result, run the same command with `--no-skip-existing`.
- Review the [audio state fields](SCHEMA.md) and
  [troubleshooting guide](TROUBLESHOOTING.md) for missing values.
