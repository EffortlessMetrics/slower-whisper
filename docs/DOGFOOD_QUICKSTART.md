# Check one recording

Use `slower-whisper-dogfood` to exercise one file and inspect the resulting
transcript and speaker labels. Install the [base package](INSTALLED_PRODUCT.md),
FFmpeg and libsndfile. The command uses the tiny model by default and can
download weights on first use. Device and precision appear on stderr.
From a checkout, prefix commands with `uv run` or use `./scripts/dogfood.sh`
with the same arguments.

## Transcribe one local file

Use a fresh project directory. The command writes the selected recording and
its outputs under the project root. A fresh run can replace outputs for that
name. If a different recording occupies the same path under `raw_audio`, the
check stops before transcription. Other recordings are left alone.

```bash
slower-whisper-dogfood --file meeting.wav --root review --model tiny --device cpu \
  --no-diarization --save-results review/results.json
slower-whisper validate review/whisper_json/meeting.json
```

Use `--model base` or another supported model to change the recognition model.
The default device is `auto`. For speaker labels, install the
[diarization profile and configure model access](DOGFOOD_SETUP.md). Labeling
is enabled by default for recordings. The custom file option does not assume
that there are two speakers.

## Reopen a saved result

```bash
slower-whisper-dogfood --file meeting.wav --root review --skip-transcribe \
  --save-results review/replay.json
```

This reads the project JSON without preparing audio, loading a model or
requiring the original recording. The filename identifies the transcript.
File transcription can replace spaces with underscores. The command also
looks for an older batch result with the original stem when that file is missing. Keep the report
separate from the recording, transcript and subtitles.

## Exercise the pipeline without a recording

```bash
slower-whisper-dogfood --sample synthetic --device cpu --root tone-check
```

The generated WAV contains alternating tones and no speech. Labeling is off
by default for this check. An empty transcript is valid. Neither words nor
speaker boundaries from a tone test establish accuracy on human speech.

## Interpret the report

- `diarization_stats.diarization_status` records the result in the transcript.
  If a new run requests labels and the model skips or fails, the command
  reports failure after retaining available outputs. Check model access and
  dependencies. `--skip-transcribe` can inspect those outputs separately.
- Duration uses the recorded audio length when present and includes the
  furthest segment end. A turn here is a run of adjacent segments with the
  same label. An unlabeled gap breaks a run. The preview has at most 20 labels.
- Speech time sums labeled segment durations. Concurrent speech can count
  toward more than one speaker. Coverage is the fraction of labeled segments.
  The legacy `quality_checks` flags are heuristics. Use a labeled reference and
  the [benchmark guide](BENCHMARKS.md) for error rates.
- The report contains local cache paths, the filename, timing, labels and
  optional analysis. Review it before sharing.

## Optional online analysis

Analysis stays local by default even if a provider key is present. This changes
the earlier automatic behavior. `--skip-llm` remains valid. To send rendered
transcript text, including timestamps and any audio cues, to Anthropic, install
`slower-whisper[semantic-anthropic]`, configure `ANTHROPIC_API_KEY` and select
`--with-llm`. The provider may charge for the request. Analysis defaults to
`claude-sonnet-4-6`. Set `ANTHROPIC_MODEL` to select another model available
to your account.

```bash
slower-whisper-dogfood --file meeting.wav --root review --skip-transcribe \
  --with-llm --save-results review/analysis.json
```

The optional analysis requires nonempty text. A provider failure returns a
nonzero status. The existing transcript remains available locally.
