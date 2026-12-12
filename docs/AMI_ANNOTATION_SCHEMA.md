# AMI annotation JSON

Save one UTF-8 JSON object per meeting at `ami/annotations/<id>.json` under the [benchmark root](AMI_SETUP.md). The file stem matches the recording ID. The reader accepts `audio/<id>.wav` and `audio/<id>.Mix-Headset.wav`. Keep exactly one audio file per ID.

## Choose reference fields for your task

| Task | Input |
| --- | --- |
| Local semantic benchmark | Nonblank `transcript` and `summary` strings. See [semantic gold data](SEMANTIC_BENCHMARK.md) for tag scoring. |
| Word error rate in the combined evaluator | The reference `transcript` used for scoring |
| Diarization error rate | Reference turns in `rttm/<id>.rttm` or a `speakers` array. RTTM takes precedence. |
| Incremental transcription timing | The selected audio. Timing does not score transcript or summary quality. |

The optional `meeting_id` must agree with the filename. Use an object for `metadata`. Keep attribution, the corpus release identifier, the annotation source and any conversion notes alongside your selection.

## Example

For a file named `ES2002a.json`, the following illustrative annotation has simultaneous speech between 1.3 and 1.7 seconds. Use independently prepared references for actual evaluation.

```json
{
  "meeting_id": "ES2002a",
  "transcript": "Shall we meet on Friday? Friday works.",
  "summary": "The team agreed to meet on Friday.",
  "speakers": [
    {"speaker_id": "A", "start": 0.0, "end": 1.7},
    {"speaker_id": "B", "start": 1.3, "end": 2.4}
  ],
  "metadata": {"num_speakers": 2}
}
```

Times are seconds relative to the start of the file. Use finite, nonnegative starts and strictly later ends. Keep simultaneous turns separate, including turns with the same start and end. Retain one consistent label per speaker within the meeting.

An older speaker-grouped format also works. The following object describes the same turns.

```json
{
  "speakers": [
    {"id": "A", "segments": [{"start": 0.0, "end": 1.7}]},
    {"id": "B", "segments": [{"start": 1.3, "end": 2.4}]}
  ]
}
```

## Existing annotations

The reader recognizes `reference_transcript`, `reference_summary` and `reference_speakers` in memory. If a current field and its older alias disagree, resolve the conflict from the original reference. A reader cannot choose one without changing what is being measured.

To preview a conversion and verify the test split, run these commands from the repository root.

```bash
uv run --locked python scripts/fix_ami_annotations.py --dry-run
./scripts/verify_ami_setup.sh --track semantic
```

Conversion is optional. If you need the short field names in another tool, keep an original copy and run the first command without `--dry-run`. It renames the recognized aliases, preserves meeting IDs, participants and other metadata, and replaces each changed file after writing the complete JSON. Files with conflicting fields stay untouched. Use `--annotations-dir PATH` for a separate working copy.

See [AMI setup](AMI_SETUP.md) for the headset layout and [directory troubleshooting](AMI_DIRECTORY_LAYOUT.md) for split selection.
