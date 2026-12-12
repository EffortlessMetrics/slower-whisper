# Migrating from v1 to the v2 candidate

The installed package version and the transcript schema version are separate. Check `slower-whisper --version` and test the distribution you intend to deploy. This guide covers the unreleased branch. See [installed profiles](INSTALLED_PRODUCT.md) for the tested environments and dependencies.

## Before changing versions

1. Retain your previous environment, recordings, transcript JSON, configuration and any manual corrections.
2. Test in a separate project root. Include short speech, silence, non-ASCII filenames and any formats your clients consume.
3. Install the candidate with just the extras you need. Recheck model access and file locations. An old package index version may lack changes from this branch.

## CLI changes

The left column records removed v1 names for locating old automation. Only the right column applies to current work.

| Historical name removed in v2 | Current interface |
| --- | --- |
| `transcribe_pipeline.py` | `slower-whisper transcribe --root .` |
| `audio_enrich.py` | `slower-whisper enrich --root .` |
| `slower-whisper-enrich` | `slower-whisper enrich` |
| `--enrich-config` | `--config` on the selected command |

The old scripts were removed from the repository root and from `scripts/`. Use `--root` to select a project containing `raw_audio/`. To change configuration, pass the stage's JSON file to that subcommand.

```bash
slower-whisper transcribe --root . --config transcription.json --device cpu
slower-whisper enrich --root . --config enrichment.json --device cpu
slower-whisper validate whisper_json/*.json
```

See [configuration](CONFIGURATION.md) for fields. Review nonzero exits. A malformed prior transcript is preserved and reported as a failure. Force reprocessing with `--no-skip-existing-json` only after backing up edits.

## API changes

- [Python directory functions](API_QUICK_REFERENCE.md#batch-processing-results) return lists of transcripts. Use `run_pipeline` for per-file processing outcomes. Use `transcribe_bytes(data, config, file_name="meeting.wav")` to identify byte input.
- [Migration wrapper](FASTER_WHISPER_MIGRATION.md) covers a documented subset. Segments are eager and missing language confidence can be `None`. Check each optional argument before switching a production workload.
- [Batch HTTP](API_SERVICE.md) reuses the configured model. Omit overrides or match the active profile. Use `/health/ready` for readiness.
- [WebSocket](STREAMING_API.md) accepts mono 16 kHz PCM S16LE. Keep one active writer, save the current attachment token and track the last accepted event ID. Reconnect requires the same live process. Optional live speaker and enrichment features are outside the stable subset.
- The experimental `POST /transcribe/stream` SSE endpoint is deprecated. It delivers completed batch results. Existing consumers should read `FINALIZED`, `SESSION_ENDED` and terminal `ERROR` messages. Switch to `/stream` for live revisions.

## Schema changes

Read existing transcripts with `load_transcript` and validate any converted files with the [shipped schema](SCHEMA.md). A successful legacy load alone does not establish v2 conformance. Consumers should accept missing optional enrichment, speaker and word timing fields, as well as a valid transcript with no speech. Use native segment timestamps and verify any exported subtitles against the recording.

## Testing your migration

Run the [CPU quickstart](QUICKSTART.md) in the copy. Check validation, the expected file count, nonempty speech results, empty silence results and the metadata needed by downstream tools. Run the batch a second time and confirm that existing work is reused. Exercise any optional feature with its own dependencies. Keep the previous environment and data copy until the new outputs have passed those checks.

For rollback, restore the pinned prior environment and point it at the original data copy. Avoid mixing old and newly written outputs in one project root.
