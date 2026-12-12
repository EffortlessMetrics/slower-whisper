# Migrating an existing project

The v1 project reorganization temporarily moved command wrappers into `scripts/`. The v2 candidate removed those wrappers. Use the unified `slower-whisper` CLI from the environment where you installed the package.

## Existing project layout

Keep the project root containing `raw_audio/`. The CLI creates normalized recordings in `input_audio/`, transcript JSON in `whisper_json/` and readable outputs in `transcripts/`. Back up the project before changing processing options or reprocessing existing files.

```bash
slower-whisper transcribe --root . --model base --device cpu
slower-whisper enrich --root . --device cpu --enable-prosody --no-enable-emotion
slower-whisper validate whisper_json/*.json
```

The second command needs the `enrich-prosody` extra. Omit that step for base transcription. A loadable transcript with a matching stem is reused by default. Check whether you need to preserve annotations before forcing a rerun.

## Update integrations

- Use the [v2 migration checklist](MIGRATION_V2.md) for removed entry points, flag changes, batch results and schema checks.
- See [CLI reference](CLI_REFERENCE.md) for current arguments and [configuration](CONFIGURATION.md) for JSON files and environment variables.
- Import the public Python functions from `transcription`. For existing `faster-whisper` callers, check the [supported migration subset](FASTER_WHISPER_MIGRATION.md).
- Start the [API service](API_SERVICE.md) with one worker. Check [container guidance](DOCKER.md) for deployment files under `config/`.
