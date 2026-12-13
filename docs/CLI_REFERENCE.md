# CLI Reference

This document describes the unified `slower-whisper` CLI and its subcommands.

Run `slower-whisper --help` for the full set of commands in your installation. The [CPU quickstart](QUICKSTART.md) uses the unreleased v2 candidate. This page covers the main file-processing commands.

- `slower-whisper transcribe` — Stage 1 transcription
- `slower-whisper enrich` — Stage 2 enrichment (prosody/emotion)
- `slower-whisper cache` — Inspect or clear model caches
- `slower-whisper samples` — List/download/copy/generate sample datasets
- `slower-whisper export` — Convert a saved transcript to CSV, HTML, TextGrid or WebVTT
- `slower-whisper validate` — Check one or more transcript files against a JSON schema

---

If a command name is close to a known command, the CLI suggests a spelling on stderr. It exits with status 2 and leaves the correction to you.

## Installation & Entry Points

```toml
[project.scripts]
slower-whisper = "transcription.cli:main"
```

Install with uv (recommended):

```bash
# Transcription-only deps
uv sync

# Full stack (transcribe + enrich)
uv sync --extra full

# Development helpers
uv sync --extra dev
```

Or with pip:

```bash
pip install -e .            # base
pip install -e ".[full]"    # full stack
pip install -e ".[dev]"     # dev tools
```

Verify:

```bash
which slower-whisper
slower-whisper --help
```

---

## Preview a batch

```bash
slower-whisper transcribe --root ./project --dry-run
slower-whisper enrich --root ./project --dry-run
```

Use `--dry-run` with the same configuration and flags as the planned run. It reads directory entries, transcript JSON and audio metadata without loading a model, resolving a device or creating outputs. An empty project reports zero planned files. A duplicate raw stem, missing audio for an enrichment input, or unreadable JSON selected for reuse makes the preview exit with code 1.

Each row names the work for that input. For example, `[normalize + transcribe]` means the source needs conversion before ASR. `[diarize]` and `[chunk]` reuse the transcript. `[metadata]` means the existing audio features can be reused while requested annotations are updated. `[skip]` files and failures are excluded from the total.

Duration is recording length, counted once per planned file. WAV headers work without FFmpeg. For compressed media, a local `ffprobe` query reads the duration when available. Unknown lengths are counted separately. The preview cannot guarantee that conversion or inference will succeed or predict their running time.

## Command: `slower-whisper transcribe`

Transcribe audio under a project root (creates/uses `raw_audio/`, `input_audio/`, `whisper_json/`, `transcripts/`).

```bash
slower-whisper transcribe --help
```

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--root PATH` | `.` | Project root containing `raw_audio/` and output folders |
| `--dry-run` | Off | List planned work, skips, failures and estimated audio duration without writing outputs |
| `--config FILE` | `None` | Transcription [configuration](CONFIGURATION.md#configuration-file-formats) as JSON or YAML |
| `--model NAME` | `large-v3` | Whisper model |
| `--device {auto,cuda,cpu}` | `auto` | Device for ASR (Whisper) inference |
| `--compute-type TYPE` | auto | faster-whisper compute type (float16, float32, int8, int8_float16) |
| `--language CODE` | auto | Force language (e.g. `en`) |
| `--task {transcribe,translate}` | `transcribe` | Whisper task |
| `--vad-min-silence-ms INT` | `500` | Minimum silence to split segments |
| `--beam-size INT` | `5` | Beam search size |
| `--word-timestamps / --no-word-timestamps` | `False` | Extract word-level timestamps (v1.8+) |
| `--skip-existing-json / --no-skip-existing-json` | `True` | Skip files with existing, loadable transcript JSON |
| `--enable-diarization` | `False` | Run experimental speaker diarization (pyannote) |
| `--diarization-device {auto,cuda,cpu}` | `auto` | Device for diarization (auto selects cuda if available) |
| `--min-speakers INT` | `None` | Speaker count hint (min) |
| `--max-speakers INT` | `None` | Speaker count hint (max) |
| `--overlap-threshold FLOAT` | `0.3` | Min overlap ratio to assign a speaker |

FFmpeg builds each replacement in a temporary file. If conversion fails, the previous WAV and transcript are preserved. That input counts as a failure even if an older WAV exists. Correct the source and retry. A batch with only failed conversions or existing transcripts does not load an ASR model.

An updated source can refresh the normalized WAV while `--skip-existing-json` still reuses an existing transcript. Use `--no-skip-existing-json` when replacing the recording itself. Keep a backup of any transcript edits before doing this.

When resuming with `--skip-existing-json`, an existing transcript must load
successfully before it counts as skipped. Unreadable output (for example, truncated
JSON left by an interrupted write) is reported as a per-file failure, and the
batch continues with other files. The CLI exits with code `1` if any file fails.
The failed output is preserved. Inspect it before explicitly reprocessing with
`--no-skip-existing-json`. Resume accepts legacy transcripts. Use
`slower-whisper validate` for a full schema check.

Each output file is replaced atomically after the write succeeds. A new batch
writes JSON after TXT and SRT so an interrupted first write can be retried.
An interruption between replacements can leave the formats at different
revisions. Reprocess the file to bring all three back into sync.

**Examples**

```bash
# Fast start (auto language)
slower-whisper transcribe

# CPU-only with safer quantization
slower-whisper transcribe --device cpu --compute-type int8

# Diarization with hints
slower-whisper transcribe --enable-diarization --min-speakers 2 --max-speakers 4

# Override the configuration file language for this run
slower-whisper transcribe --config config/transcribe.json --language en
```

---

## Command: `slower-whisper enrich`

Use transcripts from `whisper_json/`. A matching WAV in `input_audio/` is required for new audio measurements. You can add text annotations or reuse existing audio measurements after removing the WAV.

To update one transcript in place, pass its filename, its `whisper_json/` path
relative to the project, or its full path inside that directory. A missing
file, a symlink or a path outside the directory stops the command. The usual
skip rules apply. Use `--no-skip-existing` to recalculate existing features.

```bash
slower-whisper enrich --help
```

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--root PATH` | `.` | Project root |
| `--file JSON` | All project transcripts | Preview or enrich just the selected transcript |
| `--dry-run` | Off | List planned work, skips, failures and estimated audio duration without writing outputs |
| `--config FILE` | `None` | Enrichment [configuration](CONFIGURATION.md#configuration-file-formats) as JSON or YAML |
| `--cache / --no-cache` | Off | [Reuse derived measurements](CONFIGURATION.md#reuse-segment-measurements) on disk. To revisit complete transcripts also pass `--no-skip-existing` |
| `--max-workers N` | `1` | Limit [concurrent segment reads and prosody calculations](PERFORMANCE.md#segment-enrichment) to 1–32. Emotion inference stays serial |
| `--skip-existing / --no-skip-existing` | `True` | Reuse complete audio features and fill missing requested annotations |
| `--enable-prosody / --no-enable-prosody` | `True` | Extract prosody features |
| `--enable-emotion / --no-enable-emotion` | `True` | Extract dimensional emotion |
| `--enable-categorical-emotion / --no-enable-categorical-emotion` | `False` | Extract categorical emotions (slower) |
| `--enable-semantics / --no-enable-semantics` | `False` | Add local keyword annotations to the transcript |
| `--enable-turn-metadata / --no-enable-turn-metadata` | `True` | Annotate speaker turns |
| `--enable-speaker-stats / --no-enable-speaker-stats` | `True` | Compute speaker aggregates |
| `--enable-speaker-analytics / --no-enable-speaker-analytics` | `None` | Enable both turn metadata and speaker stats (overrides individual flags) |
| `--device {auto,cpu,cuda}` | `cpu` | Device for emotion model inference |
| `--pause-threshold FLOAT` | `None` | Min pause (seconds) to split turns for same speaker |

When every segment reports an audio extraction error and no requested feature
succeeds, the command counts that file as failed, leaves its JSON unchanged
and continues with other files. It exits with status 1 for a failed batch
member. Correct the input or model installation and rerun. The default
resume behavior also retries older transcripts containing only failed audio
states. A successful measurement on any segment keeps the partial result
usable. Inspect `audio_state.extraction_status` for individual failures.
Use `--no-skip-existing` to refresh partial results.

**Examples**

```bash
# Default enrichment (prosody + dimensional emotion)
slower-whisper enrich

# Prosody only
slower-whisper enrich --no-enable-emotion

# Preview one recording in a different project
slower-whisper enrich --root project --file whisper_json/test.json --no-enable-emotion --dry-run

# Categorical emotion on GPU
slower-whisper enrich --enable-categorical-emotion --device cuda

# Respect existing audio_state and use a config file
slower-whisper enrich --config config/enrich.json --skip-existing

# Enable speaker analytics (turn metadata + speaker stats)
slower-whisper enrich --enable-speaker-analytics

# Add keyword tags without opening audio or running an emotion model
slower-whisper enrich --enable-semantics --no-enable-speaker-analytics \
  --no-enable-prosody --no-enable-emotion --no-enable-categorical-emotion
```

---

## Command: `slower-whisper validate`

Check one or more transcript files against the bundled v2 JSON Schema, or
supply a schema file with `--schema PATH`. No audio, ASR model or server is needed.

```bash
slower-whisper validate whisper_json/meeting.json
slower-whisper validate whisper_json/*.json --schema transcription/schemas/transcript-v2.schema.json
```

On success the command prints the number of valid transcripts and the schema
path, then exits with code `0`. A validation failure prints the file and
diagnostics and exits with code `1`. Missing files, unreadable JSON and
nonfinite numbers are reported alongside schema failures in input order.
The bundled validator also requires a distinct nonnegative integer ID for
each segment. This protects citations when two segments have different text
and the same ID. One schema is used for the entire batch. A custom schema may specify its
draft using `$schema`. The default is Draft 7.
The [runnable example](../examples/export_validate_example.sh)
checks both outcomes using a small fixture.

## Command: `slower-whisper export`

Convert a saved transcript into one output file. Choose the required
`--format` from `csv`, `html`, `textgrid` and `vtt`. The default output
replaces the input extension with `.csv`, `.html`, `.TextGrid` or `.vtt`.
Use `--output PATH` to choose another destination. Select a different file from
the source transcript. The CLI rejects aliases including hard links. A writer
replaces an existing file only after the whole export has been written and
closed successfully.

```bash
slower-whisper export whisper_json/meeting.json --format vtt
slower-whisper export whisper_json/meeting.json --format html
slower-whisper export whisper_json/meeting.json --format csv --unit turns --output turns.csv
```

The default `--unit segments` emits one row or cue per ASR segment.
`--unit turns` uses speaker turns when present and falls back to segments
otherwise. The command prints the output path when it succeeds.

Open the HTML file offline or print it from your browser. It contains the
transcript, speaker labels, timestamps and styles in one file. Text and
speakers follow their own reading direction. Timestamps stay left to right.
The file includes the source filename and transcript text, so share it only
with people authorized to read the transcript.

The HTML, CSV and WebVTT writers process one row at a time. Loading the source
JSON still requires memory proportional to its size.

### Praat TextGrid

`slower-whisper export whisper_json/meeting.json --format textgrid` writes a
long-format TextGrid. Each interval tier spans the recording from zero to the
latest annotation. Pauses have empty labels. Overlaps use additional tiers
such as `segments_2` so Praat can preserve simultaneous speech. Touching
intervals share a tier.

A zero-duration annotation goes on the `segments_points` point tier. Duplicate
points at the same time use additional numbered tiers. With `--unit turns`,
the tier names start with `turns` when the transcript has turns. Read all
tiers when collecting annotations. Each nonempty label starts with the
speaker followed by a colon.

Times are in seconds. The writer keeps sub-microsecond differences and
doubles literal quotation marks for Praat. It normalizes line endings to LF.
Negative, reversed or nonfinite times and NUL characters in labels fail the
export. An empty transcript produces no tiers.

---

## Command: `slower-whisper outcomes`

Find decisions, action items, risks, commitments and questions. The default
uses local rules. `list` always stays local and only accepts the baseline
backend. Use `extract` for JSON, a file or a model request.

```bash
slower-whisper outcomes list whisper_json/call.json --type decision
slower-whisper outcomes extract whisper_json/call.json --json
slower-whisper outcomes extract whisper_json/call.json -o reports/outcomes.json
```

Use `--no-dedupe` to retain similar items. `--output` and `-o` write JSON,
create missing parents and replace an existing report only after a successful
extraction. Keep reports outside `whisper_json`. Never use the input as the
output.

### Optional outcome models

- To run locally, install `slower-whisper[semantic-local]` and select
  `--backend llm --provider local-llm`. The model may require a download.
- **Cloud requests send transcript text to the provider and can incur charges.**
  `--backend llm` defaults to OpenAI. Select `--provider openai` with
  `slower-whisper[semantic-openai]` or `--provider anthropic` with
  `slower-whisper[semantic-anthropic]` and configure the selected provider.
  Anthropic defaults to `claude-sonnet-4-6`. Use `--model` to override the
  provider default. A provider or model flag requires explicit `--backend llm`.

The model must return an outcomes array. A valid empty array means it found
no outcomes. Each result needs an exact quote from a segment in the current
request. The segment supplies the citation time and speaker. Review summaries
against those quotes before relying on them.

An unavailable provider, malformed response or unsupported citation fails the
command with exit code 1 and leaves any existing report in place. Python
callers can catch `transcription.outcomes.OutcomeExtractionError`. The command
does not retry a failed model run with the local rules.

## Command: `slower-whisper rag`

Write a JSON retrieval bundle with text, chunk IDs and source segment metadata.
The default output is `<stem>_rag.json` beside the input. For a batch project,
write to a separate directory so later transcription commands only see transcripts.

```bash
slower-whisper rag whisper_json/call.json -o exports/call.json
slower-whisper rag whisper_json/call.json --strategy by_time --time-window 15 -o exports/time.json
slower-whisper rag whisper_json/call.json --max-chunk-tokens 192 -o exports/short.json
```

If segment IDs are invalid or repeated, export stops before embedding or
replacing the output file. Use `slower-whisper validate` to locate the error.
For files from an older [migration](SCHEMA.md#schema-migration), migrate the
original again and rebuild the index.

- `by_speaker_turn` groups consecutive segments with the same speaker. This is
  the default. Use `by_segment` for one chunk per segment.
- `by_time` assigns each segment by start time, beginning at zero. A start
  exactly on the boundary goes in the next window. The width must be finite
  and positive. Empty intervals produce no chunks. Time chunks follow start
  order, preserving the original order for equal starts.
- `by_topic` includes segments fully contained in each supplied topic range,
  in transcript order. A segment may occur under multiple topics or outside
  all ranges. Supply a list of objects in `annotations.topics`. The bounds
  `start` and `end` are inclusive seconds and default to the start and end
  of the recording. Each chunk carries the original `topic_id` when present
  and displays the first available `name`, `label` or `id` as `topic`.
  If the list is missing or empty, the bundle reports `by_speaker_turn`
  and records the original request as `requested_chunking_strategy`.
  A supplied `topics` value must be a list. Invalid values (including
  `null`) and invalid ranges stop the export and leave an existing
  bundle unchanged.

The soft limit is 512 estimated tokens per chunk. Change it with
`--max-chunk-tokens` or `RAGExporterConfig(max_chunk_tokens=192)`. The exporter
splits long turns, time windows and topics **between** segments. A single
oversized segment stays whole so that its text, timestamps and citations
agree. The bundle records `max_chunk_tokens`. Each chunk records its
`token_count_estimate` and original `segment_ids`.

The estimate multiplies the whitespace-separated word count by 1.3 and rounds
down once per chunk. Languages without spaces and model-specific tokenizers
can give very different counts.

Use `--embed` with `sentence-transformers` installed. The selected model may
need a download. To use an existing local model, pass its directory with
`--embedding-model`. The exporter checks for one finite, nonempty vector per
chunk before replacing an existing file. Keep the output private like the input transcript.

For text transformers exposing a finite `max_seq_length` and `tokenizer.encode`,
the exporter also counts the joined text with the model's default prompt
and special tokens. When the encoder supports saved preprocessing options,
it checks the configured input against the untruncated input. For instance,
a model can advertise 512 tokens and use only 256 for text.
The exporter halves an oversized group at a segment boundary
until each part fits. A single segment that still exceeds the limit stops
the export before replacing a bundle. Split that source segment or select
a model with a larger input window. Encoders without a fixed window,
including static embeddings, keep the word estimate.
Without `--embed`, the command loads no model.

An older encoder may have dropped the end of a passage while the bundle
retained the full text. Rebuild the bundle and its index together to
regenerate vectors and keep chunk IDs aligned.

## Command: `slower-whisper store`

Keep a searchable SQLite copy of local transcripts. Use a separate database
for a new project. A store, its journal files and its exports contain private
transcript data. They are unencrypted.

```bash
slower-whisper store ingest whisper_json/call.json --store project.db --tags planning,review
slower-whisper store stats --store project.db --format json
```

The CLI identifies a recording by the file name **inside** its transcript.
The default `--on-duplicate skip` preserves the earlier entry. Use `error`
to fail on duplicates. Use `replace` only to refresh that recording, its
words, tags, turns and actions. This resets the completion state of the
previous actions. The update and its import receipt commit together. A
failed import leaves the previous recording searchable. Segment IDs must
be nonnegative integers. Segment and word times must be finite, nonnegative
and ordered within each interval. Legacy entries without timestamps use
zero, and missing segment IDs default to their position in the file.

Use the original private transcripts for indexing. Redacted exports use
the same generic recording name. In Python, `ingest` and `ingest_transcript`
generate separate IDs by default. Pass
`IngestOptions(generate_transcript_id=False)` to match the CLI identity rule.

Each store instance serializes access to its SQLite connection. Use separate
instances to read during a long import or export. Each query returns its page
and total from the same snapshot. In Python, `list_transcripts` and
`get_transcript` include speaker IDs from both the segment labels and the
speaker list. A store tag alone does not set `has_annotations`.

### Search stored recordings

```bash
slower-whisper store query "next steps" --store project.db --tag planning --tag review
slower-whisper store query --store project.db --during 2025-01-01-2025-01-31 --format json
slower-whisper store query --store project.db --topic delivery --limit 20
slower-whisper store list --store project.db --format json
```

`--during` is an inclusive range of UTC **ingestion dates**. Use `2025-01-01-`
for a lower bound or `--during=-2025-01-31` for an upper bound. These dates
are independent of the start and end times in the recording. `store list`
puts the newest imports first. JSON entries include the stored timestamp,
tags and applicable topics. The table shows how many matches fit on the page.

Use repeated `--tag` flags to require every selected tag. Topic labels can
cover a whole recording or a timed interval containing the segment. In Python,
`SemanticQuery` also matches recording-level `semantic.risk_tags`,
`semantic.intents` and `semantic.sentiments`. Its `has_action_items` option
uses the segment IDs cited by stored actions. The search checks any value
within one semantic field and combines different fields with AND.
In Python, `SpeakerQuery(speaker_ids=["A"], exclude=True)` drops segments
attributed to A and retains matching segments with no speaker ID.

### Action citations

`store actions list --format json` and Python's `list_actions()` report the
first valid passage in `source_entry_id`. Without a matching passage, the
field is an empty string and `source_file` still identifies the recording.
Use `get_action_items()` for all valid `segment_ids` in citation order.
For actions created in the same second, the newest database row appears first.

Search and export use the same links. A citation must be a nonnegative
integer in the action's array and match a segment of that recording.
Listing or searching ignores stale IDs and malformed references in older
stores. It leaves the stored values unchanged.

### Action status

Use the decimal action ID printed by `store actions list` with
`store actions complete ID`. Repeating the command leaves the original
completion time unchanged. JSON listings include `completed_at` for
completed actions with a known update time. The store records times in UTC.
If a date is missing or unreadable, JSON shows `null` for that date and the
Python action object uses `None`. The raw row keeps the recorded value.

Filter with `--status open`, `completed`, `cancelled` or `unknown`.
The last option finds older rows with a missing or invalid status.
Inspect `metadata.stored_status` before deciding how to handle each row.
For a binary status, JSON and `ActionItem.to_dict()` show an object such
as `{"type": "blob", "hex": "00ff"}`. The Python action's metadata keeps
the original bytes. Text stays a string and a missing value is `null` in JSON.
The Python method `get_action_items(status="unknown")` returns the original
values. Use `update_action_item_status(action_id, status)` with an integer ID
and one of `open`, `completed` or `cancelled` to correct a record.

### Export the store

```bash
slower-whisper store export --store project.db --format csv --output reports/review.csv
slower-whisper store export --store project.db --query "planning" --output reports/notes.jsonl
slower-whisper store export --store project.db --format parquet --output reports/entries.parquet
```

The CLI streams all matching entries, including matches beyond the first
10,000. JSON Lines and CSV also work on standard output. Parquet requires
an output file and a separate `pyarrow` install. It writes batches of at
most 1,024 rows with the same schema for empty and populated tables.
Each file replaces its destination only after the writer finishes. Choose
a different path from the database, its journals and your original transcripts.

In Python, `export_jsonl` and `export_parquet` export all rows by default.
An explicit `StoreQuery` still selects a page using `limit` and `offset`.
`export(options=ExportOptions(...))` also works without a query. Explicit
options include stored transcript annotations in JSON and JSON Lines hits
by default. Set `include_annotations=False` to omit them. Use `include_words`
or `include_audio_state` to request the other nested fields. CSV and Parquet
use flat columns. A legacy call to `export()` still returns a list in memory.
All of these exports contain the original text. Keep them private.

## Command: `slower-whisper webhook`

Sending a transcript transfers its text to an external receiver. Install
`httpx`, get permission to send the content and review the exact file first.
The commands below only print help.

```bash
slower-whisper webhook test --help
slower-whisper webhook send --help
slower-whisper webhook retry --help
```

- Use `--dead-letter-path` on `test` or `send` to keep failed events.
  Without a path, pending events live only in memory. Use a separate private
  file for each destination and allow just one writer per file.
- Retry with the same `--url` and `--dead-letter-path`. A different URL or
  an unreadable queue stops the command before delivery. The entire file
  must parse, including finite numbers in nested payloads. Keep the original
  for recovery. The queue contains the event payloads and destination URL.
- A successful retry retires the event. A failed retry retains the event ID
  and counts the additional attempts. Receivers should deduplicate by that
  ID because a request can succeed before the sender saves its result.
- The Python sink publishes failures after each single delivery or at the
  end of a batch. Await `close()` to finish accepted work and flush remaining
  changes. `WebhookQueueError` reports an unreadable or unwritable queue.
  A process exit during a batch can leave its latest failures unsaved.

## Command: `slower-whisper cache`

Inspect [model, sample and enrichment caches](MODEL_CACHE.md) before clearing them.
Stop jobs using the selected data. Keep recordings and transcripts outside
managed cache directories. Each download or sample directory is cleared in
full. The `hf` and `torch` selections cover only their managed Hub directories.
The displayed total excludes shared paths. The `all` selection skips them.
A direct request to clear a shared path fails even with `--force`.

```bash
# Show cache locations and sizes
slower-whisper cache --show

# Clear specific caches
slower-whisper cache --clear whisper
slower-whisper cache --clear enrichment
slower-whisper cache --clear all
```

---

## Confirming changes

An interactive `cache --clear` stops without prompting if all selected caches are missing or empty. A zero-byte file still counts as an entry. The enrichment total covers the measurements database and its SQLite side files. Other files in that directory remain untouched.

`cache --clear` with content and `speakers delete` ask for confirmation. So do `samples copy` and `samples generate` when files would be overwritten. Check the target before answering. Only `y` or `yes` proceeds, ignoring case and surrounding whitespace.

| Input | Result |
| --- | --- |
| Enter or any other answer | Keep the existing data and return 0 |
| Ctrl+C or end of input at the prompt | Keep the existing data and return 130 |
| Piped, closed or missing standard input | Keep the existing data and return 1 without reading it |

To authorize the change without a prompt, add `--force`. A piped `yes` cannot authorize a change.

---

## Command: `slower-whisper samples`

Stage a recording or generate a local WAV fixture. See [the sample setup guide](DOGFOOD_SETUP.md#prepare-the-sample) for the dataset layout. See [Confirming changes](#confirming-changes) before overwriting existing files.

```bash
# List available datasets
slower-whisper samples list

# Check for a staged recording or print the manual download instructions
slower-whisper samples download mini_diarization
slower-whisper samples copy mini_diarization --root /path/to/project

# Generate alternating test tones
slower-whisper samples generate --output ./raw_audio --speakers 2
```

`mini_diarization` requires an authorized Kaggle download. The command prints
the exact destination on a cache miss. Set `SLOWER_WHISPER_SAMPLES` to the
directory containing `mini_diarization/dataset/test/test.wav`. The next
`samples download mini_diarization` checks for that file and prints the copy
command. The copy command prints the transcription command for the selected
project root. Diarization is optional and requires its own model access.

`--speakers` accepts 2, 3 or 4 and selects that many distinct tones from
120, 220, 320 and 420 Hz. The generator writes two cycles of three-second
tones with 200 ms gaps to `synthetic_2speaker.wav`, `synthetic_3speaker.wav`
or `synthetic_4speaker.wav`. Each file is 16 kHz mono, signed 16-bit PCM.
Use these deterministic tones to test audio handling. They contain no speech
and cannot measure transcription accuracy or speaker recognition. Generation
uses the standard library and needs no model, network or audio extra.

The default output directory is `./raw_audio`. A custom `--output` names
the destination directory itself. For unattended replacement, supply
`--force`. Each copy or generated file is staged next to its destination.
Publishing a new file without overwriting uses a hard link on that filesystem.

---

## Experimental speaker registry

Anonymous diarization never enrolls a speaker. See the [speaker identity guide](SPEAKER_IDENTITY.md) for enrolling authorized samples, checking matches, annotating transcripts, exporting metadata and deleting templates. The database contains unencrypted biometric data. Version 1 registries require explicit migration.

```bash
slower-whisper speakers --help
slower-whisper speakers stats --format json
```

## End-to-End Workflow

```bash
# Install full stack
uv sync --extra full

# Prepare audio
mkdir -p raw_audio
cp /path/to/meeting.mp3 raw_audio/

# Stage 1
slower-whisper transcribe --language en --device cpu --model base

# Stage 2
slower-whisper enrich --enable-categorical-emotion

# Inspect results
cat whisper_json/meeting.json
cat transcripts/meeting.txt
```

---

## Troubleshooting

- `command not found`: ensure your virtualenv is activated and `slower-whisper` is on PATH.
- `ModuleNotFoundError: faster_whisper`: install base deps (`uv sync` or `pip install -e .`).
- Enrichment errors about torch/transformers: install extras (`uv sync --extra full` or `pip install -e ".[full]"`).

See [README.md](../README.md), [QUICKSTART.md](QUICKSTART.md), and [AUDIO_ENRICHMENT.md](AUDIO_ENRICHMENT.md) for deeper guidance.
