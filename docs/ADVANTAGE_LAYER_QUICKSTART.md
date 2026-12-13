# Review one recording locally

This walkthrough takes one recording from transcription to a searchable store,
a list of cited outcomes and a redacted copy for review. It then builds a
retrieval bundle **from the copy**. It makes no provider or webhook request.

Install the [candidate wheel](INSTALLED_PRODUCT.md), FFmpeg and libsndfile.
The first transcription may download the public tiny model. The remaining
commands work with local files. Start in a private directory containing a
short speech recording you have permission to process. The example names
it `selected recording.wav`.

## Transcribe one file

Choose a new project path. The single-recording command copies the selected
input into the project and can replace matching outputs on another run.

```bash
slower-whisper-dogfood --file "selected recording.wav" --root recording-review \
  --model tiny --device cpu --no-diarization --save-results recording-review/observations.json
```

Check that the command succeeded before continuing. The device and precision
appear on standard error. The report records that speaker labeling was
disabled. A different input name changes the JSON name. Use the transcript
path printed by the command.

```bash
cd recording-review
slower-whisper validate whisper_json/selected_recording.json
```

Keep this directory private, including the audio, reports, database and
transcripts. The rest of the examples run from here.

## Store and retrieve the original text

```bash
slower-whisper store ingest whisper_json/selected_recording.json --store private/review.db --tags review
slower-whisper store stats --store private/review.db --format json
slower-whisper store query --store private/review.db --tag review --format json
slower-whisper store export --store private/review.db --output private/entries.jsonl
```

For a new database, expect one transcript. Its segment count should match
the original. The query returns up to ten rows. The JSON Lines export
contains every row. A silent recording can produce zero segments.

Reimporting the same recording name skips it by default. The
[store reference](CLI_REFERENCE.md) explains how to refresh an import and
how that affects completed actions.

## Extract outcomes with citations

```bash
slower-whisper outcomes extract whisper_json/selected_recording.json --json -o private/outcomes.json
```

The baseline uses local rules. An empty `outcomes` list is valid. For each
candidate decision or action, compare its quoted text and segment ID with
the original. The output is a separate report. It does not update the
store's action list. Quotes may contain identifying information.

## Prepare and check a copy

```bash
slower-whisper privacy export whisper_json/selected_recording.json --mode redacted -o review/copy.json
slower-whisper validate review/copy.json
```

Validation checks the file format. Read the entire copy before sharing it.
Names, details in context and identifiers split between segments can remain.
Keep `review/copy.redaction_report.json` private. Regenerate earlier exports
from the original in a fresh directory. See the [privacy guide](PRIVACY.md)
for the fields retained and removed in each mode.

## Build retrieval chunks from the copy

```bash
slower-whisper rag review/copy.json --strategy by_time --time-window 30 -o review/chunks.json
```

Open `review/chunks.json`. Each chunk lists the segment IDs behind its text.
The source is `redacted.wav`, the generic recording name in the copy.
Review this file separately before sending it to any indexing service.
The command does not create a vector database or generate embeddings by default.

## Optional steps

- To [replay the recording report](DOGFOOD_QUICKSTART.md), use
  `--skip-transcribe` from the original working directory with the same
  file and project arguments. No second inference is required.
- [Audio enrichment](QUICKSTART_AUDIO_ENRICHMENT.md) and
  [speaker labeling](SPEAKER_DIARIZATION.md) require additional packages.
  [Reusable speaker profiles](SPEAKER_IDENTITY.md) are experimental and
  require separate consent and retention decisions.
- `slower-whisper doctor --json` prints environment diagnostics. Check the
  dependencies for the features you use.
- A webhook transfers data off the machine. Review the [delivery command
  and queue rules](CLI_REFERENCE.md) before choosing an authorized endpoint.
  The default HTTP transport needs `httpx`. Keep failed deliveries private.
  Use one queue per URL and deduplicate by event ID at the receiver.

For the Python webhook sink, `WebhookConfig` defaults to 16 simultaneous
requests. Batch results follow input order. Await `sink.close()` to finish
accepted work. Concurrent callers share that shutdown. Requests submitted
after shutdown begins raise `RuntimeError`.
