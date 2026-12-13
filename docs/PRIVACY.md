# Privacy Notice

**slower-whisper** is designed as a local-first audio processing tool. This document describes when and how data may leave your machine.

---

## Preparing a copy for review

Start with a fresh folder and keep the original transcript private.

```bash
slower-whisper privacy export whisper_json/call.json --mode redacted -o review/call.json
slower-whisper validate review/call.json
```

- **Redacted** masks detected values in segment text and assigns local speaker
  labels in order of appearance. **Hashed** uses salted pseudonyms instead.
  Neither mode guarantees anonymity. Detection runs on each segment separately.
  Names, context and values split between segments can still identify people.
- The copy retains segment timing, the language code, speaker confidence,
  simple tones and legacy numeric pitch, energy and rate measurements. It uses
  a generic recording name and omits source metadata, generation receipts,
  word tokens, turns, chunks, derived annotations and other audio details.
  Keep the original for transcription, provenance or further analysis.
- The adjacent `.redaction_report.json` contains counts, text hashes and match
  locations. Treat it as private. `--no-report` skips writing a report and
  leaves existing files alone. The transcript and report are each replaced
  atomically. They are separate files, so check both after an interrupted run.
- **Raw** and **minimal** keep the original text. `privacy detect` and the
  low-level `RedactedText` result can also expose original values. Choose an
  output name that does not identify a person and review the entire file
  before sharing it.

Older reports can include original values and older redacted files can retain
source text in other fields. This includes the [example script](REDACTION.md).
Older builds could also leave part of an address when detections overlapped.
Regenerate from the original into a new folder before sharing. Upgrading
does not change earlier exports.

## Local-First Defaults

By default, all processing runs entirely on your hardware:

- **ASR (speech-to-text)** — CTranslate2/faster-whisper models run locally
- **Speaker diarization** — pyannote.audio models run locally
- **Audio enrichment** — prosody, emotion, and acoustic features extracted locally
- **Post-processing** — topic segmentation, turn-taking analysis, safety filters all local
- **Semantic analysis (local adapter)** — keyword-based triage with no network calls

No audio data, transcripts, or user content is sent to external services in the default configuration.

---

## When Data Leaves Your Machine

Data is transmitted externally only when you explicitly enable these features:

| Feature | Destination | What is sent |
|---------|-------------|--------------|
| **Cloud semantic adapters** (`openai`, `anthropic`) | OpenAI API / Anthropic API | Transcript text for LLM analysis |
| **Webhook delivery** | User-configured endpoint | Transcript JSON payloads |
| **Model downloads** | HuggingFace Hub, PyPI | HTTP requests to download model weights (no user data sent) |
| **API service mode** | Network clients | Transcripts served over HTTP/WebSocket to connecting clients |

### Model Downloads

Model downloads can contact Hugging Face on first use. The application
cache defaults to `~/.cache/slower-whisper`. Existing environment overrides
can point to other locations. Run `slower-whisper cache --show` and check
[cache management](MODEL_CACHE.md) before clearing anything.

---

## Data Retention

Removing a project file can leave other copies. Include these locations in
your access, backup and deletion plan.

- Project directories can hold source audio, normalized WAV files, transcripts,
  reports, subtitles and retrieval bundles. Check any indexes created from them.
- [Conversation store](CLI_REFERENCE.md#command-slower-whisper-store) imports
  persist in SQLite, by default at `~/.slower-whisper/store.db`. The store
  and exports can contain original text and speaker labels.
- The opt-in [speaker registry](SPEAKER_IDENTITY.md#storage-and-retention)
  stores reusable voice templates in a separate **unencrypted** database.
  The default is `~/.slower-whisper/speaker_registry.db`. Profiles persist
  until explicitly deleted. Deleting a profile leaves prior exports,
  annotated transcripts and backups unchanged.
- The optional [measurement cache](CONFIGURATION.md#reuse-segment-measurements)
  retains features derived from recordings. Use a private cache root.
- A [webhook retry file](CLI_REFERENCE.md#command-slower-whisper-webhook)
  selected with `--dead-letter-path` can contain the destination URL and
  complete failed event payloads.

---

## PII Handling

slower-whisper includes tools for PII detection and redaction:

- **`slower-whisper privacy`** CLI — scan and redact PII patterns in transcripts
- **Safety post-processor** — configurable filters in the post-processing pipeline
- **Redaction guide** — see [docs/REDACTION.md](REDACTION.md)

These tools assist with compliance but do not guarantee complete PII removal. Review output for your specific requirements.

---

## Consent and Data Controller Responsibilities

If you deploy slower-whisper to process audio from other people:

- **You are the data controller.** slower-whisper is a processing tool, not a service.
- Obtain appropriate consent for audio recording and transcription.
- Comply with applicable privacy regulations (GDPR, CCPA, etc.).
- Implement access controls and audit logging appropriate to your deployment.

---

## CI Security Scanning

The project's CI pipeline includes automated scanning:

- **gitleaks** — scans for accidentally committed secrets
- **detect-secrets** — pre-commit hook for secret detection
- **PII pattern scan** — checks docs/examples for email-like patterns
- **pip-audit** — dependency vulnerability scanning
- **bandit** — static security analysis

---

## Questions

For security concerns, see [SECURITY.md](../SECURITY.md).
For reproducible bugs, [open an issue](https://github.com/EffortlessMetrics/slower-whisper/issues/new) with synthetic input. Keep recordings, transcripts and credentials out of public reports.
