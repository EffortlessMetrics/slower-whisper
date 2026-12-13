# Redact a transcript for review

Run these commands with the current candidate installed. Keep the source in a
private directory and use a new, neutral output name.

```bash
slower-whisper privacy export transcripts/call.json --mode redacted -o review/copy.json
slower-whisper validate review/copy.json
```

Open the **entire** copy before sharing it. Validation checks the file format.
It cannot tell you whether the text identifies someone. Keep the adjacent
`copy.redaction_report.json` private. See [the privacy notice](PRIVACY.md) for
the fields the copy retains and the difference between redacted, hashed,
minimal and raw exports.

## What a match covers

Detection runs separately on each segment. When a name and an email address
overlap, replacing only the name can leave part of the address visible. The
detector now combines all overlapping matches into one range. The strongest
match supplies its label and confidence. Adjacent matches stay separate.
Report counts and character offsets refer to the combined ranges in the
original segment. The range starts at `start` and excludes `end`.

If you supply your own `PIIMatch` objects to `Redactor.redact`, each value must
equal `text[start:end]` in the original Python string. Invalid or stale ranges
raise `RedactionError`. Run detection again after editing the text. The
returned `RedactedText` contains the original text, matches and replacement
map. Keep it private.

## Run the example from a checkout

The [example script](../examples/redaction/redact_transcript.py) keeps its
extra patterns for email addresses, phone numbers and card-like sequences.
It then uses the library to build a fresh transcript with local speaker
labels. It runs without spaCy and writes no separate report.

```bash
python examples/redaction/redact_transcript.py transcripts/call.json --output review/example.json
slower-whisper validate review/example.json
```

With no `--output`, the script writes `transcripts/call.redacted.json` for this
input. It rejects paths that refer to the input file. A separate existing
output can be replaced.

Earlier versions of this example could copy original words, annotations,
speaker names and metadata into the output. **Regenerate old copies from the
private original into a fresh directory.** Check for missed names, context
and identifiers split across segments. Rebuild any downstream exports and
indexes from the reviewed copy.
