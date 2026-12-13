# Semantic annotation

Use local keyword rules to tag a transcript or select a model for a specific
piece of text. A transcript can be tagged after the audio has been removed.

## Tag an existing transcript

To check a project without loading audio, disable both emotion modes and
prosody. This example also leaves speaker analytics off.

```bash
slower-whisper enrich --enable-semantics --no-enable-speaker-analytics \
  --no-enable-prosody --no-enable-emotion --no-enable-categorical-emotion --dry-run
```

Remove `--dry-run` to write the requested changes in place. Look under
`annotations.semantic` in the saved JSON for `keywords`, `risk_tags` and
`actions`. The CLI uses local rules for this step.

The corresponding Python call returns a transcript in memory. The audio
path is a required argument. With these options it can point to a missing WAV.

```python
from transcription import EnrichmentConfig, Segment, Transcript, enrich_transcript

call = Transcript("call.wav", "en", [Segment(0, 0.0, 1.0, "What is the price?")])
config = EnrichmentConfig(
    enable_prosody=False,
    enable_emotion=False,
    enable_categorical_emotion=False,
    enable_turn_metadata=False,
    enable_speaker_stats=False,
    enable_semantic_annotator=True,
)
tagged = enrich_transcript(call, "input_audio/call.wav", config)
assert tagged.annotations["semantic"]["risk_tags"] == ["pricing"]
```

## Annotate one piece of text

Use `create_adapter` when your application supplies the text and context.
The result includes the provider, model, latency and a normalized annotation.
This example runs offline.

```python
from transcription import ChunkContext, create_adapter

context = ChunkContext(speaker_id="A", segment_ids=[0], start=0.0, end=1.0)
adapter = create_adapter("local")
result = adapter.annotate_chunk("What is the price?", context)
assert result.provider == "local"
assert result.normalized.risk_tags == ["pricing"]
print(result.normalized.to_dict())
```

The normalized fields include topics, risk tags and action items. The
keyword provider leaves intent and sentiment unset. A pricing tag marks
a mention of price. It says nothing about the caller's willingness to pay.

## Choose a provider

| Adapter name | Installation | Where text is processed |
|---|---|---|
| `local` | Base package | Local keyword rules |
| `local-llm` | `slower-whisper[semantic-local]` | Local model, which may need a download |
| `openai` | `slower-whisper[semantic-openai]` | OpenAI by default, using `OPENAI_API_KEY` |
| `anthropic` | `slower-whisper[semantic-anthropic]` | Anthropic, using `ANTHROPIC_API_KEY` |

Choose a cloud provider only with permission to send the text and any
preceding chunks in the context. Requests can incur charges. Configure
the provider before creating the adapter. The Anthropic adapter defaults
to `claude-sonnet-4-6`. Supply `model=` when creating the adapter to select
another model available to your account.

Treat model output as a suggestion. Review action items against the source.
An adapter can return a failed request as an empty annotation with zero
confidence and an error in `raw_model_output`. Check that field before
concluding there were no matches. Keep raw responses private.

For a report with quoted evidence, see [outcome extraction](CLI_REFERENCE.md#optional-outcome-models).
For live text, see [the final-segment example](LLM_PROMPT_PATTERNS.md#pattern-7-streaming-semantics-for-real-time-analysis).
The [original proposal](archive/LLM_SEMANTIC_ANNOTATOR_DESIGN.md) is retained
for design history.
