# Speaker summary comparison

Use this focused check to compare plain conversation text with a rendering that includes speaker analytics. The bundled set contains five scripted conversations. The offline run can check that both renderings work and that scoring stays reproducible. A preference from a language model or a human reviewer requires a separate evaluation.

## Run locally

```bash
uv run --locked python benchmarks/eval_speaker_utility.py \
  --output-json results/speaker-utility.json \
  --output-md results/speaker-utility.md
```

With no model arguments the evaluator makes no provider calls, even when credentials are configured. It compares the first 120 words of each rendering. The two inputs share speaker labels and timestamps.

- The plain input uses the conversation renderer with audio cues and metadata disabled.
- The enriched input uses the turn view including turn metadata and available audio cues. Model-based generation also receives the speaker statistics as a separate field.

If saved or rebuilt turns omit a segment or change the text, both renderings use the original segments in order. This keeps unlabeled corrections and handoffs in both candidates.

The lexical judge measures the fraction of distinct lowercased, whitespace-separated reference tokens found in each candidate. Differences of at most 0.02 count as ties. The five bundled cases currently favor the enriched prefix in all five comparisons. This score measures token overlap. It cannot assess factual accuracy, attribution or whether extra context helps a summary model.

## Optional OpenAI evaluation

Install the `semantic-openai` extra and configure `OPENAI_API_KEY` only for data you are authorized to submit. Requests can incur charges. The selected generator receives conversation text, speaker labels and the corresponding context. The judge receives the reference and both candidates.

| Arguments | Generation | Judge |
| --- | --- | --- |
| None | Local prefixes | Local token overlap |
| `--judge-model MODEL` | Local prefixes | Selected OpenAI model |
| `--llm-model MODEL` | Selected OpenAI model | Same requested model |
| `--llm-model FIRST --judge-model SECOND` | First OpenAI model | Second OpenAI model |

The two generation requests use the same instructions. The judge sees candidates A and B. Their order alternates by input position. A missing credential, unavailable dependency, failed request, empty response or invalid choice leaves the comparison unscored. The command returns a failure status for incomplete or empty selections.

## Choose inputs

[The JSONL file](data/speaker_analytics_samples.jsonl) selects support, design review, pricing negotiation, escalation handoff and retrospective conversations. Use `--samples PATH` for a custom file. Each row contains a `transcript_path` relative to the JSONL file, a nonempty `reference_summary` and optional `speaker_labels` mapping IDs to display names. `--limit N` selects the first N nonempty rows.

## Read the report

`selected` counts inputs and `total` counts completed comparisons. `wins` and `results` contain the measured decisions. The detailed JSON includes references, generated summaries and labels. Store it with the same care as the transcript.

The JSON and Markdown retain the same [benchmark result](../docs/BENCHMARKS.md). `enriched_win_rate` is the number of enriched wins divided by all completed comparisons, including ties. Its value is null if nothing was compared. Check coverage, errors, observed components and the evidence type before interpreting it. The bundled selection is synthetic. A custom file or an in-memory selection has unverified origin.
