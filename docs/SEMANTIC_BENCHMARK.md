# Semantic benchmarks

Use `tags` to measure the local keyword annotator. The bundled [semantic smoke manifest](../benchmarks/datasets/semantic/smoke/manifest.json) selects five scripted conversations with turns, speaker labels, topics, risks, actions and reference summaries. This run needs no audio, speech model, external corpus or provider account.

## Run the offline check

Run from a checkout with its locked environment installed.

```bash
uv run --locked python scripts/fetch_datasets.py verify --dataset semantic-smoke
uv run --locked python scripts/validate_gold_labels.py --strict
uv run --locked slower-whisper benchmark run --track semantic --dataset smoke --dry-run
uv run --locked slower-whisper benchmark run --track semantic --dataset smoke --mode tags --output results/tags.json
```

`semantic-smoke` and `smoke` select the same data on this track. Use `--limit 2` to evaluate the first two pairs. Preview and scoring both check the selected files. A changed file outside that prefix will fail the full check.

For a wheel or source installation, copy the repository's `benchmarks` directory to an accessible location and set `SLOWER_WHISPER_BENCHMARK_FIXTURES` to its absolute path. Run `slower-whisper` directly. The required files are `manifest_schema.json`, `datasets/semantic/smoke/manifest.json`, `data/speaker_analytics_samples/*.json` and `gold/semantic/*.json`, including `schema.json`. An installed runner can use these files from any working directory.

## Interpret the result

The [result document](BENCHMARKS.md) includes measurement coverage, normalized settings and a receipt. Expect five evaluated conversations, zero failures, the `keyword-annotator` backend, `synthetic_smoke` evidence and `measured` status for the offline command. Input identity includes the ordered selection and the bytes of each transcript and label file. The manifest has a separate digest.

Each metric is the arithmetic mean of its measured per-conversation values. Each conversation has the same weight. F1 is averaged directly. Recomputing it from the two reported averages can give a different number.

| Group | What counts as a match | Interpretation |
| --- | --- | --- |
| Topic | Exact intersection between distinct gold topic labels and the union of predicted keywords and risk tags | The keyword annotator has no separate topic classifier. This proxy often misses broader topics. |
| Risk | Matching risk type and segment ID, with `churn_risk` mapped to `churn` | A risk predicted on another turn is a miss. The annotator does not predict severity. |
| Action | Each predicted action matches the closest unused normalized reference text with `SequenceMatcher` ratio at least 0.8 | Matching follows prediction order. This measures wording overlap and omits speaker agreement and deadlines. |

Each group reports precision, recall and F1 as fractions from 0 to 1. If both sets are empty the scorer returns 1 for all three. If predictions exist with an empty gold set, precision and F1 are 0 and recall is 1. Missing gold labels leave the metric unavailable. Existing annotations on a transcript never contribute to fresh predictions.

The expected F1 values in the manifest reproduce the local keyword scorer on this small set. Use them to detect changed scoring behavior. They cannot establish performance on real meetings or serve as a promoted release baseline.

## Add a conversation

1. Save the segmented transcript as `data/speaker_analytics_samples/<id>.json` under the fixture root. Use unique integer segment IDs, nonempty text and the correct speaker for each turn.
2. Create `gold/semantic/<id>.json` using the [gold vocabulary](../benchmarks/gold/semantic/README.md) and [schema](../benchmarks/gold/semantic/schema.json). Include the matching `meeting_id`, references to existing segments and a nonempty summary.
3. Add a row to the [manifest](../benchmarks/datasets/semantic/smoke/manifest.json) with `id`, relative `transcript` and `gold` paths and the SHA-256 of the exact file bytes in `transcript_sha256` and `gold_sha256`. Update `meta.sample_count`. Keep file names aligned with the ID.
4. Run the offline checks, inspect score changes, and review the fixture expectations and installed acceptance tests with the updated selection.

## Evaluate a local AMI selection

For `--dataset ami`, stage the audio, transcript, summary and split list using the [annotated meeting layout](AMI_SETUP.md). The corpus root is `SLOWER_WHISPER_BENCHMARKS`. The runner reads semantic labels from the separate fixture root by meeting ID. A matching segmented transcript supports turn-level risk scoring. If only transcript text is available, tag scoring uses one synthetic segment, which limits turn matching. Without a matching gold file the tag metrics are unavailable.

## Optional summary evaluation

`--mode summary` sends up to 8,000 characters of the reference transcript to Anthropic to generate a summary. A second call judges the candidate against the reference summary. `--mode both` adds the local tag scores. Use these modes only with permission to send that content to the provider and incur charges.

Install the `semantic-anthropic` extra, configure `ANTHROPIC_API_KEY` in the environment, and set `SLOWER_WHISPER_BENCHMARK_SUMMARY_MODEL` if you need a different model. `--llm-delay` sets a delay in seconds before each call. The [focused summary evaluator](../benchmarks/EVALUATION.md#summary-evaluation-eval_summariespy) covers the separate question of how a summary performs after transcription and diarization.

The judge must return numeric faithfulness, coverage and clarity scores from 0 to 10. Invalid replies or missing provider access leave scores null with a reason. Check `measured_count` and `total_count` on each metric. If a requested mode is incomplete, the CLI saves the report when `--output` is set and returns a nonzero status. Treat the result as diagnostic evidence.
