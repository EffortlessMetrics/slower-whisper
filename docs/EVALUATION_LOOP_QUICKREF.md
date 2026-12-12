# Comparing retained benchmark results

Use `benchmarks/compare_results.py` to inspect two saved evaluations without rerunning them. It reads standard benchmark results, focused reports with a `benchmark_result`, enrichment suites, CLI comparisons with a `current_result` and verified version 2 baselines with their source results.

## Try a local comparison

The following commands use the five bundled synthetic conversations. They require no model, audio download, credentials or paid calls.

```bash
uv run --locked slower-whisper benchmark run --track semantic --dataset smoke \
  --mode tags --output results/tags-before.json
uv run --locked slower-whisper benchmark run --track semantic --dataset smoke \
  --mode tags --output results/tags-after.json
uv run --locked python benchmarks/compare_results.py \
  --before results/tags-before.json --after results/tags-after.json
```

On unchanged code the run identities should differ and the nine deterministic tag metrics should agree. For a code comparison, save the first result before your change and repeat the same invocation after it. Keep the inputs, dependencies and model versions fixed. Check the [semantic guide](SEMANTIC_BENCHMARK.md) for the limits of the topic proxy and the other scores.

## Read the output

The report shows each run ID, the evidence type, measurement status, configuration hashes and sample count. Each measured row has its own unit. The numeric difference is the new value minus the original value. The direction label uses the same metric conventions as the CLI gate. For example, lower word error rate and higher F1 are both improvements.

| Situation | How to interpret it |
| --- | --- |
| Same inputs, procedure, configuration and coverage | Compare the measured values of each metric. A change in a single timing observation can reflect noise. |
| Configuration differs | The tool shows raw differences and withholds direction labels. Inspect the two `config` objects before drawing conclusions. |
| A metric is absent, null or incompletely covered | That row is unavailable. Other fully measured metrics can still be compared. |
| Different selected inputs, manifests, splits, procedures, counts or metric units | The command fails. Rerun on one common selection. |
| Failed, unavailable or simulated run | The command fails. Inspect the original errors, backend and metric reasons. |
| Historical summary files with only `aggregate_scores` | Two legacy files can show existing scores side by side. The tool marks them unverified and makes no improvement claim. |

The tool also fails if no metric can be compared. Its exit status indicates whether a report could be produced. To enforce regression thresholds, use the [benchmark CLI gate](BENCHMARKS.md#baselines).

## Focused evaluations

- [Open-set speaker evaluation](SPEAKER_IDENTITY.md#evaluate-a-threshold-locally) compares temporary profiles with separate development and test recordings. Replay the saved score distributions without a registry or model.

- [Speaker summary comparison](../benchmarks/SPEAKER_ANALYTICS_MVP.md) measures preference between two renderings. The default judge is local lexical overlap.
- [Enrichment performance](../benchmarks/INTERPRETING_RESULTS.md) reports one measurement per configuration. Match cases by feature mode, duration and requested device. For repeated cases, maintain the same order within each group. Different repetition counts are rejected.
- [Summary evaluation](../benchmarks/EVALUATION.md#summary-evaluation-eval_summariespy) requires authorized provider access. Add `--show-failures` when both reports have failure analyses. The comparison displays counts without printing meeting IDs or transcript text. Read the retained reports for the analysis sample size and model.
- [Emotion evaluation](../benchmarks/EVALUATION.md#emotion-evaluation-eval_emotionpy) needs the same session selection and scoring mode on both sides. To get pooled scores across all sessions, run the evaluator with the session option omitted.

Keep the original JSON and the environment details for each run. Detailed reports can include source text, references and model responses. Use the [result schema](BENCHMARKS.md#output-format) to extract the metrics and receipt before sharing a report.
