# Benchmark CLI

Run a benchmark to evaluate a named input selection. Use the result's receipt to check the data, settings, execution path and software build before comparing scores. Synthetic speech and simulated diarization are useful smoke tests. Neither establishes quality on a real population.

## Quick start

From the repository root, use the locked development environment. First use of an ASR model can download its weights.

```bash
uv sync --locked --extra dev
export SLOWER_WHISPER_MODEL=tiny
export SLOWER_WHISPER_DEVICE=cpu
export SLOWER_WHISPER_COMPUTE_TYPE=int8

uv run --locked slower-whisper benchmark list
uv run --locked slower-whisper benchmark status
uv run --locked slower-whisper benchmark run --track asr --dataset smoke --dry-run
uv run --locked slower-whisper benchmark run --track asr --dataset smoke --output results/asr.json
```

In an **installed** environment, use `slower-whisper` directly. The wheel and sdist ship the runners and schemas. Datasets and benchmark tooling are separate. Install `jiwer` for ASR scoring. Point `SLOWER_WHISPER_BENCHMARK_FIXTURES` at a copy of the repository's `benchmarks` directory, including `datasets` and `data` with their relative layout intact. The working directory can be unrelated. For downloaded corpora, set `SLOWER_WHISPER_BENCHMARKS` to the local data root.

## Available benchmark tracks

| Track | Datasets | What is measured |
| --- | --- | --- |
| `asr` | `smoke`, `librispeech`, `commonvoice_en_smoke` | WER and CER averaged across recordings, completion time, throughput and real-time factor (RTF). The normalizer lowercases, removes punctuation and collapses whitespace. |
| `diarization` | `smoke`, `smoke_tones`, `ami`, `callhome`, `libricss` | DER and JER against reference turns. The default smoke pipeline is a stub. |
| `streaming` | `smoke`, `librispeech`, `ami` | Time to first text, completion time, throughput, repeated inference, peak active audio and final transcript accuracy. |
| `semantic` | `smoke`, `ami` | Local tag evaluation against gold labels by default. Summary scoring requires a configured external service. |
| `emotion` | `iemocap`, `smoke` | Categorical accuracy and weighted F1 on clips with reference labels. The bundled tones check the pipeline only. |

Run examples after staging the corresponding data and dependencies.

```bash
slower-whisper benchmark run --track asr --dataset librispeech --split test-clean --limit 10
slower-whisper benchmark run --track diarization --dataset smoke --output results/diarization.json
slower-whisper benchmark run --track streaming --dataset librispeech --split dev-clean --limit 20
slower-whisper benchmark run --track semantic --dataset smoke --mode tags
slower-whisper benchmark run --track emotion --dataset iemocap --limit 100
```

Diarization scoring requires `pyannote.metrics`. The default speech and tone smoke checks use synthetic inputs and simulated turns. Real model runs need the diarization extra and authorized model access. Set `SLOWER_WHISPER_PYANNOTE_MODE=auto` explicitly to use the real pipeline on the smoke selection.

For semantic evaluation, `--mode tags` stays local. Only use `--mode summary` or `--mode both` if sending transcript excerpts and summaries to Anthropic is authorized for these recordings. These modes need the provider library, account access and credentials. The CLI sends up to 8,000 characters of the reference transcript and uses the selected model to judge the candidate against the reference summary. Set `SLOWER_WHISPER_BENCHMARK_SUMMARY_MODEL` to choose a model available to your account. Missing inputs or unavailable providers cannot yield a measured summary score. Use the [focused evaluator](../benchmarks/EVALUATION.md#summary-evaluation-eval_summariespy) for the distinct task of summarizing actual ASR output. See the [semantic benchmark guide](SEMANTIC_BENCHMARK.md) for gold labels.

## Interpret performance results

Use `./scripts/ci-benchmarks.sh` from the repository root for the same report as CI. Both tracks read the same three synthetic recordings. The script defaults to `base` on CPU with `float32` and English speech. Individual CLI runs read your normal transcription settings. The ASR accuracy track uses English references.

- Offline ASR times one call to `transcribe_file` per recording. It excludes model startup, reference normalization, scoring and input hashing.
- Streaming loads one ASR runtime for the run and starts a fresh session per recording. The clock starts before decoding the first block and stops after end-of-stream finalization. PyAV provides 16 kHz mono signed 16-bit PCM in 200 ms blocks, including a short final block. The controller consumes each block as soon as the previous one completes.
- `latency_p50` measures the median time to the first nonempty partial or final revision. The report shows how many recordings produced text. With fewer than 100 such recordings, `latency_p99` is unavailable. For larger selections it uses the nearest-rank percentile.
- `completion_p50` is median wall time per recording. `rtf` divides total wall seconds by total audio seconds. `throughput` is its reciprocal. For example, 10 seconds of processing for 20 seconds of audio gives an RTF of 0.5 and throughput of 2 audio seconds per wall second.

### Compare streaming modes

Run the same selection twice to measure what interim hypotheses cost. Both
commands use the service's incremental controller. The second waits until the
end of each utterance to run inference.

```bash
slower-whisper benchmark run --track streaming --dataset smoke --output revisions.json
slower-whisper benchmark run --track streaming --dataset smoke --final-only --output finals.json
```

- `model_calls` counts backend calls across the selection. `submitted_audio_ratio`
  divides total samples sent to the model by total decoded samples. It counts
  repeated prefixes and can be below one because the controller skips silence.
- `peak_active_audio_bytes` is the largest utterance buffer across recordings.
  It excludes weights, other buffers and process memory.
- `final_wer` and `final_cer` score only finalized utterances, in order,
  after stopping the clock. They use the same English normalization and
  per-recording average as offline ASR. An empty output against a spoken
  reference counts as deletions. Install `jiwer` for these scores. Without the
  scorer or a reference transcript, timing and inference measures remain
  available and the score reports missing coverage. The AMI streaming selection
  contains audio only.

`--final-only` applies to streaming `run`, `save-baseline` and `compare`.
The receipt records `partial_results` and the updated measurement method.
Use a reference from the same mode and method for regression checks.
The two modes have different configuration hashes. Neither changes the batch
ASR accuracy thresholds.

The streaming workload has no microphone pacing, network, send queue or concurrent clients. Use [live latency tests](PERFORMANCE.md#live-latency) to measure those costs. Small smoke runs are sensitive to CPU contention. Review timing trends separately from the [accuracy gate](CI_CHECKS.md#benchmark-ci-integration).

## Supported datasets

See the [dataset inventory](../benchmarks/DATASETS.md) for the available selections and access terms. Offline ASR and streaming share the synthetic speech fixtures. `smoke_tones` exercises diarization mechanics. Use `--dry-run` to preview the exact ordered selection without loading a model. Each track accepts the applicable manifest ID or its short CLI name.

A valid catalog entry can describe an unstaged corpus. Check the staged count and the first IDs printed. A listed external dataset has a readable first selection. Use `uv run --locked python scripts/fetch_datasets.py verify --dataset ID` to check the complete selected set. For split-specific selections, a preview with `--limit` checks only the requested prefix.

| Corpus | Setup | Notes |
| --- | --- | --- |
| [LibriSpeech](LIBRISPEECH_SETUP.md) | `python scripts/setup_benchmark_datasets.py setup librispeech-test-clean` | Pass a specific split such as `test-clean` or `dev-clean`. |
| [AMI](AMI_SETUP.md) | Stage authorized meeting audio, annotations and splits. | Meeting speech, transcript and summary references. |
| [CALLHOME](CALLHOME_SETUP.md) | Requires LDC access. | American English telephone conversations. |
| [LibriCSS](LIBRICSS_SETUP.md) | Follow the corpus instructions. | Overlapped speech. |
| [IEMOCAP](IEMOCAP_SETUP.md) | Requires registration and a signed agreement. | Emotion references across sessions. |
| [Common Voice](COMMONVOICE_SETUP.md) | Stage a private CSV and matching recordings. | The example rows are a template. |

Use `python scripts/setup_benchmark_datasets.py status` to inspect the external data layout from a checkout. Do not commit restricted recordings, reference transcripts or provider responses.

## Output format

Write a result with `benchmark run --output PATH`. Each [result](../transcription/schemas/benchmark-result-v1.schema.json) contains the selected track, dataset, split, normalized config, metrics, counts, errors, system information and one receipt. Writes replace the destination only after a complete JSON document is ready.

| Receipt field | Meaning |
| --- | --- |
| `schema_version`, `tool_version` | Result contract version and installed package version. |
| `run_id`, `created_at` | One run identifier and a UTC timestamp. Loading and saving preserve both. |
| `git_commit`, `build_id` | Trusted package-local source stamp and build ID when present. An unstamped checkout does not inherit the caller's Git repository. |
| `dataset_digest` | SHA-256 of the ordered input identities, audio hashes where applicable, reference data and relevant semantic files. Paths are excluded. No selection means no digest. |
| `manifest_digest` | SHA-256 of the staged manifest when used. Audio replacement can change the selection digest even if the manifest is unchanged. |
| `config_hash` | The same canonical 12-character SHA-256 projection used for transcript configurations. The normalized settings are retained in `config`. |
| `model`, `model_revision`, `backend`, `provider`, `device`, `compute_type` | Observed runtime fields where known. An available GPU alone cannot prove that it ran the model. |
| `mode` | Semantic evaluation variant when relevant. |
| `evidence` | `synthetic_smoke`, `smoke`, `dataset` or `unverified`. |
| `measurement` | `measured`, `partial`, `unavailable`, `invalidated` or `simulated`. |

Missing measurements carry a JSON `null` and a reason. Zero is a measured value. A failed sample invalidates promotion. A simulated result can check wiring but cannot establish a quality baseline. Input hashing runs outside the sample timing window. The digests identify content and detect accidental changes. They do not authenticate the author of a report.

```python
import json
from pathlib import Path

from transcription.benchmark_cli import BenchmarkResult

result = BenchmarkResult.from_dict(json.loads(Path("results/asr.json").read_text()))
print(result.receipt.stable_projection())
for metric in result.metrics:
    print(metric.name, metric.value, metric.unit, metric.reason)
```

The [focused speech evaluators](../benchmarks/EVALUATION.md#available-harnesses) for ASR, diarization and the combined task retain per-recording details. For these files, pass `document["benchmark_result"]` to `BenchmarkResult.from_dict`. Their Markdown reports include this same object. They report per-recording error fractions, while the standard CLI reports WER and DER as percentages. Check the metric unit and evaluation method before comparing values.

To inspect two saved files without rerunning inference, use the [retained result comparison guide](EVALUATION_LOOP_QUICKREF.md). A comparison can show changed values. Use the gate below when thresholds should determine the exit status.

## Baselines

The checked-in ASR smoke reference uses `base` on CPU with `float32` compute. To reproduce the CI gate from a checkout, leave `SLOWER_WHISPER_BASELINES` unset and run the full three-clip selection.

```bash
SLOWER_WHISPER_MODEL=base SLOWER_WHISPER_DEVICE=cpu SLOWER_WHISPER_COMPUTE_TYPE=float32 \
  uv run --locked slower-whisper benchmark run --track asr --dataset smoke \
  --gate --threshold wer=0.10 --threshold cer=0.05
```

Use a separate directory for experiments. A baseline path is shared by all configurations for a track and dataset. Saving another run for that pair replaces the previous baseline in the selected directory.

```bash
export SLOWER_WHISPER_BASELINES="$PWD/results/baselines"
slower-whisper benchmark save-baseline --track asr --dataset smoke \
  --threshold wer=0.10 --threshold cer=0.10 --output results/reference.json
slower-whisper benchmark baselines
slower-whisper benchmark compare --track asr --dataset smoke --output results/comparison.json
slower-whisper benchmark run --track asr --dataset smoke --gate
```

`save-baseline` executes a fresh run. To promote an already reviewed result without re-running the model, use `save_baseline(create_baseline_from_result(result))` from `transcription.benchmark_cli`. Version 2 baselines retain the full original result, its canonical SHA-256, the same receipt and only fully measured metrics. Existing version 1 files are readable for historical comparison. They cannot establish a passing gate. Re-run eligible measurements before replacing one.

Report mode shows differences without failing on regression. `--gate` requires a verified baseline, matching input selection, manifest, configuration, sample count and units. Missing or failed runs, missing baseline metrics and empty comparisons fail the gate. A threshold is a relative fraction, defaulting to 0.10. Smaller errors and latencies are better. Larger accuracy, F1, coverage and throughput are better. From zero, any degradation exceeds a finite relative threshold. Comparison JSON represents an undefined relative change with `null`.

## Architecture

- [Dataset iterators](../transcription/benchmarks.py) load `EvalSample` records.
- [BenchmarkRunner](../transcription/benchmark/runner.py) identifies inputs and runs per-sample evaluation before aggregation. New tracks should supply explicit settings and record observed runtime choices.
- [Result persistence](../transcription/benchmark/results.py) normalizes, validates and writes the document.
- [Baselines](../transcription/benchmark/baselines.py) verify retained runs and compute regressions.
- [CLI](../transcription/benchmark_cli.py) exposes track selection, dry runs, execution, promotion and comparison.

See [dataset manifests](DATASET_MANIFEST.md), [performance methodology](PERFORMANCE.md) and [baseline maintenance](../benchmarks/baselines/README.md).
