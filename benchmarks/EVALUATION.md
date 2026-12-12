# Focused quality evaluations

Use the [benchmark CLI](../docs/BENCHMARKS.md) for track comparisons and CI gates. Run the scripts below from a checkout when you need detailed observations or side-by-side analysis. Read the [dataset inventory](DATASETS.md) before staging external recordings. Keep private reports, transcripts, downloaded models and access credentials out of Git.

## Quick start

```bash
uv sync --locked --extra dev
uv run --locked python scripts/fetch_datasets.py validate
uv run --locked python benchmarks/check_diarization_stub.py
uv run --locked slower-whisper benchmark run --track asr --dataset smoke --dry-run
```

These commands check the selection and the simulated diarization path. Neither step downloads a gated model or submits text for external scoring.

## Available Harnesses

### ASR WER (`eval_asr.py`)

Run this from the repository root to measure the three bundled speech clips on CPU. The first run may download the ASR model.

```bash
uv sync --locked --extra dev
uv run --locked python benchmarks/eval_asr.py \
  --model tiny --device cpu --compute-type int8 \
  --output-json benchmarks/results/asr.json \
  --output-md benchmarks/results/asr.md
```

Use `--manifest PATH` for a JSONL file with `audio_path` and `reference_text`. An optional `profile` selects `call_center`, `meeting` or `podcast` per recording. `--profile` applies one profile to the entire run. Explicit model, device and compute type options override these settings. The evaluator reuses a loaded model across consecutive compatible requests. Downloads and a cold load can affect the first timing.

The score is the arithmetic mean of per-recording word error rates as fractions. A value of `0.05` means 5%. Each row retains the reference, hypothesis, file path, decoded duration, elapsed transcription time and observed runtime. Keep reports with private speech outside version control. Failed rows appear in the canonical result's errors and cause a nonzero exit.

For ASR on staged data, see [LibriSpeech setup](../docs/LIBRISPEECH_SETUP.md). The combined evaluator accepts one of the four evaluation splits.

```bash
uv run --locked python benchmarks/eval_asr_diarization.py \
  --dataset librispeech --split dev-clean --n 10 --model tiny --device cpu \
  --output benchmarks/results/librispeech.json
```

The ASR and diarization scripts keep detailed rows and embed a [standard result](../docs/BENCHMARKS.md#output-format) under `benchmark_result` in JSON. Markdown includes the same result and run ID. A custom manifest is unverified even when it uses the names of bundled examples. Older `ASR_REPORT` and `DIARIZATION_REPORT*` files predate this format and cannot establish current scores.

### Summary evaluation (`eval_summaries.py`)

This is an opt-in external evaluation. It sends rendered conversation text to Anthropic for summarization. The judge receives the candidate and the reference summary. Provider calls may be billed. Use this only when the recording license and participant permissions cover those transfers. Local ASR and diarization use the meeting audio. The standard CLI's `--mode summary` uses the reference transcript instead and evaluates at most its first 8,000 characters.

Prepare [AMI](../docs/AMI_SETUP.md) with the legacy annotated layout, a split file, audio and a summary per meeting. Check your pyannote model access. Supply `HF_TOKEN` and `ANTHROPIC_API_KEY` through the environment. The following command requests up to two summaries and two judgements.

```bash
uv run --locked --extra dev --extra semantic-anthropic python benchmarks/eval_summaries.py \
  --dataset ami --split test --n 2 --asr-model base --device cpu \
  --output benchmarks/results/ami-summaries.json
```

Use `--model` to choose the summarizer and judge. The default is `claude-sonnet-4-6`. `SLOWER_WHISPER_BENCHMARK_SUMMARY_MODEL` overrides that default in this script and in the benchmark CLI. Check access and model availability for your account before running a long job.

Each meeting uses the returned transcript with speaker turns or timed segments. Local CPU prosody supplies audio cues. `--no-audio-cues` skips that processing. The report marks cues used only if they change the rendered context. Keep the sample order, inputs and models fixed when comparing the two conditions.

`--use-cache` stores raw ASR transcripts and a digest record under `benchmarks/results/summary-cache`. Choose a private directory with `--cache-dir`. Reuse checks the recording, transcription settings, tool identity and saved bytes. Existing project transcripts under `whisper_json` stay untouched. Repeated runs still call the summary service. Delete the cache when it is no longer needed.

The judge supplies numeric faithfulness, coverage and clarity scores from 0 through 10. Failed generation, incomplete scores and out-of-range values invalidate the run. Inspect the errors and coverage before reading averages. An optional `--analyze-failures` request sends scores and judge comments for up to ten meetings with a score below six. If this analysis fails, the script retains the primary scores and exits nonzero.

### Diarization evaluation (`eval_diarization.py`)

Run a deterministic check of the bundled audio and RTTM annotations with the stub.

```bash
uv run --locked python benchmarks/eval_diarization.py \
  --pyannote-mode stub --device cpu --overwrite \
  --output-json benchmarks/results/diarization-stub.json \
  --output-md benchmarks/results/diarization-stub.md
```

The report marks stub scores as `simulated`. The evaluator scores speaker-count accuracy and diarization error rate (DER) as fractions. DER includes overlapping speakers and uses the full decoded recording, including silence. Empty selections and failed evaluations return nonzero. `--overwrite` permits replacement of both selected output files.

With access to the configured pyannote model and `HF_TOKEN` available in the environment, run the real backend separately.

```bash
uv sync --locked --extra dev --extra diarization
uv run --locked python benchmarks/eval_diarization.py \
  --pyannote-mode auto --device cpu --gate --overwrite \
  --output-json benchmarks/results/diarization-real.json \
  --output-md benchmarks/results/diarization-real.md
```

`--gate` requires a complete real measurement and checks the nightly thresholds. `python scripts/verify_all.py --eval-diarization` is best effort and can skip this evaluation. Real model execution on synthetic clips still counts as smoke evidence.

For an [AMI selection](../docs/AMI_SETUP.md) with text and speaker labels, run both ASR and speaker alignment.

```bash
uv run --locked python benchmarks/eval_asr_diarization.py \
  --dataset ami --split test --n 2 --model tiny --device cpu \
  --output benchmarks/results/ami.json
```

Select `dev`, `train` or `all` explicitly to change the input set. Each metric records its own coverage. A missing transcript leaves WER unavailable, even if DER was measured. This script assigns speakers to transcript segments. Its DER can differ from direct evaluation of speaker turns.

### Emotion evaluation (`eval_emotion.py`)

Prepare the [IEMOCAP selection](../docs/IEMOCAP_SETUP.md) and use a session appropriate for your experiment. Running both heads decodes each recording once. The first run can download two checkpoints.

```bash
uv run --locked --extra dev python benchmarks/eval_emotion.py \
  --mode both --session Session5 --device cpu --limit 10 \
  --output benchmarks/results/iemocap.json
```

Classification reports accuracy, macro and support-weighted F1 as fractions, plus per-class counts and a confusion matrix. The standard CLI uses percentages. Both use the same classifier label mapping. To merge excited with happy and frustrated with angry, opt into `--group-related` on this script and report that choice.

Dimensional evaluation uses the consensus ratings for valence, arousal and dominance on each exact clip ID. It maps the 1–5 scale to 0–1 and reports mean absolute error, root mean squared error and Pearson correlation. Constant or single-sample series have no defined correlation. Their JSON value is `null` with reason `insufficient_variation`.

The detailed rows and `benchmark_result` refer to the same ordered selection. A joint run needs both references for a clip. An inference failure or invalid reference invalidates that run and returns a nonzero status. Use `--mode categorical` when only class labels are available.

### Speaker summary comparison (`eval_speaker_utility.py`)

Run `uv run --locked python benchmarks/eval_speaker_utility.py --output-json results/speaker.json` to compare plain and speaker-aware transcript renderings on five synthetic examples. The default judge measures lexical overlap offline. Explicit model options enable external requests with no fallback. The [comparison guide](SPEAKER_ANALYTICS_MVP.md) covers data handling, the score and how to read the paired results.

## Result format

The files above embed the [standard result](../docs/BENCHMARKS.md#output-format) under `benchmark_result`. The evaluator, marked evidence type, requested settings and observed components distinguish a diagnostic from a real dataset run. A stable receipt projection omits run-specific timing and identifiers. Retain the entire source document when comparing runs.

```python
import json
from pathlib import Path
from transcription.benchmark.results import BenchmarkResult

document = json.loads(Path("benchmarks/results/asr.json").read_text(encoding="utf-8"))
result = BenchmarkResult.from_dict(document["benchmark_result"])
print(result.receipt.run_id, result.receipt.evidence, result.receipt.measurement)
for metric in result.metrics:
    print(metric.name, metric.value, metric.unit, metric.measured_count,
          metric.total_count, metric.reason)
```

Zero is a measured value. A `null` value carries a reason. Any failed recording invalidates a run for baseline promotion. Simulated results exercise the pipeline and cannot establish model quality. Do not compare the focused per-recording means with differently weighted CLI metrics.

## Troubleshooting

- **Missing data.** Check `SLOWER_WHISPER_BENCHMARKS` and the [staging guides](DATASETS.md). Check the requested split with `--dry-run` before loading a model.
- **Missing optional modules.** Use the locked extras in each example. Run the tests in the same environment as the evaluator.
- **Incomplete scores.** Check `benchmark_result.errors`, coverage and measurement status. A missing annotation or an unavailable scoring dependency needs attention before a report can support a quality claim.
- **Unexpected service calls.** Keep semantic evaluation in `--mode tags` for local checks. For cloud evaluation, begin with one meeting and review which text leaves the machine. Reports may contain private conversation text and judge comments.
