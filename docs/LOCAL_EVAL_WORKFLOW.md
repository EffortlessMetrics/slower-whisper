# Local evaluation workflow

Use the [first evaluation](GETTING_STARTED_EVALUATION.md) to check your installation. For comparisons, keep the audio, references, selection order, model and compute settings fixed except for the single variable you want to study. Run from the repository root with Python 3.12 or 3.13.

## Select data and settings

```bash
uv sync --locked --extra dev
export SLOWER_WHISPER_MODEL=base
export SLOWER_WHISPER_DEVICE=cpu
export SLOWER_WHISPER_COMPUTE_TYPE=float32
uv run --locked slower-whisper benchmark list
uv run --locked slower-whisper benchmark status
```

The catalog checks only a small sample of external recordings. Verify the entire staged corpus or split separately. Models and downloaded corpora need network access on first use. Keep licensed inputs and results outside version control. The examples write under the ignored `benchmark-results/` directory.

## Compare offline and incremental transcription

For the three bundled recordings, run `./scripts/ci-benchmarks.sh --output benchmark-results/smoke`. To use the [LibriSpeech development split](LIBRISPEECH_SETUP.md), install its verified archive and preview ten recordings.

```bash
python scripts/setup_benchmark_datasets.py setup librispeech-dev-clean
python scripts/setup_benchmark_datasets.py verify librispeech-dev-clean
uv run --locked slower-whisper benchmark run --track asr \
  --dataset librispeech --split dev-clean --limit 10 --dry-run
./scripts/ci-benchmarks.sh --dataset librispeech --split dev-clean \
  --limit 10 --output benchmark-results/dev-clean-10
uv run --locked python -m scripts.verify_benchmark_report benchmark-results/dev-clean-10
```

Inspect `SUMMARY.md` and the two `*-results.json` files. Both tracks should identify the same ordered selection. The offline ASR runner lowercases text, removes punctuation and collapses whitespace before comparing transcripts with `jiwer`. Reported WER and CER are the means of the per-recording percentages. A short recording has the same weight as a long one. The real-time factor uses total elapsed time divided by total audio duration.

Keep the test split for the comparison you intend to report. For a complete run, remove the limit and set a fresh output directory. Avoid extrapolating a short sample to the whole corpus. A change in input digest, split or normalized configuration can make two runs unsuitable for a regression gate.

## Score meeting speakers

Follow [AMI setup](AMI_SETUP.md) for reference turns and [speaker diarization](SPEAKER_DIARIZATION.md) for access to the model. Verify the requested split before loading it.

```bash
./scripts/verify_ami_setup.sh --track diarization
uv run --locked slower-whisper benchmark run --track diarization --dataset ami --dry-run
SLOWER_WHISPER_PYANNOTE_MODE=auto uv run --locked --extra dev --extra diarization \
  slower-whisper benchmark run --track diarization --dataset ami \
  --output benchmark-results/ami-test.json
```

Check the measured backend, the result's measurement status and any failed recordings before interpreting diarization error rate. Include simultaneous speakers in the reference and score the whole recording, including non-speech regions. A simulated diarizer is suitable for a pipeline check only.

## Evaluate meeting tags locally

Prepare [annotated meetings](AMI_ANNOTATION_SCHEMA.md) and [semantic gold labels](SEMANTIC_BENCHMARK.md) first.

```bash
./scripts/verify_ami_setup.sh --track semantic
uv run --locked slower-whisper benchmark run --track semantic --dataset ami \
  --split test --mode tags --output benchmark-results/ami-tags.json
```

An unavailable score needs follow-up on the reference labels or evaluator. Preserve it as unavailable when summarizing results. Provider-based summary modes can send transcript excerpts and reference summaries to a third party. Use them only with permission to share those inputs.

See [benchmark receipts and baselines](BENCHMARKS.md#output-format) for what the output proves, and [CI checks](CI_CHECKS.md#benchmark-ci-integration) to reproduce a quality decision from a downloaded report.
