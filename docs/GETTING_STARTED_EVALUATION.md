# Run your first evaluation

Start with the three short synthetic speech recordings shipped with the repository. You can check their integrity, run offline and incremental speech recognition on a CPU, and review the results without an account or access to meeting data.

## 1. Prepare the environment

Use Python 3.12 or 3.13 and `uv`. Run the following commands from the repository root.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/fetch_datasets.py validate
uv run --locked python scripts/fetch_datasets.py fetch --smoke
```

The two data commands validate the catalog and check the included fixtures. No external corpus is downloaded.

## 2. Inspect the selection

```bash
uv run --locked slower-whisper benchmark --track asr --dataset smoke --dry-run
```

Check that the preview lists three staged audio and reference pairs. A dry run checks the inputs without loading a model.

## 3. Measure both transcription paths

```bash
./scripts/ci-benchmarks.sh --output benchmark-results/first
```

The default settings use `base` on CPU with `float32`. The first run downloads the public model weights. An existing environment override can change the model, device or compute type. Check the saved report before comparing it with a reference.

## 4. Check the report

```bash
uv run --locked python -m scripts.verify_benchmark_report benchmark-results/first
cat benchmark-results/first/SUMMARY.md
```

The verifier replays the comparisons from the saved measurements. Check the input identity, run ID, coverage and settings in each result. A lower word error rate means fewer word errors. A real-time factor of 0.5 means that processing took half the audio duration. Three observations are too few to report a p99 latency.

## 5. Choose a follow-up

- Reproduce the [CI accuracy check](CI_CHECKS.md#benchmark-ci-integration) with `./scripts/ci-benchmarks.sh --gate --output benchmark-results/gate`.
- For a larger ASR selection, [install a LibriSpeech split](LIBRISPEECH_SETUP.md) and follow the [local evaluation workflow](LOCAL_EVAL_WORKFLOW.md).
- For overlapping voices, prepare [AMI recordings and reference turns](AMI_SETUP.md). Run `./scripts/verify_ami_setup.sh --track diarization` before inference.
- For meeting summaries, [prepare local annotations](AMI_ANNOTATION_SCHEMA.md) and run `./scripts/verify_ami_setup.sh --track semantic`. Review sharing permissions and provider costs before using any external evaluator.

Keep a separate directory per run when comparing changes. A successful smoke test establishes that the pipeline works on those recordings. It does not estimate quality on an unseen population.
