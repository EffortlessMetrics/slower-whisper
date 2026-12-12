# AMI benchmark integration

Use [AMI setup](AMI_SETUP.md) to prepare recordings. The [directory guide](AMI_DIRECTORY_LAYOUT.md) covers split selection, and the [annotation guide](AMI_ANNOTATION_SCHEMA.md) describes per-meeting JSON.

## How a meeting reaches evaluation

1. `scripts/setup_benchmark_datasets.py setup ami` creates missing split lists under the headset corpus. The [manifest](../benchmarks/datasets/diarization/ami-headset/manifest.json) supplies the default test IDs. The command preserves existing lists.
2. `transcription/benchmark/recordings.py` resolves the selected audio, detects ambiguous IDs and reads RTTM turns. The AMI reader in `transcription/benchmarks.py` also accepts locally prepared JSON.
3. `transcription/benchmark/inventory.py` selects audio and references for the requested task. A preview, `scripts/verify_ami_setup.sh` and a run use the same selection rules.
4. `transcription/benchmark/inputs.py` hashes the ordered inputs before inference. The benchmark [receipt](BENCHMARKS.md#output-format) records the data and configuration used. The manifest describes the catalog. The selection digest changes if you replace an input.

## Inspect a selection locally

After staging a test selection, run this example from the repository root. It prints meeting identifiers and turn counts without printing transcript or summary text.

```bash
uv run --locked python - <<'PY'
from transcription.benchmark.inventory import selected_samples

for sample in selected_samples("diarization", "ami", "test", limit=2):
    print(sample.id, len(sample.reference_speakers or []))
PY
```

## Interpreting the results

- **Diarization** compares speaker assignments against reference turns over the recording. Keep overlapping turns on distinct tracks. A simulated result exercises the scoring code and cannot be promoted.
- **Streaming** uses the audio to measure incremental transcription. See [timing methodology](BENCHMARKS.md#interpret-performance-results) for the boundaries of that measurement.
- **Semantics** reads annotated meetings separately. Local tag scores depend on [gold labels](SEMANTIC_BENCHMARK.md). Provider-based summaries require authorization to share meeting content.

The [historical smoke experiment](AMI_EVAL_SMOKE_TEST_RESULTS.md) used a LibriSpeech-derived fixture. For conclusions about meeting quality, measure real, licensed meetings and retain the exact input selection and runtime receipt.
